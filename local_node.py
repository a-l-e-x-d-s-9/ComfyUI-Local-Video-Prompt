import atexit
import fcntl
import hashlib
import json
import os
import secrets
import threading
import uuid
from functools import lru_cache
from pathlib import Path

import comfy.model_management as mm
import nodes
import torch
from server import PromptServer

from .coordinator import Coordinator
from .local_store import Store, check, digest
from .planning import SelectionGraph, reachable_nodes

names = ["batch", "prefetch", "desktop_2080", "desktop_4060_batch", "vast_16gb"]
server = PromptServer.instance


@lru_cache(None)
def protect(folder):
    lock = open(Store(folder).root / "admin.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    return lock


aliases = {"desktop_2080": "prefetch", "desktop_4060_batch": "batch", "vast_16gb": "batch"}


def config_file():
    location = (
        os.getenv("LOCAL_VIDEO_PROFILES")
        or (Path(__file__).parent / ".runtime/local-profile-path").read_text().strip()
    )
    profiles = json.loads(Path(location).read_text())
    for alias, key in aliases.items():
        if key in profiles:
            profiles.setdefault(alias, profiles[key])
    return profiles


@lru_cache(16)
def verified(path, stamp, expected):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != expected:
        raise ValueError("Check GGUF manifest hash")


def config(r):
    c = config_file()[r["profile"]]
    if digest(c) != r["config"]:
        raise ValueError("Profile changed. Requeue.")
    device = str(torch.cuda.get_device_properties(mm.get_torch_device()).uuid)
    if (device.removeprefix("GPU-") == c["gpu"].removeprefix("GPU-")) != (c["mode"] == "local_batch"):
        raise RuntimeError("GPU mismatch. Select batch for same GPU or prefetch for separate GPUs.")
    for k in ["model", "projector"]:
        verified(c[k], Path(c[k]).stat().st_ctime_ns, c[k + "_sha"])
    return dict(c, slots=r["parallel_requests"], context=r["context_per_request"])


def release():
    mm.unload_all_models()
    mm.soft_empty_cache()


coordinator = Coordinator(
    server.prompt_queue.get_current_queue_volatile, config, release, mm.processing_interrupted
)
atexit.register(coordinator.shutdown)


class LocalVideoPrompt:
    reserve_decode_gpu = staticmethod(coordinator.reserve_decode_gpu)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_path": ("STRING", {"forceInput": True}),
                "profile": (names,),
                "system_message": ("STRING", {"default": "", "multiline": True}),
                "user_input": ("STRING", {"default": "", "multiline": True}),
                "temperature": ("FLOAT", {"default": 0.95, "min": 0, "max": 2, "step": 0.01}),
                "max_tokens": ("INT", {"default": 250, "min": 1, "max": 4096}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0, "max": 1, "step": 0.01}),
                "seed": (
                    "INT",
                    {"default": -1, "min": -1, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True},
                ),
                "mode": (["profile", "local_prefetch", "local_batch", "adaptive_prefetch"],),
                "batch_size": ("INT", {"default": 30, "min": 0, "max": 10000}),
                "collect_wait_ms": ("INT", {"default": 1500, "min": 0, "max": 1500}),
                "parallel_requests": ("INT", {"default": 1, "min": 1, "max": 2}),
                "image_max_side": ("INT", {"default": 768, "min": 64, "max": 2048}),
                "context_per_request": ("INT", {"default": 4096, "min": 512, "max": 16384}),
                "top_k": ("INT", {"default": 40, "min": 1, "max": 500}),
                "regenerate": ("BOOLEAN", {"default": False}),
                "diversity": ("BOOLEAN", {"default": False}),
                "resume_token": ("STRING", {"default": ""}),
            },
            "optional": {"request_json": ("STRING", {"forceInput": True})},
        }

    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN", "STRING", "INT")
    RETURN_NAMES = ("response", "thinking", "success", "status", "resolved_seed")
    CATEGORY = "Local Video Prompt"
    FUNCTION = "run"

    @classmethod
    def IS_CHANGED(cls, request_json="", **kw):
        return request_json

    def run(self, image_path, request_json="", **kw):
        r = coordinator.current()
        if r.get("deferred"):
            r["image_path"] = str(Path(image_path).resolve(strict=True))
            r["digest"] = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
            r["identity"] = digest([r["identity"], r["image_path"], r["digest"]])
        if (
            json.loads(request_json)["token"] != r["token"]
            or str(Path(image_path).resolve()) != r["image_path"]
        ):
            raise RuntimeError("Frame mismatch. Resubmit.")
        row = coordinator.process(r)
        check(r)
        if r["mode"] == "local_prefetch" and not r.get("deferred"):
            threading.Thread(target=coordinator.lookahead, args=(r,), daemon=True).start()
        return row["response"], "", True, "ready", row.get("used_seed", r["seed"])


class LocalLoaderGate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"name": ("STRING", {})}}

    RETURN_TYPES = ("*",)
    FUNCTION = "run"
    CATEGORY = "Local Video Prompt/Internal"

    # Cache setup visits this fingerprint before scheduling loaders. Successful
    # handoffs leave the signature constant. Failed handoffs invalidate the gate.
    @classmethod
    def IS_CHANGED(cls, name):
        try:
            coordinator.process(coordinator.current())
            return name
        except Exception:
            return float("nan")

    def run(self, name):
        coordinator.process(coordinator.current())
        return (name,)


def geometry(g, path):
    shots = [n["inputs"] for n in g.values() if n["class_type"] == "MiniMaxH3ImageToVideo"]
    if not shots:
        return None, None
    (shot,) = shots

    def source(link, kind, slot=0):
        node = g[link[0]]
        actual = node["class_type"]
        if actual == "AlexDS9 FolderBatch Load Image":
            actual = "FolderBatch Load Image"
        if actual != kind or link[1] != slot:
            raise ValueError()
        return node["inputs"]

    scale = source(shot["first_frame"], "ImageScaleToTotalPixels")
    if (
        source(scale["image"], "FolderBatch Load Image")["image_path"] != path
        or scale["upscale_method"] != "nearest-exact"
    ):
        raise ValueError()
    from comfy_extras.nodes_resolution import ResolutionSelector

    res = source(shot["width"], "ResolutionSelector")
    if source(shot["height"], "ResolutionSelector", 1) is not res:
        raise ValueError()
    w, h = ResolutionSelector.execute(**res).result
    length = shot["length"]
    if isinstance(length, list):
        expr = source(length, "ComfyMathExpression", 1)
        if expr["expression"] != "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17":
            raise ValueError()
        length = round(float(source(expr["values.a"], "Float")["Number"]) * 24)
    frames = max(5, length)
    return [scale["megapixels"], scale["resolution_steps"], w, h], (frames + (5 - frames % 17) % 17) / 24


def prepare(data):
    g = data.get("prompt", {})
    keys = [k for k, n in g.items() if n.get("class_type") == "LocalVideoPrompt"]
    if not keys:
        return data
    targets = data.get("partial_execution_targets") or [
        k
        for k, n in g.items()
        if getattr(nodes.NODE_CLASS_MAPPINGS.get(n["class_type"]), "OUTPUT_NODE", False)
    ]
    active = reachable_nodes(g, targets)
    for k in keys:
        g[k]["inputs"].pop("request_json", None)
    keys = [k for k in keys if k in active]
    if not keys:
        return data
    try:
        (k,) = keys
        seed_link = g[k]["inputs"].get("seed")
        if any(n["class_type"] == "NBPromptPrefetch" for i, n in g.items() if i in active):
            raise ValueError()
        owner = str(data.get("client_id") or uuid.uuid4().hex)

        def resolve(key, node):
            fn = getattr(nodes.NODE_CLASS_MAPPINGS.get(node["class_type"]), "PREPARE_QUEUED_OUTPUTS", None)
            if fn:
                return fn(node, client_id=str(data.get("client_id", "api")), node_id=key)

        selection = SelectionGraph(g, resolve)
        inp = g[k]["inputs"]
        r = {a: selection.value(v) for a, v in inp.items() if a != "image_path"}
        try:
            r["image_path"] = selection.value(inp["image_path"])
        except ValueError:
            if any(n["class_type"] != "PreviewAny" for i, n in g.items() if i in targets):
                raise
            r["deferred"] = True
        name = r["profile"]
        if name not in names:
            raise ValueError()
        c = config_file()[name]
        protect(c["cache"])
        adaptive = r["mode"] == "adaptive_prefetch"
        if adaptive:
            if c["mode"] != "local_prefetch" or not 1 <= r["batch_size"] <= 64:
                raise ValueError("Adaptive prefetch needs a separate GPU and a target of 1–64")
        if c["mode"] != ("local_prefetch" if name in ("desktop_2080", "prefetch") else "local_batch") or r[
            "mode"
        ] not in (
            "profile",
            "adaptive_prefetch",
            c["mode"],
        ):
            raise ValueError()
        if r["parallel_requests"] == 2 and (
            not c.get("parallel_verified")
            or name not in ("desktop_4060_batch", "batch", "vast_16gb")
            or r["diversity"]
            or r["context_per_request"] != 4096
        ):
            raise ValueError()
        for a, v in r.items():
            if a != "image_path":
                inp[a] = v
        if adaptive:
            r["prefetch_depth"] = r["batch_size"]
        geom, duration = geometry(g, inp["image_path"])
        if not r["system_message"]:
            r["system_message"] = Path(__file__).with_name("template.txt").read_text()
            if duration:
                r["system_message"] = r["system_message"].replace("six-second", f"{duration:.2f}-second")
        if not r.get("deferred"):
            path = Path(r["image_path"]).resolve(strict=True)
            r.update(image_path=str(path), digest=hashlib.sha256(path.read_bytes()).hexdigest())
        r.update(
            node=k,
            mode=c["mode"],
            config=digest(c),
            model=c["model_sha"],
            projector=c["projector_sha"],
            geometry=geom,
            template="b13526-motion-v1",
        )
        resume = r.pop("resume_token")
        regenerate = r.pop("regenerate")
        r["token"] = uuid.uuid4().hex
        if r.get("deferred"):
            owner = r["token"]
            r["batch_size"] = 1
            if resume:
                raise ValueError()
        if resume and not regenerate:
            old = json.loads(Store(c["cache"]).path(resume).read_text())
            r["token"] = old["token"]
            if r["seed"] == -1:
                r["seed"] = old["seed"]
        if (
            geom
            and isinstance(seed_link, list)
            and any(
                n["class_type"] == "RandomNoise" and n["inputs"].get("noise_seed") == seed_link
                for n in g.values()
            )
        ):
            r["seed"] = int(digest(["local-video", r["seed"]])[:8], 16)
        r["seed"] = secrets.randbelow(2**31) if r["seed"] == -1 else r["seed"] % 4294967295
        r["identity"] = digest({a: v for a, v in r.items() if a != "token"})
        topology = sorted(
            (i, n["class_type"], sorted((a, v) for a, v in n["inputs"].items() if isinstance(v, list)))
            for i, n in g.items()
            if i in active
        )
        r["group"] = digest(
            [
                owner,
                topology,
                k,
                c,
                r["batch_size"],
                r["context_per_request"],
                r["parallel_requests"],
                r["diversity"],
            ]
        )
        if adaptive:
            r["group"] = digest([r["group"], "adaptive_prefetch"])
        inp["request_json"] = json.dumps(r)
        g[k].pop("is_changed", None)
        if geom:
            for i, n in list(g.items()):
                field = {"CLIPLoader": "clip_name", "VAELoader": "vae_name", "UNETLoader": "unet_name"}.get(
                    n["class_type"]
                )
                if not field or i not in active:
                    continue
                value = n["inputs"][field]
                if isinstance(value, list):
                    value = g[value[0]]["inputs"]["name"]
                gate = "local-gate-" + i
                g[gate] = {"class_type": "LocalLoaderGate", "inputs": {"name": value}}
                n["inputs"][field] = [gate, 0]
    except Exception as exc:
        import logging

        logging.warning(
            "Local video submission rejected (%s at line %d)", type(exc).__name__, exc.__traceback__.tb_lineno
        )
        for k in keys:
            g[k]["inputs"].pop("image_path", None)
        logging.warning(
            "Local video: check profile configuration and supported FolderBatch first-frame chain before requeuing."
        )
    return data


server.add_on_prompt_handler(prepare)
