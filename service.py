import base64
import fcntl
import hashlib
import http.client
import io
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from time import monotonic as now

from PIL import Image, ImageOps


def smi(*args):
    return subprocess.check_output(
        ["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True, timeout=6
    ).strip()


def free(gpu):
    return int(smi("-i", gpu, "--query-gpu=memory.free"))


def picture(path, side, expected=None, geometry=None):
    raw = Path(path).read_bytes()
    if expected and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Image changed after submission")
    with Image.open(io.BytesIO(raw)) as im:
        if getattr(im, "n_frames", 1) != 1 or im.mode == "I":
            raise ValueError("Select one RGB frame")
        im = ImageOps.exif_transpose(im).convert("RGB")
    if geometry:
        import numpy as np
        import torch

        mp, step, w, h = geometry
        ratio = (mp * 1024**2 / (im.width * im.height)) ** 0.5
        size = [round(x * ratio / step) * step for x in (im.height, im.width)]
        t = torch.from_numpy(np.array(im)).permute(2, 0, 1)[None].float()
        t = torch.nn.functional.interpolate(t, size=size, mode="nearest-exact")
        im = Image.fromarray(t[0].permute(1, 2, 0).byte().numpy()).resize((w, h), Image.Resampling.LANCZOS)
    im.thumbnail((side, side), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    im.save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


class InvalidCompletion(ValueError):
    """Unusable model output. Only include safe diagnostic metadata."""


class Service:
    proc = None

    def __init__(self, c):
        self.c = c
        self.gpu = c["gpu"]
        self.key = secrets.token_hex(24)
        self.lines = []
        self.lease = None

    def http(self, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.c["request"] if body else 1)
        try:
            conn.request(
                "POST" if body else "GET",
                "/v1/chat/completions" if body else "/health",
                json.dumps(body) if body else None,
                {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
            )
            r = conn.getresponse()
            if r.status >= 500 or r.status == 429:
                raise ConnectionError()
            if r.status != 200:
                raise ValueError("Local request rejected")
            return json.loads(r.read(2**20))
        finally:
            conn.close()

    def start(self, release=lambda: None, cancel=lambda: False):
        c = self.c
        self.lease = open(Path.home() / (".local-video-" + self.gpu + ".lock"), "a")
        fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        release()
        self.before = free(self.gpu)
        required = c["reserve"] + sum(Path(c[k]).stat().st_size for k in ["model", "projector"]) // 1048576
        if self.before < required:
            raise RuntimeError(f"Insufficient free GPU memory ({self.before} MiB free, {required} MiB required)")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        env = dict(
            {
                k: v
                for k, v in os.environ.items()
                if k in ("PATH", "HOME", "LANG", "TMPDIR", "XDG_CACHE_HOME")
            },
            CUDA_VISIBLE_DEVICES=self.gpu,
            LD_LIBRARY_PATH=c["libs"],
            LLAMA_API_KEY=self.key,
        )
        args = [
            sys.executable,
            str(Path(__file__).with_name("supervise.py")),
            str(os.getpid()),
            c["exe"],
            "-m",
            c["model"],
            "--mmproj",
            c["projector"],
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-ngl",
            "all",
            "-np",
            str(c["slots"]),
            "-c",
            str(c["context"] * c["slots"]),
            "--jinja",
            "--chat-template-kwargs",
            '{"enable_thinking":false}',
            "--no-webui",
            "--alias",
            "vision",
            "-lv",
            "4",
        ]
        self.proc = subprocess.Popen(
            args, env=env, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )

        def drain():
            for line in self.proc.stdout:
                if re.search(rb"offload|n_ctx_per_seq|projector|CUDA0|error|failed|mmproj|clip_model", line):
                    self.lines.append(line.decode(errors="replace")[:400])
                    del self.lines[:-120]

        threading.Thread(target=drain, daemon=True).start()
        deadline = now() + c["startup"]
        while now() < deadline and self.proc.poll() is None and not cancel():
            try:
                if self.http().get("status") == "ok":
                    break
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(0.15)
        else:
            raise RuntimeError("Local startup failed or cancelled")
        if not any(
            row.replace(" ", "") == f"{self.proc.pid},{self.gpu}"
            for row in smi("--query-compute-apps=pid,gpu_uuid").splitlines()
        ):
            raise RuntimeError("Wrong GPU placement")
        if not any("mtmd_backends: using CUDA0 backend" in line for line in self.lines):
            raise RuntimeError("CUDA vision backend not confirmed")
        if not re.search(r"offloaded (\d+)/\1 layers", "".join(self.lines)):
            raise RuntimeError("Full GPU offload unconfirmed")

    def ask(self, r):
        url = picture(r["image_path"], r["image_max_side"], r.get("digest"), r.get("geometry"))
        body = {k: r[k] for k in ("temperature", "top_p", "top_k", "max_tokens", "seed")}
        body.update(
            model="vision",
            chat_template_kwargs={"enable_thinking": False},
            messages=[
                {"role": "system", "content": r["system_message"]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": r["user_input"]},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                },
            ],
        )
        for i in range(2):
            try:
                if self.proc.poll() is not None:
                    raise RuntimeError("Server exited")
                result = self.http(body)
                break
            except (OSError, http.client.HTTPException):
                if i:
                    raise
        choice = result["choices"][0]
        msg = choice["message"]
        content = msg.get("content")
        if (
            choice["finish_reason"] != "stop"
            or msg.get("reasoning_content")
            or msg.get("reasoning")
            or not isinstance(content, str)
            or not content.strip()
            or "<think" in content
        ):
            reason = choice["finish_reason"]
            if reason == "length":
                issue = "token limit reached"
            elif reason != "stop":
                issue = "unexpected finish reason"
            elif msg.get("reasoning_content") or msg.get("reasoning") or (
                isinstance(content, str) and "<think" in content
            ):
                issue = "reasoning in response"
            else:
                issue = "empty response"
            count = (result.get("usage") or {}).get("completion_tokens")
            raise InvalidCompletion(
                f"{issue} (completion tokens={count if isinstance(count, int) else 'unknown'}, "
                f"max_tokens={r['max_tokens']})"
            )
        return content.strip(), result["usage"]["completion_tokens"]

    def close(self):
        try:
            if self.proc:
                t = now()
                if self.proc.poll() is None:
                    try:
                        os.killpg(self.proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        self.proc.wait(self.c["shutdown"])
                    except subprocess.TimeoutExpired:
                        os.killpg(self.proc.pid, signal.SIGKILL)
                        self.proc.wait(5)
                while (mb := free(self.gpu)) < self.before - 256:
                    if now() - t > self.c["shutdown"]:
                        raise RuntimeError(
                            f"{self.gpu} only {mb} MiB free after {now()-t:.1f}s. Check other processes before retry."
                        )
                    time.sleep(0.2)
        finally:
            if self.lease:
                self.lease.close()
