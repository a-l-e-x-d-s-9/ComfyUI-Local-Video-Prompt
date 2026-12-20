"""Resolve pinned files, select a physical CUDA device and build one private profile."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from service import Service, smi  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def cards():
    return [
        tuple(s.strip() for s in line.split(","))
        for line in smi("--query-gpu=index,uuid,name,compute_cap").splitlines()
        if line
    ]


def choose(available, selector):
    if selector is None and len(available) == 1:
        return available[0][1]
    for index, uuid, *_ in available:
        if selector in (index, uuid):
            return uuid
    raise ValueError("Specify --gpu with a physical nvidia-smi index or full UUID. Use --list-gpus.")


def artifact(folder, name, entry, offline):
    url, size, expected = entry
    if Path(name).name != name or not url.startswith("https://") or size <= 0:
        raise ValueError("Invalid manifest entry")
    dest = folder / name
    tmp = dest.with_suffix(dest.suffix + ".part")
    if dest.is_symlink() or tmp.is_symlink():
        raise ValueError("Unexpected artifact symlink")
    if dest.exists():
        if dest.stat().st_size != size or sha(dest) != expected:
            raise ValueError("Bad local checksum: " + name)
        return dest
    if offline:
        raise FileNotFoundError(name)
    if shutil.disk_usage(folder).free < size + 2**30:
        raise OSError("Insufficient free disk for " + name)
    if not tmp.exists() or tmp.stat().st_size != size:
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "-fSL",
                "--retry",
                "2",
                "-C",
                "-",
                "-o",
                str(tmp),
                url,
            ],
            check=True,
        )
    if tmp.stat().st_size != size or sha(tmp) != expected:
        raise ValueError("Invalid partial download. Inspect " + tmp.name)
    tmp.rename(dest)
    return dest


def prepare(folder, model, gpu, mode, offline=False):
    manifest = json.loads((HERE / "manifest.json").read_text())
    weights, projector = json.loads((HERE / "catalog.json").read_text())[model]
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    archives = [n for n in manifest if n.endswith(".tar.gz")]
    files = [*archives, weights, projector]
    needed = sum(manifest[n][1] for n in files if not (folder / n).exists())
    if needed and shutil.disk_usage(folder).free < needed + 3 * 2**30:
        raise OSError("Insufficient space for selected pair and CUDA runtime")
    for name in files:
        path = artifact(folder, name, manifest[name], offline)
        if name in archives:
            mark = folder / (name + ".verified")
            if not mark.exists() or mark.read_text() != manifest[name][2]:
                subprocess.run(["tar", "-xzf", str(path), "-C", str(folder)], check=True)
                atomic(mark, manifest[name][2].encode())
    binary = folder / "llama-b13526/llama-server"
    cuda = folder / "cudart-llama-b13526-bin-ubuntu-cuda-12.8-x64"
    if not binary.is_file() or not (cuda / "libcudart.so.12").is_file():
        raise RuntimeError("Incomplete runtime. Remove .verified markers and retry.")
    return dict(
        gpu=gpu,
        exe=str(binary),
        libs=f"{binary.parent}:{cuda}",
        model=str(folder / weights),
        projector=str(folder / projector),
        model_sha=manifest[weights][2],
        projector_sha=manifest[projector][2],
        startup=360,
        request=90,
        shutdown=15,
        reserve=760,
        idle=300,
        context=4096,
        slots=1,
        cache=str(folder / "cache"),
        port="ephemeral",
        days=30,
        max_mb=256,
        mode=mode,
    )


def probe(profile):
    server = Service(profile)
    try:
        server.start()
        for i, color in enumerate(["red", "blue"]):
            text, _ = server.ask(
                dict(
                    temperature=0.1,
                    top_p=0.95,
                    top_k=40,
                    max_tokens=64,
                    seed=42,
                    image_max_side=768,
                    system_message="",
                    user_input="Name only the color of the shape above the line.",
                    image_path=str(ROOT / "examples" / f"{i}.png"),
                )
            )
            if color not in text.lower():
                raise RuntimeError("Vision color check failed")
    finally:
        server.close()
