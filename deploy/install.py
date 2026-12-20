"""Configure one local llama.cpp profile after validating CUDA vision inference."""

import argparse
import fcntl
import json
import os
from pathlib import Path

from runtime import ROOT, atomic, cards, choose, prepare, probe


def select(devices, gpu, render_gpu, profile):
    selected = choose(devices, gpu)
    render = choose(devices, render_gpu) if render_gpu is not None else None
    if profile == "prefetch" and render is None:
        raise ValueError("Prefetch requires --render-gpu")
    if render and (selected == render) != (profile == "batch"):
        raise ValueError("Use batch on one GPU or prefetch on separate GPUs")
    return selected


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-gpus", action="store_true")
    parser.add_argument("--gpu", help="Physical NVIDIA index or UUID for llama.cpp")
    parser.add_argument("--render-gpu", help="Physical ComfyUI GPU index or UUID")
    parser.add_argument("--model", choices=["4b", "9b"])
    parser.add_argument("--profile", choices=["batch", "prefetch"], default="batch")
    parser.add_argument("--state", type=Path, default=Path.home() / ".local/share/comfyui-local-video-prompt")
    parser.add_argument("--offline", action="store_true", help="Use only existing archives and GGUF files")
    parser.add_argument("--plan", action="store_true", help="Print selection without writing or downloading")
    args = parser.parse_args()
    devices = cards()
    if args.list_gpus:
        for row in devices:
            print(*row)
        return
    if not args.model:
        parser.error("Select --model after reviewing the model terms")
    gpu = select(devices, args.gpu, args.render_gpu, args.profile)
    state = args.state.expanduser().resolve()
    if state == ROOT or ROOT in state.parents:
        parser.error("Use a private state directory outside the source tree")
    print(args.profile, args.model, gpu, state)
    if args.plan:
        return
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    if state.stat().st_mode & 0o077:
        parser.error("Use a private state directory with permissions 700")
    with (state / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = state / "profiles.json"
        profiles = json.loads(target.read_text()) if target.exists() else {}
        settings = prepare(state, args.model, gpu, "local_" + args.profile, args.offline)
        probe(settings)
        profiles[args.profile] = settings
        atomic(target, (json.dumps(profiles, indent=2) + "\n").encode())
        atomic(ROOT / ".runtime/local-profile-path", str(target).encode())
        print("Vision probe passed. Profile ready:", args.profile)


if __name__ == "__main__":
    main()
