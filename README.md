# ComfyUI Local Video Prompt

**Manager package** `comfyui-local-video-prompt` · [License (MIT)](LICENSE)

After installation, run the setup below in the installed folder. The Linux CUDA runtime and model downloads require explicit setup. Use `sh install.sh` if executable permissions were lost.

Turn a first-frame image and optional direction into a motion prompt. The node starts a private llama.cpp process on demand, sends the image over loopback, and returns text for your video workflow. It needs no hosted service or manually started server.

## Installation

Use a trusted Linux x86-64 host with a compatible NVIDIA driver for CUDA 12.8, nvidia-smi, curl, tar, and a recent ComfyUI environment with Python 3.10+, Pillow, NumPy and CUDA PyTorch. The installer needs a free inference GPU for its two-image test.

1. If you installed with Manager, use its existing package directory. For manual installation place this repository in `ComfyUI/custom_nodes/ComfyUI-Local-Video-Prompt`. Activate the ComfyUI Python environment or set `COMFYUI_PYTHON` to its absolute Python executable.
2. From the node directory, run `sh install.sh --list-gpus`. Use physical NVIDIA indices or full GPU UUIDs. For a single GPU you may omit the index.
3. Review [the model catalog](deploy/catalog.json) and [download sources](deploy/manifest.json). The default `9b-ultra` uses Qwen3.5 9B Ultra Heretic Q4_K_S and its Q8_0 vision projector. Allow at least 6448 MiB of free GPU memory for the initial size check. Actual requirements depend on the driver and runtime. Check the upstream model terms before downloading, especially for the 4B derivative whose licensing is unclear. No weights or binaries are included.
4. Run one of the commands below. Restart ComfyUI after adding the extension.

### One GPU

```sh
sh install.sh --profile batch --gpu 0 --model 9b-ultra
```

Use `--model 4b` for a smaller model or `--model 9b` for the previous 9B Heretic. Both alternatives use Q4_K_M weights and F16 projectors. Batch mode unloads ComfyUI models, prepares a group of compatible queued requests, then releases llama.cpp before the video stage. Use batch size 1 for minimum initial delay. A size of 0 collects all currently contiguous compatible jobs. A stable API client ID enables grouping across submissions.

### Separate inference and rendering GPUs

```sh
sh install.sh --profile prefetch --gpu 0 --render-gpu 1 --model 9b-ultra
```

Start ComfyUI on the specified render GPU. The first job waits for its own text. While that job continues, the node can prepare the next compatible queued prompt. The inference server expires after five idle minutes. The node checks actual device placement at execution. Keep parallel requests at 1 with the supplied profiles.

Both commands support `--plan` for a dry run. Setup verifies SHA-256 hashes, extracts the pinned llama.cpp build and checks red and blue synthetic images before saving a profile. Run again with the other profile to keep both in one state directory. Reconfiguring the same profile replaces its selection after the checks pass. Use `--offline` when all required archives, weights and projectors are already in the state directory. For a new model, add a model/projector pair and pinned URLs, byte counts and SHA-256 hashes to the catalog and manifest, extend the installer choices and validate the chat template and vision probes.

## Try it

Open [motion.json](examples/motion.json) in ComfyUI. It connects Text → Local Video Prompt → Preview as Text. The path assumes ComfyUI runs from its own root. Set an absolute image path on the ComfyUI host if needed. Choose the installed profile and queue once. [motion.api.json](examples/motion.api.json) contains the corresponding API graph for the prompt field of a POST to `/prompt`.

Connect `response` to a text encoder to use the generated prompt. Leave the system message empty for the [default direction](template.txt). Use one active Local Video Prompt per graph. Input paths must be available at submission for batching and prefetch. The resolver handles constants, primitive text and number nodes, supported switches and nodes implementing PREPARE_QUEUED_OUTPUTS. Preview-only graphs can resolve the image later. The optional MiniMax H3 loader gate expects the supported FolderBatch → ImageScaleToTotalPixels → first-frame chain and ResolutionSelector. Other graphs must order GPU-heavy work after the prompt themselves.

## Privacy and troubleshooting

Use trusted workflows and restrict ComfyUI access. The node reads server-side paths. ComfyUI history and saved outputs may contain paths, instructions, seeds and generated text. Setup downloads the selected public files. Inference uses a generated per-process key and a loopback port.

Private state defaults to `~/.local/share/comfyui-local-video-prompt`. Choose another private directory with `--state /absolute/path` and permissions 700. The ignored `.runtime/local-profile-path` points to profiles.json. The environment variable `LOCAL_VIDEO_PROFILES` overrides this pointer. Keep these files, model assets and response cache out of Git. Cache entries persist until removed. Stop ComfyUI before clearing the cache. A resume token reuses a matching stored request, while regenerate requests a fresh result.

For setup failures, check free VRAM, driver compatibility, file hashes and state permissions. A busy inference GPU can be locked by another session. For submission failures, verify the profile, image path and selection nodes. Truncated responses require a larger token budget.

## Migration and tests

Stock ComfyUI-Prompt-Prefetch is optional and can coexist in separate graphs. An older combined installation may already register LocalVideoPrompt and LocalLoaderGate. This extension defers to that installation to avoid duplicate queue hooks. To migrate, back up the old extension and its private profile file, restore its original remote-only registration or move the combined extension outside custom_nodes, configure this extension and restart. Keep any unrelated local changes. Legacy profile names desktop_2080, desktop_4060_batch and vast_16gb resolve to prefetch, batch and batch respectively unless explicitly configured.

Run `python -m unittest discover -s tests` on Linux with Pillow and local sockets available. The tests use synthetic data and require no model or GPU. The installer performs the separate CUDA integration check.

MIT license. Queue selection code derives from ComfyUI-Prompt-Prefetch. Third-party models and runtimes have their own terms.

### Adaptive prefetch

Select `adaptive_prefetch` with a separate-GPU prefetch profile. Set
`batch_size` to the desired number of future prompts (1–64). With 12,
the first request runs immediately and the warm model prepares up to 12
more. At four ready prompts or fewer, a refill can add up to eight.
Interrupted refills can resume on the next workflow. Only compatible
queued requests from the same group are eligible. A decoder integration
can call `coordinator.yield_to_decoder()` before acquiring the coordinator
lock to stop a refill at a request boundary or cancel startup. It must
also prevent new GPU loads until decoding finishes.

Adaptive mode retries transient startup failures twice, rechecking free
VRAM each time. Failed speculative requests remain eligible for a later
foreground attempt. Existing profile and local_prefetch modes retain
one-request lookahead. Batch profiles keep their existing behavior.

### Sharing a GPU with a decoder

An output extension can call `LocalVideoPrompt.reserve_decode_gpu(gpu_uuid)`
on the registered node class before starting a worker. Call the returned
release callback in a `finally` block, including if worker launch fails.
Cached prompts remain available while new inference on that GPU waits.
When a refill is interrupted and at least two thirds of the target is
already available, the next job skips a small top-up.

### Invalid responses during adaptive prefetch

With sampling enabled, an empty, truncated or reasoning-only response
gets one retry with a different, deterministic prompt seed. The sampler
seed and maximum output length stay unchanged. A decoder reservation or
cancellation can suppress the retry. If prefetch still fails, later queued
frames can continue and the deferred frame gets one foreground attempt.
The node rejects unfinished output. Logs identify the reason and token
count without recording the prompt. The resolved_seed output reports
the successful prompt seed, including on cache hits. Resume identity
continues to use the requested seed.
