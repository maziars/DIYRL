# Qwen3.5 prefix-cache serving runtimes

## Native Mac Studio worker

On an Apple Silicon Mac with Git and uv, run this from the DIYRL checkout. Allow uv to install CPython 3.12.13 if it is absent. Use a persistent directory owned by the worker user.

```bash
runtime="$HOME/diyrl-runtimes/qwen35-mlx"
bash experiments/qwen35_mlx/serving-runtime/install-mac.sh "$runtime"
export SGLANG_SOURCE="$runtime/sglang"
export SGLANG_PYTHON="$runtime/sglang-mlx/bin/python"
```

The installer clones SGLang v0.5.23, verifies its commit, applies the nine engine patches followed by one Apple packaging patch, and checks the entire staged Git tree. The packaging patch uses the same OpenAI SDK 2.8.0 pin as upstream's main package definition. The original Apple pin of 2.6.1 could not import the Responses handler. It then selects upstream's macOS package definition and installs SGLang and the current DIYRL checkout in editable mode. Keep both checkouts in place while using the worker. The 150 dependency versions have hashes for the Apple Silicon wheels and the direct build tools have pinned versions. Startup checks import the Qwen3.5 MLX runner and plugin, evaluate the complete inference extra and read the canonical-prefix and fixed-width settings. It upgrades the exact previous DIYRL-managed source tree and venv on reinstallation, including partially applied legacy patch stacks. It builds new patches in a private Git index before updating the checkout. An unexpected local edit to the source or projected package metadata stops the install with a recovery instruction. The verifier imports the Responses handler alongside the MLX runner. `SGLANG_REPOSITORY` accepts a local clone containing the pinned tag. With cached wheels and a local Git source, `UV_OFFLINE=1` supports an offline install. [Wheel lock](../compatibility-mac-generation.txt) · [Installer](install-mac.sh)


For a dedicated 16-slot server, set `MODEL_PATH` to the local BF16 checkpoint. The Studio's highest measured ALFWorld replay throughput used a 512-token prefill block. A 256-token block can reuse shorter prefixes. Keep the chosen block fixed for the run. [Launch and in-place refresh](../serving.md)

```bash
"$SGLANG_PYTHON" -m diyrl.generation.qwen35_serving \
  --backend mlx --model-path "$MODEL_PATH" --weight-version base --prefill-block 512 \
  --slots 16 --context-length 34816 --max-total-tokens 160000
```

The ALFWorld environment worker uses its own dependency set and interpreter. [Environment install](../../../docs/training-reference.md#run-alfworld-environments-on-a-mac)

## CUDA 0.5.9 text-serving image

Build on a Spark with NVIDIA Container Toolkit. The build context contains the CUDA cache patch. The bind mount gives the process the current DIYRL launcher from this checkout. Point `MODEL_PATH` at the unpacked, original BF16 checkpoint directory on the Spark. Port 30000 is exposed on loopback.

```bash
exp=experiments/qwen35_mlx
image=diyrl-q35-serve:guarded-0.5.9
docker build -f "$exp/serving-runtime/Dockerfile.cuda059" -t "$image" "$exp"
docker run --rm --network none --entrypoint python3 "$image" -m pip check
docker run --rm --network none --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=none -i --entrypoint python3 "$image" \
  - cuda-guarded < "$exp/serving-runtime/verify.py"
docker run --rm --gpus all --shm-size 4g -p 127.0.0.1:30000:30000 \
  -v "$MODEL_PATH:/model:ro" -v "$PWD:/diyrl:ro" -w /diyrl --entrypoint python3 "$image" \
  -m diyrl.generation.qwen35_serving --backend cuda --cuda-kernels standard --model-path /model --weight-version base \
  --prefill-block 512 --slots 16 --context-length 36864 --max-total-tokens 80000 --host 0.0.0.0
```

The build pins a public 0.5.9 Linux ARM64 manifest, the unmodified upstream cache-file digest, the canonical-cache patch, and six wheels. SGLang pins CUDA Python 12.9. Torch 2.9.1+cu130 pins cuBLAS 13.0.0.19, cuDNN 9.13.0.50, NCCL 2.27.7 and cuSPARSELt 0.8.0. The latter's wheel requires an architecture-tag correction and its native binary remains identical. PyTorch 2.9.1+cu130 reports a compiled compute capability range through 12.0. The physical GB10 reports 12.1. These tests exercised the text-serving paths on that hardware. The target image checks the full package set. The native verifier checks the 163-package text-serving closure, the CUDA, Triton, FlashInfer and hybrid-model imports, and the actual patched class. The verifier uses the NVIDIA runtime to expose the driver libraries with zero visible GPUs. [Image recipe](Dockerfile.cuda059) · [Wheel lock](cuda059-wheels.txt)


Qwen3.5-4B's checkpoint advertises a vision encoder. The pinned Torch/cuDNN combination has a known 3D-convolution issue, and SGLang refuses to start that combination in multimodal mode. The text-serving profile explicitly selects `--no-enable-multimodal`. A one-line CLI patch exposes SGLang's existing `enable_multimodal=False` setting and preserves its automatic and explicitly enabled vision modes, including the cuDNN compatibility check. The server processes text token IDs and observations. A rollout that sends screenshots as image tensors needs a separately qualified vision runtime. [Text-only CLI change](cuda059-text-only.patch) · [PyTorch issue](https://github.com/pytorch/pytorch/issues/168167)

With deterministic CUDA sampling, an omitted `sampling_seed` defaults to 42. Stochastic GRPO samples from one prompt need distinct per-request seeds. Single-row and multi-row cache agreement must be checked through the live numeric gate, and a Slime trainer with co-located engines additionally requires model-specific phase swap and weight publication. [Serving consistency checks](../serving.md#check-your-serving-settings)
