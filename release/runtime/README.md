# Build the DGX Spark trainer

DIYRL mounts its Git checkout, including pinned Dressage and Slime submodules, into a Linux ARM64 trainer. The image supplies CUDA, GB10 kernels, Megatron, SGLang, Ray and the ALFWorld PDDL runtime. The reference hardware used DGX OS 7.5.0, NVIDIA driver 580.173.02, compute capability 12.1 and NVIDIA Container Toolkit 1.19.1. A generating Mac uses its own native runtime. Qwen3.5-4B also needs the guarded CUDA serving image on each generating Spark. [Serving runtime setup](../../experiments/qwen35_mlx/serving-runtime/README.md)

## Build on a Spark

Use a Git clone on an ARM64 Spark with Docker Engine, Buildx with Bake and NVIDIA Container Toolkit. A Git clone supplies the exact Slime gitlink that the build script checks. Docker needs access to the public NVIDIA container registry, GitHub and package repositories. The source build uses a named `docker-container` builder. We used Docker Engine 29.2.1, Buildx 0.31.1 and BuildKit 0.35.2 on DGX Spark.

For v0.2.0, a clean, uncached ARM64 trainer build and local Docker image load took **41 min 07 s**. Docker reported **26.7 GiB** for the loaded image. During the earlier v0.1.0 build, host SSD usage peaked **51.4 GiB** above its starting level in 15-second samples, with NVIDIA layers already present. Allow space for the builder cache, the loaded image, model weights and training checkpoints. The earlier Qwen3.5 CUDA sidecar build and package verification took **8 min 20 s** separately. [Source qualification](https://github.com/maziars/DIYRL/releases/tag/v0.2.0)

```bash
git submodule sync --recursive
git submodule update --init upstream/dressage upstream/slime
export BUILDX_BUILDER=diyrl-build
docker buildx inspect "$BUILDX_BUILDER" >/dev/null 2>&1 || docker buildx create --name "$BUILDX_BUILDER" --driver docker-container
export TRAINER_IMAGE=diyrl-trainer:gb10-source
release/runtime/build-trainer.sh
docker image inspect --format '{{.Id}}' "$TRAINER_IMAGE"
```

The script builds Slime's pinned GB10 native stage and the DIYRL application stage in one Buildx invocation, then loads the finished image into the local Docker daemon. Bake gets read access to a temporary directory containing the pinned Slime source. `--print` inspects the build graph, `--check` checks the Dockerfiles and `--no-cache` rebuilds the layers. Record the local image ID for each run. If building from a different repository, set `DIYRL_SOURCE_URL` to its public HTTPS URL to identify it on the image. [Build graph](docker-bake.hcl)

The recipe pins the NGC base by digest, the 28 native Python dependency versions, the NVTX headers and the application packages. Ubuntu resolves its build packages at build time. Different build dates can produce different image IDs. [Native source pins](native-sources.patch) · [Application package hashes](requirements-arm64.txt) · [NVIDIA base image](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/vllm/26.03-py3)

For two learners, save the built image and load that archive on the other Spark. Set `SECOND_SPARK` to a reachable SSH hostname. Confirm that both local image IDs match. The checkout and submodules need to be present on both learners.

```bash
set -o pipefail
docker image save "$TRAINER_IMAGE" | ssh "$SECOND_SPARK" docker image load
```

### Native source inputs

The Slime gitlink pins the base image digest and native build order. Bake passes the qualified NVIDIA Megatron-LM revision through the upstream build argument. The raw HF exporter does not use the optional Megatron Bridge fork, which is omitted. The converter uses the independent mbridge package. DIYRL applies its native patch before the Docker build and verifies the expected installed GB10 source files before applying its application patch.

| Input | Revision |
|---|---|
| [Dressage](https://github.com/Accio-Lab/Dressage/tree/3e3142fe8ea07e4504c3b20a936a4c201a3de44c) | `3e3142fe8ea07e4504c3b20a936a4c201a3de44c` |
| [Slime GB10 Dockerfile](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/docker/Dockerfile.gb10) | `fb42ae456fac8166afb604f13b30d22bb3c75053` |
| NVIDIA vLLM 26.03 base | `sha256:13e327dad79e6e417f6687fec2ba76b0386d597082ec0ee003c1e964ec6ad0e7` |
| [Megatron-LM](https://github.com/NVIDIA/Megatron-LM/tree/1dcf0dafa884ad52ffb243625717a3471643e087) | `1dcf0dafa884ad52ffb243625717a3471643e087` |
| [Transformer Engine](https://github.com/NVIDIA/TransformerEngine/tree/769ed778341a32c8c593fda391700c0a80f65f1f) | `769ed778341a32c8c593fda391700c0a80f65f1f` |

## Verify the installed image

On each Spark, set `TRAINER_IMAGE` to the locally built tag and initialize both submodules in the mounted checkout. The GPU check runs a 16-token packed BF16 attention forward and backward pass with 256-wide Qwen3.5 heads, using Megatron's FlashAttention backend selection. [First run](../../README.md#first-run)

```bash
docker run --rm --pull=never --network none --gpus all \
  --user 1000:1000 -e HOME=/tmp \
  --mount "type=bind,src=$PWD,dst=/opt/DIYRL,readonly" \
  --entrypoint python3 "$TRAINER_IMAGE" \
  /opt/DIYRL/release/runtime/verify.py --checkout /opt/DIYRL --gpu
```

To check imports with the GPU hidden, replace `--gpus all` with `--runtime nvidia -e NVIDIA_VISIBLE_DEVICES=none` and omit `--gpu`. The verifier checks package versions, all three GB10 patches, the GDN source, native runtime imports and the origins of the mounted projects. An ALFWorld update and optimizer resume exercise additional paths. [Qualification recipes](../../README.md)


## When to rebuild

| What you changed | What to do |
|---|---|
| Recipes, prompts, or compatible Python code in the mounted DIYRL, Dressage or Slime checkout | Start a new run with that checkout and the existing trainer image. |
| Trainer Dockerfile, Python package lock, native build inputs or GB10 patches | Rerun the trainer builder. Bake can reuse unchanged layers. Verify the resulting image and copy it to every learner. |
| NVIDIA base, CUDA, PyTorch, the Slime native gitlink or a Megatron extension | Update the corresponding pins, rebuild the trainer, check CUDA forward/backward and exercise checkpoint save and resume. |
| MLX installer, its locks or Mac serving patches | Build a new Mac runtime from the release checkout and point the generation worker at its interpreter. |
| Qwen3.5 CUDA sidecar Dockerfile, native dependency lock or serving patches | Rebuild the sidecar image and verify it on each Spark that serves Qwen3.5. |

Save `git rev-parse HEAD` and `docker image inspect --format '{{.Id}}' "$TRAINER_IMAGE"` with comparisons. A local tag can point to different image IDs after a rebuild. [ALFWorld checks](../../docs/qualification.md) · [Mac and Qwen3.5 sidecar builds](../../experiments/qwen35_mlx/serving-runtime/README.md)

## Inventory packages and notices

The image includes source archives and their notices for the ALFWorld planner and Jericho/Frotz, and build input files under `/usr/share/doc/diyrl-trainer`. Run the inventory tool against the built tag to record installed package versions and available license files. [Redistribution and source details](text-sources.md) · [Application dependency hashes](requirements-arm64.txt)

```bash
mkdir -p results
python3 release/runtime/inventory.py "$TRAINER_IMAGE" > results/trainer-inventory.json
```
