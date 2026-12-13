#!/usr/bin/env bash
# Install the patched MLX worker into a dedicated persistent directory.
set -euo pipefail
[[ $# == 1 ]] || { echo "Usage: $0 RUNTIME_DIRECTORY" >&2; exit 2; }
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || { echo "Native arm64 macOS required" >&2; exit 2; }
script=$(cd "$(dirname "$0")" && pwd)
research=$(cd "$script/.." && pwd)
checkout=$(cd "$research/../.." && pwd)
revision=297e54fd105e974cdf401e5b4d20253a22c16f90
tree=2d27b248562b13057de1d33915ab0e3b91d11bc2
mkdir -p "$1"
runtime=$(cd "$1" && pwd)
source="$runtime/sglang"
venv="$runtime/sglang-mlx"
if [[ ! -e "$runtime/.diyrl-q35-mlx" ]]; then
    [[ -z $(ls -A "$runtime") ]] || { echo "Choose an empty directory for this installation" >&2; exit 2; }
    touch "$runtime/.diyrl-q35-mlx"
fi
if [[ ! -d "$source" ]]; then
    git clone --quiet --depth 1 --branch v0.5.23 \
        "${SGLANG_REPOSITORY:-https://github.com/sgl-project/sglang.git}" "$source"
fi
refuse_source() {
    echo "Cannot upgrade this source checkout: $1" >&2
    echo "Keep local work by moving $source to a new backup path, then rerun this installer." >&2
    exit 1
}
[[ $(git -C "$source" rev-parse HEAD) == "$revision" ]] || refuse_source "unexpected upstream revision"
git -C "$source" diff --quiet -- . ':(exclude)python/pyproject.toml' || refuse_source "locally edited engine source"

# Construct the patch stack in a private index. A failed or interrupted apply
# leaves the serving checkout intact. Recognize prefixes of the old installer’s
# stack so an interrupted legacy setup can resume safely.
scratch=$(mktemp -d "$runtime/.prepare.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
prepare() { GIT_INDEX_FILE="$scratch/index" git -C "$source" "$@"; }
prepare read-tree HEAD
current=$(git -C "$source" write-tree)
known=0
for patch in "$research"/sglang-0.5.23-prerequisites.patch "$research"/sglang-0[1-8]-*.patch "$script/mac-openai.patch"; do
    if [[ $(prepare write-tree) == "$current" ]]; then known=1; fi
    prepare apply --cached "$patch"
done
[[ $(prepare write-tree) == "$tree" ]] || refuse_source "patch files do not produce the pinned tree"
if [[ "$current" != "$tree" && "$known" != 1 ]]; then refuse_source "unrecognized staged changes"; fi

# The editable package projects the Apple metadata onto pyproject.toml.
# Accept only the upstream original, previous projection, or current projection.
project=python/pyproject.toml
apple=python/pyproject_other.toml
[[ -f "$source/$project" && ! -L "$source/$project" ]] || refuse_source "unexpected pyproject.toml"
blob=$(git -C "$source" hash-object "$project" 2>/dev/null) || refuse_source "unreadable pyproject.toml"
if [[ "$blob" != "$(git -C "$source" rev-parse "HEAD:$project")" &&
      "$blob" != "$(git -C "$source" rev-parse "HEAD:$apple")" &&
      "$blob" != "$(git -C "$source" rev-parse "$tree:$apple")" ]]; then
    refuse_source "locally edited pyproject.toml"
fi
if [[ "$current" != "$tree" ]]; then git -C "$source" read-tree -m -u "$current" "$tree"; fi
cp "$source/$apple" "$scratch/pyproject.toml"
mv "$scratch/pyproject.toml" "$source/$project"
if [[ ! -x "$venv/bin/python" ]]; then uv venv --python 3.12.13 "$venv"; fi
python="$venv/bin/python"
[[ $("$python" -c "import platform; print(platform.python_version())") == 3.12.13 ]]
uv pip install --python "$python" --no-deps --require-hashes --only-binary=:all: \
    -r "$research/compatibility-mac-generation.txt"
SGLANG_BUILD_RUST_EXTS=none SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=0.5.23 \
    uv pip install --python "$python" --no-deps --build-constraints "$script/mac-build.txt" \
        -e "$source/python" -e "$checkout"
uv pip check --python "$python"
PYTHONNOUSERSITE=1 SGLANG_USE_MLX=1 SGLANG_PLUGINS=diyrl_mlx \
    SGLANG_MLX_HYBRID_PROMPT_ONLY=1 SGLANG_MLX_HYBRID_PREFILL_STEP=64 \
    SGLANG_MLX_HYBRID_SINGLE_ROW_DECODE=0 SGLANG_MLX_QWEN35_ROW_SDPA=1 \
    SGLANG_MLX_QWEN35_DECODE_WIDTH=16 SGLANG_MLX_USE_CUSTOM_ROPE=0 \
    "$python" "$script/verify.py" mac --source "$source"
printf 'SGLANG_SOURCE=%q\nSGLANG_PYTHON=%q\n' "$source" "$python"
