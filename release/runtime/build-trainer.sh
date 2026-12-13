#!/usr/bin/env bash
set -euo pipefail

target=trainer
if [[ ${1:-} == --native-only ]]; then
    target=native
    shift
fi

usage() {
    echo "Usage: $(basename "$0") [--check | --print | --no-cache]" >&2
    echo "Set TRAINER_IMAGE for the trainer tag and BUILDX_BUILDER to select a builder." >&2
}
if (( $# > 1 )); then usage; exit 2; fi
case "${1:-}" in
    ''|--check|--print|--no-cache) ;;
    -h|--help) usage; exit 0 ;;
    *) usage; exit 2 ;;
esac

runtime_dir=$(cd "$(dirname "$0")" && pwd)
cd "$runtime_dir"
checkout=$(git rev-parse --show-toplevel)
slime_revision=832e501fceea78ae5476be2d598b42491f639d51
test "$(git rev-parse HEAD:upstream/slime)" = "$slime_revision"
if ! git -C "$checkout/upstream/slime" cat-file -e "$slime_revision^{commit}" 2>/dev/null; then
    echo "Initialize Slime with git submodule update --init upstream/slime." >&2
    exit 1
fi
native_context=$(mktemp -d)
trap 'rm -rf "$native_context"' EXIT
git -C "$checkout/upstream/slime" archive "$slime_revision" | tar -x -C "$native_context"
(cd "$native_context" && git apply --no-index "$runtime_dir/native-sources.patch")

image=${TRAINER_IMAGE:-diyrl-trainer:gb10-source}
if [[ $target == native ]]; then
    image="diyrl-slime-gb10:${slime_revision:0:8}"
fi
docker buildx bake --file docker-bake.hcl --allow "fs.read=$native_context" \
    --set "native.context=$native_context" --set "$target.tags=$image" \
    --set "$target.output=type=docker" "$@" "$target"
