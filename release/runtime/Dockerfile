ARG SLIME_IMAGE=diyrl-slime-gb10:832e501f
FROM ${SLIME_IMAGE}

ARG DIYRL_SOURCE_URL=https://github.com/maziars/DIYRL
LABEL org.opencontainers.image.source=${DIYRL_SOURCE_URL} \
      org.opencontainers.image.title="DIYRL DGX Spark trainer"

COPY requirements-arm64.txt /tmp/diyrl-requirements.txt
RUN test "$(uname -m)" = aarch64 \
    && MAKEFLAGS=-l4 PIP_CONSTRAINT= PIP_INDEX_URL=https://pypi.org/simple PIP_EXTRA_INDEX_URL= \
       python3 -m pip install --no-cache-dir --no-build-isolation --no-deps \
        --require-hashes -r /tmp/diyrl-requirements.txt \
    && rm /tmp/diyrl-requirements.txt

# TextWorld's setup.sh fetches the Inform7 compiler. ALFWorld uses PDDL, whose
# native planner is provided by fast-downward-textworld.
RUN curl -fsSL https://files.pythonhosted.org/packages/12/af/ead0ff17714d137a45f1a695742b7bc4bcbb4e71170b721308b53bc12f7d/textworld-1.7.0.tar.gz -o /tmp/textworld.tar.gz \
    && echo '5c40c33db55340508f3912331cace6789d494522f5948c9ddeafa4f27d4fcb9d  /tmp/textworld.tar.gz' | sha256sum -c - \
    && tar -xzf /tmp/textworld.tar.gz -C /tmp \
    && printf '#!/bin/sh\nexit 0\n' > /tmp/textworld-1.7.0/setup.sh \
    && PIP_CONSTRAINT= python3 -m pip install --no-cache-dir --no-build-isolation --no-deps /tmp/textworld-1.7.0 \
    && rm -rf /tmp/textworld-1.7.0 /tmp/textworld.tar.gz

# Slime builds Megatron under /root. Its editable installation does not make
# the training package accessible to ordinary container users.
RUN test "$(git -C /root/src/Megatron-LM rev-parse HEAD)" = 1dcf0dafa884ad52ffb243625717a3471643e087 \
    && cp -a /root/src/Megatron-LM /opt/diyrl-megatron \
    && rm -rf /opt/diyrl-megatron/.git \
    && printf '%s\n' /opt/diyrl-megatron > "$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/diyrl-megatron.pth"

# Apply the three Python compatibility edits used by the qualified GB10 trainer.
RUN --mount=type=bind,source=gb10-runtime.patch,target=/tmp/gb10-runtime.patch <<'SH'
set -eu
cd "$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
sha256sum --check <<'INPUTS'
caf63f8f802e7ff49ee44d54b5cb4e2836b71b8917a3473a717a041f6eec4138  sglang/srt/layers/attention/vision.py
58bebcb7c60685cfa2eb41c50d4fdb961b765418d4f1d9cb530d3ef95312825d  transformer_engine/pytorch/attention/dot_product_attention/utils.py
685920aa759123cbc5f047802f816f218df774d56d21b50c93578cdffc47f9fb  torch_memory_saver/entrypoint.py
INPUTS
git apply --no-index /tmp/gb10-runtime.patch
sha256sum --check <<'OUTPUTS'
cf524fc4e737d80f080b6e6fae944a2cdd354717562f197e6911ba7b2e4bffd7  sglang/srt/layers/attention/vision.py
1c9232e0e9852f928ea1a16504076b04721967a0d41208a0f9e1d7390b8ecf6a  transformer_engine/pytorch/attention/dot_product_attention/utils.py
58c231ab38339d54b379d007dc047b12b098d708fd14ef5e33023ae3e79fdc72  torch_memory_saver/entrypoint.py
OUTPUTS

kernel_build=/root/src/sglang/sgl-kernel/CMakeLists.txt
echo "570c76d3ee0a2d44628d1b4f77364f673023cbe094dabcc1ca229f398015d63f  $kernel_build" | sha256sum -c -
sed -i '1i# Modified by the Slime GB10 build to compile SGLang kernels for DGX Spark.' "$kernel_build"

slime_build=/root/slime/docker/Dockerfile.gb10
grep -Fxq 'ARG MEGATRON_COMMIT=1dcf0dafa884ad52ffb243625717a3471643e087' "$slime_build"
sed -i '1i# Modified by the maziars Slime fork to select the Megatron-LM revision for DGX Spark.' "$slime_build"

for megatron in /root/src/Megatron-LM /opt/diyrl-megatron; do
    rotary="$megatron/megatron/core/models/common/embeddings/rotary_pos_embedding.py"
    echo "aef1391fd2da1a4aa9b739190191fceeba1b371f861376047db980e6c6a43d56  $rotary" | sha256sum -c -
    sed -i '/^class MultimodalRotaryEmbedding/i# Modified by Slime to handle packed sequences in multimodal rotary embeddings.' "$rotary"
done
SH

COPY text-sources.md /usr/share/doc/diyrl-trainer/text-sources.md
COPY Dockerfile requirements-arm64.txt gb10-runtime.patch native-sources.patch build-native.sh build-trainer.sh docker-bake.hcl package-text-sources.py /usr/share/doc/diyrl-trainer/build/
RUN cd /usr/share/doc/diyrl-trainer \
    && python3 build/package-text-sources.py /usr/share/doc/diyrl-trainer build/requirements-arm64.txt

ENV PYTHONPATH=/opt/diyrl-megatron
WORKDIR /opt/DIYRL
