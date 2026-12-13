# syntax=docker/dockerfile:1

ARG BASE_IMAGE_VERSION=latest
FROM --platform=$BUILDPLATFORM ghcr.io/music-assistant/base:$BASE_IMAGE_VERSION AS cliairplay-download

ARG CLIAIRPLAY_VERSION=v0.5.27
ARG CLIAIRPLAY_CHECKSUMS_SHA256=ddcca9211c6cb158f15caa34497728e9552052973a188041d86f5165cd48f437
ARG TARGETARCH

RUN set -eu \
    && case "$TARGETARCH" in \
        amd64) CLIAIRPLAY_ARCH="x86_64" ;; \
        arm64) CLIAIRPLAY_ARCH="aarch64" ;; \
        *) echo "Unsupported cliairplay architecture: $TARGETARCH" >&2; exit 1 ;; \
    esac \
    && CLIAIRPLAY_BINARY="cliairplay-linux-${CLIAIRPLAY_ARCH}" \
    && RELEASE_URL="https://github.com/music-assistant/airplay-cli/releases/download/${CLIAIRPLAY_VERSION}" \
    && wget -q "${RELEASE_URL}/SHA256SUMS" -O /tmp/SHA256SUMS \
    && wget -q "${RELEASE_URL}/${CLIAIRPLAY_BINARY}" -O "/tmp/${CLIAIRPLAY_BINARY}" \
    && echo "${CLIAIRPLAY_CHECKSUMS_SHA256}  /tmp/SHA256SUMS" | sha256sum --check - \
    && mkdir -p /cliairplay \
    && mv "/tmp/${CLIAIRPLAY_BINARY}" "/cliairplay/${CLIAIRPLAY_BINARY}" \
    && awk -v filename="$CLIAIRPLAY_BINARY" \
        '$2 == filename || $2 == "*" filename' \
        /tmp/SHA256SUMS > /tmp/cliairplay.sha256 \
    && test "$(wc -l < /tmp/cliairplay.sha256)" -eq 1 \
    && (cd /cliairplay && sha256sum --check /tmp/cliairplay.sha256) \
    && chmod 755 "/cliairplay/${CLIAIRPLAY_BINARY}" \
    && rm /tmp/SHA256SUMS /tmp/cliairplay.sha256

FROM scratch AS cliairplay
COPY --from=cliairplay-download /cliairplay /cliairplay

FROM ghcr.io/music-assistant/base:$BASE_IMAGE_VERSION AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN apt-get update && \
    apt-get install -y --no-install-recommends git gcc g++ && \
    rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/app/venv
RUN uv venv $VIRTUAL_ENV

WORKDIR /src
COPY requirements_all.txt pyproject.toml MANIFEST.in README.md LICENSE ./
COPY music_assistant ./music_assistant

ENV URLLIB3_NO_OVERRIDE=1
RUN uv pip install \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    --no-binary urllib3-future \
    -r requirements_all.txt \
    "onnxruntime>=1.20.0" \
    "onnx>=1.17.0" \
    "onnxscript>=0.2.0"

# Match PyAV wheel to base image FFmpeg
RUN REQUIRED_VERSION=$($VIRTUAL_ENV/bin/python -c "import importlib.metadata; print(importlib.metadata.version('av'))") && \
    WHEEL_VERSION=$(ls /usr/local/share/pyav-wheels/av*.whl | grep -oP 'av-\K[0-9.]+') && \
    if [ "$REQUIRED_VERSION" = "$WHEEL_VERSION" ]; then \
      uv pip install --force-reinstall --no-deps /usr/local/share/pyav-wheels/av*.whl; \
    fi

# Install music-assistant-lite (including [ml-export] for one-shot ONNX export on first run)
RUN uv pip install \
    --no-cache \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    ".[ml-export]"

# Pre-export the CLAP 2023 audio encoder and Beat This! to ONNX at build time, in
# a throwaway process, so the running server never downloads a PyTorch checkpoint
# or loads torch (not even once, on first analysis).
ENV MA_ONNX_MODELS_DIR=/app/onnx-models
RUN mkdir -p "$MA_ONNX_MODELS_DIR" \
    && HF_HOME=/tmp/hf-export $VIRTUAL_ENV/bin/python -m music_assistant.helpers.onnx_export \
        clap_2023 --out "$MA_ONNX_MODELS_DIR/clap_2023_audio.onnx" \
        --meta "$MA_ONNX_MODELS_DIR/clap_2023_meta.json" \
    && HF_HOME=/tmp/hf-export TORCH_HOME=/tmp/torch-export $VIRTUAL_ENV/bin/python -m music_assistant.helpers.onnx_export \
        beat_this --out "$MA_ONNX_MODELS_DIR/beat_this_small0.onnx" --checkpoint small0 \
    && rm -rf /tmp/hf-export /tmp/torch-export /root/.cache \
    && ls -la "$MA_ONNX_MODELS_DIR"

COPY --from=cliairplay /cliairplay /tmp/cliairplay
RUN SITE_PACKAGES="$("$VIRTUAL_ENV/bin/python" -c \
        'import sysconfig; print(sysconfig.get_path("purelib"))')" \
    && CLIAIRPLAY_BIN_DIR="${SITE_PACKAGES}/music_assistant/providers/airplay/bin" \
    && mkdir -p "$CLIAIRPLAY_BIN_DIR" \
    && mv /tmp/cliairplay/* "$CLIAIRPLAY_BIN_DIR/" \
    && rmdir /tmp/cliairplay \
    && "$CLIAIRPLAY_BIN_DIR"/cliairplay-linux-* --check

RUN $VIRTUAL_ENV/bin/python -m compileall -q $VIRTUAL_ENV/lib/python*/site-packages/music_assistant

ARG BUILD_VERSION=edge
RUN printf '{"version": "%s", "revision": "lite", "wheel_sha256": ""}\n' "$BUILD_VERSION" > /app/build_info.json

RUN chmod -R 777 /app \
    && chmod 755 \
        "$VIRTUAL_ENV"/lib/python*/site-packages/music_assistant/providers/airplay/bin/cliairplay-linux-*

##################################################################################################

FROM ghcr.io/music-assistant/base:$BASE_IMAGE_VERSION

ENV VIRTUAL_ENV=/app/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
ENV MA_ONNX_MODELS_DIR=/app/onnx-models

RUN apt-get update \
    && apt-get install -y --no-install-recommends tini jq \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app /app
RUN chmod 777 /app

ARG BUILD_VERSION=edge
ARG TARGETPLATFORM
LABEL \
    org.opencontainers.image.title="Music Assistant Lite" \
    org.opencontainers.image.description="Low-RAM Music Assistant Server with ONNX Runtime and short-lived ML workers." \
    org.opencontainers.image.source="https://github.com/jarnedel-homelab/music-assistant-lite" \
    io.hass.version="${BUILD_VERSION}" \
    io.hass.type="addon" \
    io.hass.name="Music Assistant Lite" \
    io.hass.platform="${TARGETPLATFORM}"

VOLUME [ "/data" ]
EXPOSE 8095

WORKDIR $VIRTUAL_ENV

RUN printf '#!/bin/sh\n\
set -eu\n\
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"\n\
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"\n\
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"\n\
for path in /usr/lib/*/libjemalloc.so.2; do\n\
    [ -f "$path" ] && export LD_PRELOAD="$path" MALLOC_CONF="background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:1000,narenas:2" && break\n\
done\n\
EXTRA_ARGS=""\n\
if [ -f /data/options.json ]; then\n\
    LOG_LEVEL=$(jq -r ".log_level // empty" /data/options.json 2>/dev/null || true)\n\
    SAFE_MODE=$(jq -r ".safe_mode // false" /data/options.json 2>/dev/null || true)\n\
    [ -n "$LOG_LEVEL" ] && EXTRA_ARGS="$EXTRA_ARGS --log-level $LOG_LEVEL"\n\
    [ "$SAFE_MODE" = "true" ] && EXTRA_ARGS="$EXTRA_ARGS --safe-mode"\n\
fi\n\
# shellcheck disable=SC2086\n\
exec mass --data-dir /data --cache-dir /data/.cache $EXTRA_ARGS "$@"\n' > /usr/local/bin/entrypoint.sh && chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/bin/tini", "-s", "--", "/usr/local/bin/entrypoint.sh"]
