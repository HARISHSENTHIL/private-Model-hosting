# Haru-4B served via vLLM-Omni's realtime-duplex backend (NOT haru.server's
# own aiohttp browser demo - see entrypoint.sh and ../../README.md for why).
# Reuses the exact official vLLM-Omni 0.32.0 image this repo already pins for
# Qwen Image 2.1 (../../../services/image-qwen/Dockerfile) since haru_vllm's
# own README (read 2026-12-01) states it was tested specifically against
# vllm==0.32.0 + vllm-omni==0.32.0 - not a guess, matching versions.
FROM vllm/vllm-omni:v0.32.0@sha256:f713b909f16cf8c7901f17c3aee3f471cbee5fbde5603b7dbe2631630887d7c2

# Pins the higurashi-ai/Haru GitHub CODE repo at main's current HEAD (resolved
# via `git ls-remote https://github.com/higurashi-ai/Haru HEAD` on
# 2026-12-01) - this repo has no version tags to pin to instead, same
# situation as Hunyuan3D-2's serving code
# (../../../services/hunyuan3d-2/Dockerfile).
ARG HARU_GIT_REF=7fe6b7665f8bf035998f401f8cb779fbe53f2751

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Defensive: the upstream vllm-omni image is not guaranteed to ship git.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ARG HARU_GIT_REF
WORKDIR /opt/haru
RUN git clone https://github.com/higurashi-ai/Haru.git . \
    && git checkout "${HARU_GIT_REF}" \
    && test "$(git rev-parse HEAD)" = "${HARU_GIT_REF}" \
    && pip install -e ./haru -e ./haru_vllm

COPY entrypoint.sh /opt/private-model-hosting/entrypoint.sh
RUN chmod 0555 /opt/private-model-hosting/entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["/opt/private-model-hosting/entrypoint.sh"]
