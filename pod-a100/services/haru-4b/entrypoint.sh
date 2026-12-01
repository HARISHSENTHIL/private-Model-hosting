#!/usr/bin/env bash
set -Eeuo pipefail

: "${INTERNAL_API_KEY:?INTERNAL_API_KEY must be set}"

# Runs vLLM-Omni's own realtime-duplex OpenAI-Realtime-style WebSocket API
# directly (ws://<host>:8000/v1/realtime?duplex=1 once up), NOT haru.server's
# aiohttp browser demo - that demo has no multi-session concurrency story and
# was not what was chosen for this deployment (see ../../README.md). If a
# browser demo UI is wanted later, run `python -m haru.server --backend vllm
# --vllm-url http://127.0.0.1:8000` as a second, separate process/container
# pointed at this one; it is not started here.
#
# --gpu-memory-utilization is deliberately conservative, below vLLM's own
# default, because this GPU is shared with ditto-talkinghead on this
# single-GPU pod - see docker-compose.yml's comment on device_ids for the
# same co-tenancy caveat this repo already documents for
# LUSTIFY/Hunyuan3D-2 sharing GPU2 on the other node (docs/ARCHITECTURE.md).
# Confirm real headroom with nvidia-smi under concurrent load before trusting
# this default.
HARU_GPU_MEMORY_UTILIZATION="${HARU_GPU_MEMORY_UTILIZATION:-0.5}"

# haru_vllm.deploy prints the --deploy-config JSON this model's serving
# recipe needs (max_sessions, max_num_seqs, etc. per haru_vllm/README.md
# upstream). Whether that module accepts CLI flags at all was not confirmed
# against a real build of this image - check
# `python3 -m haru_vllm.deploy --help` in the built image before relying on
# HARU_DEPLOY_CONFIG_ARGS for anything.
HARU_DEPLOY_CONFIG_ARGS="${HARU_DEPLOY_CONFIG_ARGS:-}"

exec vllm serve higurashi-ai/Haru-4B \
    --omni \
    --revision 8d6e83bcd3701a76fc27a764965665da1df7da78 \
    --deploy-config "$(python3 -m haru_vllm.deploy ${HARU_DEPLOY_CONFIG_ARGS})" \
    --host 0.0.0.0 \
    --port 8000 \
    --api-key "${INTERNAL_API_KEY}" \
    --gpu-memory-utilization "${HARU_GPU_MEMORY_UTILIZATION}"
