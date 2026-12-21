#!/usr/bin/env bash
set -Eeuo pipefail

pod_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${pod_root}"

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

warn() {
    echo "WARNING: $*" >&2
}

command -v docker >/dev/null || fail "docker is not installed"
docker compose version >/dev/null || fail "Docker Compose v2 is not available"
command -v nvidia-smi >/dev/null || fail "nvidia-smi is not installed"
[[ -f .env ]] || fail ".env is missing; copy .env.example first"

set -a
# shellcheck disable=SC1091
source .env
set +a

: "${INTERNAL_API_KEY:?INTERNAL_API_KEY is missing from .env}"
: "${MODEL_CACHE_DIR:?MODEL_CACHE_DIR is missing from .env}"

(( ${#INTERNAL_API_KEY} >= 32 )) || fail "INTERNAL_API_KEY must be at least 32 characters"
[[ "${MODEL_CACHE_DIR}" = /* ]] || fail "MODEL_CACHE_DIR must be an absolute path"

if mode=$(stat -c '%a' .env 2>/dev/null); then
    [[ "${mode}" = "600" ]] || warn ".env permissions are ${mode}; run chmod 600 .env"
elif mode=$(stat -f '%Lp' .env 2>/dev/null); then
    [[ "${mode}" = "600" ]] || warn ".env permissions are ${mode}; run chmod 600 .env"
fi

# This pod is one GPU, not the root repo's four - do not raise this to match
# scripts/preflight.sh in the repo root; that script is for the other node.
gpu_count=$(nvidia-smi -L | wc -l | tr -d ' ')
(( gpu_count >= 1 )) || fail "no NVIDIA GPU is visible to Docker"
(( gpu_count == 1 )) || warn "found ${gpu_count} GPUs; both services here pin device_ids: [\"0\"] and will only ever use the first one"

reported_cuda=$(nvidia-smi | awk -F'CUDA Version: ' '/CUDA Version:/{split($2,a," "); print a[1]; exit}')
if [[ -n "${reported_cuda}" ]] && ! awk -v version="${reported_cuda}" 'BEGIN { exit !(version + 0 >= 13.0) }'; then
    warn "driver reports CUDA ${reported_cuda}; haru-4b's vLLM-Omni 0.32 image requires a CUDA 13-compatible driver (same requirement as image-qwen in the repo root)"
fi

install -d -m 0750 \
    "${MODEL_CACHE_DIR}/haru-4b" \
    "${MODEL_CACHE_DIR}/ditto-talkinghead"

available_kb=$(df -Pk "${MODEL_CACHE_DIR}" | awk 'NR==2 {print $4}')
(( available_kb >= 30 * 1024 * 1024 )) || warn "less than 30 GiB is available under MODEL_CACHE_DIR"

docker compose config --quiet

echo "Preflight passed: Compose is valid, ${gpu_count} GPU(s) visible, and model storage is ready."
