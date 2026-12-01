#!/usr/bin/env bash
set -Eeuo pipefail

# Native (no-Docker) fallback for haru-4b, for pods where nested Docker can't
# create namespaces ("unshare: operation not permitted") - see
# services/haru-4b/Dockerfile and README.md "Known gaps" for the same pins
# and caveats this mirrors. Same pinned Haru commit, same pinned Haru-4B HF
# revision, same vllm serve command as the container path - just no container.
#
# Usage:
#   cp .env.example .env && chmod 600 .env   # fill in INTERNAL_API_KEY once with
#                                              # `openssl rand -hex 32`'s real output
#   ./run-haru-4b-native.sh
#
# Safe to re-run: skips the venv/clone steps if they already exist, and
# re-checks out the pinned ref either way.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/.env"
    set +a
fi

VENV_DIR="${HARU_VENV_DIR:-$HOME/envs/haru-4b}"
SRC_DIR="${HARU_SRC_DIR:-$HOME/haru-src}"
HARU_GIT_REF="7fe6b7665f8bf035998f401f8cb779fbe53f2751"
HARU_HF_REVISION="8d6e83bcd3701a76fc27a764965665da1df7da78"

: "${INTERNAL_API_KEY:?Set INTERNAL_API_KEY first, e.g. export INTERNAL_API_KEY=\$(openssl rand -hex 32)}"
HARU_GPU_MEMORY_UTILIZATION="${HARU_GPU_MEMORY_UTILIZATION:-0.5}"
HARU_PORT="${HARU_PORT:-8101}"
# Escape hatch for haru_vllm.deploy's own CLI flags, if it turns out to need
# any - see services/haru-4b/entrypoint.sh's comment. Leave empty to start.
HARU_DEPLOY_CONFIG_ARGS="${HARU_DEPLOY_CONFIG_ARGS:-}"

if [[ ! -d "${VENV_DIR}" ]]; then
    python3 -m venv "${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

pip install --upgrade pip
pip install vllm==0.32.0 vllm-omni==0.32.0

if [[ ! -d "${SRC_DIR}/.git" ]]; then
    git clone https://github.com/higurashi-ai/Haru.git "${SRC_DIR}"
fi
cd "${SRC_DIR}"
git fetch origin
git checkout "${HARU_GIT_REF}"
test "$(git rev-parse HEAD)" = "${HARU_GIT_REF}" \
    || { echo "ERROR: Haru checkout did not land on ${HARU_GIT_REF}" >&2; exit 1; }
pip install -e ./haru -e ./haru_vllm

# haru_vllm.deploy prints a RELATIVE path ("haru_vllm/deploy/haru.yaml"), not
# an absolute one - confirmed the hard way: running it from SRC_DIR resolved
# to SRC_DIR/haru_vllm/deploy/haru.yaml, one directory level short of the
# real file at SRC_DIR/haru_vllm/haru_vllm/deploy/haru.yaml. haru_vllm/README.md
# upstream runs its own commands from inside haru_vllm/, not the repo root -
# cd there so the relative path resolves the same way for us.
cd "${SRC_DIR}/haru_vllm"

exec vllm serve higurashi-ai/Haru-4B \
    --omni \
    --revision "${HARU_HF_REVISION}" \
    --deploy-config "$(python3 -m haru_vllm.deploy ${HARU_DEPLOY_CONFIG_ARGS})" \
    --host 0.0.0.0 \
    --port "${HARU_PORT}" \
    --api-key "${INTERNAL_API_KEY}" \
    --gpu-memory-utilization "${HARU_GPU_MEMORY_UTILIZATION}"
