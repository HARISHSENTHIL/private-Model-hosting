#!/usr/bin/env bash
set -Eeuo pipefail

# Native (no-Docker) runner for FLUX.3 Image Klein on a single-GPU pod. Same
# launcher as the container path (services/flux3-klein/entrypoint.sh), so the
# pinned model revision, the BF16 file allow-list and the vllm serve flags live
# in one place. Only the engine install differs: vllm and vllm-omni 0.34.0 from
# PyPI instead of the vllm/vllm-omni:v0.34.0 image.
#
# Usage:
#   cp .env.example .env && chmod 600 .env   # INTERNAL_API_KEY and HF_TOKEN
#   ./run-flux3-klein-native.sh
#   pm2 start ./run-flux3-klein-native.sh --name flux3-klein --interpreter bash
#
# Stop haru-4b and ditto-talkinghead first: the model needs the whole GPU.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/.env"
    set +a
fi

: "${INTERNAL_API_KEY:?Set INTERNAL_API_KEY first}"
: "${HF_TOKEN:?Set HF_TOKEN first: the repo is gated, accept the licence on the model page}"

VENV_DIR="${FLUX_VENV_DIR:-$HOME/envs/flux3-klein}"
if [[ ! -d "${VENV_DIR}" ]]; then
    python3 -m venv "${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

pip install --upgrade pip
pip install vllm==0.34.0 vllm-omni==0.34.0 huggingface_hub

export FLUX_MODEL_DIR="${FLUX_MODEL_DIR:-${MODEL_CACHE_DIR:?Set MODEL_CACHE_DIR first}/flux3-klein/flux-3-image-klein}"
export FLUX_PORT="${FLUX_PORT:-8103}"
export HF_HOME="${HF_HOME:-${MODEL_CACHE_DIR}/flux3-klein/.hf-home}"

exec "${SCRIPT_DIR}/services/flux3-klein/entrypoint.sh"
