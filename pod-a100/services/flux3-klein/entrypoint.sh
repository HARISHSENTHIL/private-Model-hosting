#!/usr/bin/env bash
set -Eeuo pipefail

: "${INTERNAL_API_KEY:?INTERNAL_API_KEY must be set}"

# The Hugging Face repo is gated: this token must belong to an account that
# has accepted the FLUX Kommunity License on the model page.
MODEL_REPO="black-forest-labs/flux-3-image-klein"
MODEL_REVISION="3b767ff9b5261d71645e2ec49d87d298d955238d"
MODEL_DIR="${FLUX_MODEL_DIR:-/models/flux-3-image-klein}"
MARKER="${MODEL_DIR}/.download-complete-${MODEL_REVISION}"

# Download only the native BF16 package that vLLM-Omni loads: root
# config/manifest, DiT (model.safetensors), autoencoder (ae.safetensors) and
# text_encoder/ (~20 GB). The repo also holds a duplicate Diffusers layout
# (transformer/, vae/, modular_model_index.json) and fp8r/nvfp4 variants that
# this deployment does not use. modular_model_index.json is excluded on
# purpose so the native loader is selected, matching the package layout in
# vLLM-Omni's examples/online_serving/flux3/README.md at v0.34.0.
#
# Integrity relies on the pinned revision, the same approach as the SGLang
# services' Hugging Face pulls. The marker file makes restarts work without
# contacting Hugging Face once the download has completed.
if [[ ! -f "${MARKER}" ]]; then
    : "${HF_TOKEN:?HF_TOKEN must be set for the first download (gated repo)}"
    MODEL_REPO="${MODEL_REPO}" MODEL_REVISION="${MODEL_REVISION}" MODEL_DIR="${MODEL_DIR}" \
        python3 - <<'PY'
import os

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=os.environ["MODEL_REPO"],
    revision=os.environ["MODEL_REVISION"],
    local_dir=os.environ["MODEL_DIR"],
    allow_patterns=[
        "config.json",
        "manifest.json",
        "model.safetensors",
        "ae.safetensors",
        "text_encoder/*",
        "LICENSE.md",
        "NOTICE.md",
    ],
    token=os.environ["HF_TOKEN"],
)
PY
    touch "${MARKER}"
fi

# Not passed, unlike the previous Qwen Image entrypoint:
#   --dtype: the BF16 root package sets its own precision.
#   --step-execution: not documented for FLUX.3 in vLLM-Omni v0.34.0; check
#     `vllm serve --help` inside the image and benchmark before adding it.
# Do not send guidance_scale or a non-empty negative_prompt: this distilled
# (flow-map) package rejects them.
exec vllm serve "${MODEL_DIR}" \
    --omni \
    --served-model-name flux-3-image-klein \
    --host 0.0.0.0 \
    --port "${FLUX_PORT:-8000}" \
    --api-key "${INTERNAL_API_KEY}" \
    --max-num-seqs "${FLUX_MAX_NUM_SEQS:-1}"
