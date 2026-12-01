"""Downloads only the digital-avatar/ditto-talkinghead checkpoints this
service actually uses: the prebuilt Ampere_Plus TensorRT engines plus their
matching cfg pickle. Skips ditto_onnx/ and ditto_pytorch/ (the other two
published variants) to save download size, since this deployment only runs
the TensorRT path - the A100 this pod is built for satisfies the bundled
engines' hardware-compatibility-level=Ampere_Plus requirement directly, so no
onnx->trt rebuild step is needed (see ../../README.md).

Relies on huggingface_hub's own download integrity checks rather than a
separate SHA-256 verification step like services/image-lustify's or
services/hunyuan3d-2's model_downloader.py in the repo root, because these
files come from a HF-native repo - same reasoning as
services/llm-huihui-qwen relying on SGLang's own HF pull. The repo root's
heavier manual-checksum pattern is reserved for non-HF sources (Civitai)
where the fetching code has no integrity check of its own.
"""
from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "digital-avatar/ditto-talkinghead"
REVISION = "e4a2f60328ee7c32af585ac4b3cce299e4c8e254"
MODELS_ROOT = Path(os.environ.get("DITTO_MODELS_ROOT", "/root/ditto/checkpoints"))

ALLOW_PATTERNS = [
    "ditto_cfg/*",
    "ditto_trt_Ampere_Plus/*",
    "LICENSE",
    "README.md",
]


def main() -> None:
    MODELS_ROOT.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=str(MODELS_ROOT),
        allow_patterns=ALLOW_PATTERNS,
        token=os.environ.get("HF_TOKEN") or None,
    )
    print(f"ditto-talkinghead checkpoints ready at {MODELS_ROOT}")


if __name__ == "__main__":
    main()
