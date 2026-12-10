"""Contract checks for the FLUX.3 Image Klein deployment (service image-flux3)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
SERVICE = ROOT / "services" / "image-flux3"
DOCKERFILE = (SERVICE / "Dockerfile").read_text()
ENTRYPOINT = (SERVICE / "entrypoint.sh").read_text()
COMPOSE = (ROOT / "docker-compose.yml").read_text()


def _compose_service_block(name: str) -> str:
    match = re.search(rf"^  {name}:\n(.*?)(?=^  \S|\Z)", COMPOSE, re.M | re.S)
    assert match, f"service {name} not found in docker-compose.yml"
    return match.group(1)


def test_engine_image_is_digest_pinned_v0_34() -> None:
    assert re.search(
        r"^FROM vllm/vllm-omni:v0\.34\.0@sha256:[0-9a-f]{64}$", DOCKERFILE, re.M
    )


def test_model_revision_is_pinned() -> None:
    assert re.search(r'^MODEL_REPO="black-forest-labs/flux-3-image-klein"$', ENTRYPOINT, re.M)
    assert re.search(r'^MODEL_REVISION="[0-9a-f]{40}"$', ENTRYPOINT, re.M)


def test_downloads_only_the_native_bf16_package() -> None:
    for pattern in ('"model.safetensors"', '"ae.safetensors"', '"text_encoder/*"', '"config.json"'):
        assert pattern in ENTRYPOINT
    # The Diffusers index would switch vLLM-Omni away from the native loader,
    # and the duplicate layouts/variants are ~unused gigabytes.
    for unwanted in ('"modular_model_index.json"', '"transformer/', '"vae/', '"variants/'):
        assert unwanted not in ENTRYPOINT


def test_serve_command_contract() -> None:
    assert 'exec vllm serve "${MODEL_DIR}"' in ENTRYPOINT
    assert "--omni" in ENTRYPOINT
    assert "--served-model-name flux-3-image-klein" in ENTRYPOINT
    assert "--port 8000" in ENTRYPOINT
    assert '--api-key "${INTERNAL_API_KEY}"' in ENTRYPOINT
    assert '--max-num-seqs "${FLUX_MAX_NUM_SEQS:-1}"' in ENTRYPOINT
    # Undocumented for FLUX.3 in v0.34.0; must be verified before being added.
    assert "\n    --step-execution" not in ENTRYPOINT


def test_compose_keeps_port_gpu_and_service_name() -> None:
    block = _compose_service_block("image-flux3")
    assert ':8002:8000"' in block
    assert 'device_ids: ["3"]' in block
    assert 'profiles: ["flux3"]' in block
    assert "/flux3-klein:/models" in block
    assert "FLUX_MAX_NUM_SEQS" in block


def test_hunyuan_text_to_3d_request_fits_flux() -> None:
    shim = (ROOT / "services" / "hunyuan3d-2" / "shim.py").read_text()
    assert '"response_format": "b64_json"' in shim
    assert '["data"][0]["b64_json"]' in shim
    # The distilled FLUX.3 package rejects these.
    assert '"guidance_scale"' not in shim
    assert '"negative_prompt"' not in shim


def test_hunyuan_reaches_flux_by_its_service_name() -> None:
    shim = (ROOT / "services" / "hunyuan3d-2" / "shim.py").read_text()
    assert 'os.environ.get("IMAGE_BASE_URL", "http://image-flux3:8000")' in shim
    hunyuan = _compose_service_block("hunyuan3d-2")
    assert "IMAGE_BASE_URL: ${IMAGE_BASE_URL:-http://image-flux3:8000}" in hunyuan
    # The old variable must not be read anywhere: a stale value left in a
    # server's .env would otherwise point Hunyuan at a service that is gone.
    assert "IMAGE_QWEN_BASE_URL" not in shim
    assert "IMAGE_QWEN_BASE_URL" not in hunyuan
    assert "image-qwen" not in COMPOSE


def test_example_env_uses_flux_setting() -> None:
    content = (ROOT / ".env.example").read_text()
    assert "FLUX_MAX_NUM_SEQS=1" in content
    assert "QWEN_IMAGE_MAX_NUM_SEQS" not in content
    assert "IMAGE_BASE_URL=http://image-flux3:8000" in content
