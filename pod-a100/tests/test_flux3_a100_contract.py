"""Contract checks for FLUX.3 Image Klein on the single-GPU pod (pod-a100) and its smoke script."""

from __future__ import annotations

import base64
import importlib.util
import re
import subprocess
from pathlib import Path

import httpx
import pytest

POD = Path(__file__).parents[1]
SERVICE = POD / "services" / "flux3-klein"
DOCKERFILE = (SERVICE / "Dockerfile").read_text()
ENTRYPOINT = (SERVICE / "entrypoint.sh").read_text()
NATIVE = (POD / "run-flux3-klein-native.sh").read_text()
COMPOSE = (POD / "docker-compose.yml").read_text()


def _smoke_module():
    spec = importlib.util.spec_from_file_location(
        "smoke_flux3", POD / "scripts" / "smoke_flux3.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _service_block(name: str) -> str:
    match = re.search(rf"^  {name}:\n(.*?)(?=^  \S|\Z)", COMPOSE, re.M | re.S)
    assert match, f"service {name} not found"
    return match.group(1)


def test_native_and_container_install_the_same_engine_version() -> None:
    image_version = re.search(r"vllm-omni:v(\d+\.\d+\.\d+)@sha256:", DOCKERFILE)
    assert image_version
    version = image_version.group(1)
    assert f"vllm=={version}" in NATIVE
    assert f"vllm-omni=={version}" in NATIVE


def test_native_runner_reuses_the_shared_entrypoint() -> None:
    assert "services/flux3-klein/entrypoint.sh" in NATIVE
    assert "MODEL_REVISION" not in NATIVE


def test_entrypoint_port_and_model_dir_are_overridable_with_container_defaults() -> (
    None
):
    assert 'MODEL_DIR="${FLUX_MODEL_DIR:-/models/flux-3-image-klein}"' in ENTRYPOINT
    assert '--port "${FLUX_PORT:-8000}"' in ENTRYPOINT


def test_a100_service_is_opt_in_on_gpu_0_and_a_free_port() -> None:
    block = _service_block("flux3-klein")
    assert 'profiles: ["flux3"]' in block
    assert "context: ./services/flux3-klein" in block
    assert 'device_ids: ["0"]' in block
    assert ':8103:8000"' in block
    other_ports = re.findall(r':(\d+):8000"', COMPOSE.replace(block, ""))
    assert "8103" not in other_ports


def test_hf_token_is_not_required_to_start_the_other_a100_services() -> None:
    assert "HF_TOKEN: ${HF_TOKEN:?" not in COMPOSE


@pytest.mark.skipif(
    subprocess.run(
        ["docker", "compose", "version"], capture_output=True, check=False
    ).returncode
    != 0,
    reason="docker compose not installed",
)
def test_a100_compose_resolves_with_and_without_the_flux_profile() -> None:
    env = {
        "INTERNAL_API_KEY": "x" * 32,
        "MODEL_CACHE_DIR": "/tmp/models",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    for profile in ([], ["--profile", "flux3"]):
        result = subprocess.run(
            [
                "docker",
                "compose",
                *profile,
                "-f",
                str(POD / "docker-compose.yml"),
                "config",
                "--quiet",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert result.returncode == 0, result.stderr


def test_smoke_script_decodes_the_first_image_of_a_response() -> None:
    smoke = _smoke_module()
    payload = b"\x89PNG-bytes"
    request = httpx.Request("POST", "http://flux/v1/images/generations")
    response = httpx.Response(
        200,
        json={"data": [{"b64_json": base64.b64encode(payload).decode()}]},
        request=request,
    )
    assert smoke.first_image(response) == payload


def test_smoke_script_surfaces_a_service_error() -> None:
    smoke = _smoke_module()
    request = httpx.Request("POST", "http://flux/v1/images/edits")
    response = httpx.Response(422, json={"error": "bad request"}, request=request)
    with pytest.raises(httpx.HTTPStatusError):
        smoke.first_image(response)


PNG = b"\x89PNG-bytes"


def _b64(payload: bytes) -> str:
    return base64.b64encode(payload).decode()


def _chat_response(payload: bytes) -> dict[str, object]:
    url = "data:image/png;base64," + _b64(payload)
    return {
        "choices": [
            {"message": {"content": [{"type": "image_url", "image_url": {"url": url}}]}}
        ]
    }


def test_chat_edit_body_sends_every_reference_as_an_image_part_in_order() -> None:
    smoke = _smoke_module()
    body = smoke.chat_edit_body("edit it", (b"one", b"two"), seed=7)
    parts = body["messages"][0]["content"]
    assert parts[0] == {"type": "text", "text": "edit it"}
    assert [part["image_url"]["url"].split(",", 1)[1] for part in parts[1:]] == [
        _b64(b"one"),
        _b64(b"two"),
    ]
    assert body["seed"] == 7
    assert "guidance_scale" not in body and "negative_prompt" not in body


def test_chat_edit_body_omits_seed_when_not_given() -> None:
    assert "seed" not in _smoke_module().chat_edit_body("edit it", (b"one",), seed=None)


def test_image_from_chat_decodes_the_data_url_of_the_first_part() -> None:
    request = httpx.Request("POST", "http://flux/v1/chat/completions")
    response = httpx.Response(200, json=_chat_response(PNG), request=request)
    assert _smoke_module().image_from_chat(response) == PNG


def _run_edit(handler, seed=None):
    import asyncio

    smoke = _smoke_module()

    async def run():
        async with httpx.AsyncClient(
            base_url="http://flux", transport=httpx.MockTransport(handler)
        ) as client:
            return await smoke.edit(client, "edit it", (b"one", b"two"), seed)

    return asyncio.run(run())


def test_edit_uses_the_images_route_when_the_server_serves_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/images/edits"
        return httpx.Response(200, json={"data": [{"b64_json": _b64(PNG)}]})

    image, _, route = _run_edit(handler)
    assert (image, route) == (PNG, "/v1/images/edits")


def test_edit_falls_back_to_the_chat_route_when_the_images_route_is_rejected() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/v1/images/edits":
            return httpx.Response(404, json={"detail": "Not Found"})
        assert b'"seed":9' in request.content.replace(b" ", b"")
        return httpx.Response(200, json=_chat_response(PNG))

    image, _, route = _run_edit(handler, seed=9)
    assert (image, route) == (PNG, "/v1/chat/completions")
    assert seen == ["/v1/images/edits", "/v1/chat/completions"]


def test_edit_does_not_hide_an_auth_failure_behind_the_fallback() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        status = 401 if request.url.path == "/v1/images/edits" else 200
        return httpx.Response(status, json=_chat_response(PNG))

    with pytest.raises(httpx.HTTPStatusError):
        _run_edit(handler)
    assert seen == ["/v1/images/edits"]
