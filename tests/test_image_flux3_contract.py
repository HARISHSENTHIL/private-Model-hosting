from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def compose_config(*profiles: str) -> dict:
    env = {**os.environ, "INTERNAL_API_KEY": "x" * 32, "MODEL_CACHE_DIR": "/tmp/models", "HF_TOKEN": "hf_dummy", "CIVITAI_API_TOKEN": "x"}
    args = ["docker", "compose", "-f", str(ROOT / "docker-compose.yml")]
    for profile in profiles:
        args += ["--profile", profile]
    result = subprocess.run([*args, "config", "--format", "json"], env=env, capture_output=True, text=True)
    if result.returncode != 0:
        pytest.skip(f"docker compose unavailable: {result.stderr[:200]}")
    return json.loads(result.stdout)


def host_ports(service: dict) -> set[str]:
    return {str(p["published"]) for p in service["ports"]}


def gpu_ids(service: dict) -> list[str]:
    return service["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"]


def test_flux_and_qwen_share_gpu3_on_different_ports():
    services = compose_config("flux3", "research")["services"]
    flux, qwen = services["image-flux3"], services["image-qwen"]
    assert gpu_ids(flux) == gpu_ids(qwen) == ["3"]
    assert host_ports(flux).isdisjoint(host_ports(qwen))
    taken = {p for name, svc in services.items() if name != "image-flux3" for p in host_ports(svc)}
    assert host_ports(flux).isdisjoint(taken)


def test_flux_is_opt_in_and_does_not_start_by_default():
    assert "image-flux3" not in compose_config()["services"]


def test_flux_build_context_is_the_shared_pod_service():
    context = Path(compose_config("flux3")["services"]["image-flux3"]["build"]["context"])
    assert (context / "entrypoint.sh").is_file()
    assert (context / "Dockerfile").is_file()



def test_flux_host_port_can_take_over_qwens_port_when_qwen_is_stopped(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FLUX_HOST_PORT", "8002")
    flux = compose_config("flux3")["services"]["image-flux3"]
    assert host_ports(flux) == {"8002"}


def test_flux_passes_hf_hub_disable_xet_through_to_the_container(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")
    flux = compose_config("flux3")["services"]["image-flux3"]
    assert flux["environment"]["HF_HUB_DISABLE_XET"] == "1"
