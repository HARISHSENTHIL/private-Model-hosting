#!/usr/bin/env python3
"""
Smoke and latency check for the self-hosted FLUX.3 Image Klein service
(services/flux3-klein), covering text-to-image and image editing with one and
several reference images. Use it on the A100 test pod first and again on the
H100 node: only --url changes.

Image edit is documented by vLLM-Omni through /v1/chat/completions with
image_url parts, not /v1/images/edits. This script tries /v1/images/edits first,
falls back to the chat route on a client error, and prints which route worked.

Safe prompts only. Never put minor-related or sexual prompts in here.

USAGE:
  python scripts/smoke_flux3.py --url http://127.0.0.1:8103 --api-key $INTERNAL_API_KEY
  python scripts/smoke_flux3.py --url http://127.0.0.1:8103 --api-key $INTERNAL_API_KEY \
      --concurrent 3 --seed 42 --out-dir /tmp/flux3-smoke
"""

import argparse
import asyncio
import base64
import shutil
import subprocess
import time
from pathlib import Path

import httpx

MODEL = "flux-3-image-klein"
SIZE = "1024x1024"
DATA_URL_PREFIX = "data:image/png;base64,"
AUTH_FAILURE_STATUSES = (401, 403)
GENERATE_PROMPTS = (
    "A ceramic mug on a wooden table, soft morning window light, product photograph",
    "A lighthouse on a rocky coast at sunrise, wide cinematic photograph",
    "A red bicycle leaning on a brick wall, shallow depth of field",
)
EDIT_PROMPT = "Change the background to a plain white studio backdrop and keep the subject unchanged"
MULTI_REFERENCE_PROMPT = (
    "Combine the subjects of both images into one coherent product photograph"
)


def gpu_memory_used_mib() -> int | None:
    if shutil.which("nvidia-smi") is None:
        return None
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    values = [int(line) for line in result.stdout.split() if line.isdigit()]
    return max(values) if values else None


def first_image(response: httpx.Response) -> bytes:
    response.raise_for_status()
    return base64.b64decode(response.json()["data"][0]["b64_json"])


def chat_edit_body(
    prompt: str, images: tuple[bytes, ...], seed: int | None
) -> dict[str, object]:
    image_parts = [
        {
            "type": "image_url",
            "image_url": {"url": DATA_URL_PREFIX + base64.b64encode(image).decode()},
        }
        for image in images
    ]
    body: dict[str, object] = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}, *image_parts],
            }
        ],
    }
    return body | ({"seed": seed} if seed is not None else {})


def image_from_chat(response: httpx.Response) -> bytes:
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    url = content[0]["image_url"]["url"]
    return base64.b64decode(url.split(",", 1)[1])


async def generate(
    client: httpx.AsyncClient, prompt: str, seed: int | None
) -> tuple[bytes, float]:
    start = time.monotonic()
    response = await client.post(
        "/v1/images/generations",
        json={
            "model": MODEL,
            "prompt": prompt,
            "n": 1,
            "size": SIZE,
            "response_format": "b64_json",
        }
        | ({"seed": seed} if seed is not None else {}),
        timeout=300,
    )
    return first_image(response), time.monotonic() - start


async def edit(
    client: httpx.AsyncClient,
    prompt: str,
    images: tuple[bytes, ...],
    seed: int | None,
) -> tuple[bytes, float, str]:
    start = time.monotonic()
    response = await client.post(
        "/v1/images/edits",
        data={
            "model": MODEL,
            "prompt": prompt,
            "n": "1",
            "size": SIZE,
            "response_format": "b64_json",
        }
        | ({"seed": str(seed)} if seed is not None else {}),
        files=[
            ("image", (f"ref{index}.png", image, "image/png"))
            for index, image in enumerate(images)
        ],
        timeout=300,
    )
    rejected = (
        400 <= response.status_code < 500
        and response.status_code not in AUTH_FAILURE_STATUSES
    )
    if not rejected:
        return first_image(response), time.monotonic() - start, "/v1/images/edits"
    chat = await client.post(
        "/v1/chat/completions",
        json=chat_edit_body(prompt, images, seed),
        timeout=300,
    )
    return image_from_chat(chat), time.monotonic() - start, "/v1/chat/completions"


def save(out_dir: Path, name: str, image: bytes) -> None:
    (out_dir / f"{name}.png").write_bytes(image)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="e.g. http://127.0.0.1:8103")
    parser.add_argument("--api-key", required=True)
    parser.add_argument(
        "--concurrent", type=int, default=3, help="parallel generations, to see queuing"
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("flux3-smoke-output"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    headers = {"Authorization": f"Bearer {args.api_key}"}
    async with httpx.AsyncClient(base_url=args.url, headers=headers) as client:
        print(f"GPU memory before: {gpu_memory_used_mib()} MiB")

        first, seconds = await generate(client, GENERATE_PROMPTS[0], args.seed)
        save(args.out_dir, "generate_0", first)
        print(f"text-to-image (cold or warm first call): {seconds:.2f}s")

        second, seconds = await generate(client, GENERATE_PROMPTS[1], args.seed)
        save(args.out_dir, "generate_1", second)
        print(f"text-to-image (warm): {seconds:.2f}s")

        edited, seconds, route = await edit(client, EDIT_PROMPT, (first,), args.seed)
        save(args.out_dir, "edit_single_reference", edited)
        print(f"edit, 1 reference via {route}: {seconds:.2f}s")

        combined, seconds, route = await edit(
            client, MULTI_REFERENCE_PROMPT, (first, second), args.seed
        )
        save(args.out_dir, "edit_two_references", combined)
        print(f"edit, 2 references via {route}: {seconds:.2f}s")

        wall_start = time.monotonic()
        results = await asyncio.gather(
            *[
                generate(
                    client, GENERATE_PROMPTS[index % len(GENERATE_PROMPTS)], args.seed
                )
                for index in range(args.concurrent)
            ]
        )
        wall = time.monotonic() - wall_start
        latencies = [seconds for _, seconds in results]
        print(
            f"{args.concurrent} concurrent generations: per-request {[f'{t:.2f}s' for t in latencies]}, wall {wall:.2f}s"
        )
        print(
            "  wall close to the sum of per-request times means requests queue one at a time"
        )

        print(f"GPU memory after: {gpu_memory_used_mib()} MiB")
    print(f"images saved to {args.out_dir}")


if __name__ == "__main__":
    asyncio.run(main())
