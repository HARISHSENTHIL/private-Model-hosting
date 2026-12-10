# Private model hosting

Production-oriented, OpenAI-compatible inference for a single 4× H100 80 GB
node. The stack keeps prompts and outputs on infrastructure you control.

| Service | Engine | GPUs | Endpoint |
|---|---|---:|---|
| Huihui Qwen3.8 27B | SGLang 0.5.19 | 0, TP=1 | `:8001/v1/chat/completions` |
| FLUX.3 Image Klein (service `image-flux3`) | vLLM-Omni 0.34 | 3 | `:8002/v1/images/generations` (text-to-image), `:8002/v1/chat/completions` (editing) |
| LUSTIFY v10 Krea 2 Turbo | ComfyUI 0.43 + bounded shim | 2 | `:8003/v1/images/generations` |
| Qwen3-VL-30B-A3B Instruct FP8 | SGLang 0.5.19 | 1, TP=1 | `:8004/v1/chat/completions` |
| Hunyuan3D-2 turbo | in-process bounded shim | 2 (shared with LUSTIFY) | `:8005/v1/3d/generations` |

The BF16 LLM fits on one 80 GB H100, but with substantially less cache and
concurrency headroom than the former TP=2 layout. Qwen3-VL is a vision-capable
(image/video + text) model, stock-aligned (not abliterated), Apache-2.0
licensed, and needs no restricted/research Compose profile.

The images, model revisions, and downloaded artifacts are immutable-version or
SHA-256 pinned. APIs bind to loopback by default, receive only the secrets they
need, and expose health checks and metrics. The LLM and LUSTIFY services have
bounded admission controls; FLUX.3 Klein needs an upstream bounded API gateway.

## Production gates

Read [`docs/LICENSES.md`](docs/LICENSES.md) before starting either image model.
FLUX.3 Image Klein (FLUX Kommunity License) replaced Qwen Image 2.1 on GPU 3
on 2026-12-10. It is behind the Compose profile `flux3` until an output content
filter is in front of port 8002, which the license requires (section 2.e).
LUSTIFY/Krea 2 is not cleared for a general paid API, so LUSTIFY is behind the
explicit Compose profile `restricted`. Hunyuan3D-2 is behind its own `gated`
profile (an MAU threshold + EU/UK/South Korea exclusion, not a safety gate);
its text-to-3D path additionally inherits FLUX.3 Klein's license terms since
it calls `image-flux3` internally.

This repository supplies inference infrastructure. It does not by itself supply
the age verification, consent/NCII controls, content moderation, abuse response,
audit retention, or jurisdiction-specific compliance required for a public
adult-image service.

## Host prerequisites

- Linux x86_64, Docker Engine with Compose v2, and NVIDIA Container Toolkit.
- Four H100 80 GB GPUs visible to Docker as IDs `0,1,2,3`.
- An NVIDIA driver compatible with CUDA 13 containers. The SGLang image itself
  uses CUDA 12.9; the vLLM-Omni image needs a CUDA 13 driver.
- 500 GB or more of fast local NVMe storage.
- Outbound HTTPS to Hugging Face, Civitai, Docker Hub, and GitHub while building
  and downloading models.

Run the preflight before the first build:

```bash
cp .env.example .env
chmod 600 .env
# Fill in the three secrets and set MODEL_CACHE_DIR.
./scripts/preflight.sh
```

The Civitai token shown in earlier development context must be rotated before
this stack is deployed.

## Build and start

The default Compose profile contains the commercially cleared LLM and VLM.
Build and start either restricted image service only after obtaining the
required approvals described above.

```bash
docker compose build llm-huihui-qwen vlm-qwen3
docker compose up -d llm-huihui-qwen vlm-qwen3

# FLUX.3 Klein: internal testing only until the output content filter is in
# place. HF_TOKEN must belong to an account that accepted the FLUX Kommunity
# License on https://huggingface.co/black-forest-labs/flux-3-image-klein.
docker compose --profile flux3 build image-flux3
docker compose --profile flux3 up -d image-flux3

# Restricted/internal evaluation only until licensing and safety gates clear:
docker compose --profile restricted build image-lustify
docker compose --profile restricted up -d image-lustify

# Gated: image-to-3D works alone; text-to-3D additionally needs image-flux3
# (FLUX.3 Klein, profile "flux3") running, and inherits its license terms.
docker compose --profile gated build hunyuan3d-2
docker compose --profile gated up -d hunyuan3d-2
```

First startup downloads roughly 56 GB for the LLM, 30 GB for the VLM, about
20 GB for FLUX.3 Klein, about 34 GB for LUSTIFY, and about 15 GB for Hunyuan3D-2.
Health-check start periods account for this, but actual download time
depends on the host connection.

```bash
docker compose ps
docker compose logs -f llm-huihui-qwen
```

## Admission control and concurrency

- SGLang continuously batches LLM tokens. `LLM_MAX_RUNNING_REQUESTS` caps the
  active batch and `LLM_MAX_QUEUED_REQUESTS` rejects overload instead of growing
  memory without bound.
- vLLM-Omni serves FLUX.3 Klein. `FLUX_MAX_NUM_SEQS` controls scheduler
  capacity; start at `1` and raise only after a benchmark. The engine does not
  expose a bounded waiting queue, so enforce the public request and queue
  limits in an upstream API gateway before production use. Do not send
  `guidance_scale` or a non-empty `negative_prompt`: the distilled package
  rejects them. Editing uses `/v1/chat/completions` with up to 10 reference
  images as `image_url` data URIs.
- ComfyUI renders one LUSTIFY image at a time. The shim keeps a bounded FCFS
  queue and returns HTTP 503 with `Retry-After` when full.
- Hunyuan3D-2's single worker thread generates one mesh at a time; the shim
  keeps a bounded FCFS queue (`HUNYUAN3D_MAX_QUEUE_SIZE`) the same way.
  Pipelines idle-unload from VRAM after `HUNYUAN3D_IDLE_UNLOAD_SECONDS` since
  it shares GPU2 with LUSTIFY.
- SGLang also batches VLM requests. `VLM_MAX_RUNNING_REQUESTS` and
  `VLM_MAX_QUEUED_REQUESTS` bound it the same way as the LLM; the starting
  values are deliberately lower since image/video inputs consume far more
  context per request than text alone.

The defaults are safe starting points, not throughput promises. Benchmark the
actual node, then tune from observed p95 latency, GPU memory, and queue depth.

## Verification

```bash
curl -fsS http://127.0.0.1:8001/health
curl -fsS http://127.0.0.1:8002/health
curl -fsS http://127.0.0.1:8003/health
curl -fsS http://127.0.0.1:8004/health
curl -fsS http://127.0.0.1:8005/health

python bench/bench_llm.py \
  --url http://127.0.0.1:8001 \
  --api-key "$INTERNAL_API_KEY"

python bench/bench_image.py \
  --url http://127.0.0.1:8002 \
  --api-key "$INTERNAL_API_KEY"

python bench/bench_mesh.py \
  --url http://127.0.0.1:8005 \
  --api-key "$INTERNAL_API_KEY"
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the serving decisions,
capacity controls, operations, and rollback guidance.
