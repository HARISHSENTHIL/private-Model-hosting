# pod-a100

A second, independent deployment in this repository for a **separate single
NVIDIA A100 80GB/40GB pod**, distinct from the 4×H100 node the repository
root's `docker-compose.yml` targets. Nothing here is wired into that file, and
nothing in `scripts/preflight.sh` or `README.md` at the repo root was
touched - the two stacks share a git history but deploy and run completely
independently, on different hosts, with their own `.env`.

| Service | What it is | Protocol | Port |
|---|---|---|---|
| Haru-4B | Full-duplex speech-to-speech foundation model (not a text chat model - see below), served via vLLM-Omni | WebSocket, OpenAI-Realtime-style events, no HTTP chat route | `:8101` (`/v1/realtime?duplex=1` once up, `/health`) |
| ditto-talkinghead | Audio-driven talking-head video synthesis (one portrait image + one audio clip -> one MP4) | Plain HTTP POST | `:8102` (`/v1/talkinghead/generations`, `/health`) |
| FLUX.3 Image Klein (opt-in, needs the whole GPU) | Text-to-image and image editing with up to 10 reference images, vLLM-Omni 0.34.0 | OpenAI images API (`/v1/images/generations`, `/v1/images/edits`) | `:8103` |

Both services declare `device_ids: ["0"]` in `docker-compose.yml` - the only
GPU on this pod. **Docker/NVIDIA does not enforce mutual exclusion between
containers reserving the same `device_ids`**: sharing the GPU is a documented
operating assumption, not an enforced guarantee. The mitigation here is
`HARU_GPU_MEMORY_UTILIZATION` (default `0.5`) capping vLLM's upfront
reservation so ditto-talkinghead's on-demand TensorRT engines always have
headroom on the remaining ~20 GB. This has **not** been verified on real
hardware - watch `nvidia-smi` the first time both are busy at once and raise
or lower that knob from what you actually observe.

## Why these aren't built like the repo-root services

- **Haru-4B is not a chat LLM.** It's a pretrained (not instruction-tuned)
  Qwen3.5-4B-backbone speech-to-speech base model: it listens and speaks at
  the same time, driven by a fixed-layout "character card" system prompt
  plus an optional reference-audio clip for voice cloning, not a normal chat
  template. Its own demo server (`haru.server`) exposes a bespoke
  WebSocket audio protocol and has **no built-in auth**. This deployment
  instead runs vLLM-Omni's realtime-duplex backend directly
  (`vllm serve higurashi-ai/Haru-4B --omni ...`), which supports many
  concurrent duplex sessions on one GPU and does accept `--api-key` -
  that's the only auth layer in front of it, which is why
  `PRIVATE_BIND_ADDRESS` defaults to loopback-only here, same as every
  service in the repo root.
- **ditto-talkinghead ships no server at all** - just a CLI script
  (`inference.py`) that turns one image + one audio file into one MP4 file,
  and no Dockerfile upstream. `services/ditto-talkinghead/shim.py` wraps it
  in a bounded-queue FastAPI API (one job at a time, a single worker
  thread, HTTP 503 + `Retry-After` when the queue is full). Each job is a
  `subprocess.run` of `inference.py` rather than an in-process pipeline
  call, since upstream
  exposes no importable Python API.
- Both are Apache-2.0, ungated, public Hugging Face repos as of 2026-12-01 -
  no equivalent of `docs/LICENSES.md`'s gates applies here. **Misuse note,**
  not legal advice: Haru-4B does voice cloning and ditto-talkinghead does
  talking-head video synthesis from a still photo - both are deepfake-adjacent
  capabilities. Only use voices and likenesses you have the right to use, per
  Haru-4B's own model card.

## Known gaps - verify on the real pod before relying on this

- **`tensorrt==8.6.1` wheel install** (`services/ditto-talkinghead/Dockerfile`):
  the exact pip index/wheel availability for that version was not confirmed
  against a real build.
- **`haru_vllm.deploy`'s CLI flags** (`services/haru-4b/entrypoint.sh`): not
  confirmed whether that module takes flags at all; `HARU_DEPLOY_CONFIG_ARGS`
  is an escape hatch, not a tested path.
- **GPU memory co-tenancy** between the two services: the `0.5` default is a
  starting guess, not a measurement.
- Neither service's upstream documents an exact VRAM figure for
  ditto-talkinghead, or confirms `inference.py`'s image/audio format
  tolerance beyond its own five documented CLI args.
- `shim.py` guesses the image as PNG and audio as WAV when writing temp files
  for `inference.py`; a different actual container format may fail inside
  `inference.py`/ffmpeg rather than at the shim's own validation.

## Build and start

```bash
cd pod-a100
cp .env.example .env
chmod 600 .env
# Fill in INTERNAL_API_KEY and MODEL_CACHE_DIR.
./scripts/preflight.sh

docker compose build haru-4b ditto-talkinghead
docker compose up -d haru-4b ditto-talkinghead
docker compose logs -f haru-4b ditto-talkinghead
```

## Verification

```bash
curl -fsS http://127.0.0.1:8101/health   # haru-4b: process liveness only -
                                          # exercising a real session needs a
                                          # WebSocket client, not curl, since
                                          # there is no HTTP chat route here.
curl -fsS http://127.0.0.1:8102/health   # ditto-talkinghead

python3 - <<'PY'
import base64, json, urllib.request

with open("source.png", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()
with open("audio.wav", "rb") as f:
    audio_b64 = base64.b64encode(f.read()).decode()

req = urllib.request.Request(
    "http://127.0.0.1:8102/v1/talkinghead/generations",
    data=json.dumps({"image_b64": image_b64, "audio_b64": audio_b64}).encode(),
    headers={
        "Authorization": "Bearer YOUR_INTERNAL_API_KEY",
        "Content-Type": "application/json",
    },
)
with urllib.request.urlopen(req, timeout=300) as resp:
    data = json.load(resp)
with open("result.mp4", "wb") as f:
    f.write(base64.b64decode(data["data"][0]["video_b64"]))
PY
```

## FLUX.3 Image Klein test (A100, later H100)

The service directory is `services/flux3-klein`. Moving to the H100 stack means copying it and adding one compose entry there. The Hugging Face repo is gated, so `HF_TOKEN` must belong to an account that accepted the FLUX Kommunity License. Stop haru-4b and ditto-talkinghead first, since the model needs the whole GPU.

```bash
# Docker
docker compose --profile flux3 build flux3-klein
docker compose --profile flux3 up -d flux3-klein

# or native
./run-flux3-klein-native.sh

# from the repo root, once /health is up
python scripts/smoke_flux3.py --url http://127.0.0.1:8103 --api-key $INTERNAL_API_KEY
```

The smoke script covers text-to-image, edit with one and two reference images, concurrent requests and GPU memory before and after. Not yet run on a real GPU. The distilled package rejects `guidance_scale` and a non-empty `negative_prompt`, and the `/v1/images/edits` form field names for several references are unconfirmed for this model, so a 422 from the two-reference step points there.
