# Production serving architecture

Last verified against upstream documentation: 2026-11-03.

## Request flow

```text
proxyllm / private reverse proxy
  ├─ chat  :8001 → SGLang → Huihui Qwen3.8 27B on GPU 0
  ├─ chat  :8004 → SGLang → Qwen3-VL-30B-A3B Instruct FP8 on GPU 1  (public: qtextvl.heyopen.ai)
  ├─ image :8002 → vLLM-Omni → FLUX.3 Image Klein on GPU 3  (service name: image-flux3)
  ├─ image :8003 → bounded FastAPI shim → ComfyUI → LUSTIFY on GPU 2
  └─ 3d    :8005 → bounded FastAPI shim → in-process Hunyuan3D-2 turbo on GPU 2
```

`qtextvl.heyopen.ai` is the public hostname the reverse proxy terminates TLS for and
forwards to `127.0.0.1:8004`. That proxy (TLS, auth, rate limiting) lives outside
this repository — nothing here changes for a hostname mapping; it only needs DNS
pointed at the host and the proxy's vhost/route config updated.

All public traffic must enter through proxyllm or a private reverse proxy. Host
ports bind to `127.0.0.1` unless `PRIVATE_BIND_ADDRESS` is explicitly changed.
TLS, user authentication, per-tenant quotas, and billing belong at that ingress;
the model services use a shared internal bearer key as a second boundary.

## Engine decisions

### LLM: SGLang 0.5.19

SGLang 0.5.19 is the first stable release with explicit Qwen3.8-27B support and
the last CUDA 12.9 build. The upstream Qwen3.8 recipe includes the hybrid
Gated-DeltaNet state-cache settings used here. The runtime image is pinned by
version and digest instead of compiling a moving Git branch.

The complete BF16 model, pinned to Hugging Face revision
`739e3c5b89849f6c238ce1e5b70008612ae42cdd`, runs on GPU 0 with tensor
parallel size 1. Its roughly
55.6 GB of weights fit on an 80 GB H100, but engine state, activations, attention
KV cache, and recurrent GDN state must share the remaining memory. SGLang still
performs continuous token batching and prefix caching, but the initial active
request limit is therefore reduced to 8. Active and queued requests are
bounded separately so overload fails predictably.

Do not enable FP8 weights or KV cache merely to increase a benchmark number.
Evaluate any quantized checkpoint against the BF16 deployment first.

### VLM: SGLang 0.5.19

Qwen3-VL family support landed in SGLang v0.5.3; v0.5.19 is well past that, so
the service reuses the same pinned runtime image as the LLM rather than
tracking a second one. Unlike the LLM, this model is **not** abliterated —
stock-aligned Instruct behavior is intentional here, chosen for general
image/video understanding rather than uncensored chat.

The service pins `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8` to Hugging Face revision
`d9748a51ae66354c4dad665aab2c71f26cf2c8cd` and runs on GPU 1 with tensor
parallel size 1. It is a mixture-of-experts checkpoint (30B total / 3B active
parameters per token), so its ~30 GB of FP8 weights leave far more headroom for
KV cache than a dense model of similar total size, and per-token compute is
cheap relative to its quality. Apache-2.0 licensed; no restricted/research
Compose profile is required.

`VLM_MAX_RUNNING_REQUESTS` and `VLM_MAX_QUEUED_REQUESTS` bound admission the
same way as the LLM service. The initial limits are set lower than the LLM's,
since image and video inputs consume substantially more context per request
than text tokens alone — tune only after measuring actual multimodal request
sizes.

Tool calling is enabled via `--tool-call-parser qwen`, which converts Qwen's
native `<tool_call>` tag syntax into the OpenAI-compatible structured
`tool_calls` response field. Without this flag SGLang returns the tag
verbatim as plain text with `finish_reason: "stop"` instead of
`"tool_calls"` — confirm with `--help` on the deployed SGLang version if the
Qwen3-VL checkpoint revision ever changes, since parser names are tied to
the model family's chat template, not guaranteed stable across releases.

### General image: FLUX.3 Image Klein on vLLM-Omni 0.34

FLUX.3 Image Klein replaced Qwen Image 2.1 on 2026-12-10 because Qwen Image
2.1's research license blocks paid traffic. The Compose service is
`image-flux3` (formerly `image-qwen`); hunyuan3d-2 reaches it through
`IMAGE_BASE_URL` (formerly `IMAGE_QWEN_BASE_URL`, which is no longer read).

vLLM-Omni v0.34.0 is the first release with FLUX.3 Klein support (native BF16
pipeline). The image is pinned by digest. The entrypoint downloads only the
native package at Hugging Face revision
`3b767ff9b5261d71645e2ec49d87d298d955238d` (root `config.json`,
`manifest.json`, `model.safetensors`, `ae.safetensors` and `text_encoder/`,
about 20 GB) and skips the duplicate Diffusers layout and the fp8r/nvfp4
variants. A marker file lets restarts skip Hugging Face.

The checkpoint is the distilled (flow-map) package: a fixed 16-step schedule
with no classifier-free guidance. Requests must not send `guidance_scale` or a
non-empty `negative_prompt`. Text-to-image uses `/v1/images/generations`
(`data[0].b64_json`); editing uses `/v1/chat/completions` with up to 10
reference images as `image_url` parts, and returns the image in
`choices[0].message.content[0].image_url.url`. vLLM's recipe reports about
19 GiB of GPU memory for the BF16 package on GB200; H100 numbers have not been
measured here yet.

`--step-execution` and `--dtype` are not passed: neither is documented for
FLUX.3 in v0.34.0. Check `vllm serve --help` in the image and benchmark before
adding them. BFL's optional prompt upsampler (flux-3-image-klein-pup) is not
deployed; the HeyChat app's own prompt enhancer covers that role.

The vLLM-Omni image needs a CUDA 13 driver. Upgrade the host driver before
deployment if it cannot start CUDA 13 containers.

### Restricted image: native ComfyUI 0.43

Current ComfyUI supports Krea 2 and Qwen3-VL conditioning natively; no custom
node pack is required. The service uses:

- LUSTIFY v10 Krea 2 Turbo BF16, Civitai file `3015314`, SHA-256 pinned. This
  is the 8-step guidance- and timestep-distilled checkpoint, recommended by
  the LUSTIFY author for inference (the companion RAW checkpoint, Civitai file
  `3015315`, is meant for training/fine-tuning and is not pulled by default).
- Qwen3-VL 4B BF16 text encoder at an immutable Hugging Face revision.
- Qwen Image VAE at an immutable Hugging Face revision — the VAE Krea 2 is
  actually trained against (do not substitute the similarly-sized Wan 2.1 VAE;
  it is a different checkpoint and silently degrades decode quality).
- A native-node-only API workflow: no model-sampling shift node (Turbo's
  distillation bakes in its own schedule), Euler/Simple, 8 steps, CFG 1.0
  (ComfyUI's "no guidance" value).

The model downloader streams to a temporary file, verifies SHA-256, fsyncs, and
atomically renames. Existing files are verified again on restart.

ComfyUI executes one render at a time. The API shim admits one running request
plus a configurable bounded queue, validates dimensions/steps/count, uses
constant-time bearer comparison, cleans generated files, exposes Prometheus
metrics, and returns 503 on overload or failed readiness.

### Gated 3D: Hunyuan3D-2 turbo

Hunyuan3D-2 runs on GPU2, sharing it with `image-lustify` rather than getting
a dedicated GPU. Live `nvidia-smi` readings on this node showed GPU0/GPU1
(LLM/VLM) with only ~15 GB free each — too tight — while GPU2 and GPU3 each
had ~47 GB free. Hunyuan3D-2's turbo pipelines (DiT shape generation + Paint
texture generation, which internally runs its own delight step) need
roughly 16 GB of VRAM, so even the worst observed case (LUSTIFY's ~33 GB
loaded plus Hunyuan3D-2's ~16-20 GB) fits an 80 GB card with headroom.

**Docker/NVIDIA does not enforce mutual exclusion between `image-lustify` and
`hunyuan3d-2` on GPU2.** Both services declare `device_ids: ["2"]`, but
neither MIG nor MPS partitioning is enabled on this node, so the GPU is
shared by plain CUDA time-slicing: nothing stops both containers from holding
resident weights and running kernels on GPU2 at the same time. This is a
documented operating assumption, not an enforced guarantee. The mitigation is
behavioral, not structural: Hunyuan3D-2 idle-unloads its pipelines from VRAM
(`HUNYUAN3D_IDLE_UNLOAD_SECONDS`, default 600s) after a period with no queued
or running job, specifically to spend as little time VRAM-hot as possible on
a shared GPU; LUSTIFY has no equivalent and, per its own code, never
auto-unloads. Confirm actual co-tenancy behavior (OOM risk, mutual latency
impact) empirically before relying on this in production — see the
Verification plan referenced from the implementation plan for this feature.

Unlike every other service in this repo, Hunyuan3D-2's engine is not a
separate backend HTTP process the shim proxies to (LUSTIFY's ComfyUI,
vLLM-Omni, SGLang) — the DiT (shape) and Paint (texture) pipelines run
in-process inside the shim, owned exclusively by one persistent worker
thread that drains a plain queue. This guarantees strict GPU serialization
by construction (one job at a time) without a separate GPU semaphore, and
means pipeline load/unload is only ever touched by that one thread. There is
no separate "Delight" pipeline to load or call directly: `Hunyuan3DPaintPipeline`
loads the delight model itself and applies it internally, on the reference
image, as part of its own texture-painting call (confirmed by reading
`hy3dgen/texgen/pipelines.py` at the pinned commit, not assumed from the
subfolder name alone).

Weights are the turbo-distilled fp16 subset of `tencent/Hunyuan3D-2`
(~15.2 GB across 9 files), pinned to Hugging Face revision
`9cd649ba6913f7a852e3286bad86bfa9a2d83dcf`, downloaded and SHA-256 verified
the same resumable way as LUSTIFY's artifacts. The serving code
(`Tencent-Hunyuan/Hunyuan3D-2` on GitHub) is a separate repository with its
own pin — `f8db63096c8282cb27354314d896feba5ba6ff8a` (current `main`; this
repo has no version tags to pin to instead) — do not confuse the two SHAs.

**Known gap: background removal is not checksum-pinned.** A plain (non-alpha)
input image is run through `hy3dgen.rembg.BackgroundRemover` before shape
generation, matching the upstream demo's own
`if check_box_rembg or image.mode == "RGB":` behavior. That wraps the
`rembg` package, whose `new_session()` downloads its own ONNX model
(u2net, ~176 MB) from a GitHub release on first use and caches it outside
`MODEL_CACHE_DIR`, unpinned and unverified — unlike every other weight this
service uses. Fix before production: either vendor/pin that ONNX file the
same way as the other artifacts, or pre-bake it into the image at a pinned
digest.

v1 supports both image-to-3D (native turbo-checkpoint input) and text-to-3D.
Text-to-3D is **not** a second bundled model: the shim calls the already-running
`image-flux3` service internally over the Compose network
(`IMAGE_BASE_URL`, default `http://image-flux3:8000`) to turn the prompt
into an image first, then runs the normal image-to-3D path on that image.
This is a soft runtime dependency, not a hard Compose `depends_on` —
`image-flux3` (FLUX.3 Klein) only starts under the separate `flux3` profile, so
image-to-3D keeps working standalone while text-to-3D fails clearly (502) if
`image-flux3` isn't also running. Because of this, **the text-to-3D path
additionally inherits FLUX.3 Klein's license terms** (FLUX Kommunity License),
even though the image-to-3D path does not — see `docs/LICENSES.md`.

The service is in Compose's explicit `gated` profile — intentionally a
different profile name from LUSTIFY's `restricted`, since the gating reason
is different (Tencent's MAU threshold + EU/UK/South Korea exclusion, not
NSFW/safety review).

## Capacity model

| Resource | Initial setting | Overload behavior |
|---|---:|---|
| LLM active requests | 8 | queued by SGLang |
| LLM total queued | 128 | reject at engine limit |
| VLM active requests | 16 | queued by SGLang |
| VLM total queued | 64 | reject at engine limit |
| FLUX.3 Klein scheduler capacity (`FLUX_MAX_NUM_SEQS`) | 1 | scheduled by vLLM-Omni |
| FLUX.3 Klein waiting queue | Not bounded by the engine | Bound it in the upstream API gateway |
| LUSTIFY active renders | 1 | queued by shim |
| LUSTIFY waiting queue | 32 | HTTP 503 + `Retry-After` |
| Hunyuan3D-2 active generations | 1 | queued by shim's worker thread |
| Hunyuan3D-2 waiting queue | 16 | HTTP 503 + `Retry-After` |

These values are deployment hypotheses. Capture at minimum p50/p95/p99 latency,
throughput, queue time, HBM high-water mark, failure rate, and generated image
size for the real prompt/resolution mix. Keep 15–20% HBM headroom.

## Operational controls

- Versioned/digest-pinned engine images and checksum-pinned model artifacts.
- Health checks with long first-download/model-load start periods.
- Restart policy, init process, graceful stop window, bounded JSON logs.
- Loopback port binding and least-privilege secret injection per container.
- `no-new-privileges` on all services.
- Metrics: SGLang and vLLM native metrics; LUSTIFY and Hunyuan3D-2 at `/metrics`.
- Model caches persist on host NVMe. Generated LUSTIFY files use a bounded
  tmpfs and are removed after delivery.
- Compose's default profile starts the LLM and VLM. FLUX.3 Klein (`image-flux3`)
  requires the `flux3` profile until its output content filter is in place,
  LUSTIFY requires the `restricted` profile, and Hunyuan3D-2 requires the
  `gated` profile (its text-to-3D path also needs `flux3` running for
  `image-flux3`).

## Required production work outside this repository

1. Obtain commercial licenses for the image checkpoints before paid traffic.
2. Put the services behind TLS and tenant authentication; never expose these
   ports directly to the internet.
3. Enforce tenant rate/concurrency quotas and retry 503 responses with jitter.
4. For LUSTIFY, implement age assurance, consent/NCII protections, prompt and
   output moderation, abuse reporting, audit controls, and applicable legal
   review before any public deployment.
5. Export metrics to Prometheus and alert on unhealthy containers, queue
   saturation, GPU Xid errors, HBM pressure, and elevated 5xx rates.
6. Back up configuration, not generated content. Test node rebuild and model
   cache restoration before launch.

## Upgrade and rollback

Upgrade one engine/model at a time. Pin the new digest, build under a new image
tag, run smoke/evaluation/soak tests, then move traffic. Preserve the prior image
and model cache until the soak window closes. Rollback is a Compose image/config
revert; never mutate a version tag in place.

## Primary upstream references

- SGLang Qwen3.8 serving example: https://github.com/sgl-project/sglang/blob/main/docs/docs/get-started/examples.mdx
- SGLang 0.5.19 release: https://github.com/sgl-project/sglang/releases/tag/v0.5.19
- FLUX.3 Image Klein: https://huggingface.co/black-forest-labs/flux-3-image-klein
- vLLM-Omni FLUX.3 serving example (v0.34.0): https://github.com/vllm-project/vllm-omni/tree/v0.34.0/examples/online_serving/flux3
- vLLM FLUX.3 Klein recipe: https://recipes.vllm.ai/black-forest-labs/flux-3-image-klein
- ComfyUI Krea 2 guide: https://docs.comfy.org/tutorials/image/krea/krea-2
- Hunyuan3D-2 code: https://github.com/Tencent-Hunyuan/Hunyuan3D-2
- Hunyuan3D-2 weights: https://huggingface.co/tencent/Hunyuan3D-2
