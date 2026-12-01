"""Bounded HTTP API in front of antgroup/ditto-talkinghead's inference.py.

Unlike every in-repo shim this one is modeled on (services/image-lustify's
httpx-to-ComfyUI proxy, services/hunyuan3d-2's in-process pipeline calls),
upstream here ships no importable Python API at all - inference.py is a
standalone CLI script (see ../../README.md for what was and wasn't
confirmed about it upstream). So each job is a subprocess call instead of an
in-process pipeline call or an HTTP proxy. The single persistent worker
thread (see _worker_loop) still serializes all GPU work to one job at a
time by construction, the same way services/hunyuan3d-2/shim.py does.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import os
import queue
import subprocess
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

INTERNAL_API_KEY = os.environ["INTERNAL_API_KEY"]

MAX_QUEUE_SIZE = int(os.environ.get("DITTO_MAX_QUEUE_SIZE", "8"))
JOB_TIMEOUT_SECONDS = int(os.environ.get("DITTO_JOB_TIMEOUT_SECONDS", "300"))
MAX_IMAGE_BYTES = int(os.environ.get("DITTO_MAX_IMAGE_BYTES", str(20 * 1024 * 1024)))
MAX_AUDIO_BYTES = int(os.environ.get("DITTO_MAX_AUDIO_BYTES", str(50 * 1024 * 1024)))

DITTO_REPO_DIR = Path("/root/ditto")
MODELS_ROOT = Path(os.environ.get("DITTO_MODELS_ROOT", "/root/ditto/checkpoints"))
# TensorRT path only (not ditto_pytorch) - see model_downloader.py for why
# this deployment only ever fetches these two subfolders.
DATA_ROOT = MODELS_ROOT / "ditto_trt_Ampere_Plus"
CFG_PKL = MODELS_ROOT / "ditto_cfg" / "v0.4_hubert_cfg_trt.pkl"

REQUESTS = Counter("ditto_requests_total", "ditto-talkinghead API requests", ("result",))
JOB_SECONDS = Histogram(
    "ditto_job_duration_seconds",
    "End-to-end talking-head video generation time",
    buckets=(5, 10, 20, 30, 60, 120, 180, 300),
)
ADMITTED = Gauge("ditto_admitted_requests", "Running and queued API requests")
RUNNING = Gauge("ditto_running_requests", "Requests currently using the GPU")

_bearer = HTTPBearer(auto_error=False)
_admission_slots = asyncio.BoundedSemaphore(MAX_QUEUE_SIZE + 1)

# inference.py is a one-shot CLI process, not a long-lived model server: this
# worker thread's only job is to run it one at a time, same serialization
# role as the GPU work in services/hunyuan3d-2/shim.py's worker thread.
_job_queue: "queue.SimpleQueue" = queue.SimpleQueue()


def require_api_key(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    if creds is None or not hmac.compare_digest(creds.credentials, INTERNAL_API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid api key",
            headers={"WWW-Authenticate": "Bearer"},
        )


class GenerationsRequest(BaseModel):
    image_b64: str
    audio_b64: str
    response_format: str = "mp4_b64"
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)

    model_config = {"extra": "forbid"}


@dataclass(frozen=True)
class GenerationJob:
    image_bytes: bytes
    audio_bytes: bytes
    seed: int | None


class _Shutdown:
    """Sentinel pushed onto _job_queue to stop the worker thread."""


_SHUTDOWN_SENTINEL = _Shutdown()


def _run_generation_job(job: GenerationJob) -> bytes:
    with tempfile.TemporaryDirectory(prefix="ditto-job-") as tmpdir:
        tmp = Path(tmpdir)
        # Extensions matter to inference.py/ffmpeg for format sniffing - the
        # request body doesn't declare one, so these are fixed guesses
        # (PNG, WAV). If a submitted image/audio is actually a different
        # container, ffmpeg/opencv's own decoders inside inference.py will
        # raise, which _worker_loop below turns into a 500 for that request
        # rather than crashing the worker thread.
        image_path = tmp / "source.png"
        audio_path = tmp / "audio.wav"
        output_path = tmp / "result.mp4"
        image_path.write_bytes(job.image_bytes)
        audio_path.write_bytes(job.audio_bytes)

        cmd = [
            "python3",
            "inference.py",
            "--data_root",
            str(DATA_ROOT),
            "--cfg_pkl",
            str(CFG_PKL),
            "--audio_path",
            str(audio_path),
            "--source_path",
            str(image_path),
            "--output_path",
            str(output_path),
        ]
        # seed: not in inference.py's documented 5-arg CLI (see
        # ../../README.md) - not passed through. Kept on the request model
        # as a placeholder for when/if that's confirmed, rather than
        # silently accepting and ignoring a parameter name that implies it
        # does something.
        try:
            result = subprocess.run(
                cmd,
                cwd=DITTO_REPO_DIR,
                capture_output=True,
                text=True,
                timeout=JOB_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(
                status_code=504, detail="talking-head generation timed out"
            ) from exc
        if result.returncode != 0:
            raise HTTPException(
                status_code=500,
                detail=f"inference.py failed (exit {result.returncode}): {result.stderr[-4000:]}",
            )
        if not output_path.exists():
            raise HTTPException(
                status_code=500,
                detail="inference.py exited 0 but produced no output file",
            )
        return output_path.read_bytes()


def _set_future_result(future: asyncio.Future, result: bytes) -> None:
    if not future.done():
        future.set_result(result)


def _set_future_exception(future: asyncio.Future, exc: Exception) -> None:
    if not future.done():
        future.set_exception(exc)


def _worker_loop() -> None:
    while True:
        item = _job_queue.get()
        if isinstance(item, _Shutdown):
            return

        job, future, loop = item
        try:
            result = _run_generation_job(job)
        except Exception as exc:  # must not kill the worker thread
            loop.call_soon_threadsafe(_set_future_exception, future, exc)
        else:
            loop.call_soon_threadsafe(_set_future_result, future, result)


@asynccontextmanager
async def lifespan(app: FastAPI):
    worker = threading.Thread(target=_worker_loop, name="ditto-worker", daemon=True)
    worker.start()
    app.state.worker_thread = worker
    yield
    _job_queue.put(_SHUTDOWN_SENTINEL)


app = FastAPI(
    title="ditto-talkinghead-api",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)


async def _acquire_admission_slot() -> None:
    try:
        await asyncio.wait_for(_admission_slots.acquire(), timeout=0.01)
    except TimeoutError as exc:
        REQUESTS.labels("overloaded").inc()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="generation queue is full; retry later",
            headers={"Retry-After": "30"},
        ) from exc
    ADMITTED.inc()


@app.post("/v1/talkinghead/generations", dependencies=[Depends(require_api_key)])
async def generations(request: GenerationsRequest) -> dict:
    try:
        image_bytes = base64.b64decode(request.image_b64, validate=True)
        audio_bytes = base64.b64decode(request.audio_b64, validate=True)
    except binascii.Error as exc:
        raise HTTPException(
            status_code=400, detail="image_b64/audio_b64 is not valid base64"
        ) from exc
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail=f"image exceeds {MAX_IMAGE_BYTES} bytes")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=400, detail=f"audio exceeds {MAX_AUDIO_BYTES} bytes")

    await _acquire_admission_slot()
    started = time.monotonic()
    RUNNING.inc()
    try:
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        job = GenerationJob(image_bytes=image_bytes, audio_bytes=audio_bytes, seed=request.seed)
        _job_queue.put((job, future, loop))
        try:
            video_bytes = await asyncio.wait_for(future, timeout=JOB_TIMEOUT_SECONDS + 30)
        except TimeoutError as exc:
            raise HTTPException(
                status_code=504, detail="talking-head generation timed out"
            ) from exc
        REQUESTS.labels("success").inc()
        return {
            "created": int(time.time()),
            "data": [{"video_b64": base64.b64encode(video_bytes).decode("ascii"), "format": "mp4"}],
        }
    except HTTPException:
        REQUESTS.labels("error").inc()
        raise
    finally:
        RUNNING.dec()
        JOB_SECONDS.observe(time.monotonic() - started)
        ADMITTED.dec()
        _admission_slots.release()


@app.get("/health")
async def health(response: Response) -> dict:
    worker = getattr(app.state, "worker_thread", None)
    if worker is None or not worker.is_alive():
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "worker_dead"}
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
