# Pins the antgroup/ditto-talkinghead GitHub CODE repo at main's current HEAD
# (resolved via `git ls-remote https://github.com/antgroup/ditto-talkinghead
# HEAD` on 2026-12-01) - no version tags exist to pin to instead, same
# situation as Hunyuan3D-2's serving code
# (../../../services/hunyuan3d-2/Dockerfile).
ARG DITTO_GIT_REF=c3e47eee2e626500017a0556b470d6d4182f85e8

# TensorRT 8.6.1 is what the upstream README's "Tested Environment" section
# states (CentOS 7.2, A100, Python 3.10, tensorRT 8.6.1) and is what the
# bundled ditto_trt_Ampere_Plus/*.engine files this service uses were built
# for. CUDA 12.1 + cuDNN 8 is the newest TensorRT-8.6.1-supported combination;
# the upstream README does not itself pin a CUDA/cuDNN version, only
# TensorRT's.
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ARG DITTO_GIT_REF
ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/venv/bin:${PATH} \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates git python3 python3-pip python3-venv ffmpeg \
        libgl1 libglib2.0-0 aria2 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv \
    && pip install --upgrade pip==25.2 setuptools==80.9.0 wheel==0.45.1

WORKDIR /root/ditto
RUN git clone https://github.com/antgroup/ditto-talkinghead.git . \
    && git checkout "${DITTO_GIT_REF}" \
    && test "$(git rev-parse HEAD)" = "${DITTO_GIT_REF}"

# Installed from the upstream README's documented pip list (not
# environment.yaml's conda path), since this image already supplies
# matching CUDA/cuDNN itself.
#
# tensorrt==8.6.1's Linux x86_64/CUDA-12 wheel is expected to resolve from
# NVIDIA's own pip index below - this was NOT verified against a real build
# of this image. Run `pip index versions tensorrt --extra-index-url
# https://pypi.nvidia.com` before relying on it; if NVIDIA has retired that
# exact build, pin the closest still-available 8.6.x wheel instead.
#
# --no-build-isolation: confirmed the hard way on the native (non-Docker)
# path - tensorrt's own setup.py shells out to `sys.executable -m pip
# install tensorrt_libs==...` as part of its build. Under pip's default
# build isolation, that subprocess runs inside an isolated overlay env that
# doesn't include pip itself, so it fails with "No module named pip".
# setuptools/wheel are already installed above, which --no-build-isolation
# requires since there's no isolated overlay providing them here.
# tensorrt_libs installed explicitly first via aria2c rather than pip's own
# downloader: this 824.8 MB wheel reliably stalls at the same byte offset
# on the pod this was confirmed against, no matter how many single-stream
# resume attempts pip is given (even --resume-retries 20 still exhausted
# every attempt at an identical point) - a single long-lived HTTP stream
# doesn't survive there, but aria2c's segmented multi-connection download
# does. tensorrt's own setup.py re-installs this exact pin as an
# uncontrollable subprocess step during its build (see --no-build-isolation
# comment above) - pre-satisfying it here means that inner step finds it
# already installed and skips the download.
RUN pip install \
        torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 \
    && aria2c -x 8 -s 8 -k 1M --max-tries=0 --retry-wait=3 \
        "https://pypi.nvidia.com/tensorrt-libs/tensorrt_libs-8.6.1-py2.py3-none-manylinux_2_17_x86_64.whl" \
    && pip install ./tensorrt_libs-8.6.1-py2.py3-none-manylinux_2_17_x86_64.whl \
    && rm -f ./tensorrt_libs-8.6.1-py2.py3-none-manylinux_2_17_x86_64.whl \
    && pip install --no-build-isolation \
        tensorrt==8.6.1 --extra-index-url https://pypi.nvidia.com \
    && pip install \
        librosa tqdm filetype imageio opencv-python-headless scikit-image \
        cython cuda-python imageio-ffmpeg colored polygraphy numpy==2.0.1 \
        huggingface-hub

COPY requirements-shim.txt /opt/private-model-hosting/requirements-shim.txt
RUN pip install -r /opt/private-model-hosting/requirements-shim.txt

COPY model_downloader.py shim.py /root/ditto/
COPY entrypoint.sh /opt/private-model-hosting/entrypoint.sh
RUN chmod 0555 /opt/private-model-hosting/entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["/opt/private-model-hosting/entrypoint.sh"]
