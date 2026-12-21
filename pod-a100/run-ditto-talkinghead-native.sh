#!/usr/bin/env bash
set -Eeuo pipefail

# Native (no-Docker) fallback for ditto-talkinghead - see
# run-haru-4b-native.sh and README.md "Known gaps" for why this exists.
# Mirrors services/ditto-talkinghead/Dockerfile + entrypoint.sh + shim.py
# exactly (same pinned commit, same TensorRT path), just without the
# container.
#
# Usage:
#   cp .env.example .env && chmod 600 .env   # same .env run-haru-4b-native.sh
#                                              # reads - one file, shared key
#   ./run-ditto-talkinghead-native.sh
#
# Run this in a separate terminal/tmux pane from run-haru-4b-native.sh - both
# block in the foreground serving their port. Safe to re-run: skips the
# venv/clone steps if they already exist, and re-checks out the pinned ref
# either way.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${SCRIPT_DIR}/.env"
    set +a
fi

VENV_DIR="${DITTO_VENV_DIR:-$HOME/envs/ditto}"
SRC_DIR="${DITTO_SRC_DIR:-$HOME/ditto-src}"
DITTO_GIT_REF="c3e47eee2e626500017a0556b470d6d4182f85e8"
SHIM_DIR="${SCRIPT_DIR}/services/ditto-talkinghead"

: "${INTERNAL_API_KEY:?Set INTERNAL_API_KEY first}"
DITTO_PORT="${DITTO_PORT:-8102}"

if command -v apt-get >/dev/null 2>&1; then
    dpkg -s ffmpeg >/dev/null 2>&1 \
        || (apt-get update && apt-get install -y ffmpeg libgl1 libglib2.0-0)
    # aria2's segmented multi-connection downloads reliably complete the
    # tensorrt_libs wheel below where a single HTTP stream can't - see that
    # comment for why.
    command -v aria2c >/dev/null 2>&1 \
        || (apt-get update && apt-get install -y aria2)
fi

if [[ ! -d "${VENV_DIR}" ]]; then
    python3 -m venv "${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip setuptools wheel

if [[ ! -d "${SRC_DIR}/.git" ]]; then
    git clone https://github.com/antgroup/ditto-talkinghead.git "${SRC_DIR}"
fi
cd "${SRC_DIR}"
git fetch origin
git checkout "${DITTO_GIT_REF}"
test "$(git rev-parse HEAD)" = "${DITTO_GIT_REF}" \
    || { echo "ERROR: ditto-talkinghead checkout did not land on ${DITTO_GIT_REF}" >&2; exit 1; }

# tensorrt==8.6.1's Linux x86_64/CUDA-12 wheel is expected to resolve from
# NVIDIA's own pip index - not verified against a real build, same caveat as
# services/ditto-talkinghead/Dockerfile.
#
# --no-build-isolation: confirmed the hard way. tensorrt's own setup.py
# shells out to `sys.executable -m pip install tensorrt_libs==...` as part
# of its build. Under pip's default build isolation, that subprocess runs
# inside an isolated overlay env that doesn't include pip itself (only the
# build backend's declared requirements), so it fails with "No module named
# pip". --no-build-isolation makes tensorrt's setup.py build against this
# venv directly, which does have a working pip.
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
# Installed explicitly first via aria2c rather than pip's own downloader:
# confirmed the hard way that this 824.8 MB wheel reliably stalls at the
# same byte offset on this pod's network no matter how many single-stream
# resume attempts pip is given (even --resume-retries 20 still exhausted
# every attempt at an identical point) - a single long-lived HTTP stream
# doesn't survive here, but aria2c's segmented multi-connection download
# does. tensorrt's own setup.py re-installs this exact pin as a subprocess
# step during its build (see --no-build-isolation comment above) with no
# flags we control - pre-satisfying it here means that inner step finds it
# already installed and skips straight past the flaky download.
TRT_LIBS_WHL="tensorrt_libs-8.6.1-py2.py3-none-manylinux_2_17_x86_64.whl"
aria2c -x 8 -s 8 -k 1M --max-tries=0 --retry-wait=3 \
    "https://pypi.nvidia.com/tensorrt-libs/${TRT_LIBS_WHL}"
pip install "./${TRT_LIBS_WHL}"
rm -f "./${TRT_LIBS_WHL}"
pip install --no-build-isolation tensorrt==8.6.1 --extra-index-url https://pypi.nvidia.com
pip install \
    librosa tqdm filetype imageio opencv-python-headless scikit-image \
    cython cuda-python imageio-ffmpeg colored polygraphy numpy==2.0.1 huggingface-hub \
    fastapi prometheus-client pydantic python-multipart "uvicorn[standard]"

cp "${SHIM_DIR}/model_downloader.py" "${SHIM_DIR}/shim.py" "${SRC_DIR}/"

export DITTO_MODELS_ROOT="${SRC_DIR}/checkpoints"
python3 model_downloader.py

exec uvicorn shim:app --host 0.0.0.0 --port "${DITTO_PORT}" --workers 1
