#!/bin/bash
set -euo pipefail

IMAGE="${DS4_IMAGE:-nvcr.io/nvidia/pytorch:25.05-py3}"
MODEL_DIR="${DS4_MODEL_DIR:-/mnt/shared_data/models}"

docker run --gpus all --rm -it \
    -v "$(pwd):/workspace" \
    -v "${MODEL_DIR}:/models:ro" \
    "${IMAGE}" bash
