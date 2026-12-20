#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TORCHRUN=${TORCHRUN:-torchrun}
NUM_GPUS=${NUM_GPUS:-2}
MASTER_PORT=${MASTER_PORT:-29500}
CONFIG_PATH=${CONFIG_PATH:-$ROOT_DIR/configs/llama1b_gsm8k_k8.json}

cd "$ROOT_DIR"
exec "$TORCHRUN" --master_port "$MASTER_PORT" --nproc_per_node "$NUM_GPUS" train.py "$CONFIG_PATH"
