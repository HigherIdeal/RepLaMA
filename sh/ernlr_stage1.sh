#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${1:-$ROOT_DIR/cfg/ernlr_stage1.yaml}"
TIMESTAMP="$(date +%y%m%d_%H%M%S)"
LOG_DIR="$ROOT_DIR/log/stage1"
LOG_PATH="$LOG_DIR/$TIMESTAMP.log"

export WORLD_SIZE="${WORLD_SIZE:-1}"
export LOCAL_RANK="${LOCAL_RANK:-0}"
export RANK="${RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export PYTHONUNBUFFERED=1

cd "$ROOT_DIR"
mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_PATH") 2>&1
echo "Logging to: $LOG_PATH"
python scripts/ernlr_stage1.py --config "$CONFIG_PATH"
