#!/bin/bash
# Train with a preset of scripts/presets.sh (default PRESET_NAME=retarget_ema_prox, the recommended retargeting recipe; e.g. PRESET_NAME=retarget).
# Usage: [PRESET_NAME=<name>] bash scripts/train.sh <log_dir> [extra train.py flags, e.g. --motion_dir data/amass_g1 --seed 1]
# Python: $PYTHON, default "uv run python".
set -eu
cd "$(dirname "$0")/.."
source scripts/presets.sh
NAME=${PRESET_NAME:-retarget_ema_prox}
[ -n "${PRESET[$NAME]+x}" ] || { echo "unknown preset $NAME (one of: ${!PRESET[*]})" >&2; exit 1; }
LOG_DIR=${1:?usage: [PRESET_NAME=<name>] bash scripts/train.sh <log_dir> [train.py flags]}; shift
mkdir -p "$LOG_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}  # the reference runs used 4 CPU threads
echo "preset $NAME: ${PRESET[$NAME]} $*" | tee "$LOG_DIR/preset.txt"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader > "$LOG_DIR/gpu.txt" 2>/dev/null || true
# shellcheck disable=SC2086
PYTHONPATH=src ${PYTHON:-uv run python} -u -m blinkreactor.train --log_dir "$LOG_DIR" ${PRESET[$NAME]} "$@" 2>&1 \
  | tee "$LOG_DIR/stdout.log"
