#!/usr/bin/env bash
# Run inside an allocated compute job. Additional training arguments override config.
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/run_afm.sh CONFIG [--dry-run | TRAINING_ARGUMENTS...]" >&2
  exit 2
fi
CONFIG=$(realpath -- "$1")
shift
PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# Config is trusted local Bash code.
source "$CONFIG"
: "${ARRAYS_DIR:?Set ARRAYS_DIR in config}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR in config}"
: "${PYTHON_BIN:=python}"
if [[ "$ARRAYS_DIR" != /* || "$OUTPUT_DIR" != /* ]]; then
  echo "ARRAYS_DIR and OUTPUT_DIR must be absolute paths." >&2
  exit 2
fi
cd "$PROJECT_ROOT"
COMMAND=("$PYTHON_BIN" -u scripts/train_cnn_afm_mlp.py
  "${TRAIN_ARGS[@]}" --arrays-dir "$ARRAYS_DIR" --output-dir "$OUTPUT_DIR")
if [[ "${1:-}" == --dry-run ]]; then
  printf '%q ' "${COMMAND[@]}"
  printf '\n'
  exit 0
fi
if [[ ! -d "$ARRAYS_DIR" ]]; then
  echo "Data directory does not exist: $ARRAYS_DIR" >&2
  exit 2
fi
exec "${COMMAND[@]}" "$@"
