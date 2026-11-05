#!/usr/bin/env bash
set -euo pipefail

AFM_REPOSITORY=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
AFM_CONFIG="$1"
AFM_PYTHON="$2"
AFM_RUN_ID="$3"
AFM_MAPS="$4"

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export CARTOPY_DATA_DIR="$AFM_MAPS"
MPLCONFIGDIR=$(mktemp -d -t afm_mpl.XXXXXXXX)
export MPLCONFIGDIR
export XDG_CACHE_HOME="$MPLCONFIGDIR"

echo "Slurm job: ${SLURM_JOB_ID:-unknown}; experiment: $AFM_RUN_ID; host: $(hostname)"
"$AFM_PYTHON" -B - <<'PY'
import sys
import torch
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable in this GPU allocation")
probe = torch.ones(1, device="cuda")
assert (probe + 1).item() == 2
print("Python:", sys.executable, flush=True)
print("PyTorch:", torch.__version__, flush=True)
print("GPU:", torch.cuda.get_device_name(0), flush=True)
PY

"$AFM_PYTHON" -B "$AFM_REPOSITORY/scripts/prepare_map_data.py" \
    --data-dir "$AFM_MAPS" --check-only

exec "$AFM_PYTHON" -u "$AFM_REPOSITORY/scripts/run_afm_grid.py" \
    --config "$AFM_CONFIG" --python "$AFM_PYTHON" \
    --run-id "$AFM_RUN_ID" --execute
