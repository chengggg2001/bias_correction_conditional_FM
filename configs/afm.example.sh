# Copy to afm.local.sh and edit. This is a Bash file, sourced by run_afm.sh.
# Example settings only, not a reconstruction of an existing experiment.
ARRAYS_DIR="/replace/with/shared/data/arrays_1980_2022"
OUTPUT_DIR="/replace/with/persistent/results/afm_run_001"
PYTHON_BIN="python"
TRAIN_ARGS=(
  --initial wrf_encoder
  --velocity-condition none
  --encoder-weight trained
  --encoder-base-channels 16
  --wrf-input wrf_regridded
  --wrf-rain-transform log
  --velocity-model cnn
  --epochs 100
  --batch-size 32
  --num-workers 4
  --train-time-samples 1
  --learning-rate 2e-4
  --encoder-learning-rate 1e-5
  --encoder-dropout 0.2
  --velocity-dropout 0.1
  --encoder-penalty-lambda 0.0
  --seed 42
)
