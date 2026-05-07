#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python3 eval.py \
  --checkpoint checkpoints/model_best.pt \
  --cfg_file configs/binparam_pymaf_res50_mix_best.yaml \
  --dataset 3dpw \
  --batch_size "${BATCH_SIZE:-32}" \
  --num_workers "${NUM_WORKERS:-8}" \
  --log_freq "${LOG_FREQ:-50}" \
  --skip_layer_stats \
  --expected_pve 127.4 \
  --expected_mpjpe 108.9 \
  --expected_recon_error 65.0 \
  --tolerance_mm "${TOLERANCE_MM:-1.0}" \
  "$@"
