#!/usr/bin/env bash
set -euo pipefail

python -m src.absa_benchmark.train_dl \
  --data-dir datasets/clean_data \
  --output-dir experiments/results/dl \
  --model bilstm_attention \
  --epochs 10 \
  --batch-size 32
