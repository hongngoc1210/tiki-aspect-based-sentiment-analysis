#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="${1:-vinai/phobert-base-v2}"

python -m src.absa_benchmark.train_transformer_aspect_conditioned \
  --data-dir datasets/clean_data \
  --output-dir experiments/results/transformer_aspect_conditioned \
  --model-name "$MODEL_NAME" \
  --epochs 5 \
  --batch-size 8 \
  --max-length 256
