#!/usr/bin/env bash
set -euo pipefail

python -m src.absa_benchmark.train_ml \
  --data-dir datasets/clean_data \
  --output-dir experiments/results/ml \
  --models lr_word svm_word svm_char svm_word_char sgd_word_char cnb_word
