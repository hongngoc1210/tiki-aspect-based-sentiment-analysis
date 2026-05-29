"""Train classical ML baselines for multi-label Tiki ABSA.

Example:
    python -m src.absa_benchmark.train_ml --models lr_word svm_word_char
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import joblib
import numpy as np

from .data import (
    dataset_statistics,
    infer_pair_labels,
    load_splits,
    samples_to_multilabel_arrays,
    save_label_schema,
)
from .metrics import (
    metrics_to_flat_row,
    multilabel_absa_metrics,
    save_json,
    save_metrics_table,
    scores_to_predictions,
    tune_thresholds,
)
from .ml.baselines import EXPERIMENTS, available_experiments, get_scores, make_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ML baselines for Tiki ABSA.")
    parser.add_argument("--data-dir", default="src/clean_data", help="Directory containing train/dev/test JSON files.")
    parser.add_argument("--output-dir", default="experiments/results/ml", help="Output directory.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["lr_word", "svm_word", "svm_char", "svm_word_char", "sgd_word_char", "cnb_word"],
        choices=list(available_experiments()),
        help="Experiment names to run.",
    )
    parser.add_argument("--no-threshold-tuning", action="store_true", help="Use default thresholds instead of dev-set tuning.")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(args.data_dir)
    pair_labels = infer_pair_labels(splits)
    save_label_schema(pair_labels, output_dir / "label_schema.json")
    save_json(dataset_statistics(splits), output_dir / "dataset_statistics.json")

    train_texts, y_train, _ = samples_to_multilabel_arrays(splits["train"], pair_labels)
    dev_texts, y_dev, _ = samples_to_multilabel_arrays(splits["dev"], pair_labels)
    test_texts, y_test, _ = samples_to_multilabel_arrays(splits["test"], pair_labels)

    rows: List[dict] = []
    print(f"Loaded splits: train={len(train_texts)}, dev={len(dev_texts)}, test={len(test_texts)}")
    print(f"Using {len(pair_labels)} pair labels: {pair_labels}")

    for exp_name in args.models:
        clf_name, feature_kind = EXPERIMENTS[exp_name]
        print(f"\n=== Training {exp_name}: classifier={clf_name}, features={feature_kind} ===")
        model = make_pipeline(clf_name, feature_kind, random_state=args.random_state)
        model.fit(train_texts, y_train)

        dev_scores = get_scores(model, dev_texts)
        test_scores = get_scores(model, test_texts)

        if args.no_threshold_tuning:
            # Probabilistic models use 0.5; signed-margin models use 0.0.
            default_t = 0.5 if dev_scores.min() >= 0 and dev_scores.max() <= 1 else 0.0
            thresholds = np.full(len(pair_labels), default_t)
        else:
            thresholds = tune_thresholds(y_dev, dev_scores)

        dev_pred = scores_to_predictions(dev_scores, thresholds)
        test_pred = scores_to_predictions(test_scores, thresholds)

        dev_metrics = multilabel_absa_metrics(y_dev, dev_pred, pair_labels)
        test_metrics = multilabel_absa_metrics(y_test, test_pred, pair_labels)

        rows.append(metrics_to_flat_row(dev_metrics, exp_name, "dev"))
        rows.append(metrics_to_flat_row(test_metrics, exp_name, "test"))

        exp_dir = output_dir / exp_name
        exp_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, exp_dir / "model.joblib")
        np.save(exp_dir / "thresholds.npy", thresholds)
        np.save(exp_dir / "dev_scores.npy", dev_scores)
        np.save(exp_dir / "test_scores.npy", test_scores)
        np.save(exp_dir / "dev_predictions.npy", dev_pred)
        np.save(exp_dir / "test_predictions.npy", test_pred)
        save_json({"thresholds": thresholds.tolist()}, exp_dir / "thresholds.json")
        save_json(dev_metrics, exp_dir / "dev_metrics.json")
        save_json(test_metrics, exp_dir / "test_metrics.json")

        print(
            f"{exp_name} | dev pair_macro_f1={dev_metrics['pair_macro_f1']:.4f} "
            f"| test pair_macro_f1={test_metrics['pair_macro_f1']:.4f} "
            f"| test pair_micro_f1={test_metrics['pair_micro_f1']:.4f}"
        )

    save_metrics_table(rows, output_dir / "ml_results_summary.csv")
    print(f"\nSaved ML benchmark results to: {output_dir}")


if __name__ == "__main__":
    main()
