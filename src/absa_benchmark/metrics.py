"""Common metrics for multi-label ABSA experiments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)

from .constants import ASPECTS, SENTIMENTS
from .data import parse_pair_label


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def scores_to_predictions(scores: np.ndarray, thresholds: float | Sequence[float] = 0.5) -> np.ndarray:
    thresholds_arr = np.asarray(thresholds, dtype=float)
    if thresholds_arr.ndim == 0:
        thresholds_arr = np.full(scores.shape[1], float(thresholds_arr))
    return (scores >= thresholds_arr.reshape(1, -1)).astype(int)


def tune_thresholds(
    y_true: np.ndarray,
    scores: np.ndarray,
    average: str = "macro",
    n_grid: int = 41,
) -> np.ndarray:
    """Tune one threshold per label on validation scores.

    Works with probabilities or raw decision scores. For each label, thresholds
    are searched between the 1st and 99th score percentiles to avoid extreme
    outliers. If a label has no positive validation sample, threshold 0.5 is used
    for probability-like scores and 0.0 for signed decision scores.
    """

    thresholds = []
    is_probability_like = float(np.nanmin(scores)) >= 0.0 and float(np.nanmax(scores)) <= 1.0
    fallback = 0.5 if is_probability_like else 0.0

    for j in range(y_true.shape[1]):
        y_j = y_true[:, j]
        s_j = scores[:, j]
        if y_j.sum() == 0:
            thresholds.append(fallback)
            continue

        lo, hi = np.percentile(s_j, [1, 99])
        if lo == hi:
            grid = np.array([fallback])
        else:
            grid = np.linspace(lo, hi, n_grid)

        best_t = fallback
        best_f1 = -1.0
        for t in grid:
            pred = (s_j >= t).astype(int)
            score = f1_score(y_j, pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        thresholds.append(best_t)
    return np.asarray(thresholds, dtype=float)


def _project_pair_to_aspect(y: np.ndarray, pair_labels: Sequence[str]) -> np.ndarray:
    aspect_to_cols = {aspect: [] for aspect in ASPECTS}
    for idx, label in enumerate(pair_labels):
        aspect, _ = parse_pair_label(label)
        aspect_to_cols.setdefault(aspect, []).append(idx)

    projected = np.zeros((y.shape[0], len(ASPECTS)), dtype=int)
    for a_idx, aspect in enumerate(ASPECTS):
        cols = aspect_to_cols.get(aspect, [])
        if cols:
            projected[:, a_idx] = y[:, cols].max(axis=1)
    return projected


def _project_pair_to_sentiment(y: np.ndarray, pair_labels: Sequence[str]) -> np.ndarray:
    sentiment_to_cols = {sentiment: [] for sentiment in SENTIMENTS}
    for idx, label in enumerate(pair_labels):
        _, sentiment = parse_pair_label(label)
        sentiment_to_cols.setdefault(sentiment, []).append(idx)

    projected = np.zeros((y.shape[0], len(SENTIMENTS)), dtype=int)
    for s_idx, sentiment in enumerate(SENTIMENTS):
        cols = sentiment_to_cols.get(sentiment, [])
        if cols:
            projected[:, s_idx] = y[:, cols].max(axis=1)
    return projected


def multilabel_absa_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pair_labels: Sequence[str],
) -> Dict[str, object]:
    """Compute pair-level, aspect-level, and sentiment-level metrics."""

    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    pair_report = classification_report(
        y_true,
        y_pred,
        target_names=list(pair_labels),
        zero_division=0,
        output_dict=True,
    )

    aspect_true = _project_pair_to_aspect(y_true, pair_labels)
    aspect_pred = _project_pair_to_aspect(y_pred, pair_labels)
    sentiment_true = _project_pair_to_sentiment(y_true, pair_labels)
    sentiment_pred = _project_pair_to_sentiment(y_pred, pair_labels)

    metrics: Dict[str, object] = {
        "pair_micro_precision": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "pair_micro_recall": recall_score(y_true, y_pred, average="micro", zero_division=0),
        "pair_micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "pair_macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "pair_weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "pair_subset_accuracy": accuracy_score(y_true, y_pred),
        "pair_hamming_loss": hamming_loss(y_true, y_pred),
        "aspect_micro_f1": f1_score(aspect_true, aspect_pred, average="micro", zero_division=0),
        "aspect_macro_f1": f1_score(aspect_true, aspect_pred, average="macro", zero_division=0),
        "sentiment_micro_f1": f1_score(sentiment_true, sentiment_pred, average="micro", zero_division=0),
        "sentiment_macro_f1": f1_score(sentiment_true, sentiment_pred, average="macro", zero_division=0),
        "pair_classification_report": pair_report,
    }
    return metrics


def metrics_to_flat_row(metrics: Dict[str, object], model_name: str, split: str) -> Dict[str, object]:
    row = {"model": model_name, "split": split}
    for key, value in metrics.items():
        if isinstance(value, (float, int, np.floating, np.integer)):
            row[key] = float(value)
    return row


def save_json(obj: Dict[str, object], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_convert)


def save_metrics_table(rows: Iterable[Dict[str, object]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows)).to_csv(path, index=False, encoding="utf-8-sig")
