"""Dataset loading and transformation utilities for Tiki ABSA.

The original JSON format is review-level and each review can contain multiple
labels:

{
    "text": "...",
    "labels": [[start, end, span_text, "Aspect#Sentiment"], ...]
}

This module keeps that multi-label nature instead of taking only the first
label of each review.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from .constants import (
    ASPECTS,
    SENTIMENTS,
    NOT_MENTIONED,
    ASPECT_CONDITIONED_LABELS,
    build_pair_labels,
)


@dataclass(frozen=True)
class ABSASample:
    text: str
    labels: Tuple[str, ...]


def normalize_text(text: str) -> str:
    """Lightweight Vietnamese review normalization.

    The goal is to preserve Vietnamese characters while removing excessive
    whitespace and very noisy symbols. Do not over-clean because punctuation,
    emojis, repeated characters, and slang can be sentiment cues.
    """

    if not isinstance(text, str):
        return ""
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def parse_pair_label(label: str) -> Tuple[str, str]:
    if "#" not in label:
        raise ValueError(f"Invalid ABSA label {label!r}. Expected format 'Aspect#Sentiment'.")
    aspect, sentiment = label.split("#", 1)
    return aspect.strip(), sentiment.strip()


def read_json_samples(path: str | Path, clean_text: bool = True) -> List[ABSASample]:
    """Read one split file and return review-level multi-label samples."""

    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    samples: List[ABSASample] = []
    for item in raw_data:
        text = item.get("text", "")
        if clean_text:
            text = normalize_text(text)

        labels: List[str] = []
        for label_info in item.get("labels", []):
            if len(label_info) >= 4:
                label = str(label_info[3]).strip()
                if "#" in label:
                    labels.append(label)

        # De-duplicate repeated labels inside the same review while preserving order.
        labels = list(dict.fromkeys(labels))
        if text and labels:
            samples.append(ABSASample(text=text, labels=tuple(labels)))
    return samples


def load_splits(
    data_dir: str | Path = "src/clean_data",
    train_name: str = "train.json",
    dev_name: str = "dev.json",
    test_name: str = "test.json",
) -> Dict[str, List[ABSASample]]:
    data_dir = Path(data_dir)
    return {
        "train": read_json_samples(data_dir / train_name),
        "dev": read_json_samples(data_dir / dev_name),
        "test": read_json_samples(data_dir / test_name),
    }


def infer_pair_labels(samples_by_split: Mapping[str, Sequence[ABSASample]]) -> List[str]:
    """Infer labels from data, then order them by the canonical schema when possible."""

    observed = set()
    for samples in samples_by_split.values():
        for sample in samples:
            observed.update(sample.labels)

    canonical = build_pair_labels()
    ordered = [label for label in canonical if label in observed]
    extras = sorted(observed - set(canonical))
    return ordered + extras


def samples_to_multilabel_arrays(
    samples: Sequence[ABSASample],
    pair_labels: Sequence[str] | None = None,
) -> Tuple[List[str], np.ndarray, List[str]]:
    """Convert review-level samples into X text and Y multi-hot matrix."""

    pair_labels = list(pair_labels or build_pair_labels())
    label_to_idx = {label: idx for idx, label in enumerate(pair_labels)}
    texts = [sample.text for sample in samples]
    y = np.zeros((len(samples), len(pair_labels)), dtype=np.int64)

    for row_idx, sample in enumerate(samples):
        for label in sample.labels:
            if label in label_to_idx:
                y[row_idx, label_to_idx[label]] = 1
    return texts, y, pair_labels


def samples_to_instance_classification(
    samples: Sequence[ABSASample],
) -> Tuple[List[str], List[str]]:
    """Duplicate each review once per Aspect#Sentiment label.

    This is less faithful than review-level multi-label classification, but it
    is useful as a secondary baseline or for simple multiclass experiments.
    """

    texts: List[str] = []
    labels: List[str] = []
    for sample in samples:
        for label in sample.labels:
            texts.append(sample.text)
            labels.append(label)
    return texts, labels


def _resolve_sentiment(sentiments: List[str], strategy: str = "majority") -> str:
    """Resolve rare cases where one aspect has multiple sentiments in one review."""

    if not sentiments:
        return NOT_MENTIONED
    if len(set(sentiments)) == 1:
        return sentiments[0]

    if strategy == "negative_priority":
        for sentiment in ["Tiêu cực", "Bình thường", "Tích cực"]:
            if sentiment in sentiments:
                return sentiment
    if strategy == "positive_priority":
        for sentiment in ["Tích cực", "Bình thường", "Tiêu cực"]:
            if sentiment in sentiments:
                return sentiment

    # Default: majority vote, then negative-priority tie-break.
    counts = Counter(sentiments)
    max_count = max(counts.values())
    candidates = [s for s, c in counts.items() if c == max_count]
    for sentiment in ["Tiêu cực", "Bình thường", "Tích cực"]:
        if sentiment in candidates:
            return sentiment
    return candidates[0]


def samples_to_aspect_conditioned(
    samples: Sequence[ABSASample],
    aspects: Sequence[str] | None = None,
    resolve_strategy: str = "majority",
) -> pd.DataFrame:
    """Create aspect-conditioned examples.

    Each review is expanded into one example per aspect:

        input_text = "[ASPECT] Dịch vụ [TEXT] giao nhanh nhưng hàng lỗi"
        label      = "Tích cực" / "Tiêu cực" / "Bình thường" / "Không đề cập"
    """

    aspects = list(aspects or ASPECTS)
    rows = []

    for sample_id, sample in enumerate(samples):
        aspect_to_sentiments: Dict[str, List[str]] = defaultdict(list)
        for label in sample.labels:
            aspect, sentiment = parse_pair_label(label)
            aspect_to_sentiments[aspect].append(sentiment)

        for aspect in aspects:
            sentiment = _resolve_sentiment(aspect_to_sentiments.get(aspect, []), resolve_strategy)
            rows.append(
                {
                    "sample_id": sample_id,
                    "aspect": aspect,
                    "text": sample.text,
                    "input_text": f"[ASPECT] {aspect} [TEXT] {sample.text}",
                    "label": sentiment,
                    "label_id": ASPECT_CONDITIONED_LABELS.index(sentiment),
                }
            )
    return pd.DataFrame(rows)


def dataset_statistics(samples_by_split: Mapping[str, Sequence[ABSASample]]) -> Dict[str, object]:
    """Return useful dataset statistics for README/reporting."""

    pair_counter: Counter[str] = Counter()
    aspect_counter: Counter[str] = Counter()
    sentiment_counter: Counter[str] = Counter()
    split_stats = {}

    for split, samples in samples_by_split.items():
        n_labels = sum(len(s.labels) for s in samples)
        split_stats[split] = {
            "reviews": len(samples),
            "label_instances": n_labels,
            "avg_labels_per_review": round(n_labels / max(len(samples), 1), 4),
        }
        for sample in samples:
            for label in sample.labels:
                pair_counter[label] += 1
                aspect, sentiment = parse_pair_label(label)
                aspect_counter[aspect] += 1
                sentiment_counter[sentiment] += 1

    return {
        "splits": split_stats,
        "pair_distribution": dict(pair_counter.most_common()),
        "aspect_distribution": dict(aspect_counter.most_common()),
        "sentiment_distribution": dict(sentiment_counter.most_common()),
        "pair_labels": infer_pair_labels(samples_by_split),
    }


def save_label_schema(pair_labels: Sequence[str], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    schema = {
        "pair_labels": list(pair_labels),
        "aspects": ASPECTS,
        "sentiments": SENTIMENTS,
        "aspect_conditioned_labels": ASPECT_CONDITIONED_LABELS,
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(schema, f, ensure_ascii=False, indent=2)
