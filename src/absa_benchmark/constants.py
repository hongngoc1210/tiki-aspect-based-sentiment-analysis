"""Shared label schema for the Tiki ABSA benchmark."""

from __future__ import annotations

from typing import Iterable, List

ASPECTS: List[str] = [
    "Dịch vụ",
    "Chất lượng sản phẩm",
    "Giá cả",
    "Khác",
]

SENTIMENTS: List[str] = [
    "Tích cực",
    "Tiêu cực",
    "Bình thường",
]

NOT_MENTIONED = "Không đề cập"
ASPECT_CONDITIONED_LABELS: List[str] = [NOT_MENTIONED] + SENTIMENTS


def build_pair_labels(
    aspects: Iterable[str] | None = None,
    sentiments: Iterable[str] | None = None,
) -> List[str]:
    """Return the canonical Aspect#Sentiment label list.

    The order is fixed so that every experiment uses exactly the same output
    vector layout.
    """

    aspects = list(aspects or ASPECTS)
    sentiments = list(sentiments or SENTIMENTS)
    return [f"{aspect}#{sentiment}" for aspect in aspects for sentiment in sentiments]
