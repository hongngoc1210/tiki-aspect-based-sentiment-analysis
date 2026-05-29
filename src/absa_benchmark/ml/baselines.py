"""Scikit-learn baselines for review-level multi-label ABSA."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


def make_word_tfidf(max_features: int = 20000) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=max_features,
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
        sublinear_tf=True,
    )


def make_char_tfidf(max_features: int = 30000) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_df=0.98,
        max_features=max_features,
        lowercase=False,
        sublinear_tf=True,
    )


def make_feature_union(kind: str = "word_char") -> FeatureUnion | TfidfVectorizer:
    if kind == "word":
        return make_word_tfidf()
    if kind == "char":
        return make_char_tfidf()
    if kind == "word_char":
        return FeatureUnion(
            [
                ("word", make_word_tfidf(max_features=20000)),
                ("char", make_char_tfidf(max_features=30000)),
            ]
        )
    raise ValueError(f"Unknown feature kind: {kind}")


def make_classifier(name: str, random_state: int = 42) -> OneVsRestClassifier:
    name = name.lower()
    if name == "logreg":
        base = LogisticRegression(
            C=2.0,
            max_iter=2000,
            solver="liblinear",
            class_weight="balanced",
            random_state=random_state,
        )
    elif name == "linearsvc":
        base = LinearSVC(
            C=1.0,
            class_weight="balanced",
            random_state=random_state,
        )
    elif name == "sgd_logloss":
        base = SGDClassifier(
            loss="log_loss",
            alpha=1e-5,
            class_weight="balanced",
            max_iter=2000,
            tol=1e-4,
            random_state=random_state,
        )
    elif name == "cnb":
        base = ComplementNB(alpha=0.5)
    else:
        raise ValueError(f"Unknown classifier: {name}")
    return OneVsRestClassifier(base, n_jobs=None)


def make_pipeline(classifier: str, features: str, random_state: int = 42) -> Pipeline:
    return Pipeline(
        [
            ("features", make_feature_union(features)),
            ("clf", make_classifier(classifier, random_state=random_state)),
        ]
    )


EXPERIMENTS: Dict[str, Tuple[str, str]] = {
    "lr_word": ("logreg", "word"),
    "lr_word_char": ("logreg", "word_char"),
    "svm_word": ("linearsvc", "word"),
    "svm_char": ("linearsvc", "char"),
    "svm_word_char": ("linearsvc", "word_char"),
    "sgd_word_char": ("sgd_logloss", "word_char"),
    "cnb_word": ("cnb", "word"),
}


def available_experiments() -> Iterable[str]:
    return EXPERIMENTS.keys()


def get_scores(model: Pipeline, texts) -> np.ndarray:
    """Return probability-like or decision scores for OneVsRest classifiers."""

    clf = model.named_steps["clf"]
    transformed = model.named_steps["features"].transform(texts)

    if hasattr(clf, "predict_proba"):
        scores = clf.predict_proba(transformed)
    elif hasattr(clf, "decision_function"):
        scores = clf.decision_function(transformed)
    else:
        scores = clf.predict(transformed)

    return np.asarray(scores)
