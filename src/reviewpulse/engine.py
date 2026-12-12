"""Multinomial Naive Bayes for short text classification."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Return lowercase Unicode word and number tokens."""
    return _TOKEN.findall(text.casefold())


@dataclass(frozen=True)
class NaiveBayesModel:
    classes: tuple[str, ...]
    class_documents: dict[str, int]
    vocabulary: tuple[str, ...]
    token_counts: dict[str, dict[str, int]]
    class_token_totals: dict[str, int]
    alpha: float

    def log_scores(self, text: str) -> dict[str, float]:
        words = tokenize(text)
        total_docs = sum(self.class_documents.values())
        vocab_size = max(1, len(self.vocabulary))
        scores = {}
        for label in self.classes:
            score = math.log(self.class_documents[label] / total_docs)
            denominator = self.class_token_totals[label] + self.alpha * vocab_size
            for word, count in Counter(words).items():
                if word in self.vocabulary:
                    numerator = self.token_counts[label].get(word, 0) + self.alpha
                    score += count * math.log(numerator / denominator)
            scores[label] = score
        return scores

    def probabilities(self, text: str) -> dict[str, float]:
        scores = self.log_scores(text)
        maximum = max(scores.values())
        weights = {label: math.exp(score - maximum) for label, score in scores.items()}
        total = sum(weights.values())
        return {label: weights[label] / total for label in self.classes}

    def predict(self, text: str) -> str:
        scores = self.log_scores(text)
        return max(self.classes, key=lambda label: (scores[label], label))

    def to_json(self) -> str:
        return json.dumps({"format": "reviewpulse-model-v1", **asdict(self)},
                          ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, content: str) -> "NaiveBayesModel":
        data = json.loads(content)
        if data.pop("format", None) != "reviewpulse-model-v1":
            raise ValueError("unsupported ReviewPulse model format")
        data["classes"] = tuple(data["classes"])
        data["vocabulary"] = tuple(data["vocabulary"])
        data["class_documents"] = {str(k): int(v) for k, v in data["class_documents"].items()}
        data["class_token_totals"] = {str(k): int(v) for k, v in data["class_token_totals"].items()}
        data["token_counts"] = {str(k): {str(w): int(c) for w, c in value.items()}
                                 for k, value in data["token_counts"].items()}
        model = cls(**data)
        if not model.classes or any(model.class_documents.get(label, 0) < 1
                                    for label in model.classes):
            raise ValueError("invalid class counts in model")
        return model


def fit(texts: Sequence[str], labels: Sequence[str], *, alpha: float = 1.0,
        min_token_count: int = 1) -> NaiveBayesModel:
    if len(texts) != len(labels) or not texts:
        raise ValueError("texts and labels must have the same nonzero length")
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("class labels must be non-empty strings")
    labels = [label.strip() for label in labels]
    if alpha <= 0 or min_token_count < 1:
        raise ValueError("alpha must be positive and min_token_count must be at least 1")
    classes = tuple(sorted(set(labels)))
    if len(classes) < 2:
        raise ValueError("at least two classes are required")
    doc_counts = Counter(labels)
    per_class: dict[str, Counter[str]] = {label: Counter() for label in classes}
    global_counts: Counter[str] = Counter()
    for text, label in zip(texts, labels, strict=True):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("training text must be a non-empty string")
        counts = Counter(tokenize(text))
        per_class[label].update(counts)
        global_counts.update(counts)
    vocabulary = tuple(sorted(word for word, count in global_counts.items()
                              if count >= min_token_count))
    if not vocabulary:
        raise ValueError("training data produced an empty vocabulary")
    token_counts = {label: {word: per_class[label][word] for word in vocabulary}
                    for label in classes}
    totals = {label: sum(token_counts[label].values()) for label in classes}
    return NaiveBayesModel(classes, dict(doc_counts), vocabulary, token_counts,
                           totals, alpha)


def read_csv(path: str | Path, text_column: str, label_column: str | None = None):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if text_column not in names:
            raise ValueError(f"text column {text_column!r} is missing")
        if label_column and label_column not in names:
            raise ValueError(f"label column {label_column!r} is missing")
        texts, labels = [], []
        for line, row in enumerate(reader, start=2):
            text = row.get(text_column, "") or ""
            if not text.strip():
                raise ValueError(f"empty text on CSV line {line}")
            texts.append(text)
            if label_column:
                label = row.get(label_column, "") or ""
                if not label.strip():
                    raise ValueError(f"empty label on CSV line {line}")
                labels.append(label.strip())
    return (texts, labels) if label_column else texts
