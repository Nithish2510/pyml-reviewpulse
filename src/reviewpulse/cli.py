"""Command-line interface for ReviewPulse."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .engine import NaiveBayesModel, fit, read_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="reviewpulse", description="Classify short text with Naive Bayes.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train from a labeled CSV")
    train.add_argument("csv")
    train.add_argument("--text", default="text")
    train.add_argument("--label", default="label")
    train.add_argument("--model", default="reviewpulse-model.json")
    train.add_argument("--alpha", type=float, default=1.0)
    train.add_argument("--min-token-count", type=int, default=1)
    predict = commands.add_parser("predict", help="classify each row of a text CSV")
    predict.add_argument("model")
    predict.add_argument("csv")
    predict.add_argument("--text", default="text")
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            texts, labels = read_csv(args.csv, args.text, args.label)
            model = fit(texts, labels, alpha=args.alpha, min_token_count=args.min_token_count)
            Path(args.model).write_text(model.to_json(), encoding="utf-8")
            print(json.dumps({"model": args.model, "documents": len(texts),
                              "classes": model.classes, "vocabulary_size": len(model.vocabulary)}, indent=2))
        else:
            model = NaiveBayesModel.from_json(Path(args.model).read_text(encoding="utf-8"))
            texts = read_csv(args.csv, args.text)
            print(json.dumps([{"row": index + 1, "prediction": model.predict(text),
                               "probabilities": model.probabilities(text)}
                              for index, text in enumerate(texts)], ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"reviewpulse: error: {exc}\n")
