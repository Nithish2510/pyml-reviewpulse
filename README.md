# ReviewPulse

ReviewPulse is a compact text sentiment classifier built with a multinomial Naive Bayes model and Python's standard library. It learns token counts from labeled CSV rows, saves a JSON model, and predicts a class with per-class probability scores.

## Features

- Unicode-aware word and number tokenization.
- Laplace smoothing and numerically stable log scoring.
- Two-class or multi-class classification.
- Configurable text/label columns and minimum token frequency.
- Portable JSON model and line-by-line JSON prediction output.
- No third-party runtime dependencies.

## Quick start

Python 3.11 or newer is required.

```console
python -m pip install .
reviewpulse train examples/reviews.csv --text text --label label --model reviews.json
```

Create `new_reviews.csv` with a `text` column, then run:

```console
reviewpulse predict reviews.json new_reviews.csv
```

Run directly from the source checkout:

```console
python -m reviewpulse train examples/reviews.csv
```

## How it works

For each class, the model estimates a document prior and a smoothed token likelihood. At prediction time it adds log likelihoods for tokens in the vocabulary; unknown tokens are ignored. This is a useful baseline for short, clean text and a clear teaching example of a probabilistic classifier.

## Layout and tests

```text
src/reviewpulse/   tokenizer, model, CSV reader, and CLI
tests/             standard-library unit tests
examples/          small illustrative review corpus
docs/              design and limitations
```

```console
python -m unittest discover -s tests -v
```

See [design](docs/design.md) and [known limits](docs/limits.md). The included corpus is for demonstration, not a benchmark.
