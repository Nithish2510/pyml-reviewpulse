"""A small text classification toolkit."""

from .engine import NaiveBayesModel, fit, tokenize

__all__ = ["NaiveBayesModel", "fit", "tokenize"]
__version__ = "1.0.0"
