import unittest

from reviewpulse.engine import NaiveBayesModel, fit, tokenize


class ReviewPulseTests(unittest.TestCase):
    def setUp(self):
        self.texts = ["great useful product", "excellent and fast", "love this item",
                      "bad broken product", "poor and slow", "hate this item"]
        self.labels = ["positive", "positive", "positive", "negative", "negative", "negative"]

    def test_learns_simple_sentiment(self):
        model = fit(self.texts, self.labels)
        self.assertEqual(model.predict("great and useful"), "positive")
        self.assertEqual(model.predict("broken and poor"), "negative")
        self.assertAlmostEqual(sum(model.probabilities("great item").values()), 1.0)

    def test_unicode_tokens_and_round_trip(self):
        self.assertEqual(tokenize("Café добро 42!"), ["café", "добро", "42"])
        model = fit(self.texts, self.labels)
        self.assertEqual(NaiveBayesModel.from_json(model.to_json()), model)

    def test_rejects_empty_and_single_class_data(self):
        with self.assertRaises(ValueError):
            fit([], [])
        with self.assertRaises(ValueError):
            fit(["only one"], ["positive"])
        with self.assertRaises(ValueError):
            fit(["text", "other"], ["positive", " "])


if __name__ == "__main__":
    unittest.main()
