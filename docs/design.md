# Design notes

ReviewPulse uses a multinomial Naive Bayes model. Text is case-folded and split into
Unicode word/number tokens. Training stores document counts per class and token counts
per class. Laplace smoothing prevents an unseen token from making a class probability zero.
Predictions use log probabilities to avoid underflow, then a softmax-style normalization
provides comparable class probabilities.

The classifier is intentionally small and inspectable. The CSV interface allows custom
text and label columns, and the JSON model is portable between training and prediction runs.
