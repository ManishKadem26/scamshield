"""Baseline classifier: TF-IDF into Logistic Regression.

Character n-grams sit next to word n-grams because scam texts are full of deliberate
misspellings ("eK.Y.C", "Electrlclty") and Hinglish has no standard spelling.
"""

import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .text import ml_text

log = logging.getLogger(__name__)


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        # The token pattern keeps Devanagari vowel signs, which \w drops.
                        (
                            "word",
                            TfidfVectorizer(
                                preprocessor=ml_text,
                                token_pattern=r"[\w\u0900-\u097f]{2,}",
                                ngram_range=(1, 2),
                                min_df=2,
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                preprocessor=ml_text,
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                min_df=3,
                                max_features=60_000,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
            ("clf", LogisticRegression(C=3.0, max_iter=2000)),
        ]
    )


def sample_weights(labels: Sequence[int], sources: Sequence[str]) -> list[float]:
    """Give every (source, label) pair the same total weight.

    Nearly all Indian messages in the training data are scams and nearly all genuine ones
    are chat from another country. Unweighted, the model learns "mentions an Indian bank"
    as a scam signal. Balancing the classes inside each source removes that shortcut.
    """
    pairs = list(zip(sources, labels, strict=True))
    counts = Counter(pairs)
    return [len(pairs) / (len(counts) * counts[p]) for p in pairs]


class Classifier:
    """Thin wrapper so the service still runs, rules-only, when no model file exists."""

    def __init__(self, path: Path):
        self._pipeline = None
        self.version = "rules-only"
        if path.exists():
            # joblib files can execute code when loaded. Only load a file this repo trained.
            bundle = joblib.load(path)
            self._pipeline, self.version = bundle["pipeline"], bundle["version"]
        else:
            log.warning("No model at %s: running with rules only. Run scripts/train.py.", path)

    def predict(self, text: str) -> float | None:
        if self._pipeline is None:
            return None
        return float(self._pipeline.predict_proba([text])[0, 1])
