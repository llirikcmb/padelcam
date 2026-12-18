"""The gradient-boosted trees the hit scorer and the in-play model share:
small (depth 3, 200 rounds) and regularised, because a few thousand
labelled samples are all there is."""

from __future__ import annotations

import numpy as np


def classifier():
    """A fresh, untrained gradient-boosted classifier."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=200,
        l2_regularization=1.0,
        min_samples_leaf=20,
        random_state=0,
    )


def log_odds(est, X: np.ndarray, eps: float) -> np.ndarray:
    """Log-odds of class 1, probabilities clipped to eps .. 1 - eps."""
    if not len(X):
        return np.zeros(0)
    p = np.clip(est.predict_proba(X)[:, 1], eps, 1 - eps)
    return np.log(p / (1 - p))
