"""A small logistic regression in pure Python (no numpy, no scikit-learn).

`_fit_logistic(X, y)` standardises each column (population standard deviation; a constant column is left as
is), starts from zero weights and runs full-batch gradient descent with a fixed step (`iters=800, lr=0.5`).
The same `(X, y)` always gives the same `(w, b, means, stds)`. `_logistic_score(x, model)` returns the
probability for one row. It is slow (pure Python, O(rows x columns x iterations)); `lexical_floor.logistic` holds a
vectorised twin and fast solvers, and a test checks the twin against this one.
"""

import math
from typing import List


def _require_finite(values, what: str) -> None:
    """Raise ValueError if any value is non-finite (NaN/inf).

    A single NaN cell poisons the standardisation and hence the whole weight vector, and a NaN score
    downstream pulls an AUROC toward 0.5 without any warning, so the fit refuses it instead.
    """
    for v in values:
        if not math.isfinite(v):
            raise ValueError(
                f"{what} contains non-finite (NaN/inf) values; refusing to fit/"
                f"score on it (it would silently poison the weight vector). "
                f"Fix the upstream NaN."
            )


def _sigmoid(z: float) -> float:
    if z < -30:
        return 0.0
    if z > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def _fit_logistic(X: List[List[float]], y: List[float], iters: int = 800, lr: float = 0.5):
    """Deterministic standardized full-batch logistic regression (no sklearn)."""
    n, d = len(X), len(X[0])
    for row in X:
        _require_finite(row, "_fit_logistic feature row")
    _require_finite(y, "_fit_logistic labels")
    means = [sum(row[j] for row in X) / n for j in range(d)]
    stds = [(sum((row[j] - means[j]) ** 2 for row in X) / n) ** 0.5 or 1.0 for j in range(d)]
    Xs = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X]
    w = [0.0] * d
    b = 0.0
    for _ in range(iters):
        gw = [0.0] * d
        gb = 0.0
        for xi, yi in zip(Xs, y):
            p = _sigmoid(b + sum(w[j] * xi[j] for j in range(d)))
            err = p - yi
            for j in range(d):
                gw[j] += err * xi[j]
            gb += err
        for j in range(d):
            w[j] -= lr * gw[j] / n
        b -= lr * gb / n
    return w, b, means, stds


def _logistic_score(x: List[float], model) -> float:
    _require_finite(x, "_logistic_score features")
    w, b, means, stds = model
    xs = [(x[j] - means[j]) / stds[j] for j in range(len(x))]
    return _sigmoid(b + sum(w[j] * xs[j] for j in range(len(w))))
