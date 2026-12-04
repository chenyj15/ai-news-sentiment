"""Small, dependency-free statistics: intervals, F1, bootstrap, paired tests."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def per_class_f1(gold: Sequence[str], pred: Sequence[str], classes: Sequence[str]) -> dict:
    g, p = np.asarray(gold), np.asarray(pred)
    out = {}
    for c in classes:
        tp = int(np.sum((g == c) & (p == c)))
        fp = int(np.sum((g != c) & (p == c)))
        fn = int(np.sum((g == c) & (p != c)))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[c] = {
            "precision": prec,
            "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "support": int(np.sum(g == c)),
        }
    return out


def macro_f1(gold: Sequence[str], pred: Sequence[str], classes: Sequence[str]) -> float:
    return float(np.mean([v["f1"] for v in per_class_f1(gold, pred, classes).values()]))


def accuracy(gold: Sequence[str], pred: Sequence[str]) -> float:
    g, p = np.asarray(gold), np.asarray(pred)
    return float(np.mean(g == p)) if len(g) else 0.0


def confusion(gold: Sequence[str], pred: Sequence[str], classes: Sequence[str]) -> list[list[int]]:
    g, p = np.asarray(gold), np.asarray(pred)
    return [[int(np.sum((g == a) & (p == b))) for b in classes] for a in classes]


def bootstrap_ci(
    gold: Sequence[str],
    pred: Sequence[str],
    metric: Callable[[np.ndarray, np.ndarray], float],
    n: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    g, p = np.asarray(gold), np.asarray(pred)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n, len(g)))
    values = np.array([metric(g[i], p[i]) for i in idx])
    return (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if n == 0:
        return 1.0
    probs = [math.comb(n, i) / 2**n for i in range(n + 1)]
    return min(1.0, sum(q for q in probs if q <= probs[only_a] + 1e-12))
