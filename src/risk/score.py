from __future__ import annotations

import numpy as np


def build_ecdf_map(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.clip(p.astype(float), 0.0, 1.0)
    x, counts = np.unique(p, return_counts=True)
    cdf = np.cumsum(counts).astype(float) / float(p.size)
    return x, cdf


def risk_score_from_ecdf(p: np.ndarray, x: np.ndarray, cdf: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(float), 0.0, 1.0)
    s = np.interp(p, x, cdf)
    return np.clip(100.0 * s, 0.0, 100.0)