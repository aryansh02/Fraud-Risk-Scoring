from __future__ import annotations

import numpy as np


def decision_from_prob(p: np.ndarray, t_review: float, t_block: float) -> np.ndarray:
    out = np.full(p.shape, "APPROVE", dtype=object)
    out[p >= t_review] = "REVIEW"
    out[p >= t_block] = "BLOCK"
    return out