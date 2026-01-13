import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def permutation_importance_pr_auc(model, X, y, n_repeats=3, random_state=42):
    rng = np.random.default_rng(random_state)
    base = average_precision_score(y, model.predict_proba(X)[:, 1])

    importances = np.zeros(X.shape[1], dtype=float)

    for j in range(X.shape[1]):
        scores = []
        for _ in range(n_repeats):
            Xp = X.copy()
            idx = rng.permutation(X.shape[0])
            Xp[:, j] = Xp[idx, j]
            score = average_precision_score(y, model.predict_proba(Xp)[:, 1])
            scores.append(base - score)
        importances[j] = float(np.mean(scores))

    return base, importances