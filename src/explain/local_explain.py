import numpy as np


def local_occlusion_explain(model, x_row, feature_medians, top_k=10):
    x_row = x_row.astype(float).reshape(1, -1)
    base = float(model.predict_proba(x_row)[:, 1][0])

    impacts = []
    for j in range(x_row.shape[1]):
        x_mod = x_row.copy()
        x_mod[0, j] = feature_medians[j]
        p = float(model.predict_proba(x_mod)[:, 1][0])
        impacts.append(base - p)

    impacts = np.array(impacts, dtype=float)
    order = np.argsort(np.abs(impacts))[::-1][:top_k]
    return base, order.tolist(), impacts[order].tolist()