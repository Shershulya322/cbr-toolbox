"""Explicit feature-weighted metrics; neighbours always have equal votes."""
import numpy as np

METRICS = ("L1", "L2", "L∞")
METRIC_NAMES = {"L1": "Манхэттенское расстояние", "L2": "Евклидово расстояние", "L∞": "Расстояние Чебышёва"}
FORMULAS = {"L1": "Σ wᵢ |xᵢ − yᵢ|", "L2": "√(Σ wᵢ (xᵢ − yᵢ)²)", "L∞": "max wᵢ |xᵢ − yᵢ|"}


def validate_weights(weights, n_features):
    w = np.ones(n_features) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n_features,) or not np.isfinite(w).all() or (w < 0).any() or not (w > 0).any():
        raise ValueError("Веса должны быть конечными, неотрицательными; хотя бы один вес > 0.")
    return w


def pairwise_distances(x, y, metric="L2", weights=None):
    x, y = np.atleast_2d(np.asarray(x, float)), np.atleast_2d(np.asarray(y, float))
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Расстояния требуют согласованных конечных числовых признаков.")
    w = validate_weights(weights, x.shape[1])
    with np.errstate(over="ignore", invalid="ignore"):
        delta = np.abs(x[:, None, :] - y[None, :, :])
        if metric == "L1":
            result = (delta * w).sum(axis=2)
        elif metric == "L2":
            result = np.sqrt((delta ** 2 * w).sum(axis=2))
        elif metric == "L∞":
            result = (delta * w).max(axis=2)
        else:
            raise ValueError("Неизвестная метрика. Выберите L1, L2 или L∞.")
    if not np.isfinite(result).all():
        raise ValueError("Переполнение при вычислении расстояний: уменьшите значения/веса или включите масштабирование.")
    return result
