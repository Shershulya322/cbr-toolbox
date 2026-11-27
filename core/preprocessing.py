import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from core.data_io import ID
from core.knn import encode_labels


class Preprocessor:
    def __init__(self, scaling="none", missing="error"):
        if scaling not in ("none", "standard", "minmax") or missing not in ("error", "median"):
            raise ValueError("Неизвестный способ подготовки данных.")
        self.scaling, self.missing = scaling, missing
        self.scaler = None

    def fit(self, x):
        x = np.asarray(x, float)
        if np.isnan(x).all(axis=0).any():
            raise ValueError("В обучающей части признак полностью пуст: медиану вычислить нельзя.")
        if np.isinf(x).any() or (np.isnan(x).any() and self.missing == "error"):
            raise ValueError("В обучающей части есть пропуски или бесконечности.")
        self.medians = np.nanmedian(x, axis=0)
        filled = np.where(np.isnan(x), self.medians, x)
        if self.scaling != "none":
            self.scaler = StandardScaler() if self.scaling == "standard" else MinMaxScaler()
            self.scaler.fit(filled)
        return self

    def transform(self, x):
        x = np.asarray(x, float)
        if np.isinf(x).any() or (np.isnan(x).any() and self.missing == "error"):
            raise ValueError("В объекте есть пропуски или бесконечные значения.")
        filled = np.where(np.isnan(x), self.medians, x)
        return filled if self.scaler is None else self.scaler.transform(filled)


def split_ids(frame, target, test_size=0.2, seed=42, stratify=True, keep_in_train=()):
    if not 0.05 <= test_size <= 0.5:
        raise ValueError("Доля контроля должна быть от 0.05 до 0.5.")
    if not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("Seed должен быть целым от 0 до 2³²−1.")
    try:
        train, test = train_test_split(frame[ID].tolist(), test_size=test_size, random_state=seed,
                                      stratify=encode_labels(frame[target]) if stratify else None)
    except ValueError as exc:
        raise ValueError("Стратифицированное разбиение невозможно: проверьте размеры классов и долю контроля. "
                         "Можно явно выключить стратификацию или добавить данные.") from exc
    pinned = set(keep_in_train)
    if pinned.intersection(test):
        labels = frame.set_index(ID)[target]
        available = {}
        for index, rid in enumerate(train):
            if rid not in pinned:
                key = labels[rid] if stratify else None
                available.setdefault(key, []).append(index)
        for index, rid in enumerate(test):
            if rid in pinned:
                candidates = available.get(labels[rid] if stratify else None)
                if not candidates:
                    raise ValueError("Для нового разбиения не хватает строк без копий. Уменьшите долю контроля или удалите часть копий.")
                replacement = candidates.pop()
                train[replacement], test[index] = rid, train[replacement]
    train_set = frame[frame[ID].isin(train)]
    if train_set[target].nunique() < 2:
        raise ValueError("В обучающей части осталось меньше двух классов; измените разбиение.")
    return train, test


def cv_indices(labels, folds=5, seed=42, groups=None):
    y = encode_labels(labels)
    if not isinstance(folds, int) or folds < 2 or np.bincount(y).min() < folds:
        raise ValueError("Для CV каждый класс обучающей части должен содержать не меньше объектов, чем folds ≥ 2.")
    x = np.zeros(len(y))
    if groups is None or len(set(groups)) == len(groups):
        return list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(x, y))
    if any(len({group for group, label in zip(groups, y) if label == cls}) < folds for cls in set(y)):
        raise ValueError("Для CV у каждого класса должно быть не меньше исходных объектов, чем частей. Копии считаются вместе с оригиналом.")
    return list(StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(x, y, groups))
