"""Versioned project state and a non-executable, validated JSON format."""
import copy
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import uuid
import numpy as np
import pandas as pd
from core.data_io import ID, iris_frame, validate_dataset, frame_to_dict, frame_from_dict
from core.distances import METRICS, validate_weights
from core.preprocessing import split_ids

SCHEMA_VERSION = 1
DEFAULT_PREPARATION = {"test_size": 0.2, "seed": 42, "stratify": True, "scaling": "none", "missing": "error"}


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Не сериализуется: {type(value)}")


@dataclass
class Project:
    name: str
    data: pd.DataFrame
    original: pd.DataFrame
    target: str
    features: list
    weights: dict
    source: str = "Пользовательская таблица"
    revision: int = 1
    preparation: dict = field(default_factory=lambda: dict(DEFAULT_PREPARATION))
    train_ids: list = field(default_factory=list)
    test_ids: list = field(default_factory=list)
    selected: dict = field(default_factory=lambda: {"k": 3, "metric": "L2", "weighted": False})
    history: list = field(default_factory=list)
    classifications: list = field(default_factory=list)
    additions: list = field(default_factory=list)
    comparisons: list = field(default_factory=list)
    last_prediction: dict | None = None

    @classmethod
    def from_frame(cls, frame, name="Новый проект", source="Пользовательская таблица"):
        target = frame.columns[-1]
        features = [c for c in frame.select_dtypes(include="number").columns if c not in (ID, target)]
        return cls(name, frame.copy(deep=True), frame.copy(deep=True), target, features,
                   {f: 1.0 for f in features}, source=source)

    @classmethod
    def iris(cls):
        return cls.from_frame(iris_frame(), "Iris", "Iris · sklearn.datasets.load_iris · R. A. Fisher, 1936; UCI Iris")

    def clone(self):
        return copy.deepcopy(self)

    def validate(self):
        validate_dataset(self.data, self.target, self.features, self.preparation["missing"])
        validate_weights([self.weights[f] for f in self.features], len(self.features))

    def partition(self):
        self.validate()
        if not self.train_ids or not self.test_ids:
            self.train_ids, self.test_ids = split_ids(self.data, self.target,
                self.preparation["test_size"], self.preparation["seed"], self.preparation["stratify"])
        # Persistent data order also resolves distance ties reproducibly.
        return (self.data[self.data[ID].isin(self.train_ids)].copy(),
                self.data[self.data[ID].isin(self.test_ids)].copy())

    def configure(self, target, features, weights, preparation):
        candidate = self.clone()
        candidate.target, candidate.features = target, list(features)
        candidate.weights, candidate.preparation = dict(weights), dict(preparation)
        candidate.validate()
        changed = (target != self.target or features != self.features or weights != self.weights or preparation != self.preparation)
        if not changed:
            self.partition()
            return
        split_changed = target != self.target or any(preparation[k] != self.preparation[k] for k in ("test_size", "seed", "stratify"))
        if split_changed:
            # Added cases always belong to train, including after an explicit resplit.
            added_ids = {a["id"] for a in self.additions}
            base = self.data[~self.data[ID].isin(added_ids)]
            sources = {a["source_id"] for a in self.additions if a.get("source_id")}
            candidate.train_ids, candidate.test_ids = split_ids(
                base, target, preparation["test_size"], preparation["seed"], preparation["stratify"], sources
            )
            candidate.train_ids += [a["id"] for a in self.additions]
        candidate.revision += 1
        candidate.partition()
        self.__dict__.update(candidate.__dict__)

    def replace_data(self, edited):
        candidate = self.clone()
        candidate.data = edited.copy().reset_index(drop=True)
        candidate.validate()
        # Retain surviving test IDs; new edited rows are training-only.
        current_ids = set(candidate.data[ID])
        candidate.test_ids = [i for i in self.test_ids if i in current_ids]
        candidate.train_ids = [i for i in candidate.data[ID] if i not in candidate.test_ids]
        if not self.test_ids:
            candidate.train_ids = []
        elif not candidate.test_ids:
            raise ValueError("Редактирование удаляет всю контрольную часть. Сначала создайте новый проект.")
        candidate.additions = [a for a in self.additions if a["id"] in current_ids]
        candidate.revision += 1
        candidate.partition()
        self.__dict__.update(candidate.__dict__)

    def restore_original(self):
        self.data = self.original.copy(deep=True)
        self.additions = []
        self.train_ids, self.test_ids = [], []
        self.revision += 1
        # Original may need user correction before it can be partitioned.

    def remove_added(self, rid):
        if rid not in {a["id"] for a in self.additions}:
            raise ValueError("Удалять здесь можно только добавленные прецеденты.")
        self.data = self.data[self.data[ID] != rid].reset_index(drop=True)
        self.train_ids = [i for i in self.train_ids if i != rid]
        self.additions = [a for a in self.additions if a["id"] != rid]
        self.revision += 1


def export_project(project):
    payload = asdict(project)
    payload["data"], payload["original"] = frame_to_dict(project.data), frame_to_dict(project.original)
    payload["schema_version"] = SCHEMA_VERSION
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, default=json_default, indent=2).encode("utf-8")


def import_project(content):
    try:
        if len(content) > 50 * 1024 * 1024:
            raise ValueError("Проект превышает лимит 50 МБ.")
        p = json.loads(content, parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Неконечное число в JSON.")))
        if not isinstance(p, dict) or type(p.get("schema_version")) is not int or p.pop("schema_version", None) != SCHEMA_VERSION:
            raise ValueError("Неподдерживаемая schema_version проекта.")
        def finite_tree(value):
            if isinstance(value, float) and not np.isfinite(value):
                raise ValueError("В JSON есть неконечное число.")
            if isinstance(value, dict):
                for child in value.values():
                    finite_tree(child)
            elif isinstance(value, list):
                for child in value:
                    finite_tree(child)
        finite_tree(p)
        if set(p) != set(Project.__dataclass_fields__):
            raise ValueError("Отсутствуют обязательные поля проекта или есть неизвестные поля.")
        p["data"], p["original"] = frame_from_dict(p["data"]), frame_from_dict(p["original"])
        project = Project(**p)
        if list(project.data.columns) != list(project.original.columns):
            raise ValueError("Схемы исходной и текущей базы не совпадают.")
        if not isinstance(project.name, str) or not isinstance(project.source, str) or type(project.revision) is not int or project.revision < 1:
            raise ValueError("Неверное название или версия базы.")
        prep = project.preparation
        if set(prep) != set(DEFAULT_PREPARATION) or prep["scaling"] not in ("none", "standard", "minmax") or prep["missing"] not in ("error", "median"):
            raise ValueError("Неверные настройки подготовки.")
        if type(prep["seed"]) is not int or not 0 <= prep["seed"] < 2**32 or not 0.05 <= prep["test_size"] <= 0.5 or type(prep["stratify"]) is not bool:
            raise ValueError("Неверные настройки разбиения.")
        project.validate()
        for frame in (project.data, project.original):
            if ID not in frame or not frame[ID].is_unique or not all(isinstance(i, str) and i for i in frame[ID]):
                raise ValueError("Повреждены ID записей.")
        ids, train, test = set(project.data[ID]), project.train_ids, project.test_ids
        if not isinstance(train, list) or not isinstance(test, list) or len(train) != len(set(train)) or len(test) != len(set(test)):
            raise ValueError("Повторяющиеся ID разбиения.")
        if set(train) & set(test) or not (set(train) | set(test)) <= ids or (bool(train) != bool(test)):
            raise ValueError("Некорректное разбиение: train и test должны быть непересекающимися.")
        if train and set(train) | set(test) != ids:
            raise ValueError("В разбиении учтены не все объекты.")
        if set(project.selected) != {"k", "metric", "weighted"} or type(project.selected["k"]) is not int or project.selected["k"] < 1 or project.selected["metric"] not in METRICS or type(project.selected["weighted"]) is not bool:
            raise ValueError("Неверная конфигурация классификатора.")
        for collection in (project.history, project.classifications, project.additions, project.comparisons):
            if not isinstance(collection, list) or not all(isinstance(v, dict) for v in collection):
                raise ValueError("Повреждена история проекта.")
        for run in project.history:
            if not {"id", "timestamp", "dataset", "revision", "rows", "best", "preparation", "train_ids", "test_ids"} <= set(run) or not isinstance(run["rows"], list) or not run["rows"]:
                raise ValueError("Повреждены эксперименты проекта.")
            if not isinstance(run["best"], dict) or set(run["best"]) != {"k", "metric", "weighted"}:
                raise ValueError("Повреждена лучшая конфигурация.")
            for row in run["rows"]:
                if not isinstance(row, dict) or not {"k", "metric", "weighted", "accuracy", "std", "revision", "method", "folds", "n_objects", "seed", "scaling", "missing"} <= set(row) or not 0 <= row["accuracy"] <= 100:
                    raise ValueError("Повреждены результаты эксперимента.")
                if row["metric"] not in METRICS or type(row["k"]) is not int or row["k"] < 1 or type(row["weighted"]) is not bool or row["method"] not in ("cv", "holdout"):
                    raise ValueError("Неверные параметры эксперимента.")
        for addition in project.additions:
            if not {"id", "timestamp", "comment", "revision"} <= set(addition) or addition["id"] not in train:
                raise ValueError("Добавленный объект отсутствует в train.")
            source_id = addition.get("source_id")
            if source_id is not None and (not isinstance(source_id, str) or not source_id or source_id in test):
                raise ValueError("Источник копии не может находиться в контрольной выборке.")
        def validate_prediction(prediction):
            fields = {"timestamp", "revision", "input", "config", "source_id", "label", "neighbors", "votes", "tied", "scaling", "seed"}
            if not isinstance(prediction, dict) or not fields <= set(prediction) or not isinstance(prediction["config"], dict):
                raise ValueError("Повреждён прогноз.")
            config = prediction["config"]
            if set(config) != {"k", "metric", "weighted"} or type(config["k"]) is not int or config["k"] < 1 or config["metric"] not in METRICS or type(config["weighted"]) is not bool:
                raise ValueError("Повреждены параметры прогноза.")
            if not isinstance(prediction["input"], dict) or not isinstance(prediction["neighbors"], list) or len(prediction["neighbors"]) != config["k"]:
                raise ValueError("Неверные признаки или соседи прогноза.")
            for neighbor in prediction["neighbors"]:
                if not isinstance(neighbor, dict) or not {ID, "Место", "Расстояние"} <= set(neighbor) or neighbor["Расстояние"] < 0:
                    raise ValueError("Повреждены ближайшие соседи.")
            validate_votes(prediction["votes"])

        def validate_votes(votes):
            if not isinstance(votes, list) or not votes:
                raise ValueError("Повреждены голоса классов.")
            for entry in votes:
                if not isinstance(entry, dict) or not {"class", "count", "fraction", "distance_sum"} <= set(entry) or type(entry["count"]) is not int or entry["count"] < 0 or not 0 <= entry["fraction"] <= 1 or entry["distance_sum"] < 0:
                    raise ValueError("Некорректные голоса классов.")

        if project.last_prediction is not None:
            validate_prediction(project.last_prediction)
        for prediction in project.classifications:
            validate_prediction(prediction)
        for comparison in project.comparisons:
            if not {"timestamp", "before_revision", "after_revision", "config", "before", "after", "delta", "details", "preparation"} <= set(comparison):
                raise ValueError("Повреждено сравнение до / после.")
            for side in (comparison["before"], comparison["after"]):
                if not isinstance(side, dict) or not {"accuracy", "test_ids", "true", "predicted", "votes", "n_train"} <= set(side) or not 0 <= side["accuracy"] <= 100:
                    raise ValueError("Повреждена сторона сравнения.")
            if comparison["before"]["test_ids"] != comparison["after"]["test_ids"] or not isinstance(comparison["details"], list) or not comparison["details"]:
                raise ValueError("В сравнении не совпадают контрольные ID.")
            for detail in comparison["details"]:
                if not isinstance(detail, dict) or not {"ID", "Факт", "До", "После", "Изменился", "Голоса до", "Голоса после"} <= set(detail):
                    raise ValueError("Повреждены прогнозы сравнения.")
                validate_votes(detail["Голоса до"])
                validate_votes(detail["Голоса после"])
            for field in ("query_before", "query_after"):
                if field in comparison:
                    validate_prediction(comparison[field])
        return project
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Некорректный JSON проекта: проверьте структуру и типы полей.") from exc


def new_id(prefix="n"):
    return prefix + uuid.uuid4().hex[:12]
