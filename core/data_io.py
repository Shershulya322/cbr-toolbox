import csv
import io
import json
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.datasets import load_iris
from core.knn import ordered_labels

ID = "_id"


def with_ids(frame):
    frame = frame.copy().reset_index(drop=True)
    if ID in frame.columns:
        if frame[ID].isna().any() or not frame[ID].is_unique or not all(isinstance(v, str) and v.strip() for v in frame[ID]):
            raise ValueError("Столбец _id зарезервирован: нужны уникальные непустые строковые ID.")
        return frame
    frame.insert(0, ID, [f"r{i + 1:06d}" for i in range(len(frame))])
    return frame


def iris_frame():
    iris = load_iris()
    frame = pd.DataFrame(iris.data, columns=["Длина чашелистика", "Ширина чашелистика", "Длина лепестка", "Ширина лепестка"])
    frame["Класс"] = [f"Iris-{iris.target_names[i]}" for i in iris.target]
    return with_ids(frame)


def parse_table(content, separator="auto", header=True, encoding="auto"):
    if not content or len(content) > 50 * 1024 * 1024:
        raise ValueError("Файл пуст или превышает лимит 50 МБ.")
    if isinstance(content, str):
        decoded = content
    else:
        choices = ["utf-8-sig", "cp1251"] if encoding == "auto" else [encoding]
        for choice in choices:
            try:
                decoded = content.decode(choice)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("Не удалось прочитать кодировку файла. Выберите UTF-8 или CP1251.")
    if not decoded.strip() or "\x00" in decoded:
        raise ValueError("Файл пуст или содержит двоичные/повреждённые данные.")
    try:
        sep = csv.Sniffer().sniff(decoded[:65536], delimiters=",;\t").delimiter if separator == "auto" else separator
        if sep not in (",", ";", "\t"):
            raise ValueError("Неподдерживаемый разделитель.")
        rows = list(csv.reader(io.StringIO(decoded), delimiter=sep, strict=True))
        rows = [row for row in rows if row and any(cell.strip() for cell in row)]
        width = len(rows[0])
        if width < 2 or any(len(row) != width for row in rows):
            raise ValueError("Проверьте разделитель: нужны хотя бы два столбца и одинаковая длина строк.")
        if header and (len(set(rows[0])) != width or any(not cell.strip() for cell in rows[0])):
            raise ValueError("Имена столбцов должны быть непустыми и уникальными.")
        frame = pd.read_csv(io.StringIO(decoded), sep=sep, header=0 if header else None, on_bad_lines="error")
    except (csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError, IndexError) as exc:
        raise ValueError("Не удалось разобрать таблицу. Проверьте разделитель, заголовок и строки.") from exc
    if not header:
        frame.columns = [f"Признак {i + 1}" for i in range(len(frame.columns) - 1)] + ["Класс"]
    if frame.empty:
        raise ValueError("В файле нет объектов.")
    return with_ids(frame)


def validate_dataset(frame, target, features, missing="error"):
    if not isinstance(frame, pd.DataFrame) or frame.empty or len(frame) < 4:
        raise ValueError("Нужно не менее 4 объектов для обучения и контроля.")
    if not frame.columns.is_unique or ID not in frame or frame[ID].isna().any() or not frame[ID].is_unique:
        raise ValueError("Столбцы и внутренние ID должны быть уникальными и непустыми.")
    if target not in frame or target == ID or not features or len(set(features)) != len(features):
        raise ValueError("Выберите целевой столбец и хотя бы один уникальный числовой признак.")
    if target in features or ID in features or any(f not in frame for f in features):
        raise ValueError("Класс и внутренний ID нельзя использовать как признаки.")
    if frame[target].isna().any() or any(isinstance(v, str) and not v.strip() for v in frame[target]):
        raise ValueError("Есть пропуски в целевом классе. Исправьте их явно.")
    if any(not isinstance(v, (str, int, float, np.number, bool)) for v in frame[target]):
        raise ValueError("Метки классов должны быть строками или числами.")
    if any(isinstance(v, (float, np.floating)) and not np.isfinite(v) for v in frame[target]):
        raise ValueError("Числовые метки классов должны быть конечными.")
    if len(ordered_labels(frame[target])) < 2:
        raise ValueError("Для классификации нужно хотя бы два класса.")
    if any(not is_numeric_dtype(frame[f]) for f in features):
        raise ValueError("Выбранные признаки содержат нечисловые значения. Исправьте данные или выбор признаков.")
    x = frame[features].to_numpy(float)
    if np.isinf(x).any():
        raise ValueError("В признаках есть бесконечные значения.")
    if missing not in ("error", "median"):
        raise ValueError("Неизвестный способ обработки пропусков.")
    if np.isnan(x).any() and missing == "error":
        raise ValueError("В признаках есть пропуски. Исправьте их или явно включите медианную импутацию.")
    if np.isnan(x).all(axis=0).any():
        raise ValueError("Один из признаков полностью пуст; исключите его или заполните.")


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8-sig")


def frame_to_dict(frame):
    return {"columns": list(frame.columns), "dtypes": [str(t) for t in frame.dtypes],
            "records": frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")}


def frame_from_dict(data):
    if not isinstance(data, dict) or set(data) != {"columns", "dtypes", "records"}:
        raise ValueError("Неверный формат таблицы проекта.")
    columns, dtypes, records = data["columns"], data["dtypes"], data["records"]
    if not isinstance(columns, list) or not all(isinstance(c, str) for c in columns) or len(columns) != len(set(columns)) or len(columns) != len(dtypes):
        raise ValueError("Неверная схема столбцов проекта.")
    if not isinstance(records, list) or not all(isinstance(r, dict) and set(r) == set(columns) for r in records):
        raise ValueError("Повреждённые записи проекта.")
    frame = pd.DataFrame(records, columns=columns)
    for col, dtype in zip(columns, dtypes):
        if dtype not in ("object", "str", "string", "float64", "float32", "int64", "int32", "Int64", "bool"):
            raise ValueError(f"Неподдерживаемый тип столбца: {dtype}")
        try:
            frame[col] = frame[col].astype(dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Значения столбца {col} не соответствуют типу {dtype}.") from exc
    return frame
