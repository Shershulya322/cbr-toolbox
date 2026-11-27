import pandas as pd
import streamlit as st

SCALING = {"none": "Выключено", "standard": "StandardScaler", "minmax": "MinMaxScaler"}
METHODS = {"holdout": "Контроль на отложенных данных", "cv": "Кросс-валидация внутри train"}
RENAMES = {"k": "k", "metric": "Метрика", "weighted": "Веса", "accuracy": "Точность, %", "std": "Ст. откл., п.п.",
           "method": "Проверка", "folds": "Число частей", "n_objects": "Проверено объектов", "seed": "Seed", "revision": "Версия БП",
           "scaling": "Масштабирование", "missing": "Пропуски", "timestamp": "Время (UTC)", "dataset": "Набор"}


def ui_key(suffix):
    return f"p{st.session_state.get('project_epoch', 0)}_{suffix}"


def replace_project(project):
    st.session_state.project = project
    st.session_state.project_epoch = st.session_state.get("project_epoch", 0) + 1
    st.session_state.wizard_step = 0
    st.session_state.wizard_furthest = 0
    st.rerun()


def experiment_table(rows):
    frame = pd.DataFrame(rows)
    columns = [c for c in ("timestamp", "dataset", "revision", "k", "metric", "weighted", "accuracy", "std", "method", "folds", "n_objects", "seed", "scaling", "missing") if c in frame]
    frame = frame[columns].copy()
    if "weighted" in frame:
        frame["weighted"] = frame["weighted"].map({True: "С весами", False: "Без весов"})
    if "method" in frame:
        frame["method"] = frame["method"].map(METHODS)
    if "scaling" in frame:
        frame["scaling"] = frame["scaling"].map(SCALING)
    if "missing" in frame:
        frame["missing"] = frame["missing"].map({"error": "Запрет", "median": "Медиана train"})
    return frame.rename(columns=RENAMES)


def show_error(exc):
    st.error(f"Ошибка ввода: {exc}")


def stale(project, revision):
    if revision != project.revision:
        st.warning(f"Результат устарел после изменения данных или подготовки: версия {revision}, текущая — {project.revision}.")
        return True
    return False
