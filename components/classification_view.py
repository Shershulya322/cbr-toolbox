from html import escape
import numpy as np
import pandas as pd
import streamlit as st
from core.data_io import ID, csv_bytes
from core.distances import METRICS, METRIC_NAMES, FORMULAS
from core.evaluation import classify_many
from core.knn import ordered_labels
from core.experiments import add_confirmed_cases
from utils.helpers import ui_key, stale, show_error, SCALING
from utils.plotting import votes_plot, distances_plot
from components.ui import page_header, panel_title, empty_state
from components.results_view import render_comparison

SINGLE = "Новый объект вручную"
BATCH = "Несколько новых строк"
EXISTING = "Запись из данных"


def render_prediction(project, result):
    stale(project, result["revision"])
    k = result["config"]["k"]
    winning_votes = next(v["count"] for v in result["votes"] if v["class"] == result["label"])
    st.markdown(f'<div class="cbr-prediction"><small>ПРЕДСКАЗАННЫЙ КЛАСС</small><strong>{escape(str(result["label"]))}</strong><p>{winning_votes} из {k} соседей отдали голос за этот класс · {escape(result["config"]["metric"])}</p></div>', unsafe_allow_html=True)
    if result["tied"]:
        st.info("Голоса разделились поровну. Применена меньшая сумма расстояний, затем стабильный порядок меток.")
    if result["source_id"] is not None:
        st.caption(f"Запись {result['source_id']} исключена из собственных соседей. Поиск только в обучающей части.")
    neighbors, votes, charts = st.tabs([f"Соседи · {k}", "Голоса классов", "Визуализация"])
    with neighbors:
        st.dataframe(pd.DataFrame(result["neighbors"]), hide_index=True, use_container_width=True)
        st.download_button("Скачать соседей CSV", csv_bytes(pd.DataFrame(result["neighbors"])), "neighbors.csv", "text/csv", key=ui_key("neighbors_csv"))
    with votes:
        st.dataframe(pd.DataFrame(result["votes"]).rename(columns={"class": "Класс", "count": "Голосов n", "fraction": "Доля n/k", "distance_sum": "Сумма расстояний"}), hide_index=True, use_container_width=True)
        st.caption("n/k — доля равных голосов соседей, а не статистическая вероятность.")
    with charts:
        st.plotly_chart(votes_plot(result["votes"]), use_container_width=True)
        st.plotly_chart(distances_plot(result["neighbors"], project.target), use_container_width=True)


def render_addition(project, predictions, row_labels):
    if not predictions or predictions[0]["revision"] != project.revision:
        return
    selected = [(row_labels[i], result) for i, result in enumerate(predictions)
                if result["source_id"] is None or result["source_id"] in project.train_ids]
    if len(selected) < len(predictions):
        st.caption("Копии можно создать только для обучающих строк. Контрольные строки доступны для проверки прогноза.")
    if not selected:
        return
    labels = ordered_labels(project.data[project.target])
    label_text = list(map(str, labels))
    if len(set(label_text)) != len(labels):
        label_text = [f"{i}. {label}" for i, label in enumerate(label_text, start=1)]
    display = dict(zip(labels, label_text))
    by_text = dict(zip(label_text, labels))
    is_copy = selected[0][1]["source_id"] is not None
    actual_by_id = project.data.set_index(ID)[project.target]
    form_key = ui_key(f"add_cases_{project.revision}_{len(project.classifications)}")
    with st.form(form_key):
        panel_title("Добавление в базу", "Подтвердите классы. Выбранные строки пополнят обучающую выборку.")
        if len(selected) == 1 and not is_copy:
            result = selected[0][1]
            st.write(f"Прогноз модели: **{display[result['label']]}**")
            actual = st.selectbox("Фактический класс", labels, index=labels.index(result["label"]),
                                  format_func=display.__getitem__)
            cases = [(result, actual)]
        else:
            rows = []
            for name, result in selected:
                label = actual_by_id[result["source_id"]] if is_copy else result["label"]
                rows.append({"Добавить": True, "Строка": name, "Прогноз": display[result["label"]],
                             "Фактический класс": display[label]})
            table = st.data_editor(pd.DataFrame(rows), hide_index=True, width="stretch", key=f"{form_key}_selection",
                                   disabled=["Строка", "Прогноз"] + (["Фактический класс"] if is_copy else []),
                                   column_config={"Фактический класс": st.column_config.SelectboxColumn(options=label_text, required=True)})
            cases = [(result, by_text.get(label))
                     for (_, result), include, label in zip(selected, table["Добавить"], table["Фактический класс"])
                     if include]
        comment = st.text_input("Комментарий", placeholder="Необязательно")
        confirmed = st.checkbox("Подтверждаю добавление выбранных строк и их фактические классы",
                                key=f"{form_key}_confirmed")
        if st.form_submit_button("Добавить в БП", type="primary"):
            try:
                comparison = add_confirmed_cases(project, cases, comment, confirmed)
                st.session_state["notice"] = f"Добавлено строк: {len(comparison['added_ids'])}. Сравнение на прежней контрольной выборке готово."
                st.rerun()
            except ValueError as exc:
                show_error(exc)


def render_management(project):
    if project.additions:
        with st.expander("Управление добавленными прецедентами"):
            rid = st.selectbox("ID добавленного объекта", [a["id"] for a in project.additions], key=ui_key("remove_id"))
            if st.button("Удалить выбранный прецедент", key=ui_key("remove_added")):
                project.remove_added(rid)
                st.rerun()
    with st.expander("Восстановить исходную базу"):
        st.caption("Правки и добавления будут отменены. История сохранится с отметками прежних версий.")
        restore = st.checkbox("Подтверждаю восстановление исходных данных", key=ui_key("restore_confirm"))
        if st.button("Восстановить исходную БП", disabled=not restore, key=ui_key("restore_original")):
            project.restore_original()
            st.rerun()


def render(project):
    page_header("Классификация и добавление", "Классифицируйте одну или несколько строк, затем добавьте выбранные прецеденты и оцените изменение точности.")
    try:
        train, _ = project.partition()
    except ValueError as exc:
        show_error(exc)
        return
    source = st.radio("Источник строк", [SINGLE, BATCH, EXISTING], key=ui_key("query_source"), horizontal=True,
                      format_func={SINGLE: "Одна новая", BATCH: "Таблица", EXISTING: "Из базы"}.__getitem__)
    if source == BATCH:
        blank = pd.DataFrame(index=range(2), columns=project.features, dtype=float)
        table = st.data_editor(blank, num_rows="dynamic",
                               hide_index=True, width="stretch", key=ui_key(f"batch_input_{project.revision}"),
                               column_config={f: st.column_config.NumberColumn(required=True) for f in project.features})
        st.caption("Заполните строки в таблице. Чтобы добавить ещё строку, наведите на таблицу и нажмите «+».")
        table = table.dropna(how="all")
    inputs, output = st.columns([1.3, 1.7], gap="large")
    with inputs:
        with st.container(border=True):
            if source == EXISTING:
                data = project.data.set_index(ID, drop=False)
                test_ids = set(project.test_ids)
                ids = st.multiselect("Выберите строки из базы", data.index.tolist(),
                                     format_func=lambda rid: f"{rid} · {data.at[rid, project.target]} · {'контроль' if rid in test_ids else 'обучение'}",
                                     key=ui_key("query_ids"))
                selected = data.loc[ids, [ID, *project.features, project.target]]
                if ids:
                    st.dataframe(selected, hide_index=True, width="stretch")
                queries = [(row, rid) for row, rid in zip(selected[project.features].to_dict("records"), ids)]
                st.caption("При проверке строка исключается из своих соседей. Для копирования доступны строки обучения.")
            elif source == BATCH:
                queries = [(row, None) for row in table.to_dict("records")]
            else:
                values = {}
                fields = st.columns(min(2, len(project.features)))
                for i, feature in enumerate(project.features):
                    median = float(train[feature].median())
                    values[feature] = fields[i % len(fields)].number_input(feature, value=median if np.isfinite(median) else 0.0,
                        step=0.01, format="%.6f", key=ui_key("query_" + feature))
                queries = [(values, None)]
            limit = len(train) - int(any(source_id in project.train_ids for _, source_id in queries))
            if limit < 1:
                st.error("Недостаточно соседей после исключения самого объекта.")
                return
            if source != BATCH:
                st.divider()
            panel_title("Параметры классификатора")
            k_key = ui_key("classifier_k")
            if k_key in st.session_state and not 1 <= st.session_state[k_key] <= limit:
                st.session_state[k_key] = min(3, limit)
            a, b = st.columns(2)
            k = int(a.number_input("Число соседей · k", min_value=1, max_value=limit, value=min(project.selected["k"], limit), key=k_key))
            metric = b.selectbox("Метрика", METRICS, index=list(METRICS).index(project.selected["metric"]), key=ui_key("classifier_metric"))
            weighted = st.checkbox("Учитывать веса признаков", value=project.selected["weighted"], key=ui_key("classifier_weighted"))
            config = {"k": k, "metric": metric, "weighted": weighted}
            if st.button("Классифицировать", type="primary", key=ui_key("classify"), width="stretch", disabled=not queries):
                try:
                    if source == BATCH and not np.isfinite(table.to_numpy(float)).all():
                        raise ValueError("Заполните все признаки конечными числами.")
                    classify_many(project, queries, config)
                    project.selected = config
                    st.session_state[ui_key("prediction_count")] = len(queries)
                except ValueError as exc:
                    show_error(exc)
            st.caption(f"{len(train)} прецедентов в обучении · масштабирование: {SCALING[project.preparation['scaling']]}")
        with st.expander("Как получается ответ"):
            st.write(f"**{metric} · {METRIC_NAMES[metric]}** — {FORMULAS[metric]}")
            st.caption("Ближайшие k прецедентов дают по одному голосу. Побеждает класс с наибольшим числом голосов. Вес признака меняет расстояние, а не силу голоса.")
    predictions = []
    row_labels = []
    with output:
        last = project.last_prediction
        if last and project.target in last["neighbors"][0]:
            count = st.session_state.get(ui_key("prediction_count"), 1)
            predictions = project.classifications[-count:] if count > 1 else [last]
            row_labels = [result["source_id"] or f"Строка {i}" for i, result in enumerate(predictions, start=1)]
            chosen = 0
            if len(predictions) > 1:
                panel_title(f"Классифицировано строк: {len(predictions)}")
                st.dataframe(pd.DataFrame({"Строка": row_labels, "Прогноз": [str(result["label"]) for result in predictions]}),
                             hide_index=True, width="stretch")
                chosen = st.selectbox("Подробности прогноза", range(len(predictions)), format_func=row_labels.__getitem__,
                                      key=ui_key(f"prediction_detail_{len(project.classifications)}"))
            render_prediction(project, predictions[chosen])
        elif last:
            stale(project, last["revision"])
            empty_state("Выполните новую классификацию", "Целевой столбец изменён. Предыдущие прогнозы сохранены в истории.")
        else:
            empty_state("Прогнозы появятся здесь", "Заполните или выберите строки слева и нажмите «Классифицировать».")
    if predictions and predictions[0]["revision"] == project.revision:
        current = [(dict((f, None if pd.isna(v) else v) for f, v in row.items()), rid) for row, rid in queries]
        previous = [(result["input"], result["source_id"]) for result in predictions]
        if current == previous and config == predictions[0]["config"]:
            render_addition(project, predictions, row_labels)
        else:
            st.info("Строки или параметры изменились. Запустите классификацию ещё раз, чтобы добавить новые результаты.")
    if project.comparisons:
        st.divider()
        render_comparison(project)
    render_management(project)
