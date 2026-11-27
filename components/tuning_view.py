import streamlit as st
from core.distances import METRICS, METRIC_NAMES, FORMULAS
from core.evaluation import evaluation_folds
from core.experiments import tune
from utils.helpers import ui_key, show_error, experiment_table, stale
from utils.plotting import accuracy_plot, html_bytes
from components.ui import page_header, panel_title, empty_state


def render_run(project, run, prefix="run"):
    old = stale(project, run["revision"])
    rows, best = run["rows"], run["rows"][0]
    a, b, c = st.columns([1.3, 1, 1])
    a.metric("Лучшая точность" + (" · CV" if best["method"] == "cv" else " · контроль"), f"{best['accuracy']:.2f}%")
    b.metric("Число соседей", f"k = {best['k']}")
    c.metric("Метрика", best["metric"])
    st.caption(f"{'С весами признаков' if best['weighted'] else 'Без весов признаков'} · {len(rows)} комбинаций · версия {run['revision']}")
    if best["method"] == "holdout":
        st.caption("Контроль использован для подбора параметров: эта точность не является независимой итоговой оценкой.")
    else:
        st.caption("Кросс-валидация только внутри обучения. Фиксированный контроль не участвовал в подборе.")
    graph, full, top = st.tabs(["График точности", "Все комбинации", "Лучшие по метрикам"])
    fig = accuracy_plot(rows)
    with graph:
        st.plotly_chart(fig, use_container_width=True)
    with full:
        st.dataframe(experiment_table(rows), hide_index=True, use_container_width=True, height=360)
    with top:
        best_by_group, seen = [], set()
        for row in rows:
            group = (row["metric"], row["weighted"])
            if group not in seen:
                best_by_group.append(row)
                seen.add(group)
        st.dataframe(experiment_table(best_by_group), hide_index=True, use_container_width=True)
    with st.container(border=True):
        panel_title("Использовать конфигурацию", "Первой выбрана лучшая по точности; можно применить другую строку.")
        index = st.selectbox("Конфигурация для классификатора", range(len(rows)),
            format_func=lambda i: f"k={rows[i]['k']} · {rows[i]['metric']} · {'с весами' if rows[i]['weighted'] else 'без весов'} · {rows[i]['accuracy']:.2f}%",
            key=ui_key(prefix + "_choice_" + run["id"]))
        if st.button("Применить выбранные параметры к классификатору", disabled=old, key=ui_key(prefix + "_apply_" + run["id"]), use_container_width=True):
            project.selected = {k: rows[index][k] for k in ("k", "metric", "weighted")}
            for field, value in project.selected.items():
                st.session_state[ui_key("classifier_" + field)] = value
            st.success("Параметры применены. Можно классифицировать объект.")
    a, b = st.columns(2)
    a.download_button("Таблица подбора · CSV", experiment_table(rows).to_csv(index=False).encode("utf-8-sig"), "tuning.csv", "text/csv", key=ui_key(prefix + "_csv_" + run["id"]), use_container_width=True)
    b.download_button("График · HTML", html_bytes(fig), "accuracy.html", "text/html", key=ui_key(prefix + "_html_" + run["id"]), use_container_width=True)
    with st.expander("Подробности проверки и правило выбора"):
        st.caption(f"Запуск {run['id']} · {run['timestamp']} (UTC) · версия {run['revision']}")
        st.write("При равной точности: минимальное k → L1, L2, L∞ → без весов, затем с весами. Стандартное отклонение CV рассчитано по fold accuracy, ddof=0.")


def render(project):
    page_header("Подбор параметров", "Сравните число соседей, метрики и веса. Выберите конфигурацию для своего классификатора.")
    try:
        project.partition()
    except ValueError as exc:
        show_error(exc)
        return
    controls, result = st.columns([1, 2.2], gap="large")
    with controls:
        with st.container(border=True):
            panel_title("Параметры эксперимента")
            method = st.radio("Способ проверки", ["holdout", "cv"], format_func=lambda v: {"holdout": "Отложенная выборка", "cv": "Кросс-валидация"}[v], key=ui_key("evaluation_method"))
            folds = int(st.number_input("Число частей · folds", min_value=2, max_value=20, value=5, key=ui_key("folds"))) if method == "cv" else 5
            try:
                partitions = evaluation_folds(project, method, folds)
                limit = min(len(t) for t, _ in partitions)
            except ValueError as exc:
                show_error(exc)
                return
            st.divider()
            k_key = ui_key("max_k")
            if k_key in st.session_state and st.session_state[k_key] > limit:
                st.session_state[k_key] = limit
            all_k = st.checkbox(f"Все допустимые k · 1…{limit}", key=ui_key("all_k"))
            max_k = int(st.number_input("Максимальное k", min_value=1, max_value=limit, value=min(15, limit), disabled=all_k, key=k_key, help="Будут проверены все значения от 1 до указанного, включая чётные."))
            metrics = st.multiselect("Метрики расстояния", METRICS, default=list(METRICS), key=ui_key("tune_metrics"))
            weight_mode = st.selectbox("Веса признаков", ["Сравнить оба", "Без весов", "С заданными весами"], key=ui_key("tune_weights"))
            modes = {"Сравнить оба": [False, True], "Без весов": [False], "С заданными весами": [True]}[weight_mode]
            count = (limit if all_k else max_k) * len(metrics) * len(modes)
            st.caption(f"{count} комбинаций · обучение {len(project.train_ids)} · контроль {len(project.test_ids)}")
            if st.button("Запустить подбор", type="primary", key=ui_key("run_tuning"), use_container_width=True):
                progress = st.progress(0.0, text="Сравниваем конфигурации…")
                try:
                    tune(project, list(range(1, (limit if all_k else max_k) + 1)), metrics, modes, method, folds, progress.progress)
                    st.success("Эксперимент завершён.")
                except ValueError as exc:
                    show_error(exc)
                finally:
                    progress.empty()
        with st.expander("Как устроены метрики и голоса"):
            for metric in METRICS:
                st.write(f"**{metric} · {METRIC_NAMES[metric]}** — {FORMULAS[metric]}")
            st.caption("Каждый сосед даёт один равный голос. При ничьей выбирается меньшая сумма расстояний, затем стабильный порядок классов: числа по возрастанию, строки лексикографически.")
    with result:
        if project.history:
            render_run(project, project.history[-1])
        else:
            empty_state("Найдём подходящие параметры", "Настройте эксперимент слева и запустите подбор. Здесь появятся точность, график и сравнение конфигураций.")
