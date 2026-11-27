import pandas as pd
import streamlit as st
from core.data_io import csv_bytes
from core.project_state import export_project
from core.evaluation import holdout_predictions
from utils.helpers import ui_key, stale, show_error, experiment_table
from utils.exporting import history_frame, report_zip
from utils.plotting import confusion_plot
from components.tuning_view import render_run
from components.ui import page_header, panel_title, empty_state


def render_comparison(project):
    st.subheader("Сравнение до / после добавления")
    if not project.comparisons:
        empty_state("Что изменится после добавления?", "Классифицируйте строки и подтвердите добавление. Здесь появится сравнение на той же контрольной выборке.")
        return
    index = st.selectbox("Сохранённое сравнение", range(len(project.comparisons)), index=len(project.comparisons) - 1,
        format_func=lambda i: f"{project.comparisons[i]['timestamp']} · версии {project.comparisons[i]['before_revision']} → {project.comparisons[i]['after_revision']}", key=ui_key(f"comparison_choice_{len(project.comparisons)}"))
    comparison = project.comparisons[index]
    stale(project, comparison["after_revision"])
    config = comparison["config"]
    st.caption(f"Одинаковая конфигурация с обеих сторон: k={config['k']}, {config['metric']}, {'с весами' if config['weighted'] else 'без весов'}. "
               f"Одна и та же контрольная выборка: {len(comparison['before']['test_ids'])} ID. Подготовка повторно обучена на соответствующем train.")
    added_ids = comparison.get("added_ids") or ([comparison["added_id"]] if "added_id" in comparison else [])
    if added_ids:
        st.caption(f"Добавлено строк: {len(added_ids)}")
    a, b, c = st.columns(3)
    a.metric("Прецеденты · до → после", f"{comparison['before']['n_train']} → {comparison['after']['n_train']}")
    b.metric("Точность до", f"{comparison['before']['accuracy']:.2f}%")
    c.metric("Точность после", f"{comparison['after']['accuracy']:.2f}%", f"{comparison['delta']:+.2f} п.п.")
    st.caption("Изменение может быть положительным, отрицательным или нулевым. Контроль, по которому принимались решения, становится частью процесса подбора.")
    details = pd.DataFrame(comparison["details"])
    only_changed = st.checkbox("Показать только изменившиеся прогнозы", value=True, key=ui_key("only_changed"))
    view = details[details["Изменился"]] if only_changed else details
    if view.empty:
        st.write("Изменившихся прогнозов нет.")
    st.dataframe(view.drop(columns=["Голоса до", "Голоса после"]), hide_index=True, use_container_width=True)
    rid = st.selectbox("Контрольный объект: прогноз и голоса до / после", details["ID"].tolist(), key=ui_key("comparison_query_id"))
    row = details[details.ID == rid].iloc[0]
    a, b = st.columns(2)
    for column, name, field in ((a, "До", "Голоса до"), (b, "После", "Голоса после")):
        with column:
            st.write(f"**{name}: {row[name]}** · факт: {row['Факт']}")
            st.dataframe(pd.DataFrame(row[field]).rename(columns={"class": "Класс", "count": "Голосов", "fraction": "Доля n/k", "distance_sum": "Сумма расстояний"}), hide_index=True)
    if "query_before" in comparison:
        with st.expander("Исходный ручной объект: прогноз до / после"):
            st.caption("После добавления объект исключён из собственных соседей по новому ID. Его влияние на другие объекты видно в таблице контроля выше.")
            a, b = st.columns(2)
            for col, label, field in ((a, "До", "query_before"), (b, "После", "query_after")):
                with col:
                    st.write(f"**{label}: {comparison[field]['label']}**")
                    st.dataframe(pd.DataFrame(comparison[field]["votes"]).rename(columns={"class": "Класс", "count": "Голосов", "fraction": "Доля n/k", "distance_sum": "Сумма расстояний"}), hide_index=True)
    st.download_button("Скачать сравнение CSV", csv_bytes(details), "before_after.csv", "text/csv", key=ui_key("comparison_csv"))


def render_export(project):
    with st.container(border=True):
        panel_title("Все материалы одним архивом", "Проект, база, разбиение, эксперименты, соседи, сравнение и интерактивный график.")
        st.download_button("Скачать комплект отчёта ZIP", report_zip(project), "cbr_report.zip", "application/zip", key=ui_key("results_zip"), type="primary")
    a, b, c = st.columns(3)
    with a:
        with st.container(border=True):
            panel_title("Продолжить позже", "Данные, настройки и вся история проекта.")
            st.download_button("Проект JSON", export_project(project), "cbr_project.json", "application/json", key=ui_key("results_json"), use_container_width=True)
    with b:
        with st.container(border=True):
            panel_title("База прецедентов", "Актуальные записи с уникальными ID.")
            st.download_button("Текущая база CSV", csv_bytes(project.data), "case_base.csv", "text/csv", key=ui_key("results_data"), use_container_width=True)
    with c:
        with st.container(border=True):
            panel_title("Эксперименты", "Таблица всех проверенных конфигураций.")
            st.download_button("Все эксперименты CSV", csv_bytes(history_frame(project)), "experiments.csv", "text/csv", key=ui_key("results_experiments"), use_container_width=True)
    st.caption("JSON открывается через боковую панель. HTML-графики работают без интернета. Время в истории указано в UTC.")


def render(project):
    page_header("Результаты и экспорт", "Сохраните материалы для отчёта и просмотрите историю экспериментов и прогнозов.")
    downloads, experiments, comparison, predictions = st.tabs(["Экспорт", "Эксперименты", "До / после", "Классификации"])
    with downloads:
        render_export(project)
    with experiments:
        if project.history:
            index = st.selectbox("Открыть запуск подбора", range(len(project.history)), index=len(project.history) - 1,
                format_func=lambda i: f"{project.history[i]['timestamp']} · {project.history[i]['dataset']} · версия {project.history[i]['revision']}", key=ui_key("history_choice"))
            render_run(project, project.history[index], prefix="history")
            with st.expander("Общая таблица всех экспериментов"):
                frame = history_frame(project)
                st.dataframe(experiment_table(frame.to_dict(orient="records")), hide_index=True, use_container_width=True)
        else:
            empty_state("История пока пуста", "Запустите подбор параметров. Каждый эксперимент сохранится здесь вместе с настройками и версией базы.")
        with st.expander("Матрица ошибок и precision / recall / F1"):
            st.caption("Текущая база и выбранные параметры. Если контроль участвовал в подборе, эта оценка не независимая.")
            if st.button("Рассчитать текущие метрики", key=ui_key("calculate_metrics")):
                try:
                    result = holdout_predictions(project, project.selected)
                    st.metric("Точность на контроле", f"{result['accuracy']:.2f}%")
                    st.plotly_chart(confusion_plot(result), use_container_width=True)
                    report = pd.DataFrame({k: v for k, v in result["report"].items() if isinstance(v, dict)}).T
                    st.dataframe(report.rename(columns={"precision": "Точность (precision)", "recall": "Полнота (recall)", "f1-score": "F1", "support": "Объектов"}), use_container_width=True)
                except ValueError as exc:
                    show_error(exc)
    with comparison:
        render_comparison(project)
    with predictions:
        if project.classifications:
            rows = [{"Время UTC": p["timestamp"], "Версия": p["revision"], "Прогноз": str(p["label"]), **p["config"], "Масштабирование": p["scaling"]} for p in project.classifications]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        else:
            empty_state("Пока нет прогнозов", "Классифицируйте ручной объект или запись из базы, чтобы сохранить результат здесь.")
