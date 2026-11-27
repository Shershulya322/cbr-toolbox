import pandas as pd
import streamlit as st
from core.data_io import ID, parse_table, csv_bytes
from core.project_state import Project, new_id
from utils.helpers import ui_key, replace_project, show_error, SCALING
from utils.plotting import distribution_plot
from components.ui import page_header, dataset_summary, panel_title


def render_source(project):
    with st.expander("Сменить набор данных или загрузить свой файл"):
        builtin, custom = st.tabs(["Встроенный Iris", "Загрузить CSV / TXT"])
        with builtin:
            st.write("**Iris** — 150 цветов, четыре измерения и три вида ирисов.")
            st.caption("Локальный набор scikit-learn. Подключение к интернету не требуется.")
            if st.button("Открыть исходный Iris", key=ui_key("load_iris")):
                replace_project(Project.iris())
        with custom:
            file = st.file_uploader("Файл с прецедентами", type=["csv", "txt"], key=ui_key("dataset_upload"))
            a, b, c = st.columns([1, 1, 1.2])
            sep = a.selectbox("Разделитель", ["Автоматически", ";", ",", "Табуляция"], key=ui_key("separator"))
            encoding = b.selectbox("Кодировка", ["auto", "utf-8-sig", "cp1251"], format_func=lambda v: {"auto": "Автоматически", "utf-8-sig": "UTF-8", "cp1251": "Windows-1251"}[v], key=ui_key("encoding"))
            header = c.checkbox("Первая строка — заголовок", value=True, key=ui_key("has_header"))
            if st.button("Загрузить таблицу", disabled=file is None, key=ui_key("load_table"), type="primary"):
                try:
                    frame = parse_table(file.getvalue(), {"Автоматически": "auto", "Табуляция": "\t"}.get(sep, sep), header, encoding)
                    replace_project(Project.from_frame(frame, file.name, f"Локальный файл: {file.name}"))
                except ValueError as exc:
                    show_error(exc)
            st.caption("Banknote также можно загрузить файлом: четыре числовых признака и класс в последнем столбце.")
        st.caption("Другой набор откроется как новый проект. Сохраните текущую работу в JSON через боковую панель.")


def render_data(project):
    page_header("База прецедентов", "Изучите данные, проверьте классы и подготовьте базу для классификации.")
    dataset_summary(project)
    render_source(project)
    table, edit, distribution = st.tabs(["Обзор данных", "Редактирование", "Распределение классов"])
    with table:
        a, b = st.columns([3, 1])
        filter_text = a.text_input("Поиск по ID или классу", placeholder="Например, Iris-setosa или r000001", key=ui_key("data_filter"), label_visibility="collapsed")
        b.download_button("Скачать CSV", csv_bytes(project.data), "case_base.csv", "text/csv", key=ui_key("data_csv"), use_container_width=True)
        view = project.data
        if filter_text:
            mask = view[ID].str.contains(filter_text, regex=False) | view[project.target].astype(str).str.contains(filter_text, regex=False)
            view = view[mask]
        st.dataframe(view, hide_index=True, use_container_width=True, height=420, column_config={ID: st.column_config.TextColumn("ID", width="small")})
        st.caption(f"Показано {len(view)} из {len(project.data)} записей · {project.source}")
    with edit:
        st.caption("Измените ячейки или добавьте строку внизу таблицы, затем сохраните. ID назначаются автоматически.")
        edited = st.data_editor(project.data, disabled=[ID], num_rows="dynamic", key=ui_key(f"data_editor_{project.revision}"), hide_index=True, use_container_width=True, height=400)
        if st.button("Применить изменения таблицы", key=ui_key("save_data"), type="primary"):
            try:
                edited = edited.copy()
                edited[ID] = [v if pd.notna(v) and str(v).strip() else new_id("e") for v in edited[ID]]
                project.replace_data(edited)
                st.rerun()
            except ValueError as exc:
                show_error(exc)
        st.caption("Новые строки попадут в обучение. Сохранившиеся контрольные ID останутся в контроле; прежние результаты будут отмечены как устаревшие.")
    with distribution:
        a, b = st.columns([2, 1])
        with a:
            st.plotly_chart(distribution_plot(project.data, project.target), use_container_width=True)
        with b:
            panel_title("Состав базы", "Количество объектов каждого класса")
            st.dataframe(project.data[project.target].value_counts(dropna=False).rename("Объектов"), use_container_width=True)


def render_preparation(project):
    page_header("Признаки и разбиение", "Выберите, по каким измерениям сравнивать объекты, и отделите данные для проверки.")
    suffix = f"_{project.revision}"
    a, b = st.columns([1, 2])
    columns = [c for c in project.data.columns if c != ID]
    target = a.selectbox("Что предсказываем · целевой класс", columns, index=columns.index(project.target), key=ui_key("target" + suffix))
    numeric = [c for c in project.data.select_dtypes(include="number").columns if c not in (target, ID)]
    features = b.multiselect("По каким признакам сравниваем", numeric, default=[f for f in project.features if f in numeric], key=ui_key("features" + suffix))
    rows = [{"Признак": f, "Тип": str(project.data[f].dtype), "Минимум": project.data[f].min(), "Максимум": project.data[f].max(),
             "Пропусков": int(project.data[f].isna().sum()), "Вес": project.weights.get(f, 1.0)} for f in features]
    with st.form(ui_key("prep_form" + suffix)):
        panel_title("Веса признаков", "Вес 1 — обычный вклад. Вес 0 исключает признак из расстояния.")
        if rows:
            weights_frame = st.data_editor(pd.DataFrame(rows), disabled=["Признак", "Тип", "Минимум", "Максимум", "Пропусков"],
                column_config={"Вес": st.column_config.NumberColumn(min_value=0.0, step=0.1, required=True)},
                hide_index=True, use_container_width=True, key=ui_key("weights" + suffix + "_" + "|".join(features)))
        else:
            weights_frame = pd.DataFrame(columns=["Признак", "Вес"])
            st.warning("Выберите хотя бы один числовой признак.")
        st.divider()
        panel_title("Обучение и контроль", "Контрольные объекты не участвуют в поиске соседей.")
        a, b, c = st.columns([2, 1, 1])
        test_size = a.slider("Доля контрольной выборки", .05, .5, float(project.preparation["test_size"]), .05, format="%.2f", help="0,20 означает 20% данных для проверки и 80% для обучения.")
        seed = b.number_input("Seed", min_value=0, max_value=2**32 - 1, value=int(project.preparation["seed"]), step=1, help="При одинаковом seed разбиение воспроизводится.")
        stratify = c.checkbox("Сохранить пропорции классов", value=project.preparation["stratify"], help="Стратифицированное разбиение.")
        with st.expander("Подготовка данных · масштабирование и пропуски"):
            scaling = st.selectbox("Масштабирование", list(SCALING), index=list(SCALING).index(project.preparation["scaling"]), format_func=SCALING.get)
            missing = st.selectbox("Обработка пропусков", ["error", "median"], index=["error", "median"].index(project.preparation["missing"]),
                format_func=lambda v: {"error": "Исправлять вручную", "median": "Заполнять медианой обучающей части"}[v])
            st.caption("Медианы и масштабирование обучаются только на обучающей части, при кросс-валидации — внутри каждого fold.")
        if st.form_submit_button("Сохранить признаки и разбиение", type="primary"):
            try:
                weights = dict(zip(weights_frame["Признак"], weights_frame["Вес"].astype(float)))
                project.configure(target, features, weights, {"test_size": test_size, "seed": int(seed), "stratify": stratify, "scaling": scaling, "missing": missing})
                st.session_state["notice"] = "Настройки сохранены. Можно переходить к подбору параметров."
                st.rerun()
            except ValueError as exc:
                show_error(exc)
    if project.test_ids:
        st.caption(f"Применено: {len(project.train_ids)} в обучении · {len(project.test_ids)} в контроле · масштабирование: {SCALING[project.preparation['scaling']]} · версия {project.revision}")
        with st.expander("Посмотреть, какие объекты вошли в обучение и контроль"):
            st.dataframe(project.data[[ID, project.target]].assign(Часть=lambda df: df[ID].map(lambda i: "Контроль" if i in project.test_ids else "Обучение")), hide_index=True)
