from html import escape
import streamlit as st
from core.project_state import export_project, import_project
from utils.helpers import ui_key, replace_project, show_error, SCALING
from components.ui import LOGO
from components.wizard import STEPS

def open_step(index):
    st.session_state.wizard_step = index


def render(project):
    with st.sidebar:
        st.markdown(f'<div class="cbr-brand"><div class="cbr-logo">{LOGO}</div><div><strong>CBR Toolbox</strong><small>Case-Based Reasoning</small></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="cbr-label">Текущий проект</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="cbr-project"><div class="cbr-project-name"><span><span class="cbr-dot"></span>{escape(project.name)}</span><span class="cbr-version">v{project.revision}</span></div><p>{len(project.data)} объектов · {len(project.features)} признаков · {project.data[project.target].nunique()} класса</p></div>', unsafe_allow_html=True)
        st.markdown('<div class="cbr-label">Лабораторная работа</div>', unsafe_allow_html=True)
        current = st.session_state.get("wizard_step", 0)
        furthest = max(current, st.session_state.get("wizard_furthest", 0))
        with st.container(key="wizard_navigation"):
            for index, label in enumerate(STEPS):
                st.button(f"{index + 1:02d}   {label}", key=f"nav_step_{index}", width="stretch",
                          type="primary" if current == index else "secondary", disabled=index > furthest,
                          on_click=open_step, args=(index,))
        st.divider()
        with st.expander("Проект · сохранить / открыть"):
            with st.form(ui_key("rename")):
                name = st.text_input("Название проекта", value=project.name)
                if st.form_submit_button("Сохранить название", use_container_width=True):
                    if name.strip():
                        project.name = name.strip()
                        st.rerun()
                    else:
                        st.error("Введите название проекта.")
            st.download_button("Скачать проект JSON", export_project(project), "cbr_project.json", "application/json", key=ui_key("sidebar_export"), use_container_width=True)
            upload = st.file_uploader("Открыть проект JSON", type=["json"], key="project_upload")
            if st.button("Импортировать проект", disabled=upload is None, use_container_width=True):
                try:
                    replace_project(import_project(upload.getvalue()))
                except ValueError as exc:
                    show_error(exc)
        with st.expander("Текущие настройки"):
            st.caption(f"Масштабирование: {SCALING[project.preparation['scaling']]}")
            st.caption(f"Обучение: {len(project.train_ids)} · контроль: {len(project.test_ids)}")
            st.caption(f"Seed: {project.preparation['seed']} · версия базы: {project.revision}")
        st.caption("Работа сохраняется в сеансе. Скачайте JSON, чтобы продолжить позже.")
