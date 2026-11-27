import streamlit as st
from html import escape
from components.datasets_view import render_data, render_preparation
from components.tuning_view import render as render_tuning
from components.classification_view import render as render_classification
from components.results_view import render as render_results

STEPS = ["Данные", "Признаки и разбиение", "Подбор параметров", "Классификация и добавление", "Экспорт"]


def requirement(project, step):
    if step == 0:
        return None if len(project.data) else "Датасет не загружен. Откройте Iris или загрузите CSV/TXT."
    try:
        project.partition()
    except ValueError as exc:
        return str(exc)
    if step == 2 and not any(run["revision"] == project.revision for run in project.history):
        return "Запустите подбор параметров на текущей версии базы."
    if step == 3 and not any(c["after_revision"] == project.revision for c in project.comparisons):
        return "Классифицируйте и добавьте хотя бы одну строку, чтобы получить сравнение до и после."
    return None


def render(project):
    step = st.session_state.get("wizard_step", 0)
    steps = ''.join(f'<div class="cbr-step {"active" if i == step else "done" if i < step else ""}"><b>ШАГ {i + 1:02d}</b>{escape(s)}</div>' for i, s in enumerate(STEPS))
    st.markdown(f'<div class="cbr-steps" aria-label="Шаг {step + 1} из {len(STEPS)}">{steps}</div>', unsafe_allow_html=True)
    if step == 0:
        render_data(project)
    elif step == 1:
        render_preparation(project)
    elif step == 2:
        render_tuning(project)
    elif step == 3:
        render_classification(project)
    else:
        render_results(project)
    st.divider()
    error = requirement(project, step)
    if error:
        st.info(f"Для следующего шага: {error}")
    a, middle, b = st.columns([1, 3, 1])
    if a.button("← Назад", disabled=step == 0, key="wizard_back", use_container_width=True):
        st.session_state.wizard_step = step - 1
        st.rerun()
    if step < len(STEPS) - 1:
        middle.caption(f"Следующий шаг: {STEPS[step + 1]}")
    if b.button("Далее →", disabled=step == len(STEPS) - 1 or error is not None, key="wizard_next", type="primary", use_container_width=True):
        st.session_state.wizard_step = step + 1
        st.session_state.wizard_furthest = max(step + 1, st.session_state.get("wizard_furthest", 0))
        st.rerun()
