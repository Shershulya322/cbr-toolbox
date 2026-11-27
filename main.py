"""Run with: streamlit run main.py"""
import streamlit as st
from core.project_state import Project
from components.sidebar import render as render_sidebar
from components.wizard import render as render_wizard
from components.ui import load_theme


def main():
    st.set_page_config(page_title="CBR Toolbox", page_icon="🔎", layout="wide")
    # Interrupt Streamlit's cleanup for settings that must survive page changes.
    # Do not assign uploader/editor/button widget state.
    persistent = ("query_", "classifier_", "evaluation_method", "folds", "all_k", "max_k", "tune_metrics", "tune_weights")
    prefix = f"p{st.session_state.get('project_epoch', 0)}_"
    for key in list(st.session_state):
        if key.startswith(prefix) and key[len(prefix):].startswith(persistent):
            st.session_state[key] = st.session_state[key]
    load_theme()
    if "project" not in st.session_state:
        st.session_state.project = Project.iris()
        st.session_state.project_epoch = 0
        st.session_state.wizard_step = 0
    project = st.session_state.project
    render_sidebar(project)
    if notice := st.session_state.pop("notice", None):
        st.success(notice)
    render_wizard(project)


if __name__ == "__main__":
    main()
