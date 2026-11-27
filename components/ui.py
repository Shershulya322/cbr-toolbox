"""Shared presentation components; no model or data mutation."""
from html import escape
from pathlib import Path
import streamlit as st

LOGO = '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M6 7h12M6 12h12M6 17h7" stroke="white" stroke-width="2" stroke-linecap="round"/><circle cx="4" cy="7" r="1" fill="white"/><circle cx="4" cy="12" r="1" fill="white"/><circle cx="4" cy="17" r="1" fill="white"/></svg>'
EMPTY_ICON = '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M4 4v16h16M7 14l4-5 4 3 5-7" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'


def load_theme():
    css = (Path(__file__).resolve().parents[1] / "assets" / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def page_header(title, description):
    st.markdown(f'<div class="cbr-heading"><div class="cbr-eyebrow">Рабочее пространство <span>/</span> Лабораторная работа № 6</div><h1>{escape(title)}</h1><p>{escape(description)}</p></div>', unsafe_allow_html=True)


def panel_title(title, note=""):
    st.markdown(f'<div class="cbr-panel-title">{escape(title)}</div>' + (f'<div class="cbr-panel-note">{escape(note)}</div>' if note else ""), unsafe_allow_html=True)


def summary_cards(items):
    cards = ''.join(f'<div class="cbr-stat"><div class="cbr-stat-label">{escape(str(label))}</div><div class="cbr-stat-value">{escape(str(value))}</div><div class="cbr-stat-note">{escape(str(note))}</div></div>' for label, value, note in items)
    st.markdown(f'<div class="cbr-summary">{cards}</div>', unsafe_allow_html=True)


def dataset_summary(project):
    summary_cards([("Объекты", len(project.data), project.name), ("Признаки", len(project.features), "числовые измерения"),
                   ("Классы", project.data[project.target].nunique(), "целевые категории"),
                   ("Контрольная выборка", len(project.test_ids) if project.test_ids else "—", f"{len(project.train_ids)} в обучении" if project.train_ids else "настройте на следующем шаге")])


def empty_state(title, description):
    st.markdown(f'<div class="cbr-empty"><div class="cbr-empty-icon">{EMPTY_ICON}</div><strong>{escape(title)}</strong><p>{escape(description)}</p></div>', unsafe_allow_html=True)
