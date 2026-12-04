"""Reusable HTML-based UI building blocks. All dynamic text is escaped."""
from __future__ import annotations

from html import escape

import streamlit as st

_UPLOAD_ICON = ('<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#E50D25" stroke-width="1.6" '
                'stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>')


def page_header(title: str, description: str, eyebrow: str = "DataLens") -> None:
    st.markdown(f'<div class="dl-header"><div class="dl-eyebrow">{escape(eyebrow)}</div><h1>{escape(title)}</h1>'
                f'<div class="desc">{escape(description)}</div></div>', unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="dl-section">{escape(title)}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="dl-note">{escape(text)}</div>', unsafe_allow_html=True)


def metric_row(items: list[tuple]) -> None:
    """items: (label, value[, sub[, accent]])."""
    cells = []
    for it in items:
        label, value = it[0], it[1]
        sub = it[2] if len(it) > 2 and it[2] else ""
        accent = " accent" if len(it) > 3 and it[3] else ""
        cells.append(f'<div class="dl-metric{accent}"><div class="l">{escape(str(label))}</div>'
                     f'<div class="v">{escape(str(value))}</div>' + (f'<div class="s">{escape(str(sub))}</div>' if sub else "") + "</div>")
    st.markdown(f'<div class="dl-grid">{"".join(cells)}</div>', unsafe_allow_html=True)


def insight_list(items: list[dict]) -> None:
    html = "".join(f'<div class="dl-insight {escape(i.get("level", "info"))}">{escape(i["text"])}</div>' for i in items)
    st.markdown(f'<div class="dl-insights">{html}</div>', unsafe_allow_html=True)


def empty_state(title: str, description: str, icon: bool = True) -> None:
    st.markdown(f'<div class="dl-empty">{_UPLOAD_ICON if icon else ""}<div class="t">{escape(title)}</div>'
                f'<div class="d">{escape(description)}</div></div>', unsafe_allow_html=True)


def require_dataset() -> bool:
    """Render a standard empty state when no dataset is loaded. Returns True if data is available."""
    from modules import session_manager as sm

    if sm.has_data():
        return True
    empty_state("No dataset loaded", "Upload a CSV or Excel file on the Overview page, or load a sample dataset, to unlock this workspace.")
    st.page_link("pages/1_Overview.py", label="Go to Overview", icon=":material/upload_file:")
    return False


def workflow_strip(steps: list[str]) -> None:
    st.markdown('<div class="dl-flow">' + "".join(f"<span>{escape(s)}</span>" for s in steps) + "</div>", unsafe_allow_html=True)


class PageHalt(Exception):
    """Ends a page early (empty states) without st.stop(), so app.py can still render the footer."""


def halt() -> None:
    raise PageHalt()
