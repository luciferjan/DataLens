"""Copyright footer rendered at the end of every page. The year is computed at render time."""
from __future__ import annotations

from datetime import datetime
from html import escape

import streamlit as st

OWNER = "ALANKAR JANAWALEKAR"
VERSION = "1.0.0"


def copyright_text() -> str:
    return f"© {datetime.now().year} {OWNER}. All rights reserved."


def render() -> None:
    st.markdown(f'<div class="dl-footer"><span><b>{escape(copyright_text())}</b></span>'
                f'<span>DataLens v{VERSION} · Interactive Data Analysis &amp; Machine Learning Platform</span></div>',
                unsafe_allow_html=True)
