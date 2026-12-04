"""Persistent left sidebar: brand, navigation, dataset status and reset control."""
from __future__ import annotations

from html import escape

import streamlit as st

from components.footer import VERSION
from modules import session_manager as sm

_MARK = ('<svg width="30" height="30" viewBox="0 0 32 32" fill="none"><circle cx="16" cy="16" r="13" stroke="#FFFFFF" stroke-width="2.4"/>'
         '<circle cx="16" cy="16" r="5.2" fill="#E50D25"/><path d="M26 6 L21 11" stroke="#E50D25" stroke-width="2.4" stroke-linecap="round"/></svg>')


def render(nav: list[tuple]) -> None:
    """nav: list of (st.Page, label, material_icon)."""
    with st.sidebar:
        st.markdown(f'<div class="dl-brand">{_MARK}<div><div class="name">DataLens</div>'
                    f'<div class="sub">DATA ANALYSIS PLATFORM</div></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="dl-navlabel">Workspace</div>', unsafe_allow_html=True)
        for page, label, icon in nav:
            st.page_link(page, label=label, icon=icon)
        st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
        if sm.has_data():
            df = st.session_state.working_df
            edits = len(st.session_state.history)
            st.markdown(f'<div class="dl-status"><div class="row"><span class="dl-dot on"></span>DATASET LOADED</div>'
                        f'<div class="file">{escape(str(st.session_state.filename))}</div>'
                        f'<div class="dim">{len(df):,} rows × {df.shape[1]} cols</div>'
                        f'<div class="dim">{edits} cleaning step{"s" if edits != 1 else ""} applied</div></div>', unsafe_allow_html=True)
            if st.button("Clear dataset", key="sidebar_clear", width="stretch", icon=":material/restart_alt:"):
                sm.reset_session()
                st.rerun()
        else:
            st.markdown('<div class="dl-status"><div class="row"><span class="dl-dot"></span>NO DATASET</div>'
                        '<div class="dim" style="margin-top:.4rem">Upload a file on Overview to begin.</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="dl-version">DataLens v{VERSION}</div>', unsafe_allow_html=True)
