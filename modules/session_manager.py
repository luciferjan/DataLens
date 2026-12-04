"""Streamlit session-state helpers. Everything lives in memory for the current session only."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

MAX_HISTORY = 20
WIDGET_PREFIX = "w_"

_DEFAULTS = {
    "original_df": None,
    "working_df": None,
    "filename": None,
    "load_notes": [],
    "history": [],        # [{"desc", "before", "time"}]
    "models": [],         # trained-model summaries for comparison
    "ml_results": {},     # latest full result per task (for display + reports)
    "cluster_df": None,
    "anomaly_df": None,
    "uploader_nonce": 0,
    "last_file_sig": None,
    "report_pdf": None,
}


def _fresh(value):
    return list(value) if isinstance(value, list) else dict(value) if isinstance(value, dict) else value


def init() -> None:
    for key, value in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = _fresh(value)


def has_data() -> bool:
    return st.session_state.get("working_df") is not None


def clear_widget_state() -> None:
    """Drop page-widget state so stale column selections never outlive a dataset change."""
    for key in [k for k in st.session_state.keys() if str(k).startswith(WIDGET_PREFIX)]:
        del st.session_state[key]


def clear_analysis() -> None:
    st.session_state.history = []
    st.session_state.models = []
    st.session_state.ml_results = {}
    st.session_state.cluster_df = None
    st.session_state.anomaly_df = None
    st.session_state.report_pdf = None


def set_dataset(df: pd.DataFrame, filename: str, notes: list[str] | None = None) -> None:
    clear_analysis()
    clear_widget_state()
    st.session_state.original_df = df.copy()
    st.session_state.working_df = df.copy()
    st.session_state.filename = filename
    st.session_state.load_notes = notes or []


def reset_session() -> None:
    nonce = st.session_state.get("uploader_nonce", 0) + 1
    clear_widget_state()
    for key, value in _DEFAULTS.items():
        st.session_state[key] = _fresh(value)
    st.session_state.uploader_nonce = nonce


def apply_operation(description: str, new_df: pd.DataFrame) -> None:
    """Commit a cleaning step. The previous frame is kept on the undo stack."""
    hist = st.session_state.history
    hist.append({"desc": description, "before": st.session_state.working_df, "time": datetime.now()})
    if len(hist) > MAX_HISTORY:
        hist.pop(0)
    st.session_state.working_df = new_df
    st.session_state.cluster_df = None
    st.session_state.anomaly_df = None
    st.session_state.report_pdf = None
    clear_widget_state()


def undo() -> bool:
    if not st.session_state.history:
        return False
    entry = st.session_state.history.pop()
    st.session_state.working_df = entry["before"]
    st.session_state.report_pdf = None
    clear_widget_state()
    return True


def reset_to_original() -> None:
    st.session_state.working_df = st.session_state.original_df.copy()
    st.session_state.history = []
    st.session_state.report_pdf = None
    clear_widget_state()


def operation_log() -> list[str]:
    return [h["desc"] for h in st.session_state.get("history", [])]


def register_model(summary: dict) -> None:
    st.session_state.models.append(summary)
    st.session_state.report_pdf = None


def next_model_id(prefix: str) -> str:
    n = sum(1 for m in st.session_state.models if m["id"].startswith(prefix)) + 1
    return f"{prefix}{n}"
