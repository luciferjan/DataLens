"""Dataset upload + sample selector."""
from __future__ import annotations

import streamlit as st

from modules import data_loader as dl
from modules import session_manager as sm


def render() -> None:
    left, right = st.columns([2, 1], gap="large")
    with left:
        f = st.file_uploader("Upload a dataset", type=["csv", "xlsx", "xls"], key=f"uploader_{st.session_state.uploader_nonce}",
                             help="CSV, XLSX or XLS. Files are processed in memory and never stored.")
        st.caption(f"Supported formats: CSV, XLSX, XLS  ·  Maximum file size: {dl.MAX_FILE_MB} MB  ·  Up to {dl.MAX_ROWS:,} rows")
        if f is not None:
            sig = (f.name, f.size)
            if st.session_state.last_file_sig != sig:
                try:
                    with st.spinner("Reading dataset…"):
                        df, notes = dl.load_file(f.name, f.getvalue())
                except dl.DataLoadError as exc:
                    st.error(str(exc))
                else:
                    sm.set_dataset(df, f.name, notes)
                    st.session_state.last_file_sig = sig
                    st.rerun()
    with right:
        choice = st.selectbox("Or try a sample dataset", dl.SAMPLE_DATASETS, key="sample_choice")
        if st.button("Load sample", key="load_sample_btn", width="stretch", icon=":material/dataset:"):
            sm.set_dataset(dl.load_sample(choice), choice.split(" (")[0] + ".csv", [])
            st.session_state.last_file_sig = None
            st.rerun()
