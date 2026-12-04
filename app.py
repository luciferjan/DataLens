"""DataLens entry point: page config, theme, navigation and the shared footer."""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="DataLens · Data Analysis Platform", page_icon="assets/favicon.svg" if Path("assets/favicon.svg").exists() else None,
                   layout="wide", initial_sidebar_state="expanded")

from components import footer, sidebar  # noqa: E402  (after set_page_config)
from components.metric_cards import PageHalt  # noqa: E402
from modules import session_manager as sm  # noqa: E402

sm.init()
css = (Path(__file__).parent / "styles" / "main.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

PAGES = [
    ("pages/1_Overview.py", "Overview", ":material/space_dashboard:", "overview"),
    ("pages/2_Dataset_Explorer.py", "Dataset Explorer", ":material/table_view:", "dataset-explorer"),
    ("pages/3_Data_Cleaning.py", "Data Cleaning", ":material/cleaning_services:", "data-cleaning"),
    ("pages/4_Exploratory_Analysis.py", "Exploratory Analysis", ":material/monitoring:", "exploratory-analysis"),
    ("pages/5_ML_Studio.py", "ML Studio", ":material/model_training:", "ml-studio"),
    ("pages/6_Model_Comparison.py", "Model Comparison", ":material/compare_arrows:", "model-comparison"),
    ("pages/7_Reports.py", "Reports", ":material/description:", "reports"),
]
pages = [st.Page(p, title=t, icon=i, url_path=u, default=(n == 0)) for n, (p, t, i, u) in enumerate(PAGES)]
nav = st.navigation(pages, position="hidden")
sidebar.render([(pg, t, i) for pg, (_, t, i, _) in zip(pages, PAGES)])
try:
    nav.run()
except PageHalt:  # empty-state pages end early; the footer must still render
    pass
footer.render()
