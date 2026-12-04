import streamlit as st

from components.metric_cards import halt

from components import upload_component
from components.metric_cards import empty_state, insight_list, metric_row, page_header, section, workflow_strip
from modules import data_profiler as dp
from modules import session_manager as sm

sm.init()
page_header("DataLens", "Understand your data. Discover patterns. Build predictive models.", eyebrow="Interactive Data Analysis & Machine Learning Platform")
workflow_strip(["UPLOAD", "PROFILE", "CLEAN", "EXPLORE", "TRAIN", "EVALUATE", "EXPORT"])

section("Dataset")
upload_component.render()

if not sm.has_data():
    empty_state("No dataset loaded", "Upload a CSV or Excel file, or load a sample dataset, to see a live profile of its structure, quality and modelling potential.")
    halt()

df = st.session_state.working_df
for n in st.session_state.load_notes:
    st.info(n, icon=":material/info:")

m = dp.overview_metrics(df)
section("Overview")
metric_row([
    ("Rows", f"{m['rows']:,}"), ("Columns", m["columns"]), ("Numerical", m["numeric"]), ("Categorical", m["categorical"]),
    ("Missing values", f"{m['missing']:,}", None, m["missing"] > 0), ("Duplicate rows", f"{m['duplicates']:,}", None, m["duplicates"] > 0),
    ("Completeness", f"{m['completeness']:.1f}%"),
])

left, right = st.columns([3, 2], gap="large")
with left:
    section("Dataset preview")
    t1, t2 = st.tabs(["First 10 rows", "Columns & types"])
    with t1:
        st.dataframe(df.head(10), width="stretch", hide_index=True)
        st.caption(f"{len(df):,} rows × {df.shape[1]} columns")
    with t2:
        st.dataframe(dp.column_profile(df)[["Column", "Kind", "Dtype", "Unique", "Missing"]], width="stretch", hide_index=True)
with right:
    section("Quick insights")
    insight_list(dp.quick_insights(df))
