import streamlit as st

from components.metric_cards import halt

from components import charts
from components.metric_cards import empty_state, note, page_header, require_dataset, section
from modules import model_evaluator as ev
from modules import session_manager as sm

sm.init()
page_header("Model Comparison", "Compare models trained in this session. Only models of the same task are compared, and only with comparable metrics.", eyebrow="Evaluate")
if not require_dataset():
    halt()
models = [m for m in st.session_state.models if m["task"] in ev.TASK_METRICS]
if not models:
    empty_state("No trained models yet", "Train at least one model in ML Studio. Results appear here as you train them during this session.", icon=False)
    st.page_link("pages/5_ML_Studio.py", label="Open ML Studio", icon=":material/model_training:")
    halt()

tasks = [t for t in ev.TASK_METRICS if any(m["task"] == t for m in models)]
c1, c2, c3 = st.columns(3)
task = c1.selectbox("Task", tasks, key="w_cmp_task")
target = None
if task != "Clustering":
    targets = sorted({m["target"] for m in models if m["task"] == task})
    target = c2.selectbox("Target column", targets, key="w_cmp_target")
    note("Models are only comparable when they predict the same target.")
metric = c3.selectbox("Rank by", [m for m in ev.TASK_METRICS[task] if m in ev.HIGHER_IS_BETTER], key="w_cmp_metric")

table = ev.comparison_table(models, task, target)
best = ev.best_model(table, metric)
section("Comparison table")
if best is not None:
    st.success(f"Best by {metric}: **{best['Algorithm']}** ({best['ID']}) — {best[metric]:.4f}")
cfg = {k: st.column_config.NumberColumn(format="%.4f") for k in ev.TASK_METRICS[task]}
st.dataframe(table, hide_index=True, width="stretch", column_config=cfg)
st.markdown(ev.explain_comparison(table, metric, task))

section("Metric charts")
metrics_to_plot = ev.TASK_METRICS[task] if task != "Clustering" else ["Silhouette", "Clusters", "Noise points"]
cols = st.columns(2)
for i, k in enumerate(metrics_to_plot):
    with cols[i % 2]:
        charts.show(charts.metric_bar(table, k, best["ID"] if best is not None else None), f"cmp_{task}_{k}")
with st.expander("Metric definitions"):
    for k in metrics_to_plot:
        st.markdown(f"**{k}** — {ev.METRIC_INFO[k]}")

full = ev.comparison_table(models, task)
st.download_button("Download comparison (CSV)", full.to_csv(index=False).encode("utf-8"), f"datalens_{task.lower()}_comparison.csv", "text/csv", key="dl_cmp")
if st.button("Clear trained models", key="w_cmp_clear"):
    st.session_state.models = []
    st.session_state.ml_results = {}
    st.rerun()
