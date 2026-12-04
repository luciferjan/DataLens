import streamlit as st

from components.metric_cards import halt

from components.metric_cards import note, page_header, require_dataset, section
from modules import report_generator as rg
from modules import session_manager as sm

sm.init()
page_header("Reports & Exports", "Generate a formatted PDF report and download cleaned data, model results and labelled datasets.", eyebrow="Export")
if not require_dataset():
    halt()
ss = st.session_state
df = ss.working_df
models = [m for m in ss.models if m["task"] in ("Regression", "Classification", "Clustering", "Anomaly Detection")]

section("Report contents")
status = [("Dataset information, types, missing values, duplicates, statistics", True, "Always included"),
          ("Data-cleaning operations", bool(ss.history), f"{len(ss.history)} step(s) applied" if ss.history else "Not performed — omitted"),
          ("Exploratory visualisations and correlation", len(__import__("modules.data_profiler", fromlist=["x"]).numeric_cols(df)) >= 1, "Generated automatically from the working dataset"),
          ("Machine-learning configuration, metrics and comparison", bool(models), f"{len(models)} model run(s) trained" if models else "No models trained — omitted"),
          ("Observations, limitations and conclusion", True, "Always included")]
for label, ok, detail in status:
    st.markdown(f"{':material/check_circle:' if ok else ':material/radio_button_unchecked:'} **{label}** — {detail}")

section("PDF report")
if st.button("Generate PDF report", key="w_gen_pdf", type="primary", icon=":material/picture_as_pdf:"):
    try:
        with st.spinner("Building report…"):
            ss.report_pdf = rg.build_pdf({"filename": ss.filename, "original": ss.original_df, "working": df, "history": sm.operation_log(),
                                          "models": ss.models, "ml_results": ss.ml_results, "cluster_df": ss.cluster_df, "anomaly_df": ss.anomaly_df})
    except Exception as exc:
        ss.report_pdf = None
        st.error(f"The report could not be generated ({type(exc).__name__}). Try again after re-running your analysis.")
if ss.report_pdf:
    st.success("Report ready.")
    st.download_button("Download analysis report (PDF)", ss.report_pdf, "datalens_report.pdf", "application/pdf", key="dl_pdf", type="primary", icon=":material/download:")
    note("The report reflects the dataset and models as they were when you pressed Generate. Regenerate after making changes.")

section("Data exports")
stem = (ss.filename or "dataset").rsplit(".", 1)[0]
c1, c2, c3 = st.columns(3)
with c1:
    st.download_button("Cleaned data (CSV)", df.to_csv(index=False).encode("utf-8"), f"{stem}_cleaned.csv", "text/csv", key="dl_csv", width="stretch", icon=":material/download:")
    if ss.get("xlsx_ready") and ss.get("xlsx_sig") == (len(df), df.shape[1], len(ss.history)):
        st.download_button("Cleaned data (Excel)", ss.xlsx_ready, f"{stem}_cleaned.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_xlsx", width="stretch", icon=":material/download:")
    elif st.button("Prepare Excel export", key="w_prep_xlsx", width="stretch", icon=":material/table:"):
        with st.spinner("Writing workbook…"):
            ss.xlsx_ready, ss.xlsx_sig = rg.to_excel_bytes(df), (len(df), df.shape[1], len(ss.history))
        st.rerun()
with c2:
    comp = rg.models_to_frame(ss.models)
    st.download_button("Model comparison (CSV)", comp.to_csv(index=False).encode("utf-8") if not comp.empty else b"", "datalens_model_comparison.csv", "text/csv",
                       key="dl_models", width="stretch", disabled=comp.empty, icon=":material/download:")
    st.caption("Train models in ML Studio to enable." if comp.empty else f"{len(comp)} model run(s).")
with c3:
    cl, an = ss.cluster_df, ss.anomaly_df
    st.download_button("Dataset with cluster labels (CSV)", cl.to_csv(index=False).encode("utf-8") if cl is not None else b"", "datalens_clusters.csv", "text/csv",
                       key="dl_clusters", width="stretch", disabled=cl is None, icon=":material/download:")
    st.download_button("Dataset with anomaly labels (CSV)", an.to_csv(index=False).encode("utf-8") if an is not None else b"", "datalens_anomalies.csv", "text/csv",
                       key="dl_anom", width="stretch", disabled=an is None, icon=":material/download:")
    if cl is None or an is None:
        st.caption("Run clustering / anomaly detection in ML Studio to enable.")
