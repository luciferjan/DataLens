from datetime import datetime

import pandas as pd
import streamlit as st

from components.metric_cards import halt

from components import charts
from components.metric_cards import metric_row, note, page_header, require_dataset, section
from modules import data_profiler as dp
from modules import ml_engine as ml
from modules import model_evaluator as ev
from modules import session_manager as sm

sm.init()
page_header("ML Studio", "Train and evaluate regression, classification, clustering and anomaly-detection models without writing code.", eyebrow="Model")
if not require_dataset():
    halt()
df = st.session_state.working_df


def save_model(res: dict, prefix: str) -> None:
    sm.register_model({"id": sm.next_model_id(prefix), "task": res["task"], "algorithm": res["algorithm"], "target": res.get("target"),
                       "features": res["features"], "params": res["params"], "test_size": res.get("test_size"), "random_state": res["random_state"],
                       "n_train": res.get("n_train"), "n_test": res.get("n_test"), "metrics": res["metrics"], "trained_at": datetime.now(),
                       "dataset_shape": df.shape})


def size_gate(algo: str, key: str) -> bool:
    """Returns True when training may proceed."""
    err, warn = ml.size_check(algo, len(df))
    if err:
        st.error(err)
        return False
    if warn:
        st.warning(warn)
        return st.checkbox("I understand — run anyway", key=f"w_{key}_heavy")
    return True


def show_warnings(res: dict) -> None:
    for w in res.get("warnings", []):
        st.warning(w)


def feature_picker(key: str, target: str | None):
    options, defaults, reasons = ml.feature_options(df, target)
    feats = st.multiselect("Input features", options, default=defaults, key=f"w_{key}_feats")
    if reasons:
        note("Excluded by default: " + "; ".join(f"{c} ({r})" for c, r in list(reasons.items())[:5]))
    return feats


def split_controls(key: str):
    c1, c2 = st.columns(2)
    ts = c1.slider("Test split (%)", 5, 50, 20, 5, key=f"w_{key}_split") / 100
    rs = int(c2.number_input("Random state", 0, 99999, 42, key=f"w_{key}_seed"))
    return ts, rs


def supervised(task: str) -> None:
    reg = task == "Regression"
    key = "reg" if reg else "clf"
    algos = ml.REG_ALGOS if reg else ml.CLF_ALGOS
    c1, c2 = st.columns(2)
    algo = c1.selectbox("Algorithm", algos, key=f"w_{key}_algo")
    pool = dp.numeric_cols(df) if reg else [c for c in df.columns if dp.kind_of(df[c]) != "Datetime"]
    preferred = dp.potential_targets(df)["regression" if reg else "classification"]
    tcols = [c for c in preferred if c in pool] + [c for c in pool if c not in preferred]
    if not tcols:
        st.info("No suitable target columns for this task in the current dataset.")
        return
    target = c2.selectbox("Target column", tcols, key=f"w_{key}_target")
    feats = feature_picker(key, target)
    ts, rs = split_controls(key)
    params: dict = {}
    with st.expander("Model settings", expanded=True):
        if algo == "Polynomial Regression":
            params["degree"] = st.slider("Polynomial degree", 2, 5, 2, key=f"w_{key}_deg")
        elif "Decision Tree" in algo:
            a, b, c = st.columns(3)
            params["max_depth"] = a.slider("Max depth", 1, 25, 5, key=f"w_{key}_depth")
            params["min_samples_leaf"] = b.slider("Min samples per leaf", 1, 50, 1, key=f"w_{key}_leaf")
            if reg:
                params["min_samples_split"] = c.slider("Min samples to split", 2, 50, 2, key=f"w_{key}_split_n")
            else:
                params["criterion"] = c.selectbox("Criterion", ["gini", "entropy"], key=f"w_{key}_crit")
        elif algo == "Logistic Regression":
            params["C"] = st.select_slider("Inverse regularisation (C)", [0.01, 0.1, 1.0, 10.0, 100.0], 1.0, key=f"w_{key}_C")
        elif algo == "K-Nearest Neighbours":
            a, b = st.columns(2)
            params["n_neighbors"] = a.slider("Neighbours (K)", 1, 30, 5, key=f"w_{key}_k")
            params["weights"] = b.selectbox("Weights", ["uniform", "distance"], key=f"w_{key}_wt")
        else:
            st.caption("No additional settings for this algorithm.")
        avg = st.radio("Metric averaging", ["weighted", "macro"], horizontal=True, key=f"w_{key}_avg") if not reg else None
    errs, warns = ml.validate_supervised(df, task, target, feats, ts)
    for e in errs:
        st.error(e)
    for w in warns:
        st.warning(w)
    ok_size = size_gate(algo, key)
    if st.button(f"Train {algo}", key=f"w_{key}_train", type="primary", disabled=bool(errs) or not ok_size, icon=":material/play_arrow:"):
        try:
            with st.spinner("Training…"):
                res = (ml.train_regressor(df, target, feats, algo, ts, rs, params) if reg
                       else ml.train_classifier(df, target, feats, algo, ts, rs, params, avg))
        except ml.MLConfigError as exc:
            st.error(str(exc))
        except Exception as exc:  # defensive: never crash the UI on an unexpected sklearn error
            st.error(f"Training failed: {type(exc).__name__}. Check feature types and settings.")
        else:
            res["dataset_shape"] = df.shape
            st.session_state.ml_results[task] = res
            save_model(res, "R" if reg else "C")
            st.success("Model trained and saved to this session. Compare it on the Model Comparison page.")
    res = st.session_state.ml_results.get(task)
    if res:
        show_supervised(res, key)


def show_supervised(res: dict, key: str) -> None:
    reg = res["task"] == "Regression"
    section(f"Results · {res['algorithm']} · target: {res['target']}")
    show_warnings(res)
    m = res["metrics"]
    metric_row([(k, f"{m[k]:.4f}", None, k in ("R²", "Accuracy")) for k in ev.TASK_METRICS[res["task"]]]
               + [("Train / test rows", f"{res['n_train']:,} / {res['n_test']:,}")])
    if reg:
        st.caption(ev.interpret_r2(m["R²"]))
    with st.expander("What do these metrics mean?"):
        for k in ev.TASK_METRICS[res["task"]]:
            st.markdown(f"**{k}** — {ev.METRIC_INFO[k]}")
    if reg:
        a, b = st.columns(2)
        with a:
            charts.show(charts.actual_vs_predicted(res["y_true"], res["y_pred"]), f"{key}_avp")
        with b:
            charts.show(charts.residual_plot(res["y_true"], res["y_pred"]), f"{key}_res")
        a, b = st.columns(2)
        with a:
            charts.show(charts.error_distribution(res["y_true"], res["y_pred"]), f"{key}_err")
        imp_col = b
    else:
        a, b = st.columns(2)
        with a:
            norm = st.toggle("Normalise confusion matrix by row", key=f"w_{key}_norm")
            charts.show(charts.confusion_heatmap(res["confusion"], res["labels"], norm), f"{key}_cm")
        with b:
            charts.show(charts.actual_vs_pred_classes(res["y_true"], res["y_pred"], res["labels"]), f"{key}_avp")
        section("Classification report")
        st.dataframe(res["report"], width="stretch")
        imp_col = st.container()
    if not res["importance"].empty:
        with imp_col:
            charts.show(charts.importance_bar(res["importance"]), f"{key}_imp")
    elif not reg or res["algorithm"] == "Polynomial Regression":
        pass


def clustering() -> None:
    nums = dp.numeric_cols(df)
    st.info("Clustering is unsupervised: no target column is needed. Features are median-imputed and standardised before clustering.", icon=":material/info:")
    if len(nums) < 2:
        st.error("No suitable numerical features: clustering needs at least two numeric columns.")
        return
    c1, c2 = st.columns(2)
    algo = c1.selectbox("Algorithm", ml.CLU_ALGOS, key="w_clu_algo")
    rs = int(c2.number_input("Random state", 0, 99999, 42, key="w_clu_seed"))
    feats = st.multiselect("Numerical features", nums, default=nums[:6], key="w_clu_feats")
    params: dict = {}
    with st.expander("Model settings", expanded=True):
        if algo == "DBSCAN":
            a, b = st.columns(2)
            params["eps"] = a.slider("Neighbourhood radius (eps, standardised units)", 0.1, 5.0, 0.8, 0.05, key="w_clu_eps")
            params["min_samples"] = b.slider("Min samples", 2, 50, 5, key="w_clu_ms")
        else:
            params["n_clusters"] = st.slider("Number of clusters", 2, 12, 3, key="w_clu_k")
            if algo.startswith("Hier"):
                params["linkage"] = st.selectbox("Linkage", ["ward", "complete", "average", "single"], key="w_clu_link")
    ok_size = size_gate(algo, "clu")
    if len(feats) >= 2 and algo == "K-Means":
        with st.expander("Elbow method & silhouette analysis"):
            if st.button("Run elbow analysis", key="w_clu_elbow"):
                try:
                    st.session_state.ml_results["elbow"] = ml.elbow_analysis(df, feats, 10, rs)
                except ml.MLConfigError as exc:
                    st.error(str(exc))
            e = st.session_state.ml_results.get("elbow")
            if e is not None and not e.empty:
                charts.show(charts.elbow_figure(e), "clu_elbow")
                note("Look for the 'elbow' where inertia stops dropping sharply, and for a k with a high silhouette score.")
    if len(feats) < 2:
        st.warning("Select at least two numerical features.")
    if st.button(f"Run {algo}", key="w_clu_run", type="primary", disabled=len(feats) < 2 or not ok_size, icon=":material/play_arrow:"):
        try:
            with st.spinner("Clustering…"):
                res = ml.run_clustering(df, feats, algo, params, rs)
        except ml.MLConfigError as exc:
            st.error(str(exc))
        else:
            st.session_state.ml_results["Clustering"] = res
            save_model(res, "K")
            lab = df.copy()
            lab["cluster"] = res["label_names"]
            st.session_state.cluster_df = lab
            st.success("Clustering saved to this session. Cluster labels are available in Reports.")
    res = st.session_state.ml_results.get("Clustering")
    if res:
        section(f"Results · {res['algorithm']}")
        show_warnings(res)
        m = res["metrics"]
        metric_row([("Clusters", m["Clusters"], None, True), ("Silhouette", "n/a" if m["Silhouette"] is None else f"{m['Silhouette']:.4f}"),
                    ("Noise points", m["Noise points"]), ("Records", f"{res['n_rows']:,}")])
        with st.expander("What do these metrics mean?"):
            for k in ev.TASK_METRICS["Clustering"]:
                st.markdown(f"**{k}** — {ev.METRIC_INFO[k]}")
        a, b = st.columns([3, 2])
        with a:
            charts.show(charts.cluster_scatter(res["plot"], res["xlabel"], res["ylabel"]), "clu_scatter")
        with b:
            charts.show(charts.cluster_distribution(res["label_names"]), "clu_dist")
        section("Cluster summary (feature means)")
        st.dataframe(res["summary"], hide_index=True, width="stretch")


def anomaly() -> None:
    nums = dp.numeric_cols(df)
    st.info("Isolation Forest flags records that are easy to isolate from the rest. Results are potential anomalies for review, not confirmed errors or fraud.", icon=":material/info:")
    if len(nums) < 2:
        st.error("No suitable numerical features: select at least two numeric columns.")
        return
    feats = st.multiselect("Numerical features", nums, default=nums[:6], key="w_ano_feats")
    a, b, c = st.columns(3)
    cont = a.slider("Contamination (expected share of anomalies)", 0.01, 0.30, 0.05, 0.01, key="w_ano_cont")
    n_est = b.slider("Trees", 50, 500, 100, 50, key="w_ano_trees")
    rs = int(c.number_input("Random state", 0, 99999, 42, key="w_ano_seed"))
    ok_size = size_gate("Isolation Forest", "ano")
    if st.button("Run Isolation Forest", key="w_ano_run", type="primary", disabled=len(feats) < 2 or not ok_size, icon=":material/play_arrow:"):
        try:
            with st.spinner("Scoring records…"):
                res = ml.run_isolation_forest(df, feats, cont, n_est, rs)
        except ml.MLConfigError as exc:
            st.error(str(exc))
        else:
            st.session_state.ml_results["Anomaly Detection"] = res
            st.session_state.anomaly_df = res["result"]
            save_model(res, "A")
            st.success("Anomaly scores saved to this session and available in Reports.")
    res = st.session_state.ml_results.get("Anomaly Detection")
    if res:
        section("Results · Isolation Forest")
        show_warnings(res)
        metric_row([("Records scored", f"{res['metrics']['Records']:,}"), ("Potential anomalies", res["metrics"]["Potential anomalies"], None, True),
                    ("Contamination", f"{res['params']['contamination']:.0%}")])
        a, b = st.columns(2)
        with a:
            charts.show(charts.anomaly_scatter(res["plot"], res["xlabel"], res["ylabel"]), "ano_scatter")
        with b:
            charts.show(charts.anomaly_score_hist(res["plot"]), "ano_hist")
        section("Most unusual records")
        top = res["result"].sort_values("anomaly_score", ascending=False)
        st.dataframe(top[top["anomaly_flag"] == "Potential anomaly"].head(100), width="stretch")
        st.download_button("Download dataset with anomaly labels (CSV)", res["result"].to_csv(index=False).encode("utf-8"), "datalens_anomalies.csv", "text/csv", key="dl_ano_ml")


tabs = st.tabs(["Regression", "Classification", "Clustering", "Anomaly detection"])
with tabs[0]:
    supervised("Regression")
with tabs[1]:
    supervised("Classification")
with tabs[2]:
    clustering()
with tabs[3]:
    anomaly()
