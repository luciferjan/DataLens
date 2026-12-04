"""Plotly rendering wrapper and ML-specific figures (all use the DataLens theme)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.visualization import RED, SEQUENTIAL, SERIES, TEXT, TEXT2, apply_theme

_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, width="stretch", config=_CONFIG, key=key)


def actual_vs_predicted(y, yp) -> go.Figure:
    lo, hi = float(min(np.min(y), np.min(yp))), float(max(np.max(y), np.max(yp)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y, y=yp, mode="markers", name="Predictions", marker=dict(color=RED, size=6, opacity=0.75)))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect fit", line=dict(color=TEXT2, dash="dash", width=1.5)))
    fig.update_xaxes(title="Actual"); fig.update_yaxes(title="Predicted")
    return apply_theme(fig, "Actual vs predicted")


def residual_plot(y, yp) -> go.Figure:
    res = np.asarray(y) - np.asarray(yp)
    fig = go.Figure(go.Scatter(x=yp, y=res, mode="markers", marker=dict(color=RED, size=6, opacity=0.75)))
    fig.add_hline(y=0, line=dict(color=TEXT2, dash="dash", width=1.5))
    fig.update_xaxes(title="Predicted"); fig.update_yaxes(title="Residual (actual − predicted)")
    return apply_theme(fig, "Residuals", legend=False)


def error_distribution(y, yp) -> go.Figure:
    res = np.asarray(y) - np.asarray(yp)
    fig = go.Figure(go.Histogram(x=res, nbinsx=30, marker=dict(color=RED, line=dict(color="#292929", width=1))))
    fig.update_xaxes(title="Prediction error"); fig.update_yaxes(title="Count")
    return apply_theme(fig, "Prediction error distribution", legend=False)


def importance_bar(imp: pd.DataFrame, title: str = "Feature importance") -> go.Figure:
    d = imp.sort_values("Importance").tail(15)
    fig = go.Figure(go.Bar(x=d["Importance"] * 100, y=d["Feature"], orientation="h", marker=dict(color=RED)))
    fig.update_xaxes(title="Relative importance (%)")
    return apply_theme(fig, title, height=max(260, 26 * len(d) + 90), legend=False)


def confusion_heatmap(cm: np.ndarray, labels: list[str], normalise: bool = False) -> go.Figure:
    z = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalise else cm
    text = np.round(z, 2) if normalise else z
    fig = go.Figure(go.Heatmap(z=z, x=labels, y=labels, colorscale=SEQUENTIAL, text=text, texttemplate="%{text}",
                               textfont=dict(family="IBM Plex Mono", size=13), showscale=False,
                               hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z}<extra></extra>"))
    fig.update_xaxes(title="Predicted", type="category"); fig.update_yaxes(title="Actual", autorange="reversed", type="category")
    return apply_theme(fig, "Confusion matrix" + (" (row-normalised)" if normalise else ""), height=max(340, 60 * len(labels) + 120), legend=False)


def actual_vs_pred_classes(y, yp, labels) -> go.Figure:
    a = pd.Series(y).value_counts().reindex(labels).fillna(0)
    p = pd.Series(yp).value_counts().reindex(labels).fillna(0)
    fig = go.Figure([go.Bar(name="Actual", x=labels, y=a.values, marker_color="#6B6B6B"), go.Bar(name="Predicted", x=labels, y=p.values, marker_color=RED)])
    fig.update_layout(barmode="group"); fig.update_yaxes(title="Test records"); fig.update_xaxes(type="category")
    return apply_theme(fig, "Actual vs predicted categories")


def cluster_scatter(plot: pd.DataFrame, xl: str, yl: str, title: str = "Cluster assignments") -> go.Figure:
    d = plot if len(plot) <= 20000 else plot.sample(20000, random_state=0)
    order = sorted(d["Cluster"].unique(), key=lambda v: (v == "Noise", v))
    cmap = {c: ("#4E4E4E" if c == "Noise" else SERIES[i % len(SERIES)]) for i, c in enumerate(order)}
    fig = px.scatter(d, x="x", y="y", color="Cluster", color_discrete_map=cmap, category_orders={"Cluster": order}, opacity=0.8)
    fig.update_traces(marker=dict(size=6))
    fig.update_xaxes(title=xl); fig.update_yaxes(title=yl)
    return apply_theme(fig, title)


def cluster_distribution(labels) -> go.Figure:
    vc = pd.Series(labels).value_counts().sort_index()
    fig = go.Figure(go.Bar(x=vc.index.astype(str), y=vc.values, marker=dict(color=RED)))
    fig.update_xaxes(type="category"); fig.update_yaxes(title="Records")
    return apply_theme(fig, "Cluster sizes", legend=False)


def elbow_figure(e: pd.DataFrame) -> go.Figure:
    from plotly.subplots import make_subplots

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=e["k"], y=e["Inertia"], mode="lines+markers", name="Inertia", line=dict(color=RED, width=2)), secondary_y=False)
    fig.add_trace(go.Scatter(x=e["k"], y=e["Silhouette"], mode="lines+markers", name="Silhouette", line=dict(color="#A7A7A7", width=2, dash="dot")), secondary_y=True)
    fig.update_xaxes(title="Number of clusters (k)", dtick=1)
    fig.update_yaxes(title="Inertia", secondary_y=False); fig.update_yaxes(title="Silhouette", secondary_y=True, showgrid=False)
    return apply_theme(fig, "Elbow method and silhouette by k")


def anomaly_scatter(plot: pd.DataFrame, xl: str, yl: str) -> go.Figure:
    d = plot if len(plot) <= 20000 else plot.sample(20000, random_state=0)
    fig = px.scatter(d, x="x", y="y", color="Status", color_discrete_map={"Normal": "#6B6B6B", "Potential anomaly": RED},
                     category_orders={"Status": ["Normal", "Potential anomaly"]}, opacity=0.8, hover_data={"Score": ":.3f"})
    fig.update_traces(marker=dict(size=6))
    fig.update_xaxes(title=xl); fig.update_yaxes(title=yl)
    return apply_theme(fig, "Potential anomalies")


def anomaly_score_hist(plot: pd.DataFrame) -> go.Figure:
    fig = px.histogram(plot, x="Score", color="Status", nbins=40, color_discrete_map={"Normal": "#6B6B6B", "Potential anomaly": RED}, barmode="overlay", opacity=0.85)
    fig.update_xaxes(title="Anomaly score (higher = more unusual)"); fig.update_yaxes(title="Records")
    return apply_theme(fig, "Anomaly score distribution")


def metric_bar(table: pd.DataFrame, metric: str, best_id: str | None) -> go.Figure:
    colors = [RED if i == best_id else "#6B6B6B" for i in table["ID"]]
    labels = table["ID"] + " · " + table["Algorithm"]
    fig = go.Figure(go.Bar(x=labels, y=table[metric], marker=dict(color=colors), text=table[metric].map(lambda v: "n/a" if pd.isna(v) else f"{v:.3f}"), textposition="outside",
                           textfont=dict(family="IBM Plex Mono", color=TEXT)))
    fig.update_xaxes(type="category")
    return apply_theme(fig, metric, height=320, legend=False)
