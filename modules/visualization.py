"""Plotly chart factories and the DataLens chart theme."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from modules import data_profiler as dp

RED, PANEL, GRID, BORDER = "#E50D25", "#292929", "#3A3A3A", "#4E4E4E"
TEXT, TEXT2, MUTED = "#FFFFFF", "#D3D3D3", "#A7A7A7"
SERIES = ["#E50D25", "#A7A7A7", "#D3D3D3", "#6B6B6B", "#F26B7A", "#8F8F8F", "#9E0A1A", "#C9C9C9", "#FF9AA6", "#4E4E4E"]
FONT_BODY = "Inter, Segoe UI, Arial, sans-serif"
FONT_HEAD = "Montserrat, Inter, Arial, sans-serif"
FONT_MONO = "IBM Plex Mono, ui-monospace, Consolas, monospace"
DIVERGING = [[0, "#D3D3D3"], [0.5, "#292929"], [1, RED]]
SEQUENTIAL = [[0, "#292929"], [1, RED]]
MAX_POINTS = 20_000


def apply_theme(fig: go.Figure, title: str | None = None, height: int = 360, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=PANEL, plot_bgcolor=PANEL, height=height, colorway=SERIES,
        font=dict(family=FONT_BODY, color=TEXT2, size=12),
        title=dict(text=title, font=dict(family=FONT_HEAD, size=14, color=TEXT), x=0.01, xanchor="left") if title else None,
        margin=dict(l=52, r=18, t=54 if title else 22, b=46),
        showlegend=legend, legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        hoverlabel=dict(bgcolor="#181818", bordercolor=RED, font=dict(family=FONT_MONO, color=TEXT, size=12)),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=BORDER, linecolor=BORDER, title_font=dict(size=12, color=MUTED), tickfont=dict(family=FONT_MONO, size=11))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=BORDER, linecolor=BORDER, title_font=dict(size=12, color=MUTED), tickfont=dict(family=FONT_MONO, size=11))
    return fig


def _sample(df: pd.DataFrame, n: int = MAX_POINTS) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=0)


def histogram(df, col, bins=30):
    v = dp.numeric_values(df[col])
    fig = go.Figure(go.Histogram(x=v, nbinsx=bins, marker=dict(color=RED, line=dict(color=PANEL, width=1)), hovertemplate="%{x}: %{y}<extra></extra>"))
    fig.update_layout(bargap=0.04)
    fig.update_xaxes(title=col); fig.update_yaxes(title="Count")
    return apply_theme(fig, f"Distribution of {col}", legend=False)


def box_plot(df, col, k=1.5):
    v = dp.numeric_values(df[col])
    fig = go.Figure(go.Box(x=v, name=col, boxpoints="outliers", marker=dict(color=RED, size=4), line=dict(color=TEXT2), fillcolor="#3A3A3A", whiskerwidth=0.6))
    fig.update_xaxes(title=col)
    return apply_theme(fig, f"Box plot: {col}", height=260, legend=False)


def density_plot(df, col):
    from scipy.stats import gaussian_kde

    v = dp.numeric_values(df[col])
    fig = go.Figure()
    if len(v) > 2 and v.nunique() > 1:
        xs = np.linspace(v.min(), v.max(), 200)
        ys = gaussian_kde(v)(xs)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="tozeroy", line=dict(color=RED, width=2), fillcolor="rgba(229,13,37,0.18)", hovertemplate="%{x:.3g}: %{y:.4g}<extra></extra>"))
    fig.update_xaxes(title=col); fig.update_yaxes(title="Density")
    return apply_theme(fig, f"Density: {col}", legend=False)


def frequency_bar(df, col, top=15):
    vc = df[col].dropna().astype(str).value_counts().head(top).iloc[::-1]
    colors = [RED if i == len(vc) - 1 else "#6B6B6B" for i in range(len(vc))]
    fig = go.Figure(go.Bar(x=vc.values, y=vc.index, orientation="h", marker=dict(color=colors), hovertemplate="%{y}: %{x}<extra></extra>"))
    fig.update_xaxes(title="Count")
    return apply_theme(fig, f"Top categories: {col}", height=max(260, 26 * len(vc) + 90), legend=False)


def scatter_with_fit(df, x, y, color=None):
    d = _sample(df[[c for c in {x, y, color} if c]].dropna())
    fig = px.scatter(d, x=x, y=y, color=color, opacity=0.75, color_discrete_sequence=SERIES) if color else px.scatter(d, x=x, y=y, opacity=0.75, color_discrete_sequence=[RED])
    fig.update_traces(marker=dict(size=6, line=dict(width=0)))
    xv, yv = pd.to_numeric(d[x], errors="coerce"), pd.to_numeric(d[y], errors="coerce")
    ok = xv.notna() & yv.notna()
    if ok.sum() > 2 and xv[ok].nunique() > 1:
        m, b = np.polyfit(xv[ok], yv[ok], 1)
        xs = np.array([xv[ok].min(), xv[ok].max()])
        fig.add_trace(go.Scatter(x=xs, y=m * xs + b, mode="lines", name="Linear fit", line=dict(color=TEXT, width=1.5, dash="dash")))
    return apply_theme(fig, f"{y} vs {x}")


def violin_plot(df, cat, num, top=12):
    keep = df[cat].astype(str).value_counts().head(top).index
    d = _sample(df[[cat, num]].dropna().assign(**{cat: lambda t: t[cat].astype(str)}))
    d = d[d[cat].isin(keep)]
    fig = px.violin(d, x=cat, y=num, box=True, points=False, color_discrete_sequence=[RED])
    fig.update_traces(fillcolor="rgba(229,13,37,0.25)", line_color=RED, meanline_visible=True)
    return apply_theme(fig, f"{num} by {cat}", legend=False)


def grouped_box(df, cat, num, top=12):
    keep = df[cat].astype(str).value_counts().head(top).index
    d = _sample(df[[cat, num]].dropna().assign(**{cat: lambda t: t[cat].astype(str)}))
    d = d[d[cat].isin(keep)]
    fig = px.box(d, x=cat, y=num, color_discrete_sequence=[RED])
    fig.update_traces(line_color=TEXT2, fillcolor="#3A3A3A", marker=dict(color=RED, size=4))
    return apply_theme(fig, f"{num} by {cat}", legend=False)


def crosstab_heatmap(df, a, b, top=12):
    ka = df[a].astype(str).value_counts().head(top).index
    kb = df[b].astype(str).value_counts().head(top).index
    d = df[[a, b]].dropna().astype(str)
    ct = pd.crosstab(d[a], d[b]).reindex(index=ka, columns=kb).fillna(0)
    fig = go.Figure(go.Heatmap(z=ct.values, x=ct.columns, y=ct.index, colorscale=SEQUENTIAL, text=ct.values.astype(int), texttemplate="%{text}", hovertemplate=f"{a}: %{{y}}<br>{b}: %{{x}}<br>Count: %{{z}}<extra></extra>"))
    return apply_theme(fig, f"{a} × {b} (counts)", legend=False)


def timeseries(df, date_col, value_col=None, agg="mean"):
    d = df[[date_col] + ([value_col] if value_col else [])].dropna().copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce", format="mixed")
    d = d.dropna(subset=[date_col]).sort_values(date_col)
    if value_col:
        d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
        span = (d[date_col].max() - d[date_col].min()).days if len(d) else 0
        rule = "D" if span <= 120 else "W" if span <= 900 else "MS"
        g = d.set_index(date_col)[value_col].resample(rule).agg(agg).dropna()
        ttl = f"{agg.title()} of {value_col} over time"
    else:
        span = (d[date_col].max() - d[date_col].min()).days if len(d) else 0
        rule = "D" if span <= 120 else "W" if span <= 900 else "MS"
        g = d.set_index(date_col).iloc[:, 0:0].assign(n=1)["n"].resample(rule).sum()
        ttl = "Records over time"
    fig = go.Figure(go.Scatter(x=g.index, y=g.values, mode="lines+markers", line=dict(color=RED, width=2), marker=dict(size=4)))
    fig.update_xaxes(title=date_col)
    return apply_theme(fig, ttl, legend=False)


def corr_heatmap(corr: pd.DataFrame, method="Pearson"):
    z = corr.values
    fig = go.Figure(go.Heatmap(
        z=z, x=corr.columns, y=corr.columns, zmin=-1, zmax=1, colorscale=DIVERGING,
        text=np.round(z, 2), texttemplate="%{text}" if len(corr) <= 12 else None, textfont=dict(family=FONT_MONO, size=11),
        colorbar=dict(thickness=10, tickfont=dict(family=FONT_MONO, size=10)),
        hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return apply_theme(fig, f"{method} correlation matrix", height=max(380, 34 * len(corr) + 120), legend=False)


def scatter_matrix(df, cols):
    d = _sample(df[cols].dropna(), 3000)
    fig = px.scatter_matrix(d, dimensions=cols, color_discrete_sequence=[RED], opacity=0.6)
    fig.update_traces(marker=dict(size=3), diagonal_visible=False, showupperhalf=False)
    return apply_theme(fig, "Pairwise relationships", height=max(420, 150 * len(cols)), legend=False)


CHART_TYPES = ["Scatter", "Line", "Bar", "Histogram", "Box", "Violin", "Area"]


def build_custom(df, kind, x, y=None, color=None, title="", agg="mean"):
    cols = [c for c in dict.fromkeys([x, y, color]) if c]
    d = _sample(df[cols].dropna(subset=[c for c in [x, y] if c]))
    kw = dict(color=color, color_discrete_sequence=SERIES if color else [RED])
    if kind == "Scatter":
        fig = px.scatter(d, x=x, y=y, opacity=0.8, **kw)
    elif kind in ("Line", "Area"):
        d = d.sort_values(x)
        fig = (px.line if kind == "Line" else px.area)(d, x=x, y=y, **kw)
    elif kind == "Bar":
        if y:
            g = d.groupby([c for c in [x, color] if c], dropna=True)[y].agg(agg).reset_index()
            fig = px.bar(g, x=x, y=y, barmode="group", **kw)
        else:
            g = d.groupby([c for c in [x, color] if c]).size().reset_index(name="Count")
            fig = px.bar(g, x=x, y="Count", barmode="group", **kw)
    elif kind == "Histogram":
        fig = px.histogram(d, x=x, nbins=30, **kw)
    elif kind == "Box":
        fig = px.box(d, x=x, y=y, **kw)
    elif kind == "Violin":
        fig = px.violin(d, x=x, y=y, box=True, **kw)
    else:
        raise ValueError("Unsupported chart type.")
    return apply_theme(fig, title or None, legend=bool(color))
