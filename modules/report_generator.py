"""PDF report (ReportLab) and Excel export helpers. Sections are only emitted for analyses that were actually performed."""
from __future__ import annotations

import io
import re
from datetime import datetime
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import (HRFlowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

from modules import correlation as co  # noqa: E402
from modules import data_cleaner as dc  # noqa: E402
from modules import data_profiler as dp  # noqa: E402
from modules import model_evaluator as ev  # noqa: E402

OWNER = "ALANKAR JANAWALEKAR"
RED, INK, GREY, LIGHT = colors.HexColor("#E50D25"), colors.HexColor("#202020"), colors.HexColor("#6B6B6B"), colors.HexColor("#F2F2F2")
M_RED, M_GREY = "#E50D25", "#8A8A8A"
CONTENT_W = A4[0] - 36 * mm

S = {
    "title": ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=26, leading=30, textColor=INK),
    "sub": ParagraphStyle("s", fontName="Helvetica", fontSize=10.5, leading=15, textColor=GREY),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=13.5, leading=17, textColor=INK, spaceBefore=14, spaceAfter=4),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.5, leading=14, textColor=INK, spaceBefore=8, spaceAfter=3),
    "body": ParagraphStyle("b", fontName="Helvetica", fontSize=9.2, leading=13.2, textColor=colors.HexColor("#2B2B2B")),
    "bullet": ParagraphStyle("bl", fontName="Helvetica", fontSize=9.2, leading=13, leftIndent=11, bulletIndent=1, textColor=colors.HexColor("#2B2B2B")),
    "cell": ParagraphStyle("c", fontName="Helvetica", fontSize=7.6, leading=9.6, textColor=colors.HexColor("#2B2B2B")),
    "cellh": ParagraphStyle("ch", fontName="Helvetica-Bold", fontSize=7.6, leading=9.6, textColor=colors.white),
    "mono": ParagraphStyle("m", fontName="Courier", fontSize=8.4, leading=11.5, textColor=colors.HexColor("#2B2B2B")),
    "small": ParagraphStyle("sm", fontName="Helvetica-Oblique", fontSize=8, leading=11, textColor=GREY),
}


def _p(text, style="body"):
    return Paragraph(escape(str(text).replace("²", "2")), S[style])


def _fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}" if abs(v) < 1e6 else f"{v:,.0f}"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    return str(v)


def _table(df: pd.DataFrame, widths=None, max_rows=40) -> list:
    d = df.head(max_rows)
    rows = [[Paragraph(escape(str(c).replace("²", "2")), S["cellh"]) for c in d.columns]]
    rows += [[Paragraph(escape(_fmt(v).replace("²", "2")), S["cell"]) for v in r] for r in d.itertuples(index=False)]
    if widths is None:
        widths = [CONTENT_W / len(d.columns)] * len(d.columns)
    else:
        total = sum(widths)
        widths = [w / total * CONTENT_W for w in widths]
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INK), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]), ("LINEBELOW", (0, 0), (-1, 0), 1.2, RED),
        ("GRID", (0, 1), (-1, -1), 0.25, colors.HexColor("#D0D0D0")),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    out = [t]
    if len(df) > max_rows:
        out.append(_p(f"Showing the first {max_rows} of {len(df)} rows.", "small"))
    return out


def _img(fig, width=CONTENT_W):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    w, h = fig.get_size_inches()
    ratio = h / w
    im = Image(buf, width=width, height=width * ratio)
    return im


def _style_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7.5, colors="#444")
    ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8); ax.title.set_size(9)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.6); ax.set_axisbelow(True)


# ------------------------------------------------------------------ charts
def _chart_missing(df):
    miss = (df.isna().mean() * 100)
    miss = miss[miss > 0].sort_values().tail(12)
    if miss.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, max(1.6, 0.32 * len(miss) + 0.8)))
    ax.barh(miss.index, miss.values, color=M_RED)
    ax.set_xlabel("Missing (%)"); ax.set_title("Missing values by column"); _style_ax(ax)
    return _img(fig)


def _chart_distributions(df):
    nums = [c for c in dp.numeric_cols(df) if dp.numeric_values(df[c]).nunique() > 1][:4]
    cats = [c for c in dp.categorical_cols(df) if 1 < dp.safe_nunique(df[c]) <= 30][:2]
    out = []
    if nums:
        n = len(nums)
        fig, axes = plt.subplots(int(np.ceil(n / 2)), 2, figsize=(7, 2.4 * int(np.ceil(n / 2))), squeeze=False)
        for ax, c in zip(axes.ravel(), nums):
            ax.hist(dp.numeric_values(df[c]), bins=25, color=M_RED, edgecolor="white", linewidth=0.4)
            ax.set_title(c); _style_ax(ax)
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        fig.tight_layout()
        out.append(_img(fig))
    if cats:
        fig, axes = plt.subplots(1, len(cats), figsize=(7, 2.6), squeeze=False)
        for ax, c in zip(axes.ravel(), cats):
            vc = df[c].dropna().astype(str).value_counts().head(8).iloc[::-1]
            ax.barh(vc.index.str.slice(0, 18), vc.values, color=M_GREY); ax.barh(vc.index[-1:].str.slice(0, 18), vc.values[-1:], color=M_RED)
            ax.set_title(c); _style_ax(ax)
        fig.tight_layout()
        out.append(_img(fig))
    return out


def _chart_corr(corr):
    cmap = LinearSegmentedColormap.from_list("dl", ["#BDBDBD", "#FFFFFF", M_RED])
    n = len(corr)
    fig, ax = plt.subplots(figsize=(6.2, 0.45 * n + 2))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(corr.columns, fontsize=7)
    if n <= 10:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="#222")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=7)
    ax.set_title("Pearson correlation matrix", fontsize=9)
    return _img(fig, CONTENT_W * 0.82)


def _chart_regression(r):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.9))
    a.scatter(r["y_true"], r["y_pred"], s=9, color=M_RED, alpha=0.7)
    lo, hi = min(np.min(r["y_true"]), np.min(r["y_pred"])), max(np.max(r["y_true"]), np.max(r["y_pred"]))
    a.plot([lo, hi], [lo, hi], "--", color="#555", linewidth=1); a.set_xlabel("Actual"); a.set_ylabel("Predicted"); a.set_title("Actual vs predicted"); _style_ax(a)
    b.scatter(r["y_pred"], r["y_true"] - r["y_pred"], s=9, color=M_RED, alpha=0.7); b.axhline(0, color="#555", linestyle="--", linewidth=1)
    b.set_xlabel("Predicted"); b.set_ylabel("Residual"); b.set_title("Residuals"); _style_ax(b)
    fig.tight_layout()
    return _img(fig)


def _chart_confusion(r):
    cm = r["confusion"]
    cmap = LinearSegmentedColormap.from_list("dl2", ["#FFFFFF", M_RED])
    n = len(r["labels"])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap=cmap)
    ax.set_xticks(range(n)); ax.set_xticklabels(r["labels"], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(r["labels"], fontsize=7)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8, color="#fff" if cm[i, j] > cm.max() / 2 else "#222")
    ax.set_xlabel("Predicted", fontsize=8); ax.set_ylabel("Actual", fontsize=8); ax.set_title("Confusion matrix", fontsize=9)
    return _img(fig, CONTENT_W * 0.55)


def _chart_scatter(plot, xl, yl, group, title):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    palette = [M_RED, "#555555", "#9A9A9A", "#F26B7A", "#2B2B2B", "#C9C9C9", "#9E0A1A", "#777777"]
    for i, g in enumerate(sorted(plot[group].unique())):
        d = plot[plot[group] == g]
        col = "#CFCFCF" if g in ("Noise", "Normal") else (M_RED if g == "Potential anomaly" else palette[i % len(palette)])
        ax.scatter(d["x"], d["y"], s=10, color=col, alpha=0.8, label=str(g))
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title); ax.legend(fontsize=7, frameon=False); _style_ax(ax)
    return _img(fig, CONTENT_W * 0.85)


def _chart_metric_bars(table, metrics):
    fig, axes = plt.subplots(1, len(metrics), figsize=(7, 2.6), squeeze=False)
    labels = table["ID"].tolist()
    for ax, k in zip(axes.ravel(), metrics):
        vals = table[k].astype(float)
        ax.bar(labels, vals, color=M_GREY)
        if ev.HIGHER_IS_BETTER.get(k):
            ax.bar([labels[int(np.nanargmax(vals))]], [np.nanmax(vals)], color=M_RED)
        elif k in ev.HIGHER_IS_BETTER:
            ax.bar([labels[int(np.nanargmin(vals))]], [np.nanmin(vals)], color=M_RED)
        ax.set_title(k); _style_ax(ax)
    fig.tight_layout()
    return _img(fig)


# ------------------------------------------------------------------ pdf
class _Doc(SimpleDocTemplate):
    pass


def _page(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(RED); canvas.setLineWidth(2); canvas.line(18 * mm, h - 12 * mm, w - 18 * mm, h - 12 * mm)
    canvas.setFont("Helvetica-Bold", 7.5); canvas.setFillColor(INK); canvas.drawString(18 * mm, h - 9.5 * mm, "DATALENS")
    canvas.setFont("Helvetica", 7.5); canvas.setFillColor(GREY); canvas.drawRightString(w - 18 * mm, h - 9.5 * mm, "Analysis Report")
    canvas.setStrokeColor(colors.HexColor("#CFCFCF")); canvas.setLineWidth(0.5); canvas.line(18 * mm, 14 * mm, w - 18 * mm, 14 * mm)
    canvas.drawString(18 * mm, 9.5 * mm, f"© {datetime.now().year} {OWNER}. All rights reserved.")
    canvas.drawRightString(w - 18 * mm, 9.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(ctx: dict) -> bytes:
    """ctx: filename, original, working, history, models, ml_results, cluster_df, anomaly_df."""
    df, orig = ctx["working"], ctx["original"]
    models, results, history = ctx.get("models", []), ctx.get("ml_results", {}), ctx.get("history", [])
    m = dp.overview_metrics(df)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=20 * mm, bottomMargin=20 * mm,
                            title="DataLens Analysis Report", author=OWNER)
    el: list = []
    n = [0]
    omitted: list[str] = []

    def h1(text):
        n[0] += 1
        el.append(Paragraph(f"{n[0]}. {escape(text)}", S["h1"]))
        el.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#D0D0D0"), spaceAfter=5))

    def bullets(items):
        for t in items:
            el.append(Paragraph(escape(t.replace("²", "2")), S["bullet"], bulletText="•"))

    el += [Spacer(1, 18 * mm), Paragraph("DataLens", ParagraphStyle("brand", fontName="Helvetica-Bold", fontSize=11, textColor=RED, spaceAfter=6)),
           Paragraph("Data Analysis Report", S["title"]), Spacer(1, 4),
           HRFlowable(width="28%", thickness=3, color=RED, hAlign="LEFT", spaceAfter=8),
           _p(f"Dataset: {ctx['filename']}", "sub"), _p(f"Generated on {datetime.now():%d %B %Y, %H:%M}", "sub"), Spacer(1, 6)]

    # 1 dataset information
    h1("Dataset information")
    info = pd.DataFrame([["File name", ctx["filename"]], ["Rows × columns (analysed)", f"{m['rows']:,} × {m['columns']}"],
                         ["Rows × columns (original upload)", f"{len(orig):,} × {orig.shape[1]}"], ["Data completeness", f"{m['completeness']:.2f}%"],
                         ["Memory footprint", f"{df.memory_usage(deep=True).sum() / 1024:,.0f} KB"]], columns=["Property", "Value"])
    el += _table(info, [2, 3])

    # 2 dimensions & types
    h1("Dimensions and data types")
    el.append(_p(f"The analysed dataset contains {m['rows']:,} records and {m['columns']} columns: {m['numeric']} numerical, "
                 f"{m['categorical']} categorical and {m['datetime']} datetime."))
    el.append(Spacer(1, 4))
    el += _table(dp.column_profile(df)[["Column", "Kind", "Dtype", "Unique", "Missing", "Missing %"]], [3, 1.4, 1.4, 1, 1, 1], 60)

    # 3 missing
    h1("Missing-value analysis")
    if m["missing"] == 0:
        el.append(_p("No missing values were found in the analysed dataset."))
    else:
        el.append(_p(f"{m['missing']:,} cells are missing ({100 - m['completeness']:.2f}% of all cells)."))
        ch = _chart_missing(df)
        if ch:
            el.append(ch)

    # 4 duplicates
    h1("Duplicate analysis")
    el.append(_p(f"{m['duplicates']:,} duplicate record(s) found" + (f" ({100 * m['duplicates'] / max(m['rows'], 1):.2f}% of rows)." if m["duplicates"] else ".")))

    # 5 stats
    h1("Statistical summaries")
    ns = dp.numeric_stats(df)
    if not ns.empty:
        el.append(Paragraph("Numerical columns", S["h2"]))
        el += _table(ns[["Column", "Mean", "Median", "Mode", "Std Dev", "Min", "Q1", "Q3", "Max"]], [2.4, 1, 1, 1, 1, 1, 1, 1, 1], 25)
    cs = dp.categorical_stats(df)
    if not cs.empty:
        el.append(Paragraph("Categorical columns", S["h2"]))
        el += _table(cs, [2.4, 1, 1, 2, 1, 1], 25)
    if ns.empty and cs.empty:
        el.append(_p("No summary statistics are available."))

    # 6 cleaning
    if history:
        h1("Data-cleaning operations")
        bullets([f"{i}. {d}" for i, d in enumerate(history, 1)])
        el.append(Spacer(1, 4))
        el += _table(dc.compare(orig, df), [2, 1, 1, 1])
    else:
        omitted.append("Data cleaning (no operations were applied)")

    # 7 EDA charts
    imgs = _chart_distributions(df)
    if imgs:
        h1("Exploratory visualisations")
        el.append(_p("Automatically generated distributions of the leading numerical columns and most frequent categories."))
        el += imgs

    # 8 correlation
    nums = dp.numeric_cols(df)
    corr = co.corr_matrix(df, nums[:12]) if len(nums) >= 2 else pd.DataFrame()
    if len(corr) >= 2:
        h1("Correlation analysis")
        el.append(_chart_corr(corr))
        pairs = co.top_pairs(corr, 0.5, 8)
        if not pairs.empty:
            el += _table(pairs, [2, 2, 1, 1.2, 1.2])
        el.append(_p("Correlation measures association only and does not establish causation.", "small"))
    else:
        omitted.append("Correlation analysis (fewer than two numerical columns)")

    # ML
    comp_models = [x for x in models if x["task"] in ev.TASK_METRICS]
    if models:
        h1("Machine learning configuration")
        el.append(_p("Supervised models use Scikit-learn pipelines: median imputation and standardisation for numerical features, most-frequent imputation and one-hot encoding for "
                     "categorical features. All preprocessing is fitted on the training split only, so no information from the test split leaks into training. "
                     "Unsupervised models median-impute and standardise the selected numerical features."))
        cfg = pd.DataFrame([{"ID": x["id"], "Task": x["task"], "Algorithm": x["algorithm"], "Target": x.get("target") or "–", "Features": len(x["features"]),
                             "Split": f"{int(round(x['test_size'] * 100))}%" if x.get("test_size") else "–", "Seed": x["random_state"],
                             "Settings": ", ".join(f"{k}={v}" for k, v in x["params"].items()) or "defaults"} for x in models])
        el += _table(cfg, [0.6, 1.3, 2, 1.2, 0.8, 0.7, 0.6, 2.4])
        h1("Algorithms tested")
        bullets([f"{t}: " + ", ".join(sorted({x['algorithm'] for x in models if x['task'] == t})) for t in dict.fromkeys(x["task"] for x in models)])

        h1("Evaluation metrics")
        for task in [t for t in ev.TASK_METRICS if any(x["task"] == t for x in models)]:
            el.append(Paragraph(task, S["h2"]))
            tbl = ev.comparison_table(models, task)
            keep = ["ID", "Algorithm"] + (["Target"] if task != "Clustering" else []) + ev.TASK_METRICS[task]
            el += _table(tbl[keep])
            r = results.get(task)
            if r is not None:
                el.append(Spacer(1, 4))
                if task == "Regression":
                    el.append(KeepTogether([_p(f"Latest regression model: {r['algorithm']} (target: {r['target']}). {ev.interpret_r2(r['metrics']['R²'])}", "small"), _chart_regression(r)]))
                elif task == "Classification":
                    el.append(KeepTogether([_p(f"Latest classification model: {r['algorithm']} (target: {r['target']}).", "small"), _chart_confusion(r)]))
                else:
                    el.append(KeepTogether([_p(f"Latest clustering: {r['algorithm']}.", "small"),
                                            _chart_scatter(r["plot"], r["xlabel"], r["ylabel"], "Cluster", "Cluster assignments")]))
        a = results.get("Anomaly Detection")
        if a is not None:
            el.append(Paragraph("Anomaly detection", S["h2"]))
            el.append(_p(f"Isolation Forest flagged {a['metrics']['Potential anomalies']} of {a['metrics']['Records']:,} records as potential anomalies "
                         f"(contamination {a['params']['contamination']:.0%}). These are statistical outliers for review, not confirmed errors."))
            el.append(_chart_scatter(a["plot"], a["xlabel"], a["ylabel"], "Status", "Potential anomalies"))

        # model comparison
        groups = []
        for t in [t for t in ev.TASK_METRICS if t != "Clustering"]:
            for tg in sorted({x["target"] for x in comp_models if x["task"] == t}):
                tb = ev.comparison_table(comp_models, t, tg)
                if len(tb) >= 2:
                    groups.append((t, tg, tb))
        ct = ev.comparison_table(comp_models, "Clustering")
        if len(ct) >= 2:
            groups.append(("Clustering", None, ct))
        if groups:
            h1("Model comparison")
            for t, tg, tb in groups:
                primary = {"Regression": "R²", "Classification": "F1-score", "Clustering": "Silhouette"}[t]
                el.append(Paragraph(f"{t}" + (f" · target: {tg}" if tg else ""), S["h2"]))
                el.append(_p(ev.explain_comparison(tb, primary, t)))
                mets = [k for k in ev.TASK_METRICS[t] if k in ev.HIGHER_IS_BETTER][:4]
                el.append(_chart_metric_bars(tb, mets))
    else:
        omitted.append("Machine learning (no models were trained)")

    # observations
    h1("Important observations")
    obs = [i["text"] for i in dp.quick_insights(df)[:6]] + [i["text"] for i in co.eda_insights(df) if "correlation" in i["text"]][:3]
    for t in dict.fromkeys(x["task"] for x in comp_models):
        tb = ev.comparison_table(comp_models, t)
        primary = {"Regression": "R²", "Classification": "F1-score", "Clustering": "Silhouette"}[t]
        b = ev.best_model(tb, primary)
        if b is not None and pd.notna(b[primary]):
            obs.append(f"Best {t.lower()} model by {primary}: {b['Algorithm']} ({b['ID']}) with {b[primary]:.4f}.")
    bullets(list(dict.fromkeys(obs)))

    # limitations
    h1("Limitations and conclusion")
    bullets(["Results depend on the quality, size and representativeness of the uploaded dataset.",
             "Correlation does not imply causation; associations may be driven by unobserved factors.",
             "Models are evaluated on a single hold-out split; scores can vary with the random seed and split size.",
             "Clustering is unsupervised: cluster structure reflects the chosen features and scaling, not ground truth.",
             "Anomaly flags are statistical suggestions and must be reviewed before being treated as errors."])
    el.append(Spacer(1, 4))
    concl = (f"The dataset '{ctx['filename']}' has {m['rows']:,} records and {m['columns']} columns with {m['completeness']:.1f}% completeness"
             + (f", after {len(history)} cleaning step(s)" if history else "")
             + (f". {len(models)} model run(s) were evaluated." if models else "; no machine learning models were trained."))
    el.append(_p(concl))
    if omitted:
        el.append(Spacer(1, 6))
        el.append(_p("Sections not included because the analysis was not performed: " + "; ".join(omitted) + ".", "small"))

    doc.build(el, onFirstPage=_page, onLaterPages=_page)
    return buf.getvalue()


# ------------------------------------------------------------------ excel
_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def to_excel_bytes(df: pd.DataFrame, sheet: str = "Cleaned data") -> bytes:
    def write(frame):
        b = io.BytesIO()
        with pd.ExcelWriter(b, engine="openpyxl") as w:
            frame.to_excel(w, index=False, sheet_name=sheet[:31])
        return b.getvalue()

    try:
        return write(df)
    except Exception:  # illegal control characters in strings are the usual cause
        safe = df.copy()
        for c in safe.columns:
            if not pd.api.types.is_numeric_dtype(safe[c]) and not pd.api.types.is_datetime64_any_dtype(safe[c]):
                safe[c] = safe[c].map(lambda v: _ILLEGAL.sub("", v) if isinstance(v, str) else v)
        return write(safe)


def models_to_frame(models: list[dict]) -> pd.DataFrame:
    frames = []
    for t in ev.TASK_METRICS:
        tb = ev.comparison_table(models, t)
        if not tb.empty:
            frames.append(tb.assign(Task=t))
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out[["Task"] + [c for c in out.columns if c != "Task"]]
