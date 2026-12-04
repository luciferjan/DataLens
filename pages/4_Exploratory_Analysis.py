import pandas as pd
import streamlit as st

from components.metric_cards import halt

from components import charts
from components.metric_cards import insight_list, note, page_header, require_dataset, section
from modules import correlation as co
from modules import data_profiler as dp
from modules import session_manager as sm
from modules import visualization as viz

sm.init()
page_header("Exploratory Analysis", "Automatic chart recommendations, an interactive chart builder, correlation analysis and statistical observations.", eyebrow="Explore")
if not require_dataset():
    halt()
df = st.session_state.working_df
date_like = set(dp.datetime_candidates(df))


def kind(col: str) -> str:
    return "Datetime" if col in date_like else dp.kind_of(df[col])


t_auto, t_build, t_corr, t_ins = st.tabs(["Auto charts", "Chart builder", "Correlation", "Insights"])

with t_auto:
    mode = st.radio("Analyse", ["One column", "Two columns", "Multiple numerical columns"], horizontal=True, key="w_eda_mode")
    nums = dp.numeric_cols(df)
    if mode == "One column":
        col = st.selectbox("Column", list(df.columns), key="w_eda_col")
        k = kind(col)
        if df[col].notna().sum() == 0:
            st.info("This column is empty.")
        elif k == "Numeric":
            note("Recommended for numerical data: histogram, box plot and density plot.")
            a, b = st.columns(2)
            with a:
                charts.show(viz.histogram(df, col), "eda_hist")
            with b:
                charts.show(viz.box_plot(df, col), "eda_box")
            charts.show(viz.density_plot(df, col), "eda_density")
        elif k == "Categorical":
            note("Recommended for categorical data: frequency bar chart of the most common categories.")
            a, b = st.columns([3, 2])
            with a:
                charts.show(viz.frequency_bar(df, col), "eda_freq")
            with b:
                vc = df[col].dropna().astype(str).value_counts()
                st.dataframe(pd.DataFrame({"Category": vc.index, "Count": vc.values, "Share %": (100 * vc.values / vc.sum()).round(2)}).head(25), hide_index=True, width="stretch")
        else:
            note("Recommended for date columns: records over time.")
            charts.show(viz.timeseries(df, col), "eda_ts_single")
    elif mode == "Two columns":
        c1, c2 = st.columns(2)
        x = c1.selectbox("First column", list(df.columns), key="w_eda_x")
        y = c2.selectbox("Second column", [c for c in df.columns if c != x] or list(df.columns), key="w_eda_y")
        kx, ky = kind(x), kind(y)
        if x == y:
            st.info("Select two different columns.")
        elif kx == "Numeric" and ky == "Numeric":
            note("Numerical vs numerical: scatter plot with a linear fit, plus correlation coefficients.")
            charts.show(viz.scatter_with_fit(df, x, y), "eda_scatter")
            pair = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair) > 2 and pair[x].nunique() > 1 and pair[y].nunique() > 1:
                p, s = pair[x].corr(pair[y]), pair[x].corr(pair[y], method="spearman")
                st.markdown(f"Pearson r = `{p:.3f}` ({co.strength(p)}) · Spearman ρ = `{s:.3f}` ({co.strength(s)}) · n = `{len(pair):,}`")
                st.caption("Correlation does not establish causation.")
        elif {kx, ky} == {"Categorical", "Numeric"}:
            cat, num = (x, y) if kx == "Categorical" else (y, x)
            note("Categorical vs numerical: box plot and violin plot of the numerical variable per category.")
            a, b = st.columns(2)
            with a:
                charts.show(viz.grouped_box(df, cat, num), "eda_gbox")
            with b:
                charts.show(viz.violin_plot(df, cat, num), "eda_violin")
        elif kx == ky == "Categorical":
            note("Categorical vs categorical: cross-tabulation heatmap of record counts.")
            charts.show(viz.crosstab_heatmap(df, x, y), "eda_cross")
        elif "Datetime" in (kx, ky) and "Datetime" != (kx if ky != "Datetime" else ky) and {kx, ky} != {"Datetime"}:
            dcol, other = (x, y) if kx == "Datetime" else (y, x)
            note("Date column detected: time-series line chart.")
            if kind(other) == "Numeric":
                charts.show(viz.timeseries(df, dcol, other), "eda_ts_pair")
            else:
                charts.show(viz.timeseries(df, dcol), "eda_ts_count")
        else:
            st.info("Two date columns cannot be charted against each other; pick one date and one other column.")
    else:
        if len(nums) < 2:
            st.info("At least two numerical columns are needed.")
        else:
            sel = st.multiselect("Numerical columns for pairwise plots (max 5)", nums, default=nums[:4], max_selections=5, key="w_eda_multi")
            if len(sel) >= 2:
                charts.show(viz.scatter_matrix(df, sel), "eda_matrix")
            charts.show(viz.corr_heatmap(co.corr_matrix(df, nums[:30])), "eda_multi_heat")

with t_build:
    c1, c2, c3, c4 = st.columns(4)
    kindsel = c1.selectbox("Chart type", viz.CHART_TYPES, key="w_cb_type")
    x = c2.selectbox("X-axis", list(df.columns), key="w_cb_x")
    y_opts = ["(none)"] + nums
    y = c3.selectbox("Y-axis", y_opts, index=0, key="w_cb_y")
    col_opts = ["(none)"] + [c for c in df.columns if c not in (x,) and 1 < dp.safe_nunique(df[c]) <= 20]
    color = c4.selectbox("Colour / group", col_opts, key="w_cb_color")
    d1, d2 = st.columns([3, 1])
    title = d1.text_input("Chart title", key="w_cb_title")
    agg = d2.selectbox("Aggregation (bar)", ["mean", "sum", "median", "count"], key="w_cb_agg")
    needs_y = kindsel in ("Scatter", "Line", "Area")
    yv = None if y == "(none)" else y
    if needs_y and yv is None:
        st.info(f"{kindsel} charts need a numerical Y-axis.")
    elif kindsel in ("Box", "Violin") and yv is None:
        st.info(f"{kindsel} charts need a numerical Y-axis.")
    else:
        try:
            fig = viz.build_custom(df, kindsel, x, yv, None if color == "(none)" else color, title, agg)
            charts.show(fig, "eda_custom")
        except (ValueError, TypeError, KeyError) as exc:
            st.error(f"This combination cannot be charted: {exc}")

with t_corr:
    if len(nums) < 2:
        st.info("Correlation analysis needs at least two numerical columns.")
    else:
        a, b = st.columns([1, 3])
        method = a.radio("Method", ["Pearson", "Spearman"], key="w_corr_method")
        sel = b.multiselect("Columns", nums, default=nums[:25], key="w_corr_cols")
        if len(sel) < 2:
            st.info("Select at least two columns.")
        else:
            corr = co.corr_matrix(df, sel, method.lower())
            charts.show(viz.corr_heatmap(corr, method), "eda_corr")
            thr = st.slider("Strong-correlation threshold (|r|)", 0.5, 0.95, 0.7, 0.05, key="w_corr_thr")
            pairs = co.top_pairs(corr, thr)
            section(f"Pairs with |r| ≥ {thr:.2f}")
            if pairs.empty:
                st.write("No pairs exceed this threshold.")
            else:
                st.dataframe(pairs, hide_index=True, width="stretch")
            drop = co.highly_correlated_features(corr, max(thr, 0.8))
            if drop:
                st.warning(f"Highly correlated features (|r| ≥ {max(thr, 0.8):.2f}) — consider dropping one of each pair before modelling: {', '.join(drop)}.")
            st.info("Correlation measures association, not causation. A strong correlation can arise from a shared driver or coincidence.", icon=":material/info:")

with t_ins:
    insight_list(co.eda_insights(df))
