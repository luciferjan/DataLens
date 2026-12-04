import streamlit as st

from components.metric_cards import halt

from components import charts
from components.metric_cards import metric_row, note, page_header, require_dataset, section
from modules import data_profiler as dp
from modules import session_manager as sm
from modules import visualization as viz

sm.init()
page_header("Dataset Explorer", "Detailed profiling: structure, data types, missing values, duplicates and descriptive statistics.", eyebrow="Profile")
if not require_dataset():
    halt()
df = st.session_state.working_df
m = dp.overview_metrics(df)

metric_row([("Shape", f"{m['rows']:,} × {m['columns']}"), ("Numerical", m["numeric"]), ("Categorical", m["categorical"]), ("Datetime", m["datetime"]),
            ("Missing values", f"{m['missing']:,}", f"{100 - m['completeness']:.2f}% of cells", m["missing"] > 0), ("Duplicates", f"{m['duplicates']:,}", None, m["duplicates"] > 0)])

tab_sum, tab_stats, tab_col = st.tabs(["Structure & quality", "Descriptive statistics", "Column analysis"])

with tab_sum:
    prof = dp.column_profile(df)
    st.dataframe(prof, width="stretch", hide_index=True, column_config={
        "Missing %": st.column_config.ProgressColumn("Missing %", min_value=0, max_value=100, format="%.2f%%")})
    c1, c2 = st.columns(2)
    with c1:
        section("Numerical columns")
        st.write(", ".join(dp.numeric_cols(df)) or "None")
    with c2:
        section("Categorical columns")
        st.write(", ".join(dp.categorical_cols(df)) or "None")
    miss = prof[prof["Missing"] > 0].sort_values("Missing %")
    if len(miss):
        import plotly.graph_objects as go

        fig = go.Figure(go.Bar(x=miss["Missing %"], y=miss["Column"], orientation="h", marker=dict(color=viz.RED)))
        fig.update_xaxes(title="Missing (%)")
        section("Missing values by column")
        charts.show(viz.apply_theme(fig, None, height=max(220, 28 * len(miss) + 80), legend=False), "explorer_missing")
    with st.expander(f"Duplicate records ({m['duplicates']})"):
        if m["duplicates"]:
            st.dataframe(df[df.duplicated(keep=False)].sort_values(list(df.columns[:1])), width="stretch")
            note("All rows that share identical values across every column are shown.")
        else:
            st.write("No duplicate records found.")

with tab_stats:
    section("Numerical columns")
    ns = dp.numeric_stats(df)
    if ns.empty:
        st.info("This dataset has no numerical columns.")
    else:
        st.dataframe(ns, width="stretch", hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.4g") for c in ns.columns if c not in ("Column", "Count")})
    section("Categorical columns")
    cs = dp.categorical_stats(df)
    if cs.empty:
        st.info("This dataset has no categorical columns.")
    else:
        st.dataframe(cs, width="stretch", hide_index=True)

with tab_col:
    col = st.selectbox("Select a column", list(df.columns), key="w_explorer_col")
    d = dp.column_detail(df, col)
    metric_row([("Kind", d["kind"]), ("Dtype", d["dtype"]), ("Unique values", f"{d['unique']:,}"), ("Missing", f"{d['missing']:,}", f"{d['missing_pct']:.2f}%", d["missing"] > 0)])
    t1, t2, t3 = st.tabs(["Distribution", "Frequent values", "Statistics"])
    with t1:
        if d["kind"] == "Numeric" and dp.numeric_values(df[col]).size:
            a, b = st.columns(2)
            with a:
                charts.show(viz.histogram(df, col), "explorer_hist")
            with b:
                charts.show(viz.box_plot(df, col), "explorer_box")
        elif d["kind"] == "Categorical" and df[col].notna().any():
            charts.show(viz.frequency_bar(df, col), "explorer_bar")
        elif d["kind"] == "Datetime" and df[col].notna().any():
            charts.show(viz.timeseries(df, col), "explorer_ts")
        else:
            st.info("This column has no values to plot.")
    with t2:
        st.dataframe(d["top_values"], width="stretch", hide_index=True)
    with t3:
        st.dataframe(d["stats"], width="stretch", hide_index=True)
