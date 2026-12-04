import pandas as pd
import streamlit as st

from components.metric_cards import halt

from components import charts
from components.metric_cards import metric_row, note, page_header, require_dataset, section
from modules import data_cleaner as dc
from modules import data_profiler as dp
from modules import session_manager as sm
from modules import visualization as viz

sm.init()
page_header("Data Cleaning", "Inspect problems, preview the effect of each operation, then apply it. Nothing changes until you press Apply; every step can be undone.", eyebrow="Clean")
if not require_dataset():
    halt()
orig, df = st.session_state.original_df, st.session_state.working_df


def preview_and_apply(after: pd.DataFrame, desc: str, key: str) -> None:
    section("Impact preview")
    st.caption(f"Proposed operation: {desc}")
    st.dataframe(dc.compare(df, after), width="stretch", hide_index=True)
    changed = not after.equals(df)
    if not changed:
        st.info("This operation would not change the dataset.")
    if st.button("Apply operation", key=f"w_apply_{key}", type="primary", disabled=not changed, icon=":material/check:"):
        sm.apply_operation(desc, after)
        st.rerun()


def attempt(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except ValueError as exc:
        st.error(str(exc))
        return None


# ---- status bar
mo, mw = dp.overview_metrics(orig), dp.overview_metrics(df)
metric_row([
    ("Rows", f"{mw['rows']:,}", f"original {mo['rows']:,}"), ("Columns", mw["columns"], f"original {mo['columns']}"),
    ("Missing values", f"{mw['missing']:,}", f"original {mo['missing']:,}", mw["missing"] > 0),
    ("Duplicate rows", f"{mw['duplicates']:,}", f"original {mo['duplicates']:,}", mw["duplicates"] > 0),
    ("Completeness", f"{mw['completeness']:.1f}%", f"original {mo['completeness']:.1f}%"),
    ("Steps applied", len(st.session_state.history)),
])
b1, b2, _ = st.columns([1, 1, 4])
if b1.button("Undo last step", key="w_undo", disabled=not st.session_state.history, width="stretch", icon=":material/undo:"):
    sm.undo(); st.rerun()
if b2.button("Reset to original", key="w_reset", disabled=not st.session_state.history, width="stretch", icon=":material/restart_alt:"):
    sm.reset_to_original(); st.rerun()

t_miss, t_dup, t_out, t_type, t_text, t_hist = st.tabs(["Missing values", "Duplicates", "Outliers", "Data types", "Text & categories", "History"])

# ---- missing values
with t_miss:
    prof = dp.column_profile(df)
    missing = prof[prof["Missing"] > 0]
    if missing.empty:
        st.success("No missing values in the working dataset.")
    else:
        st.dataframe(missing[["Column", "Kind", "Missing", "Missing %"]], width="stretch", hide_index=True,
                     column_config={"Missing %": st.column_config.ProgressColumn("Missing %", min_value=0, max_value=100, format="%.2f%%")})
        op = st.selectbox("Operation", ["Remove rows containing missing values", "Fill numerical values with mean", "Fill numerical values with median",
                                        "Fill categorical values with mode", "Fill with a constant"], key="w_miss_op")
        num_m = missing[missing["Kind"] == "Numeric"]["Column"].tolist()
        cat_m = missing[missing["Kind"] != "Numeric"]["Column"].tolist()
        eligible = {"Remove": missing["Column"].tolist(), "mean": num_m, "median": num_m, "mode": cat_m, "constant": missing["Column"].tolist()}[
            "Remove" if op.startswith("Remove") else "mean" if "mean" in op else "median" if "median" in op else "mode" if "mode" in op else "constant"]
        if not eligible:
            st.info("No columns with missing values match this operation's data type.")
        else:
            cols = st.multiselect("Columns", eligible, default=eligible, key="w_miss_cols")
            const = st.text_input("Constant value", key="w_miss_const") if op == "Fill with a constant" else None
            res = None
            if cols:
                if op.startswith("Remove"):
                    res = attempt(dc.drop_missing, df, cols)
                elif "mean" in op:
                    res = attempt(dc.fill_missing, df, "mean", cols)
                elif "median" in op:
                    res = attempt(dc.fill_missing, df, "median", cols)
                elif "mode" in op:
                    res = attempt(dc.fill_missing, df, "mode", cols)
                elif const:
                    res = attempt(dc.fill_missing, df, "constant", cols, const)
            if res:
                preview_and_apply(res[0], res[1], "miss")

# ---- duplicates
with t_dup:
    n_dup = int(df.duplicated().sum())
    if n_dup == 0:
        st.success("No duplicate records found.")
    else:
        st.warning(f"{n_dup} duplicate row(s) found (rows identical across all columns).")
        with st.expander("Inspect duplicate records"):
            st.dataframe(df[df.duplicated(keep=False)].head(200), width="stretch")
        keep = st.radio("Keep which occurrence?", ["first", "last"], horizontal=True, key="w_dup_keep")
        res = dc.remove_duplicates(df, keep)
        preview_and_apply(res[0], res[1], "dup")

# ---- outliers
with t_out:
    nums = dp.numeric_cols(df)
    if not nums:
        st.info("No numerical columns available for outlier detection.")
    else:
        c1, c2 = st.columns([2, 1])
        col = c1.selectbox("Inspect column", nums, key="w_out_col")
        k = c2.slider("IQR multiplier (k)", 1.0, 3.0, 1.5, 0.5, key="w_out_k")
        lo, hi = dp.iqr_bounds(df[col], k)
        mask = dp.outlier_mask(df[col], k).fillna(False)
        metric_row([("Lower fence", f"{lo:.4g}"), ("Upper fence", f"{hi:.4g}"), ("Outliers", int(mask.sum()), f"{100 * mask.mean():.2f}% of rows", mask.sum() > 0)])
        charts.show(viz.box_plot(df, col, k), "clean_box")
        if mask.any():
            with st.expander(f"Affected records ({int(mask.sum())})"):
                st.dataframe(df[mask].head(200), width="stretch")
            apply_all = st.checkbox("Apply to all numerical columns", key="w_out_all")
            target_cols = nums if apply_all else [col]
            action = st.radio("Action", ["Filter (remove rows)", "Cap to IQR fences"], horizontal=True, key="w_out_action")
            res = dc.filter_outliers(df, target_cols, k) if action.startswith("Filter") else dc.cap_outliers(df, target_cols, k)
            preview_and_apply(res[0], res[1], "out")
        else:
            st.success("No outliers under the current IQR setting.")

# ---- data types
with t_type:
    num_like = [c for c in dp.categorical_cols(df) if dp.numeric_values(df[c].astype(str).str.replace(r"[,$%\s]", "", regex=True)).size >= 0.9 * max(df[c].notna().sum(), 1) and df[c].notna().any()]
    sugg = []
    if num_like:
        sugg.append(f"Look numeric: {', '.join(num_like[:5])}")
    if dp.datetime_candidates(df):
        sugg.append(f"Look like dates: {', '.join(dp.datetime_candidates(df)[:5])}")
    if sugg:
        st.info("Suggestions: " + " · ".join(sugg), icon=":material/lightbulb:")
    cols = st.multiselect("Columns to convert", list(df.columns), key="w_type_cols")
    target = st.radio("Convert to", ["numeric", "categorical", "datetime"], horizontal=True, key="w_type_target")
    dayfirst = st.checkbox("Day first (DD/MM/YYYY)", key="w_type_dayfirst") if target == "datetime" else False
    if cols:
        st.dataframe(pd.DataFrame({"Column": cols, "Current dtype": [str(df[c].dtype) for c in cols]}), hide_index=True, width="stretch")
        res = attempt(dc.convert_dtype, df, cols, target, dayfirst)
        if res:
            preview_and_apply(res[0], res[1], "type")

# ---- text
with t_text:
    txt = dp.categorical_cols(df)
    if not txt:
        st.info("No categorical/text columns available.")
    else:
        insp = st.selectbox("Inspect inconsistent values in", txt, key="w_text_inspect")
        var = dc.category_variants(df, insp)
        if var.empty:
            st.success(f"No case/whitespace variants found in '{insp}'.")
        else:
            st.warning(f"{len(var)} category group(s) in '{insp}' have inconsistent spellings.")
            st.dataframe(var, width="stretch", hide_index=True)
        cols = st.multiselect("Columns to standardise", txt, default=[insp] if not var.empty else [], key="w_text_cols")
        a, b = st.columns(2)
        strip = a.checkbox("Trim and collapse whitespace", value=True, key="w_text_strip")
        case = b.radio("Casing", ["Keep", "lower", "UPPER", "Title"], horizontal=True, key="w_text_case")
        if cols:
            res = attempt(dc.standardise_text, df, cols, strip, None if case == "Keep" else case.lower())
            if res:
                preview_and_apply(res[0], res[1], "text")

# ---- history
with t_hist:
    log = sm.operation_log()
    if not log:
        st.info("No cleaning operations applied yet. The working dataset is identical to the original upload.")
    else:
        for i, d in enumerate(log, 1):
            st.markdown(f"**{i:02d}**  {d}")
        note("Use 'Undo last step' to roll back one operation, or 'Reset to original' to discard all of them.")
