"""Dataset profiling: types, missing values, statistics and auto-generated insights."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype


def kind_of(s: pd.Series) -> str:
    if is_bool_dtype(s):
        return "Categorical"
    if is_numeric_dtype(s):
        return "Numeric"
    if is_datetime64_any_dtype(s):
        return "Datetime"
    return "Categorical"


def numeric_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if kind_of(df[c]) == "Numeric"]


def categorical_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if kind_of(df[c]) == "Categorical"]


def datetime_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if kind_of(df[c]) == "Datetime"]


def safe_nunique(s: pd.Series) -> int:
    try:
        return int(s.nunique(dropna=True))
    except TypeError:
        return int(s.astype(str).nunique())


def numeric_values(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan).dropna()


def datetime_candidates(df: pd.DataFrame, min_ratio: float = 0.9) -> list[str]:
    """Text columns whose values (mostly) parse as dates."""
    out = []
    for c in categorical_cols(df):
        s = df[c].dropna()
        if s.empty or safe_nunique(s) < 3:
            continue
        sample = s.astype(str).head(200)
        try:
            parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        except (ValueError, TypeError):
            continue
        if parsed.notna().mean() >= min_ratio and not sample.str.fullmatch(r"-?\d+(\.\d+)?").all():
            out.append(c)
    return out


def iqr_bounds(s: pd.Series, k: float = 1.5) -> tuple[float, float]:
    v = numeric_values(s)
    if v.empty:
        return (np.nan, np.nan)
    q1, q3 = v.quantile(0.25), v.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def outlier_mask(s: pd.Series, k: float = 1.5) -> pd.Series:
    lo, hi = iqr_bounds(s, k)
    v = pd.to_numeric(s, errors="coerce")
    if np.isnan(lo):
        return pd.Series(False, index=s.index)
    return (v < lo) | (v > hi)


def overview_metrics(df: pd.DataFrame) -> dict:
    cells = df.shape[0] * df.shape[1]
    missing = int(df.isna().sum().sum())
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "numeric": len(numeric_cols(df)),
        "categorical": len(categorical_cols(df)),
        "datetime": len(datetime_cols(df)),
        "missing": missing,
        "duplicates": int(df.duplicated().sum()),
        "completeness": 100.0 * (1 - missing / cells) if cells else 100.0,
    }


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    n = max(len(df), 1)
    rows = []
    for c in df.columns:
        s = df[c]
        miss = int(s.isna().sum())
        rows.append({
            "Column": c, "Kind": kind_of(s), "Dtype": str(s.dtype),
            "Unique": safe_nunique(s), "Missing": miss, "Missing %": round(100 * miss / n, 2),
        })
    return pd.DataFrame(rows)


def numeric_stats(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    rows = []
    for c in cols if cols is not None else numeric_cols(df):
        v = numeric_values(df[c])
        if v.empty:
            continue
        mode = v.mode()
        q1, q3 = v.quantile(0.25), v.quantile(0.75)
        rows.append({
            "Column": c, "Count": len(v), "Mean": v.mean(), "Median": v.median(),
            "Mode": mode.iloc[0] if len(mode) else np.nan, "Std Dev": v.std(),
            "Min": v.min(), "Q1": q1, "Q3": q3, "Max": v.max(), "IQR": q3 - q1, "Skew": v.skew(),
        })
    return pd.DataFrame(rows)


def categorical_stats(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    rows = []
    for c in cols if cols is not None else categorical_cols(df):
        s = df[c].dropna()
        if s.empty:
            continue
        vc = s.astype(str).value_counts()
        rows.append({
            "Column": c, "Count": len(s), "Unique": int(len(vc)), "Mode": vc.index[0],
            "Mode Freq": int(vc.iloc[0]), "Mode %": round(100 * vc.iloc[0] / len(s), 2),
        })
    return pd.DataFrame(rows)


def column_detail(df: pd.DataFrame, col: str) -> dict:
    s = df[col]
    kind = kind_of(s)
    detail = {
        "kind": kind, "dtype": str(s.dtype), "unique": safe_nunique(s),
        "missing": int(s.isna().sum()), "missing_pct": 100 * float(s.isna().mean()) if len(s) else 0.0,
        "top_values": s.astype(str).where(s.notna()).value_counts().head(10).rename_axis("Value").reset_index(name="Count"),
    }
    if kind == "Numeric":
        detail["stats"] = numeric_stats(df, [col])
    elif kind == "Categorical":
        detail["stats"] = categorical_stats(df, [col])
    else:
        detail["stats"] = pd.DataFrame([{"Earliest": s.min(), "Latest": s.max(), "Span (days)": (s.max() - s.min()).days if s.notna().any() else 0}])
    return detail


def potential_targets(df: pd.DataFrame) -> dict[str, list[str]]:
    reg, clf = [], []
    for c in df.columns:
        s = df[c].dropna()
        n_u = safe_nunique(s)
        kind = kind_of(df[c])
        if kind == "Numeric" and n_u > 10:
            reg.append(c)
        if 2 <= n_u <= 10 and kind in ("Categorical", "Numeric") and len(s) >= 20:
            clf.append(c)
    return {"regression": reg, "classification": clf}


def quick_insights(df: pd.DataFrame) -> list[dict]:
    """Observations computed from the actual dataset. Each item: {level, text}."""
    out: list[dict] = []
    n = len(df)
    miss = (df.isna().sum() / max(n, 1) * 100)
    miss = miss[miss > 0].sort_values(ascending=False)
    if len(miss):
        top = ", ".join(f"{c} ({p:.1f}%)" for c, p in miss.head(3).items())
        out.append({"level": "warn", "text": f"{len(miss)} column(s) contain missing values. Highest: {top}."})
    else:
        out.append({"level": "ok", "text": "No missing values detected."})
    dups = int(df.duplicated().sum())
    if dups:
        out.append({"level": "warn", "text": f"{dups} duplicate record(s) found ({100 * dups / n:.1f}% of rows)."})
    else:
        out.append({"level": "ok", "text": "No duplicate records found."})
    hi_card = [c for c in categorical_cols(df) if n and safe_nunique(df[c]) > 50 and safe_nunique(df[c]) / n > 0.5]
    if hi_card:
        out.append({"level": "info", "text": f"High-cardinality text column(s), likely identifiers: {', '.join(hi_card[:4])}. Exclude them from ML features."})
    empty = [c for c in df.columns if df[c].isna().all()]
    if empty:
        out.append({"level": "critical", "text": f"Entirely empty column(s): {', '.join(empty[:4])}."})
    const = [c for c in df.columns if c not in empty and safe_nunique(df[c]) <= 1]
    if const:
        out.append({"level": "info", "text": f"Constant column(s) with no variation: {', '.join(const[:4])}."})
    nums = numeric_cols(df)
    if nums:
        out.append({"level": "info", "text": f"{len(nums)} numerical column(s) available for correlation and regression analysis."})
        heavy = []
        for c in nums:
            m = outlier_mask(df[c])
            if m.sum() and m.sum() / n >= 0.03:
                heavy.append(f"{c} ({int(m.sum())})")
        if heavy:
            out.append({"level": "warn", "text": f"Many IQR outliers in: {', '.join(heavy[:4])}."})
    else:
        out.append({"level": "info", "text": "No numerical columns detected; numeric analyses and regression are unavailable."})
    cands = datetime_candidates(df)
    if cands:
        out.append({"level": "info", "text": f"Text column(s) that look like dates: {', '.join(cands[:3])}. Convert them in Data Cleaning for time-series charts."})
    t = potential_targets(df)
    if t["classification"]:
        out.append({"level": "info", "text": f"Candidate classification targets: {', '.join(t['classification'][:5])}."})
    if t["regression"]:
        out.append({"level": "info", "text": f"Candidate regression targets: {', '.join(t['regression'][:5])}."})
    return out
