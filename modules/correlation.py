"""Correlation analysis and automated EDA insights."""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules import data_profiler as dp


def corr_matrix(df: pd.DataFrame, cols: list[str], method: str = "pearson") -> pd.DataFrame:
    x = df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    x = x.loc[:, x.nunique(dropna=True) > 1]
    return x.corr(method=method)


def strength(r: float) -> str:
    a = abs(r)
    if a >= 0.9:
        return "very strong"
    if a >= 0.7:
        return "strong"
    if a >= 0.5:
        return "moderate"
    if a >= 0.3:
        return "weak"
    return "negligible"


def top_pairs(corr: pd.DataFrame, threshold: float = 0.0, limit: int | None = None) -> pd.DataFrame:
    rows = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = corr.at[a, b]
            if pd.notna(r) and abs(r) >= threshold:
                rows.append({"Feature A": a, "Feature B": b, "Correlation": round(float(r), 4),
                             "Strength": strength(r), "Direction": "positive" if r > 0 else "negative"})
    out = pd.DataFrame(rows, columns=["Feature A", "Feature B", "Correlation", "Strength", "Direction"])
    out = out.reindex(out["Correlation"].abs().sort_values(ascending=False).index) if len(out) else out
    return out.head(limit) if limit else out


def highly_correlated_features(corr: pd.DataFrame, threshold: float = 0.8) -> list[str]:
    """Features that could be dropped: for each pair above threshold, the later column."""
    drop: list[str] = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if abs(corr.at[a, b]) >= threshold and b not in drop and a not in drop:
                drop.append(b)
    return drop


def eda_insights(df: pd.DataFrame) -> list[dict]:
    out: list[dict] = []
    n = len(df)
    nums = dp.numeric_cols(df)
    if len(nums) >= 2:
        pairs = top_pairs(corr_matrix(df, nums), threshold=0.5, limit=3)
        for _, p in pairs.iterrows():
            lvl = "warn" if abs(p["Correlation"]) >= 0.9 else "info"
            out.append({"level": lvl, "text": f"{p['Feature A']} and {p['Feature B']} show a {p['Strength']} {p['Direction']} correlation (r = {p['Correlation']:.2f})."})
    for c in df.columns:
        m = int(df[c].isna().sum())
        if m:
            out.append({"level": "warn", "text": f"{c} contains {m} missing observation{'s' if m != 1 else ''} ({100 * m / n:.1f}%)."})
    for c in nums:
        k = int(dp.outlier_mask(df[c]).sum())
        if k and k / n >= 0.02:
            out.append({"level": "warn", "text": f"{c} has a relatively high number of extreme values ({k} records, {100 * k / n:.1f}%, outside the IQR fences)."})
    for c in nums:
        v = dp.numeric_values(df[c])
        if len(v) > 10 and v.nunique() > 5:
            sk = v.skew()
            if abs(sk) > 1:
                out.append({"level": "info", "text": f"{c} is {'right' if sk > 0 else 'left'}-skewed (skewness {sk:.2f})."})
    for c in dp.categorical_cols(df):
        s = df[c].dropna().astype(str)
        if 1 < s.nunique() <= 20 and len(s):
            vc = s.value_counts(normalize=True)
            if vc.iloc[0] >= 0.8:
                out.append({"level": "warn", "text": f"{c} is dominated by '{vc.index[0]}' ({100 * vc.iloc[0]:.1f}% of records)."})
    return out or [{"level": "ok", "text": "No notable statistical issues were detected."}]
