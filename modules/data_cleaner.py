"""Non-destructive cleaning operations. Every function returns (new_df, description)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import CategoricalDtype

from modules import data_profiler as dp


def _names(cols: list[str], limit: int = 4) -> str:
    return ", ".join(cols[:limit]) + (f" +{len(cols) - limit} more" if len(cols) > limit else "")


def snapshot(df: pd.DataFrame) -> dict:
    m = dp.overview_metrics(df)
    return {"Rows": m["rows"], "Columns": m["columns"], "Missing values": m["missing"],
            "Duplicate rows": m["duplicates"], "Completeness %": round(m["completeness"], 2)}


def compare(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    a, b = snapshot(before), snapshot(after)
    rows = []
    for k in a:
        delta = b[k] - a[k]
        rows.append({"Metric": k, "Before": a[k], "After": b[k], "Change": round(delta, 2) if isinstance(delta, float) else delta})
    return pd.DataFrame(rows)


def drop_missing(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, str]:
    if not cols:
        raise ValueError("Select at least one column.")
    out = df.dropna(subset=cols).reset_index(drop=True)
    return out, f"Removed {len(df) - len(out)} row(s) with missing values in {_names(cols)}"


def fill_missing(df: pd.DataFrame, strategy: str, cols: list[str], constant: str | None = None) -> tuple[pd.DataFrame, str]:
    if not cols:
        raise ValueError("Select at least one column.")
    out = df.copy()
    done: list[str] = []
    for c in cols:
        s = out[c]
        if isinstance(s.dtype, CategoricalDtype):
            s = s.astype(object)
            out[c] = s
        if strategy in ("mean", "median"):
            if dp.kind_of(s) != "Numeric":
                raise ValueError(f"'{c}' is not numeric; {strategy} fill needs numeric columns.")
            val = s.mean() if strategy == "mean" else s.median()
            if pd.isna(val):
                continue
            out[c] = s.fillna(val)
        elif strategy == "mode":
            m = s.mode(dropna=True)
            if m.empty:
                continue
            out[c] = s.fillna(m.iloc[0])
        elif strategy == "constant":
            if constant is None or constant == "":
                raise ValueError("Enter a constant value.")
            if dp.kind_of(s) == "Numeric":
                try:
                    val = float(constant)
                except ValueError as exc:
                    raise ValueError(f"'{c}' is numeric; '{constant}' is not a valid number.") from exc
                out[c] = s.astype(float).fillna(val)
            else:
                out[c] = s.fillna(constant)
        else:
            raise ValueError("Unknown fill strategy.")
        done.append(c)
    label = {"mean": "mean", "median": "median", "mode": "mode", "constant": f"constant '{constant}'"}[strategy]
    return out, f"Filled missing values with {label} in {_names(done or cols)}"


def remove_duplicates(df: pd.DataFrame, keep: str = "first") -> tuple[pd.DataFrame, str]:
    out = df.drop_duplicates(keep=keep).reset_index(drop=True)
    return out, f"Removed {len(df) - len(out)} duplicate row(s) (kept {keep})"


def outlier_columns_mask(df: pd.DataFrame, cols: list[str], k: float = 1.5) -> pd.Series:
    mask = pd.Series(False, index=df.index)
    for c in cols:
        mask |= dp.outlier_mask(df[c], k).fillna(False)
    return mask


def filter_outliers(df: pd.DataFrame, cols: list[str], k: float = 1.5) -> tuple[pd.DataFrame, str]:
    if not cols:
        raise ValueError("Select at least one numeric column.")
    mask = outlier_columns_mask(df, cols, k)
    return df.loc[~mask].reset_index(drop=True), f"Removed {int(mask.sum())} row(s) with IQR outliers (k={k}) in {_names(cols)}"


def cap_outliers(df: pd.DataFrame, cols: list[str], k: float = 1.5) -> tuple[pd.DataFrame, str]:
    if not cols:
        raise ValueError("Select at least one numeric column.")
    out = df.copy()
    n = 0
    for c in cols:
        lo, hi = dp.iqr_bounds(out[c], k)
        if np.isnan(lo):
            continue
        m = dp.outlier_mask(out[c], k).fillna(False)
        n += int(m.sum())
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float).clip(lo, hi)
    return out, f"Capped {n} outlying value(s) to IQR fences (k={k}) in {_names(cols)}"


def convert_dtype(df: pd.DataFrame, cols: list[str], target: str, dayfirst: bool = False) -> tuple[pd.DataFrame, str]:
    if not cols:
        raise ValueError("Select at least one column.")
    out = df.copy()
    for c in cols:
        s = out[c]
        if target == "numeric":
            cleaned = s.astype("string").str.replace(r"[,$%\s]", "", regex=True)
            out[c] = pd.to_numeric(cleaned, errors="coerce")
        elif target == "datetime":
            out[c] = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst, format="mixed")
        elif target == "categorical":
            out[c] = s.astype("category")
        else:
            raise ValueError("Unknown target type.")
    new_nan = int(out[cols].isna().sum().sum() - df[cols].isna().sum().sum())
    extra = f"; {new_nan} value(s) could not be converted and became missing" if new_nan > 0 else ""
    return out, f"Converted {_names(cols)} to {target}{extra}"


def standardise_text(df: pd.DataFrame, cols: list[str], strip: bool = True, case: str | None = None) -> tuple[pd.DataFrame, str]:
    if not cols:
        raise ValueError("Select at least one text column.")

    def fix(v):
        if not isinstance(v, str):
            return v
        if strip:
            v = " ".join(v.split())
        if case == "lower":
            v = v.lower()
        elif case == "upper":
            v = v.upper()
        elif case == "title":
            v = v.title()
        return v

    out = df.copy()
    for c in cols:
        out[c] = out[c].astype(object).map(fix)
    parts = (["trimmed whitespace"] if strip else []) + ([f"{case} case"] if case else [])
    return out, f"Standardised text ({', '.join(parts) or 'no change'}) in {_names(cols)}"


def category_variants(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Groups of values that differ only by case or whitespace."""
    s = df[col].dropna().astype(str)
    key = s.map(lambda v: " ".join(v.split()).lower())
    frame = pd.DataFrame({"raw": s, "key": key})
    rows = []
    for k, g in frame.groupby("key"):
        counts = g["raw"].value_counts()
        if len(counts) > 1:
            rows.append({"Normalised": k, "Variants": " | ".join(repr(v) for v in counts.index), "Records": int(counts.sum())})
    return pd.DataFrame(rows)
