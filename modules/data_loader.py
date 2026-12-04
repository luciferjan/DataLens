"""File ingestion, validation and built-in sample datasets."""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

ALLOWED_EXTENSIONS = (".csv", ".xlsx", ".xls")
MAX_FILE_MB = 50
MAX_ROWS = 500_000
MAX_COLS = 500

SAMPLE_DATASETS = [
    "Employee records (messy demo)",
    "Iris flowers (classification / clustering)",
    "Diabetes progression (regression)",
    "Breast cancer (classification)",
]


class DataLoadError(Exception):
    """Raised with a user-readable message when a dataset cannot be loaded."""


def _read_csv(raw: bytes) -> pd.DataFrame:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    try:
        df = pd.read_csv(io.StringIO(text))
        if df.shape[1] == 1 and re.search(r"[;\t|]", str(df.columns[0])):
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    except pd.errors.EmptyDataError as exc:
        raise DataLoadError("The file is empty.") from exc
    except (pd.errors.ParserError, ValueError, UnicodeError) as exc:
        raise DataLoadError(
            "The CSV file could not be parsed. Check the delimiter, quoting and encoding."
        ) from exc
    return df


def _read_excel(raw: bytes, ext: str, notes: list[str]) -> pd.DataFrame:
    engine = "openpyxl" if ext == ".xlsx" else "xlrd"
    try:
        xl = pd.ExcelFile(io.BytesIO(raw), engine=engine)
        if not xl.sheet_names:
            raise DataLoadError("The workbook contains no sheets.")
        if len(xl.sheet_names) > 1:
            notes.append(f"Workbook has {len(xl.sheet_names)} sheets; the first sheet was loaded.")
        return xl.parse(xl.sheet_names[0])
    except DataLoadError:
        raise
    except Exception as exc:  # corrupted / mislabelled files raise many exception types
        raise DataLoadError(
            "The Excel file could not be read. It may be corrupted, password-protected "
            "or not a genuine Excel workbook."
        ) from exc


def _unique_columns(columns, notes: list[str]) -> list[str]:
    used: set[str] = set()
    out: list[str] = []
    blanks = dupes = 0
    for i, col in enumerate(columns):
        name = str(col).strip()
        if not name or re.fullmatch(r"Unnamed: \d+(_level_\d+)?", name):
            name = f"column_{i + 1}"
            blanks += 1
        base, k = name, 2
        collided = False
        while name in used:
            name = f"{base}_{k}"
            k += 1
            collided = True
        if collided:
            dupes += 1
        used.add(name)
        out.append(name)
    if blanks:
        notes.append(f"{blanks} unnamed column(s) were given placeholder names (column_N).")
    if dupes:
        notes.append(f"{dupes} duplicate column name(s) were made unique with numeric suffixes.")
    return out


def prepare_frame(df: pd.DataFrame, notes: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Validate and normalise a freshly parsed frame (names, infinities, limits)."""
    notes = [] if notes is None else notes
    if df is None or df.shape[1] == 0:
        raise DataLoadError("The file contains no columns.")
    if len(df) == 0:
        raise DataLoadError("The file has headers but no data rows.")
    if len(df) > MAX_ROWS:
        raise DataLoadError(f"The dataset has {len(df):,} rows; the limit is {MAX_ROWS:,}.")
    if df.shape[1] > MAX_COLS:
        raise DataLoadError(f"The dataset has {df.shape[1]} columns; the limit is {MAX_COLS}.")
    df = df.copy()
    df.columns = _unique_columns(df.columns, notes)
    n_inf = 0
    for c in df.columns:
        s = df[c]
        if is_numeric_dtype(s) and s.dtype != bool:
            vals = pd.to_numeric(s, errors="coerce").astype(float)
            inf_mask = np.isinf(vals)
            if inf_mask.any():
                n_inf += int(inf_mask.sum())
                df[c] = vals.mask(inf_mask)
    if n_inf:
        notes.append(f"{n_inf} infinite value(s) were converted to missing values.")
    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        notes.append(f"{len(empty_cols)} column(s) are entirely empty: {', '.join(empty_cols[:5])}.")
    blank_rows = int(df.isna().all(axis=1).sum())
    if blank_rows:
        notes.append(f"{blank_rows} completely blank row(s) detected (not removed).")
    return df.reset_index(drop=True), notes


def load_file(name: str, raw: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Load a CSV / Excel upload from raw bytes. Raises DataLoadError on any problem."""
    ext = "." + name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise DataLoadError(f"Unsupported file type '{ext or 'none'}'. Upload CSV, XLSX or XLS.")
    if not raw:
        raise DataLoadError("The file is empty.")
    if len(raw) > MAX_FILE_MB * 1024 * 1024:
        raise DataLoadError(f"The file exceeds the {MAX_FILE_MB} MB size limit.")
    notes: list[str] = []
    df = _read_csv(raw) if ext == ".csv" else _read_excel(raw, ext, notes)
    return prepare_frame(df, notes)


def _employee_sample() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 400
    depts = ["Engineering", "Sales", "Marketing", "HR", "Finance"]
    dept = rng.choice(depts, n, p=[0.35, 0.25, 0.15, 0.10, 0.15])
    exp = np.clip(rng.gamma(3, 2.2, n), 0, 35).round(1)
    age = np.clip(22 + exp + rng.normal(3, 3, n), 21, 65).round()
    edu = rng.choice(["Diploma", "Bachelor", "Master", "PhD"], n, p=[0.15, 0.5, 0.3, 0.05])
    base = {"Engineering": 55000, "Sales": 42000, "Marketing": 40000, "HR": 36000, "Finance": 46000}
    bonus = {"Diploma": 0, "Bachelor": 4000, "Master": 9000, "PhD": 16000}
    salary = np.array([base[d] + bonus[e] for d, e in zip(dept, edu)]) + exp * 2300 + rng.normal(0, 6000, n)
    perf = np.clip(rng.normal(3.4, 0.8, n), 1, 5).round(1)
    hours = rng.normal(165, 12, n).round(1)
    joined = pd.Timestamp("2025-06-30") - pd.to_timedelta((exp * 365).astype(int), unit="D")
    p = 1 / (1 + np.exp(-(-1.2 - 0.08 * exp + 0.6 * (perf < 3) + 0.02 * (hours - 165))))
    attr = np.where(rng.random(n) < p, "Yes", "No")
    df = pd.DataFrame({
        "Employee ID": [f"E{1001 + i}" for i in range(n)],
        "Age": age, "Experience": exp, "Department": dept, "Education": edu,
        "City": rng.choice(["Mumbai", "Pune", "Bengaluru", "Delhi"], n),
        "Salary": salary.round(0), "Performance Score": perf, "Monthly Hours": hours,
        "Join Date": joined.strftime("%Y-%m-%d"), "Attrition": attr,
    })
    df["Department"] = df["Department"].astype(object)
    for col, frac in [("Age", 0.06), ("Salary", 0.04), ("Department", 0.03), ("Performance Score", 0.05)]:
        df.loc[rng.choice(n, int(n * frac), replace=False), col] = np.nan
    for i, idx in enumerate(rng.choice(n, 32, replace=False)):
        v = df.at[idx, "Department"]
        if isinstance(v, str):
            df.at[idx, "Department"] = [" " + v.lower(), v.upper() + " ", v.lower()][i % 3]
    df.loc[rng.choice(n, 4, replace=False), "Salary"] = [310000, 295000, 15000, 330000]
    return pd.concat([df, df.sample(12, random_state=1)], ignore_index=True)


def load_sample(name: str) -> pd.DataFrame:
    from sklearn import datasets as skd

    if name.startswith("Employee"):
        return _employee_sample()
    if name.startswith("Iris"):
        d = skd.load_iris(as_frame=True)
        df = d.frame.drop(columns="target")
        df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        df["species"] = pd.Series(d.target).map(dict(enumerate(d.target_names))).values
        return df
    if name.startswith("Diabetes"):
        return skd.load_diabetes(as_frame=True).frame
    if name.startswith("Breast"):
        d = skd.load_breast_cancer(as_frame=True)
        df = d.frame.drop(columns="target")
        df["diagnosis"] = pd.Series(d.target).map({0: "malignant", 1: "benign"}).values
        return df
    raise DataLoadError("Unknown sample dataset.")
