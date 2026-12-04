"""Machine-learning engine: leakage-safe pipelines for regression, classification,
clustering and anomaly detection. No Streamlit imports; pure functions."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from modules import data_profiler as dp
from modules import model_evaluator as ev

REG_ALGOS = ["Linear Regression", "Polynomial Regression", "Decision Tree Regressor"]
CLF_ALGOS = ["Logistic Regression", "Decision Tree Classifier", "K-Nearest Neighbours"]
CLU_ALGOS = ["K-Means", "Hierarchical (Agglomerative)", "DBSCAN"]

MIN_ROWS = 20
MAX_CLASSES = 30
HIER_MAX_ROWS = 5000
HEAVY_ROWS = 100_000
MAX_POLY_FEATURES = 3000


class MLConfigError(ValueError):
    """User-correctable configuration problem."""


# ---------------------------------------------------------------- feature selection
def feature_options(df: pd.DataFrame, target: str | None = None) -> tuple[list[str], list[str], dict[str, str]]:
    """Return (all selectable features, sensible defaults, {excluded_default: reason})."""
    options, defaults, reasons = [], [], {}
    date_like = set(dp.datetime_candidates(df))
    for c in df.columns:
        if c == target or dp.kind_of(df[c]) == "Datetime":
            continue
        options.append(c)
        nu = dp.safe_nunique(df[c])
        if df[c].isna().all():
            reasons[c] = "entirely empty"
        elif nu <= 1:
            reasons[c] = "constant"
        elif c in date_like:
            reasons[c] = "text that looks like dates (convert to datetime in Data Cleaning)"
        elif dp.kind_of(df[c]) == "Categorical" and nu > 50:
            reasons[c] = "identifier-like (very high cardinality)"
        else:
            defaults.append(c)
    return options, defaults, reasons


# ---------------------------------------------------------------- preprocessing
def _coerce_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        if dp.kind_of(X[c]) == "Numeric":
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
        else:
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    return X


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = [c for c in X.columns if dp.kind_of(X[c]) == "Numeric"]
    cat = [c for c in X.columns if c not in num]
    parts = []
    if num:
        parts.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num))
    if cat:
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat))
    return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)


def _origin_map(pre: ColumnTransformer) -> list[str]:
    mapping: list[str] = []
    for name, trans, cols in pre.transformers_:
        if name == "remainder":
            continue
        if name == "num":
            mapping += list(trans.named_steps["imp"].get_feature_names_out(cols))
        else:
            kept = trans.named_steps["imp"].get_feature_names_out(cols)
            oh = trans.named_steps["oh"]
            for col, cats in zip(kept, oh.categories_):
                mapping += [col] * len(cats)
    return mapping


def _importance(pipeline: Pipeline, final_step: str = "model", poly: bool = False) -> pd.DataFrame:
    model = pipeline.named_steps[final_step]
    pre = pipeline.named_steps["prep"]
    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.abs(np.asarray(model.coef_, dtype=float))
        raw = coef.mean(axis=0) if coef.ndim > 1 else coef
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])
    if poly:
        names = pipeline[:-1].get_feature_names_out()
        df = pd.DataFrame({"Feature": names, "Importance": raw})
    else:
        origin = _origin_map(pre)
        if len(origin) != len(raw):
            return pd.DataFrame(columns=["Feature", "Importance"])
        df = pd.DataFrame({"Feature": origin, "Importance": raw}).groupby("Feature", as_index=False).sum()
    total = df["Importance"].sum()
    if total > 0:
        df["Importance"] = df["Importance"] / total
    return df.sort_values("Importance", ascending=False).head(15).reset_index(drop=True)


# ---------------------------------------------------------------- validation
def size_check(algo: str, n_rows: int) -> tuple[str | None, str | None]:
    """Return (blocking_error, warning) for a given algorithm and dataset size."""
    if algo.startswith("Hierarchical") and n_rows > HIER_MAX_ROWS:
        return (f"Hierarchical clustering needs O(n²) memory; {n_rows:,} rows exceeds the {HIER_MAX_ROWS:,}-row limit. "
                "Use K-Means or DBSCAN, or clean/filter the dataset first."), None
    if n_rows > HEAVY_ROWS:
        return None, f"{n_rows:,} rows is large for {algo}; training may be slow. Consider sampling the data first."
    return None, None


def validate_supervised(df: pd.DataFrame, task: str, target: str | None, features: list[str],
                        test_size: float) -> tuple[list[str], list[str]]:
    errors, warns = [], []
    if not target:
        return ["Select a target column."], warns
    if target not in df.columns:
        return ["The selected target column no longer exists."], warns
    if not features:
        errors.append("Select at least one input feature.")
    if target in features:
        errors.append("The target column cannot also be an input feature.")
    if not 0.05 <= test_size <= 0.5:
        errors.append("Test size must be between 5% and 50%.")
    y = df[target].dropna()
    if len(y) < MIN_ROWS:
        errors.append(f"Not enough records: {len(y)} rows have a target value; at least {MIN_ROWS} are required.")
    if task == "Regression" and dp.kind_of(df[target]) != "Numeric":
        errors.append(f"'{target}' is not numeric. Choose a numerical target or use Classification.")
    if task == "Classification" and len(y):
        counts = y.astype(str).value_counts()
        if len(counts) < 2:
            errors.append("The target has only one class; classification needs at least two.")
        elif len(counts) > MAX_CLASSES:
            errors.append(f"The target has {len(counts)} distinct values (limit {MAX_CLASSES}). It looks continuous; try Regression.")
        else:
            tiny = counts[counts < 2]
            if len(tiny):
                errors.append(f"Insufficient class samples: {', '.join(map(str, tiny.index[:3]))} appear only once. Remove or merge these classes.")
            n_test = math.ceil(len(y) * test_size)
            if n_test < len(counts):
                errors.append(f"Test split ({n_test} rows) is smaller than the number of classes ({len(counts)}). Increase the test size.")
            if counts.iloc[0] / counts.sum() >= 0.75:
                warns.append(f"Imbalanced classes: '{counts.index[0]}' makes up {100 * counts.iloc[0] / counts.sum():.1f}% of records. Accuracy alone can be misleading; check recall and F1-score.")
    if not errors:
        feats = [c for c in features if c in df.columns]
        if len(y) * (1 - test_size) < 5:
            errors.append("The training split would contain fewer than 5 rows.")
        if all(df[c].isna().all() for c in feats):
            errors.append("All selected features are empty.")
    return errors, warns


def _split(X, y, test_size, random_state, stratify: bool):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y if stratify else None)


def _prepare_xy(df, target, features):
    data = df[features + [target]]
    n0 = len(data)
    data = data[data[target].notna()]
    return _coerce_features(data[features]), data[target], n0 - len(data)


# ---------------------------------------------------------------- regression
def train_regressor(df, target, features, algo, test_size=0.2, random_state=42, params=None) -> dict:
    params = params or {}
    errors, warns = validate_supervised(df, "Regression", target, features, test_size)
    if errors:
        raise MLConfigError(" ".join(errors))
    X, y, dropped = _prepare_xy(df, target, features)
    y = pd.to_numeric(y, errors="coerce").astype(float)
    ok = y.replace([np.inf, -np.inf], np.nan).notna()
    X, y = X[ok], y[ok]
    X_tr, X_te, y_tr, y_te = _split(X, y, test_size, random_state, False)
    pre = make_preprocessor(X_tr)
    poly = False
    if algo == "Linear Regression":
        pipe = Pipeline([("prep", pre), ("model", LinearRegression())])
    elif algo == "Polynomial Regression":
        degree = int(params.get("degree", 2))
        n_out = sum(1 for c in X_tr.columns if dp.kind_of(X_tr[c]) == "Numeric") + sum(
            dp.safe_nunique(X_tr[c]) for c in X_tr.columns if dp.kind_of(X_tr[c]) != "Numeric")
        if math.comb(n_out + degree, degree) - 1 > MAX_POLY_FEATURES:
            raise MLConfigError(f"Degree {degree} on {n_out} encoded features would create over {MAX_POLY_FEATURES:,} terms. Reduce the degree or select fewer features.")
        pipe = Pipeline([("prep", pre), ("poly", PolynomialFeatures(degree, include_bias=False)), ("model", LinearRegression())])
        poly = True
        if len(X_tr) < math.comb(n_out + degree, degree):
            warns.append("More polynomial terms than training rows: the model is likely to overfit.")
    elif algo == "Decision Tree Regressor":
        pipe = Pipeline([("prep", pre), ("model", DecisionTreeRegressor(
            max_depth=int(params.get("max_depth", 5)), min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            min_samples_split=int(params.get("min_samples_split", 2)), random_state=random_state))])
    else:
        raise MLConfigError(f"Unknown regression algorithm '{algo}'.")
    pipe.fit(X_tr, y_tr)  # preprocessing is fitted on the training split only
    pred = pipe.predict(X_te)
    metrics = ev.regression_metrics(y_te, pred)
    train_r2 = ev.regression_metrics(y_tr, pipe.predict(X_tr))["R²"]
    if train_r2 - metrics["R²"] > 0.2:
        warns.append(f"Possible overfitting: training R² is {train_r2:.3f} but test R² is {metrics['R²']:.3f}.")
    if dropped:
        warns.append(f"{dropped} row(s) with a missing target were excluded.")
    return {"task": "Regression", "algorithm": algo, "target": target, "features": list(features), "params": params,
            "test_size": test_size, "random_state": random_state, "n_train": len(X_tr), "n_test": len(X_te),
            "metrics": metrics, "train_r2": train_r2, "y_true": y_te.to_numpy(), "y_pred": np.asarray(pred),
            "importance": _importance(pipe, poly=poly), "warnings": warns, "pipeline": pipe}


# ---------------------------------------------------------------- classification
def train_classifier(df, target, features, algo, test_size=0.2, random_state=42, params=None, average="weighted") -> dict:
    params = params or {}
    errors, warns = validate_supervised(df, "Classification", target, features, test_size)
    if errors:
        raise MLConfigError(" ".join(errors))
    X, y, dropped = _prepare_xy(df, target, features)
    y = y.astype(str)
    X_tr, X_te, y_tr, y_te = _split(X, y, test_size, random_state, True)
    pre = make_preprocessor(X_tr)
    if algo == "Logistic Regression":
        model = LogisticRegression(C=float(params.get("C", 1.0)), max_iter=2000)
    elif algo == "Decision Tree Classifier":
        model = DecisionTreeClassifier(max_depth=int(params.get("max_depth", 5)), criterion=params.get("criterion", "gini"),
                                       min_samples_leaf=int(params.get("min_samples_leaf", 1)), random_state=random_state)
    elif algo == "K-Nearest Neighbours":
        k = int(params.get("n_neighbors", 5))
        if k > len(X_tr):
            raise MLConfigError(f"K ({k}) exceeds the number of training rows ({len(X_tr)}).")
        model = KNeighborsClassifier(n_neighbors=k, weights=params.get("weights", "uniform"))
    else:
        raise MLConfigError(f"Unknown classification algorithm '{algo}'.")
    pipe = Pipeline([("prep", pre), ("model", model)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    labels = list(pipe.classes_)
    metrics = ev.classification_metrics(y_te, pred, average)
    if dropped:
        warns.append(f"{dropped} row(s) with a missing target were excluded.")
    return {"task": "Classification", "algorithm": algo, "target": target, "features": list(features), "params": params,
            "test_size": test_size, "random_state": random_state, "n_train": len(X_tr), "n_test": len(X_te),
            "metrics": metrics, "average": average, "labels": labels, "y_true": y_te.to_numpy(), "y_pred": np.asarray(pred),
            "confusion": ev.confusion(y_te, pred, labels), "report": ev.report_frame(y_te, pred),
            "importance": _importance(pipe), "warnings": warns, "pipeline": pipe}


# ---------------------------------------------------------------- clustering & anomaly
def prepare_unsupervised(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str]]:
    """Median-impute and standardise numeric features. Returns (raw X, scaled X, used features, notes)."""
    notes: list[str] = []
    feats = [c for c in features if c in df.columns and dp.kind_of(df[c]) == "Numeric"]
    if len(feats) < 2:
        raise MLConfigError("No suitable numerical features: select at least two numeric columns.")
    X = df[feats].apply(pd.to_numeric, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    empty = [c for c in feats if X[c].isna().all()]
    const = [c for c in feats if c not in empty and X[c].nunique(dropna=True) <= 1]
    if empty or const:
        notes.append(f"Dropped empty/constant feature(s): {', '.join(empty + const)}.")
        feats = [c for c in feats if c not in empty + const]
        X = X[feats]
    if len(feats) < 2:
        raise MLConfigError("Fewer than two usable (non-constant) numeric features remain.")
    n_miss = int(X.isna().sum().sum())
    if n_miss:
        notes.append(f"{n_miss} missing value(s) were filled with column medians before scaling.")
        X = X.fillna(X.median())
    if len(X) < MIN_ROWS // 2:
        raise MLConfigError(f"Not enough records: {len(X)} rows (minimum {MIN_ROWS // 2}).")
    return X, StandardScaler().fit_transform(X), feats, notes


def _coords(raw: pd.DataFrame, scaled: np.ndarray, random_state: int):
    if raw.shape[1] == 2:
        return raw.iloc[:, 0].to_numpy(), raw.iloc[:, 1].to_numpy(), raw.columns[0], raw.columns[1]
    pca = PCA(n_components=2, random_state=random_state)
    p = pca.fit_transform(scaled)
    ev_ = pca.explained_variance_ratio_
    return p[:, 0], p[:, 1], f"PC1 ({100 * ev_[0]:.0f}% var.)", f"PC2 ({100 * ev_[1]:.0f}% var.)"


def elbow_analysis(df: pd.DataFrame, features: list[str], k_max: int = 10, random_state: int = 42) -> pd.DataFrame:
    _, scaled, _, _ = prepare_unsupervised(df, features)
    k_max = min(k_max, len(scaled) - 1)
    rows = []
    for k in range(2, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(scaled)
        rows.append({"k": k, "Inertia": float(km.inertia_), "Silhouette": ev.silhouette_safe(scaled, km.labels_, random_state=random_state)})
    return pd.DataFrame(rows)


def run_clustering(df, features, algo, params=None, random_state=42) -> dict:
    params = params or {}
    raw, scaled, feats, notes = prepare_unsupervised(df, features)
    size_err, size_warn = size_check(algo, len(raw))
    if size_err:
        raise MLConfigError(size_err)
    if algo == "K-Means":
        k = int(params.get("n_clusters", 3))
        if k >= len(raw):
            raise MLConfigError("Number of clusters must be smaller than the number of records.")
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(scaled)
        labels = model.labels_
    elif algo == "Hierarchical (Agglomerative)":
        k = int(params.get("n_clusters", 3))
        linkage = params.get("linkage", "ward")
        labels = AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(scaled)
    elif algo == "DBSCAN":
        labels = DBSCAN(eps=float(params.get("eps", 0.8)), min_samples=int(params.get("min_samples", 5))).fit_predict(scaled)
    else:
        raise MLConfigError(f"Unknown clustering algorithm '{algo}'.")
    n_clusters = len(set(labels) - {-1})
    noise = int((labels == -1).sum())
    sil = ev.silhouette_safe(scaled, labels, random_state=random_state)
    warns = list(notes) + ([size_warn] if size_warn else [])
    if algo == "DBSCAN" and n_clusters == 0:
        warns.append("DBSCAN found no clusters: every point is noise. Increase eps or reduce min_samples.")
    if sil is None and n_clusters >= 1:
        warns.append("Silhouette score is undefined with fewer than two clusters.")
    x, y, xl, yl = _coords(raw, scaled, random_state)
    lab = pd.Series(labels, name="Cluster").map(lambda v: "Noise" if v == -1 else f"Cluster {v}")
    summary = raw.assign(Cluster=lab.values).groupby("Cluster").mean().round(3)
    summary.insert(0, "Size", lab.value_counts().reindex(summary.index).values)
    summary.insert(1, "Share %", (100 * summary["Size"] / len(raw)).round(1))
    metrics = {"Silhouette": sil, "Clusters": n_clusters, "Noise points": noise}
    return {"task": "Clustering", "algorithm": algo, "features": feats, "params": params, "random_state": random_state,
            "metrics": metrics, "labels": labels, "label_names": lab.values, "index": df.index.to_numpy(),
            "plot": pd.DataFrame({"x": x, "y": y, "Cluster": lab.values}), "xlabel": xl, "ylabel": yl,
            "summary": summary.reset_index(), "warnings": warns, "n_rows": len(raw)}


def run_isolation_forest(df, features, contamination=0.05, n_estimators=100, random_state=42) -> dict:
    if not 0.001 <= contamination <= 0.5:
        raise MLConfigError("Contamination must be between 0.1% and 50%.")
    raw, scaled, feats, notes = prepare_unsupervised(df, features)
    size_err, size_warn = size_check("Isolation Forest", len(raw))
    model = IsolationForest(contamination=contamination, n_estimators=int(n_estimators), random_state=random_state).fit(scaled)
    flag = model.predict(scaled) == -1
    score = -model.score_samples(scaled)  # higher = more unusual
    out = df.copy()
    out["anomaly_score"] = np.round(score, 5)
    out["anomaly_flag"] = np.where(flag, "Potential anomaly", "Normal")
    x, y, xl, yl = _coords(raw, scaled, random_state)
    plot = pd.DataFrame({"x": x, "y": y, "Status": out["anomaly_flag"].values, "Score": score})
    return {"task": "Anomaly Detection", "algorithm": "Isolation Forest", "features": feats,
            "params": {"contamination": contamination, "n_estimators": int(n_estimators)}, "random_state": random_state,
            "metrics": {"Records": len(out), "Potential anomalies": int(flag.sum())}, "result": out, "plot": plot,
            "xlabel": xl, "ylabel": yl, "warnings": notes + ([size_warn] if size_warn else [])}
