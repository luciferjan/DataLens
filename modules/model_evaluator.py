"""Metric computation, explanation text and cross-model comparison helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             silhouette_score, classification_report)

METRIC_INFO = {
    "MAE": "Mean Absolute Error: the average size of prediction errors in the target's own units. Lower is better.",
    "MSE": "Mean Squared Error: the average of squared errors. Penalises large errors heavily. Lower is better.",
    "RMSE": "Root Mean Squared Error: square root of MSE, in the target's units. Lower is better.",
    "R²": "Share of the target's variance explained by the model (1 is perfect, 0 equals predicting the mean, negative is worse than the mean). Higher is better.",
    "Accuracy": "Share of all predictions that were correct. Can be misleading when classes are imbalanced.",
    "Precision": "Of the records predicted as a class, how many truly belong to it (averaged across classes).",
    "Recall": "Of the records that truly belong to a class, how many were found (averaged across classes).",
    "F1-score": "Harmonic mean of precision and recall. Balances false positives and false negatives.",
    "Silhouette": "Cohesion vs separation of clusters, from -1 to 1. Higher is better; above ~0.5 indicates well-separated clusters.",
    "Clusters": "Number of clusters found (noise points excluded).",
    "Noise points": "Records DBSCAN labelled as noise (not assigned to any cluster).",
}
TASK_METRICS = {
    "Regression": ["R²", "MAE", "MSE", "RMSE"],
    "Classification": ["Accuracy", "Precision", "Recall", "F1-score"],
    "Clustering": ["Silhouette", "Clusters", "Noise points"],
}
HIGHER_IS_BETTER = {"R²": True, "MAE": False, "MSE": False, "RMSE": False, "Accuracy": True, "Precision": True,
                    "Recall": True, "F1-score": True, "Silhouette": True}


def regression_metrics(y_true, y_pred) -> dict:
    mse = float(mean_squared_error(y_true, y_pred))
    return {"MAE": float(mean_absolute_error(y_true, y_pred)), "MSE": mse, "RMSE": float(np.sqrt(mse)),
            "R²": float(r2_score(y_true, y_pred))}


def classification_metrics(y_true, y_pred, average: str = "weighted") -> dict:
    kw = dict(average=average, zero_division=0)
    return {"Accuracy": float(accuracy_score(y_true, y_pred)), "Precision": float(precision_score(y_true, y_pred, **kw)),
            "Recall": float(recall_score(y_true, y_pred, **kw)), "F1-score": float(f1_score(y_true, y_pred, **kw))}


def confusion(y_true, y_pred, labels) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=labels)


def report_frame(y_true, y_pred) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T.rename(columns={"f1-score": "f1-score"}).round(4)


def silhouette_safe(X, labels, sample_size: int = 5000, random_state: int = 42):
    """Silhouette score, or None when mathematically undefined (needs 2..n-1 clusters, noise excluded)."""
    labels = np.asarray(labels)
    mask = labels != -1
    Xm, lm = np.asarray(X)[mask], labels[mask]
    n_clusters = len(np.unique(lm))
    if n_clusters < 2 or n_clusters > len(lm) - 1:
        return None
    try:
        return float(silhouette_score(Xm, lm, sample_size=min(sample_size, len(lm)), random_state=random_state))
    except ValueError:
        return None


def interpret_r2(r2: float) -> str:
    if r2 >= 0.9:
        return "Excellent fit: the model explains most of the variance."
    if r2 >= 0.7:
        return "Good fit: the model captures the main structure of the target."
    if r2 >= 0.4:
        return "Moderate fit: substantial unexplained variance remains."
    if r2 >= 0:
        return "Weak fit: features explain little of the target."
    return "Worse than predicting the mean: reconsider features or model."


def comparison_table(models: list[dict], task: str, target: str | None = None) -> pd.DataFrame:
    rows = []
    for m in models:
        if m["task"] != task or (target is not None and m.get("target") != target):
            continue
        row = {"ID": m["id"], "Algorithm": m["algorithm"]}
        if task != "Clustering":
            row["Target"] = m.get("target")
            row["Features"] = len(m.get("features", []))
            row["Test split"] = f"{int(round(m.get('test_size', 0) * 100))}%"
            row["Seed"] = m.get("random_state")
        else:
            row["Features"] = len(m.get("features", []))
        row["Settings"] = ", ".join(f"{k}={v}" for k, v in m.get("params", {}).items())
        for k in TASK_METRICS[task]:
            row[k] = m["metrics"].get(k)
        rows.append(row)
    return pd.DataFrame(rows)


def best_model(table: pd.DataFrame, metric: str):
    if table.empty or metric not in table or table[metric].dropna().empty:
        return None
    idx = table[metric].astype(float).idxmax() if HIGHER_IS_BETTER.get(metric, True) else table[metric].astype(float).idxmin()
    return table.loc[idx]


def explain_comparison(table: pd.DataFrame, metric: str, task: str) -> str:
    best = best_model(table, metric)
    if best is None:
        return "No comparable results are available for this metric."
    if len(table) < 2:
        return "Train at least two models on the same task to compare them."
    hi = HIGHER_IS_BETTER.get(metric, True)
    vals = table[metric].astype(float).dropna().sort_values(ascending=not hi)
    gap = abs(vals.iloc[0] - vals.iloc[1])
    text = (f"{best['Algorithm']} ({best['ID']}) ranks first on {metric} with {best[metric]:.4f} "
            f"({'higher' if hi else 'lower'} is better); the margin over the runner-up is {gap:.4f}.")
    if task != "Clustering" and "Seed" in table and (table["Seed"].nunique() > 1 or table["Test split"].nunique() > 1):
        text += " Note: the models used different random seeds or test splits, so small differences may reflect the split rather than the algorithm."
    if task == "Clustering":
        text += " Silhouette scores are only comparable when the same features were used; they do not prove a clustering is meaningful."
    return text
