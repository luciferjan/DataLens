import numpy as np
import pandas as pd
import pytest

from modules import ml_engine as ml


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 200
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "cat": rng.choice(["a", "b"], n), "y": 3 * x1 - x2 + rng.normal(0, 0.1, n),
                         "label": np.where(x1 + x2 > 0, "pos", "neg")})


@pytest.mark.parametrize("algo", ml.REG_ALGOS)
def test_regression(df, algo):
    r = ml.train_regressor(df, "y", ["x1", "x2", "cat"], algo, params={"degree": 2})
    assert r["metrics"]["R²"] > 0.7 and r["n_train"] + r["n_test"] == len(df)


@pytest.mark.parametrize("algo", ml.CLF_ALGOS)
def test_classification(df, algo):
    r = ml.train_classifier(df, "label", ["x1", "x2"], algo)
    assert r["metrics"]["Accuracy"] > 0.8 and r["confusion"].sum() == r["n_test"]


def test_no_leakage_scaler_fit_on_train_only(df):
    r = ml.train_regressor(df, "y", ["x1", "x2"], "Linear Regression", test_size=0.3, random_state=1)
    scaler = r["pipeline"].named_steps["prep"].named_transformers_["num"].named_steps["sc"]
    assert scaler.n_samples_seen_ == r["n_train"] < len(df)


def test_validation_errors(df):
    with pytest.raises(ml.MLConfigError):
        ml.train_regressor(df, "label", ["x1"], "Linear Regression")
    with pytest.raises(ml.MLConfigError):
        ml.train_regressor(df, "y", [], "Linear Regression")
    with pytest.raises(ml.MLConfigError):
        ml.train_regressor(df.head(10), "y", ["x1"], "Linear Regression")
    tiny = df.copy(); tiny.loc[0, "label"] = "rare"
    with pytest.raises(ml.MLConfigError):
        ml.train_classifier(tiny, "label", ["x1"], "Logistic Regression")
    errs, _ = ml.validate_supervised(df, "Regression", "y", ["x1"], 0.9)
    assert errs


def test_polynomial_guard(df):
    wide = pd.concat([df, pd.DataFrame(np.random.default_rng(1).normal(size=(len(df), 80)), columns=[f"f{i}" for i in range(80)])], axis=1)
    with pytest.raises(ml.MLConfigError):
        ml.train_regressor(wide, "y", [f"f{i}" for i in range(80)], "Polynomial Regression", params={"degree": 3})


def test_clustering_and_anomaly(df):
    for algo in ml.CLU_ALGOS:
        r = ml.run_clustering(df, ["x1", "x2"], algo, {"n_clusters": 2, "eps": 0.5})
        assert len(r["labels"]) == len(df)
    with pytest.raises(ml.MLConfigError):
        ml.run_clustering(df, ["x1"], "K-Means")
    a = ml.run_isolation_forest(df, ["x1", "x2"], 0.1)
    assert a["metrics"]["Potential anomalies"] == pytest.approx(20, abs=3)
    assert {"anomaly_score", "anomaly_flag"} <= set(a["result"].columns)


def test_hierarchical_size_limit():
    big = pd.DataFrame(np.random.default_rng(0).normal(size=(ml.HIER_MAX_ROWS + 1, 2)), columns=["a", "b"])
    with pytest.raises(ml.MLConfigError):
        ml.run_clustering(big, ["a", "b"], "Hierarchical (Agglomerative)")


def test_silhouette_undefined_for_single_cluster(df):
    r = ml.run_clustering(df, ["x1", "x2"], "DBSCAN", {"eps": 50, "min_samples": 3})
    assert r["metrics"]["Silhouette"] is None
