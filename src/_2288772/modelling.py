"""Pipelines, hyper-parameter search spaces and evaluation helpers."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CV_FOLDS, SEED

MODEL_NAMES = ["KNN", "Logistic Regression", "Random Forest"]

# scikit-learn >= 1.10 removed LogisticRegression(penalty=...) and replaced C by alpha = 1/C
# (l1_ratio 0.0 = L2, 1.0 = L1). The grid is the same search space written for either API.
LR_NEW_API = "penalty" not in LogisticRegression().get_params()
_C_GRID = [0.001, 0.01, 0.1, 1, 10, 100]
if LR_NEW_API:
    LR_REG_KEY = "clf__alpha"
    LR_GRID = {"clf__alpha": [1 / c for c in _C_GRID], "clf__l1_ratio": [0.0, 1.0],
               "clf__class_weight": [None, "balanced"]}
else:
    LR_REG_KEY = "clf__C"
    LR_GRID = {"clf__C": _C_GRID, "clf__penalty": ["l1", "l2"], "clf__class_weight": [None, "balanced"]}


def lr_C(values):
    """Express the tuned regularisation strength as C (= 1/alpha on new scikit-learn) for reporting/plots."""
    v = np.asarray(values, dtype=float)
    return 1.0 / v if LR_NEW_API else v


def make_pipeline(model: str, feats) -> Pipeline:
    """Algorithm-specific preprocessing.

    KNN (distance based) and Logistic Regression (regularised, gradient based)
    need standardised numeric inputs. Random Forest splits on thresholds, so
    scaling is unnecessary and is skipped. Everything is fitted inside the CV
    folds, so there is no leakage.
    """
    num, binary, cat = feats
    scale = StandardScaler() if model in ("KNN", "Logistic Regression") else "passthrough"
    pre = ColumnTransformer([
        ("num", scale, num),
        ("bin", "passthrough", binary),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    clf = {
        "KNN": KNeighborsClassifier(),
        "Logistic Regression": LogisticRegression(solver="liblinear", max_iter=2000,
                                                  random_state=SEED),
        "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=-1),
    }[model]
    return Pipeline([("pre", pre), ("clf", clf)])


PARAM_GRIDS = {
    "KNN": {"clf__n_neighbors": [3, 5, 7, 11, 15, 21, 31, 51, 71, 101, 151, 201],
            "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2]},
    "Logistic Regression": LR_GRID,
    "Random Forest": {"clf__n_estimators": [200, 400],
                      "clf__max_depth": [None, 6, 10, 15],
                      "clf__min_samples_leaf": [1, 3, 5, 10],
                      "clf__max_features": ["sqrt", 0.5],
                      "clf__class_weight": [None, "balanced", "balanced_subsample"]},
}


def metrics(y, proba, threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Balanced Acc": balanced_accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred),
        "F1": f1_score(y, pred),
        "MCC": matthews_corrcoef(y, pred),
        "ROC-AUC": roc_auc_score(y, proba),
        "PR-AUC": average_precision_score(y, proba),
    }


def best_threshold(estimator, X, y, cv=CV_FOLDS) -> float:
    """Pick the F1-optimal probability threshold from OUT-OF-FOLD training predictions
    (never from the test set)."""
    oof = cross_val_predict(estimator, X, y, cv=cv, method="predict_proba")[:, 1]
    grid = np.arange(0.10, 0.80, 0.01)
    f1s = [f1_score(y, oof >= t) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def bootstrap_ci(y, proba, threshold=0.5, n=1000, seed=SEED) -> dict:
    """95% bootstrap confidence intervals for test F1 and ROC-AUC."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    f1s, aucs = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        f1s.append(f1_score(y[i], proba[i] >= threshold))
        aucs.append(roc_auc_score(y[i], proba[i]))
    q = lambda a: tuple(np.percentile(a, [2.5, 97.5]).round(3))
    return {"F1 95% CI": q(f1s), "ROC-AUC 95% CI": q(aucs)}


def mcnemar(y, pred_a, pred_b) -> float:
    """Exact McNemar test p-value: do two classifiers make different errors?"""
    y, a, b = map(np.asarray, (y, pred_a, pred_b))
    only_a = int(((a == y) & (b != y)).sum())
    only_b = int(((a != y) & (b == y)).sum())
    if only_a + only_b == 0:
        return 1.0
    return float(binomtest(only_a, only_a + only_b, 0.5).pvalue)
