"""Model zoo and train/evaluate helpers — classical sklearn estimators only."""
from __future__ import annotations

import time
from typing import Callable, Dict

import numpy as np
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from . import config


def make_model_zoo() -> Dict[str, Callable[[], object]]:
    """Return a dict of `name -> factory()`. Each factory builds a fresh, untuned estimator.

    SVM models use `probability=True` so ROC curves can be plotted; this is slow but acceptable
    for the modest 10 k × 119 feature matrix in this project.
    """
    rs = config.RANDOM_STATE
    return {
        "LogReg": lambda: LogisticRegression(max_iter=2000, n_jobs=-1, random_state=rs),
        "kNN": lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "GaussianNB": lambda: GaussianNB(),
        "LinearSVM": lambda: LinearSVC(random_state=rs, max_iter=4000),
        "RBF_SVM": lambda: SVC(kernel="rbf", probability=True, random_state=rs),
        "DecisionTree": lambda: DecisionTreeClassifier(random_state=rs),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=rs),
        "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=200, n_jobs=-1, random_state=rs),
        "GradientBoosting": lambda: GradientBoostingClassifier(random_state=rs),
        "HistGB": lambda: HistGradientBoostingClassifier(random_state=rs),
        "AdaBoost": lambda: AdaBoostClassifier(random_state=rs),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            tree_method="hist",
            n_jobs=-1,
            random_state=rs,
            eval_metric="mlogloss",
            verbosity=0,
        ),
    }


def train_eval(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    task: str,
    metrics_fn,
) -> tuple[object, dict]:
    """Fit, predict (with probabilities if available), and compute metrics.

    Returns (fitted_model, metrics_dict). The metrics dict already contains
    `train_time_s` and `infer_time_s`.
    """
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    t0 = time.time()
    y_pred = model.predict(X_test)
    infer_time = time.time() - t0

    y_proba = _predict_proba(model, X_test)

    m = metrics_fn(y_test, y_pred, y_proba, task=task)
    m["train_time_s"] = round(train_time, 4)
    m["infer_time_s"] = round(infer_time, 4)
    return model, m


def _predict_proba(model, X) -> np.ndarray | None:
    """Return probability-like scores for ROC/PR. Falls back to `decision_function`."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except Exception:
            return None
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        # Binary case → reshape to (n, 1) of positive-class scores
        return scores
    return None
