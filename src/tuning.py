"""Hyperparameter grids and group-aware tuning helper.

Grids are intentionally modest: the dataset is ~10 k windows × ~120 features and
several baselines (LogReg, LinearSVM, RandomForest…) already saturate the binary
task. The point of NB 08 is to lift multiclass F1 by a few points, not to run a
24-hour search.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Iterable

import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold, RandomizedSearchCV

from . import config

# ----------------------------------------------------------------------------
# Parameter grids — keyed by the model name from `make_model_zoo()`.
# Each grid uses sklearn's flat keyword form so the same grid works whether the
# estimator is wrapped in a Pipeline or not.
# ----------------------------------------------------------------------------
PARAM_GRIDS: dict[str, dict[str, Iterable[Any]]] = {
    "LogReg": {
        "C": [0.1, 1.0, 5.0, 10.0],
        "penalty": ["l2"],
        "solver": ["lbfgs"],
    },
    "LinearSVM": {
        "C": [0.1, 1.0, 5.0, 10.0],
    },
    "RBF_SVM": {
        "C": [0.5, 1.0, 5.0, 10.0],
        "gamma": ["scale", 0.01, 0.1],
    },
    "kNN": {
        "n_neighbors": [3, 5, 7, 11, 15],
        "weights": ["uniform", "distance"],
    },
    "DecisionTree": {
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 5, 10],
    },
    "RandomForest": {
        "n_estimators": [200, 400],
        "max_depth": [None, 20],
        "min_samples_split": [2, 5],
        "max_features": ["sqrt", 0.5],
    },
    "ExtraTrees": {
        "n_estimators": [200, 400],
        "max_depth": [None, 20],
        "min_samples_split": [2, 5],
        "max_features": ["sqrt", 0.5],
    },
    "HistGB": {
        "learning_rate": [0.05, 0.1],
        "max_iter": [200, 400],
        "max_leaf_nodes": [31, 63],
        "min_samples_leaf": [20, 40],
    },
    "GradientBoosting": {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [3, 5],
    },
    "AdaBoost": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.5, 1.0],
    },
    "GaussianNB": {
        "var_smoothing": [1e-11, 1e-10, 1e-9, 1e-8, 1e-7],
    },
    "XGBoost": {
        "n_estimators": [200, 400],
        "learning_rate": [0.05, 0.1],
        "max_depth": [4, 6, 8],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    },
}


def _grid_size(grid: dict[str, Iterable[Any]]) -> int:
    n = 1
    for v in grid.values():
        n *= len(list(v))
    return n


def tune(
    name: str,
    factory: Callable[[], Any],
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    scoring: str = "f1_macro",
    cv_splits: int = 5,
    n_iter: int = 25,
    n_jobs: int = -1,
    random_state: int = config.RANDOM_STATE,
    verbose: int = 1,
) -> dict:
    """Tune one estimator with GroupKFold cross-validation.

    Picks GridSearchCV when the grid is small, RandomizedSearchCV otherwise.
    Returns a dict with the fitted search object, best params/score, refit time, and full CV table.
    """
    grid = PARAM_GRIDS.get(name)
    if grid is None:
        raise KeyError(f"No PARAM_GRID defined for model '{name}'")

    cv = list(GroupKFold(n_splits=cv_splits).split(X, y, groups=groups))

    n_combos = _grid_size(grid)
    use_random = n_combos > n_iter
    base = factory()

    t0 = time.time()
    if use_random:
        search = RandomizedSearchCV(
            base,
            param_distributions=grid,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            random_state=random_state,
            refit=True,
            verbose=verbose,
            return_train_score=False,
        )
    else:
        search = GridSearchCV(
            base,
            param_grid=grid,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            refit=True,
            verbose=verbose,
            return_train_score=False,
        )
    search.fit(X, y)
    elapsed = time.time() - t0

    return {
        "model": name,
        "search": search,
        "best_estimator": search.best_estimator_,
        "best_params": search.best_params_,
        "best_score": float(search.best_score_),
        "search_type": "randomized" if use_random else "grid",
        "n_combos_total": n_combos,
        "n_combos_evaluated": n_iter if use_random else n_combos,
        "elapsed_s": round(elapsed, 2),
        "cv_results": search.cv_results_,
    }
