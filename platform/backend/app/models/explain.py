"""Model explanation and tuning helpers for weeks 8 and 10.

- ``compute_shap_values``: exact interventional Shapley values by enumerating
  every feature coalition. Feasible because teaching datasets are narrow
  (<= MAX_SHAP_FEATURES), and it avoids depending on the ``shap`` package.
- ``hyperparameter_grid``: real GridSearchCV over an SVM's C x gamma grid,
  returning both train and validation scores so over-fitting is visible.
"""
from itertools import combinations
from math import factorial

import numpy as np
from sklearn.datasets import make_circles, make_moons
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

MAX_SHAP_FEATURES = 6
GRID_C = [0.01, 0.1, 1.0, 10.0, 100.0]
GRID_GAMMA = [0.01, 0.1, 1.0, 10.0, 100.0]


def _tree_model(model_type: str, max_depth: int, n_estimators: int):
    if model_type == "decision_tree":
        return DecisionTreeClassifier(max_depth=max_depth, random_state=0)
    if model_type == "random_forest":
        return RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=0)
    return GradientBoostingClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=0)


def _coalition_values(predict, X_explain: np.ndarray, background: np.ndarray) -> dict[frozenset, np.ndarray]:
    """v(S) for every coalition S: mean prediction when features in S come from
    the explained row and the rest from each background row."""
    n, d = X_explain.shape
    m = len(background)
    values = {}
    for size in range(d + 1):
        for subset in combinations(range(d), size):
            mixed = np.repeat(background[None, :, :], n, axis=0)  # (n, m, d)
            if subset:
                cols = list(subset)
                mixed[:, :, cols] = X_explain[:, None, cols]
            preds = predict(mixed.reshape(n * m, d)).reshape(n, m)
            values[frozenset(subset)] = preds.mean(axis=1)
    return values


def compute_shap_values(
    X: list[list[float]],
    y: list[int],
    model_type: str = "random_forest",
    max_depth: int = 5,
    n_estimators: int = 50,
    feature_names: list[str] | None = None,
    target_class: int | None = None,
    max_explain: int = 100,
    background_size: int = 25,
) -> dict:
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)
    d = X_arr.shape[1]
    if d > MAX_SHAP_FEATURES:
        raise ValueError(f"SHAP demo supports at most {MAX_SHAP_FEATURES} features")
    classes = sorted(set(y_arr.tolist()))
    if target_class is None:
        target_class = classes[-1]
    if target_class not in classes:
        raise ValueError("target_class must be one of the labels")

    model = _tree_model(model_type, max_depth, n_estimators).fit(X_arr, y_arr)
    class_idx = list(model.classes_).index(target_class)

    def predict(rows: np.ndarray) -> np.ndarray:
        return model.predict_proba(rows)[:, class_idx]

    rng = np.random.default_rng(0)
    explain_idx = rng.choice(len(X_arr), size=min(max_explain, len(X_arr)), replace=False)
    bg_idx = rng.choice(len(X_arr), size=min(background_size, len(X_arr)), replace=False)
    X_explain = X_arr[np.sort(explain_idx)]
    background = X_arr[bg_idx]

    values = _coalition_values(predict, X_explain, background)
    shap = np.zeros_like(X_explain)
    for j in range(d):
        others = [k for k in range(d) if k != j]
        for size in range(d):
            weight = factorial(size) * factorial(d - size - 1) / factorial(d)
            for subset in combinations(others, size):
                s = frozenset(subset)
                shap[:, j] += weight * (values[s | {j}] - values[s])

    lo, hi = X_explain.min(axis=0), X_explain.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    names = feature_names or [f"x{j}" for j in range(d)]
    return {
        "feature_names": names,
        "target_class": int(target_class),
        "base_value": float(values[frozenset()].mean()),
        "shap_values": np.round(shap, 5).tolist(),
        "feature_values": np.round((X_explain - lo) / span, 4).tolist(),
        "predictions": np.round(predict(X_explain), 5).tolist(),
        "mean_abs_shap": np.round(np.abs(shap).mean(axis=0), 5).tolist(),
        "accuracy": float(model.score(X_arr, y_arr)),
    }


def hyperparameter_grid(dataset: str = "moons", noise: float = 0.25, n_samples: int = 200) -> dict:
    if dataset == "circles":
        X, y = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=0)
    else:
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=0)
    search = GridSearchCV(
        SVC(kernel="rbf"),
        {"C": GRID_C, "gamma": GRID_GAMMA},
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=0),
        return_train_score=True,
    ).fit(X, y)
    res = search.cv_results_

    def matrix(key: str) -> list[list[float]]:
        # rows = C, cols = gamma; cv_results_ orders params with C as the outer loop.
        grid = np.asarray(res[key], dtype=float).reshape(len(GRID_C), len(GRID_GAMMA))
        return np.round(grid, 4).tolist()

    return {
        "C_values": GRID_C,
        "gamma_values": GRID_GAMMA,
        "validation_scores": matrix("mean_test_score"),
        "train_scores": matrix("mean_train_score"),
        "best_params": {k: float(v) for k, v in search.best_params_.items()},
        "best_score": round(float(search.best_score_), 4),
        "cv_folds": 3,
        "n_samples": n_samples,
    }
