"""Week 8 SHAP beeswarm and week 10 hyper-parameter heatmap back-ends."""
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.models.explain import GRID_C, GRID_GAMMA, compute_shap_values, hyperparameter_grid

client = TestClient(app)


def _iris_like(n=90, seed=1):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], n // 3)
    X = np.column_stack([
        5 + y * 0.5 + rng.normal(0, 0.4, n),
        3 + rng.normal(0, 0.3, n),           # pure noise feature
        1.5 + y * 2 + rng.normal(0, 0.4, n),
        0.3 + y * 0.8 + rng.normal(0, 0.15, n),
    ])
    return X.tolist(), y.tolist()


def test_shap_values_satisfy_efficiency():
    X, y = _iris_like()
    out = compute_shap_values(X, y, "random_forest", 4, 30, ["a", "b", "c", "d"], target_class=2)
    shap = np.array(out["shap_values"])
    preds = np.array(out["predictions"])
    # Shapley efficiency: base value + sum of contributions = model output, row by row.
    assert np.allclose(out["base_value"] + shap.sum(axis=1), preds, atol=1e-3)
    assert shap.shape == (90, 4)
    assert len(out["feature_values"]) == 90
    assert all(0 <= v <= 1 for row in out["feature_values"] for v in row)


def test_shap_ranks_noise_feature_last():
    X, y = _iris_like()
    out = compute_shap_values(X, y, "random_forest", 4, 30, None, target_class=2)
    mean_abs = out["mean_abs_shap"]
    assert out["feature_names"] == ["x0", "x1", "x2", "x3"]
    assert mean_abs[1] == min(mean_abs)  # x1 carries no class signal


def test_shap_endpoint_validates_width_and_class():
    X, y = _iris_like(30)
    ok = client.post("/api/models/shap", json={"X": X, "y": y, "target_class": 0})
    assert ok.status_code == 200
    assert ok.json()["target_class"] == 0

    wide = [row * 2 for row in X]  # 8 features > limit
    assert client.post("/api/models/shap", json={"X": wide, "y": y}).status_code == 422
    assert client.post("/api/models/shap", json={"X": X, "y": y, "target_class": 7}).status_code == 422


def test_hyperparam_grid_layout_and_overfitting_signal():
    out = hyperparameter_grid("moons", 0.25, 150)
    val, train = np.array(out["validation_scores"]), np.array(out["train_scores"])
    assert val.shape == train.shape == (len(GRID_C), len(GRID_GAMMA))
    assert out["C_values"] == GRID_C and out["gamma_values"] == GRID_GAMMA
    # The reported best cell must be the max of the validation matrix at that (C, gamma).
    i, j = GRID_C.index(out["best_params"]["C"]), GRID_GAMMA.index(out["best_params"]["gamma"])
    assert val[i, j] == out["best_score"] == val.max()
    # Large C + large gamma memorises the training folds but generalises worse.
    assert train[-1, -1] > 0.99
    assert train[-1, -1] - val[-1, -1] > 0.05


def test_hyperparam_grid_endpoint():
    resp = client.post("/api/models/hyperparam-grid", json={"dataset": "circles", "noise": 0.1})
    assert resp.status_code == 200
    assert resp.json()["cv_folds"] == 3
    assert client.post("/api/models/hyperparam-grid", json={"noise": 0.9}).status_code == 422
