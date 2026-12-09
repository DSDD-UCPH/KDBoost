import numpy as np
import pytest
from kdboost import RegularizedMultiOutputGaussianBoostRegressor, MultivariateGaussianEngine
from kdboost.regularized_multioutput import covariance_objective, structured_residual_parameters


@pytest.mark.parametrize("mode", ["none", "b", "r", "both"])
@pytest.mark.parametrize("q", [1, 3])
def test_full_residual_penalized_gradient(mode, q):
    rng = np.random.default_rng(5)
    y = rng.normal(size=(8, q))
    locations = np.linspace(0, 1, 8)
    k = np.exp(-(((locations[:, None] - locations[None, :]) / 0.3) ** 2))
    engine = MultivariateGaussianEngine(k)
    blocks = int(mode in {"b", "both"}) + int(mode in {"r", "both"})
    p = rng.normal(scale=0.3, size=2 * q + blocks * q * (q - 1) // 2)

    def f(parameters):
        return covariance_objective(
            parameters,
            engine,
            y,
            np.zeros_like(y),
            np.full(2 * q, -0.5),
            0.2,
            0.3,
            0.05,
            correlation_mode=mode,
            residual_correlation_penalty=0.7,
        )

    _, analytic = f(p)
    finite = []
    for i in range(len(p)):
        shift = np.zeros_like(p)
        shift[i] = 1e-6
        finite.append((f(p + shift)[0] - f(p - shift)[0]) / 2e-6)
    assert np.allclose(analytic, finite, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize("mode", ["b", "r", "both"])
def test_covariance_mode_structure_and_dense_solver_agreement(mode):
    q = 3
    blocks = int(mode in {"b", "both"}) + int(mode in {"r", "both"})
    p = np.r_[np.full(q, np.log(0.4)), np.full(q, np.log(0.2)), np.full(blocks * 3, 0.5)]
    b, r, cb, cr, *_ = structured_residual_parameters(p, q, 0.05, mode)
    for matrix in [cb, cr]:
        assert np.linalg.eigvalsh(matrix)[0] >= 0.05 - 1e-12
    if mode == "b":
        assert np.allclose(r, np.diag(np.diag(r)))
    if mode == "r":
        assert np.allclose(b, np.diag(np.diag(b)))
    if mode in {"r", "both"}:
        assert not np.allclose(r, np.diag(np.diag(r)))
    rng = np.random.default_rng(2)
    y = rng.normal(size=(7, q))
    k = 0.7 * np.eye(7) + 0.3 * np.ones((7, 7))
    state = MultivariateGaussianEngine(k).condition(y, np.zeros_like(y), b, r)
    dense = np.kron(k, b) + np.kron(np.eye(7), r) + 1e-8 * np.eye(21)
    assert np.allclose(state.solve(y.ravel()), np.linalg.solve(dense, y.ravel()))


def test_end_to_end_correlated_residual_fit_keeps_B_diagonal():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 2))
    shared = rng.normal(size=30)
    y = np.column_stack([x[:, 0] + 0.4 * shared, x[:, 1] + 0.6 * shared])
    model = RegularizedMultiOutputGaussianBoostRegressor(
        correlation_mode="r",
        n_estimators=4,
        max_depth=1,
        min_samples_leaf=4,
        covariance_update_interval=2,
        covariance_max_iterations=300,
    ).fit(x, y, np.eye(30), 0.2 * np.eye(2), 0.3 * np.eye(2))
    assert np.allclose(model.b_, np.diag(np.diag(model.b_)))
    assert abs(model.r_[0, 1]) > 1e-5
    assert np.linalg.eigvalsh(model.r_)[0] > 0
    for row in model.covariance_optimizer_history_:
        assert row["objective_after"] <= row["objective_before"] + 1e-12
    mean, cov = model.predict(x[:3], np.zeros((3, 30)), np.eye(3))
    assert np.all(np.isfinite(mean))
    assert np.linalg.eigvalsh(cov)[0] > 0
