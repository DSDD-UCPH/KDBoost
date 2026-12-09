import numpy as np
import pytest
from kdboost import RegularizedMultiOutputGaussianBoostRegressor, MultivariateGaussianEngine
from kdboost.regularized_multioutput import scale_correlation_parameters, covariance_objective


@pytest.mark.parametrize("q", [1, 3])
def test_penalized_likelihood_gradient(q):
    rng = np.random.default_rng(4)
    y = rng.normal(size=(9, q))
    locations = np.linspace(0, 1, 9)
    k = np.exp(-(((locations[:, None] - locations[None, :]) / 0.3) ** 2))
    engine = MultivariateGaussianEngine(k)
    parameters = rng.normal(scale=0.3, size=2 * q + q * (q - 1) // 2)
    reference = np.full(2 * q, -0.5)

    def objective(p):
        return covariance_objective(p, engine, y, np.zeros_like(y), reference, 0.2, 0.3, 0.05)

    _, analytic = objective(parameters)
    numerical = []
    for i in range(len(parameters)):
        shift = np.zeros_like(parameters)
        shift[i] = 1e-6
        numerical.append(
            (objective(parameters + shift)[0] - objective(parameters - shift)[0]) / 2e-6
        )
    assert np.allclose(analytic, numerical, atol=2e-6, rtol=2e-5)


def test_extreme_correlation_coordinates_obey_spectral_floor():
    q = 5
    p = np.r_[np.full(q, np.log(2.0)), np.full(q, np.log(0.1)), np.full(q * (q - 1) // 2, 10.0)]
    b, r, c, _, _, _ = scale_correlation_parameters(p, q, 0.05)
    assert np.allclose(np.diag(b), 2.0)
    assert np.linalg.eigvalsh(c)[0] >= 0.05 - 1e-12
    assert np.linalg.eigvalsh(b)[0] >= 0.1 - 1e-12
    assert np.allclose(r, 0.1 * np.eye(q))


def test_joint_fit_bounds_covariance_and_accepts_only_objective_improvements():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, 2))
    z = rng.normal(size=24)
    y = np.column_stack([x[:, 0] + 0.2 * z, 2 * x[:, 0] + 0.3 * z])
    k = np.exp(-(((x[:, 0, None] - x[None, :, 0]) / 0.4) ** 2))
    model = RegularizedMultiOutputGaussianBoostRegressor(
        n_estimators=4,
        max_depth=1,
        min_samples_leaf=3,
        covariance_update_interval=2,
        covariance_max_iterations=200,
        minimum_variance=0.01,
        maximum_variance=2.0,
        maximum_variance_ratio=3.0,
        scale_penalty=0.1,
        correlation_penalty=0.1,
    ).fit(x, y, k, 0.2 * np.eye(2), 0.1 * np.eye(2))
    assert len(model.covariance_optimizer_history_) == 2
    for row in model.covariance_optimizer_history_:
        assert row["objective_after"] <= row["objective_before"] + 1e-12
        assert row["B_max_eigenvalue"] <= 4.0 + 1e-10
        assert row["correlation_min_eigenvalue"] >= 0.05 - 1e-10
    assert np.all(np.diag(model.b_) >= 0.2 / 3.0 - 1e-10)
    assert np.all(np.diag(model.b_) <= 0.6 + 1e-10)
    assert np.all(np.diag(model.r_) >= 0.1 / 3.0 - 1e-10)
    p = np.array(model.covariance_parameters_)
    assert np.all(p[:4] >= np.array(model.covariance_bounds_)[:4, 0] - 1e-10)
    assert np.all(p[:4] <= np.array(model.covariance_bounds_)[:4, 1] + 1e-10)
    assert (
        model.history_[-1]["penalized_objective"]
        >= model.history_[-1]["negative_log_marginal_likelihood"] - 1e-10
    )


def test_failed_covariance_update_retains_previous_parameters():
    x = np.arange(12.0)[:, None]
    y = np.column_stack([np.sin(x[:, 0]), np.cos(x[:, 0])])
    model = RegularizedMultiOutputGaussianBoostRegressor(
        n_estimators=2,
        covariance_update_interval=2,
        covariance_max_iterations=0,
        min_samples_leaf=2,
    ).fit(x, y, np.eye(len(x)), 0.2 * np.eye(2), 0.1 * np.eye(2))
    row = model.covariance_optimizer_history_[0]
    assert not row["accepted"]
    assert np.allclose(model.b_, 0.2 * np.eye(2))
    assert np.allclose(model.r_, 0.1 * np.eye(2))
