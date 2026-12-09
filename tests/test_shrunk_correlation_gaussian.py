import numpy as np

from kdboost import (
    MultivariateGaussianEngine,
    ShrunkCorrelationGaussianBoostRegressor,
    fit_output_covariances,
    fit_scale_correlation_covariance,
    scale_correlation_covariance,
)


def test_scale_correlation_covariance_is_psd_and_bounded():
    for zeta in (-100.0, -2.0, 0.0, 2.0, 100.0):
        b, _, scales, rho = scale_correlation_covariance([-0.7, 0.4, zeta])
        assert np.linalg.eigvalsh(b)[0] >= -1e-12
        assert -1.0 < rho < 1.0
        assert np.all(scales > 0.0)


def test_zero_correlation_is_diagonal_and_derivatives_are_analytic():
    parameters = np.array([-0.3, 0.2, 0.0])
    b, derivatives, _, rho = scale_correlation_covariance(parameters)
    assert rho == 0.0
    assert np.allclose(b, np.diag(np.diag(b)))
    for index in range(3):
        left, right = parameters.copy(), parameters.copy()
        left[index] -= 1e-6
        right[index] += 1e-6
        finite = (
            scale_correlation_covariance(right)[0] - scale_correlation_covariance(left)[0]
        ) / 2e-6
        assert np.allclose(derivatives[index], finite, rtol=1e-6, atol=1e-9)


def test_zero_shrinkage_agrees_with_unrestricted_scale_correlation_fit():
    x = np.linspace(0.0, 1.0, 36)
    kernel = np.exp(-0.5 * ((x[:, None] - x[None, :]) / 0.16) ** 2)
    truth_b = np.array([[0.7, -0.34], [-0.34, 0.4]])
    truth_r = np.diag([0.12, 0.2])
    rng = np.random.default_rng(2026)
    covariance = np.kron(kernel, truth_b) + np.kron(np.eye(len(x)), truth_r)
    y = rng.multivariate_normal(np.zeros(2 * len(x)), covariance).reshape(-1, 2)
    engine = MultivariateGaussianEngine(kernel)
    initial_b, initial_r = 0.5 * np.eye(2), 0.5 * np.eye(2)
    direct = fit_scale_correlation_covariance(
        engine,
        y,
        np.zeros_like(y),
        initial_b,
        initial_r,
        lambda_rho=0.0,
        max_iterations=300,
    )
    unrestricted = fit_output_covariances(
        engine,
        y,
        np.zeros_like(y),
        initial_b,
        initial_r,
        diagonal_r=True,
        correlation_ridge=0.0,
        max_iterations=300,
    )
    assert np.isclose(
        direct.state.negative_log_marginal_likelihood,
        unrestricted.state.negative_log_marginal_likelihood,
        atol=1e-6,
    )
    assert np.allclose(direct.b, unrestricted.b, atol=2e-4)
    assert np.allclose(direct.r, unrestricted.r, atol=2e-4)


def test_boosting_history_reports_correlation_barrier():
    x = np.linspace(0.0, 1.0, 16)[:, None]
    kernel = np.exp(-0.5 * ((x - x.T) / 0.2) ** 2)
    y = np.column_stack([x[:, 0], -x[:, 0]])
    model = ShrunkCorrelationGaussianBoostRegressor(
        lambda_rho=0.3,
        n_estimators=2,
        min_samples_leaf=4,
        covariance_update_interval=1,
    ).fit(x, y, kernel)
    expected = model.state_.negative_log_marginal_likelihood - 0.3 * np.log1p(-(model.rho_**2))
    assert np.isclose(model.history_[-1]["penalized_objective"], expected)


def test_shrunk_correlation_boosting_smoke():
    x = np.linspace(0.0, 1.0, 24)[:, None]
    kernel = np.exp(-0.5 * ((x - x.T) / 0.2) ** 2)
    rng = np.random.default_rng(17)
    y = np.column_stack([np.sin(4 * x[:, 0]), -np.sin(4 * x[:, 0])])
    y += rng.normal(scale=0.15, size=y.shape)
    model = ShrunkCorrelationGaussianBoostRegressor(
        lambda_rho=0.1,
        n_estimators=4,
        min_samples_leaf=4,
        covariance_update_interval=2,
        random_state=4,
    ).fit(x, y, kernel)
    assert -1.0 < model.rho_ < 1.0
    assert np.linalg.eigvalsh(model.b_)[0] >= -1e-12
    assert np.allclose(model.r_, np.diag(np.diag(model.r_)))
    assert len(model.history_) == 4
