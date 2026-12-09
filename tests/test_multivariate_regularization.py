import numpy as np
import pytest

from kdboost.multivariate_gaussian import (
    correlation_penalty,
    covariance_parameters,
    covariance_from_parameters,
    fit_output_covariances,
    MultivariateGaussianEngine,
    MultivariateGaussianBoostRegressor,
    _bivariate_scale_correlation,
)


def test_correlation_penalty_gradient_and_scale_invariance():
    b = np.array([[0.5, 0.3], [0.3, 0.8]])
    parameters = covariance_parameters(b)
    b, derivatives = covariance_from_parameters(parameters, 2)
    penalty, gradient = correlation_penalty(b, derivatives, 2.0)
    for index in range(3):
        left, right = parameters.copy(), parameters.copy()
        left[index] -= 1e-5
        right[index] += 1e-5
        bl, dl = covariance_from_parameters(left, 2)
        br, dr = covariance_from_parameters(right, 2)
        finite = (correlation_penalty(br, dr, 2.0)[0] - correlation_penalty(bl, dl, 2.0)[0]) / 2e-5
        assert np.isclose(gradient[index], finite, atol=1e-8)
    s = np.diag([3.0, 0.2])
    assert np.isclose(penalty, correlation_penalty(s @ b @ s, np.empty((0, 2, 2)), 2.0)[0])
    assert correlation_penalty(np.diag([0.1, 20.0]), np.empty((0, 2, 2)), 2.0)[0] == 0


def test_direct_bivariate_derivatives_including_small_variance():
    for parameters in (np.array([-0.5, 0.2, 0.8]), np.array([-9.0, -8.0, 0.2])):
        b, derivatives = _bivariate_scale_correlation(parameters)
        penalty, gradient = correlation_penalty(b, derivatives, 2.0)
        assert np.isclose(penalty, 2 * parameters[2] ** 2)
        assert np.allclose(gradient, [0.0, 0.0, 4 * parameters[2]], atol=1e-10)
        for index in range(3):
            left, right = parameters.copy(), parameters.copy()
            left[index] -= 1e-5
            right[index] += 1e-5
            finite = (
                _bivariate_scale_correlation(right)[0] - _bivariate_scale_correlation(left)[0]
            ) / 2e-5
            assert np.allclose(derivatives[index], finite, rtol=1e-6, atol=1e-14)


def test_restricted_residual_shrinkage_and_penalized_boosting():
    rng = np.random.default_rng(88)
    x = np.linspace(0, 1, 35)[:, None]
    k = np.exp(-0.5 * ((x - x.T) / 0.13) ** 2)
    b = np.array([[0.5, 0.4], [0.4, 0.5]])
    r = np.diag([0.04, 0.3])
    y = rng.multivariate_normal(np.zeros(70), np.kron(k, b) + np.kron(np.eye(35), r)).reshape(35, 2)
    engine = MultivariateGaussianEngine(k)
    fits = [
        fit_output_covariances(
            engine,
            y,
            np.zeros_like(y),
            0.3 * np.eye(2),
            0.2 * np.eye(2),
            diagonal_r=True,
            correlation_ridge=strength,
        )
        for strength in (0.0, 10.0)
    ]
    correlations = [fit.b[0, 1] / np.sqrt(fit.b[0, 0] * fit.b[1, 1]) for fit in fits]
    assert abs(correlations[1]) < abs(correlations[0])
    for fit in fits:
        assert np.allclose(fit.r, np.diag(np.diag(fit.r)))
        assert np.linalg.eigvalsh(fit.b).min() > 0
    model = MultivariateGaussianBoostRegressor(
        n_estimators=8,
        min_samples_leaf=4,
        fit_covariances=True,
        covariance_update_interval=2,
        diagonal_residual=True,
        correlation_ridge=2.0,
    ).fit(x, y, k, 0.3 * np.eye(2), 0.2 * np.eye(2))
    assert np.all(np.diff([row["penalized_objective"] for row in model.history_]) <= 1e-8)
    assert np.allclose(model.r_, np.diag(np.diag(model.r_)))


def test_zero_penalty_preserves_legacy_fit():
    x = np.linspace(0, 1, 15)
    k = np.exp(-0.5 * ((x[:, None] - x[None, :]) / 0.2) ** 2)
    y = np.random.default_rng(9).normal(size=(15, 2))
    engine = MultivariateGaussianEngine(k)
    old = fit_output_covariances(engine, y, np.zeros_like(y), np.eye(2), np.eye(2), diagonal=True)
    new = fit_output_covariances(
        engine,
        y,
        np.zeros_like(y),
        np.eye(2),
        np.eye(2),
        diagonal_b=True,
        diagonal_r=True,
        correlation_ridge=0.0,
    )
    assert np.array_equal(old.b, new.b)
    assert np.array_equal(old.r, new.r)
    with pytest.raises(ValueError):
        fit_output_covariances(
            engine, y, np.zeros_like(y), np.eye(2), np.eye(2), correlation_ridge=-1
        )


def test_regularized_covariance_fit_respects_output_permutation():
    x = np.linspace(0, 1, 25)
    k = np.exp(-0.5 * ((x[:, None] - x[None, :]) / 0.15) ** 2)
    rng = np.random.default_rng(54)
    y = rng.normal(size=(25, 2))
    y[:, 1] += 0.7 * y[:, 0]
    engine = MultivariateGaussianEngine(k)
    kwargs = dict(diagonal_r=True, correlation_ridge=2.0, max_iterations=200)
    normal = fit_output_covariances(engine, y, np.zeros_like(y), np.eye(2), np.eye(2), **kwargs)
    reverse = fit_output_covariances(
        engine, y[:, ::-1], np.zeros_like(y), np.eye(2), np.eye(2), **kwargs
    )
    assert np.allclose(normal.b, reverse.b[::-1, ::-1], atol=2e-4)
    assert np.allclose(normal.r, reverse.r[::-1, ::-1], atol=2e-4)


def test_output_sign_flip_has_no_preferred_correlation_sign():
    rng = np.random.default_rng(61)
    x = np.linspace(0, 1, 30)[:, None]
    k = np.exp(-0.5 * ((x - x.T) / 0.15) ** 2)
    y = rng.normal(size=(30, 2))
    sign = np.diag([1.0, -1.0])
    for strength in (0.0, 2.0):
        settings = dict(
            n_estimators=4,
            min_samples_leaf=4,
            fit_covariances=True,
            covariance_update_interval=2,
            diagonal_residual=True,
            correlation_ridge=strength,
        )
        normal = MultivariateGaussianBoostRegressor(**settings).fit(x, y, k, np.eye(2), np.eye(2))
        flipped = MultivariateGaussianBoostRegressor(**settings).fit(
            x, y @ sign, k, np.eye(2), np.eye(2)
        )
        assert np.allclose(normal.b_, sign @ flipped.b_ @ sign, atol=1e-5)
        assert np.allclose(normal.r_, sign @ flipped.r_ @ sign, atol=1e-5)
        assert np.allclose(normal.tabular_mean(x), flipped.tabular_mean(x) @ sign, atol=1e-5)
