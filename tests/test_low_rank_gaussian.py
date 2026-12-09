import numpy as np
import pytest

from kdboost import (
    RankOneGaussianBoostRegressor,
    MultivariateGaussianEngine,
    fit_rank_one_covariance,
    TanimotoKernel,
)
from kdboost.correlated_fisher_spatial import marginal_state_from_kernel
from kdboost.low_rank_gaussian import rank_one_covariance, canonical_loadings


def data(q=2):
    rng = np.random.default_rng(125)
    x = np.linspace(0, 1, 25)[:, None]
    k = np.exp(-0.5 * ((x - x.T) / 0.15) ** 2)
    a = np.linspace(0.5, 1.0, q)
    latent = np.linalg.cholesky(k + 1e-9 * np.eye(25)) @ rng.normal(size=25)
    y = latent[:, None] * a + rng.normal(size=(25, q)) * 0.3
    return x, y, k, a


def test_all_loading_and_log_noise_derivatives():
    _, y, k, a = data(3)
    mean = np.zeros_like(y)
    engine = MultivariateGaussianEngine(k)
    parameters = np.concatenate([a, np.log([0.1, 0.2, 0.3])])
    b, r, db, dr = rank_one_covariance(a, parameters[3:])
    analytic = engine.condition(y, mean, b, r).covariance_gradient(db, dr)
    for index in range(6):
        left, right = parameters.copy(), parameters.copy()
        left[index] -= 1e-5
        right[index] += 1e-5
        bl, rl, _, _ = rank_one_covariance(left[:3], left[3:])
        br, rr, _, _ = rank_one_covariance(right[:3], right[3:])
        finite = (
            engine.condition(y, mean, br, rr).negative_log_marginal_likelihood
            - engine.condition(y, mean, bl, rl).negative_log_marginal_likelihood
        ) / 2e-5
        assert np.isclose(finite, analytic[index], atol=2e-6, rtol=2e-5)
        derivative = (br - bl) / 2e-5 if index < 3 else (rr - rl) / 2e-5
        assert np.allclose(derivative, db[index] if index < 3 else dr[index - 3], atol=1e-9)


def test_q1_exact_univariate_limit():
    _, y, k, a = data(1)
    b, r, _, _ = rank_one_covariance(a, np.log([0.2]))
    state = MultivariateGaussianEngine(k).condition(y, np.zeros_like(y), b, r)
    frozen = marginal_state_from_kernel(
        y[:, 0], np.zeros(len(y)), np.full(len(y), np.log(0.2)), a[0] ** 2 * k
    )
    assert np.isclose(state.negative_log_marginal_likelihood, frozen.nll, atol=1e-10)
    assert np.allclose(state.solve(np.eye(len(y))), frozen.precision, atol=1e-10)
    mean, covariance = state.latent_posterior()
    structured = a[0] ** 2 * k
    assert np.allclose(mean[:, 0], structured @ frozen.alpha)
    assert np.allclose(covariance, structured - structured @ frozen.precision @ structured)


def test_rank_one_is_psd_and_has_extreme_structured_correlation():
    b, r, _, _ = rank_one_covariance([0.5, -0.8], np.log([0.1, 0.3]))
    assert np.linalg.eigvalsh(b).min() >= -1e-12
    assert np.linalg.matrix_rank(b) == 1
    assert np.isclose(b[0, 1] / np.sqrt(b[0, 0] * b[1, 1]), -1.0)
    # Marginal response correlation is different from structured correlation.
    assert abs(b[0, 1] / np.sqrt((b[0, 0] + r[0, 0]) * (b[1, 1] + r[1, 1]))) < 1
    assert np.array_equal(canonical_loadings([-0.5, -0.8]), [0.5, 0.8])


def test_zero_start_escapes_stationary_point_and_fitted_covariance_psd():
    _, y, k, _ = data()
    fit = fit_rank_one_covariance(
        MultivariateGaussianEngine(k),
        y,
        np.zeros_like(y),
        np.zeros(2),
        np.ones(2),
        max_iterations=120,
    )
    assert np.linalg.norm(fit.loadings) > 0.1
    assert np.linalg.matrix_rank(fit.b) == 1
    assert np.allclose(fit.r, np.diag(np.diag(fit.r)))
    assert np.linalg.eigvalsh(fit.state.predict(np.zeros_like(y), k, k)[1]).min() > 0
    zero = fit_rank_one_covariance(
        MultivariateGaussianEngine(k), np.zeros_like(y), np.zeros_like(y), np.zeros(2), np.ones(2)
    )
    assert np.linalg.norm(zero.loadings) < 1e-5


def test_standardization_roundtrip_and_fixed_reference():
    x, y, k, a = data()
    y = y * np.array([2.0, 7.0]) + np.array([10.0, -3.0])
    a = a * np.array([2.0, 7.0])
    noise = np.array([0.09, 0.09]) * np.array([2.0, 7.0]) ** 2
    model = RankOneGaussianBoostRegressor(n_estimators=0, fit_covariances=False).fit(
        x, y, k, loadings=a, residual_variances=noise
    )
    # Standardized training jitter becomes output-scaled numerical noise.
    reference = MultivariateGaussianEngine(k, jitter=0).condition(
        y,
        np.broadcast_to(y.mean(axis=0), y.shape),
        np.outer(a, a),
        np.diag(noise + 1e-8 * model.output_scale_**2),
    )
    expected_mean, expected_cov = reference.predict(np.broadcast_to(y.mean(axis=0), y.shape), k, k)
    expected_cov -= np.kron(np.eye(len(y)), np.diag(1e-8 * model.output_scale_**2))
    actual_mean, actual_cov = model.predict(x, k, k)
    assert np.allclose(actual_mean, expected_mean, atol=1e-7)
    assert np.allclose(actual_cov, expected_cov, atol=1e-7)
    assert np.allclose(model.b_, np.outer(model.loadings_, model.loadings_))
    assert np.allclose(model.r_, np.diag(noise))


def test_joint_boosting_general_q_and_original_unit_predictions():
    x, y, k, _ = data(3)
    model = RankOneGaussianBoostRegressor(
        n_estimators=8, min_samples_leaf=3, covariance_update_interval=2
    ).fit(x, y, k)
    assert np.all(np.diff([h["negative_log_marginal_likelihood"] for h in model.history_]) <= 1e-8)
    assert np.linalg.matrix_rank(model.b_) <= 1
    assert model.predict(x, k, k)[0].shape == y.shape
    scales = np.array([2.0, 3.0, 4.0])
    offsets = np.array([4.0, -1.0, 8.0])
    transformed = RankOneGaussianBoostRegressor(
        n_estimators=8, min_samples_leaf=3, covariance_update_interval=2
    ).fit(x, y * scales + offsets, k)
    assert np.allclose(
        transformed.predict(x, k, k)[0], model.predict(x, k, k)[0] * scales + offsets, atol=2e-5
    )
    assert np.allclose(transformed.b_, model.b_ * scales[:, None] * scales[None, :], atol=2e-5)


def test_rank_one_rejects_incompatible_options_and_bad_kernel():
    with pytest.raises(ValueError):
        RankOneGaussianBoostRegressor(correlation_ridge=2.0)
    with pytest.raises(ValueError):
        RankOneGaussianBoostRegressor(diagonal_residual=False)
    x, y, k, _ = data()
    with pytest.raises(ValueError, match="unit diagonal"):
        RankOneGaussianBoostRegressor().fit(x, y, 2 * k)


@pytest.mark.parametrize("kernel_kind", ["tanimoto", "spike", "linear"])
def test_accepts_general_normalized_psd_kernels(kernel_kind):
    x, y, _, _ = data()
    rng = np.random.default_rng(19)
    if kernel_kind == "tanimoto":
        features = rng.integers(0, 2, size=(len(y), 12))
        k = TanimotoKernel().matrix(features, features, [0.0])
    elif kernel_kind == "spike":
        labels = np.arange(len(y)) // 3
        k = (labels[:, None] == labels[None, :]).astype(float)
    else:
        features = rng.normal(size=(len(y), 6))
        features /= np.linalg.norm(features, axis=1)[:, None]
        k = features @ features.T
    model = RankOneGaussianBoostRegressor(
        n_estimators=4, min_samples_leaf=3, covariance_update_interval=2
    ).fit(x, y, k)
    prediction, covariance = model.predict(x, k, k)
    assert np.all(np.isfinite(prediction))
    assert np.linalg.eigvalsh(covariance).min() > 0


def test_rank_one_output_permutation_prediction_equivalence():
    x, y, k, _ = data()
    settings = dict(n_estimators=4, min_samples_leaf=3, covariance_update_interval=2)
    normal = RankOneGaussianBoostRegressor(**settings).fit(x, y, k)
    reversed_model = RankOneGaussianBoostRegressor(**settings).fit(x, y[:, ::-1], k)
    assert np.allclose(normal.b_, reversed_model.b_[::-1, ::-1], atol=2e-5)
    assert np.allclose(
        normal.predict(x, k, k)[0], reversed_model.predict(x, k, k)[0][:, ::-1], atol=2e-5
    )
