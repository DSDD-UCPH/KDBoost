import numpy as np
import pytest

from kdboost import (
    MultivariateGaussianEngine,
    MultivariateGaussianBoostRegressor,
    NoiseWeightedWaveformKernel,
    fit_output_covariances,
    ExactGaussianInference,
    GaussianResponseFamily,
)
from kdboost.multivariate_gaussian import covariance_parameters, covariance_from_parameters
from kdboost.correlated_fisher_spatial import marginal_state_from_kernel, fisher_project


def problem(n=12):
    rng = np.random.default_rng(73)
    points = np.linspace(0.0, 1.0, n)
    kernel = np.exp(-0.5 * ((points[:, None] - points[None, :]) / 0.2) ** 2)
    mean = np.column_stack([np.sin(5 * points), np.cos(3 * points)])
    b = np.array([[0.5, 0.3], [0.3, 0.8]])
    r = np.array([[0.2, -0.03], [-0.03, 0.3]])
    y = mean + rng.multivariate_normal(
        np.zeros(n * 2), np.kron(kernel, b) + np.kron(np.eye(n), r)
    ).reshape(n, 2)
    return points[:, None], y, mean, kernel, b, r


def test_dense_and_structured_exact_agreement():
    _, y, mean, k, b, r = problem()
    dense = MultivariateGaussianEngine(k, solver="dense").condition(y, mean, b, r)
    structured = MultivariateGaussianEngine(k).condition(y, mean, b, r)
    assert np.allclose(dense.solve(np.eye(y.size)), structured.solve(np.eye(y.size)), atol=1e-10)
    assert np.isclose(
        dense.negative_log_marginal_likelihood,
        structured.negative_log_marginal_likelihood,
        atol=1e-10,
    )
    for left, right in zip(dense.latent_posterior(), structured.latent_posterior()):
        assert np.allclose(left, right, atol=1e-10)
    for left, right in zip(dense.predict(mean, k, k), structured.predict(mean, k, k)):
        assert np.allclose(left, right, atol=1e-10)


def test_q1_matches_production_gaussian_and_exact_posterior_prediction():
    _, y, mean, k, _, _ = problem()
    y, mean = y[:, :1], mean[:, :1]
    b, r, jitter = 0.7, 0.2, 1e-8
    state = MultivariateGaussianEngine(k, jitter=jitter).condition(y, mean, [[b]], [[r]])
    frozen = marginal_state_from_kernel(
        y[:, 0], mean[:, 0], np.full(len(y), np.log(r)), b * k, jitter=jitter
    )
    assert np.isclose(state.negative_log_marginal_likelihood, frozen.nll, atol=1e-10)
    assert np.allclose(state.mean_gradient[:, 0], -frozen.alpha, atol=1e-10)
    # ExactGaussianInference puts jitter in K; set it to zero and explicitly
    # add numerical jitter to observation variance to compare the same model.
    exact = ExactGaussianInference(jitter=0).fit(
        GaussianResponseFamily(), y[:, 0], mean[:, 0], np.full(len(y), np.log(r + jitter)), b * k
    )
    latent_mean, latent_cov = state.latent_posterior()
    assert np.allclose(latent_mean[:, 0], exact.latent_mode, atol=1e-8)
    assert np.allclose(latent_cov, exact.latent_covariance, atol=1e-8)
    predicted_mean, predicted_cov = state.predict(mean, k, k)
    assert np.allclose(predicted_mean[:, 0], mean[:, 0] + exact.latent_mode, atol=1e-8)
    assert np.allclose(predicted_cov, exact.latent_covariance + r * np.eye(len(y)), atol=1e-8)
    # Same fixed-partition Fisher projection as the frozen Gaussian engine.
    z = np.eye(len(y))[:, ::2]
    _, expected, _ = fisher_project(-frozen.alpha, frozen.precision, z, 0.01)
    _, actual, _ = fisher_project(
        -z.T @ state.alpha, z.T @ state.solve(z), np.eye(z.shape[1]), 0.01
    )
    assert np.allclose(actual, expected, atol=1e-10)


def test_all_cholesky_covariance_derivatives_and_likelihood_gradients():
    _, y, mean, k, b, r = problem()
    engine = MultivariateGaussianEngine(k)
    parameters = np.concatenate([covariance_parameters(b), covariance_parameters(r)])
    size = len(parameters) // 2
    b, db = covariance_from_parameters(parameters[:size], 2)
    r, dr = covariance_from_parameters(parameters[size:], 2)
    state = engine.condition(y, mean, b, r)
    gradient = state.covariance_gradient(db, dr)
    for index in range(len(parameters)):
        left, right = parameters.copy(), parameters.copy()
        left[index] -= 1e-5
        right[index] += 1e-5
        bl, _ = covariance_from_parameters(left[:size], 2)
        br, _ = covariance_from_parameters(right[:size], 2)
        rl, _ = covariance_from_parameters(left[size:], 2)
        rr, _ = covariance_from_parameters(right[size:], 2)
        derivative = (br - bl) / (2e-5) if index < size else (rr - rl) / (2e-5)
        assert np.allclose(derivative, db[index] if index < size else dr[index - size], atol=1e-9)
        finite = (
            engine.condition(y, mean, br, rr).negative_log_marginal_likelihood
            - engine.condition(y, mean, bl, rl).negative_log_marginal_likelihood
        ) / (2e-5)
        assert np.isclose(gradient[index], finite, atol=1e-7, rtol=1e-6)


def test_mean_gradient_finite_difference():
    _, y, mean, k, b, r = problem()
    engine = MultivariateGaussianEngine(k)
    direction = np.random.default_rng(6).normal(size=mean.shape)
    state = engine.condition(y, mean, b, r)
    finite = (
        engine.condition(y, mean + 1e-5 * direction, b, r).negative_log_marginal_likelihood
        - engine.condition(y, mean - 1e-5 * direction, b, r).negative_log_marginal_likelihood
    ) / (2e-5)
    assert np.isclose(finite, np.sum(state.mean_gradient * direction), atol=1e-7)


def test_diagonal_limit_matches_separate_gaussian_models():
    x, y, mean, k, _, _ = problem()
    b, r = np.diag([0.5, 0.8]), np.diag([0.2, 0.3])
    joint = MultivariateGaussianEngine(k).condition(y, mean, b, r)
    joint_mean, joint_cov = joint.predict(mean, k, k)
    nll = 0.0
    for output in range(2):
        single = MultivariateGaussianEngine(k).condition(
            y[:, output : output + 1],
            mean[:, output : output + 1],
            b[output : output + 1, output : output + 1],
            r[output : output + 1, output : output + 1],
        )
        single_mean, single_cov = single.predict(mean[:, output : output + 1], k, k)
        assert np.allclose(joint_mean[:, output], single_mean[:, 0])
        assert np.allclose(joint_cov[output::2, output::2], single_cov)
        nll += single.negative_log_marginal_likelihood
    assert np.isclose(joint.negative_log_marginal_likelihood, nll)
    assert np.allclose(joint_cov[::2, 1::2], 0)
    settings = dict(n_estimators=4, min_samples_leaf=2)
    model = MultivariateGaussianBoostRegressor(**settings).fit(x, y, k, b, r)
    for output in range(2):
        single = MultivariateGaussianBoostRegressor(**settings).fit(
            x,
            y[:, output : output + 1],
            k,
            b[output : output + 1, output : output + 1],
            r[output : output + 1, output : output + 1],
        )
        assert np.allclose(model.tabular_mean(x)[:, output], single.tabular_mean(x)[:, 0])


def test_covariance_fitting_is_psd_and_improves_nll():
    _, y, mean, k, _, _ = problem(25)
    engine = MultivariateGaussianEngine(k)
    initial = engine.condition(y, mean, np.eye(2), np.eye(2))
    fitted = fit_output_covariances(engine, y, mean, np.eye(2), np.eye(2))
    assert fitted.state.negative_log_marginal_likelihood < initial.negative_log_marginal_likelihood
    assert np.linalg.eigvalsh(fitted.b).min() > 0
    assert np.linalg.eigvalsh(fitted.r).min() > 0
    _, covariance = fitted.state.predict(mean, k, k)
    assert np.linalg.eigvalsh(covariance).min() > 0


def test_output_permutation_equivariance_joint_tree_projection():
    x, y, _, k, b, r = problem(24)
    settings = dict(n_estimators=6, min_samples_leaf=3)
    normal = MultivariateGaussianBoostRegressor(**settings).fit(x, y, k, b, r)
    permuted = MultivariateGaussianBoostRegressor(**settings).fit(
        x, y[:, ::-1], k, b[::-1, ::-1], r[::-1, ::-1]
    )
    predicted, covariance = normal.predict(x, k, k)
    reordered, reordered_cov = permuted.predict(x, k, k)
    permutation = np.arange(y.size).reshape(-1, 2)[:, ::-1].ravel()
    assert np.allclose(predicted, reordered[:, ::-1], atol=1e-10)
    assert np.allclose(covariance, reordered_cov[np.ix_(permutation, permutation)], atol=1e-10)
    assert np.all(
        np.diff([row["negative_log_marginal_likelihood"] for row in normal.history_]) <= 1e-10
    )


def test_learned_covariances_boosting_smoke():
    x, y, _, k, b, r = problem(24)
    model = MultivariateGaussianBoostRegressor(
        n_estimators=6, min_samples_leaf=3, fit_covariances=True, covariance_update_interval=2
    ).fit(x, y, k, b, r)
    assert np.all(
        np.diff([row["negative_log_marginal_likelihood"] for row in model.history_]) <= 1e-9
    )
    assert np.linalg.eigvalsh(model.b_).min() > 0
    assert np.all(np.isfinite(model.predict(x, k, k)[0]))


def test_waveform_kernel_complex_psd_normalized_and_no_amplitude():
    rng = np.random.default_rng(7)
    waves = rng.normal(size=(8, 5)) + 1j * rng.normal(size=(8, 5))
    kernel = NoiseWeightedWaveformKernel(np.linspace(0.2, 2, 5))
    gram = kernel.matrix(waves, waves)
    assert np.allclose(np.diag(gram), 1)
    assert np.linalg.eigvalsh(gram).min() >= -1e-10
    assert np.allclose(kernel.matrix(waves[:3], waves[3:]), gram[:3, 3:])
    assert kernel.derivatives(waves).shape == (0, 8, 8)
    assert len(kernel.initial_parameters()) == 0
    with pytest.raises(ValueError):
        kernel.matrix(np.zeros((2, 5)), np.zeros((2, 5)))
    with pytest.raises(ValueError):
        NoiseWeightedWaveformKernel([1, -1])


def test_invalid_gram_and_amplitude_rejected():
    with pytest.raises(ValueError, match="PSD"):
        MultivariateGaussianEngine([[1, 2], [2, 1]])
    with pytest.raises(ValueError, match="unit diagonal"):
        MultivariateGaussianEngine(2 * np.eye(2))
    state = MultivariateGaussianEngine(np.eye(2)).condition(
        np.zeros((2, 1)), np.zeros((2, 1)), [[1]], [[1]]
    )
    with pytest.raises(ValueError, match="PSD"):
        state.predict(np.zeros((1, 1)), np.array([[2, 2]]), np.ones((1, 1)))


def test_no_waveform_limit():
    _, y, mean, k, _, r = problem()
    state = MultivariateGaussianEngine(k).condition(y, mean, np.zeros((2, 2)), r)
    predicted, covariance = state.predict(mean, k, k)
    assert np.allclose(predicted, mean)
    assert np.allclose(covariance, np.kron(np.eye(len(y)), r))


def test_fitted_covariance_output_permutation_and_diagonal_factorization():
    _, y, mean, k, _, _ = problem(30)
    engine = MultivariateGaussianEngine(k)
    fitted = fit_output_covariances(engine, y, mean, np.eye(2), np.eye(2), max_iterations=200)
    permuted = fit_output_covariances(
        engine, y[:, ::-1], mean[:, ::-1], np.eye(2), np.eye(2), max_iterations=200
    )
    assert np.allclose(fitted.b, permuted.b[::-1, ::-1], atol=2e-4)
    assert np.allclose(fitted.r, permuted.r[::-1, ::-1], atol=2e-4)
    diagonal = fit_output_covariances(
        engine, y, mean, np.eye(2), np.eye(2), diagonal=True, max_iterations=200
    )
    for output in range(2):
        single = fit_output_covariances(
            engine,
            y[:, output : output + 1],
            mean[:, output : output + 1],
            np.ones((1, 1)),
            np.ones((1, 1)),
            max_iterations=200,
        )
        assert np.isclose(diagonal.b[output, output], single.b[0, 0], atol=2e-4)
        assert np.isclose(diagonal.r[output, output], single.r[0, 0], atol=2e-4)


def test_shared_latent_structure_reduces_expected_prediction_error():
    # Under the correctly specified Gaussian model, posterior variance is
    # expected squared latent prediction error. Correlated, low-noise output
    # observations should help the high-noise output (not just improve training NLL).
    _, y, mean, k, _, _ = problem(20)
    b = np.array([[0.5, 0.45], [0.45, 0.5]])
    r = np.diag([0.03, 0.8])
    engine = MultivariateGaussianEngine(k)
    joint = engine.condition(y, mean, b, r).latent_posterior()[1]
    independent = engine.condition(y, mean, np.diag(np.diag(b)), r).latent_posterior()[1]
    assert np.mean(np.diag(joint)[1::2]) < 0.75 * np.mean(np.diag(independent)[1::2])


def test_identity_kernel_cannot_identify_b_versus_r():
    _, y, mean, _, b, r = problem()
    engine = MultivariateGaussianEngine(np.eye(len(y)))
    first = engine.condition(y, mean, b, r)
    second = engine.condition(y, mean, b + 0.05 * np.eye(2), r - 0.05 * np.eye(2))
    assert np.isclose(
        first.negative_log_marginal_likelihood, second.negative_log_marginal_likelihood
    )
    assert np.allclose(first.solve(np.eye(y.size)), second.solve(np.eye(y.size)))
