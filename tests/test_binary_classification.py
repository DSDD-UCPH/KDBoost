import numpy as np
from scipy.special import expit

from kdboost import (
    BernoulliResponseFamily,
    FisherLaplaceBinaryClassifier,
    FisherLaplaceInference,
    fisher_laplace_mean_geometry,
)


def test_bernoulli_score_and_fisher_match_finite_difference():
    family = BernoulliResponseFamily()
    y = np.array([0.0, 1.0, 1.0])
    location = np.array([-1.2, 0.1, 1.4])
    eta = np.zeros(3)
    step = 1e-6
    numerical = np.empty(3)
    for index in range(3):
        left, right = location.copy(), location.copy()
        left[index] -= step
        right[index] += step
        numerical[index] = (
            family.log_likelihood(y, right, eta).sum() - family.log_likelihood(y, left, eta).sum()
        ) / (2.0 * step)
    np.testing.assert_allclose(
        family.score(y, location, eta).location, numerical, rtol=1e-6, atol=1e-7
    )
    expected = expit(location) * (1.0 - expit(location))
    np.testing.assert_allclose(family.expected_fisher(location, eta).location_location, expected)


def test_binary_kdboost_runs_end_to_end():
    generator = np.random.default_rng(8)
    x = generator.normal(size=(28, 2))
    y = (x[:, 0] + 0.35 * x[:, 1] > 0.0).astype(int)
    raw_kernel = x @ x.T
    norms = np.sqrt(np.maximum(np.diag(raw_kernel), 1e-12))
    kernel = raw_kernel / norms[:, None] / norms[None, :]
    model = FisherLaplaceBinaryClassifier(
        n_estimators=2,
        learning_rate=0.05,
        max_depth=1,
        min_samples_leaf=4,
        split_search="proposal",
        random_state=8,
    ).fit(x, y, kernel)
    probabilities = model.predict_proba(x, kernel, kernel)
    plugin = model.predict_plugin_proba(x, kernel, kernel)
    latent_mean, latent_variance = model.predict_latent_moments(kernel, kernel)
    assert probabilities.shape == (28, 2)
    assert plugin.shape == (28, 2)
    assert np.all((probabilities > 0.0) & (probabilities < 1.0))
    assert np.all((plugin > 0.0) & (plugin < 1.0))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert latent_mean.shape == latent_variance.shape == (28,)
    assert np.all(latent_variance >= 0.0)
    assert np.isfinite(model.latent_state_.negative_log_marginal_likelihood)


def test_bernoulli_laplace_mean_gradient_matches_finite_difference():
    generator = np.random.default_rng(19)
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    mean = np.array([-0.4, 0.2, -0.1, 0.5, 0.3])
    features = generator.normal(size=(y.size, 3))
    kernel = 0.35 * features @ features.T + 0.2 * np.eye(y.size)
    eta = np.zeros(y.size)
    family = BernoulliResponseFamily()
    inference = FisherLaplaceInference(tolerance=1e-11)
    state = inference.fit(family, y, mean, eta, kernel)
    analytic = fisher_laplace_mean_geometry(family, state, y, mean, eta).gradient

    step = 2e-5
    numerical = np.empty(y.size)
    for index in range(y.size):
        left = mean.copy()
        left[index] -= step
        right = mean.copy()
        right[index] += step
        left_value = inference.fit(
            family,
            y,
            left,
            eta,
            kernel,
            initial_latent=state.latent_mode,
        ).negative_log_marginal_likelihood
        right_value = inference.fit(
            family,
            y,
            right,
            eta,
            kernel,
            initial_latent=state.latent_mode,
        ).negative_log_marginal_likelihood
        numerical[index] = (right_value - left_value) / (2.0 * step)

    np.testing.assert_allclose(analytic, numerical, rtol=2e-4, atol=2e-5)


def test_bernoulli_mean_metric_is_symmetric_positive_semidefinite():
    y = np.array([0.0, 1.0, 0.0, 1.0])
    mean = np.array([-0.2, 0.1, 0.3, -0.1])
    kernel = 0.4 * np.ones((4, 4)) + 0.3 * np.eye(4)
    eta = np.zeros(4)
    family = BernoulliResponseFamily()
    state = FisherLaplaceInference(tolerance=1e-10).fit(family, y, mean, eta, kernel)
    metric = fisher_laplace_mean_geometry(family, state, y, mean, eta).metric
    np.testing.assert_allclose(metric, metric.T, atol=1e-12)
    assert np.linalg.eigvalsh(metric)[0] >= -1e-12
