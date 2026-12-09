import numpy as np
from scipy.special import expit

from kdboost import (
    DirichletGaussianKDBoostClassifier,
    ExactSoftmaxLaplaceInference,
    NativeSoftmaxKDBoostClassifier,
    PairwiseFisherLaplaceClassifier,
    softmax_marginal_geometry,
    softmax_score_fisher,
)


def toy_problem(seed=44):
    generator = np.random.default_rng(seed)
    x = np.vstack(
        [
            generator.normal((-1, 0), 0.2, (6, 2)),
            generator.normal((1, 0), 0.2, (6, 2)),
            generator.normal((0, 1), 0.2, (6, 2)),
        ]
    )
    y = np.repeat([0, 1, 2], 6)
    features = np.column_stack((x, np.ones(len(x))))
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    return x, y, features @ features.T


def test_softmax_score_and_fisher_match_finite_differences_and_are_psd():
    y = np.array([0, 2, 1])
    logits = np.array([[0.2, -0.3], [-0.1, 0.4], [0.6, 0.1]])
    probability, score, fisher = softmax_score_fisher(y, logits, 3)
    step = 1e-6
    numerical = np.empty_like(score)
    for i in range(3):
        for j in range(2):
            left, right = logits.copy(), logits.copy()
            left[i, j] -= step
            right[i, j] += step
            p_left = softmax_score_fisher(y, left, 3)[0]
            p_right = softmax_score_fisher(y, right, 3)[0]
            ll_left = np.log(p_left[np.arange(3), y]).sum()
            ll_right = np.log(p_right[np.arange(3), y]).sum()
            numerical[i, j] = (ll_right - ll_left) / (2 * step)
    np.testing.assert_allclose(score, numerical, rtol=1e-6, atol=1e-7)
    assert all(np.linalg.eigvalsh(block)[0] >= -1e-12 for block in fisher)
    np.testing.assert_allclose(probability.sum(axis=1), 1.0)


def test_softmax_binary_limit_is_logistic():
    logits = np.array([[-1.0], [0.0], [1.5]])
    probability, _, _ = softmax_score_fisher(np.array([0, 1, 0]), logits, 2)
    np.testing.assert_allclose(probability[:, 0], expit(logits[:, 0]))


def test_native_softmax_inference_and_geometry_are_finite_psd():
    x, y, kernel = toy_problem()
    mean = np.zeros((len(y), 2))
    state = ExactSoftmaxLaplaceInference(tolerance=1e-9).fit(y, mean, kernel)
    gradient, metric = softmax_marginal_geometry(state, y)
    assert state.converged
    assert gradient.shape == (len(y) * 2,)
    assert metric.shape == (len(y) * 2, len(y) * 2)
    assert np.linalg.eigvalsh(metric)[0] >= -1e-10


def test_native_vector_tree_classifier_runs_end_to_end():
    x, y, kernel = toy_problem()
    model = NativeSoftmaxKDBoostClassifier(
        n_estimators=2, max_depth=1, min_samples_leaf=3, random_state=3
    ).fit(x, y, kernel)
    probability = model.predict_proba(x, kernel, kernel)
    assert probability.shape == (len(y), 3)
    np.testing.assert_allclose(probability.sum(axis=1), 1.0)
    assert all(update.values.shape[1] == 2 for update in model.updates_)


def test_pairwise_classifier_couples_probabilities_to_simplex():
    x, y, kernel = toy_problem()
    model = PairwiseFisherLaplaceClassifier(
        n_estimators=1, max_depth=1, min_samples_leaf=3, random_state=4
    ).fit(x, y, kernel)
    probability = model.predict_proba(x, kernel, kernel)
    assert len(model.models_) == 3
    np.testing.assert_allclose(probability.sum(axis=1), 1.0)
    assert np.all(probability > 0.0)


def test_dirichlet_gaussian_classifier_runs_end_to_end():
    x, y, kernel = toy_problem()
    model = DirichletGaussianKDBoostClassifier(
        n_estimators=1, max_depth=1, min_samples_leaf=3, random_state=5
    ).fit(x, y, kernel)
    probability = model.predict_proba(x, kernel, kernel)
    assert probability.shape == (len(y), 3)
    np.testing.assert_allclose(probability.sum(axis=1), 1.0)
    assert np.all(probability > 0.0)


def test_softmax_whitened_mode_matches_original_stationarity_and_evidence():
    """Whitening preserves the latent objective and Laplace determinant."""
    from scipy.linalg import block_diag

    _, y, kernel = toy_problem()
    kernel = kernel + 0.2 * np.eye(len(y))
    mean = np.full((len(y), 2), 0.15)
    state = ExactSoftmaxLaplaceInference(tolerance=1e-10).fit(y, mean, kernel)
    assert state.converged
    _, score, blocks = softmax_score_fisher(y, mean + state.latent_mode, 3)
    precision = np.kron(state.kernel_precision, np.eye(2))
    flat = state.latent_mode.ravel()
    np.testing.assert_allclose(precision @ flat, score.ravel(), atol=1e-8)
    hessian = precision + block_diag(*blocks)
    np.testing.assert_allclose(hessian @ state.latent_covariance, np.eye(len(flat)), atol=1e-8)
    objective = -np.log(state.probability[np.arange(len(y)), y]).sum()
    objective += 0.5 * flat @ precision @ flat
    evidence = objective + np.linalg.slogdet(state.kernel)[1]
    evidence += 0.5 * np.linalg.slogdet(hessian)[1]
    np.testing.assert_allclose(state.negative_log_marginal_likelihood, evidence, atol=1e-9)
