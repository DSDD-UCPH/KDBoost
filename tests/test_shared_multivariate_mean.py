import numpy as np
import pytest

from kdboost import MultivariateGaussianBoostRegressor, MultivariateGaussianEngine
from kdboost.correlated_fisher_spatial import membership_matrix


def problem():
    x = np.linspace(-1, 1, 32)[:, None]
    y = np.column_stack([np.where(x[:, 0] > 0, 1.0, -1.0), np.sin(4 * x[:, 0])])
    k = np.exp(-(((x - x.T) / 0.4) ** 2))
    b = np.array([[0.6, 0.2], [0.2, 0.5]])
    r = np.array([[0.2, -0.04], [-0.04, 0.3]])
    return x, y, k, b, r


def test_shared_leaf_values_match_dense_correlated_normal_equations():
    x, y, k, b, r = problem()
    model = MultivariateGaussianBoostRegressor(
        n_estimators=1, mean_structure="shared", min_samples_leaf=4, reg_lambda=0.03
    ).fit(x, y, k, b, r)
    updates = model.updates_[0]
    assert updates[0].tree is updates[1].tree
    membership, _ = membership_matrix(updates[0].tree.apply(x))
    # Production coefficients are output-major; dense reference is leaf-major.
    z = np.kron(membership, np.eye(2))
    state = MultivariateGaussianEngine(k, solver="dense").condition(
        y, np.broadcast_to(y.mean(axis=0), y.shape), b, r
    )
    values = np.linalg.solve(z.T @ state.solve(z) + 0.03 * np.eye(z.shape[1]), z.T @ state.alpha)
    expected = y.mean(axis=0) + model.learning_rate * (z @ values).reshape(y.shape)
    np.testing.assert_allclose(model.tabular_mean(x), expected, atol=1e-10)
    assert model.state_.negative_log_marginal_likelihood < state.negative_log_marginal_likelihood


def test_shared_output_permutation_and_scalar_equivalence():
    x, y, k, b, r = problem()
    settings = dict(n_estimators=5, min_samples_leaf=4)
    original = MultivariateGaussianBoostRegressor(**settings, mean_structure="shared").fit(
        x, y, k, b, r
    )
    perm = [1, 0]
    swapped = MultivariateGaussianBoostRegressor(**settings, mean_structure="shared").fit(
        x, y[:, perm], k, b[np.ix_(perm, perm)], r[np.ix_(perm, perm)]
    )
    np.testing.assert_allclose(
        original.tabular_mean(x)[:, perm], swapped.tabular_mean(x), atol=1e-10
    )
    means = []
    for structure in ["shared", "separate"]:
        model = MultivariateGaussianBoostRegressor(**settings, mean_structure=structure).fit(
            x, y[:, :1], k, b[:1, :1], r[:1, :1]
        )
        means.append(model.tabular_mean(x))
    np.testing.assert_allclose(*means, atol=1e-10)
    predicted, covariance = original.predict(x, k, k)
    assert predicted.shape == y.shape
    assert np.linalg.eigvalsh(covariance).min() > 0


def test_invalid_mean_structure():
    with pytest.raises(ValueError, match="mean_structure"):
        MultivariateGaussianBoostRegressor(mean_structure="unknown")
