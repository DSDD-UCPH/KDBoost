import numpy as np

from kdboost import (
    ProbabilisticLeafGaussianRefit,
    RBFKernel,
    CorrelatedNaturalGradientRegressor,
    leaf_basis,
)


class FrozenTree:
    def __init__(self, leaves):
        self.leaves = np.asarray(leaves)

    def apply(self, x):
        return self.leaves[np.asarray(x)[:, 0].astype(int)]


class Update:
    def __init__(self, leaves, ids):
        self.tree = FrozenTree(leaves)
        self.leaf_ids = np.asarray(ids)


def problem():
    rng = np.random.default_rng(32)
    n = 9
    s = np.linspace(0, 1, n)[:, None]
    z = np.column_stack([np.arange(n) < 4, np.arange(n) >= 4]).astype(float)
    kernel = RBFKernel()
    parameters = np.log([0.25, 0.2])
    noise = np.linspace(0.1, 0.25, n)
    y = 0.7 * z[:, 0] - 0.3 * z[:, 1] + rng.normal(size=n) * np.sqrt(noise)
    return y, z, s, kernel, parameters, noise


def test_hyperparameter_gradients_match_finite_differences():
    y, z, s, kernel, parameters, noise = problem()
    model = ProbabilisticLeafGaussianRefit(max_iterations=10).fit(
        y, 0.0, z, s, kernel, parameters, noise, initial_log_leaf_variance=-1.0
    )
    point = np.concatenate([[-1.0], parameters, [0.1]])
    _, gradient = model.objective_and_gradient_(point)
    for index in range(len(point)):
        left, right = point.copy(), point.copy()
        left[index] -= 1e-5
        right[index] += 1e-5
        finite = (
            model.objective_and_gradient_(right)[0] - model.objective_and_gradient_(left)[0]
        ) / 2e-5
        assert np.isclose(gradient[index], finite, rtol=2e-5, atol=2e-6)


def test_posterior_leaf_coefficients_match_direct_joint_gaussian():
    y, z, s, kernel, parameters, noise = problem()
    model = ProbabilisticLeafGaussianRefit(optimize_kernel=False, optimize_noise=False).fit(
        y, 0.0, z, s, kernel, parameters, noise, initial_log_leaf_variance=-1.0
    )
    tau = model.leaf_variance_
    k = kernel.matrix(s, s, parameters)
    c = k + np.diag(noise) + tau * z @ z.T + model.jitter * np.eye(len(y))
    precision = np.linalg.inv(c)
    mean, covariance = model.posterior_leaf_coefficients()
    assert np.allclose(mean, tau * z.T @ precision @ y)
    assert np.allclose(covariance, tau * np.eye(z.shape[1]) - tau**2 * z.T @ precision @ z)


def test_prediction_matches_augmented_covariance_and_is_psd():
    y, z, s, kernel, parameters, noise = problem()
    model = ProbabilisticLeafGaussianRefit(optimize_kernel=False, optimize_noise=False).fit(
        y, 0.2, z, s, kernel, parameters, noise
    )
    zt = z[:3]
    st = np.array([[0.05], [0.4], [0.95]])
    nt = np.array([0.11, 0.16, 0.2])
    mean, covariance = model.predict_joint(zt, st, nt)
    tau = model.leaf_variance_
    cross = kernel.matrix(st, s, parameters) + tau * zt @ z.T
    test = kernel.matrix(st, st, parameters) + tau * zt @ zt.T
    expected_mean = 0.2 + cross @ np.linalg.solve(model.state_.covariance, y - 0.2)
    expected_cov = test - cross @ np.linalg.solve(model.state_.covariance, cross.T) + np.diag(nt)
    assert np.allclose(mean, expected_mean)
    assert np.allclose(covariance, expected_cov)
    assert np.linalg.eigvalsh(covariance).min() > 0
    fixed_mean, fixed_covariance = model.predict_joint(zt, st, nt, include_leaf_uncertainty=False)
    gp_cross = kernel.matrix(st, s, parameters)
    gp_test = kernel.matrix(st, st, parameters)
    beta, _ = model.posterior_leaf_coefficients()
    v0 = kernel.matrix(s, s, parameters) + np.diag(noise) + model.jitter * np.eye(len(y))
    alpha0 = np.linalg.solve(v0, y - 0.2 - z @ beta)
    assert np.allclose(fixed_mean, mean)
    assert np.allclose(fixed_mean, 0.2 + zt @ beta + gp_cross @ alpha0)
    assert np.allclose(
        fixed_covariance, gp_test - gp_cross @ np.linalg.solve(v0, gp_cross.T) + np.diag(nt)
    )
    assert np.linalg.eigvalsh(covariance - fixed_covariance).min() >= -1e-9
    decomposition = model.predictive_variance_decomposition(zt, st, nt)
    assert np.allclose(decomposition["total"], np.diag(covariance))
    assert np.all(decomposition["leaf"] >= -1e-10)
    assert np.all(decomposition["gp"] >= -1e-10)


def test_leaf_basis_and_estimator_adapter_end_to_end():
    x = np.arange(8)[:, None]
    updates = [
        Update([2, 2, 5, 5, 2, 5, 8, 8], [2, 5, 8]),
        Update([3, 3, 3, 7, 7, 7, 7, 3], [3, 7]),
    ]
    z = leaf_basis(updates, x)
    assert z.shape == (8, 5)
    assert np.all(z.sum(axis=1) == 2)

    rng = np.random.default_rng(45)
    n = 35
    x = rng.uniform(size=(n, 2))
    s = rng.uniform(size=(n, 2))
    k = np.exp(-0.5 * np.sum((s[:, None] - s[None, :]) ** 2, axis=2) / 0.2**2)
    y = np.sin(4 * x[:, 0]) + rng.multivariate_normal(np.zeros(n), 0.2 * k + 0.15 * np.eye(n))
    estimator = CorrelatedNaturalGradientRegressor(
        n_estimators=6,
        max_depth=2,
        min_samples_leaf=4,
        update_strategy="noncyclic",
        max_scale_updates=0,
        fit_kernel=False,
    ).fit(x, s, y, init_log_gp_variance=np.log(0.2), init_log_lengthscale=np.log(0.2))
    refit = ProbabilisticLeafGaussianRefit.from_estimator(estimator, max_iterations=20)
    mean, covariance = refit.predict_from_estimator(estimator, x, s)
    assert mean.shape == (n,)
    assert covariance.shape == (n, n)
    assert np.linalg.eigvalsh(covariance).min() > 0
    assert refit.posterior_leaf_coefficients()[0].shape == (
        sum(len(u.leaf_ids) for u in estimator.mu_updates_),
    )


def test_rejects_empty_basis():
    y, z, s, kernel, parameters, noise = problem()
    try:
        ProbabilisticLeafGaussianRefit().fit(y, 0.0, z[:, :0], s, kernel, parameters, noise)
    except ValueError as error:
        assert "nonempty" in str(error)
    else:
        raise AssertionError("empty basis was accepted")
