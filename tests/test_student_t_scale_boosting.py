import numpy as np

from kdboost import (
    FisherLaplaceDistributionalBoostRegressor,
    FisherLaplaceInference,
    GaussianResponseFamily,
    StudentTResponseFamily,
    fisher_laplace_scale_geometry,
)
from kdboost.correlated_fisher_spatial import (
    gradients_and_fisher,
    marginal_state_from_kernel,
)


def _rbf(points, variance=0.3, lengthscale=0.22):
    points = np.asarray(points, float).ravel()
    return variance * np.exp(-0.5 * (points[:, None] - points[None, :]) ** 2 / lengthscale**2)


def test_scale_gradient_matches_complete_objective_finite_difference():
    points = np.linspace(0.0, 1.0, 6)
    kernel = _rbf(points)
    y = np.array([-0.6, 0.2, 0.5, 1.7, 0.3, -0.4])
    mean = np.linspace(-0.2, 0.2, y.size)
    eta = np.linspace(-1.8, -0.8, y.size)
    family = StudentTResponseFamily(4.0)
    engine = FisherLaplaceInference(tolerance=1e-9)
    state = engine.fit(family, y, mean, eta, kernel)
    geometry = fisher_laplace_scale_geometry(family, state, y, mean, eta)
    direction = np.array([0.2, -0.1, 0.3, -0.25, 0.15, -0.2])
    step = 1e-5
    left = engine.fit(family, y, mean, eta - step * direction, kernel)
    right = engine.fit(family, y, mean, eta + step * direction, kernel)
    finite = (right.negative_log_marginal_likelihood - left.negative_log_marginal_likelihood) / (
        2.0 * step
    )
    assert np.isclose(finite, geometry.gradient @ direction, rtol=3e-4, atol=3e-5)


def test_gaussian_scale_geometry_matches_exact_correlated_geometry():
    points = np.linspace(0.0, 1.0, 7)
    kernel = _rbf(points)
    y = np.sin(4.0 * points)
    mean = np.full(y.size, 0.1)
    eta = np.linspace(-1.7, -0.7, y.size)
    family = GaussianResponseFamily()
    approximate = FisherLaplaceInference().fit(family, y, mean, eta, kernel)
    geometry = fisher_laplace_scale_geometry(family, approximate, y, mean, eta)
    exact_state = marginal_state_from_kernel(y, mean, eta, kernel)
    _, _, exact_gradient, exact_fisher = gradients_and_fisher(y, mean, eta, exact_state)
    assert np.allclose(geometry.gradient, exact_gradient, atol=2e-7)
    assert np.allclose(geometry.metric, exact_fisher, atol=2e-7)


def test_distributional_boosting_recovers_scale_order_and_decreases_objective():
    rng = np.random.default_rng(19)
    x = np.linspace(0.0, 1.0, 80)[:, None]
    mean = 0.5 * np.sin(2.0 * np.pi * x[:, 0])
    eta = np.where(x[:, 0] < 0.5, np.log(0.08), np.log(0.5))
    kernel = _rbf(x[:, 0], variance=0.1, lengthscale=0.1)
    latent = rng.multivariate_normal(np.zeros(x.shape[0]), kernel + 1e-9 * np.eye(x.shape[0]))
    noise = np.exp(0.5 * eta) * rng.standard_t(4.0, size=x.shape[0])
    y = mean + latent + noise
    model = FisherLaplaceDistributionalBoostRegressor(
        StudentTResponseFamily(4.0),
        n_estimators=20,
        learning_rate=0.08,
        scale_learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=8,
        max_abs_eta_update=0.08,
        random_state=2,
    ).fit(x, y, kernel, np.log(0.2))
    objectives = [row["negative_log_marginal_likelihood"] for row in model.history_]
    assert np.all(np.diff(objectives) < 0.0)
    assert len(model.scale_updates_) >= 1
    fitted_eta = model.tabular_log_variance(x)
    assert np.mean(fitted_eta[x[:, 0] >= 0.5]) > np.mean(fitted_eta[x[:, 0] < 0.5])
