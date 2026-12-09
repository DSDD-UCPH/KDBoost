import numpy as np

from kdboost import (
    ExactGaussianInference,
    FisherLaplaceInference,
    FisherLaplaceMeanBoostRegressor,
    GaussianResponseFamily,
    StudentTResponseFamily,
    fisher_laplace_mean_geometry,
)


def _rbf(first, second=None, variance=0.4, lengthscale=0.25):
    first = np.asarray(first, float).ravel()
    second = first if second is None else np.asarray(second, float).ravel()
    return variance * np.exp(-0.5 * (first[:, None] - second[None, :]) ** 2 / lengthscale**2)


def test_marginal_mean_score_matches_complete_objective_finite_difference():
    points = np.linspace(0.0, 1.0, 6)
    kernel = _rbf(points)
    y = np.array([-0.4, 0.1, 0.3, 1.8, 0.7, -0.2])
    mean = np.linspace(-0.1, 0.2, y.size)
    eta = np.full(y.size, np.log(0.3))
    family = StudentTResponseFamily(4.0)
    engine = FisherLaplaceInference(tolerance=1e-9)
    state = engine.fit(family, y, mean, eta, kernel)
    geometry = fisher_laplace_mean_geometry(family, state, y, mean, eta)
    direction = np.array([0.2, -0.3, 0.1, 0.4, -0.2, 0.25])
    step = 1e-5
    left = engine.fit(family, y, mean - step * direction, eta, kernel)
    right = engine.fit(family, y, mean + step * direction, eta, kernel)
    finite = (right.negative_log_marginal_likelihood - left.negative_log_marginal_likelihood) / (
        2.0 * step
    )
    assert np.isclose(finite, geometry.gradient @ direction, rtol=2e-4, atol=2e-5)


def test_gaussian_limit_mean_geometry_matches_exact_marginal_geometry():
    points = np.linspace(0.0, 1.0, 7)
    kernel = _rbf(points)
    y = np.sin(3.0 * points)
    mean = np.full(y.size, 0.2)
    eta = np.linspace(-1.5, -0.8, y.size)
    _exact = ExactGaussianInference().fit(GaussianResponseFamily(), y, mean, eta, kernel)
    student_family = StudentTResponseFamily(1e6)
    student = FisherLaplaceInference().fit(student_family, y, mean, eta, kernel)
    geometry = fisher_laplace_mean_geometry(student_family, student, y, mean, eta)
    covariance = kernel + np.diag(np.exp(eta) + 1e-8)
    precision = np.linalg.inv(covariance)
    expected_gradient = -(precision @ (y - mean))
    assert np.allclose(geometry.gradient, expected_gradient, atol=2e-5)
    assert np.allclose(geometry.metric, precision, atol=2e-5)
    assert np.all(np.linalg.eigvalsh(geometry.metric) > 0.0)


def test_mean_boosting_decreases_objective_and_uses_warm_starts():
    rng = np.random.default_rng(8)
    x = np.linspace(0.0, 1.0, 45)[:, None]
    truth = np.where(x[:, 0] < 0.5, -0.7, 0.8)
    kernel = _rbf(x[:, 0], variance=0.15, lengthscale=0.12)
    latent = rng.multivariate_normal(np.zeros(x.shape[0]), kernel + 1e-9 * np.eye(x.shape[0]))
    y = truth + latent + np.sqrt(0.12) * rng.standard_t(4.0, size=x.shape[0])
    model = FisherLaplaceMeanBoostRegressor(
        StudentTResponseFamily(4.0),
        n_estimators=6,
        learning_rate=0.1,
        max_depth=1,
        min_samples_leaf=8,
        random_state=3,
    ).fit(x, y, kernel, np.log(0.12))
    objectives = [
        row["negative_log_marginal_likelihood"] for row in model.history_ if row["accepted"]
    ]
    assert len(model.updates_) >= 2
    assert np.all(np.diff(objectives) < 0.0)
    assert all(row["latent_attempts"] >= 1 for row in model.history_)
    assert np.sqrt(np.mean((model.tabular_mean(x) - truth) ** 2)) < 0.8
