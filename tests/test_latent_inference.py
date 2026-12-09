import numpy as np

from kdboost import (
    ExactGaussianInference,
    FisherLaplaceInference,
    GaussianResponseFamily,
    StudentTResponseFamily,
)
from kdboost.correlated_fisher_spatial import marginal_state_from_kernel


def _kernel(points, variance=0.7, lengthscale=0.3):
    distance = (points[:, None] - points[None, :]) ** 2
    return variance * np.exp(-0.5 * distance / lengthscale**2)


def test_exact_engine_is_identical_to_frozen_gaussian_marginal_state():
    points = np.linspace(0.0, 1.0, 8)
    kernel = _kernel(points)
    y = np.sin(points * 3.0)
    location = np.linspace(-0.1, 0.2, y.size)
    log_variance = np.linspace(-2.0, -0.7, y.size)
    frozen = marginal_state_from_kernel(y, location, log_variance, kernel)
    result = ExactGaussianInference().fit(
        GaussianResponseFamily(), y, location, log_variance, kernel
    )
    assert np.isclose(result.negative_log_marginal_likelihood, frozen.nll)
    assert np.allclose(result.latent_mode, kernel @ frozen.alpha, atol=2e-8)
    assert np.all(np.linalg.eigvalsh(result.latent_covariance) >= -1e-9)


def test_fisher_laplace_is_exact_for_gaussian_likelihood():
    points = np.linspace(0.0, 1.0, 7)
    kernel = _kernel(points)
    y = np.cos(points * 4.0)
    location = np.full(y.size, 0.1)
    log_variance = np.linspace(-1.5, -0.5, y.size)
    exact = ExactGaussianInference().fit(
        GaussianResponseFamily(), y, location, log_variance, kernel
    )
    approximate = FisherLaplaceInference().fit(
        GaussianResponseFamily(), y, location, log_variance, kernel
    )
    assert approximate.converged
    assert np.isclose(
        approximate.negative_log_marginal_likelihood,
        exact.negative_log_marginal_likelihood,
        atol=2e-7,
    )
    assert np.allclose(approximate.latent_mode, exact.latent_mode, atol=2e-7)
    assert np.allclose(approximate.latent_covariance, exact.latent_covariance, atol=2e-7)


def test_student_t_engine_converges_to_gaussian_engine_as_nu_grows():
    points = np.linspace(0.0, 1.0, 9)
    kernel = _kernel(points, variance=0.4)
    y = np.sin(points * 2.0) + np.linspace(-0.2, 0.2, points.size)
    location = np.zeros(y.size)
    log_variance = np.full(y.size, np.log(0.3))
    exact = ExactGaussianInference().fit(
        GaussianResponseFamily(), y, location, log_variance, kernel
    )
    student = FisherLaplaceInference().fit(
        StudentTResponseFamily(1e6), y, location, log_variance, kernel
    )
    assert student.converged
    assert np.allclose(student.latent_mode, exact.latent_mode, atol=2e-5)
    assert np.allclose(student.latent_covariance, exact.latent_covariance, atol=2e-6)
    assert np.isclose(
        student.negative_log_marginal_likelihood,
        exact.negative_log_marginal_likelihood,
        atol=2e-5,
    )


def test_student_t_downweights_an_isolated_extreme_observation():
    points = np.linspace(0.0, 1.0, 10)
    kernel = _kernel(points, variance=0.15, lengthscale=0.12)
    y = np.zeros(10)
    y[5] = 8.0
    location = np.zeros(10)
    log_variance = np.full(10, np.log(0.2))
    gaussian = ExactGaussianInference().fit(
        GaussianResponseFamily(), y, location, log_variance, kernel
    )
    student = FisherLaplaceInference().fit(
        StudentTResponseFamily(4.0), y, location, log_variance, kernel
    )
    assert student.converged
    assert abs(student.latent_mode[5]) < 0.25 * abs(gaussian.latent_mode[5])


def test_latent_prediction_returns_psd_covariance_and_valid_moments():
    train = np.linspace(0.0, 1.0, 7)
    test = np.array([0.15, 0.55, 1.2])
    kernel = _kernel(train)
    cross = 0.7 * np.exp(-0.5 * (test[:, None] - train[None, :]) ** 2 / 0.3**2)
    test_kernel = _kernel(test)
    family = StudentTResponseFamily(5.0)
    result = FisherLaplaceInference().fit(
        family,
        np.sin(train),
        np.zeros(train.size),
        np.full(train.size, -1.0),
        kernel,
    )
    latent_mean, latent_covariance = result.latent_predictive(cross, test_kernel)
    assert latent_mean.shape == (3,)
    assert np.all(np.linalg.eigvalsh(latent_covariance) >= -1e-8)
    mean, variance = family.predictive_moments(
        np.zeros(3),
        np.full(3, -1.0),
        latent_mean,
        np.diag(latent_covariance),
    )
    assert mean.shape == variance.shape == (3,)
    assert np.all(variance > 0.0)


def test_adversarial_student_t_posterior_has_initialization_dependent_modes():
    engine = FisherLaplaceInference(max_iterations=2000, tolerance=1e-6)
    family = StudentTResponseFamily(2.1)
    arguments = (
        family,
        np.array([2.0]),
        np.array([0.0]),
        np.array([np.log(0.001)]),
        np.array([[0.1]]),
    )
    robust = engine.fit(*arguments, initial_latent=np.array([0.0]))
    observation_following = engine.fit(*arguments, initial_latent=np.array([2.5]))
    assert robust.converged and observation_following.converged
    assert robust.latent_mode[0] < 0.3
    assert observation_following.latent_mode[0] > 1.8
    assert robust.posterior_objective + 5.0 < observation_following.posterior_objective
