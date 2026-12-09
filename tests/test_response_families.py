import numpy as np
from scipy.stats import t

from kdboost import GaussianResponseFamily, StudentTResponseFamily


def _finite_difference(function, point, index, step=1e-6):
    left = point.copy()
    right = point.copy()
    left[index] -= step
    right[index] += step
    return (function(right) - function(left)) / (2.0 * step)


def test_student_t_log_likelihood_matches_scipy_parameterization():
    family = StudentTResponseFamily(5.0)
    y = np.array([-1.2, 0.3, 2.1])
    location = np.array([-0.7, 0.0, 1.4])
    log_variance = np.log(np.array([0.4, 1.2, 2.0]))
    expected = t.logpdf(y, df=5.0, loc=location, scale=np.exp(0.5 * log_variance))
    assert np.allclose(family.log_likelihood(y, location, log_variance), expected)


def test_family_scores_match_finite_differences():
    y = np.array([-1.1, 0.4, 2.2])
    location = np.array([-0.2, 0.1, 1.3])
    log_variance = np.array([-0.8, 0.2, 0.7])
    for family in (GaussianResponseFamily(), StudentTResponseFamily(4.5)):
        score = family.score(y, location, log_variance)
        for index in range(y.size):
            location_derivative = _finite_difference(
                lambda value: family.log_likelihood(y, value, log_variance).sum(),
                location,
                index,
            )
            scale_derivative = _finite_difference(
                lambda value: family.log_likelihood(y, location, value).sum(),
                log_variance,
                index,
            )
            assert np.isclose(score.location[index], location_derivative, rtol=1e-5)
            assert np.isclose(score.log_variance[index], scale_derivative, rtol=1e-5)


def test_student_t_expected_fisher_is_positive_and_gaussian_limit_matches():
    log_variance = np.array([-1.0, 0.0, 0.7])
    location = np.zeros(3)
    gaussian = GaussianResponseFamily().expected_fisher(location, log_variance)
    student = StudentTResponseFamily(1e7).expected_fisher(location, log_variance)
    assert np.all(student.location_location > 0.0)
    assert np.all(student.log_variance_log_variance > 0.0)
    assert np.allclose(student.location_location, gaussian.location_location, rtol=1e-6)
    assert np.allclose(
        student.log_variance_log_variance,
        gaussian.log_variance_log_variance,
        rtol=1e-6,
    )


def test_student_t_predictive_variance_includes_latent_and_observation_terms():
    family = StudentTResponseFamily(5.0)
    mean, variance = family.predictive_moments(
        np.array([1.0]),
        np.log(np.array([0.6])),
        np.array([0.2]),
        np.array([0.3]),
    )
    assert np.allclose(mean, [1.2])
    assert np.allclose(variance, [0.3 + 0.6 * 5.0 / 3.0])


def test_student_t_observed_location_curvature_can_be_negative_but_fisher_is_positive():
    family = StudentTResponseFamily(2.1)
    observed = family.observed_information(
        np.array([2.0]), np.array([0.0]), np.log(np.array([0.001]))
    )
    fisher = family.expected_fisher(np.array([0.0]), np.log(np.array([0.001])))
    assert observed.location_location[0] < 0.0
    assert fisher.location_location[0] > 0.0
