import numpy as np

from kdboost import (
    FisherLaplaceDistributionalBoostRegressor,
    FisherLaplaceInference,
    GaussianResponseFamily,
    RBFKernel,
    StudentTResponseFamily,
    fisher_laplace_kernel_geometry,
    fisher_laplace_scale_geometry,
    optimize_fisher_laplace_kernel,
    profile_fisher_laplace_scale_geometry,
)
from kdboost.correlated_fisher_spatial import (
    gradients_and_fisher,
    kernel_gradient_and_fisher,
    marginal_state_from_kernel,
    profile_scale_geometry,
)


def _problem(n=9):
    x = np.linspace(0.0, 1.0, n)[:, None]
    y = np.sin(5.0 * x[:, 0]) + np.array([0.0, 0.1, -0.2, 0.05, 0.8, -0.1, 0.2, -0.05, 0.1])[:n]
    mean = np.zeros(n)
    eta = np.linspace(-1.7, -1.0, n)
    kernel = RBFKernel()
    parameters = np.array([np.log(0.25), np.log(0.22)])
    return x, y, mean, eta, kernel, parameters


def test_student_t_kernel_gradient_matches_finite_difference():
    x, y, mean, eta, kernel, parameters = _problem()
    family = StudentTResponseFamily(4.0)
    inference = FisherLaplaceInference(tolerance=1e-9)
    covariance = kernel.matrix(x, x, parameters)
    state = inference.fit(family, y, mean, eta, covariance)
    geometry = fisher_laplace_kernel_geometry(family, state, eta, kernel.derivatives(x, parameters))
    for index in range(parameters.size):
        step = 1e-5
        left = parameters.copy()
        left[index] -= step
        right = parameters.copy()
        right[index] += step
        left_value = inference.fit(
            family, y, mean, eta, kernel.matrix(x, x, left)
        ).negative_log_marginal_likelihood
        right_value = inference.fit(
            family, y, mean, eta, kernel.matrix(x, x, right)
        ).negative_log_marginal_likelihood
        finite = (right_value - left_value) / (2.0 * step)
        assert np.isclose(geometry.gradient[index], finite, rtol=5e-4, atol=5e-5)


def test_gaussian_kernel_and_profile_geometry_are_exact():
    x, y, mean, eta, kernel, parameters = _problem()
    derivatives = kernel.derivatives(x, parameters)
    covariance = kernel.matrix(x, x, parameters)
    family = GaussianResponseFamily()
    laplace = FisherLaplaceInference(tolerance=1e-10).fit(family, y, mean, eta, covariance)
    scale = fisher_laplace_scale_geometry(family, laplace, y, mean, eta)
    kernel_geometry = fisher_laplace_kernel_geometry(family, laplace, eta, derivatives)
    exact = marginal_state_from_kernel(y, mean, eta, covariance)
    _, _, grad_eta, fisher_eta = gradients_and_fisher(y, mean, eta, exact)
    grad_kernel, fisher_kernel, cross = kernel_gradient_and_fisher(eta, exact, derivatives)
    assert np.allclose(kernel_geometry.gradient, grad_kernel, atol=3e-7)
    assert np.allclose(kernel_geometry.metric, fisher_kernel, atol=3e-7)
    assert np.allclose(kernel_geometry.scale_cross, cross, atol=3e-7)
    actual = profile_fisher_laplace_scale_geometry(scale, kernel_geometry, 1e-4)
    expected_gradient, expected_metric = profile_scale_geometry(
        grad_eta, fisher_eta, grad_kernel, fisher_kernel, cross, ridge=1e-4
    )
    assert np.allclose(actual.gradient, expected_gradient, atol=3e-7)
    assert np.allclose(actual.metric, expected_metric, atol=3e-7)


def test_kernel_optimizer_and_profiled_distributional_fit_decrease_objective():
    x, y, mean, eta, kernel, parameters = _problem()
    family = StudentTResponseFamily(5.0)
    inference = FisherLaplaceInference(tolerance=1e-8)
    initial = inference.fit(family, y, mean, eta, kernel.matrix(x, x, parameters))
    fitted, state, _ = optimize_fisher_laplace_kernel(
        family,
        inference,
        y,
        mean,
        eta,
        x,
        kernel,
        parameters,
        max_iterations=10,
    )
    assert np.all(np.isfinite(fitted))
    assert state.negative_log_marginal_likelihood <= (
        initial.negative_log_marginal_likelihood + 1e-8
    )

    model = FisherLaplaceDistributionalBoostRegressor(
        family,
        n_estimators=4,
        learning_rate=0.04,
        scale_learning_rate=0.02,
        max_depth=1,
        min_samples_leaf=2,
        kernel_model=kernel,
        fit_kernel=True,
        kernel_update_interval=2,
        kernel_max_iterations=5,
        scale_geometry="profiled",
        random_state=3,
    ).fit(
        x,
        y,
        kernel.matrix(x, x, parameters),
        np.log(0.25),
        structured=x,
        kernel_parameters=parameters,
    )
    objectives = [row["negative_log_marginal_likelihood"] for row in model.history_]
    assert np.all(np.diff(objectives) < 1e-8)
    assert any(row["kernel_updated"] for row in model.history_)
    assert np.all(np.isfinite(model.kernel_parameters_))
