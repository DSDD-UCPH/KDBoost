import numpy as np
import pytest

from kdboost import (
    AdditiveKernel,
    CalibratedInteractionKernel,
    CorrelatedNaturalGradientRegressor,
    CosineKernel,
    ExponentialCalibratedKernel,
    KernelComponent,
    MaternKernel,
    MixtureKernel,
    TanimotoKernel,
)


def _additive_tanimoto_kernel():
    return AdditiveKernel(
        [
            KernelComponent("Morgan", TanimotoKernel(), slice(0, 16)),
            KernelComponent("MACCS", TanimotoKernel(), slice(16, 24)),
        ]
    )


def test_additive_kernel_is_explicit_sum_psd_and_has_derivatives():
    rng = np.random.default_rng(300)
    representation = rng.integers(0, 2, size=(14, 24)).astype(float)
    kernel = _additive_tanimoto_kernel()
    parameters = np.log([0.7, 0.3])
    expected = TanimotoKernel().matrix(
        representation[:, :16], representation[:, :16], parameters[:1]
    ) + TanimotoKernel().matrix(representation[:, 16:], representation[:, 16:], parameters[1:])
    assert kernel.parameter_names == ("Morgan__log_variance", "MACCS__log_variance")
    assert np.allclose(kernel.matrix(representation, representation, parameters), expected)
    _assert_valid_covariance(kernel, representation, parameters)
    assert kernel.component_variances(parameters) == pytest.approx({"Morgan": 0.7, "MACCS": 0.3})
    assert np.allclose(kernel.initial_parameters(np.log(0.8), 0.0), np.log([0.4, 0.4]))


def test_mixture_kernel_matches_weighted_sum_and_additive_parameterization():
    rng = np.random.default_rng(306)
    representation = rng.integers(0, 2, size=(14, 24)).astype(float)
    components = [
        KernelComponent("Morgan", TanimotoKernel(), slice(0, 16)),
        KernelComponent("AtomPair", TanimotoKernel(), slice(16, 24)),
    ]
    mixture = MixtureKernel(components)
    parameters = np.array([np.log(0.8), np.log(0.3 / 0.7)])
    expected = TanimotoKernel().matrix(
        representation[:, :16], representation[:, :16], [np.log(0.56)]
    ) + TanimotoKernel().matrix(representation[:, 16:], representation[:, 16:], [np.log(0.24)])
    assert np.allclose(mixture.matrix(representation, representation, parameters), expected)
    _assert_valid_covariance(mixture, representation, parameters)
    assert mixture.total_variance(parameters) == pytest.approx(0.8)
    assert mixture.component_weights(parameters) == pytest.approx({"Morgan": 0.7, "AtomPair": 0.3})
    assert mixture.component_variances(parameters) == pytest.approx(
        {"Morgan": 0.56, "AtomPair": 0.24}
    )
    assert mixture.parameter_groups == {
        "total_variance": (0,),
        "mixture": (1,),
        "representations": {"Morgan": (), "AtomPair": ()},
    }


def test_mixture_kernel_retains_component_shape_parameters():
    rng = np.random.default_rng(307)
    representation = rng.normal(size=(12, 4))
    kernel = MixtureKernel(
        [
            KernelComponent("first", MaternKernel(), slice(0, 2)),
            KernelComponent("second", MaternKernel(), slice(2, 4)),
        ]
    )
    parameters = kernel.initial_parameters(np.log(0.6), np.log(0.8))
    assert kernel.parameter_names == (
        "log_total_variance",
        "mixture__second_logit",
        "first__log_lengthscale",
        "second__log_lengthscale",
    )
    _assert_valid_covariance(kernel, representation, parameters)


def test_mixture_kernel_restriction_and_parameter_mapping():
    components = [
        KernelComponent("Morgan", TanimotoKernel(), slice(0, 8)),
        KernelComponent("AtomPair", TanimotoKernel(), slice(8, 16)),
        KernelComponent("MACCS", TanimotoKernel(), slice(16, 24)),
    ]
    kernel = MixtureKernel(components)
    parameters = np.array([np.log(0.9), np.log(0.3 / 0.5), np.log(0.2 / 0.5)])
    restricted = kernel.without_components(("AtomPair",))
    mapped = kernel.map_parameters_to(parameters, restricted)
    assert restricted.component_weights(mapped) == pytest.approx({"Morgan": 5 / 7, "MACCS": 2 / 7})
    assert restricted.total_variance(mapped) == pytest.approx(0.9)


@pytest.mark.parametrize("powers", [(1,), (1, 2, 4)])
@pytest.mark.parametrize("include_interaction", [False, True])
def test_calibrated_interaction_kernel_is_psd_and_has_derivatives(powers, include_interaction):
    rng = np.random.default_rng(304)
    representation = rng.integers(0, 2, size=(14, 24)).astype(float)
    kernel = CalibratedInteractionKernel(
        KernelComponent("Morgan", TanimotoKernel(), slice(0, 16)),
        KernelComponent("AtomPair", TanimotoKernel(), slice(16, 24)),
        powers=powers,
        include_interaction=include_interaction,
    )
    parameters = kernel.initial_parameters(np.log(0.8), 0.0)
    _assert_valid_covariance(kernel, representation, parameters)
    assert sum(kernel.component_variances(parameters).values()) == pytest.approx(0.8)
    for weights in kernel.calibration_weights(parameters).values():
        assert sum(weights.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("penalty", [0.0, 0.1])
def test_exponential_calibrated_kernel_is_psd_and_has_derivatives(penalty):
    rng = np.random.default_rng(305)
    representation = rng.integers(0, 2, size=(14, 24)).astype(float)
    kernel = ExponentialCalibratedKernel(
        KernelComponent("Morgan", TanimotoKernel(), slice(0, 16)),
        KernelComponent("AtomPair", TanimotoKernel(), slice(16, 24)),
        temperature_penalty=penalty,
    )
    parameters = kernel.initial_parameters(np.log(0.8), 0.0)
    _assert_valid_covariance(kernel, representation, parameters)
    assert sum(kernel.component_variances(parameters).values()) == pytest.approx(0.8)
    assert kernel.penalty(parameters) == pytest.approx(penalty * 0.02)


def _assert_valid_covariance(kernel, x, parameters):
    covariance = kernel.matrix(x, x, parameters)
    assert covariance.shape == (x.shape[0], x.shape[0])
    assert np.allclose(covariance, covariance.T, atol=1e-12)
    assert np.linalg.eigvalsh(covariance).min() > -1e-9
    derivatives = kernel.derivatives(x, parameters)
    assert derivatives.shape == (len(parameters), x.shape[0], x.shape[0])
    assert np.all(np.isfinite(derivatives))
    for index in range(len(parameters)):
        step = 1e-6
        upper = parameters.copy()
        lower = parameters.copy()
        upper[index] += step
        lower[index] -= step
        finite_difference = (kernel.matrix(x, x, upper) - kernel.matrix(x, x, lower)) / (2.0 * step)
        assert np.allclose(derivatives[index], finite_difference, rtol=2e-5, atol=2e-7)


def test_new_kernel_covariances_are_psd_and_have_derivatives():
    rng = np.random.default_rng(301)
    coordinates = rng.normal(size=(12, 2))
    fingerprints = rng.integers(0, 2, size=(12, 32)).astype(float)
    embeddings = rng.normal(size=(12, 8))

    _assert_valid_covariance(MaternKernel(nu=1.5), coordinates, np.log([0.7, 0.4]))
    _assert_valid_covariance(TanimotoKernel(), fingerprints, np.array([np.log(0.7)]))
    _assert_valid_covariance(CosineKernel(), embeddings, np.array([np.log(0.7)]))


@pytest.mark.parametrize(
    ("kernel", "structured"),
    [
        (MaternKernel(nu=1.5), "coordinates"),
        (TanimotoKernel(), "fingerprints"),
        (CosineKernel(), "embeddings"),
    ],
)
def test_new_kernels_smoke_fit_profile_optimize_and_predict(kernel, structured):
    rng = np.random.default_rng(302)
    n = 24
    x = rng.normal(size=(n, 3))
    if structured == "coordinates":
        representation = rng.uniform(size=(n, 2))
    elif structured == "fingerprints":
        representation = rng.integers(0, 2, size=(n, 24)).astype(float)
    else:
        representation = rng.normal(size=(n, 6))
    y = 0.5 * x[:, 0] - 0.2 * x[:, 1] + rng.normal(scale=0.25, size=n)

    model = CorrelatedNaturalGradientRegressor(
        kernel=kernel,
        n_estimators=1,
        max_depth=1,
        min_samples_leaf=4,
        learning_rate=0.05,
        scale_learning_rate=0.02,
        scale_geometry="profiled",
        fit_kernel=True,
        kernel_update_interval=1,
        random_state=302,
    )
    model.fit(
        x,
        representation,
        y,
        init_log_gp_variance=np.log(0.3),
        init_log_lengthscale=np.log(0.4),
    )
    mean, covariance = model.predict_joint(x[:5], representation[:5])

    assert mean.shape == (5,)
    assert covariance.shape == (5, 5)
    assert np.all(np.isfinite(mean))
    assert np.all(np.isfinite(covariance))
    assert np.linalg.eigvalsh(covariance).min() > 0.0
    assert model.kernel_parameters_.shape == (len(kernel.parameter_names),)


def test_additive_kernel_smoke_fit_profile_optimize_and_predict():
    rng = np.random.default_rng(303)
    n = 24
    x = rng.normal(size=(n, 3))
    representation = rng.integers(0, 2, size=(n, 24)).astype(float)
    y = 0.5 * x[:, 0] + rng.normal(scale=0.25, size=n)
    kernel = _additive_tanimoto_kernel()
    model = CorrelatedNaturalGradientRegressor(
        kernel=kernel,
        n_estimators=1,
        max_depth=1,
        min_samples_leaf=4,
        learning_rate=0.05,
        scale_learning_rate=0.02,
        scale_geometry="profiled",
        fit_kernel=True,
        kernel_update_interval=1,
        random_state=303,
    ).fit(
        x,
        representation,
        y,
        init_log_gp_variance=np.log(0.3),
        init_log_lengthscale=0.0,
    )
    mean, covariance = model.predict_joint(x[:5], representation[:5])
    assert mean.shape == (5,)
    assert covariance.shape == (5, 5)
    assert np.linalg.eigvalsh(covariance).min() > 0.0
    assert set(model.fitted_kernel_component_variances()) == {"Morgan", "MACCS"}
