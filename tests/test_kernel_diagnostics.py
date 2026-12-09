import numpy as np
import pytest

from kdboost import (
    CorrelatedNaturalGradientRegressor,
    KernelComponent,
    MixtureKernel,
    TanimotoKernel,
    kernel_fisher_diagnostics,
    spectral_kernel_diagnostics,
)


def test_spectral_diagnostics_identify_duplicate_and_orthogonal_kernels():
    first = np.diag([1.0, 0.0, 0.0, 0.0])
    duplicate = 3.0 * first
    orthogonal = np.diag([0.0, 1.0, 0.0, 0.0])
    diagnostics = spectral_kernel_diagnostics(
        {"first": first, "duplicate": duplicate, "orthogonal": orthogonal},
        center=False,
        eigenspace_ranks=(1,),
    )
    alignment = np.asarray(diagnostics["centered_kernel_alignment"])
    overlap = np.asarray(diagnostics["eigenspace_overlap"]["1"])
    assert alignment[0, 1] == pytest.approx(1.0)
    assert alignment[0, 2] == pytest.approx(0.0)
    assert overlap[0, 1] == pytest.approx(1.0)
    assert overlap[0, 2] == pytest.approx(0.0)
    assert diagnostics["operator_residual_ratio"]["first"]["duplicate"] == pytest.approx(0.0)


def test_fisher_diagnostics_identify_duplicate_and_orthogonal_directions():
    precision = np.eye(4)
    first = np.diag([1.0, 0.0, 0.0, 0.0])
    duplicate = 2.0 * first
    orthogonal = np.diag([0.0, 1.0, 0.0, 0.0])
    diagnostics = kernel_fisher_diagnostics(
        precision,
        {"first": first, "duplicate": duplicate, "orthogonal": orthogonal},
        ridge=0.0,
        ridge_sequence=(0.0, 1e-4),
    )
    correlation = np.asarray(diagnostics["fisher_correlation"])
    assert correlation[0, 1] == pytest.approx(1.0)
    assert correlation[0, 2] == pytest.approx(0.0)
    assert diagnostics["retained_information_ratio"]["first"] == pytest.approx(0.0)
    assert diagnostics["retained_information_ratio"]["duplicate"] == pytest.approx(0.0)
    assert diagnostics["retained_information_ratio"]["orthogonal"] == pytest.approx(1.0)


def test_fitted_mixture_model_reports_spectral_and_fisher_diagnostics():
    rng = np.random.default_rng(401)
    n = 24
    x = rng.normal(size=(n, 3))
    structured = rng.integers(0, 2, size=(n, 24)).astype(float)
    y = 0.4 * x[:, 0] + rng.normal(scale=0.3, size=n)
    kernel = MixtureKernel(
        [
            KernelComponent("Morgan", TanimotoKernel(), slice(0, 16)),
            KernelComponent("AtomPair", TanimotoKernel(), slice(16, 24)),
        ]
    )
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
        random_state=401,
    ).fit(
        x,
        structured,
        y,
        init_log_gp_variance=np.log(0.3),
        init_log_lengthscale=0.0,
    )
    spectral = model.kernel_spectral_diagnostics(eigenspace_ranks=(1, 2))
    fisher = model.kernel_fisher_diagnostics(ridge=1e-4)
    assert spectral["component_names"] == ("Morgan", "AtomPair")
    assert fisher["component_names"] == ("Morgan", "AtomPair")
    assert set(fisher["retained_information_ratio"]) == {"Morgan", "AtomPair"}
    assert np.asarray(fisher["fisher_correlation"]).shape == (2, 2)
    assert fisher["direction"] == "base_variance"
