import numpy as np
import pytest
from kdboost.trajectory_waveform_kernels import (
    local_trajectory_overlap,
    shift_averaged_overlap,
    overlap_rbf,
    zero_padded_shift,
)
from kdboost import PhaseInvariantWaveformOverlapKernel


@pytest.mark.parametrize(
    "kernel", [lambda w: local_trajectory_overlap(w, 8), lambda w: shift_averaged_overlap(w, 3)]
)
def test_structural_kernels_psd_and_phase_amplitude_invariant(kernel):
    rng = np.random.default_rng(12)
    w = rng.normal(size=(8, 32)) + 1j * rng.normal(size=(8, 32))
    k = kernel(w)
    changed = w * np.exp(1j * rng.normal(size=8))[:, None] * rng.uniform(0.1, 5, 8)[:, None]
    np.testing.assert_allclose(k, kernel(changed), atol=1e-12)
    np.testing.assert_allclose(np.diag(k), 1)
    assert np.linalg.eigvalsh(k).min() > -1e-10
    assert np.linalg.eigvalsh(overlap_rbf(k, 0.3)).min() > -1e-10


def test_limits_recover_global_overlap_and_shifts_do_not_wrap():
    rng = np.random.default_rng(3)
    w = rng.normal(size=(4, 16)) + 1j * rng.normal(size=(4, 16))
    expected = PhaseInvariantWaveformOverlapKernel().matrix(w, w)
    np.testing.assert_allclose(local_trajectory_overlap(w, 16), expected)
    np.testing.assert_allclose(shift_averaged_overlap(w, 0), expected)
    a = np.array([[1, 2, 3, 4]])
    np.testing.assert_array_equal(zero_padded_shift(a, 1), [[0, 1, 2, 3]])
    np.testing.assert_array_equal(zero_padded_shift(a, -1), [[2, 3, 4, 0]])
