import numpy as np
import pytest
from kdboost.spike_structure_kernels import (
    event_overlap,
    interval_pattern_overlap,
    nonlinear_overlap,
    structural_candidates,
)


def test_event_overlap_matches_explicit_event_sum_with_multiplicities():
    c = np.array([[0, 2, 0, 1], [1, 0, 1, 0]], float)
    events = [np.repeat(np.arange(4), row.astype(int)) for row in c]
    raw = (
        np.array(
            [[np.exp(-np.abs(x[:, None] - y[None, :]) / 2).sum() for y in events] for x in events]
        )
        + 1e-8
    )
    expected = raw / np.sqrt(np.diag(raw)[:, None] * np.diag(raw)[None, :])
    np.testing.assert_allclose(event_overlap(c, 2), expected)


def test_all_structural_kernels_psd_unit_diagonal_with_empty_trains():
    rng = np.random.default_rng(3)
    c = rng.poisson(0.2, size=(12, 24))
    c[0] = 0
    for candidate in structural_candidates(c, [1, 4], [0.3, 1], [1, 2, 4]):
        g = candidate["gram"]
        assert np.all(np.isfinite(g))
        np.testing.assert_allclose(g, g.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(g), 1, atol=1e-12)
        assert np.linalg.eigvalsh(g).min() > -1e-10


def test_interval_pattern_detects_different_spacing_at_same_count():
    c = np.zeros((2, 12))
    c[0, [1, 2, 3]] = 1
    c[1, [1, 5, 9]] = 1
    g = interval_pattern_overlap(c, 1, [1, 2, 4])
    assert g[0, 1] < 0.9
    assert not np.isclose(g[0, 1], event_overlap(c, 1)[0, 1])


def test_invalid_counts_and_parameters():
    with pytest.raises(ValueError):
        event_overlap([[-1, 2]], 1)
    with pytest.raises(ValueError):
        interval_pattern_overlap([[1, 0]], 1, [2])
    with pytest.raises(ValueError):
        nonlinear_overlap(np.eye(2), 0)
