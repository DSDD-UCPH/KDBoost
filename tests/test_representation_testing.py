import numpy as np
import pytest

from kdboost import restricted_representation_score_test
from kdboost.correlated_fisher_spatial import marginal_state_from_kernel


def null_state(y):
    n = len(y)
    return marginal_state_from_kernel(
        np.asarray(y, dtype=float), np.zeros(n), np.zeros(n), np.zeros((n, n))
    )


def test_restricted_score_bootstrap_is_reproducible():
    rng = np.random.default_rng(501)
    state = null_state(rng.normal(size=10))
    direction = np.diag([1.0, 1.0] + [0.0] * 8)
    first = restricted_representation_score_test(
        state, "candidate", direction, {}, n_bootstrap=199, random_state=501
    )
    second = restricted_representation_score_test(
        state, "candidate", direction, {}, n_bootstrap=199, random_state=501
    )
    assert first == second
    assert 0.0 < first["bootstrap_p_value"] <= 1.0
    assert first["one_sided_statistic"] >= 0.0


def test_restricted_score_detects_strong_omitted_covariance_direction():
    y = np.zeros(10)
    y[0] = 6.0
    state = null_state(y)
    direction = np.diag([1.0] + [0.0] * 9)
    result = restricted_representation_score_test(
        state, "strong", direction, {}, n_bootstrap=999, random_state=502
    )
    assert result["conditional_score"] > 0.0
    assert result["bootstrap_p_value"] < 0.01


def test_duplicate_nuisance_direction_has_no_conditional_information():
    state = null_state(np.arange(8, dtype=float) / 10.0)
    direction = np.diag([1.0, 1.0] + [0.0] * 6)
    result = restricted_representation_score_test(
        state,
        "duplicate",
        direction,
        {"existing": direction},
        ridge=0.0,
        n_bootstrap=99,
        random_state=503,
    )
    assert result["conditional_information"] == pytest.approx(0.0, abs=1e-12)
    assert result["retained_information_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert result["one_sided_statistic"] == 0.0
