import numpy as np

from kdboost.calibration_diagnostics import (
    bin_indices,
    calibration_report,
    summarize_splits,
)


def synthetic(seed=2026, n=100_000):
    rng = np.random.default_rng(seed)
    sigma = rng.uniform(0.4, 2.0, n)
    mean = rng.normal(size=n)
    y = mean + sigma * rng.normal(size=n)
    return y, mean, sigma * sigma


def test_calibrated_gaussian_has_expected_diagnostics():
    y, mean, variance = synthetic()
    report = calibration_report(y, mean, variance, min_count=100)
    residuals = report["global_standardized_residuals"]
    local = report["conditional_uncertainty_calibration"]["main"]
    assert abs(residuals["mean_z"]) < 0.015
    assert abs(residuals["mean_z2"] - 1) < 0.02
    assert report["pit_calibration"]["ks"] < 0.01
    assert report["coverage_calibration"]["ce_four_level"] < 0.01
    assert local["ence"] < 0.03
    assert local["normalized_uce"] < 0.04


def test_global_underdispersion_and_overdispersion_have_expected_direction():
    y, mean, variance = synthetic()
    under = calibration_report(y, mean, 0.5 * variance, min_count=100)
    over = calibration_report(y, mean, 2.0 * variance, min_count=100)
    assert 1.95 < under["global_standardized_residuals"]["mean_z2"] < 2.05
    assert 0.48 < over["global_standardized_residuals"]["mean_z2"] < 0.52
    assert under["coverage_calibration"]["coverage_90"] < 0.90
    assert over["coverage_calibration"]["coverage_90"] > 0.90
    assert all(
        row["rmse"] > row["rmv"]
        for row in under["conditional_uncertainty_calibration"]["main"]["bins"]
    )
    assert all(
        row["rmse"] < row["rmv"]
        for row in over["conditional_uncertainty_calibration"]["main"]["bins"]
    )


def test_misranked_uncertainty_is_visible_locally_and_in_association():
    rng = np.random.default_rng(4)
    n = 100_000
    true_sd = np.where(np.arange(n) % 2, 2.0, 0.5)
    predicted_sd = np.where(np.arange(n) % 2, 0.5, 2.0)
    # A global multiplier makes mean z² one while preserving reversed ranking.
    error = true_sd * rng.normal(size=n)
    scale = np.mean(error * error / (predicted_sd * predicted_sd))
    variance = scale * predicted_sd**2
    report = calibration_report(error, np.zeros(n), variance, min_count=100)
    assert abs(report["global_standardized_residuals"]["mean_z2"] - 1) < 1e-12
    rows = report["conditional_uncertainty_calibration"]["main"]["bins"]
    assert max(row["mean_z2"] for row in rows) > 1.5
    assert min(row["mean_z2"] for row in rows) < 0.5
    assert report["uncertainty_error_association"]["spearman_sd_abs_error"] < 0


def test_mean_bias_is_directional_in_z_pit_and_quantiles():
    y, mean, variance = synthetic()
    report = calibration_report(y + 0.5, mean, variance, min_count=100)
    assert report["global_standardized_residuals"]["mean_z"] > 0.3
    assert report["pit_calibration"]["mean"] > 0.5
    assert report["quantile_calibration"]["mean_absolute_error"] > 0.03


def test_binning_is_balanced_deterministic_and_reduced_for_small_samples():
    tied = np.ones(43)
    first = bin_indices(tied, 20, min_count=10)
    second = bin_indices(tied, 20, min_count=10)
    assert first["used_bins"] == 4
    assert [row["n"] for row in first["bins"]] == [11, 11, 11, 10]
    assert all(
        np.array_equal(a["indices"], b["indices"]) for a, b in zip(first["bins"], second["bins"])
    )
    equal_width = bin_indices(tied, 4, strategy="equal_width", min_count=1)
    assert equal_width["used_bins"] == 1


def test_historical_ce_definition_is_unchanged():
    y = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    report = calibration_report(y, np.zeros(5), np.ones(5), min_count=1)
    coverages = [report["coverage_calibration"][f"coverage_{level}"] for level in (50, 80, 90, 95)]
    expected = np.mean(np.abs(np.asarray(coverages) - [0.5, 0.8, 0.9, 0.95]))
    assert report["coverage_calibration"]["ce_four_level"] == expected


def test_conditioning_and_split_summary_do_not_pool_observations():
    y, mean, variance = synthetic(n=1000)
    report = calibration_report(
        y,
        mean,
        variance,
        min_count=20,
        metadata={"distance": np.arange(1000), "group": np.where(np.arange(1000) % 2, "a", "b")},
    )
    assert "bins" in report["conditioning_analyses"]["distance"]
    assert set(report["conditioning_analyses"]["group"]["categorical_groups"]) == {"a", "b"}
    summary = summarize_splits([report, report])
    assert summary["coverage_calibration.ce_four_level"]["n_splits"] == 2


def test_invalid_variance_is_rejected():
    with np.testing.assert_raises(ValueError):
        calibration_report([1.0], [1.0], [0.0])
