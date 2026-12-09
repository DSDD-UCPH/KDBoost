import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from kdboost.frozen_output_correlation import (
    independent_model,
    out_of_fold_residuals,
    residual_correlation,
    frozen_covariances,
    fit_frozen_model,
)


def problem():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(24, 2))
    y = np.column_stack(
        [x[:, 0] + rng.normal(scale=0.2, size=24), 2 * x[:, 0] + rng.normal(scale=0.3, size=24)]
    )
    k = np.exp(-0.5 * (x[:, 0, None] - x[None, :, 0]) ** 2)
    settings = dict(
        n_estimators=4,
        max_depth=1,
        min_samples_leaf=3,
        covariance_update_interval=2,
        covariance_max_iterations=100,
        random_state=2026,
    )
    return x, y, k, settings


def test_oof_predictions_match_explicit_fold_fit_and_exclude_heldout_targets():
    x, y, k, settings = problem()
    residuals, ids, diagnostics = out_of_fold_residuals(x, y, k, settings=settings)
    valid = np.asarray(diagnostics[0]["validation_indices"])
    train = np.asarray(diagnostics[0]["train_indices"])
    scaler = StandardScaler().fit(x[train])
    center, scale = y[train].mean(0), y[train].std(0)
    model = independent_model(settings).fit(
        scaler.transform(x[train]),
        (y[train] - center) / scale,
        k[np.ix_(train, train)],
        0.5 * np.eye(2),
        0.5 * np.eye(2),
    )
    mean, _ = model.predict(
        scaler.transform(x[valid]), k[np.ix_(valid, train)], k[np.ix_(valid, valid)]
    )
    predictions = y - residuals
    assert np.allclose(predictions[valid], mean * scale + center)
    changed = y.copy()
    changed[valid] += 100.0
    changed_residuals, _, _ = out_of_fold_residuals(x, changed, k, settings=settings)
    assert np.allclose((changed - changed_residuals)[valid], predictions[valid])
    assert sorted(np.concatenate([row["validation_indices"] for row in diagnostics])) == list(
        range(len(y))
    )
    assert np.all(ids[valid] == 0)


def test_shrunk_correlation_is_scale_invariant_and_preserves_marginals():
    rng = np.random.default_rng(7)
    residuals = rng.normal(size=(60, 3))
    residuals[:, 1] += residuals[:, 0]
    correlation, _ = residual_correlation(residuals)
    rescaled, _ = residual_correlation(residuals * np.array([0.01, 3.0, 100.0]))
    assert np.allclose(correlation, rescaled)
    assert np.linalg.eigvalsh(correlation)[0] > 0
    b, r = frozen_covariances(
        np.diag([0.2, 0.3, 0.4]), np.diag([0.1, 0.2, 0.3]), correlation, shrinkage=0.5
    )
    assert np.allclose(np.diag(b), [0.2, 0.3, 0.4])
    assert np.allclose(np.diag(r), [0.1, 0.2, 0.3])
    independent, _ = frozen_covariances(b, r, correlation, shrinkage=1.0)
    assert np.allclose(independent, np.diag(np.diag(b)))
    assert np.linalg.eigvalsh(b)[0] > 0


def test_joint_training_keeps_covariance_fixed_and_predictions_positive():
    x, y, k, settings = problem()
    b = np.array([[0.4, 0.2], [0.2, 0.5]])
    r = 0.1 * np.eye(2)
    model = fit_frozen_model(x[:18], y[:18], k[:18, :18], b, r, settings=settings)
    assert np.array_equal(model.b_, b)
    assert np.array_equal(model.r_, r)
    assert all(row["covariance_optimizer_success"] is None for row in model.history_)
    mean, cov = model.predict(x[18:], k[18:, :18], k[18:, 18:])
    assert np.all(np.isfinite(mean))
    assert np.linalg.eigvalsh(cov)[0] > 0.0


def test_invalid_correlation_is_rejected():
    with pytest.raises(ValueError, match="correlation"):
        frozen_covariances(np.eye(2), np.eye(2), np.array([[1, 2], [2, 1]]))
