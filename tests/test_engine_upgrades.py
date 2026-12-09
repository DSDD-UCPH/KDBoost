"""Tests for upgraded KDBoost scalar and native-softmax engine features."""

from __future__ import annotations

import numpy as np
import pytest

from kdboost.correlated_fisher_spatial import (
    CorrelatedNaturalGradientRegressor,
    marginal_state_from_kernel,
    simulate_spatial_data,
)
from kdboost.kernels import RBFKernel
from kdboost.native_softmax import (
    ExactSoftmaxLaplaceInference,
    NativeSoftmaxKDBoostClassifier,
    softmax_marginal_geometry,
)


def test_analytic_kernel_grad_and_warm_start_improve_nll() -> None:
    sim = simulate_spatial_data(n_train=45, n_test=15, seed=11)
    model_fd = CorrelatedNaturalGradientRegressor(
        n_estimators=4,
        max_depth=2,
        min_samples_leaf=6,
        learning_rate=0.1,
        fit_kernel=True,
        kernel_update_interval=2,
        analytic_kernel_grad=False,
        warm_start_kernel=False,
        random_state=0,
    ).fit(
        sim.x_train,
        sim.s_train,
        sim.y_train,
        init_log_gp_variance=np.log(0.5),
        init_log_lengthscale=0.0,
    )
    model_ag = CorrelatedNaturalGradientRegressor(
        n_estimators=4,
        max_depth=2,
        min_samples_leaf=6,
        learning_rate=0.1,
        fit_kernel=True,
        kernel_update_interval=2,
        analytic_kernel_grad=True,
        warm_start_kernel=True,
        weighted_proposals=True,
        max_features=0.8,
        subsample=0.85,
        random_state=0,
    ).fit(
        sim.x_train,
        sim.s_train,
        sim.y_train,
        init_log_gp_variance=np.log(0.5),
        init_log_lengthscale=0.0,
    )
    mean_ag, cov_ag = model_ag.predict_joint(sim.x_test, sim.s_test)
    assert np.all(np.isfinite(mean_ag))
    assert np.all(np.isfinite(cov_ag))
    assert np.all(np.diag(cov_ag) > 0.0)
    # Warm-started initial GP NLL should beat or match the un-warm-started initial NLL
    k0 = RBFKernel().matrix(sim.s_train, sim.s_train, np.array([np.log(0.5), 0.0]))
    mu0 = np.full(sim.y_train.size, np.mean(sim.y_train))
    eta0 = np.full(sim.y_train.size, np.log(np.var(sim.y_train) * 0.4 + 1e-4))
    init_nll = marginal_state_from_kernel(sim.y_train, mu0, eta0, k0).nll
    assert model_ag.train_state_.nll <= init_nll + 1e-6
    assert np.isfinite(model_fd.train_state_.nll)


def test_scalar_invalid_new_hyperparameters() -> None:
    with pytest.raises(ValueError, match="subsample"):
        CorrelatedNaturalGradientRegressor(subsample=0.0)
    with pytest.raises(ValueError, match="kernel_maxiter"):
        CorrelatedNaturalGradientRegressor(kernel_maxiter=0)


def test_fast_block_diagonal_softmax_laplace_and_per_class_mc() -> None:
    rng = np.random.default_rng(7)
    n_train, n_test, n_classes = 36, 12, 4
    x_tr = rng.normal(size=(n_train, 5))
    x_te = rng.normal(size=(n_test, 5))
    s_all = rng.normal(size=(n_train + n_test, 2))
    k_all = RBFKernel().matrix(s_all, s_all, np.array([0.0, 0.0]))
    k_tr = k_all[:n_train, :n_train]
    k_te_tr = k_all[n_train:, :n_train]
    k_te = k_all[n_train:, n_train:]
    logits_true = np.column_stack([x_tr[:, 0], x_tr[:, 1], -x_tr[:, 2], np.zeros(n_train)])
    y_tr = np.argmax(logits_true + 0.3 * rng.normal(size=logits_true.shape), axis=1)

    inf = ExactSoftmaxLaplaceInference(tolerance=1e-7, max_iterations=40)
    state = inf.fit(y_tr, np.zeros((n_train, n_classes - 1)), k_tr)
    assert state.converged
    grad, metric = softmax_marginal_geometry(state, y_tr)
    assert grad.shape == (n_train * (n_classes - 1),)
    assert metric.shape == (n_train * (n_classes - 1), n_train * (n_classes - 1))
    assert np.allclose(metric, metric.T, atol=1e-10)

    clf = NativeSoftmaxKDBoostClassifier(
        n_estimators=6,
        learning_rate=0.1,
        max_depth=2,
        min_samples_leaf=5,
        reg_lambda=0.5,
        per_class_trees=True,
        weighted_proposals=True,
        max_features=0.8,
        subsample=0.85,
        mc_samples=200,
        random_state=3,
        inference=inf,
    ).fit(x_tr, y_tr, k_tr)

    probs_map = clf.predict_proba(x_te, k_te_tr)
    probs_mc = clf.predict_proba(x_te, k_te_tr, k_te)
    assert probs_map.shape == (n_test, n_classes)
    assert probs_mc.shape == (n_test, n_classes)
    assert np.allclose(probs_map.sum(axis=1), 1.0, atol=1e-10)
    assert np.allclose(probs_mc.sum(axis=1), 1.0, atol=1e-10)
    assert np.all(probs_mc > 0.0)
    preds = clf.predict(x_te, k_te_tr, k_te)
    assert preds.shape == (n_test,)


def test_public_estimator_uncertainty_and_native_softmax():
    from kdboost import KDBoostClassifier, KDBoostRegressor, RBFKernel

    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(48, 3))
    S_tr = rng.normal(size=(48, 2))
    y_tr = np.sin(X_tr[:, 0]) + 0.4 * np.cos(S_tr[:, 0]) + 0.15 * rng.normal(size=48)
    X_te = rng.normal(size=(12, 3))
    S_te = rng.normal(size=(12, 2))

    reg = KDBoostRegressor(
        kernel=RBFKernel(),
        n_estimators=10,
        fit_kernel=True,
        warm_start_kernel=True,
        random_state=0,
    ).fit(X_tr, y_tr, structured=S_tr)
    unc = reg.predict_uncertainty(X_te, structured=S_te)
    assert set(unc) == {
        "total_var",
        "epistemic_var",
        "aleatoric_var",
        "total_std",
        "epistemic_std",
        "aleatoric_std",
    }
    np.testing.assert_allclose(
        unc["epistemic_var"] + unc["aleatoric_var"],
        unc["total_var"],
        rtol=1e-6,
        atol=1e-6,
    )

    labels = np.digitize(y_tr, np.quantile(y_tr, [1 / 3, 2 / 3]))
    clf = KDBoostClassifier(
        kernel=RBFKernel(),
        n_estimators=6,
        multiclass_strategy="softmax",
        random_state=0,
    ).fit(X_tr, labels, structured=S_tr)
    probs = clf.predict_proba(X_te, structured=S_te)
    assert probs.shape == (12, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
