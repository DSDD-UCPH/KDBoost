import numpy as np
import kdboost.correlated_fisher_spatial as cfs

from kdboost.correlated_fisher_spatial import (
    CorrelatedNaturalGradientRegressor,
    covariance_aware_tree,
    finite_difference_checks,
    fisher_project,
    gaussian_joint_nll,
    kernel_gradient_and_fisher,
    marginal_state,
    marginal_state_from_kernel,
    marginal_state_with_mean,
    membership_matrix,
    monte_carlo_fisher_checks,
    profile_scale_geometry,
    repeated_spatial_block_split,
    rbf_kernel_derivatives,
    rbf_kernel,
    simulate_spatial_data,
    spatial_block_split,
    gradients_and_fisher,
)


def test_allocation_reductions_preserve_dense_reference_and_inputs():
    from scipy.linalg import cho_factor, cho_solve

    rng = np.random.default_rng(91)
    for dtype in (np.float32, np.float64):
        points = rng.normal(size=(13, 3)).astype(dtype)
        kernel = points @ points.T
        original = kernel.copy()
        y = rng.normal(size=13).astype(dtype)
        mu = rng.normal(size=13).astype(dtype)
        eta = rng.normal(size=13).astype(dtype)
        covariance = kernel + np.diag(np.exp(eta) + 1e-8)
        state = marginal_state_from_kernel(y, mu, eta, kernel)
        np.testing.assert_array_equal(state.covariance, covariance)
        np.testing.assert_array_equal(kernel, original)
        for shrinkage in (0.0, 0.1, 0.5, 1.0):
            diagonal = np.diag(np.diag(state.precision))
            expected = diagonal + shrinkage * (state.precision - diagonal)
            actual = cfs.CorrelatedNaturalGradientRegressor._metric(state.precision, shrinkage)
            np.testing.assert_array_equal(actual, expected)
        precision_before = state.precision.copy()
        actual[0, 0] = -999.0
        np.testing.assert_array_equal(state.precision, precision_before)

        # The scoring helpers historically promote float32 to float64 when
        # adding jitter; retain that precision as well as the input ownership.
        expected_covariance = 0.5 * (covariance + covariance.T) + 1e-9 * np.eye(13)
        factor = cho_factor(expected_covariance, lower=True, check_finite=False)
        residual = y - mu
        expected_nll = (
            0.5
            * (
                residual @ cho_solve(factor, residual, check_finite=False)
                + 2 * np.log(np.diag(factor[0])).sum()
                + 13 * cfs.LOG_2PI
            )
            / 13
        )
        np.testing.assert_array_equal(gaussian_joint_nll(y, mu, covariance), expected_nll)
        cached = cfs._factor_gaussian_covariance(covariance)
        np.testing.assert_array_equal(cfs._gaussian_nll_from_factor(y, mu, cached), expected_nll)
        np.testing.assert_array_equal(state.covariance, covariance)


def test_analytic_gradients_match_finite_differences():
    errors = finite_difference_checks()
    assert errors["mean_directional_relative_error"] < 1e-7
    assert errors["eta_directional_relative_error"] < 1e-7
    assert errors["kernel_directional_relative_error"] < 1e-7


def test_fisher_matches_score_covariance():
    errors = monte_carlo_fisher_checks(n_draws=100_000)
    assert errors["mean_fisher_relative_error"] < 0.025
    assert errors["eta_fisher_relative_error"] < 0.04
    assert errors["cross_block_relative_size"] < 0.02
    assert errors["kernel_fisher_relative_error"] < 0.025
    assert errors["eta_kernel_fisher_relative_error"] < 0.04


def test_profiled_scale_geometry_is_the_fisher_schur_complement():
    rng = np.random.default_rng(8)
    n = 11
    spatial = rng.uniform(size=(n, 2))
    eta = rng.normal(loc=-1.0, scale=0.2, size=n)
    mu = rng.normal(scale=0.2, size=n)
    y = rng.normal(size=n)
    state = marginal_state(y, mu, eta, spatial, np.log(0.5), np.log(0.25))
    _, _, grad_eta, fisher_eta = gradients_and_fisher(y, mu, eta, state)
    derivatives = rbf_kernel_derivatives(spatial, np.log(0.5), np.log(0.25))
    grad_kernel, fisher_kernel, cross = kernel_gradient_and_fisher(eta, state, derivatives)
    _, profiled = profile_scale_geometry(
        grad_eta,
        fisher_eta,
        grad_kernel,
        fisher_kernel,
        cross,
    )
    assert np.linalg.eigvalsh(profiled)[0] >= -1e-9
    assert np.linalg.eigvalsh(fisher_eta - profiled)[0] >= -1e-8

    labels = (np.arange(n) >= n // 2).astype(int)
    z, _ = membership_matrix(labels)
    reg_lambda = 0.03
    ridge = 1e-8
    profiled_gradient, profiled_fisher = profile_scale_geometry(
        grad_eta,
        fisher_eta,
        grad_kernel,
        fisher_kernel,
        cross,
        ridge=ridge,
    )
    _, profiled_leaf_values, _ = fisher_project(
        profiled_gradient,
        profiled_fisher,
        z,
        reg_lambda,
    )
    joint_system = np.block(
        [
            [
                z.T @ fisher_eta @ z + reg_lambda * np.eye(z.shape[1]),
                z.T @ cross,
            ],
            [
                cross.T @ z,
                fisher_kernel + ridge * np.eye(fisher_kernel.shape[0]),
            ],
        ]
    )
    joint_rhs = -np.concatenate((z.T @ grad_eta, grad_kernel))
    joint_solution = np.linalg.solve(joint_system, joint_rhs)
    assert np.allclose(
        profiled_leaf_values,
        joint_solution[: z.shape[1]],
        rtol=1e-7,
        atol=1e-8,
    )


def test_full_fisher_projection_is_a_descent_direction():
    rng = np.random.default_rng(13)
    n = 18
    x = rng.uniform(size=(n, 1))
    spatial = rng.uniform(size=(n, 2))
    y = np.sin(5 * x[:, 0]) + rng.normal(scale=0.2, size=n)
    mu = np.full(n, y.mean())
    eta = np.full(n, np.log(0.2**2))
    state = marginal_state(y, mu, eta, spatial, np.log(0.3), np.log(0.25))
    grad_mu, fisher_mu, _, _ = gradients_and_fisher(y, mu, eta, state)
    leaf_ids = (x[:, 0] > np.median(x[:, 0])).astype(int)
    z, _ = membership_matrix(leaf_ids)
    update, _, gain = fisher_project(grad_mu, fisher_mu, z, 1e-4)
    assert grad_mu @ update < 0
    assert gain > 0
    candidate = marginal_state(
        y,
        mu + 0.1 * update,
        eta,
        spatial,
        np.log(0.3),
        np.log(0.25),
    )
    assert candidate.nll < state.nll


def test_cached_covariance_states_match_fresh_factorizations():
    rng = np.random.default_rng(14)
    n = 16
    spatial = rng.uniform(size=(n, 2))
    y = rng.normal(size=n)
    mu = rng.normal(scale=0.2, size=n)
    eta = rng.normal(loc=-1.5, scale=0.1, size=n)
    log_variance = np.log(0.4)
    log_lengthscale = np.log(0.3)
    kernel = rbf_kernel(spatial, spatial, log_variance, log_lengthscale)
    cached = marginal_state_from_kernel(y, mu, eta, kernel)
    fresh = marginal_state(y, mu, eta, spatial, log_variance, log_lengthscale)
    assert np.allclose(cached.covariance, fresh.covariance)
    assert np.allclose(cached.precision, fresh.precision)
    assert np.allclose(cached.alpha, fresh.alpha)
    assert np.isclose(cached.nll, fresh.nll)

    new_mu = mu + rng.normal(scale=0.05, size=n)
    reused = marginal_state_with_mean(cached, y, new_mu)
    fresh_mean = marginal_state(y, new_mu, eta, spatial, log_variance, log_lengthscale)
    assert np.allclose(reused.alpha, fresh_mean.alpha)
    assert np.isclose(reused.nll, fresh_mean.nll)


def test_joint_step_grid_factorizes_once_per_nonzero_scale_step(monkeypatch):
    data = simulate_spatial_data(n_train=24, n_test=8, seed=15)
    model = CorrelatedNaturalGradientRegressor(
        update_strategy="paired",
        learning_rate=0.1,
        scale_learning_rate=0.05,
    )
    model.log_gp_variance_ = data.log_gp_variance
    model.log_lengthscale_ = data.log_lengthscale
    y = data.y_train
    mu = np.full(y.size, y.mean())
    eta = np.full(y.size, np.log(np.var(y) + 1e-4))
    kernel = rbf_kernel(
        data.s_train,
        data.s_train,
        data.log_gp_variance,
        data.log_lengthscale,
    )
    current = marginal_state_from_kernel(y, mu, eta, kernel)
    original = cfs.marginal_state_from_kernel
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(cfs, "marginal_state_from_kernel", counted)
    model._joint_step_candidates_with_states(
        y,
        mu,
        eta,
        data.s_train,
        np.ones(y.size),
        np.ones(y.size),
        current.nll,
        kernel=kernel,
        current_state=current,
    )
    # Four positive scale levels are tried. All five mean levels reuse each
    # scale level's covariance, and eta_step=0 reuses ``current``.
    assert calls == 4


def test_covariance_aware_stump_finds_global_best_split():
    rng = np.random.default_rng(21)
    n = 24
    x = rng.normal(size=(n, 2))
    a = rng.normal(size=(n, n))
    fisher = a @ a.T / n + 0.2 * np.eye(n)
    gradient = rng.normal(size=n)
    reg_lambda = 0.03

    tree, leaf_ids, leaf_values, gain = covariance_aware_tree(
        x,
        gradient,
        fisher,
        max_depth=1,
        min_samples_leaf=4,
        reg_lambda=reg_lambda,
    )

    candidate_gains = []
    for feature in range(x.shape[1]):
        order = np.argsort(x[:, feature])
        for position in range(4, n - 4 + 1):
            if x[order[position - 1], feature] >= x[order[position], feature]:
                continue
            labels = np.zeros(n, dtype=int)
            labels[order[position:]] = 1
            z, _ = membership_matrix(labels)
            candidate_gains.append(fisher_project(gradient, fisher, z, reg_lambda)[2])

    assert np.isclose(gain, max(candidate_gains))
    z, observed_ids = membership_matrix(tree.apply(x))
    assert np.array_equal(observed_ids, leaf_ids)
    expected_update = z @ leaf_values
    assert expected_update.shape == (n,)


def test_hybrid_search_has_at_least_the_component_gain():
    rng = np.random.default_rng(22)
    n = 36
    x = rng.normal(size=(n, 2))
    a = rng.normal(size=(n, n))
    fisher = a @ a.T / n + 0.3 * np.eye(n)
    gradient = rng.normal(size=n)
    gains = {}
    for search in ("proposal", "covariance_aware", "hybrid"):
        model = CorrelatedNaturalGradientRegressor(
            max_depth=2,
            min_samples_leaf=5,
            geometry="full",
            split_search=search,
        )
        gains[search] = model._make_update(x, gradient, fisher, 1)[3]
    assert gains["hybrid"] >= gains["proposal"] - 1e-12
    assert gains["hybrid"] >= gains["covariance_aware"] - 1e-12


def test_noncyclic_strategy_selects_one_block_and_decreases_nll():
    data = simulate_spatial_data(n_train=45, n_test=20, seed=31)
    model = CorrelatedNaturalGradientRegressor(
        n_estimators=5,
        max_depth=1,
        min_samples_leaf=6,
        split_search="proposal",
        scale_geometry="profiled",
        update_strategy="noncyclic",
        random_state=5,
    ).fit(
        data.x_train,
        data.s_train,
        data.y_train,
        init_log_gp_variance=data.log_gp_variance,
        init_log_lengthscale=data.log_lengthscale,
    )
    assert len(model.mu_updates_) + len(model.eta_updates_) == 5
    assert all(item["selected_block"] in {"mu", "eta"} for item in model.history_)
    assert np.all(np.diff([item["nll"] for item in model.history_]) <= 1e-9)
    marginal_mean, marginal_variance = model.predict(data.x_test, data.s_test)
    joint_mean, joint_covariance = model.predict_joint(data.x_test, data.s_test)
    assert np.allclose(marginal_mean, joint_mean)
    assert np.allclose(marginal_variance, np.diag(joint_covariance))
    assert np.linalg.eigvalsh(joint_covariance)[0] > 0


def test_prediction_targets_encode_distinct_latent_effect_assumptions():
    rng = np.random.default_rng(41)
    n_fit, n_validation = 12, 5
    s_fit = rng.uniform(size=(n_fit, 2))
    s_validation = s_fit[:n_validation] + 0.01
    y_fit = rng.normal(size=n_fit)
    mu_fit = np.zeros(n_fit)
    eta_fit = np.full(n_fit, -1.5)
    y_validation = rng.normal(size=n_validation)
    mu_validation = np.zeros(n_validation)
    eta_validation = np.full(n_validation, -1.5)
    model = CorrelatedNaturalGradientRegressor(update_strategy="noncyclic")
    model.log_gp_variance_ = np.log(0.6)
    model.log_lengthscale_ = np.log(0.25)

    interpolation_risk = model._prediction_risk(
        y_fit,
        mu_fit,
        eta_fit,
        s_fit,
        y_validation,
        mu_validation,
        eta_validation,
        s_validation,
        "interpolation",
    )
    new_latent_risk = model._prediction_risk(
        y_fit,
        mu_fit,
        eta_fit,
        s_fit,
        y_validation,
        mu_validation,
        eta_validation,
        s_validation,
        "new_latent",
    )
    perturbed_new_latent_risk = model._prediction_risk(
        y_fit + 100.0,
        mu_fit,
        eta_fit,
        s_fit,
        y_validation,
        mu_validation,
        eta_validation,
        s_validation,
        "new_latent",
    )
    assert interpolation_risk != new_latent_risk
    assert np.isclose(new_latent_risk, perturbed_new_latent_risk)
    assert np.isfinite(gaussian_joint_nll(y_validation, mu_validation, np.eye(n_validation)))


def test_cached_prediction_risk_matches_uncached_formula():
    rng = np.random.default_rng(42)
    n_fit, n_validation = 14, 6
    spatial_fit = rng.uniform(size=(n_fit, 2))
    spatial_validation = rng.uniform(size=(n_validation, 2))
    y_fit = rng.normal(size=n_fit)
    mu_fit = rng.normal(scale=0.1, size=n_fit)
    eta_fit = np.full(n_fit, -1.2)
    y_validation = rng.normal(size=n_validation)
    mu_validation = rng.normal(scale=0.1, size=n_validation)
    eta_validation = np.full(n_validation, -1.1)
    model = CorrelatedNaturalGradientRegressor(update_strategy="paired")
    model.log_gp_variance_ = np.log(0.5)
    model.log_lengthscale_ = np.log(0.25)
    cache = model._round_kernel_cache(spatial_fit, [spatial_validation])
    state = marginal_state_from_kernel(y_fit, mu_fit, eta_fit, cache.construction)
    factor = model._predictive_factor(
        state,
        eta_validation,
        cache.validation[0],
        cache.cross[0],
        "interpolation",
    )
    cached = model._prediction_risk_cached(
        state,
        y_validation,
        mu_validation,
        cache.cross[0],
        factor,
        "interpolation",
    )
    uncached = model._prediction_risk(
        y_fit,
        mu_fit,
        eta_fit,
        spatial_fit,
        y_validation,
        mu_validation,
        eta_validation,
        spatial_validation,
        "interpolation",
    )
    assert np.isclose(cached, uncached, rtol=1e-10, atol=1e-10)


def test_spatial_risk_schedule_is_replayed_on_all_observations():
    data = simulate_spatial_data(n_train=50, n_test=20, seed=43)
    first_split = spatial_block_split(data.s_train, 0.2, 17)
    second_split = spatial_block_split(data.s_train, 0.2, 17)
    assert np.array_equal(first_split[0], second_split[0])
    assert np.array_equal(first_split[1], second_split[1])
    assert np.intersect1d(*first_split).size == 0
    assert np.union1d(*first_split).size == data.y_train.size

    model = CorrelatedNaturalGradientRegressor(
        n_estimators=4,
        max_depth=1,
        min_samples_leaf=5,
        split_search="proposal",
        scale_geometry="profiled",
        update_strategy="noncyclic",
        selection_target="interpolation",
        selection_fraction=0.2,
        random_state=17,
    ).fit(
        data.x_train,
        data.s_train,
        data.y_train,
        init_log_gp_variance=data.log_gp_variance,
        init_log_lengthscale=data.log_lengthscale,
    )
    assert len(model.selection_history_) == model.n_estimators
    assert len(model.selection_schedule_) <= model.n_estimators
    assert [item["selected_block"] for item in model.history_] == list(model.selection_schedule_)
    assert len(model.mu_updates_) + len(model.eta_updates_) == len(model.selection_schedule_)
    assert model.train_mu_.size == data.y_train.size
    assert np.all(np.diff([item["nll"] for item in model.history_]) <= 1e-9)


def test_prediction_risk_path_supports_prespecified_early_stopping():
    data = simulate_spatial_data(n_train=45, n_test=15, seed=47)
    model = CorrelatedNaturalGradientRegressor(
        n_estimators=30,
        max_depth=1,
        min_samples_leaf=5,
        split_search="proposal",
        update_strategy="noncyclic",
        selection_target="interpolation",
        selection_patience=2,
        learning_rate=1e-12,
        random_state=19,
    ).fit(
        data.x_train,
        data.s_train,
        data.y_train,
        init_log_gp_variance=data.log_gp_variance,
        init_log_lengthscale=data.log_lengthscale,
    )
    assert len(model.selection_history_) < model.n_estimators
    assert len(model.selection_schedule_) <= len(model.selection_history_)


def test_fisher_shrinkage_interpolates_diagonal_and_full_geometry():
    fisher = np.array([[2.0, 0.6], [0.6, 3.0]])
    diagonal = CorrelatedNaturalGradientRegressor._metric(fisher, 0.0)
    halfway = CorrelatedNaturalGradientRegressor._metric(fisher, 0.5)
    full = CorrelatedNaturalGradientRegressor._metric(fisher, 1.0)
    assert np.allclose(diagonal, np.diag(np.diag(fisher)))
    assert np.allclose(full, fisher)
    assert np.allclose(halfway, 0.5 * (diagonal + full))


def test_hybrid_prediction_risk_selects_and_replays_candidate_family():
    data = simulate_spatial_data(n_train=44, n_test=15, seed=53)
    model = CorrelatedNaturalGradientRegressor(
        n_estimators=3,
        max_depth=1,
        min_samples_leaf=5,
        split_search="hybrid",
        update_strategy="noncyclic",
        selection_target="interpolation",
        mean_fisher_shrinkage=0.5,
        scale_fisher_shrinkage=0.1,
        scale_learning_rate=0.05,
        scale_reg_lambda=0.05,
        random_state=23,
    ).fit(
        data.x_train,
        data.s_train,
        data.y_train,
        init_log_gp_variance=data.log_gp_variance,
        init_log_lengthscale=data.log_lengthscale,
    )
    for item in model.selection_history_:
        risks = item[
            "mean_candidate_validation_risks"
            if item["selected_block"] == "mu"
            else "eta_candidate_validation_risks"
        ]
        assert item["selected_split_search"] == min(risks, key=risks.get)
    assert model.selection_partition_schedule_ == [
        item["selected_split_search"]
        for item in model.selection_history_[: len(model.selection_schedule_)]
    ]


def test_scale_line_search_respects_parameter_specific_step_cap():
    data = simulate_spatial_data(n_train=30, n_test=10, seed=59)
    model = CorrelatedNaturalGradientRegressor(
        learning_rate=0.2,
        scale_learning_rate=0.1,
        max_abs_eta_update=0.02,
    )
    model.log_gp_variance_ = data.log_gp_variance
    model.log_lengthscale_ = data.log_lengthscale
    mu = np.full(data.y_train.size, data.y_train.mean())
    eta = np.full(data.y_train.size, np.log(np.var(data.y_train) + 1e-4))
    state = marginal_state(
        data.y_train,
        mu,
        eta,
        data.s_train,
        data.log_gp_variance,
        data.log_lengthscale,
    )
    step = model._line_search(
        data.y_train,
        mu,
        eta,
        data.s_train,
        np.ones(data.y_train.size),
        "eta",
        state.nll,
    )
    assert step <= 0.02 + 1e-12


def test_scale_update_budget_is_respected_by_selected_path():
    data = simulate_spatial_data(n_train=48, n_test=15, seed=61)
    model = CorrelatedNaturalGradientRegressor(
        n_estimators=12,
        max_depth=1,
        min_samples_leaf=5,
        split_search="proposal",
        update_strategy="noncyclic",
        selection_target="interpolation",
        scale_learning_rate=0.05,
        max_scale_updates=2,
        random_state=29,
    ).fit(
        data.x_train,
        data.s_train,
        data.y_train,
        init_log_gp_variance=data.log_gp_variance,
        init_log_lengthscale=data.log_lengthscale,
    )
    assert sum(item["selected_block"] == "eta" for item in model.selection_history_) <= 2
    assert len(model.eta_updates_) <= 2


def test_paired_strategy_selects_joint_steps_and_replays_both_partitions():
    data = simulate_spatial_data(n_train=50, n_test=20, seed=71)
    model = CorrelatedNaturalGradientRegressor(
        n_estimators=6,
        max_depth=1,
        min_samples_leaf=5,
        split_search="hybrid",
        scale_geometry="profiled",
        update_strategy="paired",
        selection_target="interpolation",
        mean_fisher_shrinkage=0.5,
        scale_fisher_shrinkage=0.1,
        scale_learning_rate=0.05,
        scale_reg_lambda=0.05,
        random_state=31,
    ).fit(
        data.x_train,
        data.s_train,
        data.y_train,
        init_log_gp_variance=data.log_gp_variance,
        init_log_lengthscale=data.log_lengthscale,
    )

    assert model.selection_schedule_
    assert set(model.selection_schedule_) <= {"mu", "eta", "both"}
    assert len(model.selection_mean_partition_schedule_) == len(model.selection_schedule_)
    assert len(model.selection_eta_partition_schedule_) == len(model.selection_schedule_)
    for item in model.selection_history_:
        mean_gains = item["mean_candidate_construction_gains"]
        assert item["selected_mean_search"] == max(mean_gains, key=mean_gains.get)
        eta_gains = item["eta_candidate_construction_gains"]
        if eta_gains:
            assert item["selected_eta_search"] == max(eta_gains, key=eta_gains.get)
        assert any(
            mean_step == 0.0 and eta_step == 0.0
            for _, _, mean_step, eta_step in item["joint_step_risks"]
        )
    assert len(model.mu_updates_) == sum(
        selected in {"mu", "both"} for selected in model.selection_schedule_
    )
    assert len(model.eta_updates_) == sum(
        selected in {"eta", "both"} for selected in model.selection_schedule_
    )
    assert [item["selected_block"] for item in model.history_] == list(model.selection_schedule_)
    assert np.all(np.diff([item["nll"] for item in model.history_]) <= 1e-9)


def test_paired_selector_can_choose_explicit_no_update_and_stop():
    data = simulate_spatial_data(n_train=45, n_test=15, seed=73)
    model = CorrelatedNaturalGradientRegressor(
        n_estimators=10,
        max_depth=1,
        min_samples_leaf=5,
        split_search="proposal",
        update_strategy="paired",
        selection_target="interpolation",
        learning_rate=1e-12,
        scale_learning_rate=1e-12,
        random_state=37,
    ).fit(
        data.x_train,
        data.s_train,
        data.y_train,
        init_log_gp_variance=data.log_gp_variance,
        init_log_lengthscale=data.log_lengthscale,
    )

    assert model.selection_schedule_ == []
    assert model.selection_history_[0]["selected_block"] == "none"
    assert model.history_ == []
    assert model.mu_updates_ == []
    assert model.eta_updates_ == []


def test_repeated_spatial_blocks_are_disjoint_and_reproducible():
    rng = np.random.default_rng(79)
    spatial = rng.uniform(size=(60, 2))
    first = repeated_spatial_block_split(spatial, 0.2, 3, 41)
    second = repeated_spatial_block_split(spatial, 0.2, 3, 41)
    construction, blocks = first
    assert np.array_equal(construction, second[0])
    assert all(np.array_equal(left, right) for left, right in zip(blocks, second[1]))
    validation = np.concatenate(blocks)
    assert len(blocks) == 3
    assert validation.size == 12
    assert np.unique(validation).size == validation.size
    assert np.intersect1d(construction, validation).size == 0
    assert np.union1d(construction, validation).size == spatial.shape[0]


def test_scale_candidate_must_clear_paired_standard_error_gate():
    model = CorrelatedNaturalGradientRegressor(
        update_strategy="paired",
        scale_selection_se_multiplier=1.0,
    )
    current = np.ones(3)

    def candidate(risks, mean_step, eta_step):
        return {
            "block_risks": np.asarray(risks, dtype=float),
            "mean_step": mean_step,
            "eta_step": eta_step,
            "construction_nll": 0.0,
        }

    noisy = [
        candidate([1.0, 1.0, 1.0], 0.0, 0.0),
        candidate([0.97, 0.97, 0.97], 0.1, 0.0),
        candidate([0.80, 1.10, 0.80], 0.1, 0.05),
    ]
    selected, diagnostics = model._select_repeated_risk_candidate(noisy, current)
    assert selected["eta_step"] == 0.0
    assert not diagnostics["scale_accepted"]

    stable = [
        candidate([1.0, 1.0, 1.0], 0.0, 0.0),
        candidate([0.97, 0.97, 0.97], 0.1, 0.0),
        candidate([0.90, 0.90, 0.90], 0.1, 0.05),
    ]
    selected, diagnostics = model._select_repeated_risk_candidate(stable, current)
    assert selected["eta_step"] > 0.0
    assert diagnostics["scale_accepted"]


def test_declared_minimum_improvement_can_retain_current_model():
    model = CorrelatedNaturalGradientRegressor(
        update_strategy="paired",
        selection_min_improvement=0.02,
    )
    evaluated = [
        {
            "block_risks": np.array([1.0, 1.0, 1.0]),
            "mean_step": 0.0,
            "eta_step": 0.0,
            "construction_nll": 1.0,
        },
        {
            "block_risks": np.array([0.99, 0.99, 0.99]),
            "mean_step": 0.1,
            "eta_step": 0.0,
            "construction_nll": 0.9,
        },
    ]
    selected, diagnostics = model._select_repeated_risk_candidate(evaluated, np.ones(3))
    assert selected["mean_step"] == 0.0
    assert selected["eta_step"] == 0.0
    assert diagnostics["selected_risk_difference"] == 0.0
