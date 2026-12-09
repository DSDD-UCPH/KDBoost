import numpy as np
import pytest

from kdboost import (
    LowRankCoregionalization,
    LowRankGaussianBoostRegressor,
    DenseMultiOutputGaussianSolver,
    FullCoregionalization,
    MultivariateGaussianEngine,
    StructuredKroneckerGaussianSolver,
    covariance_correlation,
    effective_rank,
    predictive_blocks,
    select_rank_by_joint_nlpd,
)
from kdboost.multivariate_gaussian import covariance_from_parameters


def random_problem(n=9, q=3, seed=42):
    rng = np.random.default_rng(seed)
    locations = np.linspace(0.0, 1.0, n)
    kernel = np.exp(-0.5 * ((locations[:, None] - locations[None, :]) / 0.25) ** 2)
    loadings = rng.normal(scale=0.25, size=(q, min(2, q)))
    b = np.diag(np.linspace(0.2, 0.5, q)) + loadings @ loadings.T
    residual = np.linspace(0.1, 0.3, q)
    vector = rng.normal(size=n * q)
    return kernel, b, residual, vector


@pytest.mark.parametrize("q", [1, 2, 5])
def test_structured_solver_agrees_with_dense_reference(q):
    kernel, b, residual, vector = random_problem(q=q)
    solver = StructuredKroneckerGaussianSolver(kernel, b, residual)
    reference = DenseMultiOutputGaussianSolver(kernel, b, residual)
    dense = np.kron(kernel, b) + np.kron(np.eye(len(kernel)), np.diag(residual))
    dense += 1e-8 * np.eye(dense.shape[0])
    sign, logdet = np.linalg.slogdet(dense)
    assert sign > 0
    assert np.allclose(solver.solve(vector), np.linalg.solve(dense, vector), atol=2e-10)
    assert np.isclose(solver.log_determinant(), logdet, atol=2e-10)
    expected_nll = 0.5 * (
        vector @ np.linalg.solve(dense, vector) + logdet + vector.size * np.log(2.0 * np.pi)
    )
    assert np.isclose(solver.gaussian_nll(vector), expected_nll, atol=2e-10)
    assert np.allclose(solver.solve(vector), reference.solve(vector), atol=2e-10)
    assert np.isclose(solver.log_determinant(), reference.log_determinant(), atol=2e-10)


def test_low_rank_construction_r_zero_and_rank_one_limits():
    diagonal = LowRankCoregionalization(4, rank=0)
    covariance, derivatives = diagonal.decode(np.log([0.2, 0.3, 0.4, 0.5]))
    assert covariance.loadings.shape == (4, 0)
    assert np.allclose(covariance.matrix, np.diag(covariance.delta**2))
    assert derivatives.shape == (4, 4, 4)

    rank_one = LowRankCoregionalization(4, rank=1)
    parameters = np.r_[np.full(4, np.log(1e-6)), [0.2, -0.3, 0.1, 0.4]]
    covariance, _ = rank_one.decode(parameters)
    expected = np.outer(covariance.loadings[:, 0], covariance.loadings[:, 0])
    assert np.allclose(covariance.matrix, expected, atol=1.1e-12)
    assert np.linalg.eigvalsh(covariance.matrix)[0] > 0.0


def test_low_rank_covariance_derivatives_match_finite_differences():
    parameterization = LowRankCoregionalization(3, rank=2)
    parameters = np.array([-0.4, -0.2, 0.1, 0.2, -0.1, 0.3, 0.4, -0.2, 0.1])
    _, derivatives = parameterization.decode(parameters)
    for index in range(len(parameters)):
        left, right = parameters.copy(), parameters.copy()
        left[index] -= 1e-6
        right[index] += 1e-6
        finite = (
            parameterization.decode(right)[0].matrix - parameterization.decode(left)[0].matrix
        ) / 2e-6
        assert np.allclose(derivatives[index], finite, rtol=2e-6, atol=1e-9)


def test_low_rank_fit_enforces_standardized_variance_floors():
    from kdboost.multioutput_optimization import fit_low_rank_covariance

    rng = np.random.default_rng(2026)
    y = rng.normal(scale=1e-4, size=(12, 3))
    floor = 1e-3
    result = fit_low_rank_covariance(
        MultivariateGaussianEngine(np.eye(len(y))),
        y,
        np.zeros_like(y),
        rank=1,
        minimum_variance=floor,
        loading_penalty=0.1,
    )
    assert np.all(result.covariance.delta**2 >= floor * (1.0 - 1e-12))
    assert np.all(np.diag(result.r) >= floor * (1.0 - 1e-12))
    assert np.linalg.eigvalsh(result.b)[0] >= floor * (1.0 - 1e-12)


def test_full_coregionalization_round_trip():
    b = np.array([[0.7, 0.2, -0.1], [0.2, 0.5, 0.05], [-0.1, 0.05, 0.4]])
    parameterization = FullCoregionalization(3)
    recovered, derivatives = parameterization.decode(parameterization.encode(b))
    assert np.allclose(recovered, b)
    assert derivatives.shape == (6, 3, 3)


def test_low_rank_likelihood_gradient_matches_finite_differences():
    kernel, _, _, vector = random_problem(n=7, q=3)
    y = vector.reshape(7, 3)
    engine = MultivariateGaussianEngine(kernel)
    parameterization = LowRankCoregionalization(3, rank=1)
    b_parameters = np.array([-0.3, -0.2, -0.1, 0.2, -0.1, 0.3])
    r_parameters = np.array([-0.6, -0.5, -0.4])
    covariance, db = parameterization.decode(b_parameters)
    r, dr = covariance_from_parameters(r_parameters, 3, diagonal=True)
    state = engine.condition(y, np.zeros_like(y), covariance.matrix, r)
    analytic = state.covariance_gradient(db, dr)
    combined = np.r_[b_parameters, r_parameters]

    def objective(parameters):
        candidate, _ = parameterization.decode(parameters[: len(b_parameters)])
        candidate_r, _ = covariance_from_parameters(
            parameters[len(b_parameters) :], 3, diagonal=True
        )
        return engine.condition(
            y, np.zeros_like(y), candidate.matrix, candidate_r
        ).negative_log_marginal_likelihood

    finite = np.empty_like(combined)
    for index in range(len(combined)):
        left, right = combined.copy(), combined.copy()
        left[index] -= 1e-5
        right[index] += 1e-5
        finite[index] = (objective(right) - objective(left)) / 2e-5
    assert np.allclose(analytic, finite, rtol=2e-5, atol=2e-6)


def test_output_and_observation_permutations_preserve_likelihood():
    kernel, b, residual, vector = random_problem(n=8, q=3)
    values = vector.reshape(8, 3)
    baseline = StructuredKroneckerGaussianSolver(kernel, b, residual)
    output_order = np.array([2, 0, 1])
    output_solver = StructuredKroneckerGaussianSolver(
        kernel, b[np.ix_(output_order, output_order)], residual[output_order]
    )
    assert np.isclose(
        baseline.gaussian_nll(values.ravel()),
        output_solver.gaussian_nll(values[:, output_order].ravel()),
    )
    observation_order = np.array([4, 0, 7, 2, 1, 6, 3, 5])
    observation_solver = StructuredKroneckerGaussianSolver(
        kernel[np.ix_(observation_order, observation_order)], b, residual
    )
    assert np.isclose(
        baseline.gaussian_nll(values.ravel()),
        observation_solver.gaussian_nll(values[observation_order].ravel()),
    )


def test_block_prediction_agrees_with_full_joint_prediction():
    q, n_train = 3, 8
    locations = np.linspace(0.0, 1.0, n_train + 3)
    full_kernel = np.exp(-0.5 * ((locations[:, None] - locations[None, :]) / 0.2) ** 2)
    train, test = np.arange(n_train), np.arange(n_train, n_train + 3)
    _, b, residual, vector = random_problem(n=n_train, q=q)
    y = vector.reshape(n_train, q)
    state = MultivariateGaussianEngine(full_kernel[np.ix_(train, train)]).condition(
        y, np.zeros_like(y), b, np.diag(residual)
    )
    cross = full_kernel[np.ix_(test, train)]
    test_kernel = full_kernel[np.ix_(test, test)]
    mean = np.zeros((len(test), q))
    full_mean, full_covariance = state.predict(mean, cross, test_kernel)
    block_mean, marginal_variance, blocks = predictive_blocks(state, mean, cross, test_kernel)
    expected_blocks = np.stack(
        [full_covariance[i * q : (i + 1) * q, i * q : (i + 1) * q] for i in range(len(test))]
    )
    assert np.allclose(block_mean, full_mean, atol=1e-10)
    assert np.allclose(blocks, expected_blocks, atol=1e-10)
    assert np.allclose(marginal_variance, np.diagonal(expected_blocks, axis1=1, axis2=2))


def test_independent_output_limit_separates_precision_solves():
    kernel, _, residual, vector = random_problem(n=7, q=3)
    b = np.diag([0.2, 0.4, 0.6])
    values = vector.reshape(7, 3)
    solved = StructuredKroneckerGaussianSolver(kernel, b, residual).solve(vector).reshape(7, 3)
    for output in range(3):
        covariance = b[output, output] * kernel + residual[output] * np.eye(7)
        covariance += 1e-8 * np.eye(7)
        assert np.allclose(solved[:, output], np.linalg.solve(covariance, values[:, output]))


def test_covariance_diagnostics_are_invariant_to_factor_rotation():
    rng = np.random.default_rng(8)
    loadings = rng.normal(size=(5, 2))
    rotation, _ = np.linalg.qr(rng.normal(size=(2, 2)))
    b = np.diag(np.linspace(0.1, 0.3, 5)) + loadings @ loadings.T
    rotated = np.diag(np.linspace(0.1, 0.3, 5)) + (loadings @ rotation) @ (loadings @ rotation).T
    assert np.allclose(b, rotated)
    assert np.allclose(covariance_correlation(b), covariance_correlation(rotated))
    assert np.isclose(effective_rank(b), effective_rank(rotated))


def test_arbitrary_output_boosting_smoke():
    rng = np.random.default_rng(19)
    x = np.linspace(0.0, 1.0, 28)[:, None]
    kernel = np.exp(-0.5 * ((x - x.T) / 0.18) ** 2)
    signal = np.sin(5.0 * x[:, 0])
    y = np.column_stack([signal, -0.5 * signal, 0.3 * signal])
    y += rng.normal(scale=0.15, size=y.shape)
    model = LowRankGaussianBoostRegressor(
        rank=1,
        n_estimators=4,
        covariance_update_interval=2,
        min_samples_leaf=4,
        random_state=3,
    ).fit(x, y, kernel)
    assert model.b_.shape == (3, 3)
    assert model.r_.shape == (3, 3)
    assert np.linalg.eigvalsh(model.b_)[0] > 0.0
    assert np.allclose(model.r_, np.diag(np.diag(model.r_)))


def test_rank_selection_uses_validation_joint_nlpd():
    rng = np.random.default_rng(4)
    locations = np.linspace(0.0, 1.0, 22)
    kernel = np.exp(-0.5 * ((locations[:, None] - locations[None, :]) / 0.2) ** 2)
    train, validation = np.arange(16), np.arange(16, 22)
    x = locations[:, None]
    y = rng.normal(size=(22, 2))
    result = select_rank_by_joint_nlpd(
        x[train],
        y[train],
        kernel[np.ix_(train, train)],
        x[validation],
        y[validation],
        kernel[np.ix_(validation, train)],
        kernel[np.ix_(validation, validation)],
        candidate_ranks=(0, 1),
        model_kwargs={
            "n_estimators": 1,
            "covariance_update_interval": 1,
            "min_samples_leaf": 4,
            "random_state": 2,
        },
    )
    assert result.selected_rank == min(result.scores, key=result.scores.get)
    assert result.best_rank == result.selected_rank
    assert set(result.models) == {0, 1}


def test_rank_selection_tolerance_prefers_the_smallest_supported_rank():
    rng = np.random.default_rng(4)
    locations = np.linspace(0.0, 1.0, 18)
    kernel = np.exp(-0.5 * ((locations[:, None] - locations[None, :]) / 0.2) ** 2)
    train, validation = np.arange(13), np.arange(13, 18)
    y = rng.normal(size=(18, 2))
    result = select_rank_by_joint_nlpd(
        locations[train, None],
        y[train],
        kernel[np.ix_(train, train)],
        locations[validation, None],
        y[validation],
        kernel[np.ix_(validation, train)],
        kernel[np.ix_(validation, validation)],
        candidate_ranks=(0, 1),
        selection_tolerance=1e6,
        model_kwargs={
            "n_estimators": 1,
            "covariance_update_interval": 1,
            "min_samples_leaf": 3,
            "random_state": 2,
        },
    )
    assert result.selected_rank == 0
    assert result.best_rank in (0, 1)


def test_fitted_low_rank_model_is_output_permutation_equivariant():
    rng = np.random.default_rng(12)
    x = np.linspace(0.0, 1.0, 18)[:, None]
    kernel = np.exp(-0.5 * ((x - x.T) / 0.2) ** 2)
    signal = np.sin(4.0 * x[:, 0])
    y = np.column_stack([signal, -0.5 * signal, 0.2 * signal])
    y += rng.normal(scale=0.2, size=y.shape)
    permutation = np.array([2, 0, 1])
    inverse = np.argsort(permutation)
    settings = dict(
        rank=1,
        n_estimators=2,
        covariance_update_interval=1,
        covariance_max_iterations=150,
        min_samples_leaf=3,
        random_state=5,
    )
    normal = LowRankGaussianBoostRegressor(**settings).fit(x, y, kernel)
    permuted = LowRankGaussianBoostRegressor(**settings).fit(x, y[:, permutation], kernel)
    assert np.allclose(normal.b_, permuted.b_[np.ix_(inverse, inverse)], atol=2e-7)
    assert np.allclose(normal.r_, permuted.r_[np.ix_(inverse, inverse)], atol=2e-7)
    assert np.allclose(normal.tabular_mean(x), permuted.tabular_mean(x)[:, inverse], atol=2e-7)
