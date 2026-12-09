"""Public-interface behavior and exact research-engine parity."""

import numpy as np
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV

from kdboost import KDBoostClassifier, KDBoostRegressor, RBFKernel
from kdboost.binary_classification import FisherLaplaceBinaryClassifier
from kdboost.correlated_fisher_spatial import CorrelatedNaturalGradientRegressor


def data():
    rng = np.random.default_rng(18)
    X = rng.normal(size=(32, 2))
    S = rng.uniform(size=(32, 3))
    y = X[:, 0] + 0.3 * S[:, 0] + rng.normal(scale=0.1, size=32)
    return X, S, y


def test_regression_matches_engine_and_additive_contributions():
    X, S, y = data()
    kwargs = dict(n_estimators=2, min_samples_leaf=4, random_state=7)
    model = KDBoostRegressor(**kwargs).fit(X, y, structured=S)
    reference = CorrelatedNaturalGradientRegressor(**kwargs).fit(
        X, S, y, init_log_gp_variance=0.0, init_log_lengthscale=0.0
    )
    expected_mean, expected_cov = reference.predict_joint(X[:6], S[:6])
    mean, covariance = model.predict_joint(X[:6], structured=S[:6])
    np.testing.assert_array_equal(mean, expected_mean)
    np.testing.assert_array_equal(covariance, expected_cov)
    mean, std = model.predict(X[:6], structured=S[:6], return_std=True)
    np.testing.assert_allclose(std**2, np.diag(expected_cov))
    components = model.predict_components(X[:6], structured=S[:6])
    np.testing.assert_allclose(
        model.reference_contributions(X[:6], structured=S[:6]).sum(axis=1),
        components["gp_correction"],
        atol=1e-12,
    )
    np.testing.assert_array_equal(components["mean"], mean)
    np.testing.assert_array_equal(model.predict_distribution(X[:6], structured=S[:6]).mean(), mean)
    assert np.isfinite(model.score(X, y, structured=S))


def test_classifier_labels_and_binary_engine_parity():
    X, S, _ = data()
    encoded = (X[:, 0] > 0).astype(int)
    labels = np.where(encoded, "stimulated", "control")
    kwargs = dict(n_estimators=2, min_samples_leaf=4, random_state=7)
    model = KDBoostClassifier(**kwargs).fit(X, labels, structured=S)
    K = RBFKernel().matrix(S, S, [0.0, 0.0])
    reference = FisherLaplaceBinaryClassifier(**kwargs).fit(X, encoded, K)
    np.testing.assert_array_equal(
        model.predict_proba(X, structured=S), reference.predict_proba(X, K, K)
    )
    assert set(model.predict(X, structured=S)) <= set(labels)
    assert np.isfinite(model.score(X, labels, structured=S))
    assert is_classifier(model)


def test_multiclass_probabilities_and_unfitted_clone():
    X, S, _ = data()
    labels = np.arange(len(X)) % 3
    model = KDBoostClassifier(n_estimators=1, min_samples_leaf=4).fit(X, labels, structured=S)
    probability = model.predict_proba(X[:3], structured=S[:3])
    assert probability.shape == (3, 3)
    np.testing.assert_allclose(probability.sum(axis=1), 1.0)
    with pytest.raises(NotFittedError):
        clone(model).predict(X)


def test_clone_set_params_and_grid_search():
    X, _, y = data()
    model = KDBoostRegressor(n_estimators=1, min_samples_leaf=4, kernel=RBFKernel())
    copied = clone(model).set_params(max_depth=1)
    assert copied.get_params()["max_depth"] == 1
    assert is_regressor(copied)
    search = GridSearchCV(copied, {"reg_lambda": [0.01, 0.1]}, cv=2).fit(X, y)
    assert search.predict(X[:3]).shape == (3,)


def test_invalid_and_misaligned_inputs():
    X, S, y = data()
    model = KDBoostRegressor(n_estimators=1, min_samples_leaf=4)
    with pytest.raises(NotFittedError):
        model.predict(X)
    with pytest.raises(ValueError):
        model.fit(X, y, structured=S[:-1])
    model.fit(X, y, structured=S)
    for bad_X, bad_S in [(X, None), (X, S[:-1]), (X[:, :1], S), (X, S[:, :1])]:
        with pytest.raises(ValueError):
            model.predict(bad_X, structured=bad_S)
    S[0, 0] = np.nan
    with pytest.raises(ValueError):
        model.predict(X, structured=S)
    with pytest.raises(ValueError):
        KDBoostClassifier().fit(X, np.ones(len(X)))
