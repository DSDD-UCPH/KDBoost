"""Pairwise and Dirichlet-Gaussian multiclass KDBoost alternatives."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.special import softmax

from .binary_classification import FisherLaplaceBinaryClassifier
from .multivariate_gaussian import MultivariateGaussianBoostRegressor


class PairwiseFisherLaplaceClassifier:
    """Pairwise Bernoulli KDBoost with least-squares probability coupling."""

    def __init__(self, **binary_kwargs):
        self.binary_kwargs = dict(binary_kwargs)

    def fit(self, x, y, kernel):
        x, y, kernel = np.asarray(x, float), np.asarray(y), np.asarray(kernel, float)
        self.classes_ = np.unique(y)
        if self.classes_.size < 2:
            raise ValueError("pairwise classification requires at least two classes")
        self.models_, self.pairs_ = [], list(combinations(range(len(self.classes_)), 2))
        base_seed = int(self.binary_kwargs.get("random_state", 0))
        for fit_index, (left, right) in enumerate(self.pairs_):
            take = np.flatnonzero((y == self.classes_[left]) | (y == self.classes_[right]))
            kwargs = {**self.binary_kwargs, "random_state": base_seed + fit_index}
            model = FisherLaplaceBinaryClassifier(**kwargs).fit(
                x[take],
                (y[take] == self.classes_[right]).astype(float),
                kernel[np.ix_(take, take)],
            )
            self.models_.append(model)
            model.training_indices_ = take
        return self

    def _couple(self, pair_probabilities):
        n, c = pair_probabilities.shape[0], len(self.classes_)
        incidence = np.zeros((len(self.pairs_) + 1, c))
        for row, (left, right) in enumerate(self.pairs_):
            incidence[row, left], incidence[row, right] = -1.0, 1.0
        incidence[-1] = 1.0
        inverse = np.linalg.pinv(incidence)
        rhs = np.zeros((n, len(self.pairs_) + 1))
        clipped = np.clip(pair_probabilities, 1e-9, 1.0 - 1e-9)
        rhs[:, :-1] = np.log(clipped / (1.0 - clipped))
        return softmax(rhs @ inverse.T, axis=1)

    def predict_proba(self, x, cross_kernel, test_kernel):
        cross_kernel = np.asarray(cross_kernel, float)
        probabilities = []
        for model in self.models_:
            cross = cross_kernel[:, model.training_indices_]
            probabilities.append(model.predict_proba(x, cross, test_kernel)[:, 1])
        return self._couple(np.column_stack(probabilities))

    def predict(self, x, cross_kernel, test_kernel):
        return self.classes_[np.argmax(self.predict_proba(x, cross_kernel, test_kernel), axis=1)]


class DirichletGaussianKDBoostClassifier:
    """Dirichlet label construction using multivariate Gaussian KDBoost.

    Gamma labels are approximated by log-normal targets.  The label-dependent
    log variances are summarized by a diagonal residual covariance because the
    current multivariate Gaussian engine has constant output noise.
    """

    def __init__(self, *, dirichlet_alpha=0.1, gp_variance=0.25, **boost_kwargs):
        if dirichlet_alpha <= 0.0 or gp_variance <= 0.0:
            raise ValueError("Dirichlet concentration and GP variance must be positive")
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.gp_variance = float(gp_variance)
        self.boost_kwargs = dict(boost_kwargs)

    def fit(self, x, y, kernel):
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        if self.classes_.size < 2:
            raise ValueError("classification requires at least two classes")
        indices = np.searchsorted(self.classes_, y)
        concentration = np.full((len(y), len(self.classes_)), self.dirichlet_alpha)
        concentration[np.arange(len(y)), indices] += 1.0
        log_variance = np.log1p(1.0 / concentration)
        transformed = np.log(concentration) - 0.5 * log_variance
        b = self.gp_variance * np.eye(len(self.classes_))
        r = np.diag(log_variance.mean(axis=0))
        self.model_ = MultivariateGaussianBoostRegressor(**self.boost_kwargs).fit(
            x, transformed, kernel, b, r
        )
        return self

    def predict_proba(self, x, cross_kernel, test_kernel):
        mean, covariance = self.model_.predict(x, cross_kernel, test_kernel, include_noise=False)
        variance = np.diag(covariance).reshape(mean.shape)
        weights = np.exp(np.clip(mean + 0.5 * variance, -40.0, 40.0))
        return weights / weights.sum(axis=1, keepdims=True)

    def predict(self, x, cross_kernel, test_kernel):
        return self.classes_[np.argmax(self.predict_proba(x, cross_kernel, test_kernel), axis=1)]
