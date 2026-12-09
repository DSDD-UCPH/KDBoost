"""One-versus-rest multiclass composition for Bernoulli KDBoost."""

from __future__ import annotations

import numpy as np

from .binary_classification import FisherLaplaceBinaryClassifier


class OneVsRestFisherLaplaceClassifier:
    """Multiclass classifier composed of Bernoulli latent-GP models.

    Each class receives an independently fitted Bernoulli KDBoost model using
    the same tabular inputs and structured covariance.  Positive-class
    probabilities are normalized to the simplex at prediction time.  This is
    intentionally a small, explicit bridge to multiclass prediction; it is
    not a coupled multinomial/softmax latent-Gaussian likelihood.
    """

    def __init__(self, **binary_kwargs):
        self.binary_kwargs = dict(binary_kwargs)

    @staticmethod
    def _normalize(probabilities):
        probabilities = np.clip(np.asarray(probabilities, float), 1e-12, 1.0)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def fit(self, x, y, kernel):
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        if self.classes_.size < 2:
            raise ValueError("multiclass classification requires at least two classes")
        self.models_ = []
        base_seed = int(self.binary_kwargs.get("random_state", 0))
        for index, label in enumerate(self.classes_):
            kwargs = {**self.binary_kwargs, "random_state": base_seed + index}
            model = FisherLaplaceBinaryClassifier(**kwargs).fit(
                x, (y == label).astype(float), kernel
            )
            self.models_.append(model)
        return self

    def predict_proba(self, x, cross_kernel, test_kernel):
        probabilities = np.column_stack(
            [model.predict_proba(x, cross_kernel, test_kernel)[:, 1] for model in self.models_]
        )
        return self._normalize(probabilities)

    def predict_plugin_proba(self, x, cross_kernel, test_kernel):
        probabilities = np.column_stack(
            [
                model.predict_plugin_proba(x, cross_kernel, test_kernel)[:, 1]
                for model in self.models_
            ]
        )
        return self._normalize(probabilities)

    def predict_latent_variances(self, cross_kernel, test_kernel):
        return np.column_stack(
            [model.predict_latent_moments(cross_kernel, test_kernel)[1] for model in self.models_]
        )

    def predict(self, x, cross_kernel, test_kernel):
        indices = np.argmax(self.predict_proba(x, cross_kernel, test_kernel), axis=1)
        return self.classes_[indices]
