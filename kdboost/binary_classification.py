"""Experimental Bernoulli KDBoost using the existing Fisher-Laplace engine."""

import numpy as np
from scipy.special import expit

from .response_families import BernoulliResponseFamily
from .student_t_mean_boosting import FisherLaplaceMeanBoostRegressor


class FisherLaplaceBinaryClassifier(FisherLaplaceMeanBoostRegressor):
    """Mean-tree Bernoulli classifier with a fixed latent GP covariance."""

    def __init__(self, **kwargs):
        if "family" in kwargs:
            raise TypeError("FisherLaplaceBinaryClassifier fixes the Bernoulli family")
        super().__init__(family=BernoulliResponseFamily(), **kwargs)

    def _initial_location(self, y):
        probability = np.clip(np.mean(y), 1e-6, 1.0 - 1e-6)
        return float(np.log(probability / (1.0 - probability)))

    def fit(self, x, y, kernel):
        y = np.asarray(y, float).ravel()
        if not np.all((y == 0.0) | (y == 1.0)) or np.unique(y).size != 2:
            raise ValueError("binary classification requires both zero and one labels")
        return super().fit(x, y, kernel, 0.0)

    def predict_proba(self, x, cross_kernel, test_kernel):
        probability, _ = self.predict_moments(x, cross_kernel, test_kernel, 0.0)
        probability = np.clip(probability, 1e-9, 1.0 - 1e-9)
        return np.column_stack((1.0 - probability, probability))

    def predict_plugin_proba(self, x, cross_kernel, test_kernel):
        """Return probabilities evaluated at the latent predictive mean."""
        tabular = self.tabular_mean(x)
        latent_mean, _ = self.latent_state_.latent_predictive(cross_kernel, test_kernel)
        probability = np.clip(expit(tabular + latent_mean), 1e-9, 1.0 - 1e-9)
        return np.column_stack((1.0 - probability, probability))

    def predict_latent_moments(self, cross_kernel, test_kernel):
        """Expose latent GP predictive mean and marginal variance."""
        mean, covariance = self.latent_state_.latent_predictive(cross_kernel, test_kernel)
        return mean, np.maximum(np.diag(covariance), 0.0)

    def predict(self, x, cross_kernel, test_kernel):
        return (self.predict_proba(x, cross_kernel, test_kernel)[:, 1] >= 0.5).astype(int)
