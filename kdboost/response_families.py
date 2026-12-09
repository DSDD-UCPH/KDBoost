"""Response-family primitives for latent-Gaussian KDBoost models.

Families operate on observation-wise location and log scale-variance
predictors.  They deliberately do not perform latent-Gaussian inference; that
responsibility belongs to :mod:`kdboost.latent_inference`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, gammaln


LOG_2PI = float(np.log(2.0 * np.pi))


@dataclass(frozen=True)
class FamilyScore:
    """Observation-wise likelihood scores for the two predictors."""

    location: np.ndarray
    log_variance: np.ndarray


@dataclass(frozen=True)
class FamilyInformation:
    """Observation-wise symmetric information matrices."""

    location_location: np.ndarray
    location_log_variance: np.ndarray
    log_variance_log_variance: np.ndarray


def _inputs(y, location, log_variance):
    arrays = tuple(np.asarray(value, dtype=float).ravel() for value in (y, location, log_variance))
    if len({array.size for array in arrays}) != 1:
        raise ValueError("y, location, and log_variance must have equal lengths")
    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("family inputs must be finite")
    return arrays


class ResponseFamily(ABC):
    """Minimal conditional response-family interface."""

    name: str

    @abstractmethod
    def log_likelihood(self, y, location, log_variance) -> np.ndarray:
        """Return one conditional log-likelihood contribution per observation."""

    @abstractmethod
    def score(self, y, location, log_variance) -> FamilyScore:
        """Return derivatives of log likelihood with respect to both predictors."""

    @abstractmethod
    def observed_information(self, y, location, log_variance) -> FamilyInformation:
        """Return negative observed Hessian contributions."""

    @abstractmethod
    def expected_fisher(self, location, log_variance) -> FamilyInformation:
        """Return conditional expected Fisher information contributions."""

    @abstractmethod
    def predictive_moments(
        self, location, log_variance, latent_mean, latent_variance
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return marginal observation mean and variance."""


class GaussianResponseFamily(ResponseFamily):
    name = "gaussian"

    def log_likelihood(self, y, location, log_variance):
        y, location, log_variance = _inputs(y, location, log_variance)
        residual = y - location
        return -0.5 * (LOG_2PI + log_variance + residual**2 * np.exp(-log_variance))

    def score(self, y, location, log_variance):
        y, location, log_variance = _inputs(y, location, log_variance)
        residual = y - location
        standardized_square = residual**2 * np.exp(-log_variance)
        return FamilyScore(
            location=residual * np.exp(-log_variance),
            log_variance=0.5 * (standardized_square - 1.0),
        )

    def observed_information(self, y, location, log_variance):
        y, location, log_variance = _inputs(y, location, log_variance)
        residual = y - location
        inverse_variance = np.exp(-log_variance)
        return FamilyInformation(
            location_location=inverse_variance,
            location_log_variance=residual * inverse_variance,
            log_variance_log_variance=0.5 * residual**2 * inverse_variance,
        )

    def expected_fisher(self, location, log_variance):
        location = np.asarray(location, float).ravel()
        log_variance = np.asarray(log_variance, float).ravel()
        if location.size != log_variance.size:
            raise ValueError("location and log_variance must have equal lengths")
        return FamilyInformation(
            location_location=np.exp(-log_variance),
            location_log_variance=np.zeros(location.size),
            log_variance_log_variance=np.full(location.size, 0.5),
        )

    def predictive_moments(self, location, log_variance, latent_mean, latent_variance):
        location, log_variance, latent_mean, latent_variance = (
            np.asarray(value, float).ravel()
            for value in (location, log_variance, latent_mean, latent_variance)
        )
        return location + latent_mean, np.exp(log_variance) + latent_variance


class StudentTResponseFamily(ResponseFamily):
    """Student-t location-scale response with ``log_variance = log(scale^2)``."""

    name = "student_t"

    def __init__(self, degrees_of_freedom: float = 5.0):
        if not np.isfinite(degrees_of_freedom) or degrees_of_freedom <= 2.0:
            raise ValueError("degrees_of_freedom must be finite and greater than 2")
        self.degrees_of_freedom = float(degrees_of_freedom)

    def log_likelihood(self, y, location, log_variance):
        y, location, log_variance = _inputs(y, location, log_variance)
        nu = self.degrees_of_freedom
        residual_square_over_scale = (y - location) ** 2 * np.exp(-log_variance)
        normalizer = (
            gammaln(0.5 * (nu + 1.0))
            - gammaln(0.5 * nu)
            - 0.5 * (np.log(nu * np.pi) + log_variance)
        )
        return normalizer - 0.5 * (nu + 1.0) * np.log1p(residual_square_over_scale / nu)

    def score(self, y, location, log_variance):
        y, location, log_variance = _inputs(y, location, log_variance)
        nu = self.degrees_of_freedom
        residual = y - location
        scale_variance = np.exp(log_variance)
        denominator = nu * scale_variance + residual**2
        return FamilyScore(
            location=(nu + 1.0) * residual / denominator,
            log_variance=0.5 * ((nu + 1.0) * residual**2 / denominator - 1.0),
        )

    def observed_information(self, y, location, log_variance):
        y, location, log_variance = _inputs(y, location, log_variance)
        nu = self.degrees_of_freedom
        residual = y - location
        nu_scale = nu * np.exp(log_variance)
        denominator_square = (nu_scale + residual**2) ** 2
        return FamilyInformation(
            location_location=(nu + 1.0) * (nu_scale - residual**2) / denominator_square,
            location_log_variance=(nu + 1.0) * residual * nu_scale / denominator_square,
            log_variance_log_variance=(
                0.5 * (nu + 1.0) * residual**2 * nu_scale / denominator_square
            ),
        )

    def expected_fisher(self, location, log_variance):
        location = np.asarray(location, float).ravel()
        log_variance = np.asarray(log_variance, float).ravel()
        if location.size != log_variance.size:
            raise ValueError("location and log_variance must have equal lengths")
        nu = self.degrees_of_freedom
        return FamilyInformation(
            location_location=(nu + 1.0) / (nu + 3.0) * np.exp(-log_variance),
            location_log_variance=np.zeros(location.size),
            log_variance_log_variance=np.full(location.size, nu / (2.0 * (nu + 3.0))),
        )

    def predictive_moments(self, location, log_variance, latent_mean, latent_variance):
        location, log_variance, latent_mean, latent_variance = (
            np.asarray(value, float).ravel()
            for value in (location, log_variance, latent_mean, latent_variance)
        )
        observation_variance = (
            np.exp(log_variance) * self.degrees_of_freedom / (self.degrees_of_freedom - 2.0)
        )
        return location + latent_mean, observation_variance + latent_variance


class BernoulliResponseFamily(ResponseFamily):
    """Bernoulli response with a logit location predictor.

    ``log_variance`` is accepted only to satisfy the shared latent-family
    interface and has no effect on the Bernoulli likelihood.
    """

    name = "bernoulli"

    @staticmethod
    def _binary(y, location, log_variance):
        y, location, log_variance = _inputs(y, location, log_variance)
        if not np.all((y == 0.0) | (y == 1.0)):
            raise ValueError("Bernoulli responses must be encoded as zero or one")
        return y, location, log_variance

    def log_likelihood(self, y, location, log_variance):
        y, location, _ = self._binary(y, location, log_variance)
        return y * location - np.logaddexp(0.0, location)

    def score(self, y, location, log_variance):
        y, location, _ = self._binary(y, location, log_variance)
        return FamilyScore(y - expit(location), np.zeros(y.size))

    def observed_information(self, y, location, log_variance):
        y, location, _ = self._binary(y, location, log_variance)
        probability = expit(location)
        information = probability * (1.0 - probability)
        zeros = np.zeros(y.size)
        return FamilyInformation(information, zeros, zeros)

    def expected_fisher(self, location, log_variance):
        location = np.asarray(location, float).ravel()
        log_variance = np.asarray(log_variance, float).ravel()
        if location.size != log_variance.size:
            raise ValueError("location and log_variance must have equal lengths")
        probability = expit(location)
        information = probability * (1.0 - probability)
        zeros = np.zeros(location.size)
        return FamilyInformation(information, zeros, zeros)

    def predictive_moments(self, location, log_variance, latent_mean, latent_variance):
        location, latent_mean, latent_variance = (
            np.asarray(value, float).ravel() for value in (location, latent_mean, latent_variance)
        )
        if not (location.size == latent_mean.size == latent_variance.size):
            raise ValueError("predictive inputs must have equal lengths")
        # Deterministic Gauss-Hermite integration of a logistic-normal margin.
        nodes, weights = np.polynomial.hermite.hermgauss(20)
        logits = (
            location[:, None]
            + latent_mean[:, None]
            + np.sqrt(2.0 * np.maximum(latent_variance, 0.0))[:, None] * nodes[None, :]
        )
        probability = expit(logits) @ weights / np.sqrt(np.pi)
        return probability, probability * (1.0 - probability)
