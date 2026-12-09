"""PSD similarity for consistently aligned, commonly sampled waveforms."""

import numpy as np

from .kernels import Kernel, RBFKernel
from .multivariate_gaussian import checked_psd


class NoiseWeightedWaveformKernel(Kernel):
    """Real normalized weighted inner product, without time/phase maximization.

    Supply fixed positive quadrature/noise weights (e.g. 4*delta_f/S_n(f))
    on a shared frequency grid. Complex arrays use the real Hermitian inner
    product, equivalent to a real feature map of real and imaginary parts.
    Inputs must already have a consistent alignment. There is no learnable
    amplitude: the multivariate output covariance B owns that scale.
    """

    parameter_names = ()
    parameter_bounds = ()

    def __init__(self, weights):
        self.weights = np.asarray(weights, float).copy()
        if (
            self.weights.ndim != 1
            or not self.weights.size
            or not np.all(np.isfinite(self.weights) & (self.weights > 0))
        ):
            raise ValueError("weights must be a nonempty finite positive vector")

    def initial_parameters(self, log_variance=0.0, log_lengthscale=0.0):
        return np.empty(0)

    def _features(self, values):
        values = np.asarray(values)
        if (
            values.ndim != 2
            or values.shape[1] != self.weights.size
            or not np.all(np.isfinite(values))
        ):
            raise ValueError("waveforms must be finite (n, n_frequency) arrays")
        weighted = values * np.sqrt(self.weights)
        norms = np.linalg.norm(weighted, axis=1)
        if np.any(norms <= 0):
            raise ValueError("zero-norm waveforms cannot be normalized")
        return weighted / norms[:, None]

    def matrix(self, x1, x2, parameters=()):
        self.validate_parameters(parameters)
        left, right = self._features(x1), self._features(x2)
        covariance = np.real(left @ right.conj().T)
        if np.array_equal(np.asarray(x1), np.asarray(x2)):
            return checked_psd(covariance, "waveform Gram matrix", unit_diagonal=True)
        return covariance

    def derivatives(self, x, parameters=()):
        self.matrix(x, x, parameters)
        return np.empty((0, len(x), len(x)))


def spectral_waveform_features(waveforms):
    """Unit-norm log power spectra; target-free, phase/amplitude invariant."""
    values = np.asarray(waveforms, complex)
    if values.ndim != 2 or not values.shape[1] or not np.all(np.isfinite(values)):
        raise ValueError("waveforms must be a finite nonempty feature matrix")
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms <= 0) or not np.all(np.isfinite(norms)):
        raise ValueError("waveforms must have finite nonzero norms")
    normalized = values / norms[:, None]
    power = np.abs(np.fft.fft(normalized, axis=1)) ** 2
    features = np.log1p(power / power.sum(axis=1, keepdims=True) * values.shape[1])
    return features / np.linalg.norm(features, axis=1, keepdims=True)


class PhaseInvariantWaveformOverlapKernel(Kernel):
    """Squared normalized complex overlap: PSD, amplitude/global-phase invariant.

    Retains temporal shape on a common sampling grid. No timing alignment or
    lengthscale is fitted. Covariance amplitude belongs to the output matrix B.
    """

    parameter_names = ()
    parameter_bounds = ()

    def initial_parameters(self, log_variance=0.0, log_lengthscale=0.0):
        return np.empty(0)

    def matrix(self, x1, x2, parameters=()):
        self.validate_parameters(parameters)
        left, right = np.asarray(x1, complex), np.asarray(x2, complex)
        if (
            left.ndim != 2
            or right.ndim != 2
            or not left.shape[1]
            or left.shape[1] != right.shape[1]
            or not np.all(np.isfinite(left))
            or not np.all(np.isfinite(right))
        ):
            raise ValueError("waveforms must be finite matrices on the same nonempty grid")
        nl, nr = np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1)
        if (
            np.any(nl <= 0)
            or np.any(nr <= 0)
            or not np.all(np.isfinite(nl))
            or not np.all(np.isfinite(nr))
        ):
            raise ValueError("waveforms must have finite nonzero norms")
        covariance = np.abs((left / nl[:, None]) @ (right / nr[:, None]).conj().T) ** 2
        if np.array_equal(left, right):
            covariance = (covariance + covariance.T) / 2
            np.fill_diagonal(covariance, 1.0)
            return checked_psd(
                covariance, "phase-invariant overlap Gram matrix", unit_diagonal=True
            )
        return covariance

    def derivatives(self, x, parameters=()):
        self.matrix(x, x, parameters)
        return np.empty((0, len(x), len(x)))


class SpectralWaveformRBFKernel(Kernel):
    """Unit-variance RBF on normalized log spectra with a fixed lengthscale.

    B owns covariance amplitude. Choose lengthscale inside training validation;
    no statistics are fitted across observations by this feature transform.
    Global waveform amplitude and absolute phase are discarded.
    """

    parameter_names = ()
    parameter_bounds = ()

    def __init__(self, lengthscale=0.3):
        if not np.isfinite(lengthscale) or lengthscale <= 0:
            raise ValueError("lengthscale must be finite and positive")
        self.lengthscale = float(lengthscale)

    def initial_parameters(self, log_variance=0.0, log_lengthscale=0.0):
        return np.empty(0)

    def matrix(self, x1, x2, parameters=()):
        self.validate_parameters(parameters)
        if np.asarray(x1).shape[1:] != np.asarray(x2).shape[1:]:
            raise ValueError("waveform grids must have the same size")
        left, right = spectral_waveform_features(x1), spectral_waveform_features(x2)
        covariance = RBFKernel().matrix(left, right, [0.0, np.log(self.lengthscale)])
        if np.array_equal(np.asarray(x1), np.asarray(x2)):
            return checked_psd(covariance, "spectral waveform Gram matrix", unit_diagonal=True)
        return covariance

    def derivatives(self, x, parameters=()):
        self.matrix(x, x, parameters)
        return np.empty((0, len(x), len(x)))
