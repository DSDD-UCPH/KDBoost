"""PSD whole-waveform similarities with phase and timing structure.

These are prototype structural comparisons, not calibrated physical detector
matches. Timing shifts are measured in samples on a common grid.
"""

import numpy as np
from .multivariate_gaussian import checked_psd


def normalized_waveforms(waves):
    waves = np.asarray(waves, complex)
    if waves.ndim != 2 or not waves.shape[1] or not np.all(np.isfinite(waves)):
        raise ValueError("finite waveform matrix required")
    norms = np.linalg.norm(waves, axis=1)
    if np.any(norms <= 0) or not np.all(np.isfinite(norms)):
        raise ValueError("finite nonzero waveform norms required")
    return waves / norms[:, None]


def normalize_gram(gram):
    gram = (gram + gram.T) / 2
    diagonal = np.diag(gram)
    if np.any(diagonal <= 0):
        raise ValueError("kernel feature map has zero norm")
    gram = gram / np.sqrt(diagonal[:, None] * diagonal[None, :])
    np.fill_diagonal(gram, 1.0)
    return checked_psd(gram, "trajectory Gram matrix", unit_diagonal=True)


def local_trajectory_overlap(waves, window=32, positions=16):
    """Sum squared complex overlaps of windows at matching time positions.

    Each window's outer-product feature gives a PSD phase-invariant kernel.
    Window energy is retained rather than normalizing nearly silent segments.
    Positions are kept distinct, so the temporal arrangement is retained.
    """
    waves = normalized_waveforms(waves)
    if not isinstance(window, int) or not 1 <= window <= waves.shape[1] or positions < 1:
        raise ValueError("invalid window or position count")
    starts = np.unique(np.linspace(0, waves.shape[1] - window, positions).astype(int))
    gram = np.zeros((len(waves), len(waves)))
    for start in starts:
        patch = waves[:, start : start + window]
        gram += np.abs(patch @ patch.conj().T) ** 2
    return normalize_gram(gram)


def zero_padded_shift(waves, shift):
    """Translate without wrapping the waveform endpoint into the beginning."""
    shifted = np.zeros_like(waves)
    if shift == 0:
        return waves.copy()
    if shift > 0:
        shifted[:, shift:] = waves[:, :-shift]
    else:
        shifted[:, :shift] = waves[:, -shift:]
    return shifted


def shift_averaged_overlap(waves, max_shift=16, n_shifts=5):
    """Average overlap over both objects' timing perturbations, then normalize.

    Averaging feature maps preserves PSD, unlike arbitrary maximum-over-shift
    similarity. Finite zero-padded shifts give tolerance, not exact invariance.
    """
    waves = normalized_waveforms(waves)
    if not isinstance(max_shift, int) or not 0 <= max_shift < waves.shape[1] or n_shifts < 1:
        raise ValueError("invalid timing perturbations")
    shifts = np.unique(np.linspace(-max_shift, max_shift, n_shifts).astype(int))
    gram = np.zeros((len(waves), len(waves)))
    shifted = [zero_padded_shift(waves, int(s)) for s in shifts]
    for left in shifted:
        for right in shifted:
            gram += np.abs(left @ right.conj().T) ** 2
    return normalize_gram(gram / len(shifts) ** 2)


def overlap_rbf(gram, lengthscale):
    """RBF on the PSD overlap feature geometry; no explicit tabular summaries."""
    if not np.isfinite(lengthscale) or lengthscale <= 0:
        raise ValueError("lengthscale must be positive")
    return normalize_gram(np.exp(-(1 - gram) / lengthscale**2))
