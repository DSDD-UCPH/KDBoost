"""PSD event and interval-pattern kernels at the available count-bin resolution."""

import numpy as np


def checked_counts(counts):
    counts = np.asarray(counts, float)
    if (
        counts.ndim != 2
        or not counts.shape[1]
        or not np.all(np.isfinite(counts))
        or np.any(counts < 0)
    ):
        raise ValueError("finite nonnegative spike counts required")
    return counts


def unit_gram(gram):
    gram = (gram + gram.T) / 2
    # Empty trains receive a shared constant feature rather than undefined norms.
    gram = gram + 1e-8
    sd = np.sqrt(np.diag(gram))
    gram = gram / sd[:, None] / sd[None, :]
    np.fill_diagonal(gram, 1.0)
    return gram


def event_overlap(counts, tau):
    """Pairwise event overlap sum exp(-|t-s|/tau), including multiplicities."""
    c = checked_counts(counts)
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be positive")
    t = np.arange(c.shape[1])
    time_kernel = np.exp(-np.abs(t[:, None] - t[None, :]) / tau)
    return unit_gram(c @ time_kernel @ c.T)


def interval_pattern_overlap(counts, tau, lags=(1, 2, 4, 8, 16)):
    """Compare ordered spike-pair patterns, retaining their lag and onset time.

    For lag d, counts(t)*counts(t+d) encodes event-pair multiplicity. Compare
    onset times with an exponential PSD time kernel, then sum over distinct
    lags. First-order events are included so sparse/silent trains are supported.
    """
    c = checked_counts(counts)
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be positive")
    gram = event_overlap(c, tau)
    used = []
    for lag in lags:
        if not isinstance(lag, (int, np.integer)) or lag < 1 or lag >= c.shape[1]:
            raise ValueError("lags must be positive integers smaller than the grid")
        pair = c[:, :-lag] * c[:, lag:]
        t = np.arange(pair.shape[1])
        g = pair @ np.exp(-np.abs(t[:, None] - t[None, :]) / tau) @ pair.T
        # Normalize each lag block before combining, keeping equal scale weights.
        gram += unit_gram(g)
        used.append(lag)
    if not used:
        raise ValueError("at least one lag required")
    return unit_gram(gram / (1 + len(used)))


def nonlinear_overlap(gram, lengthscale):
    if not np.isfinite(lengthscale) or lengthscale <= 0:
        raise ValueError("lengthscale must be positive")
    # Unit-diagonal PSD gram induces squared Hilbert distance 2*(1-gram).
    return np.exp(-(1 - gram) / lengthscale**2)


def structural_candidates(counts, taus=(1, 4, 16), lengthscales=(0.3, 1), lags=(1, 2, 4, 8, 16)):
    c = checked_counts(counts)
    result = []
    motifs = []
    for tau in taus:
        event = event_overlap(c, tau)
        motif = interval_pattern_overlap(c, tau, lags)
        motifs.append(motif)
        for family, gram in [("event_time", event), ("interval_pattern", motif)]:
            for ell in lengthscales:
                result.append(
                    dict(family=family, tau=tau, lengthscale=ell, gram=nonlinear_overlap(gram, ell))
                )
    multiscale = unit_gram(np.mean(motifs, axis=0))
    for ell in lengthscales:
        result.append(
            dict(
                family="multiscale_interval_pattern",
                tau=None,
                lengthscale=ell,
                gram=nonlinear_overlap(multiscale, ell),
            )
        )
    return result
