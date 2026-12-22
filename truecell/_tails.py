"""Upper tails of the normal, chi-squared and t distributions, as far down as R's.

SciPy's give 0 below the smallest normal double, 2.2e-308. R's ``pnorm``, ``pchisq``
and ``pt`` go on through the subnormal numbers, to about 5e-324 (#403). Below
``_LOW`` these work on the log scale; above it they are SciPy's own numbers.
"""
from __future__ import annotations

import numpy as np

_LOW = 1e-300


def normal_two_sided(z):
    """``P(|Z| > |z|)`` for a standard normal ``Z``."""
    from scipy.special import log_ndtr, ndtr

    at = -np.abs(z)
    p = 2 * ndtr(at)
    return np.where(p < _LOW, 2 * np.exp(log_ndtr(at)), p)[()]


def chi2_upper(x, df: int):
    """``P(X > x)`` for a chi-squared ``X`` on ``df`` = 1 or 3 degrees of freedom."""
    from scipy.special import log_ndtr
    from scipy.stats import chi2

    if df not in (1, 3):
        raise ValueError(f"df must be 1 or 3, not {df}.")
    x = np.asarray(x, dtype=float)
    p = np.asarray(chi2.sf(x, df), dtype=float)
    low = p < _LOW
    if low.any():
        at = x[low]
        log_p = np.log(2) + log_ndtr(-np.sqrt(at))
        if df == 3:
            log_p = np.logaddexp(log_p, (np.log(2 * at / np.pi) - at) / 2)
        p = p.copy()
        p[low] = np.exp(log_p)
    return p[()]


def t_two_sided(t: float, df: float) -> float:
    """``P(|T| > |t|)`` for a Student ``T`` on ``df`` degrees of freedom."""
    from scipy.special import betaln, hyp2f1, stdtr

    p = float(2 * stdtr(df, -abs(t)))
    if not p < _LOW or not np.isfinite(t):
        return p
    # The incomplete beta function I_u(a, 1/2), as its leading term times a series.
    a, u = df / 2, df / (df + t * t)
    log_p = (a * np.log(u) + 0.5 * np.log1p(-u) - np.log(a) - betaln(a, 0.5)
             + np.log(hyp2f1(a + 0.5, 1, a + 1, u)))
    return float(np.exp(log_p)) if np.isfinite(log_p) else p
