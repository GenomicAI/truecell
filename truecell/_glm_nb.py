"""Seurat's ``negbinom`` and ``poisson`` tests: log-link GLMs and the Wald test on them.

Counts ``y`` have mean ``mu = exp(X b)`` and variance ``mu`` (Poisson) or
``mu + mu**2 / theta`` (negative binomial). Seurat reports the Wald p-value of the
group coefficient from whatever ``glm.nb`` or ``glm`` returned, converged or not. On
genes with few non-zero cells that is far from the likelihood's maximum, so the
starting values and stopping rules below are part of the answer (#235):

* **Coefficients, theta fixed** (:func:`glm_fit`): iteratively reweighted least
  squares from the means ``y + 0.1``, or from the means it is given, for at most 25
  rounds or until the deviance changes by less than 1e-8 of itself.
* **Theta, means fixed** (:func:`theta_ml`): Newton's method on the log-likelihood
  from a moment estimate, with no line search and a limited number of steps. Where
  the counts vary no more than Poisson counts do, theta grows by about half at each
  step, and the limit is what stops it.
* **Both** (:func:`fit`): a Poisson fit, a first theta, then at most 25 alternations.

Sources: McCullagh & Nelder, *Generalized Linear Models* (2nd ed.), section 2.5 for
the least-squares iteration and chapter 2 for the deviances; Venables & Ripley,
*Modern Applied Statistics with S* (4th ed.), section 7.4, for the negative binomial
model with theta estimated; Lawless (1987), *Can. J. Statist.* 15:209-225, for its
likelihood; R's help pages ``?glm.control``, ``?glm.nb``, ``?theta.ml`` and ``?qr`` for
the limits and tolerances; and the output of R 4.6.1 for what those pages leave
open. The derivatives in :func:`theta_ml` are worked out from the log-likelihood.

What still separates the p-values from R's is rounding. Without covariates they agree
to 1.2e-9 relative on PBMC 3k. Theta itself agrees to 2e-6 where it is above 1000: its
score is there a small difference of large terms, which magnifies last-bit differences
in the digamma values, in the fitted means (about 4e-14 apart, from another QR solver)
and in the order of the arithmetic. No one of the three explains it alone. With
covariates, rounding can also make the alternation stop a few rounds earlier or later
than R's, which moved six of 11,348 p-values by more than 5e-8, at most 5e-6. Where a rare gene's alternation never settles, in
very small groups, the 25th round can differ visibly.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.special import digamma, erfcx, gammaln, polygamma

#: ``?glm.control``: relative change in deviance that ends a fit, and the round limit.
#: The alternation between coefficients and theta uses both numbers too.
TOLERANCE = 1e-8
MAX_ROUNDS = 25
#: ``?theta.ml``'s ``eps``: a Newton step below this is the last one.
THETA_TOLERANCE = float(np.finfo(float).eps ** 0.25)
#: Fitted means stay at or above this.
SMALLEST_MEAN = float(np.finfo(float).eps)
#: A weighted column is dependent on earlier ones when less than this fraction of its
#: length is left after projecting them out. Found by bisection on R's ``glm``, which
#: starts to report NA at 1.00e-11 (``qr`` on its own does so at 1e-7).
DEPENDENT = 1e-11
#: Enough to bring any finite step back to where it started.
_MAX_HALVINGS = 60


class FitFailed(ArithmeticError):
    """The fit has no usable result. Seurat leaves such a gene out of its table."""


class GlmFit(NamedTuple):
    """A fit with theta fixed. Columns left out as dependent have NaN in both arrays."""

    coef: np.ndarray
    se: np.ndarray
    mu: np.ndarray
    rank: int
    rounds: int


class NegBinFit(NamedTuple):
    """``coef`` and ``se`` belong to the last refit, made with the theta before ``theta``."""

    coef: np.ndarray
    se: np.ndarray
    theta: float
    mu: np.ndarray
    loglik: float
    rounds: int


def _total(terms: np.ndarray) -> np.float64:
    """Sum from first to last, as R does. ``np.sum`` adds in pairs and rounds differently,
    which shows in theta once the terms nearly cancel."""
    return np.add.accumulate(terms)[-1]


class _Counts:
    """The counts, with what the likelihood needs of them worked out once.

    A gene has few distinct counts, so gamma-type functions of ``y + theta`` are
    evaluated once per distinct value.
    """

    def __init__(self, y: np.ndarray) -> None:
        self.y = y
        self.nonzero = np.flatnonzero(y > 0)
        self.y_nonzero = y[self.nonzero]
        self.values, self.where = np.unique(y, return_inverse=True)
        self.log_factorial = gammaln(y + 1)

    def shifted(self, function, theta: float) -> np.ndarray:
        """``function(y + theta)`` for every cell."""
        return function(self.values + theta)[self.where]

    def deviance(self, mu: np.ndarray, theta: float | None) -> np.float64:
        y = self.y
        saturated = np.zeros_like(y)           # y log(y / mu), which is 0 at y = 0
        saturated[self.nonzero] = self.y_nonzero * np.log(self.y_nonzero / mu[self.nonzero])
        if theta is None:
            return 2 * _total(saturated - (y - mu))
        return 2 * _total(saturated - (y + theta) * np.log((y + theta) / (mu + theta)))

    def loglik(self, mu: np.ndarray, theta: float) -> np.float64:
        y = self.y
        return _total(self.shifted(gammaln, theta) - gammaln(theta) - self.log_factorial
                      + theta * np.log(theta) + y * np.log(mu)
                      - (theta + y) * np.log(theta + mu))


def _qr(A: np.ndarray):
    """Unpivoted QR of the columns of ``A`` that do not depend on earlier ones.

    Returns the indices of those columns with ``Q`` and ``R``. ``|R[j, j]|`` is the length
    of what column ``j`` adds to the columns before it, and column ``j`` of ``R`` is as long
    as column ``j`` of ``A``. After a dependent column the later diagonal entries mean
    nothing, so the first one found is removed and the rest factorised again.
    """
    keep = np.arange(A.shape[1])
    while keep.size:
        Q, R = np.linalg.qr(A[:, keep])
        added = np.abs(np.diagonal(R))
        dependent = np.flatnonzero(added <= DEPENDENT * np.sqrt((R * R).sum(axis=0)))
        if not dependent.size:
            return keep, Q, R
        keep = np.delete(keep, dependent[0])
    raise FitFailed("every column of the design is zero")


def _glm(counts: _Counts, X: np.ndarray, theta: float | None,
         start: np.ndarray | None) -> GlmFit:
    y = counts.y
    columns = X.shape[1]
    # A column that depends on others does so under any weights. Finding it here rather
    # than only below matters when a group has no counts: its weights are then so small
    # that rounding can pass a repeated column off as independent.
    usable = _qr(X)[0]
    X = X[:, usable]
    mu = y + 0.1 if start is None else start
    eta = np.log(mu)
    deviance = counts.deviance(mu, theta)
    previous: np.ndarray | None = None
    for rounds in range(1, MAX_ROUNDS + 1):
        # (d mu / d eta)^2 / variance, where d mu / d eta = mu for a log link
        weights = mu if theta is None else mu * mu / (mu + mu * mu / theta)
        root = np.sqrt(weights)
        target = root * (eta + (y - mu) / mu)
        if not (np.isfinite(root).all() and np.isfinite(target).all()):
            raise FitFailed("the working weights or response are not finite")
        keep, Q, R = _qr(X * root[:, None])
        R_inverse = np.linalg.inv(R)
        coef = np.zeros(usable.size)
        coef[keep] = R_inverse @ (Q.T @ target)
        if not np.isfinite(coef).all():
            raise FitFailed("the coefficients are not finite")

        last_deviance = deviance
        for _ in range(_MAX_HALVINGS):
            eta = X @ coef
            mu = np.maximum(np.exp(eta), SMALLEST_MEAN)
            deviance = counts.deviance(mu, theta)
            if np.isfinite(deviance) or previous is None:
                break
            coef = (coef + previous) / 2
        if not np.isfinite(deviance):
            raise FitFailed("no step along the update has a finite deviance")
        previous = coef
        if abs(deviance - last_deviance) / (abs(deviance) + 0.1) < TOLERANCE:
            break

    # The covariance of the coefficients is (X' W X)^-1 = R^-1 R^-T, W from the last round.
    estimate, se = np.full(columns, np.nan), np.full(columns, np.nan)
    estimate[usable[keep]] = coef[keep]
    se[usable[keep]] = np.sqrt((R_inverse * R_inverse).sum(axis=1))
    return GlmFit(estimate, se, mu, keep.size, rounds)


def _theta(counts: _Counts, mu: np.ndarray, limit: int) -> float:
    y = counts.y
    theta = y.size / _total((y / mu - 1) ** 2)
    for _ in range(limit - 1):
        theta = abs(theta)
        if not (np.isfinite(theta) and theta > 0):
            break
        spread = mu + theta
        ratio = (y + theta) / spread
        # First derivative of the log-likelihood in theta, and minus the second.
        score = _total(counts.shifted(digamma, theta) - digamma(theta) + np.log(theta) + 1
                       - np.log(spread) - ratio)
        information = _total(polygamma(1, theta) - counts.shifted(_trigamma, theta)
                             - 1 / theta + 2 / spread - ratio / spread)
        step = score / information
        theta += step
        if abs(step) < THETA_TOLERANCE:
            break
    if not (np.isfinite(theta) and theta > 0):
        raise FitFailed(f"theta became {theta}")
    return float(theta)


def _trigamma(x: np.ndarray) -> np.ndarray:
    return polygamma(1, x)


def _as_arrays(y, X) -> tuple[_Counts, np.ndarray]:
    return _Counts(np.asarray(y, dtype=float)), np.asarray(X, dtype=float)


def glm_fit(y, X, theta: float | None = None, start=None) -> GlmFit:
    """Fit ``y ~ X`` with a log link: Poisson, or negative binomial with ``theta`` given.

    ``start`` holds the means to start from, ``y + 0.1`` if not given. The standard
    errors come from the weights of the last round, which were computed from the means
    before that round's update.
    """
    counts, X = _as_arrays(y, X)
    with np.errstate(all="ignore"):
        return _glm(counts, X, theta, None if start is None else np.asarray(start, dtype=float))


def theta_ml(y, mu, limit: int = MAX_ROUNDS) -> float:
    """Theta for fixed means ``mu``, by Newton's method.

    ``limit`` counts as ``theta.ml``'s does: R's output shows ``limit - 1`` steps.
    """
    with np.errstate(all="ignore"):
        return _theta(_Counts(np.asarray(y, dtype=float)), np.asarray(mu, dtype=float), limit)


def fit(y, X) -> NegBinFit:
    """Fit ``y ~ X`` as a negative binomial GLM with theta unknown, stopping as ``glm.nb`` does.

    Each round refits the coefficients with the current theta and re-estimates theta
    from the means that refit started from, so theta runs one round behind the means.
    """
    counts, X = _as_arrays(y, X)
    with np.errstate(all="ignore"):
        model = _glm(counts, X, None, None)
        mu = model.mu
        theta = _theta(counts, mu, MAX_ROUNDS)
        loglik = counts.loglik(mu, theta)
        scale = np.sqrt(2 * max(1, counts.y.size - model.rank))
        for rounds in range(1, MAX_ROUNDS + 1):
            model = _glm(counts, X, theta, mu)
            last_theta, last_loglik = theta, loglik
            theta = _theta(counts, mu, MAX_ROUNDS)
            mu = model.mu
            loglik = counts.loglik(mu, theta)
            if abs(last_loglik - loglik) / scale + abs(last_theta - theta) < TOLERANCE:
                break
    return NegBinFit(model.coef, model.se, theta, mu, float(loglik), rounds)


def _two_sided(z: float) -> float:
    """``P(|Z| > |z|)`` for a standard normal ``Z``, down to the smallest subnormal.

    ``erfcx(x) = exp(x**2) erfc(x)`` keeps its digits where ``erfc`` has underflowed.
    One tail is rounded before it is doubled, which is visible among subnormals.
    """
    return float(2 * np.exp(np.log(erfcx(abs(z) / np.sqrt(2)) / 2) - z * z / 2))


def wald_pvalue(y, X, coef: int = 1) -> float:
    """Two-sided Wald p-value of column ``coef`` in the negative binomial fit.

    NaN if that column depends on the ones before it.
    """
    result = fit(y, X)
    return _two_sided(result.coef[coef] / result.se[coef])


def poisson_wald_pvalue(y, X, coef: int = 1) -> float:
    """:func:`wald_pvalue` for the Poisson fit."""
    result = glm_fit(y, X)
    return _two_sided(result.coef[coef] / result.se[coef])
