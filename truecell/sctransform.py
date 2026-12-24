"""SCTransform — regularized negative-binomial normalization.

Mirrors Seurat's SCTransform() / the sctransform package (Hafemeister & Satija,
Genome Biology 2019; Choudhary & Satija, Genome Biology 2022 for the "v2"
flavor). Counts are modelled per gene with a negative-binomial GLM whose mean
depends on cell sequencing depth; the per-gene parameters are regularized across
genes as smooth functions of average expression, and the Pearson residuals of
that model become the normalized (`scale.data`) values.

The result is stored as a new assay (default name "SCT") with:
  * ``scale.data`` — clipped, centred Pearson residuals for the variable features,
  * ``data``       — log1p of the corrected counts (depth-adjusted),
  * ``counts``     — corrected counts,
plus the residual-variance-ranked variable features.

Flavors
-------
``vst_flavor="v2"`` (the default, matching Seurat 5's ``SCTransform``) fixes the
depth slope at ``log(10)``, excludes non-overdispersed genes from the
regularization and gives them a pure-Poisson model, and floors the residual
variance at ``(median non-zero UMI / 5)^2``. ``vst_flavor="v1"`` fits a free
slope and regularizes every gene.

Fidelity
--------
This is a pure-Python/NumPy implementation, verified against R's sctransform 0.4.3
on PBMC 3k. There v2 fits the same model: the step-1 cells and genes are the ones
R draws, and each stage starts and stops where R's does. Largest differences from
Seurat 5.5.1 and 6.0.1 (the same under both) over all 12,572 modelled genes, with
R's side read from a table of 15 digits:

=====================  ==========================================
``detection_rate``     5.0e-16 absolute
``gmean``              4.6e-14 absolute
``(Intercept)``        6.5e-14 relative
``log_umi``            constant at log(10) on both, to 1.6e-14
``theta``              4.5e-11 relative; the same 3,848 genes
                       are infinite
``residual_variance``  9.8e-12 relative
``residual_mean``      7.8e-13 absolute
variable features      all 3,000, in the same order
``counts``, ``data``   every entry equal
=====================  ==========================================

That is not so on every data set. The step-1 genes are weighted by a density that
comes out of an FFT, and R's FFT rounds differently from NumPy's. Genes whose weights
agree to the last bits then change places, and other genes are drawn. On the first
2,500 cells of PBMC 8k, 95 of the 2,000 genes drawn differ from R's: theta is up to
5.9 % off, and 2,999 of the 3,000 variable features are shared, in another order.
Whether it happens depends on the counts, and on the computer too.

``vst_flavor="v1"`` agrees as closely. On PBMC 8k and on K562 cells theta is within 1e-11
of R's (relative) and the 3,000 variable features are the same, in the same order. On ifnb
18 of the 2,000 genes drawn differ, for the reason above: theta is up to 0.3 % off and 2,983
variable features are shared.

Those numbers are **reproduced by the tutorial**, not measured by hand:
``python tutorials/pbmc3k_sctransform_tutorial.py --report`` after running
``tutorials/pbmc3k_sctransform_verify.R``. The unit-level primitives that made
this model wrong once are pinned separately in
``tests/test_sctransform_r_fidelity.py``.
"""
from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import digamma, gammaln, polygamma

from ._glm_nb import MAX_ROUNDS, SMALLEST_MEAN, THETA_TOLERANCE, TOLERANCE
from ._layers import in_order
from ._r_random import RRandom, density_at
from .assay5 import (
    DROPPED_SCT_MODELS,
    Assay5,
    _is_sct_assay,
    missing_layer_message,
    one_part,
    read_joined,
    split_parts,
)
from .preprocessing import _latent_design, _regress_out

# R scales ksmooth's normal kernel so its quartiles sit at +/-0.25*bandwidth.
_KSMOOTH_SD = 0.3706506
# Genes fitted together in step 1. Small enough for the arrays to stay in cache.
_FIT_AT_ONCE = 64
_MAX_HALVINGS = 60
# Genes whose counts are corrected together: this many dense rows are held in memory.
_CORRECT_AT_ONCE = 500


# ---------------------------------------------------------------------------
# Gene summaries
# ---------------------------------------------------------------------------

def _canonical(counts_csr: sp.csr_matrix) -> sp.csr_matrix:
    """``counts_csr`` with duplicate entries summed, on a copy if any are.

    scipy allows a sparse matrix to store several entries for one cell; its
    value is their sum. The per-entry loops below need one entry per cell.
    """
    if counts_csr.has_canonical_format:
        return counts_csr
    out = counts_csr.copy()
    out.sum_duplicates()
    return out


def _row_gmean(counts_csr: sp.csr_matrix, eps: float = 1.0) -> np.ndarray:
    """Per-gene geometric mean: ``exp(mean(log(x + eps))) - eps``.

    Mirrors sctransform's ``row_gmean``. The regularization is smoothed against
    log10 of *this*, not the arithmetic mean — the two differ substantially on
    sparse counts and pick out different neighbourhoods of genes. Duplicate
    entries are summed first, as R's dgCMatrix holds one value per cell.
    """
    counts_csr = _canonical(counts_csr)
    G, N = counts_csr.shape
    out = np.empty(G)
    log_eps = np.log(eps)
    indptr, data = counts_csr.indptr, counts_csr.data
    for i in range(G):
        row = data[indptr[i]:indptr[i + 1]]
        total = (np.add.accumulate(np.log(row + eps))[-1] if row.size else 0.0)
        total += (N - row.shape[0]) * log_eps
        out[i] = np.exp(total / N) - eps
    return out


def _cells_detected(counts_csr: sp.csr_matrix, *, strict_zero: bool) -> np.ndarray:
    """Per-gene number of cells in which the gene is detected, by *value*.

    sctransform's ``vst`` counts values, not stored entries: a counts matrix
    may carry explicitly stored zeros, and those are not detections. ``vst``
    uses two rules, so this offers both:

    * ``strict_zero=False``: ``rowSums(umi >= 0.01)``, the rule for
      ``min_cells`` and for ``detection_rate``;
    * ``strict_zero=True``: ``rowSums(umi[, cells_step1] > 0)``, the rule for
      the step-1 genes when the model is fitted on a subset of cells.

    On integer counts the two agree; they part only on values in (0, 0.01).
    Duplicate entries are summed first: the rules apply to a cell's value,
    and R's dgCMatrix holds one value per cell.
    """
    counts_csr = _canonical(counts_csr)
    hit = counts_csr.data > 0 if strict_zero else counts_csr.data >= 0.01
    per_entry = np.repeat(np.arange(counts_csr.shape[0]), np.diff(counts_csr.indptr))
    return np.bincount(per_entry[hit], minlength=counts_csr.shape[0])


def _row_mean_var(counts_csr: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Per-gene mean and sample variance of a sparse matrix, rounded as R rounds them.

    v2 models a gene as Poisson unless its variance is above its mean. The two can be
    equal, and then the last bit decides, so the order of the sums matters. It was read
    off the variances that ``sctransform::vst`` returns: the squared deviations of the
    nonzero counts are added cell by cell, and those of the zeros together, at the end.
    An ARM processor rounds once in that last step, which is done here for the genes
    where it can matter; R on an x86 processor may round twice.
    """
    G, N = counts_csr.shape
    counts_csr = _canonical(counts_csr)
    held = np.diff(counts_csr.indptr)
    gene = np.repeat(np.arange(G), held)
    mean = np.bincount(gene, weights=counts_csr.data, minlength=G) / N
    squares = np.bincount(gene, weights=(counts_csr.data - mean[gene]) ** 2, minlength=G)
    of_zero, zeros = mean * mean, N - held
    total = squares + of_zero * zeros
    for i in np.flatnonzero(np.abs(total / (N - 1) - mean) <= 1e-9 * mean):
        total[i] = float(Fraction(squares[i]) + Fraction(of_zero[i]) * int(zeros[i]))
    return mean, total / (N - 1)


# ---------------------------------------------------------------------------
# Bandwidth selection
# ---------------------------------------------------------------------------

def _binned_distances(x: np.ndarray, width: float, bins: int) -> np.ndarray:
    """How many pairs of ``x`` lie ``0, 1, 2, ...`` bins of ``width`` apart.

    Up to ``bins / 2`` points the pairs are counted one by one. Above that the points
    are binned first, and the products of the bins' counts give the same thing.
    """
    place = np.trunc(x / width).astype(np.intp)
    if x.size <= bins / 2:
        first, second = np.triu_indices(x.size, 1)
        between = np.abs(place[first] - place[second])
        return np.bincount(between, minlength=bins)[:bins].astype(float)
    held = np.bincount(place - place.min(), minlength=bins)[:bins].astype(float)
    pairs = np.correlate(held, held, "full")[bins - 1:]
    pairs[0] = np.sum(held * (held - 1) / 2)
    return pairs


def _brent_root(f, left: float, right: float, tolerance: float) -> float:
    """A root of ``f`` between ``left`` and ``right``, where R's ``uniroot`` stops.

    Brent's method (1973, *Algorithms for Minimization Without Derivatives*, chapter 4):
    ``best`` and ``other`` bracket the root, and each step interpolates where that is
    safe and bisects where it is not. One rule was read off the points at which
    ``uniroot`` evaluates its function: an interpolated step is taken only if it is under
    half of the last step, where the book compares it with the step before that.
    ``scipy.optimize.brentq`` follows the book and stops up to 1 % away.
    """
    before, best = left, right
    f_before, f_best = f(before), f(best)
    other, f_other = before, f_before
    while True:
        last_step = best - before
        if abs(f_other) < abs(f_best):            # the other end is the better one
            before, best, other = best, other, best
            f_before, f_best, f_other = f_best, f_other, f_best
        smallest = 2 * np.finfo(float).eps * abs(best) + tolerance / 2
        half = (other - best) / 2
        if abs(half) <= smallest or f_best == 0:
            return float(best)
        step = half
        if abs(last_step) >= smallest and abs(f_before) > abs(f_best):
            ratio = f_best / f_before
            if before == other:                   # two points: the secant
                top, bottom = 2 * half * ratio, 1 - ratio
            else:                                 # three: inverse quadratic interpolation
                q, r = f_before / f_other, f_best / f_other
                top = ratio * (2 * half * q * (q - r) - (best - before) * (r - 1))
                bottom = (q - 1) * (r - 1) * (ratio - 1)
            if top > 0:
                bottom = -bottom
            top = abs(top)
            if 2 * top < min(3 * half * bottom - abs(smallest * bottom),
                             abs(last_step * bottom)):
                step = top / bottom
        before, f_before = best, f_best
        best += step if abs(step) > smallest else np.copysign(smallest, half)
        f_best = f(best)
        if (f_best > 0) == (f_other > 0):         # both on one side: the root is behind
            other, f_other = before, f_before


def _bw_sj(x: np.ndarray, bins: int = 1000) -> float:
    """The Sheather-Jones bandwidth, as R's ``bw.SJ(x, method = "ste")`` returns it.

    Sheather & Jones (1991, JRSS B 53:683-690) take the bandwidth that minimises the
    asymptotic mean integrated squared error, ``(R(K) / (n S(alpha(h))))^(1/5)``, where
    ``S(g)`` estimates the integral of the squared second derivative with a pilot
    bandwidth ``g`` that itself depends on ``h``, and solve for ``h`` ("solve the
    equation"). The first bandwidths for ``S`` and for ``T``, the same integral for the
    third derivative, come from the scale of the data.
    R stops the root search early, at a tenth of the lower end of its bracket, and that
    stopping point is the bandwidth: the exact root is up to 0.3 % away.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    width = 1.01 * (x.max() - x.min()) / bins
    pairs = _binned_distances(x, width, bins)
    apart = np.arange(bins) * width

    def curvature(g: float, polynomial, at_zero: float, power: int) -> float:
        """Mean over pairs of a derivative of the normal density, scaled by ``g``.

        ``at_zero`` is the polynomial at 0: each point's pair with itself.
        """
        square = (apart / g) ** 2
        near = square < 1000                      # beyond this exp() adds nothing
        square = square[near]
        total = np.add.accumulate(np.exp(-square / 2) * polynomial(square) * pairs[near])[-1]
        return (2 * total + n * at_zero) / (n * (n - 1) * g ** power * np.sqrt(2 * np.pi))

    def fourth(g: float) -> float:
        return curvature(g, lambda u: u * u - 6 * u + 3, 3, 5)

    def sixth(g: float) -> float:
        return curvature(g, lambda u: u ** 3 - 15 * u * u + 45 * u - 15, -15, 7)

    q75, q25 = np.percentile(x, [75, 25])
    scale = min(np.std(x, ddof=1), (q75 - q25) / 1.349)
    s_pilot = fourth(1.24 * scale * n ** (-1 / 7))
    t_pilot = -sixth(1.23 * scale * n ** (-1 / 9))
    if not (np.isfinite(t_pilot) and t_pilot > 0):
        raise ValueError("the sample is too sparse to find a Sheather-Jones bandwidth")
    alpha = 1.357 * (s_pilot / t_pilot) ** (1 / 7)
    roughness = 1 / (2 * np.sqrt(np.pi) * n)      # R(K) / n for the normal kernel

    def excess(h: float) -> float:
        return (roughness / fourth(alpha * h ** (5 / 7))) ** (1 / 5) - h

    upper = 1.144 * scale * n ** (-1 / 5)
    lower = 0.1 * upper
    for attempt in range(1, 100):
        if excess(lower) * excess(upper) <= 0:
            break
        if attempt % 2:
            upper *= 1.2
        else:
            lower /= 1.2
    else:
        raise ValueError("no Sheather-Jones bandwidth in the range searched")
    return _brent_root(excess, lower, upper, 0.1 * lower)


def _bw_nrd(x: np.ndarray) -> float:
    """R's ``bw.nrd`` (Scott's rule), used to weight the step-1 gene sample.

    Note the 1.34 divisor: ``bw.nrd`` and ``bw.nrd0`` scale the IQR by 1.34 while
    ``bw.SJ`` uses 1.349. The two only diverge when the IQR term wins the min, so
    a normal-ish sample will not show the difference.
    """
    n = x.shape[0]
    q75, q25 = np.percentile(x, [75, 25])
    lo = min(np.std(x, ddof=1), (q75 - q25) / 1.34)
    return 1.06 * lo * n ** (-1 / 5)


# ---------------------------------------------------------------------------
# Smoothing and outlier detection
# ---------------------------------------------------------------------------

def _ksmooth_normal(x: np.ndarray, y: np.ndarray, x_points: np.ndarray,
                    bandwidth: float) -> np.ndarray:
    """Nadaraya-Watson smoother with a normal kernel, as R's ``ksmooth``.

    ``y`` may hold several columns, smoothed with the same weights. A point with no data
    within four standard deviations is NaN. The sums run in the order of ``x``.
    """
    sd = _KSMOOTH_SD * bandwidth
    order = np.argsort(x, kind="stable")
    xs, ys = np.asarray(x, float)[order], np.asarray(y, float)[order]
    x_points = np.asarray(x_points, float)
    first = np.searchsorted(xs, x_points - 4 * sd, "left")
    past = np.searchsorted(xs, x_points + 4 * sd, "right")
    out = np.full((x_points.size,) + ys.shape[1:], np.nan)
    for i in np.flatnonzero(past > first):
        near = slice(first[i], past[i])
        weight = np.exp(-0.5 * ((xs[near] - x_points[i]) / sd) ** 2)
        total = np.add.accumulate(weight)[-1]
        if total > 0:
            out[i] = np.add.accumulate((ys[near].T * weight).T, axis=0)[-1] / total
    return out


def _robust_scale(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    return (x - med) / (mad + np.finfo(float).eps)


def _robust_scale_binned(y: np.ndarray, x: np.ndarray, breaks: np.ndarray) -> np.ndarray:
    bins = np.digitize(x, breaks, right=True)     # (a, b], as R's cut
    score = np.zeros(x.shape[0])
    for b in np.unique(bins):
        m = bins == b
        score[m] = _robust_scale(y[m])
    return score


def _is_outlier(y: np.ndarray, x: np.ndarray, th: float = 10.0) -> np.ndarray:
    """Genes whose fitted parameter is wild for their expression level.

    Port of ``sctransform:::is_outlier``: robust z-score within overlapping bins
    of gene mean, so a gene must look extreme under both binnings to count.
    These are dropped before smoothing so they cannot drag the trend.
    """
    finite = np.isfinite(y)
    if not finite.all():
        out = np.ones(y.shape[0], dtype=bool)
        if finite.sum() > 1:
            out[finite] = _is_outlier(y[finite], x[finite], th)
        return out
    bin_width = (x.max() - x.min()) * _bw_sj(x) / 2
    eps = np.finfo(float).eps * 10
    breaks1 = np.arange(x.min() - eps, x.max() + bin_width, bin_width)
    breaks2 = np.arange(x.min() - eps - bin_width / 2, x.max() + bin_width, bin_width)
    return np.minimum(np.abs(_robust_scale_binned(y, x, breaks1)),
                      np.abs(_robust_scale_binned(y, x, breaks2))) > th


# ---------------------------------------------------------------------------
# Per-gene model fitting
# ---------------------------------------------------------------------------

def _theta_ml(Y: np.ndarray, mu: np.ndarray, limit: int = 10,
              eps: float = np.finfo(float).eps ** 0.25) -> np.ndarray:
    """Maximum-likelihood NB dispersion given fitted means — ``MASS::theta.ml``.

    Vectorised over genes (rows). The moment estimator this replaced ranked
    genes almost independently of the MLE (Spearman 0.18 against R on PBMC 3k),
    which inverted the regularized theta and flattened every residual.
    ``limit`` counts as ``theta.ml``'s does: R's output shows ``limit - 1`` steps. It
    matters for the genes near Poisson, whose theta grows with every step.
    """
    n = Y.shape[1]
    t0 = n / np.sum((Y / mu - 1) ** 2, axis=1)
    active = np.ones(t0.shape[0], dtype=bool)
    for _ in range(limit - 1):
        t0 = np.abs(t0)
        tt = t0[:, None]
        score = np.sum(digamma(tt + Y) - digamma(tt) + np.log(tt) + 1
                       - np.log(tt + mu) - (Y + tt) / (mu + tt), axis=1)
        info = np.sum(-polygamma(1, tt + Y) + polygamma(1, tt) - 1 / tt
                      + 2 / (mu + tt) - (Y + tt) / (mu + tt) ** 2, axis=1)
        delta = np.divide(score, info, out=np.zeros_like(score), where=info != 0)
        t0 = np.where(active, t0 + delta, t0)
        active &= np.abs(delta) > eps
        if not active.any():
            break
    return np.maximum(t0, 0.0)


def _fit_poisson(counts_sub: np.ndarray, log10_umi: np.ndarray, gene_chunk: int,
                 n_iter: int = 100, tol: float = 1e-9):
    """v1 step 1: per-gene Poisson GLM ``log(mu) = b0 + b1*log10(umi)``, then theta.ml.

    ``counts_sub`` is genes x (subsampled) cells. The design matrix [1, log10_umi]
    is shared across genes, so IRLS is vectorised within gene chunks. The depth is
    centred and scaled for the fit, so that a narrow range of depths still gives a
    slope. Cells of one depth give none: it is 0, and a gene's mean is its average.
    """
    G = counts_sub.shape[0]
    centre, spread = log10_umi.mean(), log10_umi.std()
    if np.ptp(log10_umi) == 0:
        spread = 0.0
    x = (log10_umi - centre) / spread if spread else np.zeros_like(log10_umi)
    x2 = x * x
    unsettled = 0
    b0 = np.zeros(G)
    b1 = np.ones(G)
    theta = np.full(G, 10.0)

    for start in range(0, G, gene_chunk):
        end = min(start + gene_chunk, G)
        Y = counts_sub[start:end]
        bb0 = np.log(Y.mean(axis=1) + 1e-9)
        bb1 = np.full(Y.shape[0], spread)          # a slope of 1 on log10_umi itself

        for _ in range(n_iter):
            eta = np.clip(bb0[:, None] + bb1[:, None] * x[None, :], -30, 30)
            mu = np.exp(eta)
            wz = mu * eta + (Y - mu)  # W*z with W = mu (Poisson)
            s00 = mu.sum(axis=1)
            s01 = (mu * x[None, :]).sum(axis=1)
            s11 = (mu * x2[None, :]).sum(axis=1)
            t0_ = wz.sum(axis=1)
            t1_ = (wz * x[None, :]).sum(axis=1)
            if spread:
                det = s00 * s11 - s01 * s01
                nb0 = (s11 * t0_ - s01 * t1_) / det
                nb1 = (s00 * t1_ - s01 * t0_) / det
            else:
                nb0, nb1 = t0_ / s00, bb1
            settled = (np.abs(nb0 - bb0) < tol) & (np.abs(nb1 - bb1) < tol)
            bb0, bb1 = nb0, nb1
            if settled.all():
                break
        unsettled += int((~settled).sum())

        mu = np.exp(np.clip(bb0[:, None] + bb1[:, None] * x[None, :], -30, 30))
        b1[start:end] = bb1 / spread if spread else 0.0
        b0[start:end] = bb0 - b1[start:end] * centre
        theta[start:end] = _theta_ml(Y, mu)

    if unsettled:
        warnings.warn(
            f"The v1 model of {unsettled} gene(s) had not settled after {n_iter} rounds of "
            "fitting, so it may be far off.", UserWarning, stacklevel=3)
    return b0, b1, np.maximum(theta, 1e-7)


def _fit_nb_offset(counts_sub: np.ndarray, log10_umi: np.ndarray, gene_chunk: int):
    """v2 step 1: ``glm.nb(y ~ 1 + offset(log(umi)))`` for every row of ``counts_sub``.

    The model of :mod:`truecell._glm_nb` with an intercept only and each cell's depth as
    an offset, so ``mu = exp(b0) * umi``. The starting values, limits and stopping rules
    are the same ones, applied to each gene on its own; the genes only share the
    arithmetic. Returns the intercepts and thetas. A gene whose fit fails gets its
    Poisson intercept and an infinite theta.
    """
    genes = counts_sub.shape[0]
    offset = np.log(10.0) * log10_umi             # log(umi)
    intercept, theta = np.empty(genes), np.empty(genes)
    step = min(gene_chunk, _FIT_AT_ONCE)
    with np.errstate(all="ignore"):
        for start in range(0, genes, step):
            part = slice(start, start + step)
            intercept[part], theta[part] = _fit_nb_block(
                np.ascontiguousarray(counts_sub[part].T), offset[:, None])
    return intercept, theta


def _total(terms: np.ndarray) -> np.ndarray:
    """Column sums, each added from first to last cell as R adds.

    ``reduce`` does that when it walks across the columns. It adds in pairs, with other
    rounding, when a column lies together in memory: one column, or Fortran order.
    """
    if terms.shape[1] == 1:
        return np.add.accumulate(terms, axis=0)[-1]
    return np.add.reduce(np.ascontiguousarray(terms), axis=0)


def _columns(values: np.ndarray, which: np.ndarray) -> np.ndarray:
    """``values[:, which]`` for a mask, in C order."""
    return np.compress(which, values, axis=1)


class _Block:
    """Counts of a few genes, cells by genes, and what the likelihood needs of them."""

    def __init__(self, y: np.ndarray) -> None:
        self.y = y
        self.cell, self.gene = np.nonzero(y)
        self.y_nonzero = y[self.cell, self.gene]
        self.values, self.which = np.unique(self.y_nonzero, return_inverse=True)

    def take(self, genes: np.ndarray) -> _Block:
        return self if genes.all() else _Block(_columns(self.y, genes))

    def beyond_zero(self, function, theta: np.ndarray) -> np.ndarray:
        """``function(y + theta) - function(theta)``, evaluated once per distinct count."""
        out = np.zeros_like(self.y)
        table = function(self.values[:, None] + theta) - function(theta)
        out[self.cell, self.gene] = table[self.which, self.gene]
        return out

    def deviance(self, mu: np.ndarray, theta: np.ndarray | None) -> np.ndarray:
        y = self.y
        terms = np.zeros_like(y)                  # y log(y / mu), which is 0 at y = 0
        terms[self.cell, self.gene] = self.y_nonzero * np.log(
            self.y_nonzero / mu[self.cell, self.gene])
        if theta is None:
            return 2 * _total(terms - (y - mu))
        return 2 * _total(terms - (y + theta) * np.log((y + theta) / (mu + theta)))

    def loglik(self, mu: np.ndarray, theta: np.ndarray, log_factorial: np.ndarray) -> np.ndarray:
        y = self.y
        return _total(self.beyond_zero(gammaln, theta) - log_factorial + theta * np.log(theta)
                      + y * np.log(mu) - (theta + y) * np.log(theta + mu))


def _intercepts(block: _Block, offset: np.ndarray, theta: np.ndarray | None, mu: np.ndarray):
    """Refit each gene's intercept with its theta fixed (Poisson if None), from means ``mu``.

    Returns the intercepts, the means, and which genes have a usable fit. This is
    :func:`truecell._glm_nb.glm_fit` where the weighted regression is a weighted mean.
    """
    genes = mu.shape[1]
    intercept, good = np.full(genes, np.nan), np.ones(genes, dtype=bool)
    final = mu.copy()
    running = np.arange(genes)
    eta = np.log(mu)
    deviance = block.deviance(mu, theta)
    previous = None
    for _ in range(MAX_ROUNDS):
        y = block.y
        weight = mu if theta is None else mu * mu / (mu + mu * mu / theta)
        b = _total(weight * (eta + (y - mu) / mu - offset)) / _total(weight)
        last = deviance
        eta = b + offset
        mu = np.maximum(np.exp(eta), SMALLEST_MEAN)
        deviance = block.deviance(mu, theta)
        for _ in range(_MAX_HALVINGS if previous is not None else 0):
            if (np.isfinite(deviance) | ~np.isfinite(b)).all():
                break
            b = np.where(np.isfinite(deviance), b, (b + previous) / 2)
            eta = b + offset
            mu = np.maximum(np.exp(eta), SMALLEST_MEAN)
            deviance = block.deviance(mu, theta)
        failed = ~(np.isfinite(b) & np.isfinite(deviance))
        done = failed | (np.abs(deviance - last) / (np.abs(deviance) + 0.1) < TOLERANCE)
        intercept[running], final[:, running] = b, mu
        good[running[failed]] = False
        if done.all():
            break
        if done.any():
            on = ~done
            block, running = block.take(on), running[on]
            b, eta, mu, deviance = b[on], _columns(eta, on), _columns(mu, on), deviance[on]
            theta = None if theta is None else theta[on]
        previous = b
    return intercept, final, good


def _thetas(block: _Block, mu: np.ndarray) -> np.ndarray:
    """Theta of each gene for fixed means; not finite or not positive where it fails.

    :func:`truecell._glm_nb.theta_ml`, many genes at a time.
    """
    theta = block.y.shape[0] / _total((block.y / mu - 1) ** 2)
    running = np.arange(theta.size)
    for _ in range(MAX_ROUNDS - 1):
        t = np.abs(theta[running])
        theta[running] = t
        usable = np.isfinite(t) & (t > 0)
        if not usable.any():
            break
        block, mu, running, t = (block.take(usable), _columns(mu, usable),
                                 running[usable], t[usable])
        spread = mu + t
        ratio = (block.y + t) / spread
        score = _total(block.beyond_zero(digamma, t) + np.log(t) + 1 - np.log(spread) - ratio)
        information = _total(-block.beyond_zero(_trigamma, t) - 1 / t
                             + (2 - ratio) / spread)
        change = score / information
        theta[running] = t + change
        on = ~(np.abs(change) < THETA_TOLERANCE)
        if not on.any():
            break
        block, mu, running = block.take(on), _columns(mu, on), running[on]
    return theta


def _trigamma(x: np.ndarray) -> np.ndarray:
    return polygamma(1, x)


def _fit_nb_block(y: np.ndarray, offset: np.ndarray):
    """:func:`truecell._glm_nb.fit` for the columns of ``y``, with an offset."""
    block = _Block(y)
    log_factorial = gammaln(y + 1)
    poisson, mu, good = _intercepts(block, offset, None, y + 0.1)
    intercept, theta = poisson.copy(), _thetas(block, mu)
    good &= np.isfinite(theta) & (theta > 0)
    scale = np.sqrt(2 * max(1, y.shape[0] - 1))

    running = np.flatnonzero(good)
    block, mu, log_factorial = (block.take(good), _columns(mu, good),
                                _columns(log_factorial, good))
    t = theta[good]
    loglik = block.loglik(mu, t, log_factorial)
    for _ in range(MAX_ROUNDS):
        if not running.size:
            break
        b, refitted, fine = _intercepts(block, offset, t, mu)
        new = _thetas(block, mu)
        fine &= np.isfinite(new) & (new > 0)
        new_loglik = block.loglik(refitted, new, log_factorial)
        intercept[running], theta[running] = b, new
        good[running[~fine]] = False
        on = fine & ~(np.abs(loglik - new_loglik) / scale + np.abs(t - new) < TOLERANCE)
        block, running = block.take(on), running[on]
        mu, log_factorial, t, loglik = (_columns(refitted, on), _columns(log_factorial, on),
                                        new[on], new_loglik[on])
    return np.where(good, intercept, poisson), np.where(good, theta, np.inf)


def _theta_inf_by_moments(theta: np.ndarray, amean: np.ndarray, var: np.ndarray) -> np.ndarray:
    """v2: theta is infinite where the moment estimate is under 1e-3 of the fitted one.

    When exactly one gene qualifies, sctransform changes none, and neither does this.
    """
    with np.errstate(all="ignore"):
        qualifies = amean ** 2 / (var - amean) / theta < 1e-3
    return theta if qualifies.sum() == 1 else np.where(qualifies, np.inf, theta)


# ---------------------------------------------------------------------------
# Regularization
# ---------------------------------------------------------------------------

def _dispersion_par(log10_gmean: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """The quantity that gets smoothed — R's ``theta_regularization="od_factor"``.

    ``log10(1 + gmean/theta)``, the overdispersion factor, rather than
    ``log10(theta)`` (R's other option, and truecell's old behaviour). The od
    factor is far closer to linear in expression, so the smoother tracks it
    instead of fighting it; smoothing log(theta) against the wrong x-axis is what
    left the regularized theta anti-correlated with R's.
    """
    return np.log10(1.0 + 10.0 ** log10_gmean / theta)


def _theta_from_dispersion_par(log10_gmean: np.ndarray, disp: np.ndarray) -> np.ndarray:
    """Invert :func:`_dispersion_par` once it has been smoothed."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return 10.0 ** log10_gmean / (10.0 ** disp - 1.0)


def _reg_model_pars(model_pars: np.ndarray, log10_gmean_step1: np.ndarray,
                    log10_gmean: np.ndarray, bw_adjust: float, verbose: bool,
                    ignore: np.ndarray, leave_out: np.ndarray, needed: np.ndarray):
    """Smooth per-gene parameters against log10 geometric mean.

    ``model_pars`` is (step1 genes x params) with the dispersion parameter in
    column 0. Genes flagged in ``ignore`` count as outliers, and those in ``leave_out``
    are dropped after the outliers. Returns the smoothed parameters for every gene.

    A gene can be too far from all the genes left for the smoother to reach it. Seurat
    gives it no model, and its SCT assay then has no counts or variable features at all.
    Here its parameters are interpolated between its neighbours', with a warning if it
    is flagged in ``needed`` (v2 replaces those of the genes it models as Poisson).
    """
    outliers = ignore.copy()
    for j in range(model_pars.shape[1]):
        outliers |= _is_outlier(model_pars[:, j], log10_gmean_step1)
    if verbose and outliers.any():
        print(f"  {outliers.sum()} outliers ignored during regularization")
    used = ~outliers & ~leave_out
    model_pars, x = model_pars[used], log10_gmean_step1[used]
    at = np.clip(log10_gmean, x.min(), x.max())
    fit = _ksmooth_normal(x, model_pars, at, _bw_sj(x) * bw_adjust)
    lost = np.isnan(fit).any(axis=1)
    if (lost & needed).any():
        warnings.warn(
            f"{(lost & needed).sum()} gene(s) are expressed at levels far from every gene "
            "the SCTransform model could be estimated on, so their model is interpolated. "
            "Seurat gives no result for such counts.", UserWarning, stacklevel=3)
    if lost.any():
        order = np.argsort(at[~lost], kind="stable")
        for j in range(fit.shape[1]):
            fit[lost, j] = np.interp(at[lost], at[~lost][order], fit[~lost, j][order])
    return fit


# ---------------------------------------------------------------------------
# SCTransform
# ---------------------------------------------------------------------------

def _pearson_residuals(y: np.ndarray, b0: np.ndarray, b1: np.ndarray, theta: np.ndarray,
                       log10_umi: np.ndarray, min_var: float) -> np.ndarray:
    """Pearson residuals of ``y`` (genes × cells) under the fitted model, unclipped."""
    mu = np.exp(np.clip(b0[:, None] + b1[:, None] * log10_umi[None, :], -30, 30))
    var = np.maximum(mu + mu * mu / theta[:, None], min_var)
    return (y - mu) / np.sqrt(var)


def _counts_at_depth(counts: sp.csr_matrix, model: dict[str, np.ndarray],
                     cell_log10_umi: np.ndarray, log10_umi: float,
                     min_variance: float = 0.0, keep_zeros: bool = False,
                     samples: np.ndarray | None = None) -> tuple[sp.csc_matrix, np.ndarray]:
    """The counts the model expects had every cell been sequenced to one depth.

    Hafemeister & Satija (2019, Genome Biology 20:296, Methods) reverse the regression:
    a count's Pearson residual at its own cell's depth is kept, and the count with that
    residual at the common depth ``10^log10_umi`` is the corrected one. For a gene with
    mean ``mu(d) = exp(intercept + slope d)`` at log10 depth ``d`` and variance
    ``v(d) = mu + mu^2 / theta``::

        residual  = (count - mu(cell)) / sqrt(v(cell))
        corrected = mu(common) + residual * sqrt(v(common))

    rounded, and 0 where it is negative. The residual is not clipped.

    ``min_variance`` is v2's lower limit on the variance of a residual. It limits
    ``v(cell)`` only, so a gene with a small mean, whose residuals it shrinks, comes back
    smaller too (#363). :func:`sctransform` passes the limit its residuals had, and
    :func:`prep_sct_find_markers` passes none, as Seurat does.

    ``model`` holds ``intercept``, ``slope`` and ``theta``, one value for each row of
    ``counts``.

    In a cell much shallower than the common depth a count of 0 can come back as 1 or
    more. ``keep_zeros`` leaves it at 0. Without it, the second value returned is the
    number of cells this happened in, genes × samples: ``samples`` numbers each cell's
    sample from 0, with -1 for a cell in none, and is by default one sample of every cell.
    """
    samples = np.zeros(counts.shape[1], dtype=int) if samples is None else samples
    n_samples = samples.max(initial=-1) + 1
    def moments(genes: slice, depth):
        """Mean and variance of ``genes`` (rows) at each of ``depth`` (columns)."""
        mean = np.exp(model["intercept"][genes, None]
                      + np.multiply.outer(model["slope"][genes], depth))
        return mean, mean + mean ** 2 / model["theta"][genes, None]

    common = np.array([log10_umi])
    parts, filled = [], []
    for start in range(0, counts.shape[0], _CORRECT_AT_ONCE):
        genes = slice(start, start + _CORRECT_AT_ONCE)
        raw = counts[genes].toarray()
        mean, variance = moments(genes, cell_log10_umi)
        residual = (raw - mean) / np.sqrt(np.maximum(variance, min_variance))
        mean, variance = moments(genes, common)
        corrected = np.maximum(np.rint(mean + residual * np.sqrt(variance)), 0.0)
        gene, cell = np.nonzero((raw == 0) & (corrected > 0))
        if keep_zeros:
            corrected[gene, cell] = 0.0
        in_one = samples[cell] >= 0
        at = gene[in_one] * n_samples + samples[cell[in_one]]
        filled.append(np.bincount(at, minlength=len(raw) * n_samples).reshape(-1, n_samples))
        parts.append(sp.csr_matrix(corrected))
    return sp.vstack(parts, format="csc"), np.vstack(filled)


# A few raw zeros become counts in any dataset. On PBMC 3k and 8k, ifnb and panc8, each
# fitted whole, it is at most about 8 % of a gene's cells. Where the depth varies more it can be
# above this limit: 14 % on a Visium section of a mouse brain.
_FILLED_SHARE, _FILLED_CELLS = 0.1, 10


def _warn_zeros_filled(function: str, filled: np.ndarray, genes: Sequence[str],
                       sizes: np.ndarray, samples: Sequence[str] | None = None,
                       kind: str = "sample") -> None:
    """Name the genes whose raw zeros became counts in many of a sample's cells.

    ``filled`` is what :func:`_counts_at_depth` counted and ``sizes`` the cells of each
    sample. ``samples`` names them, or is ``None`` for one sample of every cell, and
    ``kind`` says what they are.
    """
    share = np.where(filled >= _FILLED_CELLS, filled / sizes, 0.0)
    worst, where = share.max(axis=1), share.argmax(axis=1)
    listed = np.flatnonzero(worst >= _FILLED_SHARE)
    if not listed.size:
        return
    top = listed[np.argsort(-worst[listed], kind="stable")][:5]
    named = ", ".join(
        f"{genes[g]} ({worst[g]:.0%} of the {sizes[where[g]]} cells"
        + (")" if samples is None else f" of {samples[where[g]]!r})") for g in top)
    warnings.warn(
        f"{function} gave counts to cells with no read of the gene, for {listed.size} "
        f"{'gene' if listed.size == 1 else 'genes'} in {_FILLED_SHARE:.0%} or more of the cells"
        f"{'' if samples is None else f' of a {kind}'}: {named}"
        f"{f' and {listed.size - 5} more' if listed.size > 5 else ''}. Corrected counts are "
        "what the model expects at a common depth, not reads. sctransform(keep_zeros=True) "
        "keeps these zeros.", UserWarning,
        skip_file_prefixes=(os.path.join(os.path.dirname(__file__), ""),))


def _sct_source_assay(assay_obj, name: str, assays) -> str | None:
    """The assay an SCT assay was fitted on, or None if ``assay_obj`` is not one.

    Read from its models (``umi_assay``, Seurat's ``umi.assay``), then from
    ``assay_orig``; an assay named "SCT" with neither falls back to "RNA", as
    Seurat's literal rule does. A recorded source that is the assay itself is
    passed over: a second call before #185 recorded one. Models fitted on
    different assays (after a merge) stop with prep_sct_find_markers' error."""
    models = (getattr(assay_obj, "misc", None) or {}).get("SCTModel.list") or {}
    named = {str(m["umi_assay"]) for m in models.values()
             if isinstance(m, dict) and m.get("umi_assay")}
    named.discard(name)
    if len(named) > 1:
        raise ValueError(
            "Multiple UMI assays are used for SCTransform: "
            + ", ".join(sorted(named))
            + ". Pass assay= the assay holding the raw counts to model.")
    if named:
        return named.pop()
    orig = getattr(assay_obj, "assay_orig", None)
    if _is_sct_assay(assay_obj) and orig and str(orig) != name:
        return str(orig)
    if name == "SCT" and "RNA" in assays:
        return "RNA"
    return None


def _counts_assay_for_sctransform(seurat, assay: str | None) -> str:
    """The assay sctransform reads counts from (#185).

    An SCT assay's counts are already corrected; fitting a model on them gives
    a different result from fitting the raw counts again. Seurat's default
    (``assay = "RNA"``) never reads them, and an explicit ``assay = "SCT"``
    is switched to RNA with a warning. truecell's default is the active assay,
    so an active SCT assay is followed back to its source the same way, and
    so is a chain of them (an SCT assay fitted on another's corrected counts,
    which a second call before #185 made)."""
    name = assay or seurat.active_assay
    if name not in seurat.assays:
        raise KeyError(f"Assay {name!r} not found. The object has {list(seurat.assays)}.")
    source = _sct_source_assay(seurat.assays[name], name, seurat.assays)
    seen = {name}
    while source is not None and source in seurat.assays and source not in seen:
        seen.add(source)
        upstream = _sct_source_assay(seurat.assays[source], source, seurat.assays)
        if upstream is None or upstream in seen:
            break
        source = upstream
    if source is None or source == name:
        return name
    if source not in seurat.assays:
        raise ValueError(
            f"The {name!r} assay holds sctransform's corrected counts, made from "
            f"the {source!r} assay, which this object no longer has. Pass "
            f"assay= the assay holding the raw counts.")
    if assay is not None:
        warnings.warn(
            f"Running SCTransform on the {source} assay while default assay is {name}.",
            UserWarning, stacklevel=3)
    return source


def sctransform(
    seurat,
    assay: Optional[str] = None,
    new_assay_name: str = "SCT",
    n_cells: int = 5000,
    n_genes: int = 2000,
    n_features: int = 3000,
    min_cells: int = 5,
    vars_to_regress: str | list[str] | None = None,
    clip_range: Optional[tuple] = None,
    gene_chunk: int = 500,
    seed: int = 1448145,
    set_default: bool = True,
    vst_flavor: str = "v2",
    bw_adjust: float = 3.0,
    verbose: bool = False,
    do_center: bool = True,
    keep_zeros: bool = False,
    sample_col: str | None = None,
) -> "object":
    """Run SCTransform and attach a normalized assay.

    Mirrors R's ``SCTransform(object)``. Fits the regularized NB model on the
    raw counts of ``assay`` (below) and stores the result as
    ``new_assay_name`` ("SCT").

    Parameters
    ----------
    assay       : the assay whose counts are modelled. Default: the active
                  assay, or, when that is an assay ``sctransform`` made, the
                  assay its model was fitted on, so a second call fits the raw
                  counts again rather than the corrected ones. Naming an SCT
                  assay does the same, with Seurat's warning. (Seurat's default
                  is ``"RNA"`` whatever the active assay, and it switches only
                  an assay literally named "SCT"; truecell follows any assay
                  ``sctransform`` made, and a chain of them, back to the raw
                  counts.)
    n_cells     : cells subsampled for parameter estimation (Seurat default 5000).
    n_genes     : genes used for step-1 estimation, sampled to spread evenly over
                  expression (Seurat default 2000). ``None`` uses every gene.
    n_features  : number of variable features by residual variance (default 3000).
    min_cells   : drop genes detected in fewer than this many cells (default 5).
                  Detected means a count of at least 0.01, sctransform's
                  ``rowSums(umi >= 0.01)``; explicitly stored zeros in a sparse
                  counts layer are not detections. The same count, over all
                  cells, is ``detection_rate``.
    vars_to_regress : metadata columns (e.g. 'percent.mt') regressed out of the
                  Pearson residuals, mirroring SCTransform's vars.to.regress;
                  fitted as :func:`scale_data` fits them (text and categorical
                  columns as one indicator per level; a missing or infinite
                  value raises). A name not in the meta data raises before
                  the model is fitted, as SCTransform stops.
    clip_range  : residual clip for ``scale.data``; default (-√(N/30), √(N/30)).
                  Note this is *not* the clip used when ranking variable features
                  — see below. The residuals are centred after the clip, as in
                  Seurat, so a stored value can pass it by its gene's mean.
    do_center   : subtract each gene's mean from the clipped residuals, as
                  Seurat's ``do.center`` (default ``True``). ``False`` keeps
                  them uncentred, as truecell did before 2.3; ``run_pca`` does
                  not centre, so those give PCA an extra component. With
                  ``vars_to_regress`` the regression centres them either way,
                  as in Seurat.
    vst_flavor  : "v2" (default, as Seurat 5) or "v1". See the module docstring.
    seed        : seeds the draw of the step-1 cells and genes, made as R's ``sample()``
                  makes it after ``set.seed(seed)``; Seurat's ``seed.use``. The cells
                  are R's, the genes not always (see Fidelity in the module docstring).
    bw_adjust   : multiplier on the Sheather-Jones smoothing bandwidth (R's 3).
    set_default : make the new assay the active assay.
    keep_zeros  : leave a count of 0 at 0 in the corrected ``counts`` and in ``data``
                  (see Notes). The residuals, and what is computed from them, do not
                  change. The model records it, so :func:`prep_sct_find_markers` keeps
                  the zeros of this object too. Default ``False``, as in Seurat, which
                  has no such option.
    sample_col  : metadata column with each cell's sample or donor, for the warning
                  below only: without it a shallow sample is lost among the other cells.

    Returns
    -------
    ``seurat``, with the new assay added.

    Notes
    -----
    **Corrected counts are not reads.** They are the counts the model expects had every
    cell been sequenced to the median depth. In a sample much shallower than the rest, a
    gene that is clearly expressed elsewhere gets counts in cells that had no read of it,
    even when none of the sample's cells had one: a sex-linked gene can show up in a donor
    of the other sex. ``keep_zeros=True`` keeps those zeros, and the other corrected
    counts are the same.

    Warns
    -----
    When the correction gave a gene counts in 10 % or more of a sample's cells, and at
    least 10 of them, that had no read of it. The warning names the genes it did so for
    in the most cells. Cells of much the same depth do not set it off. A tissue section
    can, since the depth of its spots varies a lot.

    When genes are expressed at levels far from every gene the model could be
    estimated on, as a small panel can have. Their model is interpolated, which
    is rough. Seurat gives missing counts for every gene there.
    """
    if vst_flavor not in ("v1", "v2"):
        raise ValueError(f"vst_flavor must be 'v1' or 'v2', got {vst_flavor!r}")
    if sample_col is not None and sample_col not in seurat.meta_data.columns:
        raise KeyError(f"sample_col {sample_col!r} not found in meta_data.")

    umi_assay_name = _counts_assay_for_sctransform(seurat, assay)
    src = seurat.assays[umi_assay_name]
    # A layer may be dense, sparse, or an on-disk LazyMatrix — `sp.csc_matrix`
    # is what accepts all three, so keep `issparse` as the discriminator below.
    counts: Any
    if isinstance(src, Assay5):
        name = one_part(src, "counts") or "counts"
        counts = src.layers.get(name)
        all_genes, layer_cells = ([], []) if counts is None else (
            src.features(name), src.cells(name))
    else:
        counts = src.counts if src.has_layer("counts") else None
        all_genes, layer_cells = src._feature_names, src._cell_names
    if counts is None:
        if split_parts(src, "counts"):
            raise ValueError(missing_layer_message("counts", src.layers, "sctransform",
                                                   umi_assay_name))
        raise ValueError("SCTransform requires a counts layer.")

    counts = counts.tocsc() if sp.issparse(counts) else sp.csc_matrix(counts)
    # The layer's own cells, put in the object's order: its columns may be in
    # another order, or be some of the object's cells.
    held = set(layer_cells)
    cell_names = [c for c in seurat.cell_names() if c in held]
    counts = in_order(counts, (all_genes, layer_cells), cells=cell_names)
    counts = counts.astype(float, copy=False)       # single precision would reach the logs
    if not counts.data.all():
        # A stored zero is not a count. Seurat keeps them, and with more zeros stored than
        # counts its median UMI, and the floor on the model variance, are 0.
        counts = _canonical(counts).copy()
        counts.eliminate_zeros()
    G_all, N = counts.shape
    sample_of, sample_names = np.zeros(N, dtype=int), None
    if sample_col is not None:
        sample_of, found = pd.factorize(seurat.meta_data.loc[cell_names, sample_col])
        # A column of whole numbers with a value missing holds 1.0 for 1.
        sample_names = [str(int(name)) if isinstance(name, float) and name.is_integer()
                        else str(name) for name in found]
        if not sample_names:
            raise ValueError(f"sample_col {sample_col!r} has no value in any cell.")
    # The covariates are checked before the model is fitted, as SCTransform
    # checks them: a name not in the meta data stops it.
    design = (_latent_design(seurat.meta_data, vars_to_regress, cell_names,
                             function="sctransform")
              if vars_to_regress else None)

    # A cell's depth counts every gene, those dropped next included.
    total_umi = np.asarray(counts.sum(axis=0)).ravel().astype(float)
    total_umi[total_umi == 0] = 1.0
    log10_umi = np.log10(total_umi)

    # Drop genes detected in too few cells. Detected means a value of at least
    # 0.01, as sctransform's `rowSums(umi >= 0.01)`: a stored zero is not a
    # detection.
    cells_per_gene = _cells_detected(counts.tocsr(), strict_zero=False)
    keep = np.where(cells_per_gene >= min_cells)[0]
    counts = counts[keep, :]
    genes = [all_genes[i] for i in keep]
    G = len(genes)
    counts_csr = counts.tocsr()
    if verbose:
        print(f"  SCTransform ({vst_flavor}): {G}/{G_all} genes kept "
              f"(>= {min_cells} cells), {N} cells")

    log10_gmean = np.log10(_row_gmean(counts_csr, eps=1.0))

    rng = RRandom(seed)

    # ---- step 1: which cells and genes estimate the model ----
    if N > n_cells:
        cells_step1 = rng.sample(N, n_cells)
        # sctransform's `rowSums(umi[, cells_step1] > 0)`.
        det = _cells_detected(counts_csr[:, cells_step1].tocsr(), strict_zero=True)
        genes_step1 = np.where(det >= min_cells)[0]
    else:
        cells_step1 = np.arange(N)
        genes_step1 = np.arange(G)

    gene_amean, gene_var = _row_mean_var(counts_csr)
    overdispersion = gene_var - gene_amean
    poisson_genes = np.zeros(G, dtype=bool)

    if vst_flavor == "v2":
        # Genes whose variance does not exceed their mean carry no NB signal;
        # regularizing them drags the trend, so R models them as pure Poisson.
        poisson_genes = (overdispersion <= 0) | (gene_amean < 0.001)
        genes_step1 = genes_step1[overdispersion[genes_step1] > 0]
        if verbose:
            print(f"  {poisson_genes.sum()} poisson genes excluded from regularization")

    if n_genes is not None and n_genes < len(genes_step1):
        # Sample step-1 genes inversely to their density in log-gmean, so the
        # smoother sees the sparse tails, not just the crowded middle.
        x = log10_gmean[genes_step1]
        prob = 1.0 / (density_at(x, _bw_nrd(x)) + np.finfo(float).eps)
        genes_step1 = genes_step1[rng.sample_prob(prob, n_genes)]

    log10_gmean_step1 = log10_gmean[genes_step1]
    Y1 = counts_csr[genes_step1][:, cells_step1].toarray().astype(float)
    log10_umi_step1 = log10_umi[cells_step1]

    if verbose:
        print(f"  fitting NB model on {len(cells_step1)} cells x "
              f"{len(genes_step1)} genes ...")

    # ---- step 1: fit ----
    if vst_flavor == "v2":
        b0_s1, theta_s1 = _fit_nb_offset(Y1, log10_umi_step1, gene_chunk)
        theta_s1 = _theta_inf_by_moments(theta_s1, gene_amean[genes_step1],
                                         gene_var[genes_step1])
        theta_s1 = np.maximum(theta_s1, 1e-7)
        b1_s1 = np.full(len(genes_step1), np.log(10.0))
    else:
        b0_s1, b1_s1, theta_s1 = _fit_poisson(Y1, log10_umi_step1, gene_chunk)
    del Y1

    # ---- step 2: regularize ----
    model_pars = np.column_stack([_dispersion_par(log10_gmean_step1, theta_s1),
                                  b0_s1, b1_s1])
    # Genes v2 models as Poisson, or whose own theta is infinite, inform neither the
    # bandwidth nor the smoothing, though they are there when outliers are judged.
    fit = _reg_model_pars(model_pars, log10_gmean_step1, log10_gmean, bw_adjust, verbose,
                          ignore=np.isinf(theta_s1), leave_out=poisson_genes[genes_step1],
                          needed=~poisson_genes)

    theta_r = _theta_from_dispersion_par(log10_gmean, fit[:, 0])
    b0r, b1r = fit[:, 1], fit[:, 2]

    if vst_flavor == "v2":
        mean_cell_sum = np.asarray(counts.sum(axis=0)).mean()    # over the kept genes
        with np.errstate(divide="ignore"):
            b0r = np.where(poisson_genes,
                           np.log(np.maximum(gene_amean, 1e-300)) - np.log(mean_cell_sum),
                           b0r)
        theta_r = np.where(poisson_genes, np.inf, theta_r)
        b1r = np.full(G, np.log(10.0))  # fix_slope

    # ---- step 3: residuals ----
    # Two different clips, as in R. Residual *variance* — which ranks the
    # variable features — comes from residuals clipped at sqrt(N); only the
    # stored scale.data is clipped to the much tighter sqrt(N/30). Using the
    # tight clip for both crushes exactly the marker genes that define rare
    # subsets, so the ranking loses them.
    res_clip = np.sqrt(N)
    if clip_range is None:
        c = np.sqrt(N / 30.0)
        clip_lo, clip_hi = -c, c
    else:
        clip_lo, clip_hi = clip_range

    min_var = -np.inf
    if vst_flavor == "v2":
        # R: (median non-zero UMI / 5)^2 — a floor on model variance that stops
        # near-zero fitted means from manufacturing enormous residuals.
        min_var = (np.median(counts_csr.data) / 5.0) ** 2
        if verbose:
            print(f"  min_variance = {min_var:.6g}")

    median_log10_umi = float(np.median(log10_umi))
    res_var = np.zeros(G)
    res_mean = np.zeros(G)

    for start in range(0, G, gene_chunk):
        end = min(start + gene_chunk, G)
        y = counts_csr[start:end].toarray().astype(float)
        z = _pearson_residuals(y, b0r[start:end], b1r[start:end], theta_r[start:end],
                               log10_umi, min_var)
        z_clipped = np.clip(z, -res_clip, res_clip)
        res_var[start:end] = z_clipped.var(axis=1, ddof=1)
        res_mean[start:end] = z_clipped.mean(axis=1)

    # Corrected counts, at this object's median depth: the median of log10(umi), where
    # `prep_sct_find_markers` takes log10 of the median umi. Seurat does the same, and the
    # two differ when the number of cells is even.
    corrected, filled = _counts_at_depth(
        counts_csr, {"intercept": b0r, "slope": b1r, "theta": theta_r}, log10_umi,
        median_log10_umi, min_variance=max(min_var, 0.0), keep_zeros=keep_zeros,
        samples=sample_of)
    if not keep_zeros:
        _warn_zeros_filled("sctransform", filled, genes,
                           np.bincount(sample_of[sample_of >= 0]), sample_names)

    # ---- variable features by residual variance ----
    n_feat = min(n_features, G)
    # Stable, so tied genes keep the assay's order, as R's order() leaves them.
    top = np.argsort(-res_var, kind="stable")[:n_feat]
    var_features = [genes[i] for i in top]

    # ---- scale.data: residuals for the variable features only ----
    top_sorted = np.sort(top)
    y = counts_csr[top_sorted].toarray().astype(float)
    resid = np.clip(_pearson_residuals(y, b0r[top_sorted], b1r[top_sorted], theta_r[top_sorted],
                                       log10_umi, min_var), clip_lo, clip_hi)
    # Centred after the clip, as Seurat's SCTransform (do.center = TRUE): its
    # residual matrix clips and then subtracts each gene's mean, so stored values
    # can pass the clip by that mean. run_pca does not centre, so uncentred
    # residuals gave PCA an extra component made of the gene means.
    if do_center:
        resid -= resid.mean(axis=1, keepdims=True)
    scale_feats = [genes[i] for i in top_sorted]

    if design is not None:
        resid = _regress_out(resid, design)

    sct = Assay5(
        layers={"counts": corrected, "data": _log1p_sparse(corrected)},
        feature_names=list(genes),
        cell_names=list(cell_names),
        assay_orig=umi_assay_name,  # Seurat's SCTAssay(assay.orig = assay)
    )
    sct.set_layer_data("scale.data", sp.csc_matrix(resid), feature_names=scale_feats)
    sct._scaled_features = scale_feats
    sct.variable_features = var_features
    # The fitted model, per gene. Column names are Seurat's, from
    # `obj[["SCT"]]@SCTModel.list[[1]]@feature.attributes` — including the
    # awkward `(Intercept)`, because this table exists to be read alongside
    # Seurat's and renaming the columns would defeat that. `b0r`/`b1r` are the
    # *regularized* coefficients, which is what R stores here too (the
    # unregularized step-1 fits are separate `step1_*` columns there).
    # sctransform's `genes_cell_count[genes] / ncol(umi)`, the `>= 0.01` count
    # that also chose the genes.
    detection_rate = cells_per_gene[keep] / float(N)
    # `variance` is sctransform's own feature attribute, the row variance of the
    # counts over every cell, and the middle column of Seurat's HVFInfo on an SCT
    # assay.
    sct.meta_data["variance"] = pd.Series(gene_var, index=genes)
    sct.meta_data["residual_variance"] = pd.Series(res_var, index=genes)
    sct.meta_data["residual_mean"] = pd.Series(res_mean, index=genes)
    sct.meta_data["theta"] = pd.Series(theta_r, index=genes)
    sct.meta_data["gmean"] = pd.Series(10.0 ** log10_gmean, index=genes)
    sct.meta_data["detection_rate"] = pd.Series(detection_rate, index=genes)
    sct.meta_data["(Intercept)"] = pd.Series(b0r, index=genes)
    sct.meta_data["log_umi"] = pd.Series(b1r, index=genes)

    # The fitted model, recorded whole. `meta_data` above is per *assay*, so a
    # merge of two SCTransformed objects collapses it to one table and the fact
    # that the two halves were corrected at different sequencing depths is
    # lost. This is Seurat's `SCTModel.list`: keyed by model, carrying the cells
    # it was fitted on and the median UMI it corrected to, which is exactly what
    # `prep_sct_find_markers` needs to put them back on a common scale.
    sct.misc["SCTModel.list"] = {
        "model1": {
            "feature_attributes": pd.DataFrame(
                {"theta": theta_r, "(Intercept)": b0r, "log_umi": b1r,
                 "residual_mean": res_mean},
                index=list(genes),
            ),
            "cell_attributes": pd.DataFrame(
                {"umi": total_umi, "log_umi": log10_umi}, index=list(cell_names),
            ),
            # R's `median(cell.attributes[, "umi"])` — the median on the *count*
            # scale, which is what `PrepSCTFindMarkers` minimises over. Not the
            # same as `median_log10_umi` above for an even number of cells.
            "median_umi": float(np.median(total_umi)),
            "umi_assay": umi_assay_name,
            # Seurat's `clips$sct` and `arguments$min_variance`, as fitted: what
            # a gene outside scale.data needs to get its residuals later, and,
            # with the rule the floor came from (`min_variance_original`), which
            # Seurat applies afresh to a query, what
            # find_transfer_anchors(normalization_method="SCT") gives a query.
            "clip_range": (float(clip_lo), float(clip_hi)),
            "min_variance": float(min_var),
            "min_variance_original": "umi_median" if vst_flavor == "v2" else float(min_var),
            # Only when asked for: for prep_sct_find_markers.
            **({"keep_zeros": True} if keep_zeros else {}),
        }
    }

    seurat.assays[new_assay_name] = sct
    if set_default:
        seurat.active_assay = new_assay_name
    if verbose:
        print(f"  SCT assay '{new_assay_name}' added: {G} genes, "
              f"{n_feat} variable features")
    return seurat


def _raw_for_residuals(obj, assay) -> tuple[Any, str, set[str]] | None:
    """The assay with the raw counts ``assay``'s SCT models were fitted on, its name
    and the genes it has counts of; None when the residuals of another gene cannot be
    computed from it.
    """
    models = list((assay.misc.get("SCTModel.list") or {}).values())
    names = {m.get("umi_assay") for m in models}
    name = names.pop() if len(names) == 1 else None
    raw = obj.assays.get(name)
    needed = {"feature_attributes", "cell_attributes", "clip_range", "min_variance"}
    if raw is None or any(not needed <= m.keys() for m in models):
        return None
    if isinstance(raw, Assay5):
        parts = split_parts(raw, "counts") or [n for n in raw.layers if n == "counts"]
        held = {c for p in parts for c in raw.cells(p)}
        genes = {f for p in parts for f in raw.features(p)}
    else:
        held = set(raw.cells()) if raw.has_layer("counts") else set()
        genes = set(raw.features())
    fitted = {c for m in models for c in m["cell_attributes"].index}
    if any(c not in fitted or c not in held for c in assay.cells()):
        return None
    return raw, str(name), genes


def _new_residuals(assay, raw, raw_name: str, genes: list[str], gene_chunk: int = 500):
    """Residuals of ``genes`` in ``assay``'s cells (sparse, genes × cells) from its
    SCT models, as Seurat's ``FetchResidualSCTModel``.

    Each model takes its own cells: their depth when it was fitted, its variance
    floor and its clip, then each gene's mean over those cells is subtracted.
    """
    cells = assay.cells()
    parts: list[Any] = []
    order: list[str] = []
    counts, held, raw_cells = read_joined(raw, "counts", "merge", raw_name, features=genes)
    counts = sp.csr_matrix(counts)
    column = {c: j for j, c in enumerate(raw_cells)}
    kept = set(cells)
    for model in assay.misc["SCTModel.list"].values():
        table = model["cell_attributes"]
        own = [c for c in table.index if c in kept]
        if not own:
            continue
        fit = model["feature_attributes"].loc[held]
        b0, b1, theta = (fit[k].to_numpy(dtype=float) for k in ("(Intercept)", "log_umi", "theta"))
        depth = table.loc[own, "log_umi"].to_numpy(dtype=float)
        mine = counts[:, [column[c] for c in own]]
        blocks = []
        for start in range(0, len(held), gene_chunk):
            at = slice(start, start + gene_chunk)
            z = _pearson_residuals(mine[at].toarray().astype(float), b0[at], b1[at],
                                   theta[at], depth, model["min_variance"])
            z = np.clip(z, *model["clip_range"])
            blocks.append(sp.csr_matrix(z - z.mean(axis=1, keepdims=True)))
        parts.append(sp.vstack(blocks, format="csc"))
        order += own
    return in_order(sp.hstack(parts, format="csc"), (held, order), cells=cells)


def _sct_assays_to_merge(objects: list, name: str) -> list:
    """Each object's SCT assay ``name``, its ``scale.data`` over the genes a merge keeps.

    Seurat's ``merge`` first gives every object the residuals of every gene any of
    them scaled (``FetchResiduals``), and then keeps the genes all of them have. A
    gene an object already scaled keeps its stored residuals; another one's come
    from the object's own models and raw counts, if every model of it fitted the
    gene. Only residuals the merge keeps are computed. An object without its raw
    counts has only the genes it scaled.

    The new residuals are centred and not regressed on ``vars_to_regress``, whatever
    ``sctransform`` was called with, as Seurat's are. Seurat looks for the raw counts
    in an assay named "RNA" only; this uses the assay the model names.
    """
    from .diet import _slim_assay

    assays = [obj.assays[name] for obj in objects]
    union = dict.fromkeys(f for a in assays if "scale.data" in a.layers
                          for f in a.features("scale.data"))
    if not union:
        return assays

    raws, scaled, able = [], [], []
    for obj, assay in zip(objects, assays):
        whole = "scale.data" in assay.layers and set(assay.cells("scale.data")) == set(assay.cells())
        own = set(assay.features("scale.data")) if whole else set()
        found = _raw_for_residuals(obj, assay)
        have = own
        if found is not None:
            fits = [m["feature_attributes"][["theta", "(Intercept)", "log_umi"]]
                    for m in assay.misc["SCTModel.list"].values()]
            fitted = set.intersection(*(set(f.index[f.notna().all(axis=1)]) for f in fits))
            have = {f for f in union if f in fitted and (f in own or f in found[2])} or own
        raws.append(found)
        scaled.append(own)
        able.append(have)
    shared = set(union).intersection(*able)
    without = [i for i, r in enumerate(raws, start=1) if r is None]
    lost = set(union).intersection(*(h for h, r in zip(able, raws) if r is not None)) - shared
    if without and lost:
        warnings.warn(
            f"Assay {name!r}: object(s) {without} of the merge do not hold the raw counts "
            f"and fitted model that residuals are computed from, so {len(lost)} gene(s) "
            "they did not scale are left out of scale.data. Merge before removing the "
            "raw counts, or run sctransform again, to keep them.",
            skip_file_prefixes=(os.path.join(os.path.dirname(__file__), ""),))
    if not shared:
        return assays

    # In the merged assay's gene order, as Seurat's.
    keep = [f for f in dict.fromkeys(f for a in assays for f in a.features()) if f in shared]
    out = []
    for assay, own, found in zip(assays, scaled, raws):
        old = [f for f in keep if f in own]
        new = [f for f in keep if f not in own]
        blocks: list[Any] = []
        rows: list[str] = []
        if old:
            block, rows, columns = read_joined(assay, "scale.data", "merge", name, features=old)
            blocks.append(sp.csc_matrix(in_order(block, (rows, columns), cells=assay.cells())))
        if new and found is not None:
            blocks.append(_new_residuals(assay, found[0], found[1], new))
        row = {f: i for i, f in enumerate(rows + new)}
        values = sp.vstack(blocks, format="csr")[[row[f] for f in keep]].tocsc()
        slim = _slim_assay(assay, list(assay.layers))
        slim.set_layer_data("scale.data", values, feature_names=keep, cell_names=assay.cells())
        slim._scaled_features = keep
        out.append(slim)
    return out


def _log1p_sparse(mat: sp.spmatrix) -> sp.csc_matrix:
    """log1p of a sparse matrix (zeros stay zero)."""
    out = mat.tocsc(copy=True).astype(float)
    out.data = np.log1p(out.data)
    return out


def prep_sct_find_markers(
    seurat,
    assay: str = "SCT",
    umi_assay: Optional[str] = None,
    verbose: bool = True,
):
    """Put a merged object's SCT counts on one scale, before differential expression.

    Mirrors R's ``PrepSCTFindMarkers(object)``. Run it once on an object that
    carries **more than one** SCT model — the state you get by SCTransforming
    several objects separately and merging them — and before any
    ``find_markers`` call on the SCT assay.

    Why it is needed
    ----------------
    `sctransform` corrects each object's counts to *that object's* median
    sequencing depth. Merge two such objects and the two halves of the SCT
    ``counts`` layer are expressed at two different depths, so a fold change
    across them partly measures how deeply each batch happened to be
    sequenced. This re-corrects every cell to the **minimum** median UMI across
    the models, which is the deepest common scale all of them can reach without
    extrapolating.

    What it does
    ------------
    For each model, the Pearson residual is taken at each cell's own depth from
    the **raw** UMI counts (never from the already-corrected ones, so the
    operation is idempotent) and read back out at ``log10(min_median_umi)``.
    ``counts`` becomes the recorrected matrix and ``data`` its ``log1p``.

    It returns early, unchanged, in the two cases R does: when only one model is
    stored, and when every model's recorded ``median_umi`` already equals the
    minimum observed one (Seurat 6.0; 5.5.1 tested ``>``, which skipped after a subset
    had lowered the minimum and so left stale counts).

    Parameters
    ----------
    assay     : the SCT assay to re-correct (default ``"SCT"``).
    umi_assay : assay holding the raw counts. Defaults to the one each model
                recorded at fit time, and raises if the models disagree — as
                R does, since a single corrected matrix cannot come from two
                different count matrices.

    Returns
    -------
    ``seurat``, with the SCT assay's ``counts`` and ``data`` layers replaced.

    Raises
    ------
    KeyError : the object lacks the assay with the raw counts, or `from_anndata` had to
        drop one of the models.

    Notes
    -----
    **Scale factor.** The target depth is ``log10(median(umi))`` — the median on
    the count scale — where an ordinary `sctransform` call uses
    ``median(log10(umi))``. That asymmetry is Seurat's, not a slip. The two differ
    whenever a model has an even number of cells.

    **Minimum variance.** v2's lower limit on a residual's variance, which
    `sctransform` uses when it corrects counts, is not used here, as in Seurat. So
    a gene with a small mean can get higher counts from this function than from
    `sctransform`, even at the same depth.

    **Zeros.** A model fitted with ``sctransform(keep_zeros=True)`` keeps its cells' raw
    zeros here too. For any other, this function warns as `sctransform` does when many of
    a model's cells get counts of a gene they had no read of. It looks at the cells of a
    model together: only `sctransform` takes a ``sample_col``.
    """
    sct = seurat.assays[assay]
    # Each model is copied before its median_umi is rewritten: an object made
    # from this one (diet_truecell, subset) may hold the same model dicts.
    models = {name: dict(model) for name, model in
              (getattr(sct, "misc", {}).get("SCTModel.list") or {}).items()}

    dropped = (getattr(sct, "misc", None) or {}).get(DROPPED_SCT_MODELS)
    if dropped:
        raise KeyError(
            f"assay {assay!r} lost SCT model(s) when it was read from a file: "
            + "; ".join(f"{name!r}: {why}" for name, why in dropped.items())
            + ". Its counts cannot be put on one scale without them. Run sctransform() "
              "again from the raw counts."
        )

    if len(models) <= 1:
        if verbose:
            print("Only one SCT model is stored - skipping recalculating "
                  "corrected counts")
        return seurat

    # R keeps these apart on purpose. `observed` is recomputed from each model's
    # cell attributes every call; `stored` is the depth the counts were last
    # corrected *to*, which this function overwrites. They coincide until the
    # first run.
    observed = {n: float(np.median(m["cell_attributes"]["umi"]))
                for n, m in models.items()}
    min_median_umi = float(min(observed.values()))
    # Seurat 6.0.0 changed this from `>` to `==`. 5.5.1 skipped whenever every stored
    # depth was above the observed minimum, which is exactly the state after a subset
    # removes the shallowest cells: the minimum falls, the stored values stay put, and
    # the counts were left corrected to a depth no cell has any more. It also never
    # skipped after a first call (every stored depth then *equals* the minimum), which
    # re-ran an idempotent correction for nothing. Equality is exact on purpose: the
    # stored depth is a copy of the minimum, not a recomputation of it.
    if all(float(m["median_umi"]) == min_median_umi for m in models.values()):
        if verbose:
            print("Minimum UMI unchanged. Skipping re-correction.")
        return seurat

    if umi_assay is None:
        named = {m.get("umi_assay") for m in models.values()}
        named.discard(None)
        if len(named) > 1:
            raise ValueError(
                "Multiple UMI assays are used for SCTransform: "
                + ", ".join(sorted(str(n) for n in named))
            )
        umi_assay = named.pop() if named else "RNA"
    if umi_assay not in seurat.assays:
        raise KeyError(
            f"assay {umi_assay!r} holds the raw counts these SCT models were "
            f"fitted from, but the object has no such assay"
        )

    if verbose:
        print(f"Found {len(models)} SCT models. Recorrecting SCT counts using "
              f"minimum median counts: {min_median_umi}")

    src = seurat.assays[umi_assay]
    # `: Any` for the same reason the fit path above declares it — the layer may
    # be dense, sparse or an on-disk LazyMatrix, and `issparse` is what picks.
    # Split raw counts are read together: Seurat joins them (#398).
    raw: Any
    if split_parts(src, "counts"):
        raw, raw_genes, raw_cells = read_joined(src, "counts", "prep_sct_find_markers", umi_assay)
    elif isinstance(src, Assay5):
        raw = src.layers.get("counts")
        raw_genes, raw_cells = ([], []) if raw is None else (
            src.features("counts"), src.cells("counts"))
    else:
        raw = src.counts if src.has_layer("counts") else None
        raw_genes, raw_cells = src._feature_names, src._cell_names
    if raw is None:
        raise ValueError(f"assay {umi_assay!r} has no counts layer.")
    raw = raw.tocsc() if sp.issparse(raw) else sp.csc_matrix(raw)
    raw_gene_pos = {g: i for i, g in enumerate(raw_genes)}
    raw_cell_pos = {c: i for i, c in enumerate(raw_cells)}

    all_genes = sct.features()
    all_cells = sct.cells()
    gene_pos = {g: i for i, g in enumerate(all_genes)}
    cell_pos = {c: i for i, c in enumerate(all_cells)}

    target = float(np.log10(min_median_umi))
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []

    for model_name, model in models.items():
        fa = model["feature_attributes"]
        ca = model["cell_attributes"]
        # R: theta not NA and both coefficients finite. A gene the regularization
        # could not fit has no model to re-correct through.
        ok = (fa["theta"].notna()
              & np.isfinite(fa["(Intercept)"])
              & np.isfinite(fa["log_umi"]))
        genes = [g for g in fa.index[ok]
                 if g in raw_gene_pos and g in gene_pos]
        cells = [c for c in ca.index if c in raw_cell_pos and c in cell_pos]
        if not genes or not cells:
            continue

        sub = raw[[raw_gene_pos[g] for g in genes], :][:, [raw_cell_pos[c] for c in cells]]
        fitted = {part: fa.loc[genes, column].to_numpy(dtype=float) for part, column in
                  (("intercept", "(Intercept)"), ("slope", "log_umi"), ("theta", "theta"))}
        keep_zeros = bool(model.get("keep_zeros"))
        corrected, filled = _counts_at_depth(
            sub.tocsr(), fitted, ca.loc[cells, "log_umi"].to_numpy(dtype=float), target,
            keep_zeros=keep_zeros)
        if not keep_zeros:
            _warn_zeros_filled("prep_sct_find_markers", filled, genes,
                               np.array([len(cells)]), [model_name], kind="model")
        coo = corrected.tocoo()
        finite = np.isfinite(coo.data)
        gidx = np.array([gene_pos[g] for g in genes])
        cidx = np.array([cell_pos[c] for c in cells])
        rows.append(gidx[coo.row[finite]])
        cols.append(cidx[coo.col[finite]])
        vals.append(coo.data[finite])
        model["median_umi"] = min_median_umi

    corrected_full = sp.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(all_genes), len(all_cells)),
    )
    # Named, since the layers replaced may hold the cells or genes in another
    # order.
    sct.set_layer_data("counts", corrected_full,
                       cell_names=all_cells, feature_names=all_genes)
    sct.set_layer_data("data", _log1p_sparse(corrected_full),
                       cell_names=all_cells, feature_names=all_genes)
    sct.misc["SCTModel.list"] = models
    return seurat
