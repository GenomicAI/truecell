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
from typing import Any, NamedTuple, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import digamma, gammaln, polygamma

from ._glm_nb import MAX_ROUNDS, SMALLEST_MEAN, THETA_TOLERANCE, TOLERANCE
from ._layers import in_order
from ._r_random import RRandom, density_at
from ._utils import name_list
from .assay5 import (
    DROPPED_SCT_MODELS,
    Assay5,
    _is_sct_assay,
    _rows_placed,
    read_joined,
    split_parts,
)
from .preprocessing import _consensus_features, _latent_design, _regress_out, _scale_rows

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
        filled.append(np.bincount(at, minlength=len(raw) * n_samples).reshape(len(raw), n_samples))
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


def _warn_cells_without_counts(layers: list[tuple]) -> None:
    """Say how many cells have no counts. Seurat's ``SCTransform`` stops at one."""
    empty = sum(int((np.asarray(layer[1].sum(axis=0)).ravel() == 0).sum()) for layer in layers)
    if not empty:
        return
    warnings.warn(
        f"{empty} {'cell has' if empty == 1 else 'cells have'} no counts, where Seurat's "
        "SCTransform stops. sctransform fits them as if they had one read, and gives them "
        "corrected counts and residuals that say nothing about them. Leave them out first, "
        "for example with subset().", UserWarning,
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


class _Fit(NamedTuple):
    """One SCTransform model and what it makes of the counts it was fitted on."""

    genes: list[str]
    cells: list[str]
    counts: sp.csr_matrix           # raw, the modelled genes
    corrected: sp.csc_matrix
    filled: np.ndarray              # as _counts_at_depth counts them
    table: pd.DataFrame             # Seurat's feature.attributes, one row per gene
    umi: np.ndarray
    log10_umi: np.ndarray
    min_variance: float

    def ranked(self, n_features: int | None, cutoff: float) -> list[str]:
        """The variable genes, the highest residual variance first: ``n_features`` of
        them or, with ``None``, every gene that reaches ``cutoff``."""
        res_var = self.table["residual_variance"].to_numpy()
        # Stable, so tied genes keep the assay's order, as R's order() leaves them.
        order = np.argsort(-res_var, kind="stable")
        order = order[res_var[order] >= cutoff] if n_features is None else order[:n_features]
        return [self.genes[i] for i in order]

    def model(self, clip_range, umi_assay: str, vst_flavor: str, keep_zeros: bool) -> dict:
        """The entry of ``SCTModel.list``."""
        return {
            "feature_attributes": self.table[["theta", "(Intercept)", "log_umi",
                                              "residual_mean", "residual_variance"]].copy(),
            "cell_attributes": pd.DataFrame(
                {"umi": self.umi, "log_umi": self.log10_umi}, index=list(self.cells)),
            # R's `median(cell.attributes[, "umi"])` — the median on the *count*
            # scale, which is what `PrepSCTFindMarkers` minimises over. Not the
            # same as the median of `log_umi` for an even number of cells.
            "median_umi": float(np.median(self.umi)),
            "umi_assay": umi_assay,
            # Seurat's `clips$sct` and `arguments$min_variance`, as fitted: what
            # a gene outside scale.data needs to get its residuals later, and,
            # with the rule the floor came from (`min_variance_original`), which
            # Seurat applies afresh to a query, what
            # find_transfer_anchors(normalization_method="SCT") gives a query.
            "clip_range": (float(clip_range[0]), float(clip_range[1])),
            "min_variance": float(self.min_variance),
            "min_variance_original": "umi_median" if vst_flavor == "v2"
                                     else float(self.min_variance),
            # Only when asked for: for prep_sct_find_markers.
            **({"keep_zeros": True} if keep_zeros else {}),
        }


def _fit_layer(counts: sp.csc_matrix, all_genes: Sequence[str], cells: list[str], *,
               n_cells: int, n_genes: int | None, min_cells: int, seed: int, vst_flavor: str,
               bw_adjust: float, gene_chunk: int, keep_zeros: bool,
               samples: np.ndarray, verbose: bool) -> _Fit:
    """Fit one model on ``counts`` (genes × cells): sctransform's ``vst``."""
    N = counts.shape[1]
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
        print(f"  SCTransform ({vst_flavor}): {G}/{len(all_genes)} genes kept "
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

    # Corrected counts, at these cells' median depth: the median of log10(umi), where
    # `prep_sct_find_markers` takes log10 of the median umi. Seurat does the same, and the
    # two differ when the number of cells is even.
    corrected, filled = _counts_at_depth(
        counts_csr, {"intercept": b0r, "slope": b1r, "theta": theta_r}, log10_umi,
        median_log10_umi, min_variance=max(min_var, 0.0), keep_zeros=keep_zeros,
        samples=samples)

    # Column names are Seurat's, from `obj[["SCT"]]@SCTModel.list[[1]]@feature.attributes`
    # — including the awkward `(Intercept)`, because this table exists to be read
    # alongside Seurat's and renaming the columns would defeat that. `b0r`/`b1r` are the
    # *regularized* coefficients, which is what R stores here too (the unregularized
    # step-1 fits are separate `step1_*` columns there).
    table = pd.DataFrame({
        # sctransform's own feature attribute, the row variance of the counts over every
        # cell, and the middle column of Seurat's HVFInfo on an SCT assay.
        "variance": gene_var, "residual_variance": res_var, "residual_mean": res_mean,
        "theta": theta_r, "gmean": 10.0 ** log10_gmean,
        # sctransform's `genes_cell_count[genes] / ncol(umi)`, the `>= 0.01` count
        # that also chose the genes.
        "detection_rate": cells_per_gene[keep] / float(N),
        "(Intercept)": b0r, "log_umi": b1r}, index=genes)
    return _Fit(genes, list(cells), counts_csr, corrected, filled, table, total_umi,
                log10_umi, float(min_var))


def _model_residuals(counts, attributes: pd.DataFrame, log10_umi: np.ndarray,
                     min_variance: float, clip_range, center: bool | np.ndarray = True,
                     gene_chunk: int = 500) -> np.ndarray:
    """Clipped Pearson residuals of ``counts`` (its rows those of ``attributes``).

    Centred after the clip, as Seurat's SCTransform (do.center = TRUE): its
    residual matrix clips and then subtracts each gene's mean, so stored values
    can pass the clip by that mean. ``center`` may be the means to subtract instead.
    """
    b0, b1, theta = (attributes[k].to_numpy(dtype=float)
                     for k in ("(Intercept)", "log_umi", "theta"))
    counts = sp.csr_matrix(counts)
    out = np.empty(counts.shape)
    for start in range(0, len(out), gene_chunk):
        at = slice(start, start + gene_chunk)
        z = np.clip(_pearson_residuals(counts[at].toarray().astype(float), b0[at], b1[at],
                                       theta[at], log10_umi, min_variance), *clip_range)
        if center is True:
            z -= z.mean(axis=1, keepdims=True)
        elif center is not False:
            z -= center[at, None]
        out[at] = z
    return out


def _features_past_cutoff(lists: list[list[str]]) -> list[str]:
    """Genes past a residual-variance cutoff, by the number of ``lists`` that hold them,
    then by median rank, then by name (code points): ``SCTransform.StdAssay``'s order
    with ``variable.features.n = NULL``. One list keeps its order."""
    if len(lists) == 1:
        return lists[0]
    ranks: dict[str, list[int]] = {}
    for genes in lists:
        for rank, gene in enumerate(genes):
            ranks.setdefault(gene, []).append(rank)
    return sorted(ranks, key=lambda g: (-len(ranks[g]), float(np.median(ranks[g])), g))


def _count_layers(assay_obj, name: str) -> list[tuple[str, Any, Sequence[str], Sequence[str]]]:
    """``(label, matrix, genes, cells)`` of the counts, one for each part of a split layer.

    A layer may be dense, sparse, or an on-disk LazyMatrix.
    """
    found: list[tuple[str, Any, Sequence[str], Sequence[str]]]
    if isinstance(assay_obj, Assay5):
        parts = split_parts(assay_obj, "counts") or [n for n in assay_obj.layers if n == "counts"]
        found = [(p.removeprefix("counts."), assay_obj.layers[p], assay_obj.features(p),
                  assay_obj.cells(p)) for p in parts]
    else:
        found = [("counts", assay_obj.counts, assay_obj._feature_names, assay_obj._cell_names)
                 ] if assay_obj.has_layer("counts") else []
    if not found:
        raise ValueError(f"SCTransform requires a counts layer, and assay {name!r} has none.")
    return found


def _joined_filled(fits: list[_Fit], n_samples: int) -> tuple[list[str], np.ndarray]:
    """The genes of ``fits`` and in how many of each sample's cells a zero was filled."""
    genes = list(dict.fromkeys(g for fit in fits for g in fit.genes))
    row = {g: i for i, g in enumerate(genes)}
    total = np.zeros((len(genes), n_samples), dtype=int)
    for fit in fits:
        total[[row[g] for g in fit.genes], :fit.filled.shape[1]] += fit.filled
    return genes, total


def sctransform(
    seurat,
    assay: Optional[str] = None,
    new_assay_name: str = "SCT",
    n_cells: int = 5000,
    n_genes: int = 2000,
    n_features: int | None = 3000,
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
    variance_cutoff: float = 1.3,
    fill_missing: bool = False,
    return_only_var_genes: bool = True,
    residual_features: str | list[str] | None = None,
    do_scale: bool = False,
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
                  ``None`` keeps every gene whose residual variance reaches
                  ``variance_cutoff`` instead. Use it when the samples differ in how
                  much structure they have: a fixed number fills up with genes that
                  only carry noise in a sample of one cell type, where few genes
                  pass the cutoff. A gene without structure has a residual variance
                  near 1.
    variance_cutoff : the residual variance a gene needs with ``n_features=None``;
                  Seurat's ``variable.features.rv.th`` (1.3). Not used otherwise.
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
    clip_range  : residual clip for ``scale.data``; default (-√(N/30), √(N/30)), with
                  N the cells of the whole assay, also when its counts are split.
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
                  With split counts, each layer is a sample unless this names another.
    fill_missing : with split counts, keep a variable gene that some sample's model lacks,
                  with a residual of 0 in that sample's cells. Default ``False``, as in
                  Seurat: the gene has no residuals in any sample, and a warning names it.
                  See Notes.
    return_only_var_genes : keep the residuals of the variable genes only (default).
                  ``False`` keeps those of every gene the models have, one number per gene
                  and cell. :func:`get_residual` adds a few genes for much less memory.
    residual_features : the genes to keep residuals of, in place of the variable ones. They
                  become the variable features. See Notes for where Seurat differs.
    do_scale    : divide each gene's residuals by their standard deviation, within each
                  sample, so that every gene weighs the same in the PCA. Default ``False``.

    Returns
    -------
    ``seurat``, with the new assay added.

    Notes
    -----
    **Several samples.** When the counts are split by sample (``split_layers``), each layer
    gets a model of its own, as in Seurat: its cells and genes are drawn, fitted,
    corrected and centred, and regressed on ``vars_to_regress``, apart from the others'.
    The assay then holds

    * the corrected counts of every gene any model has, 0 in the samples without it, each
      sample at its own median depth. Run :func:`prep_sct_find_markers` before comparing
      samples;
    * residuals for the genes variable in any sample that every model has;
    * one list of variable genes: those variable in the most samples, then by their median
      rank. It can name a gene that a sample's model lacks, which has no residuals;
      :func:`select_sct_integration_features` leaves those out;
    * the models, ``model1`` for the first layer and so on, each with its genes' statistics.
      ``meta_data`` has none then, so :func:`hvf_info` has nothing to show.

    **A gene that one sample lacks.** A model holds the genes counted in ``min_cells`` of its
    sample's cells. A gene variable in one sample and in fewer cells of another has
    residuals there only, and is left out of ``scale.data``, and so of the PCA. That can
    lose the marker of a cell type only some samples have. ``fill_missing=True`` keeps it.
    Each sample's residuals are centred on their mean, so 0 says that the gene does not
    vary within the sample, which is all that is known of it there. The few reads such a
    sample may have are not used.

    **Naming the genes.** With ``residual.features`` Seurat stores the raw counts where the
    corrected ones belong, and takes the floor on the variance from the named genes, so that a
    gene's residuals depend on which others are named. Here the corrected counts, and each
    gene's residuals, are what they are without ``residual_features``.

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

    When cells have no counts, with how many they are. Seurat's ``SCTransform`` stops there.
    They are fitted as if they had one read, and their result says nothing about them.

    When a gene that is variable in one sample has no residuals because another sample's
    model lacks it.

    When genes are expressed at levels far from every gene the model could be
    estimated on, as a small panel can have. Their model is interpolated, which
    is rough. Seurat gives missing counts for every gene there.
    """
    if vst_flavor not in ("v1", "v2"):
        raise ValueError(f"vst_flavor must be 'v1' or 'v2', got {vst_flavor!r}")
    if sample_col is not None and sample_col not in seurat.meta_data.columns:
        raise KeyError(f"sample_col {sample_col!r} not found in meta_data.")

    umi_assay_name = _counts_assay_for_sctransform(seurat, assay)
    held_layers = _count_layers(seurat.assays[umi_assay_name], umi_assay_name)
    chosen = None if residual_features is None else list(dict.fromkeys(name_list(residual_features)))
    if chosen is not None and not any(set(chosen).intersection(own) for _, _, own, _ in held_layers):
        raise ValueError(f"None of residual_features is in assay {umi_assay_name!r}.")
    held = {c for *_, cells in held_layers for c in cells}
    cell_names = [c for c in seurat.cell_names() if c in held]

    # Which sample each cell is in, for the warning: the column's, or the layer's.
    sample_names = None
    if sample_col is not None:
        codes, found = pd.factorize(seurat.meta_data.loc[cell_names, sample_col])
        # A column of whole numbers with a value missing holds 1.0 for 1.
        sample_names = [str(int(name)) if isinstance(name, float) and name.is_integer()
                        else str(name) for name in found]
        if not sample_names:
            raise ValueError(f"sample_col {sample_col!r} has no value in any cell.")
        sample_of = dict(zip(cell_names, codes))
    else:
        sample_of = {c: i for i, (*_, cells) in enumerate(held_layers) for c in cells}
        if len(held_layers) > 1:
            sample_names = [label for label, *_ in held_layers]

    # Each layer's own cells, put in the object's order: its columns may be in
    # another order, or be some of the object's cells.
    layers = []
    for label, mat, all_genes, layer_cells in held_layers:
        own = set(layer_cells)
        cells = [c for c in cell_names if c in own]
        # The covariates are checked before any model is fitted, as SCTransform
        # checks them: a name not in the meta data stops it.
        design = (_latent_design(seurat.meta_data, vars_to_regress, cells,
                                 function="sctransform") if vars_to_regress else None)
        layers.append((label, mat, all_genes, layer_cells, cells, design))
    _warn_cells_without_counts(layers)

    fits: list[_Fit] = []
    for label, mat, all_genes, layer_cells, cells, _ in layers:
        counts: Any = mat.tocsc() if sp.issparse(mat) else sp.csc_matrix(mat)
        if len(layers) > 1:     # Seurat reads a layer's genes in the assay's order
            named = set(all_genes)
            in_assay = [g for g in seurat.assays[umi_assay_name].features() if g in named]
            counts = in_order(counts, (all_genes, layer_cells), features=in_assay, cells=cells)
            all_genes = in_assay
        else:
            counts = in_order(counts, (all_genes, layer_cells), cells=cells)
        counts = counts.astype(float, copy=False)   # single precision would reach the logs
        if not counts.data.all():
            # A stored zero is not a count. Seurat keeps them, and with more zeros stored than
            # counts its median UMI, and the floor on the model variance, are 0.
            counts = _canonical(counts).copy()
            counts.eliminate_zeros()
        if verbose and len(layers) > 1:
            print(f"  layer {label!r}:")
        fits.append(_fit_layer(
            counts, all_genes, cells, n_cells=n_cells, n_genes=n_genes, min_cells=min_cells,
            seed=seed, vst_flavor=vst_flavor, bw_adjust=bw_adjust, gene_chunk=gene_chunk,
            keep_zeros=keep_zeros, samples=np.array([sample_of[c] for c in cells]),
            verbose=verbose))
    if not keep_zeros:
        codes = np.array([sample_of[c] for c in cell_names])
        sizes = np.bincount(codes[codes >= 0])
        genes, filled = _joined_filled(fits, len(sizes))
        _warn_zeros_filled("sctransform", filled, genes, sizes, sample_names)

    # ---- variable features by residual variance ----
    if chosen is None:
        lists = [fit.ranked(n_features, variance_cutoff) for fit in fits]
    else:
        lists = _named_features(fits, chosen, by_variance=n_features is not None)
    if n_features is None:
        var_features = _features_past_cutoff(lists)
        if not var_features:
            raise ValueError(
                f"No gene has a residual variance of {variance_cutoff} or more. Lower "
                "variance_cutoff, or give n_features a number.")
    elif len(fits) == 1:
        var_features = lists[0][:n_features]
    else:
        var_features = _consensus_features(lists, [], n_features)

    # ---- scale.data: residuals for the variable features, or for every gene ----
    # Those variable in any layer that every layer's model has, each layer's from its
    # own model. The clip follows the number of cells in the assay, not in the layer.
    if clip_range is None:
        c = np.sqrt(len(cell_names) / 30.0)
        clip_range = (-c, c)
    variable = {g for ranked in lists for g in ranked}
    kept = variable if return_only_var_genes else {g for fit in fits for g in fit.genes}
    wanted = kept.intersection(*(fit.genes for fit in fits))
    if fill_missing:
        wanted = kept
    elif not variable <= wanted:
        left_out = [g for g in dict.fromkeys(g for ranked in lists for g in ranked)
                    if g not in wanted]
        warnings.warn(
            f"{_genes_without_a_model(left_out)} fill_missing=True keeps such genes, with a "
            "residual of 0 in the samples without them.",
            skip_file_prefixes=(os.path.join(os.path.dirname(__file__), ""),))
    genes = list(dict.fromkeys(g for fit in fits for g in fit.genes))
    scale_feats = [g for g in genes if g in wanted]
    blocks = []
    for fit, (*_, design) in zip(fits, layers):
        row = {g: i for i, g in enumerate(fit.genes)}
        # run_pca does not centre, so uncentred residuals gave PCA an extra component
        # made of the gene means.
        fitted = [g for g in scale_feats if g in row]
        resid = _model_residuals(fit.counts[[row[g] for g in fitted]],
                                 fit.table.loc[fitted], fit.log10_umi, fit.min_variance,
                                 clip_range, center=do_center, gene_chunk=gene_chunk)
        if design is not None:
            resid = _regress_out(resid, design)
        if do_scale:
            # As ScaleData after centring. Uncentred, it divides by the root mean square.
            resid = _scale_rows(resid, do_center=False, scale_max=np.inf, out=resid)
        block = sp.csc_matrix(resid)
        blocks.append(block if fitted == scale_feats else _rows_placed(block, fitted, scale_feats))

    # ---- the assay: every gene a layer's model has, 0 where another's lacks it ----
    if len(fits) == 1:
        corrected, scaled = fits[0].corrected, blocks[0]
    else:
        order = [c for fit in fits for c in fit.cells]
        corrected = in_order(
            sp.hstack([_rows_placed(fit.corrected, fit.genes, genes) for fit in fits],
                      format="csc"), (genes, order), cells=cell_names)
        scaled = in_order(sp.hstack(blocks, format="csc"), (scale_feats, order), cells=cell_names)
    sct = Assay5(
        layers={"counts": corrected, "data": _log1p_sparse(corrected)},
        feature_names=list(genes),
        cell_names=list(cell_names),
        assay_orig=umi_assay_name,  # Seurat's SCTAssay(assay.orig = assay)
    )
    if scale_feats:
        sct.set_layer_data("scale.data", scaled, feature_names=scale_feats)
        sct._scaled_features = scale_feats
    sct.variable_features = var_features
    # The fitted model, per gene. With several there is no one table for the assay, and
    # each model keeps its own.
    if len(fits) == 1:
        for column in fits[0].table:
            sct.meta_data[column] = fits[0].table[column]

    # The fitted models, recorded whole. `meta_data` above is per *assay*, so a
    # merge of two SCTransformed objects collapses it to one table and the fact
    # that the two halves were corrected at different sequencing depths is
    # lost. This is Seurat's `SCTModel.list`: keyed by model, carrying the cells
    # it was fitted on and the median UMI it corrected to, which is exactly what
    # `prep_sct_find_markers` needs to put them back on a common scale.
    sct.misc["SCTModel.list"] = {
        f"model{i}": fit.model(clip_range, umi_assay_name, vst_flavor, keep_zeros)
        for i, fit in enumerate(fits, start=1)}

    seurat.assays[new_assay_name] = sct
    if set_default:
        seurat.active_assay = new_assay_name
    if verbose:
        print(f"  SCT assay '{new_assay_name}' added: {len(genes)} genes, "
              f"{len(var_features)} variable features")
    return seurat


def _named_features(fits: list[_Fit], named: list[str], by_variance: bool) -> list[list[str]]:
    """Those of the genes ``named`` that each model has: by their residual variance, or as
    they were given. Warns of the ones no model has."""
    asked = set(named)
    if by_variance:
        lists = [[g for g in fit.ranked(None, -np.inf) if g in asked] for fit in fits]
    else:
        lists = [[g for g in named if g in own] for own in (set(fit.genes) for fit in fits)]
    found = {g for own in lists for g in own}
    if not found:
        raise ValueError("No model has any of residual_features: too few cells have counts of them "
                         "(min_cells).")
    lost = [g for g in named if g not in found]
    if lost:
        warnings.warn(
            f"{len(lost)} of residual_features are left out, because no model has them: "
            f"{', '.join(lost[:10])}{' ...' if len(lost) > 10 else ''}. They are not in the assay, "
            "or too few cells have counts of them (min_cells).",
            skip_file_prefixes=(os.path.join(os.path.dirname(__file__), ""),))
    return lists


def _genes_without_a_model(genes: list[str]) -> str:
    named = ", ".join(genes[:10]) + (f" and {len(genes) - 10} more" if len(genes) > 10 else "")
    return (f"{len(genes)} gene(s) variable in one sample have no residuals, because the "
            f"model of another sample lacks them: {named}. They are left out of scale.data in "
            "every sample, as in Seurat.")


def _raw_for_residuals(obj, assay, name: str | None = None) -> tuple[Any, str, set[str]] | None:
    """The assay with the raw counts ``assay``'s SCT models were fitted on, its name
    and the genes it has counts of; None when the residuals of another gene cannot be
    computed from it. ``name`` reads the counts from another assay than the models say.
    """
    models = list((assay.misc.get("SCTModel.list") or {}).values())
    names = {m.get("umi_assay") for m in models}
    if name is None:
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
        mine = counts[:, [column[c] for c in own]]
        parts.append(sp.csc_matrix(_model_residuals(
            mine, model["feature_attributes"].loc[held],
            table.loc[own, "log_umi"].to_numpy(dtype=float), model["min_variance"],
            model["clip_range"], gene_chunk=gene_chunk)))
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
    unfitted = [f for f in union if f not in shared and f not in lost]
    if unfitted and not without:
        warnings.warn(
            f"Assay {name!r}: {_genes_without_a_model(unfitted)} "
            "get_residual(merged, features, fill_missing=True) adds such genes, with a "
            "residual of 0 in the samples without them.",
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
