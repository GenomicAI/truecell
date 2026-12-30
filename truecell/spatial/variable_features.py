"""Spatially variable feature detection.

Mirrors Seurat's ``FindSpatiallyVariableFeatures``: score every gene by how
strongly its expression is organised in space, then rank the genes by that
score. Both of R's methods are available through ``method=``:

``"markvariogram"``
    The normalised mark variogram read at one distance, Seurat's default — the
    average squared expression difference between cells that far apart, relative
    to the gene's own variance. No distributional assumption, and it asks a
    sharper question than Moran's I: not "is this gene autocorrelated at all" but
    "how much of its variance has decayed away by distance *r*". The estimator is
    the one Seurat reads from ``spatstat``'s ``markvario``.

``"moransi"``
    Moran's I — one number per gene saying whether neighbouring cells resemble
    each other. Comes with a p-value. By default the spatial weights are R's:
    inverse-squared distance between every pair of cells, row-standardised.
    ``weights="knn"`` swaps in a k-nearest-neighbour graph, which is an
    approximation but drops the cost from O(n²) to O(nk).

Pure NumPy/SciPy — coordinates come from :func:`get_tissue_coordinates`, so any
object with populated ``images`` works (Xenium / Visium / CosMx / MERSCOPE, or
``from_anndata`` on a spatial ``obsm``).
"""
from __future__ import annotations

import warnings
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .._utils import name_list
from ..composition import _bh
from .analysis import get_tissue_coordinates, spatial_knn

METHODS = ("markvariogram", "moransi")
WEIGHTS = ("inverse_square", "knn")

# Distances are computed in row blocks so that the O(n²) weight matrix is never
# materialised. The block is sized to keep one block of distances near this many
# doubles (~80 MB), which is what makes R's all-pairs weighting usable on a slide
# with tens of thousands of cells — R itself allocates the whole n × n matrix and
# runs out of memory well before that.
_BLOCK_DOUBLES = 10_000_000


# ---------------------------------------------------------------------------
# Moran's I
# ---------------------------------------------------------------------------

def _knn_weights(coords: np.ndarray, k: int, row_normalize: bool = True) -> sp.csr_matrix:
    """Sparse spatial weight matrix W from a k-nearest-neighbour graph.

    ``w_ij = 1`` when j is among i's k nearest neighbours (self excluded). With
    ``row_normalize`` each row sums to 1 — the usual row-standardised weights, so
    Moran's I is a plain neighbour-average correlation.
    """
    n = len(coords)
    if n < 3:
        raise ValueError("Need at least 3 cells to compute spatial autocorrelation.")
    k = min(k, n - 1)
    _, idx = spatial_knn(coords, k=k)
    rows = np.repeat(np.arange(n), idx.shape[1])
    cols = np.asarray(idx).ravel()
    W = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
    W.setdiag(0.0)
    W.eliminate_zeros()
    if row_normalize:
        rs = np.asarray(W.sum(axis=1)).ravel()
        rs[rs == 0] = 1.0
        W = sp.diags(1.0 / rs) @ W
    return sp.csr_matrix(W)


def _block_size(n: int) -> int:
    """How many rows of the weight matrix to hold in memory at once."""
    return int(np.clip(_BLOCK_DOUBLES // max(n, 1), 1, max(n, 1)))


def _inverse_square_base(xy: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Rows ``start:stop`` of ``1 / d²``, with the diagonal already zeroed.

    ``cdist`` is used rather than the ``|a|² + |b|² - 2a·b`` expansion because the
    expansion loses roughly half the mantissa on coordinates far from the origin,
    and slide coordinates are exactly that — Xenium microns run into the tens of
    thousands. Matching R here is a matter of not throwing precision away.
    """
    from scipy.spatial.distance import cdist

    d2 = cdist(xy[start:stop], xy, metric="sqeuclidean")
    # w_ii = 0: R writes the zero in after inverting, which is the same thing.
    np.fill_diagonal(d2[:, start:stop], np.inf)
    if not d2.all():
        raise ValueError(
            "Two cells share the same coordinates, so an inverse-distance weight "
            "is infinite. Deduplicate the coordinates, average the cells over a grid with "
            "x_cuts= and y_cuts=, or pass weights='knn'."
        )
    return 1.0 / d2


def _inverse_square_lag(Z: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Row-standardised inverse-square spatial lag, and the moments of W.

    Returns ``(Y, s0, s1, s2)`` with ``Y[g, i] = Σ_j w_ij · Z[g, j]``. This is
    Seurat's weighting — ``weights <- 1 / pos.dist.mat ^ 2`` in ``RunMoransI``,
    row-standardised inside ``Rfast2::moranI`` — evaluated in row blocks so the
    n × n matrix is never held whole.

    Two passes are needed: w_ij = base_ij / rowsum_i, so every row's denominator
    must be known before any weight is final.
    """
    n = len(xy)
    block = _block_size(n)

    rowsum = np.empty(n)
    for s in range(0, n, block):
        e = min(s + block, n)
        rowsum[s:e] = _inverse_square_base(xy, s, e).sum(axis=1)
    rowsum[rowsum == 0] = 1.0

    Y = np.empty((Z.shape[0], n))
    colsum = np.zeros(n)
    s0 = 0.0
    s1 = 0.0
    for s in range(0, n, block):
        e = min(s + block, n)
        base = _inverse_square_base(xy, s, e)
        W = base / rowsum[s:e, None]
        Y[:, s:e] = Z @ W.T
        colsum += W.sum(axis=0)
        s0 += float(W.sum())
        # w_ij + w_ji = base_ij · (1/rowsum_i + 1/rowsum_j), the base being
        # symmetric — so the transpose never has to be formed.
        sym = base * (1.0 / rowsum[s:e, None] + 1.0 / rowsum[None, :])
        s1 += 0.5 * float(np.einsum("ij,ij->", sym, sym))
    # Every row of a row-standardised W sums to 1, so s2 = Σ_i (1 + colsum_i)².
    s2 = float(np.sum((1.0 + colsum) ** 2))
    return Y, s0, s1, s2


def _morans_i_from_lag(Z: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Moran's I per gene, from the expression and its spatial lag.

    ``I = Σ(y - ȳ)(z - z̄) / Σ(z - z̄)²`` — which is ``Rfast2``'s
    ``cor(y, x) · sd(y) / sd(x)`` with the standard deviations cancelled, the
    same number with one fewer place to lose precision. Valid because the lag was
    built from row-standardised weights, so S₀ = n and the usual ``n / S₀`` factor
    is 1.
    """
    Zc = Z - Z.mean(axis=1, keepdims=True)
    Yc = Y - Y.mean(axis=1, keepdims=True)
    num = np.einsum("gi,gi->g", Yc, Zc)
    den = np.einsum("gi,gi->g", Zc, Zc)
    out = np.full(Z.shape[0], np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def _morans_i(Z: np.ndarray, W: sp.csr_matrix) -> np.ndarray:
    """Moran's I for every row of ``Z`` (genes × cells, already mean-centred).

    ``I = (N / S0) · (zᵀ W z) / (zᵀ z)``, vectorised across genes.
    """
    n = W.shape[0]
    s0 = float(W.sum())
    # (W @ Z.T).T[g, i] = Σ_j W[i, j] · Z[g, j]  →  row-wise zᵀWz below.
    WZ = np.asarray((W @ Z.T).T)
    num = np.einsum("gi,gi->g", Z, WZ)
    den = np.einsum("gi,gi->g", Z, Z)
    out = np.full(Z.shape[0], np.nan)
    ok = den > 0
    out[ok] = (n / s0) * num[ok] / den[ok]
    return out


def _morans_moments(W: sp.csr_matrix) -> tuple[float, float]:
    """(expected I, variance of I) under the normality assumption.

    Depends only on the weight matrix, so it is computed once for all genes.
    """
    n = W.shape[0]
    s0 = float(W.sum())
    A = W + W.T
    s1 = 0.5 * float(A.multiply(A).sum())
    row = np.asarray(W.sum(axis=1)).ravel()
    col = np.asarray(W.sum(axis=0)).ravel()
    s2 = float(np.sum((row + col) ** 2))
    return _moments_from_sums(n, s0, s1, s2)


def _moments_from_sums(n: int, s0: float, s1: float, s2: float) -> tuple[float, float]:
    """(expected I, variance of I) under normality, from the three weight sums.

    Split out from :func:`_morans_moments` so the blocked inverse-square path can
    accumulate S₀/S₁/S₂ as it goes and share the closed form, rather than holding
    an n × n matrix just to total it up.
    """
    e_i = -1.0 / (n - 1)
    var = (n**2 * s1 - n * s2 + 3 * s0**2) / (s0**2 * (n**2 - 1)) - e_i**2
    return e_i, max(var, 0.0)


def _moransi_table(
    Z: np.ndarray,
    xy: np.ndarray,
    genes: list[str],
    k: int,
    weights: str = "inverse_square",
) -> pd.DataFrame:
    """Moran's I, its p-value and rank, for every row of ``Z``."""
    from .._tails import normal_two_sided

    if weights == "inverse_square":
        Y, s0, s1, s2 = _inverse_square_lag(Z, xy)
        moran = _morans_i_from_lag(Z, Y)
        e_i, var = _moments_from_sums(len(xy), s0, s1, s2)
    else:
        W = _knn_weights(xy, k=k)
        moran = _morans_i(Z, W)
        e_i, var = _morans_moments(W)

    if var > 0:
        z = (moran - e_i) / np.sqrt(var)
        pval = normal_two_sided(z)
    else:
        pval = np.ones_like(moran)
    pval = np.where(np.isnan(moran), 1.0, pval)

    res = pd.DataFrame(
        {
            "moransi": moran,
            "moransi_pval": pval,
            "moransi_padj": _bh(pval),
        },
        index=genes,
    )
    # Rank 1 = the largest |I|. Seurat sorts by its permutation p-value, then by
    # |I|, and every gene with real structure ties at the smallest p-value the
    # permutations can give (#206).
    return _ranked(res, "moransi_rank", -np.abs(moran))


# ---------------------------------------------------------------------------
# Mark variogram
# ---------------------------------------------------------------------------

def _nrd0_of_pairs(d: np.ndarray) -> float:
    """R's ``bw.nrd0`` of the pair distances, each counted twice (i to j, j to i)."""
    n = 2 * len(d)
    srt = np.sort(d)

    def quantile(p: float) -> float:                # R's type 7
        h = (n - 1) * p
        lo = int(h)
        return srt[lo // 2] + (h - lo) * (srt[min(lo + 1, n - 1) // 2] - srt[lo // 2])

    sd = float(np.sqrt(2.0 * np.sum((d - d.mean()) ** 2) / (n - 1)))
    spread = min(sd, (quantile(0.75) - quantile(0.25)) / 1.34) or sd or float(srt[0]) or 1.0
    return 0.9 * spread * n ** -0.2


def _variogram_weights(
    xy: np.ndarray, r_metric: float, bandwidth: float | None = None
) -> sp.csr_matrix:
    """The weight of every cell pair in the mark variogram at ``r_metric``.

    ``spatstat``'s ``markvario`` with Seurat's settings, the translation-corrected
    curve (``trans``) at the distance on its grid nearest ``r_metric``:

    * the window is the bounding box of the cells, and only pairs up to ``rmax``
      apart count, a quarter of the box's shorter side or the radius expected to
      hold 1,000 cells, whichever is smaller;
    * the curve is evaluated at 513 distances from 0 to ``rmax``;
    * a pair weighs ``area / overlap of the window with itself shifted by the
      pair's offset``, at most 100, times a Gaussian kernel in its distance, whose
      standard deviation is ``bandwidth`` (default R's ``bw.nrd0`` over the pairs).

    R evaluates the kernel with ``density()``, which bins the distances linearly on
    a grid of 1,024 points and interpolates linearly between them. Both steps are
    linear, so they are a fixed weight per distance: the kernel read off that grid.
    """
    from scipy.spatial import cKDTree

    n = len(xy)
    side = np.ptp(xy, axis=0)
    area = float(side[0] * side[1])
    if area <= 0:
        raise ValueError("The cells lie on one line, so the mark variogram has no window.")
    rmax = min(float(np.sqrt(1000.0 * area / (np.pi * n))), float(side.min()) / 4.0)
    if r_metric > rmax:
        warnings.warn(
            f"r_metric={r_metric:g} is beyond the largest distance the mark variogram is "
            f"estimated at on this image, {rmax:.4g}; it is read there, as in Seurat.",
            UserWarning, stacklevel=4,
        )
    pairs = cKDTree(xy).query_pairs(rmax, output_type="ndarray")      # unique, i < j
    if len(pairs) == 0:
        raise ValueError(f"No two cells are within {rmax:.4g} of each other.")
    offset = np.abs(xy[pairs[:, 0]] - xy[pairs[:, 1]])
    d = np.hypot(offset[:, 0], offset[:, 1])
    bw = _nrd0_of_pairs(d) if bandwidth is None else float(bandwidth)

    curve = np.linspace(0.0, rmax, 513)
    r = curve[np.argmin(np.abs(curve - r_metric))]
    grid = np.linspace(-4.0 * bw, rmax + 4.0 * bw, 1024)
    step = grid[1] - grid[0]
    at = (r - grid[0]) / step
    below = int(at)
    # Scaled so that the largest weight any pair can take is 1, which cancels in the
    # ratio: with every pair many bandwidths from r it would underflow to 0 / 0.
    log_kernel = np.stack([-0.5 * ((k - np.arange(1024)) * step / bw) ** 2
                           for k in (below, below + 1)])
    near = np.clip(np.searchsorted(grid, d) - 1, 0, 1022)
    used = np.zeros(1024, dtype=bool)
    used[near] = used[near + 1] = True
    log_kernel[:, ~used] = -np.inf
    kernel = np.exp(log_kernel - log_kernel.max())
    w = np.interp(d, grid, (1.0 - (at - below)) * kernel[0] + (at - below) * kernel[1])

    keep = w > w.max() * 1e-25
    pairs, offset, w = pairs[keep], offset[keep], w[keep]
    w = w * np.minimum(area / ((side[0] - offset[:, 0]) * (side[1] - offset[:, 1])), 100.0)
    K = sp.csr_matrix((w, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return (K + K.T).tocsr()


def _mark_variogram(Z: np.ndarray, K: sp.csr_matrix) -> np.ndarray:
    """Normalised mark variogram for the pair weights ``K``, for every row of ``Z``.

    ``γ(r) = E[ ½·(m_i − m_j)² | d_ij ≈ r ] / Var(m)`` — a weighted average over
    the pairs, divided by the gene's
    own variance so the scale of expression drops out. γ ≈ 1 means two cells r
    apart differ as much as two cells picked at random, i.e. no spatial
    structure at that distance; γ < 1 means they still resemble each other.

    ``Z`` must be mean-centred, so ``Var(m)`` is its row-wise mean square.

    The pairwise differences are never materialised — that array would be genes
    × pairs. Because K is symmetric with a zero diagonal,
    ``Σ_{i<j} K_ij·(m_i − m_j)² = Σ_i s_i·m_i² − mᵀKm`` with ``s = K·1``, which
    is two sparse products no matter how many pairs there are.
    """
    total = float(K.sum())                          # = 2 · Σ_{i<j} w_ij
    s = np.asarray(K.sum(axis=1)).ravel()
    KZ = np.asarray((K @ Z.T).T)                    # genes × cells
    quad = np.einsum("gi,gi->g", Z, KZ)             # mᵀKm
    sq = (Z**2) @ s                                 # Σ_i s_i·m_i²
    gamma = (sq - quad) / total                     # the ½ cancels the 2 in `total`

    var = np.einsum("gi,gi->g", Z, Z) / Z.shape[1]
    out = np.full(Z.shape[0], np.nan)
    ok = var > 0                                    # a flat gene has no variogram
    out[ok] = gamma[ok] / var[ok]
    return out


def _markvariogram_table(
    Z: np.ndarray,
    xy: np.ndarray,
    genes: list[str],
    r_metric: float,
    bandwidth: float | None,
) -> pd.DataFrame:
    """The normalised mark variogram at ``r_metric``, and its rank."""
    if r_metric <= 0:
        raise ValueError("r_metric must be positive.")
    if bandwidth is not None and bandwidth <= 0:
        raise ValueError("bandwidth must be positive.")

    gamma = _mark_variogram(Z, _variogram_weights(xy, r_metric, bandwidth))

    res = pd.DataFrame({"markvariogram": gamma}, index=genes)
    # Rank 1 = most spatially variable: the *least* variance decayed by distance r.
    return _ranked(res, "markvariogram_rank", gamma)


# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------

def _ranked(res: pd.DataFrame, column: str, key: np.ndarray) -> pd.DataFrame:
    """``res`` sorted by ``key``, lowest first, with ranks 1 to n in ``column``.

    Ties keep the order of the features, as R's ``order`` leaves them. A gene that
    is flat across the cells has no spatial score (NaN, from a zero denominator)
    and goes last, which is where ``argsort`` puts a NaN.
    """
    res = res.iloc[np.argsort(key, kind="stable")].copy()
    res[column] = np.arange(1, len(res) + 1)
    return res


def _default_image(seurat, assay_name: str) -> str | None:
    """The first image of the assay that has cells, Seurat's default.

    An image of the assay this one was derived from counts too, as in Seurat's
    ``Images(assay = )``: an SCT assay takes the images of the assay it was made
    from. When no image names either (they were built without an assay) it is the
    first image, where Seurat stops.
    """
    images = {name: fov for name, fov in (getattr(seurat, "images", None) or {}).items()
              if len(fov.cells())}
    names = {assay_name, getattr(seurat.assays.get(assay_name), "assay_orig", None)} - {None, ""}
    own = [name for name, fov in images.items() if getattr(fov, "assay", "") in names]
    return next(iter(own or images), None)


def find_spatially_variable_features(
    seurat,
    features: str | list[str] | None = None,
    method: str = "markvariogram",
    k: int = 10,
    weights: str = "inverse_square",
    assay: str | None = None,
    layer: str = "scale.data",
    image: Optional[Union[str, Sequence[str]]] = None,
    r_metric: float = 5.0,
    bandwidth: float | None = None,
    x_cuts: int | None = None,
    y_cuts: int | None = None,
) -> pd.DataFrame:
    """Rank features by how spatially structured their expression is.

    Mirrors R's ``FindSpatiallyVariableFeatures(obj, selection.method = ...)``.

    Parameters
    ----------
    features : restrict to these genes (default: all in the assay). Passing the
               variable features keeps this fast on large panels.
    method   : ``"markvariogram"`` (default, as in Seurat) or ``"moransi"``.
    weights  : *moransi only* — ``"inverse_square"`` (default) reproduces R
               exactly: 1/d² between every pair of cells, row-standardised.
               ``"knn"`` uses a k-nearest-neighbour graph instead, an
               approximation that trades R's O(n²) cost for O(nk). Prefer it only
               when the slide is too large to wait on; see the note below on how
               far the two answers drift apart.
    k        : *moransi only, weights="knn" only* — neighbours per cell.
    r_metric : *markvariogram only* — the distance at which to read the variogram,
               in the units of the coordinates, as Seurat's ``r.metric`` is: microns
               for Xenium, full-resolution pixels for Visium. The default of 5 is
               less than the typical distance between neighbours on either, so it
               compares each cell with those next to it. For cells further apart,
               pass a distance, such as five times the spot spacing.
    bandwidth: *markvariogram only* — standard deviation of the kernel that
               averages over pairs close to ``r_metric`` apart, in the same units.
               Default: R's rule, ``bw.nrd0`` over the pair distances.
    x_cuts, y_cuts : average the cells in each square of a grid first, and score the
               squares: this many columns and rows, as Seurat's ``x.cuts`` and ``y.cuts``.
               Both statistics compare every pair, so a grid makes a slide of many cells
               affordable, and lets Moran's I run when cells share a place. A pattern finer
               than a square is lost. A square is at the mean place of its cells, and an
               empty one is left out. With one of the two given, the other is the same;
               Seurat then makes no grid. The default is no grid.
    layer    : expression layer. ``"scale.data"`` by default, as in Seurat's
               object method, so only the features that were scaled are
               ranked; ``"data"`` ranks every gene on its log-normalized values.
    image    : the image whose cells are scored. Default: the assay's first image,
               as in Seurat; an object with several sections needs one call per
               image. A list pools the images in one coordinate frame, which is
               right only when they share one, such as the fields of view of a
               single section: cells of two sections would become neighbours.

    Returns
    -------
    DataFrame indexed by gene, sorted so that rank 1 is the most spatially
    variable, with the columns for the chosen method:

    ``moransi``
        ``moransi`` (I; +ve = spatially clustered), ``moransi_pval`` (two-sided,
        normality assumption), ``moransi_padj`` (Benjamini-Hochberg) and
        ``moransi_rank``, by the magnitude of I: a gene that alternates between
        neighbouring cells (I well below 0) is as structured as a clustered one.
    ``markvariogram``
        ``markvariogram`` (γ at ``r_metric``; **lower** = more spatially
        structured, ≈ 1 = none) and ``markvariogram_rank``. There is no p-value —
        the variogram has no closed-form null, and R does not offer one either.

    A gene with one value in every cell of the image gets ``NaN`` and ranks last.

    The same columns are also written into the assay's feature-level metadata,
    as ``find_variable_features`` does.

    Notes
    -----
    Seurat ranks ``scale.data`` by default, and so does this. Moran's I does not
    change when a gene is shifted and rescaled, so ``data`` gives the same
    statistic except where ScaleData clipped a value at 10. Be aware that when a few
    strongly spatial genes dominate a cell's library size, log-normalization
    divides every gene by a spatially-structured total and leaks that structure
    into otherwise-flat genes — inflating their score. That is a property of
    compositional normalization, not of either statistic; it is negligible on
    real panels but can bite on small synthetic ones.

    The ``moransi`` **statistic** matches R to ~1e-15 with the default weights.
    The **p-value** deliberately does not. R runs a 999-permutation test through
    ``Rfast2::moranI``, which on a 248-gene panel returns just 13-15 distinct
    values (unseeded, so they vary run to run) and ties 230-235 genes at its
    1/1025 floor — it cannot separate the most spatially
    variable gene from the two-hundredth. Seurat sorts by that p-value and then by
    the magnitude of I, so the genes at the floor are in order of ``|I|``, which is
    the order used here for every gene; those above it, near no structure at all,
    change places between Seurat's own runs. The normal-approximation p-value here is
    continuous, deterministic, and standard for Moran's I, so it is kept; matching
    R would cost information and gain nothing. ``weights="knn"`` changes the
    statistic itself, not just its cost. It is a decent approximation — on 2,000
    Xenium cells it tracks R at Pearson 0.986 and recovers 46 of R's top 50 genes
    — but it runs a median 1.23× high, differs by up to 0.14 in absolute I, and
    agrees on only 7 of R's top 10. Close enough to mislead, not close enough to
    call parity, which is why it is no longer the default.

    ``markvariogram`` is Seurat's number: the translation-corrected curve of
    ``spatstat``'s ``markvario`` at the distance nearest ``r_metric``, to 1.1e-11 on
    2,000 Xenium cells, with the same rank for all 248 genes. ``r_metric`` is not
    scale-free, so the same call reads a different distance on a slide in pixels
    and on one in microns, in Seurat too. On a regular lattice with
    ``r_metric`` far below its spacing, R's ``density()`` returns rounding noise
    where the kernel's tail should be; the value here is the one it is meant to give.
    """
    from ..markers import _get_expression_layer

    if method not in METHODS:
        raise NotImplementedError(
            f"method={method!r} is not implemented; use one of {list(METHODS)}."
        )
    if weights not in WEIGHTS:
        raise ValueError(
            f"weights={weights!r} is not recognised; use one of {list(WEIGHTS)}."
        )
    if method != "moransi" and weights != "inverse_square":
        raise ValueError(
            f"weights={weights!r} applies to Moran's I only: pass method='moransi' as well."
        )

    assay_name = assay or seurat.active_assay
    coords = get_tissue_coordinates(
        seurat, _default_image(seurat, assay_name) if image is None else image)
    if coords.empty:
        raise ValueError("Object has no spatial coordinates.")
    # A cell can appear once per image; keep its first placement.
    coords = coords.drop_duplicates(subset="cell")

    from ..assay5 import split_parts

    assay_obj = seurat.assays[assay_name]
    if not _has_layer(assay_obj, layer) and not split_parts(assay_obj, layer):
        raise ValueError(
            f"Layer {layer!r} not found in assay {assay_name!r}. Like Seurat, this "
            f"reads scale.data by default: run scale_data(obj, assay={assay_name!r}) first, or pass "
            "layer='data'."
        )
    data, feature_names, layer_cells = _get_expression_layer(
        assay_obj, layer, "find_spatially_variable_features", assay_name)

    # Columns are found by the layer's *own* cell names. `seurat.cell_names()`
    # names the metadata rows, not the matrix columns; the two agree on a
    # well-formed object, and when a subset let them drift apart this paired
    # every cell's coordinates with another cell's expression.
    pos = {c: i for i, c in enumerate(layer_cells)}
    keep = [c for c in coords["cell"] if c in pos]
    if len(keep) < 3:
        raise ValueError("Fewer than 3 cells have both coordinates and expression.")
    col_idx = [pos[c] for c in keep]
    xy = coords.set_index("cell").loc[keep, ["x", "y"]].to_numpy(dtype=float)

    if features is not None:
        want = set(name_list(features))
        rows = [i for i, f in enumerate(feature_names) if f in want]
        if not rows:
            raise ValueError("None of the requested features are in the assay.")
    else:
        rows = list(range(len(feature_names)))
    genes = [feature_names[i] for i in rows]

    sub = data[rows, :][:, col_idx]
    if x_cuts is not None or y_cuts is not None:
        sub, xy = _binned(sub, xy, y_cuts if x_cuts is None else x_cuts,
                          x_cuts if y_cuts is None else y_cuts)
        if len(xy) < 3:
            raise ValueError(f"Only {len(xy)} squares of the grid have cells, and at least 3 are "
                             "needed. Use more x_cuts and y_cuts.")
    X = np.asarray(sub.toarray() if sp.issparse(sub) else sub, dtype=float)
    Z = X - X.mean(axis=1, keepdims=True)
    # The mean of equal values can miss them by rounding, and a row of 1e-17 would
    # score. Exact zeros give NaN: a gene that is flat here, such as one undetected in
    # this image but scaled together with another, has no spatial pattern.
    Z[np.ptp(X, axis=1) == 0] = 0.0

    if method == "moransi":
        res = _moransi_table(Z, xy, genes, k=k, weights=weights)
    else:
        res = _markvariogram_table(Z, xy, genes, r_metric=r_metric, bandwidth=bandwidth)

    _write_feature_meta(assay_obj, res)
    return res


def _cut(values: np.ndarray, n: int, name: str) -> np.ndarray:
    """Which of ``n`` equal intervals each value is in: R's ``cut(values, n)``, whose
    intervals hold their upper end and whose outer ends are moved out by a thousandth."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError(f"{name} must be a whole number of at least 2, not {n!r}.")
    low, high = values.min(), values.max()
    if low == high:
        margin = (abs(low) or 1.0) / 1000
        breaks = np.linspace(low - margin, high + margin, n + 1)
    else:
        breaks = np.linspace(low, high, n + 1)
        margin = (high - low) / 1000
        breaks[0], breaks[-1] = low - margin, high + margin
    return np.searchsorted(breaks, values, side="left") - 1


def _binned(data, xy: np.ndarray, x_cuts, y_cuts) -> tuple[np.ndarray, np.ndarray]:
    """``data`` (genes × cells) and ``xy`` averaged over the squares of a grid, in the order
    the cells reach them: Seurat's ``BinData``."""
    square = _cut(xy[:, 0], x_cuts, "x_cuts") * int(y_cuts) + _cut(xy[:, 1], y_cuts, "y_cuts")
    codes = pd.factorize(square)[0]
    n_cells = np.bincount(codes)
    into = sp.csr_matrix((1.0 / n_cells[codes], (np.arange(len(codes)), codes)))
    means = data @ into
    return np.asarray(means.toarray() if sp.issparse(means) else means), into.T @ xy


def _has_layer(assay_obj, layer: str) -> bool:
    """Whether the assay holds ``layer``."""
    from ..assay5 import Assay5

    if isinstance(assay_obj, Assay5):
        return layer in assay_obj.layers or layer.replace(".", "_") in assay_obj.layers
    if layer in ("scale.data", "scale_data"):
        mat = getattr(assay_obj, "scale_data", None)
        return mat is not None and min(getattr(mat, "shape", (0,))) > 0
    return True


def _write_feature_meta(assay_obj, res: pd.DataFrame) -> None:
    """Store the score columns in the assay's feature-level metadata."""
    meta = getattr(assay_obj, "meta_features", None)
    attr = "meta_features"
    if meta is None:
        meta = getattr(assay_obj, "meta_data", None)   # Assay5
        attr = "meta_data"
    if meta is None:
        return
    for col in res.columns:
        meta.loc[res.index, col] = res[col]
    setattr(assay_obj, attr, meta)
