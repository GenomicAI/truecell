"""MULTI-seq demultiplexing — Seurat's ``MULTIseqDemux``.

MULTI-seq (McGinnis, Patterson et al. 2019) is a second cell-hashing chemistry:
lipid- or cholesterol-anchored barcode oligos label each *sample* before pooling,
exactly as antibody hashtags do in Cell Hashing. Demultiplexing is the same
problem as :func:`truecell.hto_demux` solves — turn the per-cell barcode count
matrix back into singlet / doublet / negative calls — but MULTI-seq reaches the
answer a different way, and the two methods often disagree at the margins, so
having both is useful.

Where ``HTODemux`` learns each tag's cutoff by fitting a **negative binomial** to
its background cluster, ``MULTIseqDemux`` reads the cutoff straight off the shape
of each barcode's distribution:

1. **Normalize.** Barcode counts are compositional, so they are centered-log-ratio
   (CLR) normalized — the same transform :func:`truecell.normalize_data` applies with
   ``method="CLR"`` (margin 1, per barcode across cells, as Seurat's default does). As with
   :func:`truecell.hto_demux`, ``normalize=True`` (default) recomputes this from the
   raw counts so the function works straight after object creation; ``normalize=False``
   uses the assay's existing ``data`` layer, matching Seurat's expectation that you
   normalize first.
2. **Find each barcode's threshold.** For one barcode, the CLR values across all
   cells form a bimodal distribution — a tall low mode (cells the barcode never
   stained: its background) and a shorter high mode (cells it did stain). The
   density is R's binned Gaussian kernel estimate, ``KernSmooth::bkde`` (not
   ``density()``), read at 100 points between the barcode's 0.1 % and 99.9 %
   quantiles. The positive mode is the **rightmost** local maximum, however low;
   the background mode is the tallest local maximum in the lower half of the span
   between the leftmost and the rightmost. The threshold is placed a fraction
   ``quantile`` of the way from the background mode to the positive one
   (``quantile=0.7`` sits 70 % toward the positive peak). A cell is positive for
   the barcode when its CLR value reaches that threshold. Barcodes with fewer than
   two modes get no threshold and mark no cells (Seurat likewise skips them), so
   the cells they label are called ``Negative``. A warning names them.
   One cell far above all the others leaves a stretch of zero density, where
   rounding noise can pass for the rightmost peak. Calls can then differ from
   Seurat's, and Seurat's own change with the order of the cells.
3. **Classify.** Count how many barcodes each cell clears: zero → ``Negative``,
   one → that barcode (``Singlet``), more than one → ``Doublet``.

The ``quantile`` that best separates the data is not known a priori. With
``autothresh=True`` the classifier sweeps ``qrange`` (Seurat's default
``0.1 … 0.9``), picks the ``q`` that yields the most singlets, strips the cells it
calls negative, and repeats on the remainder — up to ``maxiter`` rounds — so that
peeling away empty droplets sharpens the modes for the cells that remain. This is
the iterative "semi-supervised" thresholding from McGinnis's ``deMULTIplex``.

Results are written to ``obj.meta_data`` under Seurat's names. ``MULTI_ID`` is the
barcode name for singlets, ``"Doublet"``, or ``"Negative"``, and is also set as the
active identity (so ``subset`` can pull a sample's singlets immediately).
``MULTI_classification`` is the same, except that a doublet is named by its two
highest barcodes, sorted and joined with ``_`` (``"HTO-A_HTO-B"``). The learned
per-barcode thresholds are stashed in ``obj.misc["multiseq_demux"]``.
"""
from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .hto import _hto_matrices


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------


def multiseq_demux(
    seurat,
    assay: str = "HTO",
    quantile: float = 0.7,
    autothresh: bool = False,
    maxiter: int = 5,
    qrange: Optional[Sequence[float]] = None,
    normalize: bool = True,
    margin: int = 1,
    verbose: bool = False,
):
    """Demultiplex pooled samples from barcode counts (Seurat's ``MULTIseqDemux``).

    Mirrors ``MULTIseqDemux(object, assay = "HTO", quantile = 0.7)``. For each
    barcode a Gaussian-kernel-density threshold is placed a fraction ``quantile``
    of the way between its background and positive modes; cells positive for zero /
    one / many barcodes are called ``Negative`` / ``Singlet`` / ``Doublet``.

    The object is mutated in place: ``MULTI_ID`` and ``MULTI_classification``
    metadata columns are written, the active identity is set to ``MULTI_ID``, and
    the learned thresholds are stashed in ``obj.misc["multiseq_demux"]``.
    ``MULTI_classification`` names a doublet by its two highest barcodes, e.g.
    ``"HTO-A_HTO-B"``.

    Parameters
    ----------
    seurat     : a :class:`~truecell.Truecell` object carrying a hashtag/barcode assay.
    assay      : the barcode assay to demultiplex (default ``"HTO"``).
    quantile   : fraction between each barcode's background and positive modes at
                 which its positive cutoff is placed (Seurat default 0.7). Ignored
                 when ``autothresh`` is True.
    autothresh : sweep ``qrange`` for the quantile that maximizes the singlet rate,
                 iteratively removing negatives and re-thresholding the remainder
                 (up to ``maxiter`` rounds). Overrides ``quantile``. It finds more
                 doublets than 0.7, and gives more untagged cells a sample: filter
                 out low-quality barcodes first.
    maxiter    : maximum auto-threshold rounds (default 5).
    qrange     : quantiles swept when ``autothresh`` is True (default
                 ``0.1, 0.15, … 0.9``).
    normalize  : CLR-normalize the counts internally (default). Set False to use the
                 assay's existing ``data`` layer (e.g. a prior
                 ``normalize_data(method="CLR")``).
    margin     : CLR margin when ``normalize`` is True — 1 (per barcode across cells;
                 Seurat's default) or 2 (per cell across barcodes).
    verbose    : print each auto-threshold round's chosen quantile.

    Returns
    -------
    Truecell
        ``seurat``, with the ``MULTI_ID`` classification and identity.
    """
    _, data, feats, cells = _hto_matrices(
        seurat, assay, normalize, margin, "multiseq_demux", need_counts=False)
    n_bc = data.shape[0]
    if n_bc < 2:
        raise ValueError(
            f"MULTIseqDemux needs at least 2 barcodes; assay {assay!r} has {n_bc}."
        )

    # A local array rather than rebinding the Sequence[float]|None parameter.
    qs = (np.round(np.arange(0.1, 0.9 + 1e-9, 0.05), 4) if qrange is None
          else np.asarray(qrange, dtype=float))

    if autothresh:
        calls, thresholds, q_used, lost = _auto_classify(
            data, feats, qs, maxiter, verbose
        )
    else:
        calls, thresholds = _classify_cells(data, feats, quantile)
        q_used = quantile
        lost = _without_threshold(thresholds)
    if lost:
        warnings.warn(
            f"multiseq_demux found no threshold for {len(lost)} of the {n_bc} hashtags in "
            f"assay {assay!r}{' in at least one round' if autothresh else ''}: "
            f"{', '.join(map(str, lost))}. The density of such a hashtag has no separate "
            "background and positive peaks, so no cell counts as positive for it, and its "
            "own cells are called Negative. If any cell carries it, use hto_demux instead"
            f"{'' if autothresh else '; autothresh=True does not bring those cells back'}.",
            stacklevel=2,
        )

    _write_calls(seurat, calls, _name_doublets(calls, data, feats), cells)
    seurat.misc.setdefault("multiseq_demux", {})[assay] = {
        "thresholds": thresholds,
        "quantile": float(q_used),
        "autothresh": bool(autothresh),
    }
    return seurat


# ----------------------------------------------------------------------
# Internals
# ----------------------------------------------------------------------


def _local_maxima(y: np.ndarray) -> np.ndarray:
    """Indices of local maxima of ``y``, as Seurat's ``LocalMaxima`` finds them.

    A peak on either boundary counts, except that a first value equal to the
    second is not one.
    """
    y = np.asarray(y, dtype=float)
    rising = np.concatenate(([True], np.diff(y) > 0))    # True if y rose into i
    peaks = np.flatnonzero(rising & ~np.append(rising[1:], False))
    if y.size > 1 and y[0] == y[1]:
        peaks = peaks[1:]
    return peaks


def _bkde(x: np.ndarray, gridsize: int = 401):
    """``KernSmooth::bkde(x, kernel = "normal")`` at its defaults: a binned
    Gaussian kernel density estimate. Returns the grid and the density on it.

    The bandwidth is the oversmoothed one, the grid reaches four bandwidths past
    the data, each value is split linearly between its two nearest grid points, and
    the kernel, cut at four bandwidths, is convolved with the counts by FFT.
    """
    n = x.size
    tau = 4.0
    h = (1 / (4 * np.pi)) ** 0.1 * (243 / (35 * n)) ** 0.2 * np.sqrt(np.var(x, ddof=1))
    a, b = x.min() - tau * h, x.max() + tau * h
    grid = np.linspace(a, b, gridsize)

    pos = (x - a) / ((b - a) / (gridsize - 1))
    left = pos.astype(int)
    frac = pos - left
    counts = (np.bincount(left, 1 - frac, gridsize)
              + np.bincount(left + 1, frac, gridsize))

    delta = (b - a) / (h * (gridsize - 1))
    n_lags = min(int(tau / delta), gridsize)
    lags = np.arange(n_lags + 1)
    kappa = np.exp(-0.5 * (lags * delta) ** 2) / np.sqrt(2 * np.pi) / (n * h)
    size = 2 ** int(np.ceil(np.log2(gridsize + n_lags + 1)))
    kernel = np.zeros(size)
    kernel[: n_lags + 1] = kappa
    kernel[size - n_lags:] = kappa[:0:-1]
    kernel /= kernel.sum() * (b - a) / (gridsize - 1) * n
    dens = np.fft.ifft(np.fft.fft(kernel) * np.fft.fft(counts, size)).real[:gridsize]
    return grid, dens


def _barcode_modes(x: np.ndarray) -> tuple[float, float] | None:
    """One barcode's background and positive modes, by the rules of Seurat's
    ``ClassifyCells``.

    Returns ``None`` when the barcode has no spread or shows fewer than two modes —
    i.e. no threshold can be learned — in which case it marks no cells positive.
    """
    x = np.asarray(x, dtype=float)
    if x.size < 2 or not np.ptp(x) > 0:
        return None
    first, last = np.quantile(x, [0.001, 0.999])
    grid = np.linspace(first, last, 100)
    dens = np.interp(grid, *_bkde(x))
    peaks = _local_maxima(dens)
    if peaks.size < 2:
        return None

    # The positive mode is the rightmost peak, whatever its height. The background
    # is the tallest peak at or below the middle of the leftmost and the rightmost.
    high = grid[peaks[-1]]
    low_peaks = peaks[grid[peaks] <= (high + grid[peaks[0]]) / 2]
    low = grid[low_peaks[np.argmax(dens[low_peaks])]]
    return float(low), float(high)


def _classify_cells(data: np.ndarray, feats, q: float, modes=None):
    """One thresholding pass at quantile ``q``.

    ``modes`` is ``_barcode_modes`` of each row of ``data``, for a caller that
    tries several ``q``; it is computed when not given.

    Returns ``(calls, thresholds)`` — a per-cell array of barcode name /
    ``"Doublet"`` / ``"Negative"``, and the per-barcode cutoff dict (``inf`` for a
    barcode that yielded no threshold).
    """
    if modes is None:
        modes = [_barcode_modes(row) for row in data]
    cutoffs = np.array([
        np.inf if m is None else (1 - q) * m[0] + q * m[1] for m in modes
    ])
    positive = data >= cutoffs[:, None]
    n_pos = positive.sum(axis=0)

    calls = np.asarray(feats, dtype=object)[positive.argmax(axis=0)]
    calls[n_pos == 0] = "Negative"
    calls[n_pos > 1] = "Doublet"
    return calls, dict(zip(feats, cutoffs.tolist()))


def _without_threshold(thresholds: dict[str, float]) -> list[str]:
    """The barcodes for which :func:`_classify_cells` found no cutoff."""
    return [f for f, t in thresholds.items() if np.isinf(t)]


def _name_doublets(calls: np.ndarray, data: np.ndarray, feats) -> np.ndarray:
    """``calls`` with each ``"Doublet"`` replaced by its two highest barcodes,
    sorted and joined with ``_``.

    Seurat pairs these names with the cells by position, and the positions slip in
    two cases: a cell whose second-highest value is shared by several barcodes adds
    one name for each, so later doublets get another cell's second barcode, and
    ``autoThresh`` drops the negatives from the matrix the names come from, so they
    get another cell's barcodes or ``NA``. Here each doublet gets its own; of
    barcodes that tie, the first in the assay is taken.
    """
    named = calls.copy()
    top2 = np.argsort(-data, axis=0, kind="stable")[:2]
    for j in np.flatnonzero(calls == "Doublet"):
        named[j] = "_".join(sorted(feats[i] for i in top2[:, j]))
    return named


def _find_best_q(data: np.ndarray, feats, qrange) -> float:
    """The quantile in ``qrange`` that classifies the most cells as singlets
    (Seurat maximizes ``pSinglet`` over the sweep; ties keep the earliest ``q``)."""
    n_cells = data.shape[1]
    modes = [_barcode_modes(row) for row in data]
    best_q = float(qrange[0])
    best_frac = -1.0
    for q in qrange:
        calls, _ = _classify_cells(data, feats, float(q), modes)
        nsing = int(np.sum((calls != "Negative") & (calls != "Doublet")))
        frac = nsing / n_cells if n_cells else 0.0
        if frac > best_frac:
            best_frac = frac
            best_q = float(q)
    return best_q


def _auto_classify(data: np.ndarray, feats, qrange, maxiter: int, verbose: bool):
    """Iterative auto-thresholding: sweep for the best quantile, peel off the
    cells it calls negative, and re-threshold the remainder until nothing new is
    negative or ``maxiter`` rounds elapse.

    Returns ``(calls, thresholds, q_used, lost)`` where ``thresholds``/``q_used``
    are from the final round, and ``lost`` names the barcodes without a threshold in
    any round: the cells they label were called negative in it, and those do not
    come back when a later round finds one.
    """
    n_bc, n_cells = data.shape
    remaining = np.arange(n_cells)
    final = np.array(["Negative"] * n_cells, dtype=object)
    thresholds: dict[str, float] = {feats[i]: float("inf") for i in range(n_bc)}
    q_used = float(qrange[0])
    lost: set[str] = set()

    for it in range(1, maxiter + 1):
        sub = data[:, remaining]
        q_used = _find_best_q(sub, feats, qrange)
        calls, thresholds = _classify_cells(sub, feats, q_used)
        final[remaining] = calls
        lost.update(_without_threshold(thresholds))

        neg_local = np.where(calls == "Negative")[0]
        if verbose:
            print(
                f"[multiseq] round {it}: q={q_used:g}, "
                f"{neg_local.size} new negatives"
            )
        if neg_local.size == 0:
            break
        remaining = np.setdiff1d(remaining, remaining[neg_local])
        if remaining.size == 0:
            break

    return final, thresholds, q_used, [f for f in feats if f in lost]


def _write_calls(seurat, calls, classification, cells) -> None:
    """Write ``MULTI_ID`` / ``MULTI_classification`` and set the active identity."""
    target = seurat.cell_names()
    ids = pd.Series(list(calls), index=cells).reindex(target).values
    named = pd.Series(list(classification), index=cells).reindex(target).values
    seurat.meta_data["MULTI_ID"] = list(ids)
    seurat.meta_data["MULTI_classification"] = list(named)
    seurat.idents = list(ids)
