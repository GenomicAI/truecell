"""Preprocessing functions for single-cell RNA-seq analysis.

Mirrors Seurat's NormalizeData(), FindVariableFeatures(),
ScaleData(), and PercentageFeatureSet().
"""
from __future__ import annotations

import re
import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._layers import layer_names
from ._utils import drop_columns, name_list, row_blocks
from .command import log_truecell_command
from .lazy import is_lazy


# Cells per block when streaming an on-disk layer. Peak memory for the
# streaming paths is a function of this, not of the dataset size.
_CELL_BLOCK = 10_000

# Every per-feature column `find_variable_features` can write, across methods.
# Whichever method runs owns the table, so the ones it does not write are
# removed rather than left describing a selection that has been replaced.
_HVF_COLUMNS = {
    "mean", "variance", "variance.expected", "variance.standardized",
    "mvp.mean", "mvp.dispersion", "mvp.dispersion.scaled",
}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _cell_blocks(matrix, block_size: int = _CELL_BLOCK):
    """Yield ``matrix`` in blocks of ``block_size`` cells, as CSC blocks.

    Accepts a :class:`~truecell.lazy.LazyMatrix` or a scipy sparse matrix, so a
    reduction written once serves both the on-disk and the in-memory layer.
    That matters beyond tidiness: statistics computed by two implementations
    agree only to rounding, and where a *tie-break* consumes them, rounding
    decides which features come back.
    """
    if is_lazy(matrix):
        for _, _, block in matrix.col_blocks(block_size):
            yield block
        return
    csc = matrix.tocsc()
    for start in range(0, csc.shape[1], block_size):
        yield csc[:, start:min(start + block_size, csc.shape[1])]


def _get_assay(seurat, assay: Optional[str]):
    return seurat.assays[assay or seurat.active_assay]


def _get_layer(assay_obj, layer: Optional[str], needed_by: str = "This call",
               assay: str | None = None):
    """One layer's matrix (Assay or Assay5); a missing one is an error naming
    ``needed_by``. A v3 assay used to give ``data`` for any name it did not know
    (#289)."""
    from .assay5 import read_layer

    return read_layer(assay_obj, layer, needed_by, assay)[1]


def _set_layer(assay_obj, layer: str, value, features: Optional[list[str]] = None,
               like: str | None = None) -> None:
    """Store a data matrix in an assay.

    ``like`` names the layer ``value`` was computed from, whose cells and
    features (in its own order) then name the new layer's. Without them a layer
    that already exists keeps its old names, which may be in another order.
    """
    from .assay5 import Assay5

    if isinstance(assay_obj, Assay5):
        cells = None
        if like is not None:
            cells = assay_obj.cells(like)
            features = assay_obj.features(like) if features is None else features
        assay_obj.set_layer_data(layer, value, cell_names=cells, feature_names=features)
    elif layer == "counts":
        assay_obj.counts = value
    elif layer in ("scale_data", "scale.data"):
        assay_obj._set_layer("scale_data", value, features)
    else:
        assay_obj.data = value


# ------------------------------------------------------------------
# PercentageFeatureSet  (mirrors R PercentageFeatureSet())
# ------------------------------------------------------------------

def percentage_feature_set(
    seurat,
    pattern: str | None = None,
    col_name: Optional[str] = None,
    assay: Optional[str] = None,
    layer: str = "counts",
    features: str | list[str] | None = None,
) -> None:
    """Add a metadata column with the % of counts in some genes.

    Mirrors R's PercentageFeatureSet(pbmc, pattern = "^MT-"). The genes are those whose
    name matches ``pattern``, or the ones in ``features``, a list. As in Seurat, a gene of
    the list that the assay does not have is left out with a warning, and with both
    arguments ``pattern`` is ignored, with a warning.
    Modifies seurat.meta_data in-place. A cell with no counts gets NaN, as in Seurat.
    """
    from .assay5 import read_joined

    if pattern is None and features is None:
        raise ValueError("percentage_feature_set needs a pattern or a list of features.")

    assay_obj = _get_assay(seurat, assay)
    mat, feature_names, cell_list = read_joined(
        assay_obj, layer, "percentage_feature_set", assay or seurat.active_assay)

    # Find matching features
    if features is not None:
        if pattern is not None:
            warnings.warn("Both features and pattern were given; pattern is ignored.",
                          UserWarning, stacklevel=2)
        wanted = dict.fromkeys(name_list(features))
        missing = [f for f in wanted if f not in set(feature_names)]
        if missing:
            warnings.warn(
                f"{len(missing)} of the {len(wanted)} features are not in assay "
                f"{assay or seurat.active_assay!r} and are left out: "
                f"{', '.join(missing[:5])}{', ...' if len(missing) > 5 else ''}.",
                UserWarning, stacklevel=2)
        match_mask = np.array([f in wanted for f in feature_names], dtype=bool)
    else:
        rx = re.compile(pattern or "")
        match_mask = np.array([bool(rx.search(f)) for f in feature_names])

    # `mat[match_mask, :]` of a lazy layer is a sparse block, and its `sum` streams, so
    # the store is never whole in memory. Single-precision counts are divided in double.
    total = np.asarray(mat.sum(axis=0), dtype=float).ravel()
    matching = np.asarray(mat[match_mask, :].sum(axis=0), dtype=float).ravel()
    # An empty cell has no percentage: NaN, as in Seurat, so that it fails a filter such
    # as `< 5`. As 0 it passed.
    with np.errstate(invalid="ignore"):
        pct = (matching / total) * 100.0

    if col_name is None:
        col_name = ("percent.mt" if features is None and re.search(r"mt|mito", pattern or "", re.I)
                    else "percent_feature")

    # A cell the layer lacks gets NaN, as Seurat's AddMetaData gives it NA.
    seurat.meta_data[col_name] = (
        pd.Series(pct, index=cell_list).reindex(seurat.cell_names()).values)


# ------------------------------------------------------------------
# NormalizeData  (mirrors R NormalizeData())
# ------------------------------------------------------------------

def _normalized(counts, normalization_method: str, scale_factor: float, margin: int):
    """``counts`` normalized as :func:`normalize_data` normalizes a layer."""
    if normalization_method == "LogNormalize":
        return _log_normalize(counts, scale_factor)
    if normalization_method == "CLR":
        return _clr_normalize(counts, margin=margin)
    if normalization_method == "RC":
        return _rc_normalize(counts, scale_factor)
    raise ValueError(f"Unknown normalization_method: {normalization_method!r}")


def normalize_data(
    seurat,
    normalization_method: str = "LogNormalize",
    scale_factor: float = 10000.0,
    assay: Optional[str] = None,
    margin: int = 1,
) -> None:
    """Log-normalize counts.

    Mirrors R's NormalizeData(pbmc, normalization.method = "LogNormalize",
    scale.factor = 10000). Modifies the assay in-place by adding / updating
    the 'data' layer.

    Split counts (``counts.x``, ``counts.y``) are normalized one part at a time into
    ``data.x`` and ``data.y``, as in Seurat, so ``CLR`` with ``margin=1`` takes each
    feature's mean within a part. An older ``data`` in one piece, or in other parts, is
    replaced: Seurat keeps it, and its later steps go on reading the old values.

    Parameters
    ----------
    normalization_method : 'LogNormalize', 'CLR', or 'RC'
    margin               : for CLR only, and matching Seurat's flag exactly —
                           normalize each feature across cells (1, Seurat's
                           default) or each cell across its features (2).
                           ADT/CITE-seq panels typically use margin=2.
    """
    assay_name = assay or seurat.active_assay
    assay_obj = seurat.assays[assay_name]

    def normalized(counts):
        return _normalized(counts, normalization_method, scale_factor, margin)

    from .assay5 import split_parts

    parts = split_parts(assay_obj, "counts")
    old_parts = split_parts(assay_obj, "data")
    if parts:
        new = [("data" + part[len("counts"):], normalized(assay_obj.layers[part]),
                assay_obj.features(part), assay_obj.cells(part)) for part in parts]
        old = old_parts or [n for n in ("data",) if n in assay_obj.layers]
        assay_obj._replace_layers(old, new, stem="data")
    else:
        normed = normalized(_get_layer(assay_obj, "counts", "normalize_data", assay_name))
        if old_parts:
            assay_obj._replace_layers(
                old_parts, [("data", normed, *layer_names(assay_obj, "counts"))])
        else:
            _set_layer(assay_obj, "data", normed, like="counts")
    log_truecell_command(
        seurat, "NormalizeData", assay=assay or seurat.active_assay,
        params={"normalization_method": normalization_method,
                "scale_factor": scale_factor, "margin": margin},
    )


def _log_normalize_lazy(counts, scale_factor: float, block_size: int = _CELL_BLOCK):
    """Stream LogNormalize over an on-disk layer, one cell-block at a time.

    Mirrors Seurat's ``LogNormalize.IterableMatrix``, which never materialises
    the matrix — ``t(t(data)/colSums(data))`` followed by ``log1p(data * scale)``
    stays a queued BPCells operation throughout.

    The whole transform is **value-only**: dividing a column by its total and
    taking ``log1p`` maps zero to zero, so which entries are non-zero never
    changes. That lets the sparsity pattern be carried straight across and only
    the values recomputed, block by block, so peak memory is one block plus the
    output rather than the dense ``features × cells`` array the generic path
    would build.
    """
    totals = counts.sum(axis=0)
    totals[totals == 0] = 1.0

    nnz = counts.nnz
    out_data = np.empty(nnz, dtype=float)
    out_indices = np.empty(nnz, dtype=np.int64)
    out_indptr = np.zeros(counts.ncol + 1, dtype=np.int64)

    offset = 0
    for start, stop, block in counts.col_blocks(block_size):
        end = offset + block.nnz
        # One scale factor per column, expanded to that column's non-zeros --
        # the same product `counts.dot(diags(scale / totals))` forms, in the
        # same order, so the result is bit-identical to the in-memory path.
        per_column = scale_factor / totals[start:stop]
        per_nonzero = np.repeat(per_column, np.diff(block.indptr))
        out_data[offset:end] = np.log1p(block.data.astype(float) * per_nonzero)
        out_indices[offset:end] = block.indices
        out_indptr[start + 1:stop + 1] = block.indptr[1:] + offset
        offset = end

    return sp.csc_matrix(
        (out_data, out_indices, out_indptr), shape=counts.shape
    )


def _log_normalize(counts, scale_factor: float = 10000.0):
    """Normalize counts per cell to scale_factor, then log1p.

    Mirrors Seurat 6.0.1's ``LogNormalize``, which for a dgCMatrix (v3 and v5
    assays alike) runs its C++ ``LogNorm``: each cell's total added in stored
    order, then ``log1p(x * (scale_factor / total))`` -- the scale factor over
    the total first, then one multiplication per value (checked bit for bit, see
    ``tests/test_log_normalize_vs_seurat.py``). Seurat coerces dense counts to a
    dgCMatrix first, so a dense layer takes the same arithmetic.
    """
    if is_lazy(counts):
        return _log_normalize_lazy(counts, scale_factor)
    if sp.issparse(counts):
        cell_totals = _column_totals_in_order(_canonical_csc(counts))
        cell_totals[cell_totals == 0] = 1.0
        # Column-wise scaling via diagonal matrix
        scaler = sp.diags(scale_factor / cell_totals)
        normed = counts.dot(scaler).tocsc()
        normed = normed.astype(float)
        normed.data = np.log1p(normed.data)
        return normed
    else:
        counts = np.asarray(counts, dtype=float)
        cell_totals = _column_totals_in_order(sp.csc_matrix(counts))
        cell_totals[cell_totals == 0] = 1.0
        return np.log1p(counts * (scale_factor / cell_totals)[np.newaxis, :])


def _clr_normalize(counts, margin: int = 1):
    """Centered log-ratio normalization (for protein / ADT assays).

    Faithfully reproduces Seurat's CLR (``clr_function`` in NormalizeData):

        clr(x) = log1p( x / exp( sum(log1p(x[x > 0])) / length(x) ) )

    i.e. the geometric-mean denominator sums log1p over the *non-zero* entries
    but divides by the full length (zeros included). ``counts`` is
    features × cells; ``margin`` selects the direction, matching the axis R's
    ``CustomNormalize`` passes to ``apply(data, MARGIN = margin, clr_function)``:
      * 1 — normalize each feature across all cells (denominator over a row).
            R's ``apply`` MARGIN=1 is rows. Seurat's default.
      * 2 — normalize each cell across its features (denominator over a column).
            R's ``apply`` MARGIN=2 is columns. Recommended for small ADT panels.
    """
    if margin not in (1, 2):
        raise ValueError(f"margin must be 1 (each feature across cells) or 2 (each cell "
                         f"across its features), got {margin!r}.")
    if sp.issparse(counts):
        counts = counts.toarray().astype(float)
    else:
        counts = np.asarray(counts, dtype=float)

    log1p_pos = np.where(counts > 0, np.log1p(counts), 0.0)
    if margin == 2:
        # per-cell (column): length = number of features
        length = counts.shape[0]
        geo = np.exp(log1p_pos.sum(axis=0, keepdims=True) / length)
    else:
        # per-feature (row): length = number of cells
        length = counts.shape[1]
        geo = np.exp(log1p_pos.sum(axis=1, keepdims=True) / length)
    # geo >= 1 always (log1p >= 0), so the division is always well-defined.
    return np.log1p(counts / geo)


def _column_totals_in_order(csc) -> np.ndarray:
    """Each column's stored values added one after another, top to bottom.

    R's ``Matrix::colSums`` on a dgCMatrix adds a column's values in stored
    order in a double. scipy's ``sum(axis=0)`` and numpy's ``sum`` reduce
    pairwise, which rounds differently once the counts are not whole numbers.
    ``np.bincount`` with weights accumulates in input order.

    Whole-number counts, the usual case, add exactly in any order while every
    partial sum stays below 2**53, so they take scipy's faster sum.
    """
    data = csc.data
    if (np.issubdtype(data.dtype, np.integer) or np.array_equal(data, np.rint(data))) \
            and float(np.abs(data).sum()) < 2.0 ** 53:
        return np.asarray(csc.sum(axis=0), dtype=float).ravel()
    per_column = np.diff(csc.indptr)
    return np.bincount(np.repeat(np.arange(csc.shape[1]), per_column),
                       weights=data, minlength=csc.shape[1])


def _canonical_csc(counts):
    """``counts`` as CSC with sorted row indices and no duplicates, as a
    dgCMatrix always is; copied only when it is not already."""
    csc = counts if counts.format == "csc" else counts.tocsc()
    if not csc.has_canonical_format:
        csc = csc.copy()
        csc.sum_duplicates()
    return csc


def _rc_sparse(counts, scale_factor: float):
    """RelativeCounts on a sparse matrix, returned as float CSC."""
    normed = sp.csc_matrix(counts, dtype=float, copy=True)
    normed.sum_duplicates()
    cell_totals = _column_totals_in_order(normed)
    cell_totals[cell_totals == 0] = 1.0
    per_value = np.repeat(cell_totals, np.diff(normed.indptr))
    normed.data = normed.data / per_value * scale_factor
    return normed


def _rc_normalize(counts, scale_factor: float = 10000.0):
    """Relative counts: counts / total * scale_factor (no log).

    Mirrors Seurat's ``RelativeCounts``, operation for operation:
    ``x@x / rep.int(colSums(x), diff(x@p)) * scale.factor`` -- each cell's total
    added in stored order, each stored value divided by it, then multiplied by
    the scale factor. Scaling by ``scale_factor / total``, or a pairwise total,
    rounds differently in the last bit, which is enough to make or break ties
    and so move rank-test p-values (#237).

    A dense matrix gives a dense result; Seurat converts it to a dgCMatrix
    first, which leaves the values the same. An on-disk layer is streamed a
    block of cells at a time (Seurat refuses RC on a BPCells matrix) and gives a
    CSC matrix, as ``_log_normalize_lazy`` does.
    """
    if is_lazy(counts):
        blocks = [_rc_sparse(block, scale_factor)
                  for _, _, block in counts.col_blocks(_CELL_BLOCK)]
        if not blocks:
            return sp.csc_matrix(counts.shape, dtype=float)
        return sp.hstack(blocks, format="csc")
    if sp.issparse(counts):
        return _rc_sparse(counts, scale_factor)
    counts = np.asarray(counts, dtype=float)
    cell_totals = _column_totals_in_order(sp.csc_matrix(counts))
    cell_totals[cell_totals == 0] = 1.0
    return counts / cell_totals[np.newaxis, :] * scale_factor


# ------------------------------------------------------------------
# FindVariableFeatures  (mirrors R FindVariableFeatures())
# ------------------------------------------------------------------

def find_variable_features(
    seurat,
    selection_method: str = "vst",
    nfeatures: int = 2000,
    assay: Optional[str] = None,
    layer: Optional[str] = None,
    mean_cutoff: tuple = (0.1, 8),
    dispersion_cutoff: tuple = (1, float("inf")),
    num_bin: int = 20,
    binning_method: str = "equal_width",
    loess_span: float = 0.3,
    clip_max: float | None = None,
) -> None:
    """Select highly variable features.

    Mirrors R's FindVariableFeatures(pbmc, selection.method = "vst",
    nfeatures = 2000). Modifies the assay in-place by setting
    var_features (Assay) or highly_variable in meta_data (Assay5).

    The per-feature statistics land in ``assay.meta_data`` (``meta_features`` on a
    v3 ``Assay``) under the names `HVFInfo()` uses, so a column reads the same in
    either language:

    * ``selection_method="vst"`` — ``mean``, ``variance``,
      ``variance.expected``, ``variance.standardized``
    * ``"mvp"`` / ``"mean.var.plot"`` / ``"dispersion"`` / ``"disp"`` —
      ``mvp.mean``, ``mvp.dispersion``, ``mvp.dispersion.scaled``

    plus ``highly_variable``, a boolean flag that has no Seurat counterpart of
    its own (`HVFInfo(status = TRUE)` spells it ``variable``); it is the
    fallback `Assay5.variable_features` reads when the ordered list is empty.

    The two dispersion spellings are **not** synonyms, however much they share.
    Seurat routes them to different selectors — `MVP` for ``"mvp"`` /
    ``"mean.var.plot"``, `DISP` for ``"dispersion"`` / ``"disp"`` — and only
    the second honours ``nfeatures``. ``mean_cutoff`` and ``dispersion_cutoff``
    apply to the first, and to nothing else; they were accepted and discarded
    before, so ``mean.var.plot`` returned a top-``nfeatures`` list under a name
    that promises a cutoff.

    ``loess_span`` and ``clip_max`` are for ``"vst"``: the share of the genes each local
    fit of the mean-variance curve uses, and the largest standardized count, the square
    root of the number of cells if ``None`` (Seurat's ``"auto"``). They do what Seurat does
    on a v3 assay. On a v5 assay, the default one, Seurat 6.0.1 ignores both without saying so.

    A split layer (``counts.x``, ``counts.y``) has its features picked part by part
    and put together as Seurat's ``VariableFeatures`` does: the genes in every part,
    those variable in the most parts first, then by their median rank. ``"mvp"`` then
    honours ``nfeatures`` too, for each part's list and for the result. The statistics
    stored are the first part's, the ones ``HVFInfo()`` returns.
    """
    assay_name = assay or seurat.active_assay
    assay_obj = seurat.assays[assay_name]

    from .assay5 import Assay5, missing_layer_message, split_parts

    wanted = layer or ("counts" if selection_method == "vst" else "data")
    parts = split_parts(assay_obj, wanted)
    data: Any = None
    if parts:
        pass
    elif layer is not None:
        data = _get_layer(assay_obj, layer, "find_variable_features", assay_name)
    else:
        from ._sparse import is_matrix_empty
        # Seurat fits the vst mean-variance LOESS on RAW COUNTS, regardless of
        # whether NormalizeData() has run; dispersion and mean.var.plot read the
        # log-normalized data. On a v5 assay a missing layer stops rather than
        # falling back to the other one: vst on `data` picks different genes
        # (700 of 2,000 in common on PBMC 3k), and Seurat warns and selects
        # none there. On a v3 assay Seurat's vst warns and uses `data`, so
        # that one fallback stays, with Seurat's warning.
        if isinstance(assay_obj, Assay5):
            data = assay_obj.layers.get(wanted)
            present = list(assay_obj.layers)
        else:
            data = getattr(assay_obj, wanted)
            data = None if is_matrix_empty(data) else data
            present = [n for n in ("counts", "data") if not is_matrix_empty(getattr(assay_obj, n))]
            if data is None and wanted == "counts" and "data" in present:
                warnings.warn("selection.method set to 'vst' but count slot is empty; "
                              "will use data slot instead", UserWarning, stacklevel=2)
                data = assay_obj.data
            elif data is None and "counts" in present:
                data = assay_obj.counts  # CreateAssayObject starts `data` as a copy
        if data is None:
            msg = missing_layer_message(
                wanted, present,
                f"find_variable_features(selection_method={selection_method!r})", assay_name)
            if isinstance(assay_obj, Assay5):
                msg += " Seurat selects no features here."
            raise ValueError(msg)

    # `stats` becomes the per-feature columns written to meta_data below. The
    # keys are Seurat's, taken from `HVFInfo()` rather than from the raw slot:
    # SeuratObject stores these prefixed by method and layer
    # (`vf_vst_counts_mean`), and strips the prefix on the way out. `HVFInfo()`
    # is the name a Seurat user actually types, so it is the one to match.
    def select(data):
        if selection_method == "vst":
            indices, means, variances, expected_var, var_std = _vst_hvg(
                data, nfeatures, loess_span, clip_max)
            stats = {
                "mean": means,
                "variance": variances,
                "variance.expected": expected_var,
                "variance.standardized": var_std,
            }
        elif selection_method in ("dispersion", "disp", "mvp", "mean.var.plot"):
            indices, means, dispersion, dispersion_scaled = _dispersion_hvg(
                data, nfeatures, mean_cutoff, dispersion_cutoff,
                num_bin=num_bin, binning_method=binning_method,
                select="disp" if selection_method in ("dispersion", "disp") else "mvp",
            )
            # A different method produces different quantities, and Seurat names
            # them so: `HVFInfo(method = "mvp")` returns mvp.mean / mvp.dispersion /
            # mvp.dispersion.scaled, never `variance.standardized`. Writing scaled
            # dispersions into a column called `variance.standardized` — which is
            # what sharing one set of column names across both methods amounts to —
            # is a mislabelling that no downstream reader can detect.
            stats = {
                "mvp.mean": means,
                "mvp.dispersion": dispersion,
                "mvp.dispersion.scaled": dispersion_scaled,
            }
        else:
            raise ValueError(f"Unknown selection_method: {selection_method!r}")
        return indices, stats

    if parts:
        lists: list[list[str]] = []
        stats: dict[str, Any] = {}
        for part in parts:
            names = assay_obj.features(part)
            indices, found = select(assay_obj.layers[part])
            lists.append([names[i] for i in indices])
            if not stats:
                stats, feature_names = found, names
        hvg_names = _variable_in_parts(
            lists, [set(assay_obj.features(part)) for part in parts], nfeatures)
    else:
        hvg_indices, stats = select(data)
        feature_names = layer_names(assay_obj, wanted)[0]
        hvg_names = [feature_names[i] for i in hvg_indices]

    # Store results in the assay's feature table
    table = assay_obj.meta_data if isinstance(assay_obj, Assay5) else assay_obj.meta_features
    hvf_df = pd.DataFrame(
        {**stats, "highly_variable": np.zeros(len(feature_names), dtype=bool)},
        index=feature_names,
    )
    hvf_df.loc[hvg_names, "highly_variable"] = True
    # The table's rows are the assay's features. One the layer lacks has no
    # statistics and is not variable.
    if feature_names != assay_obj.features():
        hvf_df = hvf_df.reindex(assay_obj.features())
        hvf_df["highly_variable"] = hvf_df["highly_variable"].eq(True)
    # Retire the other method's columns. SeuratObject can keep both — it
    # namespaces them by method and layer (`vf_vst_counts_mean`) and
    # `HVFInfo(method = )` picks — but truecell's table *is* the
    # user-facing one, with one flat name per statistic. Leaving the
    # previous method's columns in place next to a `variable_features` list
    # they no longer describe is how `variable_feature_plot` came to draw
    # standardized variances over an mvp selection.
    drop_columns(table, _HVF_COLUMNS - set(hvf_df.columns))
    for col in hvf_df.columns:
        table[col] = hvf_df[col]
    assay_obj.variable_features = hvg_names
    if parts:
        assay_obj._part_variable = dict(zip(parts, lists))
    log_truecell_command(
        seurat, "FindVariableFeatures", assay=assay or seurat.active_assay,
        params={"selection_method": selection_method, "nfeatures": nfeatures,
                "loess_span": loess_span, "clip_max": clip_max},
    )


def _variable_in_parts(lists: list[list[str]], present: list[set], nfeatures: int) -> list[str]:
    """The variable features of a split layer, as Seurat's ``VariableFeatures``: of each
    part's first ``nfeatures``, the genes in every part, those in the most ``lists``
    first, then by the median of their ranks, then by name (code points).
    """
    ranks: dict[str, list[int]] = {}
    for variable in lists:
        for rank, feature in enumerate(variable[:nfeatures], start=1):
            ranks.setdefault(feature, []).append(rank)
    common = [f for f in ranks if all(f in names for names in present)]
    return sorted(common, key=lambda f: (-len(ranks[f]), np.median(ranks[f]), f))[:nfeatures]


def _consensus_features(lists: list[list[str]], present: list[set], nfeatures: int) -> list[str]:
    """One ranking out of several: the genes in the most ``lists`` first, then by the
    median of their ranks, then by name (code points), among those in every ``present``.

    Seurat's ``SelectIntegrationFeatures``. The genes above the count of the last one
    taken are ordered by median rank alone, whatever their counts.
    """
    counts: dict[str, int] = {}
    for variable in lists:
        for feature in variable:
            counts[feature] = counts.get(feature, 0) + 1
    # sort(table(var.features), decreasing = TRUE). table() puts names in collation
    # order, and R's sort by count is stable, so a count keeps that order.
    ranked = sorted(sorted(counts), key=lambda f: -counts[f])
    ranked = [f for f in ranked if all(f in names for names in present)]
    if not ranked:
        return []
    tie_val = counts[ranked[min(nfeatures, len(ranked)) - 1]]

    positions = []
    for variable in lists:
        position: dict[str, int] = {}
        for rank, feature in enumerate(variable, start=1):
            position.setdefault(feature, rank)
        positions.append(position)

    def median_rank(feature: str) -> float:
        return float(np.median([p[feature] for p in positions if feature in p]))

    above = sorted((f for f in ranked if counts[f] > tie_val), key=median_rank)
    tied = sorted((f for f in ranked if counts[f] == tie_val), key=median_rank)
    return above + tied[: nfeatures - len(above)]


def _vst_hvg(
    data,
    nfeatures: int = 2000,
    loess_span: float = 0.3,
    clip_max: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Variance-stabilizing transformation HVG selection (Seurat's 'vst').

    Returns ``(top_idx, mean, variance, variance.expected, variance.standardized)``
    — the four per-gene quantities `HVFInfo(method = "vst")` reports, in its
    order. The expected variance is the LOESS fit that step 2 computes anyway;
    it is what tells a reader whether a gene's standardized variance is high
    because the gene is variable or because the fit was poor there, which is the
    whole point of plotting it against the observed variance.

    Faithfully reproduces Seurat's algorithm on the raw counts:
      1. Per-gene mean and *sample* (N-1) variance of the counts.
      2. Fit a degree-2 LOESS of log10(variance) ~ log10(mean) to get the
         expected variance for each gene given its mean.
      3. Standardize each value with z = (x - mean) / expected_sd, clipping z
         to a maximum of ``clip_max`` (Seurat default sqrt(n_cells)). This clip
         is what stops a single high-count outlier cell from dominating, and is
         essential for counts-based VST to recover biologically variable genes.
      4. variance.standardized = sum(z_clipped^2) / (n_cells - 1).
      5. Rank genes by variance.standardized (descending).
    """
    n_genes, n_cells = data.shape
    if clip_max is None:
        clip_max = np.sqrt(n_cells)

    blockwise = is_lazy(data) or sp.issparse(data)
    if blockwise:
        # Seurat's VST.IterableMatrix gets these from BPCells::matrix_stats, a
        # streaming row reduction. Every non-zero carries its gene index in
        # `indices`, so both moments accumulate per gene across cell-blocks
        # without the matrix ever being whole in memory.
        #
        # Sparse layers take this path too, deliberately. `variance.standardized`
        # has exact ties, and which of two tied genes is selected is decided by
        # a tie-break -- so two code paths agreeing only to 1e-14 would rank
        # them differently, and an on-disk layer would silently return a
        # different feature set (and, through PCA, a different clustering) from
        # the in-memory one. One implementation cannot disagree with itself.
        row_sum = np.zeros(n_genes)
        for block in _cell_blocks(data, _CELL_BLOCK):
            row_sum += np.bincount(block.indices, weights=block.data.astype(float),
                                   minlength=n_genes)
        means = row_sum / n_cells

        # Two passes, as Seurat's SparseRowMeanVarLegacy does: the squared
        # deviations of the non-zeros, then (ncells - nnz) * mean^2 for the
        # zeros it never visits. The one-pass E[x^2] - E[x]^2 it replaced
        # cancelled to 1.6e-11 on pbmc3k; this agrees with R to 3e-16.
        dev_sq = np.zeros(n_genes)
        nnz = np.zeros(n_genes, dtype=np.int64)
        for block in _cell_blocks(data, _CELL_BLOCK):
            rows = block.indices
            nnz += np.bincount(rows, minlength=n_genes)
            dev = block.data.astype(float) - means[rows]
            dev_sq += np.bincount(rows, weights=dev * dev, minlength=n_genes)
        variances = (dev_sq + (n_cells - nnz) * means ** 2) / (n_cells - 1)
    else:
        d = np.asarray(data, dtype=float)
        means = d.mean(axis=1)
        # Sample variance (denominator N-1), two-pass like the sparse path.
        variances = ((d - means[:, None]) ** 2).sum(axis=1) / (n_cells - 1)

    valid = variances > 0
    valid_idx = np.where(valid)[0]
    lm_valid = np.log10(means[valid_idx])
    lv_valid = np.log10(variances[valid_idx])

    # Seurat calls loess(log10(variance) ~ log10(mean), span = loess.span),
    # whose default surface interpolates over a kd-tree rather than fitting at
    # every point; `_loess_interpolate` reproduces that surface exactly.
    fitted_valid = _loess_interpolate(lm_valid, lv_valid, span=loess_span)

    expected_var = np.zeros(n_genes)
    expected_var[valid_idx] = 10.0 ** fitted_valid
    expected_sd = np.sqrt(expected_var)

    var_standardized = np.zeros(n_genes)
    if blockwise:
        # Accumulated per gene across cell-blocks rather than read off one
        # gene's contiguous row, for the same reason as the moments above.
        # Genes with no fitted SD are masked out at the end, matching the
        # `continue` in the dense loop.
        scorable = np.zeros(n_genes, dtype=bool)
        scorable[valid_idx] = expected_sd[valid_idx] > 0
        sd_safe = np.where(scorable, expected_sd, 1.0)

        clipped_sq = np.zeros(n_genes)
        nnz_per_gene = np.zeros(n_genes, dtype=np.int64)
        for block in _cell_blocks(data, _CELL_BLOCK):
            rows = block.indices
            nnz_per_gene += np.bincount(rows, minlength=n_genes)
            z = (block.data.astype(float) - means[rows]) / sd_safe[rows]
            np.minimum(z, clip_max, out=z)
            clipped_sq += np.bincount(rows, weights=z * z, minlength=n_genes)

        # Zero entries standardize to -mu/sd (negative → never clipped).
        zero_term = (n_cells - nnz_per_gene) * (means / sd_safe) ** 2
        var_standardized = np.where(
            scorable, (zero_term + clipped_sq) / (n_cells - 1), 0.0
        )
    else:
        for g in valid_idx:
            sd = expected_sd[g]
            if sd <= 0:
                continue
            z = (d[g, :] - means[g]) / sd
            np.minimum(z, clip_max, out=z)
            var_standardized[g] = np.dot(z, z) / (n_cells - 1)

    # `argsort(-v, stable)` rather than `argsort(v)[::-1]`: R's
    # `head(order(x, decreasing = TRUE), n)` breaks ties by ascending original
    # index, and reversing an ascending sort breaks them descending. Ties are
    # common enough here to straddle the cutoff and decide which genes are
    # selected at all.
    top_idx = np.argsort(-var_standardized, kind="stable")[:nfeatures]

    return top_idx, means, variances, expected_var, var_standardized


def _loess_interpolate(
    x: np.ndarray, y: np.ndarray, span: float = 0.3, cell: float = 0.2,
) -> np.ndarray:
    """Fitted values of R's ``loess(y ~ x, span = span, degree = 2)``, 1-D.

    R does not fit a local regression at every observation. Its default
    ``surface = "interpolate"`` (``lowesb`` then ``lowese`` in
    ``src/library/stats/src/loessf.f``) does three things, each reproduced here:

    1. **kd-tree** (``ehg126``, ``ehg124``). The bounding box is ``range(x)``
       widened by 0.5 % each side. A cell holding more than
       ``fc = floor(n * span * cell)`` points is split at the median of its
       sorted x; when the median sits inside a tied run the cut moves to the
       nearest gap between distinct values, searching at offsets
       0, +1, -1, +2, ... A cell whose cut would fall on one of its own
       boundaries stays a leaf. In one dimension the leaves are the intervals
       between consecutive vertices, so only the vertex set is needed.
    2. **Vertex fits** (``ehg139`` → ``ehg127``). At every vertex ``q`` a
       weighted quadratic is fitted to the ``nf = floor(n * span + 1e-5)``
       nearest observations with tricube weights on
       ``sqrt(dist² / rho)``, ``rho`` the ``nf``-th smallest squared distance.
       The least-squares problem is solved R's way: columns equilibrated, a QR
       factorisation, then an SVD of R with singular values at or below
       ``100 * eps * sigma_1`` dropped. Both the value and the slope at ``q``
       are kept.
    3. **Cubic Hermite interpolation** (``ehg128``) between the two vertices
       bounding each observation's leaf, from the vertex values and slopes.

    A direct fit at every observation, which truecell used before, agrees at
    the vertices and nowhere else: it differed from R by up to 2.5e-2 on
    pbmc3k's ``variance.expected``. This port agrees to 9.4e-14 there, and R
    itself is 5.1e-14 from a 50-digit evaluation of the same surface.
    Weights are all 1 here, as in Seurat's call, and ``family = "gaussian"``
    means no robustness iterations.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    nf = min(n, int(np.floor(n * span + 1e-5)))
    if nf <= 0:
        raise ValueError("span is too small")
    if nf - 1 < 3:
        # loessf.f warning 104: the local quadratic has three coefficients.
        raise ValueError(f"loess needs more than 3 points in a neighbourhood; got {nf}")

    # Work on the data sorted by (x, y), so that the rows of every local fit
    # arrive in an order that does not depend on how the caller supplied them.
    # Without it the least-squares sums accumulate in a caller-dependent order
    # and permuting the rows moves the fit in its last bits.
    order = np.lexsort((y, x))
    fitted = np.empty(n)
    fitted[order] = _loess_interpolate_sorted(x[order], y[order], span, cell, nf)
    return fitted


def _loess_kd_vertices(xs: np.ndarray, span: float, cell: float) -> np.ndarray:
    """Sorted vertices of R's loess kd-tree over sorted 1-D ``xs``.

    ``ehg126`` (bounding box) and ``ehg124`` (cell splitting) from
    ``loessf.f``; see `_loess_interpolate`. In one dimension the leaves are
    exactly the intervals between consecutive vertices.
    """
    n = len(xs)
    alpha, beta = xs[0], xs[-1]
    mu = 0.005 * max(beta - alpha, 1e-10 * max(abs(alpha), abs(beta)) + 1e-30)
    lo_bound, hi_bound = alpha - mu, beta + mu

    fc = int(np.floor(n * (span * cell)))   # ifloor(iv(3) * wv(2)), wv(2) = span*cell
    cap = max(200, n)                        # ncmax = nvmax
    vertices = [lo_bound, hi_bound]
    cells = [(1, n, lo_bound, hi_bound)]     # Fortran's 1-based positions in xs
    p = 0
    while p < len(cells):
        l, u, vlo, vhi = cells[p]
        p += 1
        # `diam <= fd` never holds: fd = 0 and every cell has positive width.
        if u - l + 1 <= fc:
            continue
        # R's tree stops growing when it would outrun its preallocated cells
        # (ncmax) or vertices (nvmax), with a "k-d tree limited by memory"
        # warning. Only a tiny `cell` gets here.
        if cap < len(cells) + 2 or cap < len(vertices) + 1:
            continue
        m0 = (l + u) // 2
        m, offset = m0, 0
        # All ties go with the high son: walk out from the median, at offsets
        # 0, +1, -1, +2, -2, ..., to the nearest gap between distinct values.
        # With no gap inside the cell the cut stays at the median.
        while l <= m0 + offset < u:
            j = m0 + offset
            if xs[j - 1] == xs[j]:          # positions j and j+1, 1-based
                offset = -offset
                if offset >= 0:
                    offset += 1
            else:
                m = j
                break
        split = xs[m - 1]
        if split == vlo or split == vhi:
            continue
        cells.append((l, m, vlo, split))
        cells.append((m + 1, u, split, vhi))
        vertices.append(split)
    return np.sort(np.asarray(vertices))


def _loess_interpolate_sorted(
    x: np.ndarray, y: np.ndarray, span: float, cell: float, nf: int,
) -> np.ndarray:
    """`_loess_interpolate` on data already sorted by ``(x, y)``."""
    vert = _loess_kd_vertices(x, span, cell)

    # --- 2. value and slope at each vertex (ehg127) -----------------------
    tol_factor = 100.0 * np.finfo(float).eps   # d1mach(4) = 2^-52
    vval = np.empty((len(vert), 2))
    for i, q in enumerate(vert):
        dist = (x - q) ** 2
        near = np.argpartition(dist, nf - 1)[:nf]
        rho = dist[near].max() * max(1.0, span)
        if not rho > 0:
            # More than nf observations sit on this vertex. R warns ("zero-width
            # neighborhood. make span bigger") and carries on with 0/0 weights,
            # so the vertex, and every point in the two cells it bounds, is NaN.
            warnings.warn(
                f"loess: zero-width neighbourhood at {q:g}; make span bigger",
                RuntimeWarning, stacklevel=3,
            )
            vval[i] = np.nan
            continue
        dn = dist[near]
        w = np.sqrt(dn / rho)
        w = np.sqrt((1.0 - w ** 3) ** 3)
        dx = x[near] - q
        b = np.column_stack([w, w * dx, w * dx ** 2])
        eta = w * y[near]
        colnor = np.sqrt((b ** 2).sum(axis=0))
        colnor[colnor <= 0] = 1.0
        b = b / colnor
        qmat, rmat = np.linalg.qr(b)
        qte = qmat.T @ eta
        uu, sigma, vt = np.linalg.svd(rmat)
        tol = sigma[0] * tol_factor
        keep = sigma > tol
        gamma = np.zeros(3)
        gamma[keep] = (uu.T @ qte)[keep] / sigma[keep]
        coef = (vt.T @ gamma) / colnor
        vval[i] = coef[0], coef[1]

    # --- 3. cubic Hermite between the bounding vertices (ehg128) ----------
    # ehg138 sends z <= xi to the lower son, so a point on a vertex is
    # evaluated in the cell to its left (at h = 1, which is the vertex value).
    right = np.searchsorted(vert, x, side="left")
    right = np.clip(right, 1, len(vert) - 1)
    left = right - 1
    v0, v1 = vert[left], vert[right]
    width = v1 - v0
    h = (x - v0) / width
    phi0 = (1 - h) ** 2 * (1 + 2 * h)
    phi1 = h ** 2 * (3 - 2 * h)
    psi0 = h * (1 - h) ** 2
    psi1 = h ** 2 * (h - 1)
    return (phi0 * vval[left, 0] + phi1 * vval[right, 0]
            + (psi0 * vval[left, 1] + psi1 * vval[right, 1]) * width)


def _expm1_row_moments(data) -> tuple[np.ndarray, np.ndarray]:
    """Per-gene ``mean(expm1(x))`` and ``var(expm1(x), ddof=1)``.

    `FastExpMean` and `FastLogVMR` both undo the log before they measure
    anything: they accumulate ``expm1(x)`` over the row, and `FastLogVMR` takes
    a second pass to sum ``(expm1(x) - rm)^2``, adding ``(ncells - nnz) * rm^2``
    for the zeros it never visits. That is a genuine two-pass sample variance,
    as vst's is, not the ``E[x^2] - E[x]^2`` shortcut — ``expm1`` of
    log-normalized data reaches into the thousands, and the shortcut cancels
    five significant figures there.

    Streamed in cell blocks so an on-disk layer works, matching `_vst_hvg`. The
    accumulation order — genes outer, cells ascending within a gene — is the
    order Seurat's transposed Eigen iterator uses.
    """
    n_genes, n_cells = data.shape

    if is_lazy(data) or sp.issparse(data):
        row_sum = np.zeros(n_genes)
        for block in _cell_blocks(data, _CELL_BLOCK):
            row_sum += np.bincount(
                block.indices, weights=np.expm1(block.data.astype(float)),
                minlength=n_genes,
            )
        rm = row_sum / n_cells

        sq = np.zeros(n_genes)
        nnz = np.zeros(n_genes, dtype=np.int64)
        for block in _cell_blocks(data, _CELL_BLOCK):
            rows = block.indices
            nnz += np.bincount(rows, minlength=n_genes)
            dev = np.expm1(block.data.astype(float)) - rm[rows]
            sq += np.bincount(rows, weights=dev * dev, minlength=n_genes)
        # The zeros Seurat's iterator skips: expm1(0) is 0, so each contributes
        # rm^2 to the sum of squared deviations.
        variances = (sq + (n_cells - nnz) * rm ** 2) / (n_cells - 1)
    else:
        e = np.expm1(np.asarray(data, dtype=float))
        rm = e.mean(axis=1)
        variances = ((e - rm[:, None]) ** 2).sum(axis=1) / (n_cells - 1)

    return rm, variances


def _dispersion_bins(
    means: np.ndarray, num_bin: int, binning_method: str,
) -> np.ndarray:
    """Bin index per gene, or -1 for genes outside every bin.

    Reproduces R's ``cut(x, breaks = num.bin, include.lowest = TRUE)``, which is
    *not* what truecell did: it binned by percentile of ``log(mean)``, i.e. equal
    *frequency* on a different quantity. Equal-width bins over the mean's range
    are far from equally populated — the tail bins hold a handful of genes each,
    and a bin of one has an undefined standard deviation — and that is precisely
    what makes the scaled dispersion of a rare high-expression gene large.
    Equal-frequency binning flattens that out and quietly changes the ranking.
    """
    if binning_method == "equal_width":
        lo, hi = float(means.min()), float(means.max())
        dx = hi - lo
        if dx == 0:
            dx = abs(lo) if lo != 0 else 1.0
            breaks = np.linspace(lo - dx / 1000, hi + dx / 1000, num_bin + 1)
        else:
            # R builds the interior points as `from + i * by` and only then
            # widens the two ends by dx/1000, which is how a gene at the exact
            # minimum stays inside bin 1. Transcribed rather than relied on:
            # `searchsorted(..., side="left")` already lands `hi` in the last
            # bin and the `include.lowest` line below already rescues `lo`, so
            # dropping the widening changes nothing here. It is kept because
            # the breaks are also what the range check at the end compares
            # against, and matching R's array is cheaper than reasoning about
            # when the two definitions could come apart.
            breaks = np.asarray(
                lo + np.arange(num_bin + 1) * (dx / num_bin), dtype=float
            )
            breaks[0] = lo - dx / 1000
            breaks[-1] = hi + dx / 1000
    elif binning_method == "equal_frequency":
        positive = means[means > 0]
        breaks = np.quantile(positive, np.linspace(0.0, 1.0, num_bin))
    else:
        raise ValueError(f"Unknown binning_method: {binning_method!r}")

    # `right = TRUE`: bin i is (breaks[i], breaks[i+1]]. `include.lowest` pulls
    # a value sitting exactly on the first break into bin 1 rather than out of
    # range -- which only bites on equal_frequency, where the first break *is*
    # the smallest positive mean.
    idx = np.searchsorted(breaks, means, side="left") - 1
    idx[means == breaks[0]] = 0
    idx[(means < breaks[0]) | (means > breaks[-1])] = -1
    return idx


def _dispersion_hvg(
    data,
    nfeatures: int = 2000,
    mean_cutoff: tuple = (0.1, 8),
    dispersion_cutoff: tuple = (1, float("inf")),
    num_bin: int = 20,
    binning_method: str = "equal_width",
    select: str = "mvp",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean-variance-plot (dispersion) based HVG selection — Seurat's `MVP`/`DISP`.

    Returns ``(top_idx, mean, dispersion, dispersion.scaled)`` — the three
    quantities `HVFInfo(method = "mvp")` reports, in its order. The raw variance
    is an intermediate here and is deliberately not returned: it has no column
    in Seurat's mvp output.

    Verbatim from `CalcDispersion`, whose two statistics are computed on
    ``expm1`` of the log-normalized layer:

        mvp.mean       = log1p(mean(expm1(x)))
        mvp.dispersion = log(var(expm1(x)) / mean(expm1(x)))

    Both were previously computed on the log values directly, with an ``eps``
    added inside each log — a variance-to-mean ratio of a different quantity,
    on a different scale, under the same name. `NA` becomes 0 in both, as
    Seurat does; ``-Inf`` (a gene with zero variance but non-zero mean) is not
    `NA` in R and is left alone.

    ``select`` picks which of Seurat's two selectors runs on the result. They
    are different functions and return different numbers of features:

    * ``"mvp"`` (`mean.var.plot`) keeps *every* gene inside both cutoffs and
      ignores ``nfeatures`` — on PBMC 3k that is 1,006 genes, not 2,000.
    * ``"disp"`` (`dispersion`) takes the top ``nfeatures`` by raw dispersion
      and ignores the cutoffs.

    Both rank by ``mvp.dispersion``, not by the scaled value. Ranking by the
    scaled dispersion — which is what truecell did for both — reorders the whole
    list, because scaling is per bin and each bin has its own centre and spread.
    """
    n_cells = data.shape[1]
    if n_cells < 2:
        raise ValueError("Dispersion needs at least 2 cells to have a variance.")

    rm, variances = _expm1_row_moments(data)

    with np.errstate(divide="ignore", invalid="ignore"):
        means = np.log1p(rm)
        dispersion = np.log(variances / rm)
    # `feature.dispersion[is.na(...)] <- 0` — and `is.na` in R is false for
    # ±Inf, so only the 0/0 genes are zeroed, not the zero-variance ones.
    dispersion[np.isnan(dispersion)] = 0.0
    means[np.isnan(means)] = 0.0

    bin_idx = _dispersion_bins(means, num_bin, binning_method)

    # NaN where the bin holds one gene or none: R's `sd` of a single value is
    # NA, and `tapply` gives NA for an empty bin. Seurat propagates both into
    # `mvp.dispersion.scaled` and never cleans them up; a gene with a NaN here
    # simply fails the `>` in the cutoff below and is not selected. Filling
    # them with 0 instead — which is what a `if mask.sum() > 1` guard amounts
    # to — hands those genes a middle-of-the-bin score they never earned.
    dispersion_scaled = np.full(len(means), np.nan)
    # A bin whose genes all share one dispersion has sd 0, and 0/0 is the NaN
    # R produces there without complaint -- undetected genes land in such a bin
    # routinely, so this is an ordinary outcome and not worth a warning.
    with np.errstate(divide="ignore", invalid="ignore"):
        for b in np.unique(bin_idx[bin_idx >= 0]):
            mask = bin_idx == b
            d = dispersion[mask]
            if d.size < 2:
                continue
            dispersion_scaled[mask] = (d - d.mean()) / d.std(ddof=1)

    # Descending by raw dispersion, stable, so ties keep assay order as R's
    # radix `order()` does. -Inf and NaN negate to +Inf/NaN and sort last,
    # which is also where R's `decreasing = TRUE` puts them.
    order = np.argsort(-dispersion, kind="stable")

    if select == "disp":
        top_idx = order[:min(nfeatures, len(order))]
    else:
        keep = (
            (means > mean_cutoff[0]) & (means < mean_cutoff[1])
            & (dispersion_scaled > dispersion_cutoff[0])
            & (dispersion_scaled < dispersion_cutoff[1])
        )
        # NaN fails every comparison above, matching R's `which()` dropping NA.
        top_idx = order[keep[order]]

    return top_idx, means, dispersion, dispersion_scaled


# ------------------------------------------------------------------
# ScaleData  (mirrors R ScaleData())
# ------------------------------------------------------------------

def scale_data(
    seurat,
    features: str | list[str] | None = None,
    vars_to_regress: str | list[str] | None = None,
    assay: Optional[str] = None,
    do_scale: bool = True,
    do_center: bool = True,
    scale_max: float = 10.0,
    layer: str = "data",
    split_by: str | None = None,
    model_use: str = "linear",
) -> None:
    """Scale and optionally center expression data.

    Mirrors R's ScaleData(). Stores result in the 'scale.data' layer
    (Assay5) or scale_data slot (Assay v3).

    Parameters
    ----------
    features      : genes to scale, one or a list (defaults to variable features).
                    The rows of ``scale.data`` are in the assay's gene order
                    whatever order these are in, as in Seurat. Genes the assay
                    lacks are left out with a warning; if it has none of them,
                    ``ValueError``, as Seurat stops
    vars_to_regress : metadata columns to regress out before scaling, by least
                    squares as Seurat's ``lm(GENE ~ vars)``: numbers as numbers,
                    text and categorical columns as one indicator per level,
                    dates as seconds; one of the genes being scaled may be
                    named too. A missing or infinite value, or a text column
                    with one value, raises, as it stops Seurat; a name that is
                    neither a meta data column nor a gene being scaled is
                    skipped with a warning (all of them: raises)
    do_scale      : divide each gene by its sample SD (ddof=1) or, with
                    ``do_center=False``, by its root mean square
                    ``sqrt(sum(x^2) / (n - 1))``, as ScaleData and R's
                    ``scale()`` do
    do_center     : subtract each gene's mean
    scale_max     : clip scaled values from above at this value. Seurat
                    clips the upper tail only — a gene detected in nearly
                    every cell keeps z-scores below ``-scale_max`` for the
                    cells that miss it (R 6.0.1: min -31.6, max 10.0)
    split_by      : a metadata column; the cells of each of its values are regressed
                    and scaled by themselves (Seurat's ``split.by``). Every cell keeps
                    its own values, whatever order the groups come in; with
                    ``vars_to_regress`` Seurat 6.0.1 gives them to other cells unless
                    each group's cells stand together in the object, in the groups'
                    sorted order. As in Seurat, a cell with no value in the column is
                    0 for every gene (with a warning), and so is a cell alone in its
                    group when ``do_scale`` is on
    model_use     : the model of ``vars_to_regress``: ``"linear"``, or ``"poisson"`` or
                    ``"negbinom"``, which fit the raw counts, whatever ``layer`` says.
                    What is scaled is then ``log1p(r - min(r))`` of each gene's Pearson
                    residuals ``r``, as in Seurat. A gene is fitted at a time, so expect
                    minutes for thousands of genes in many cells. A gene with one count
                    in all cells, such as 0, is 0; Seurat scales up its rounding errors
    """
    if model_use not in ("linear", "poisson", "negbinom"):
        raise ValueError(f"model_use {model_use!r} is not a model; use 'linear', 'poisson' "
                         "or 'negbinom'.")
    if split_by is not None and split_by not in seurat.meta_data.columns:
        raise KeyError(f"split_by {split_by!r} not found in meta_data "
                       f"(columns: {list(seurat.meta_data.columns)}).")
    if model_use != "linear":
        layer = "counts"
        if not vars_to_regress:
            warnings.warn(
                f"model_use={model_use!r} without vars_to_regress fits nothing, but scales the "
                "raw counts instead of the normalized data, as Seurat does.",
                UserWarning, stacklevel=2)
    assay_name = assay or seurat.active_assay
    assay_obj = seurat.assays[assay_name]

    from .assay5 import Assay5, read_joined

    if isinstance(assay_obj, Assay5):
        all_features = assay_obj._all_feature_names
    else:
        all_features = assay_obj._feature_names

    # Select features to scale
    if features is None:
        if isinstance(assay_obj, Assay5):
            features = assay_obj.variable_features or all_features
        else:
            features = assay_obj.var_features or all_features

    # Each gene once, in the assay's order whatever order they are asked for in,
    # as ScaleData's rows are. A PCA takes them in the order of *its* features.
    features = name_list(features)                 # one gene may be given as a string
    wanted = set(features)
    rows = [f for f in assay_obj.features() if f in wanted]
    missing = [str(f) for f in wanted.difference(rows)]
    if missing or not rows:
        missing.sort()
        shown = ", ".join(missing[:5]) + (", ..." if len(missing) > 5 else "")
        if not rows:
            raise ValueError(
                f"features are not found: none of the {len(wanted)} genes given "
                f"({shown}) is in assay {assay_name!r}." if missing else
                "features is empty; leave it out to scale the variable features.")
        warnings.warn(f"{len(missing)} of the {len(wanted)} features are not in assay "
                      f"{assay_name!r} and are left out: {shown}.", UserWarning, stacklevel=2)

    # Log-normalized data for the selected features (features × cells), the parts of
    # a split layer side by side. Subset first, densify second -- on a lazy layer
    # the reverse would read the whole store off disk to keep a few thousand rows.
    sub, features_present, cells = read_joined(
        assay_obj, layer, "scale_data", assay or seurat.active_assay, features=rows)
    # Dense and by columns or by rows as the layer is, so that a gene's sum runs in the
    # same order whichever block it is in.
    order: Any = "C" if sp.issparse(sub) and sub.format == "csr" else "F"
    if sp.issparse(sub):
        sub = sub.tocsr()

    def dense(at) -> np.ndarray:
        block = sub[at]
        return (block.toarray(order=order) if sp.issparse(block)
                else np.array(block)).astype(float, copy=False)

    def regression(cells, at, regress):
        """What takes the covariates out of a block of genes of these cells."""
        if not regress:
            return lambda block, genes: block
        as_genes = set(name_list(regress)) - set(seurat.meta_data.columns)
        gene_rows = {f: dense([i])[0, at] for i, f in enumerate(features_present)
                     if f in as_genes}
        design = _latent_design(seurat.meta_data, regress, cells, gene_rows, stacklevel=4)
        if model_use == "linear":
            basis = _basis(design, len(cells))
            return lambda block, genes: _off_the_basis(block, basis)
        return lambda block, genes: _count_residuals(block, design, model_use, genes)

    # The groups of cells that are scaled by themselves: their columns, and the regression.
    groups: list[tuple[Any, Any, Any]] = []
    if split_by is None:
        groups.append((None, slice(None), regression(cells, slice(None), vars_to_regress)))
    else:
        regress = vars_to_regress
        for name, at in _cells_by_value(seurat.meta_data[split_by].reindex(cells),
                                        split_by).items():
            if len(at) == 1 and do_scale:           # no spread to divide by: NaN in R, then 0
                continue
            try:
                groups.append((name, at, regression([cells[i] for i in at], at, regress)))
            except ValueError as e:
                raise ValueError(f"{split_by} {name!r}: {e}") from e
            if regress:                             # an absent name is reported once
                known = set(seurat.meta_data.columns).union(features_present)
                regress = [v for v in name_list(regress) if v in known]

    # A block of genes at a time. The result is by columns in one flat array, which is
    # also how a CSC matrix without zeros stores its values.
    n_genes, n_cells = len(features_present), len(cells)
    values = np.zeros(n_genes * n_cells)
    scaled = values.reshape((n_genes, n_cells), order="F")
    for block_rows in row_blocks(n_genes):
        block = dense(block_rows)
        for name, at, regressed in groups:
            try:
                part = regressed(block[:, at], features_present[block_rows])
            except ValueError as e:
                raise ValueError(f"{split_by} {name!r}: {e}" if split_by else str(e)) from e
            scaled[block_rows, at] = _scaled_block(part, do_center, do_scale, scale_max)
    sub = np.empty((0, 0))      # let go of it

    # Store scaled data
    if isinstance(assay_obj, Assay5):
        del scaled
        # Add/replace scale.data layer; update internal cell/feature maps
        assay_obj.set_layer_data("scale.data", _csc_in_place(values, (n_genes, n_cells)),
                                 feature_names=features_present, cell_names=cells)
        # Store which features are scaled (needed for PCA)
        assay_obj._scaled_features = features_present
    else:
        # Through `_set_layer` so the row labels are written with the matrix.
        # Assigning `assay_obj.scale_data` directly leaves `_scaled_features`
        # describing whatever was there before.
        assay_obj._set_layer("scale_data", scaled, features_present)
    log_truecell_command(
        seurat, "ScaleData", assay=assay or seurat.active_assay,
        params={"do_center": do_center, "do_scale": do_scale, "split_by": split_by,
                "model_use": model_use, "n_features": len(features_present)},
    )


def _csc_in_place(values: np.ndarray, shape: tuple[int, int]) -> sp.csc_matrix:
    """``sp.csc_matrix`` of a dense matrix, in the memory of the dense matrix.

    ``values`` has the matrix column by column, owns its memory and is used up: the zeros
    are taken out by moving the other values forward. ``sp.csc_matrix(dense)`` needs three
    to four times the memory of the matrix on the way.
    """
    n_rows, n_columns = shape
    kept = [np.count_nonzero(values[column * n_rows:(column + 1) * n_rows])
            for column in range(n_columns)]
    indptr = np.concatenate([[0], np.cumsum(kept, dtype=np.int64)])
    nnz = int(indptr[-1])
    index = np.int32 if max(nnz, n_rows, n_columns) <= np.iinfo(np.int32).max else np.int64
    indices = np.empty(nnz, dtype=index)
    every = np.arange(n_rows, dtype=index)
    for column in range(n_columns):
        start, stop = indptr[column], indptr[column + 1]
        own = values[column * n_rows:(column + 1) * n_rows]
        if stop - start == n_rows:
            indices[start:stop] = every
            if start != column * n_rows:
                values[start:stop] = own            # numpy copies an overlap correctly
        else:
            rows = np.flatnonzero(own)
            indices[start:stop] = rows
            values[start:stop] = own[rows]
    values.resize(nnz, refcheck=False)
    out = sp.csc_matrix((values, indices, indptr.astype(index)), shape=shape, copy=False)
    out.has_sorted_indices = out.has_canonical_format = True
    return out


def _cells_by_value(labels: pd.Series, column: str) -> dict[Any, np.ndarray]:
    """The positions of the cells with each value of a metadata column, for ``split_by``."""
    codes, values = pd.factorize(labels)
    lost = int((codes < 0).sum())
    if lost == len(codes):
        raise ValueError(f"split_by {column!r} has no value in any cell.")
    if lost:
        warnings.warn(
            f"{lost} of the {len(codes)} cells have no {column!r} and are in no group: their "
            "scaled values are 0, as in Seurat.", UserWarning, stacklevel=3)
    return {value: np.flatnonzero(codes == i) for i, value in enumerate(values)}


def _count_residuals(counts: np.ndarray, X: np.ndarray, model: str, genes: list[str]) -> np.ndarray:
    """ScaleData's ``model.use`` for counts: each gene's Pearson residuals from a Poisson
    or negative binomial GLM on the design ``X``, as ``log1p(r - min(r))``.

    A gene the negative binomial cannot be fitted to gets the z-scores of ``log1p(y)`` for
    residuals, as in Seurat's ``NBResiduals``.
    """
    from ._glm_nb import FitFailed, fit, glm_fit

    out = np.zeros(counts.shape, dtype=float)
    for i, y in enumerate(counts):
        if (y == y[0]).all():       # nothing to explain: the residuals are rounding errors
            continue
        try:
            if model == "poisson":
                mu = glm_fit(y, X).mu
                variance = mu
            else:
                model_fit = fit(y, X)
                mu = model_fit.mu
                variance = mu + mu ** 2 / model_fit.theta
            residuals = (y - mu) / np.sqrt(variance)
        except (FitFailed, np.linalg.LinAlgError):
            if model == "poisson":
                raise ValueError(f"the Poisson model of gene {genes[i]!r} could not be "
                                 "fitted.") from None
            logged = np.log1p(y)
            residuals = (logged - logged.mean()) / logged.std(ddof=1)
        out[i] = np.log1p(residuals - residuals.min())
    return out


def _scale_rows(
    sub: np.ndarray,
    do_center: bool = True,
    do_scale: bool = True,
    scale_max: float = 10.0,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """ScaleData's arithmetic on a dense features × cells matrix, row by row.

    Shared by :func:`scale_data` and :func:`find_integration_anchors`, which
    scales each object's copy as ``FindIntegrationAnchors(scale = TRUE)`` does,
    without writing a layer.

    The genes go through in blocks, so that the arithmetic's own copies are of a block
    and not of the matrix. ``out`` is where the result goes: a new matrix, or ``sub``
    itself where the caller has no more use for it.
    """
    sub = np.asarray(sub, dtype=float)
    if out is None:
        out = np.empty_like(sub)
    for rows in row_blocks(sub.shape[0]):
        out[rows] = _scaled_block(sub[rows], do_center, do_scale, scale_max)
    return out


def _scaled_block(
    sub: np.ndarray, do_center: bool, do_scale: bool, scale_max: float
) -> np.ndarray:
    # Center
    if do_center:
        sub = sub - sub.mean(axis=1, keepdims=True)

    # Scale. Centred, Seurat divides by the sample SD (ddof=1). Uncentred,
    # every ScaleData path in 6.0.1 divides by the root mean square with the
    # same n - 1 denominator, sqrt(sum(x^2) / (n - 1)) -- R's scale() rule --
    # not by the SD of data that was never centred. A constant non-zero gene
    # therefore scales to a constant near 1, not back to its raw value.
    if do_scale:
        if do_center:
            gene_stds = sub.std(axis=1, ddof=1, keepdims=True)
        else:
            gene_stds = np.sqrt(
                np.einsum("ij,ij->i", sub, sub)[:, None] / max(sub.shape[1] - 1, 1)
            )
        gene_stds[gene_stds == 0] = 1.0
        sub = sub / gene_stds

    # Clip the upper tail only. Every ScaleData path in Seurat 6.0.1 —
    # FastRowScale, FastSparseRowScale(WithKnownStats), the block path,
    # do.scale = FALSE and vars.to.regress — sets `x > scale.max` to
    # scale.max and leaves the negative tail alone.
    return np.minimum(sub, scale_max)


def _as_numbers(col: pd.Series) -> np.ndarray:
    """A date or a duration as seconds, the number R's lm fits a POSIXct as."""
    if col.dtype == object:                         # date and datetime objects
        kind = pd.api.types.infer_dtype(col, skipna=True)
        if kind in ("date", "datetime", "datetime64"):
            col = pd.to_datetime(col)
        elif kind in ("timedelta", "timedelta64"):
            col = pd.to_timedelta(col)
    if pd.api.types.is_datetime64_any_dtype(col):
        epoch = pd.Timestamp("1970-01-01", tz=getattr(col.dt, "tz", None))
        return np.asarray((col - epoch).dt.total_seconds(), dtype=float)
    if pd.api.types.is_timedelta64_dtype(col):
        return np.asarray(col.dt.total_seconds(), dtype=float)
    return np.asarray(col, dtype=float)


def _covariate_columns(
    name: str,
    col: pd.Series,
    argument: str = "vars_to_regress",
    declared: bool = False,
) -> list[np.ndarray]:
    """The columns R's ``model.matrix`` makes of one meta data column.

    A number, a logical or a date is one column. Text and categories are one 0/1
    column per level except the first, R's treatment contrasts: text levels in the
    C locale's order, as elsewhere in truecell, categories in their own.
    Used by :func:`_latent_design` and by ``find_markers(latent_vars=)``, whose
    name for the ``argument`` the errors give.

    ``lm`` and ``glm`` drop the levels no cell has. MAST keeps them (from its
    output), so its first level may be one of those, and it codes an ordered factor
    by R's polynomial contrasts. ``declared=True`` does both. The coding changes no
    result but MAST's, whose priors are on the coefficients.
    """
    n_missing = int(col.isna().sum())
    if n_missing:
        # find_markers stops on purpose where Seurat's count models, given two
        # covariates or more, leave the cell out.
        seurat = " Seurat stops here too." if argument == "vars_to_regress" else ""
        raise ValueError(
            f"{argument} column {name!r} has {n_missing} missing "
            f"value{'s' if n_missing > 1 else ''} among {len(col)} cells.{seurat} "
            "Fill them in, or drop those cells first."
        )
    categorical = isinstance(col.dtype, pd.CategoricalDtype)
    numeric = not categorical and pd.api.types.infer_dtype(col, skipna=True) in (
        "integer", "floating", "mixed-integer-float", "decimal", "boolean",
        "datetime64", "datetime", "date", "timedelta64", "timedelta")
    if numeric:
        values = _as_numbers(col)
        n_inf = int((~np.isfinite(values)).sum())
        if n_inf:
            raise ValueError(
                f"{argument} column {name!r} has {n_inf} infinite "
                f"value{'s' if n_inf > 1 else ''} among {len(col)} cells. Seurat "
                "stops here too (\"NA/NaN/Inf in 'x'\")."
            )
        return [values]

    cat = col if categorical else col.astype("category")
    if not (categorical and declared):
        cat = cat.cat.remove_unused_categories()    # as R's model.frame drops them
    n_levels = len(cat.cat.categories)
    if n_levels < 2:
        raise ValueError(
            f"{argument} column {name!r} has one value, {cat.cat.categories[0]!r}, in "
            "every cell, so it cannot be fitted as a factor. Seurat stops "
            "here too (\"contrasts can be applied only to factors with 2 or "
            "more levels\")."
        )
    codes = np.asarray(cat.cat.codes)
    if declared and cat.cat.ordered:
        return list(_polynomial_contrasts(n_levels)[codes].T)
    return [(codes == level).astype(float) for level in range(1, n_levels)]


def _polynomial_contrasts(n: int) -> np.ndarray:
    """R's ``contr.poly(n)``: orthonormal polynomials of degree 1 to n - 1 at 1..n."""
    at = np.arange(n) - (n - 1) / 2
    Q, R = np.linalg.qr(np.vander(at, n, increasing=True))
    contrasts = (Q * np.sign(np.diag(R)))[:, 1:]
    # MAST scales a column of two values by another rule, and R's rounding decides which
    # have two: the quadratic of 3 levels does, that of 4 (0.5 and -0.5) has a third.
    if n == 3:
        contrasts[2, 1] = contrasts[0, 1]
    elif n == 4:
        contrasts[:, 1] = 0.5, -0.5, np.nextafter(-0.5, -1), 0.5
    return contrasts


def _latent_design(
    meta_data: pd.DataFrame,
    vars_to_regress,
    cells: list[str],
    gene_rows: Optional[dict[str, np.ndarray]] = None,
    function: str = "scale_data",
    stacklevel: int = 3,
) -> np.ndarray:
    """The design matrix of ``lm(GENE ~ vars)``, as ScaleData's RegressOutMatrix fits it.

    Rows follow ``cells``, matched to the meta data by name, as Seurat's
    ``latent.data[colnames(object), ]`` does. Numbers, logicals (0/1) and
    dates (seconds, as a POSIXct) are fitted as numbers. Text and categorical
    columns become one indicator per level in use after the first, R's
    treatment contrasts; the residuals do not depend on which level is left
    out. A number code (batch 1, 2, 3) is fitted as a number, as in R: make the
    column categorical, or text, to fit one level per batch.

    ``gene_rows`` are the genes ScaleData is scaling: a name that is not a meta
    data column but is one of them is fitted on that gene's values, as
    ScaleData does. SCTransform has no such rule.

    It raises where R stops: a missing or infinite value (``lm`` drops the
    cell, or stops on "NA/NaN/Inf in 'x'"), a text or factor column with a
    single value ("contrasts can be applied only to factors with 2 or more
    levels"), and a name that is nowhere, for ``sctransform``. For
    ``scale_data`` an absent name is skipped with a warning unless all are, as
    ScaleData does.
    """
    vars_to_regress = name_list(vars_to_regress)
    gene_rows = gene_rows or {}
    absent = [v for v in vars_to_regress
              if v not in meta_data.columns and v not in gene_rows]
    present = [v for v in vars_to_regress if v not in absent]
    if absent and function == "sctransform":
        raise ValueError(
            f"vars_to_regress names {', '.join(map(str, absent))}, not in the meta "
            "data. Seurat's SCTransform stops here too (\"not all variables found "
            "in seurat object meta data\")."
        )
    if not present:
        raise ValueError(
            "None of the requested variables to regress are present in the "
            f"meta data: {', '.join(map(str, vars_to_regress))}."
        )
    if absent:
        warnings.warn(
            f"Requested variables to regress not in the meta data: {', '.join(map(str, absent))}.",
            UserWarning, stacklevel=stacklevel,
        )
    if any(v in meta_data.columns for v in present):
        unknown = pd.Index(cells).difference(meta_data.index)
        if len(unknown):
            raise ValueError(
                f"{len(unknown)} of the {len(cells)} cells are not in the meta data "
                f"(first: {unknown[0]!r}), so their covariates are unknown."
            )
        md = meta_data.loc[list(cells)]

    columns = [np.ones(len(cells))]                 # the intercept
    for name in present:
        if name not in meta_data.columns:           # a gene, ScaleData's rule
            columns.append(np.asarray(gene_rows[name], dtype=float))
            continue
        columns += _covariate_columns(name, md[name])
    return np.column_stack(columns)


def _column_space(X: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    """An orthonormal basis of the columns R's ``lm`` keeps.

    R's QR (LINPACK ``dqrdc2``, ``tol = 1e-7``) takes the columns in order and
    drops one whose part outside the columns before it has a norm below
    ``tol`` times its own norm. The same test, column by column, here: it does
    not depend on a column's scale, so a covariate in seconds since 1970 or one
    of size 1e-18 is kept as R keeps it, and a near copy of an earlier column
    is dropped as R drops it.
    """
    basis = np.empty((X.shape[0], 0))
    for j in range(X.shape[1]):
        v = np.asarray(X[:, j], dtype=float).copy()
        norm0 = float(np.linalg.norm(v))
        for _ in range(2):                          # twice, for orthogonality
            v -= basis @ (basis.T @ v)
        norm = float(np.linalg.norm(v))
        if norm0 == 0.0 or norm < tol * norm0:
            continue
        basis = np.column_stack([basis, v / norm])
    return basis


def _regress_out(data: np.ndarray, X: np.ndarray, block: int = 1024) -> np.ndarray:
    """Each gene's residuals from the least-squares fit on the design ``X``.

    The residuals are the gene's projection off the design's column space, the
    same whatever basis spans it, so they are R's ``qr.resid`` of ScaleData's
    ``lm(GENE ~ vars)`` fit, with R's choice of which columns to keep
    (:func:`_column_space`). ``data`` (genes x cells, float) is overwritten in
    blocks of genes, which keeps the extra memory to one block.
    """
    basis = _basis(X, data.shape[1])
    for start in range(0, data.shape[0], block):
        _off_the_basis(data[start:start + block], basis)
    return data


def _basis(X: np.ndarray, n_cells: int) -> np.ndarray:
    """The column space of the design ``X`` (:func:`_column_space`), for ``n_cells`` cells."""
    if X.shape[0] != n_cells:
        raise ValueError(f"The design has {X.shape[0]} cells and the data {n_cells}.")
    return _column_space(X)


def _off_the_basis(rows: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """``rows`` (genes × cells) less their projection on ``basis``, where they are."""
    rows -= (rows @ basis) @ basis.T
    return rows
