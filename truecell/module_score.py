"""Gene-set / signature scoring and cell-cycle scoring.

Mirrors Seurat's AddModuleScore() and CellCycleScoring().
"""
from __future__ import annotations

import os
import warnings
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._r_random import RRandom
from ._utils import name_list
from .lazy import is_lazy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _assay_data(seurat, assay: Optional[str], layer: str, needed_by: str) -> list[tuple]:
    """(matrix features×cells, feature_names, cell_names) from an assay layer, one for
    each part when the layer is split (``data.x``, ``data.y``).

    The features and cells are the layer's own: ``scale.data`` holds only the
    features that were scaled, and after ``merge`` a layer may hold only some of
    the object's cells (#304). A layer the assay lacks is an error (#289).
    """
    from .assay5 import split_parts
    from .markers import _get_expression_layer

    name = assay or seurat.active_assay
    assay_obj = seurat.assays[name]
    return [_get_expression_layer(assay_obj, part, needed_by, name)
            for part in split_parts(assay_obj, layer) or [layer]]


def _scores_by_cell(seurat, assay: str | None, layer_cells: list[str]):
    """How to put scores over ``layer_cells`` into the object's metadata.

    ``None`` when the layer's cells are the object's, in its order. Otherwise the
    position in the layer of each of the object's cells, ``-1`` for one the layer
    lacks, which gets NaN, as Seurat's ``AddModuleScore`` gives it ``NA`` (#304).
    """
    from .markers import _cells_held

    cells = seurat.cell_names()
    if layer_cells == cells:
        return None
    _cells_held(seurat, assay or seurat.active_assay)
    known = set(cells)
    foreign = [c for c in layer_cells if c not in known]
    if foreign:
        raise ValueError(
            f"The layer scored holds {len(foreign)} cells the object does not have, "
            f"e.g. {foreign[:3]}."
        )
    column = {c: i for i, c in enumerate(layer_cells)}
    return np.array([column.get(c, -1) for c in cells])


def _mean_over_rows(mat, rows: list[int]) -> np.ndarray:
    """Per-cell mean over ``rows`` — one row selection, not one per row.

    This used to pull each gene out on its own (``mat[i, :]`` in a list
    comprehension) and hand the stack to ``np.mean``. Every assay layer here is
    **CSC**, and slicing a single row out of a column-major matrix walks all of
    it: on the THP-1 ECCITE data (18,381 × 20,729, 69.5M nonzeros) that was
    ~22 ms per gene, and a default ``ctrl=100`` draws a couple of thousand
    control genes. 50 of 51 profiled seconds were inside
    ``scipy.sparse._sparsetools.get_csr_submatrix``, called once per gene.

    Selecting the rows in one go and transposing to CSR first costs 0.12 s for
    the same 2,268 genes — **410× faster** — and is **bit-identical**, which is
    the reason for this exact spelling. Two other formulations are faster still
    and are not: an indicator-vector matvec (``ind @ mat``) differs by 7.5e-16
    and summing the CSC slice directly by 2.5e-15, because each accumulates the
    columns in a different order. Summing a *CSR* selection walks the rows in
    the order they were asked for, which is what the old loop did.
    """
    sub = mat[rows, :]
    if sp.issparse(sub):
        # sum(axis=0)/k rather than mean(axis=0): scipy's mean divides
        # elementwise on the way through and lands a few ulps away.
        # In double, whatever the layer is stored in.
        return np.asarray(sub.tocsr().astype(float, copy=False).sum(axis=0)).ravel() / len(rows)
    # np.mean over a list of rows *is* this, once the list is stacked.
    return np.asarray(sub).mean(axis=0, dtype=float)


def _alnum(s: str) -> str:
    return "".join(ch for ch in s if ch.isalnum()).upper()


def _resolve_symbols(genes, feat_names, search: bool, unresolved: list | None = None) -> list[str]:
    """Map requested gene symbols onto feature names actually in the assay.

    With ``search=False`` this is a plain membership filter. With ``search=True``
    it also matches case-insensitively and ignoring punctuation — a local
    stand-in for Seurat's ``UpdateSymbolList`` (no network lookup), enough to
    reconcile e.g. ``HLA-A`` vs ``HLA.A`` or lower/upper-case panels.

    Genes that match nothing are appended to ``unresolved`` when it is given.
    """
    feat_set = set(feat_names)
    lut: dict[str, str] = {}
    if search:
        for f in feat_names:
            lut.setdefault(f.upper(), f)
            lut.setdefault(_alnum(f), f)
    resolved = []
    for g in genes:
        if g in feat_set:
            resolved.append(g)
            continue
        cand = (lut.get(g.upper()) or lut.get(_alnum(g))) if search else None
        if cand is not None:
            resolved.append(cand)
        elif unresolved is not None:
            unresolved.append(g)
    return resolved


# Warnings point at the first caller outside truecell, so a program with
# missing genes is reported at the user's add_module_score or
# cell_cycle_scoring line. Not abspath'd: frame file names keep any `..` of the
# sys.path entry truecell was imported through, as __file__ does. The trailing
# separator keeps a user's `truecell_script.py` or a `truecellx` package from
# matching too.
_PACKAGE_DIR = os.path.join(os.path.dirname(__file__), "")


def _warn(message: str) -> None:
    warnings.warn(message, RuntimeWarning, skip_file_prefixes=(_PACKAGE_DIR,))


def _case_match(genes, feat_names) -> list[str]:
    """Seurat's ``CaseMatch``: each gene's case-insensitive matches, in
    feature order, one after another. Like R's (an ``unlist`` with no
    ``unique``), a feature matched by two of the genes is listed twice.

    R matches each gene as a regular expression (``^gene$``), so a ``.`` in a
    gene name matches any character there and ``HLA.A`` finds ``HLA-A``; here
    names are compared as text, ignoring case only. R also fails outright when
    a gene matches two features that differ only in case; here both are used.
    """
    by_upper: dict[str, list[str]] = {}
    for f in feat_names:
        by_upper.setdefault(f.upper(), []).append(f)
    return [f for g in genes for f in by_upper.get(str(g).upper(), [])]


def _match_programs(programs, labels, feat_names, search: bool) -> list[list[str]]:
    """Match each program's genes to the assay's features as Seurat's
    ``AddModuleScore`` does (#201).

    Each program with genes not in the assay warns with their names, and
    keeps the rest once each (R's ``intersect``). If any program is left
    with none, every program is matched again from its genes as given,
    ignoring case (``CaseMatch``, see :func:`_case_match` for where it
    differs from R's); a program still empty after that raises.
    """
    feat_set = set(feat_names)
    used = []
    for genes in programs:
        missing = [g for g in dict.fromkeys(genes) if g not in feat_set]
        if missing:
            _warn(
                "The following features are not present in the object: "
                + ", ".join(map(str, missing))
                + (", attempting to find updated synonyms" if search
                   else ", not searching for symbol synonyms")
            )
        unresolved: list = []
        resolved = _resolve_symbols(genes, feat_names, search, unresolved)
        if search and unresolved:
            _warn(
                "The following features are still not present in the "
                "object: " + ", ".join(map(str, dict.fromkeys(unresolved)))
            )
        used.append(list(dict.fromkeys(resolved)))

    empty = [lab for lab, u in zip(labels, used) if not u]
    if empty:
        _warn(
            "Could not find enough features in the object from the following "
            f"feature lists: {', '.join(map(str, empty))}. Attempting to match case..."
        )
        used = [_case_match(genes, feat_names) for genes in programs]
        empty = [lab for lab, u in zip(labels, used) if not u]
        if empty:
            raise ValueError(
                "The following feature lists do not have enough features "
                f"present in the object: {', '.join(map(str, empty))}. None of their "
                "genes is in the assay, even ignoring case."
            )
    return used


# ---------------------------------------------------------------------------
# AddModuleScore  (mirrors R AddModuleScore())
# ---------------------------------------------------------------------------

def _equal_count_bins(values: np.ndarray, nbin: int) -> np.ndarray:
    """The bin, from 0, of each of ``values``, as ggplot2's ``cut_number`` with
    ``right = FALSE`` makes them: a value at a break belongs to the bin above it. Breaks
    that repeat, where ``cut_number`` stops, are used once.
    """
    ordered = np.sort(values)
    at = (len(values) - 1) * np.arange(nbin + 1) / nbin          # quantile(type = 7)
    low = np.floor(at + 4 * np.finfo(float).eps).astype(int)
    share = at - low
    share[np.abs(share) < 4 * np.finfo(float).eps] = 0
    high = np.minimum(low + 1, len(values) - 1)
    breaks = np.unique(np.where(share == 0, ordered[low],
                                (1 - share) * ordered[low] + share * ordered[high]))
    return np.minimum(np.searchsorted(breaks, values, side="right"), max(len(breaks) - 1, 1)) - 1


def _gene_list(genes) -> list:
    """A gene program as a list: one gene may be given as a string. A set is sorted, since
    its own order changes from one Python process to the next, and the controls drawn for
    each gene depend on the order."""
    if isinstance(genes, str):
        return [genes]
    return sorted(genes) if isinstance(genes, (set, frozenset)) else list(genes)


def _program_scores(mat, feat_names: list[str], programs, labels, pool, nbin: int,
                    ctrl: int, rng: RRandom, search: bool) -> list[np.ndarray]:
    """Each program's score in the cells of one layer, or one part of a split one."""
    matched = _match_programs(programs, labels, feat_names, search)
    feat_idx = {f: i for i, f in enumerate(feat_names)}
    pool = [g for g in pool if g in feat_idx]

    # Average expression per pooled gene, then equal-frequency bins.
    # Averages are sums divided by the number of cells, as R's rowMeans takes them. scipy's
    # sparse mean multiplies each value by 1/n first, so genes with equal totals, as counts
    # often have, came out a last bit apart and in other bins.
    pool_rows = [feat_idx[g] for g in pool]
    if sp.issparse(mat) or is_lazy(mat):
        data_avg = np.asarray(mat[pool_rows, :] @ np.ones(mat.shape[1])).ravel() / mat.shape[1]
    else:
        data_avg = np.asarray(mat)[pool_rows, :].sum(axis=1, dtype=float) / mat.shape[1]
    by_average = np.argsort(data_avg, kind="stable")
    # Seurat's rnorm()/1e30 breaks ties, though only among averages of 0.
    bins = _equal_count_bins(data_avg[by_average] + rng.normals(len(pool)) / 1e30,
                             min(nbin, len(pool)))
    # A bin's genes are in the order of their averages, which is what a draw counts in.
    gene_to_bin: dict[str, int] = {}
    bin_to_genes: dict[int, list[str]] = {}
    for i, b in zip(by_average.tolist(), bins.tolist()):
        gene_to_bin[pool[i]] = b
        bin_to_genes.setdefault(b, []).append(pool[i])

    n_cells = mat.shape[1]
    scored = []
    for used in matched:
        # Control gene set: per program-gene, sample `ctrl` from its bin.
        # A dict, not a set: a mean depends on the order its terms are added,
        # and Python randomises str hashing per process, so iterating a set of
        # gene names gave a control score that differed in its last bits from
        # one run to the next. First-seen order is also R's — `AddModuleScore`
        # applies `unique()` to the sampled names and indexes the matrix with
        # the result.
        ctrl_genes: dict[str, None] = {}
        for g in used:
            b = gene_to_bin.get(g)
            if b is None:
                continue
            candidates = bin_to_genes.get(b, [])
            if not candidates:
                continue
            size = min(ctrl, len(candidates))
            picked = rng.sample(len(candidates), size)
            ctrl_genes.update(dict.fromkeys(candidates[i] for i in picked.tolist()))

        feat_scores = _mean_over_rows(mat, [feat_idx[g] for g in used])
        if ctrl_genes:
            ctrl_scores = _mean_over_rows(mat, [feat_idx[g] for g in ctrl_genes])
        else:
            ctrl_scores = np.zeros(n_cells)
        scored.append(feat_scores - ctrl_scores)
    return scored


def add_module_score(
    seurat,
    features: Union[Sequence[str], Sequence[Sequence[str]], dict],
    pool: str | list[str] | None = None,
    nbin: int = 24,
    ctrl: int = 100,
    name: str = "Cluster",
    assay: Optional[str] = None,
    layer: str = "data",
    seed: int | None = 1,
    search: bool = False,
) -> "object":
    """Score one or more gene programs per cell.

    Mirrors R's AddModuleScore(): each program's score is the mean expression of
    its genes minus the mean expression of a control set drawn from the same
    average-expression bins (so highly/lowly expressed genes are controlled for).

    Genes not in the assay are left out with a ``RuntimeWarning`` naming them,
    and a gene listed twice counts once, as in Seurat. If a program is left
    with no genes, every program is matched again ignoring case, as Seurat
    does (as plain text, where R reads each gene as a regular expression), and
    a program still empty raises ``ValueError`` before any column is written:
    Seurat stops there too, where truecell used to give every cell a score of
    0.

    On an assay only some of the object's cells have, as ``merge`` keeps one,
    the controls are drawn and the scores computed over those cells, and every
    other cell gets NaN, as Seurat gives it ``NA`` (#304).

    The parts of a split layer (``data.x``, ``data.y``) are scored one at a time, each
    with its own bins and controls, as in Seurat: the draws of one part go on where the
    last part's stopped.

    A ``layer`` the assay lacks raises ``ValueError``, as Seurat stops: run
    ``normalize_data`` first, or pass ``layer="counts"`` to score raw counts.

    Parameters
    ----------
    features : a single gene list, a list of gene lists, or a name->list dict. The
               controls are drawn gene by gene, so the order matters; a set, which has
               none, is sorted.
    pool     : genes to sample controls from (default: all features).
    nbin     : number of average-expression bins (Seurat default 24).
    ctrl     : control genes sampled per program gene (Seurat default 100).
    name     : metadata column prefix; programs become ``{name}1``, ``{name}2`` …
               (or the dict keys when ``features`` is a dict).
    seed     : seed of the control genes' draw. The same seed draws Seurat's genes, and
               ``None`` (Seurat's ``NULL``) others each time.
    search   : if True, resolve program genes not found verbatim by a
               case/punctuation-insensitive match (local ``UpdateSymbolList``).

    Returns
    -------
    ``seurat``, with one metadata column added per program.
    """
    # Normalise `features` into (labels, list-of-lists).
    if isinstance(features, dict):
        labels = list(features.keys())
        programs = [_gene_list(v) for v in features.values()]
    else:
        programs = _gene_list(features)
        if programs and pd.api.types.is_list_like(programs[0]):
            programs = [_gene_list(p) for p in programs]
        else:
            programs = [programs]
        labels = [f"{name}{i + 1}" for i in range(len(programs))]

    layers = _assay_data(seurat, assay, layer, "add_module_score")
    by_cell = _scores_by_cell(seurat, assay, [c for *_, cells in layers for c in cells])
    # Every gene, in the assay's order: the draw of the controls depends on it.
    pool = (name_list(pool) if pool is not None
            else seurat.assays[assay or seurat.active_assay].features())
    rng = RRandom(seed)       # one stream for every part: Seurat seeds once
    # Every part before any column is written: one that cannot be scored stops here.
    scored = [_program_scores(mat, names, programs, labels, pool, nbin, ctrl, rng, search)
              for mat, names, _ in layers]
    for label, parts in zip(labels, zip(*scored)):
        scores = np.concatenate(parts) if len(parts) > 1 else parts[0]
        if by_cell is not None:
            scores = np.where(by_cell >= 0, scores[np.maximum(by_cell, 0)], np.nan)
        seurat.meta_data[label] = scores

    return seurat


# ---------------------------------------------------------------------------
# Cell-cycle scoring  (mirrors R CellCycleScoring())
# ---------------------------------------------------------------------------

# Seurat's two human cell-cycle gene lists, from Tirosh et al. (2016), as the
# Seurat package ships them (tests/data/seurat_cc_genes.json; #202). They
# differ in six places: `cc.genes.updated.2019` renames MLF1IP, FAM64A and HN1,
# which HGNC renamed, to CENPU, PIMREG and JPT1, and in place of MCM2, RPA2 and
# BRIP1 has MCM7, POLR1B and MRPL36, which are other genes. Seurat's help page
# calls all six updated symbols; data with current symbols has the renamed
# three only under their new names, and has both genes of each other pair.
CC_GENES_2016 = {
    "s_genes": [
        "MCM5", "PCNA", "TYMS", "FEN1", "MCM2", "MCM4", "RRM1", "UNG", "GINS2",
        "MCM6", "CDCA7", "DTL", "PRIM1", "UHRF1", "MLF1IP", "HELLS", "RFC2",
        "RPA2", "NASP", "RAD51AP1", "GMNN", "WDR76", "SLBP", "CCNE2", "UBR7",
        "POLD3", "MSH2", "ATAD2", "RAD51", "RRM2", "CDC45", "CDC6", "EXO1",
        "TIPIN", "DSCC1", "BLM", "CASP8AP2", "USP1", "CLSPN", "POLA1",
        "CHAF1B", "BRIP1", "E2F8",
    ],
    "g2m_genes": [
        "HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A", "NDC80",
        "CKS2", "NUF2", "CKS1B", "MKI67", "TMPO", "CENPF", "TACC3", "FAM64A",
        "SMC4", "CCNB2", "CKAP2L", "CKAP2", "AURKB", "BUB1", "KIF11", "ANP32E",
        "TUBB4B", "GTSE1", "KIF20B", "HJURP", "CDCA3", "HN1", "CDC20", "TTK",
        "CDC25C", "KIF2C", "RANGAP1", "NCAPD2", "DLGAP5", "CDCA2", "CDCA8",
        "ECT2", "KIF23", "HMMR", "AURKA", "PSRC1", "ANLN", "LBR", "CKAP5",
        "CENPE", "CTCF", "NEK2", "G2E3", "GAS2L3", "CBX5", "CENPA",
    ],
}
"""Seurat's ``cc.genes``: the S and G2/M lists as first published."""

CC_GENES_UPDATED_2019 = {
    "s_genes": [
        "MCM5", "PCNA", "TYMS", "FEN1", "MCM7", "MCM4", "RRM1", "UNG", "GINS2",
        "MCM6", "CDCA7", "DTL", "PRIM1", "UHRF1", "CENPU", "HELLS", "RFC2",
        "POLR1B", "NASP", "RAD51AP1", "GMNN", "WDR76", "SLBP", "CCNE2", "UBR7",
        "POLD3", "MSH2", "ATAD2", "RAD51", "RRM2", "CDC45", "CDC6", "EXO1",
        "TIPIN", "DSCC1", "BLM", "CASP8AP2", "USP1", "CLSPN", "POLA1",
        "CHAF1B", "MRPL36", "E2F8",
    ],
    "g2m_genes": [
        "HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A", "NDC80",
        "CKS2", "NUF2", "CKS1B", "MKI67", "TMPO", "CENPF", "TACC3", "PIMREG",
        "SMC4", "CCNB2", "CKAP2L", "CKAP2", "AURKB", "BUB1", "KIF11", "ANP32E",
        "TUBB4B", "GTSE1", "KIF20B", "HJURP", "CDCA3", "JPT1", "CDC20", "TTK",
        "CDC25C", "KIF2C", "RANGAP1", "NCAPD2", "DLGAP5", "CDCA2", "CDCA8",
        "ECT2", "KIF23", "HMMR", "AURKA", "PSRC1", "ANLN", "LBR", "CKAP5",
        "CENPE", "CTCF", "NEK2", "G2E3", "GAS2L3", "CBX5", "CENPA",
    ],
}
"""Seurat's ``cc.genes.updated.2019``: three symbols renamed (CENPU, PIMREG, JPT1)
and three genes in place of others (MCM7, POLR1B, MRPL36 for MCM2, RPA2, BRIP1)."""

CC_GENES = CC_GENES_UPDATED_2019
"""The lists :func:`cell_cycle_scoring` uses by default: Seurat's
``cc.genes.updated.2019`` (:data:`CC_GENES_UPDATED_2019`). For data
annotated with older symbols, pass :data:`CC_GENES_2016`'s lists instead."""


def cell_cycle_scoring(
    seurat,
    s_features: str | list[str] | None = None,
    g2m_features: str | list[str] | None = None,
    assay: Optional[str] = None,
    layer: str = "data",
    set_ident: bool = False,
    nbin: int = 24,
    ctrl: int | None = None,
    seed: int | None = 1,
) -> "object":
    """Score S and G2/M phases and assign a discrete phase per cell.

    Mirrors R's CellCycleScoring(): runs AddModuleScore for the S and G2/M gene
    sets, writes ``S.Score`` / ``G2M.Score`` to metadata, and assigns ``Phase``
    by Seurat's rule: ``G1`` when both scores are below zero, ``Undecided`` when
    the two tie for the highest, otherwise whichever of S / G2M is larger.
    Defaults to Seurat's ``cc.genes.updated.2019`` (``CC_GENES``).

    ``ctrl`` is the number of control genes drawn per scored gene. ``None`` uses
    the size of the smaller gene set, as CellCycleScoring does, rather than
    AddModuleScore's own 100.

    If ``set_ident`` is True, the active identity is set to ``Phase``.

    An assay that only some of the object's cells have, as ``merge`` keeps one,
    gives the other cells no score, and Seurat's phase rule then stops ("missing
    value where TRUE/FALSE needed"). This stops before scoring, with the object
    unchanged; cut the object down to the assay's cells first (#304).
    """
    layer_cells = [c for *_, cells in _assay_data(seurat, assay, layer, "cell_cycle_scoring")
                   for c in cells]
    if _scores_by_cell(seurat, assay, layer_cells) is not None:
        name = assay or seurat.active_assay
        lacking = len(set(seurat.cell_names()) - set(layer_cells))
        if lacking:
            raise ValueError(
                f"cell_cycle_scoring: assay {name!r} holds {len(layer_cells)} of the "
                f"object's {len(seurat.cell_names())} cells, and a cell without it has "
                f"no score to give a phase (Seurat's CellCycleScoring stops there too). "
                f"Score the assay's cells: obj.subset(cells=obj.assays[{name!r}].cells())."
            )
    s_features = _gene_list(s_features if s_features is not None else CC_GENES["s_genes"])
    g2m_features = _gene_list(g2m_features if g2m_features is not None else CC_GENES["g2m_genes"])
    if ctrl is None:
        # CellCycleScoring: `ctrl <- min(vapply(X = features, FUN = length, ...))`,
        # over the gene sets as given.
        ctrl = min(len(s_features), len(g2m_features))

    add_module_score(
        seurat,
        features={"S.Score": s_features, "G2M.Score": g2m_features},
        nbin=nbin, ctrl=ctrl, assay=assay, layer=layer, seed=seed,
    )

    s = seurat.meta_data["S.Score"].values.astype(float)
    g2m = seurat.meta_data["G2M.Score"].values.astype(float)

    # CellCycleScoring: `all(scores < 0)` is G1, and more than one score at the
    # maximum is "Undecided". Two scores of exactly 0, as when neither the genes
    # nor their controls are detected in a cell, are therefore Undecided, not G1.
    phase = np.empty(len(s), dtype=object)
    for i in range(len(s)):
        if s[i] < 0 and g2m[i] < 0:
            phase[i] = "G1"
        elif s[i] == g2m[i]:
            phase[i] = "Undecided"
        elif s[i] > g2m[i]:
            phase[i] = "S"
        else:
            phase[i] = "G2M"
    seurat.meta_data["Phase"] = phase

    if set_ident:
        seurat.idents = list(phase)
    return seurat
