"""Pooled CRISPR-screen analysis — Seurat's ``CalcPerturbSig`` + ``RunMixscape``.

In a pooled CRISPR screen (Perturb-seq / CROP-seq / ECCITE-seq) every cell
receives one guide RNA targeting one gene, and the whole pool is sequenced
together. The promise is a knockout phenotype for hundreds of genes in a single
experiment; the catch is that **carrying a guide is not the same as being
perturbed**. A cell can pick up a guide and still escape the knockout — the edit
fails, one allele survives, the protein lingers — so the cells labelled
``"IFNGR2"`` are a *mixture* of true knockouts (KO) and non-perturbed escapers
(NP) that look just like controls. Averaging over that mixture dilutes, and can
entirely mask, the real phenotype. Mixscape (Papalexi, Mimitou et al. 2021) is
the method that separates the two, so downstream analysis runs on genuinely
perturbed cells. It comes in two steps, both ported here, plus a visualization.

**Step 1 — :func:`calc_perturb_sig` (Seurat's ``CalcPerturbSig``).** Guide
assignment is confounded by everything else that varies between cells: cell
cycle, sequencing depth, replicate, ambient RNA. To strip that away, each cell's
expression is subtracted from the *average of its nearest non-targeting (NT)
control cells* — its ``num_neighbors`` (default 20) nearest neighbours **among the
NT cells**, in a reduction (default the first ``ndims`` PCs), optionally computed
within each ``split_by`` batch. The average is taken in count space,
``log1p(mean(expm1(x)))``, as Seurat's ``PerturbDiff`` does. What remains — the
**local perturbation signature** — is how far this cell sits from the controls it
most resembles, with the shared technical variation cancelled out; a gene the
perturbation lowers comes out positive. The signatures are stored as a new assay
(default ``"PRTB"``) over the chosen genes (by default the variable features),
and each cell's NT neighbours are kept so that a gene left out can be added later.

**Step 2 — :func:`run_mixscape` (Seurat's ``RunMixscape``).** Working on the
perturbation signature, each target gene is handled independently:

1. **Differential expression.** The gene's cells are tested against the NT cells
   (on the original ``de_assay``, default ``"RNA"``) with :func:`truecell.find_markers`;
   the genes that pass (``|avg_log2FC| > logfc_threshold`` and
   ``p_val_adj < pval_cutoff``) are the axes along which this perturbation shows
   up. A gene with fewer than ``min_de_genes`` such axes has no detectable
   phenotype and all its cells are called NP. A DE gene need not be one of the
   genes the signature was computed over: as Seurat's ``GetMissingPerturb`` does,
   its signature is computed on the NT neighbours :func:`calc_perturb_sig` stored,
   and the ``PRTB`` assay keeps the new rows. On the THP-1 screen the signature
   grows from 2,000 variable genes to 4,191 (the tutorial prints truecell's
   count only; it does not re-check the rows against Seurat's).
2. **Iterative mixture classification.** Restricted to those DE genes, a
   *perturbation vector* is formed — the mean signature of the currently-KO cells
   minus the mean signature of the NT cells — and every cell is projected onto it
   to a single **perturbation score**. Two normals are fit to those scores as
   ``mixtools::normalmixEM`` fits them for ``RunMixscape``: the first is pinned
   at the NT cells' mean and SD, the second starts at the KO cells' and is free.
   A gene cell is called KO when its likelihood under the second exceeds its
   likelihood under the first; the mixing weights play no part, as in R.
   Because the perturbation vector depends on which cells are currently KO, the
   fit is iterated — recompute the vector from the new KO set, re-project, re-fit
   — until no call changes or ``iter_num`` rounds elapse. If fewer than
   ``min_cells`` cells are left KO, the guide's cells are called ``"NP"``.
   ``normalmixEM`` draws its starting weights at random, and ``RunMixscape``
   reseeds R's generator with ``set.seed(1)`` before every fit; truecell draws
   the same numbers from a copy of R's generator, so the fit, and the
   posteriors, are R's to rounding.

Results are written to ``obj.meta_data`` under Seurat's names: ``mixscape_class``
(``"<gene> KO"`` / ``"<gene> NP"`` / ``nt_class``), which is also set as the active
identity; ``mixscape_class.global`` (``"KO"`` / ``"NP"`` / ``nt_class``); and a
posterior column ``mixscape_class_p_<type>`` (default ``mixscape_class_p_ko``).
Per-gene bookkeeping (DE-gene count, iterations, KO count) is stashed in
``obj.misc["mixscape"]``, along with a ``scores`` frame per gene holding that
gene's perturbation score for its own cells and the NT cells — R keeps the same
thing in the ``Tool(object, "RunMixscape")`` slot, and
:func:`~truecell.plotting.plot_perturb_score` reads it back to draw the density.

**Visualization — :func:`mixscape_lda` (Seurat's ``MixscapeLDA``).** Where
:func:`run_mixscape` asks *which cells are perturbed*, this asks *how do the guide
populations differ from each other and from control*, and answers with one
supervised map on which each guide class forms its own cloud. It reads only the
perturbation signature and the raw guide labels — the KO/NP calls are not used —
so it can follow :func:`calc_perturb_sig` directly. See its docstring for the
per-guide PCA blocks and the discriminant fit over them.

Two deliberate, documented choices differ from a literal reading of R:

* **The mixture is fit on the pooled NT + gene-cell scores**, not the gene cells
  alone, so the non-perturbed component is anchored by the controls — which is the
  entire reason NT cells are carried into the fit. A gene whose cells are almost
  all genuinely perturbed still gets a well-defined NP mode from the NT scores.
* **The perturbation signature is read straight from the assay's ``data`` layer**;
  Seurat's tutorial first runs ``ScaleData`` (centre only) on the ``PRTB`` assay.
  Centring each gene shifts the perturbation vector's two group means by the *same* per-gene
  constant, leaving the vector unchanged, and shifts every projected score by one
  global constant — which the re-fit mixture absorbs. So the KO/NP calls are
  invariant to that centring and it is skipped.
"""
from __future__ import annotations

import warnings
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._utils import drop_columns, drop_meta_columns, ident_name, name_list, named_values


# ----------------------------------------------------------------------
# Public API — perturbation signature
# ----------------------------------------------------------------------


def calc_perturb_sig(
    seurat,
    assay: str = "RNA",
    features: str | list[str] | None = None,
    layer: str = "data",
    labels: str = "gene",
    nt_class: str = "NT",
    split_by: Optional[str] = None,
    num_neighbors: int = 20,
    reduction: str = "pca",
    ndims: int = 15,
    new_assay: str = "PRTB",
):
    """Compute each cell's local perturbation signature (Seurat's ``CalcPerturbSig``).

    Mirrors ``CalcPerturbSig(object, assay, gd.class, nt.cell.class, reduction,
    ndims, num.neighbors, new.assay.name = "PRTB")``. For every cell, its own
    expression is subtracted from the mean expression of its ``num_neighbors``
    nearest non-targeting (NT) control cells, found in the first ``ndims``
    dimensions of ``reduction``. The mean is taken in count space,
    ``log1p(mean(expm1(x)))``, as Seurat's ``PerturbDiff`` takes it. The result
    is stored as a new assay, ready for :func:`run_mixscape`. On the THP-1 screen
    it equals Seurat's ``PRTB`` assay to 1e-15.

    Every cell of the object must be in ``layer`` of ``assay`` and in
    ``reduction``, as in Seurat, which stops otherwise. After a merge an assay may
    hold only some cells: subset the object to the assay's cells first.

    Where the signature came from and each cell's NT neighbours are recorded in
    ``seurat.misc["calc_perturb_sig"][new_assay]``, the record Seurat keeps in
    its command log and ``Tool`` slot. :func:`run_mixscape` and
    :func:`mixscape_lda` read it to compute the signature of a DE gene that is
    not in ``features``.

    Parameters
    ----------
    seurat        : a :class:`~truecell.Truecell` object with a guide-assignment
                    metadata column and a computed ``reduction``.
    assay         : source expression assay (default ``"RNA"``).
    features      : genes to include (default: the assay's variable features, or
                    all features if none are set, as in Seurat).
    layer         : expression layer to difference (default ``"data"``, the
                    log-normalized values).
    labels        : metadata column holding each cell's target-gene / guide class.
    nt_class      : the value in ``labels`` marking non-targeting control cells.
    split_by      : optional metadata column; neighbours are found only within the
                    same group (e.g. replicate), so batch is not mistaken for signal.
                    A group without NT cells raises ``ValueError``.
    num_neighbors : NT neighbours averaged per cell (Seurat default 20). A group
                    with fewer NT cells uses all it has, with a warning; Seurat
                    stops there.
    reduction     : reduction whose embedding defines "nearest" (default ``"pca"``).
    ndims         : leading dimensions of ``reduction`` to use (default 15). More
                    than it has raises ``ValueError``, as Seurat stops.
    new_assay     : name of the perturbation-signature assay to create (default
                    ``"PRTB"``).

    Returns
    -------
    Truecell
        ``seurat``, with the perturbation-signature assay ``new_assay`` attached.
    """
    from .assay5 import create_assay5_object

    src = seurat.assays[assay]
    all_feats, layer_cells = _layer_names(src, layer, "calc_perturb_sig", assay)
    # The object's cells, each found by name in the layer and the reduction: an
    # assay or a reduction may hold other cells, or the same in another order.
    cells = list(seurat.cell_names())
    columns = _positions_of(cells, layer_cells, f"layer {layer!r} of assay {assay!r}")
    if reduction not in seurat.reductions:
        raise KeyError(f"Reduction '{reduction}' not found.")
    rows = _positions_of(cells, seurat.reductions[reduction].cells(),
                         f"reduction {reduction!r}")
    emb = seurat.embeddings(reduction)
    if ndims is not None:
        if not 1 <= ndims <= emb.shape[1]:
            raise ValueError(
                f"calc_perturb_sig cannot use ndims={ndims}: reduction {reduction!r} has "
                f"{emb.shape[1]} dimensions. Pass ndims={emb.shape[1]} or fewer, or "
                "compute more."
            )
        emb = emb[:, :ndims]
    emb = _taken(np.asarray(emb, dtype=float), rows, axis=0)

    if features is None:
        features = list(getattr(src, "variable_features", []) or []) or all_feats
    present = set(all_feats)
    feats = [f for f in dict.fromkeys(name_list(features)) if f in present]
    if not feats:
        raise ValueError("No features selected for the perturbation signature.")
    data = _taken(_layer_rows(src, layer, feats), columns, axis=1)

    labels_vec = named_values(_aligned_meta(seurat, labels, cells))
    nt_class = ident_name(nt_class)
    nt_mask = labels_vec == nt_class
    if not nt_mask.any():
        raise ValueError(
            f"No non-targeting cells: column {labels!r} has no value {nt_class!r}."
        )

    groups = _split_groups(seurat, split_by, cells)
    _check_nt_cells(seurat, split_by, cells, groups, nt_mask, nt_class, num_neighbors)

    signature = np.empty_like(data)
    # Keyed by group number, arrays only, so the record survives as_anndata
    # and write_h5ad (uns takes neither a list of dicts nor None).
    neighbors: dict[str, dict[str, np.ndarray]] = {}
    for gidx in groups:
        nt_local = gidx[nt_mask[gidx]]
        k = int(min(num_neighbors, nt_local.size))
        idx = _nt_neighbor_index(emb, gidx, nt_local, k)
        signature[:, gidx] = _perturb_diff(data, gidx, nt_local, idx)
        neighbors[str(len(neighbors))] = {
            "cells": np.array([cells[i] for i in gidx], dtype=str),
            "nt_cells": np.array([cells[i] for i in nt_local], dtype=str),
            "index": np.asarray(idx, dtype=np.int64),
        }

    prtb = create_assay5_object(
        data=sp.csc_matrix(signature),
        feature_names=list(feats),
        cell_names=list(cells),
    )
    prtb.variable_features = list(feats)
    seurat.assays[new_assay] = prtb
    # What GetMissingPerturb reads back from the command log and Tool slot:
    # where the signature came from and each cell's NT neighbours, so a gene
    # left out here can get its signature later on the same neighbours.
    record = {
        "assay": assay,
        "layer": layer,
        "labels": labels,
        "nt_class": nt_class,
        "split_by": split_by,
        "reduction": reduction,
        "ndims": ndims,
        "num_neighbors": num_neighbors,
        "n_features": len(feats),
        "neighbors": neighbors,
    }
    seurat.misc.setdefault("calc_perturb_sig", {})[new_assay] = {
        k: v for k, v in record.items() if v is not None
    }
    return seurat


# ----------------------------------------------------------------------
# Public API — mixscape classification
# ----------------------------------------------------------------------


def run_mixscape(
    seurat,
    assay: str = "PRTB",
    labels: str = "gene",
    nt_class: str = "NT",
    de_assay: str = "RNA",
    layer: str = "scale.data",
    min_de_genes: int = 5,
    min_cells: int = 5,
    logfc_threshold: float = 0.25,
    min_pct: float = 0.1,
    pval_cutoff: float = 0.05,
    iter_num: int = 10,
    prtb_type: str = "KO",
    new_class: str = "mixscape_class",
    de_test: str = "wilcox",
    seed: int = 1,
    verbose: bool = False,
    split_by: str | None = None,
    fine_mode: bool = False,
    fine_mode_labels: str = "guide_ID",
):
    """Classify perturbed vs. escaping cells per guide (Seurat's ``RunMixscape``).

    Mirrors ``RunMixscape(object, assay = "PRTB", labels = "gene",
    nt.class.name = "NT", de.assay = "RNA", min.de.genes = 5, iter.num = 10,
    prtb.type = "KO")``. Operating on the perturbation signature from
    :func:`calc_perturb_sig`, each target gene's cells are split into knockout
    (``KO``) and non-perturbed (``NP``) by an iterative two-component normal
    mixture over their projection onto the gene's perturbation vector, the
    non-perturbed component pinned at the NT cells' mean and SD as
    ``normalmixEM`` pins it (see the module docstring). NT cells keep their own
    label, ``nt_class``.
    Guides whose cells end up fewer than ``min_cells`` KO are labelled ``"NP"``,
    not ``"<gene> NP"``, as R labels them.

    The object is mutated in place: ``mixscape_class`` (also set as the active
    identity), ``mixscape_class.global``, and ``mixscape_class_p_<type>`` metadata
    columns are written, and per-gene bookkeeping is stashed in
    ``obj.misc["mixscape"]``. The posterior is NaN, where Seurat writes 0, for
    cells no mixture was fit to: the NT cells, and guides with too few cells or
    DE genes. Any DE gene the ``assay`` signature does not hold
    yet is added to it, computed on :func:`calc_perturb_sig`'s NT neighbours, as
    ``RunMixscape`` adds it through ``GetMissingPerturb``. The new rows follow
    the old ones, guide by guide in the order guides first appear in ``labels``.
    Other layers, such as a ``scale.data`` over the variable features, are kept
    as they were.

    Parameters
    ----------
    seurat          : a :class:`~truecell.Truecell` object carrying the ``assay``
                      perturbation signature and a ``labels`` guide column.
    assay           : perturbation-signature assay (default ``"PRTB"``).
    labels          : metadata column of per-cell target-gene / guide class.
    nt_class        : value in ``labels`` marking non-targeting controls.
    de_assay        : assay used for the gene-vs-NT differential expression
                      (default ``"RNA"``).
    layer           : ``"scale.data"`` (default) scales each target gene's DE
                      genes over its cells and the NT cells before the
                      mixture, as RunMixscape's ``slot = "scale.data"`` does;
                      ``"data"`` projects the signature unscaled. Both read the
                      signature's data layer, never a stored scale.data.
    min_de_genes    : a gene needs at least this many DE genes to be testable;
                      otherwise all its cells are NP (Seurat default 5).
    min_cells       : a gene needs at least this many cells; otherwise NP. Also
                      the fewest KO cells a mixture round may leave: below it,
                      the cells still KO going into the round become ``"NP"``.
    logfc_threshold : ``|avg_log2FC|`` DE cutoff passed to ``find_markers`` (0.25).
    min_pct         : ``min.pct`` DE cutoff passed to ``find_markers`` (0.1, the
                      value ``RunMixscape``'s ``TopDEGenesMixscape`` fixes).
    pval_cutoff     : adjusted-p cutoff a DE gene must clear (0.05).
    iter_num        : maximum mixture-refinement rounds per gene (Seurat 10).
    prtb_type       : label for the perturbed class (default ``"KO"``; use e.g.
                      ``"KD"`` for a knock-down screen). Also names the posterior
                      column ``mixscape_class_p_<type>``.
    new_class       : base name for the output columns / identity
                      (default ``"mixscape_class"``).
    de_test         : ``find_markers`` test for the gene-vs-NT DE (default
                      ``"wilcox"``).
    seed            : seed for the copy of R's generator that draws each
                      mixture's starting weights. Every fit starts from it
                      afresh, as ``RunMixscape`` reseeds with ``set.seed(1)``
                      (through ``WhichCells``) before each; the default 1
                      gives R's numbers.
    verbose         : print each gene's DE-gene count and final KO count.
    split_by        : metadata column of cell types or replicates. Each is classified by
                      itself: its cells against its own NT cells, with its own DE genes.
                      In a group without NT cells every cell is NP, as in Seurat, with a
                      warning. Give :func:`calc_perturb_sig` the same ``split_by``.
    fine_mode       : look for DE genes guide by guide, and use those of all the target
                      gene's guides together. It finds more when some of the guides do
                      not work.
    fine_mode_labels : with ``fine_mode``, the metadata column that says which guide each
                      cell has (``labels`` says which gene the guide targets).

    Returns
    -------
    Truecell
        ``seurat``, with the ``mixscape_class`` classification and identity.

    Raises
    ------
    ValueError
        If a cell has no value in ``labels``, as Seurat stops. If ``de_assay`` was
        never normalised or its layers are split; Seurat hides that error and
        calls every cell non-perturbed.
    """
    if layer not in ("data", "scale.data"):
        raise ValueError(
            f"layer must be 'data' or 'scale.data', not {layer!r}: both read the "
            "signature's data layer, and 'scale.data' scales it first."
        )
    # RunMixscape reads the data layer whatever `slot` says; slot = "scale.data"
    # only decides whether ScaleData runs on each gene's DE genes first.
    _, cells = _layer_names(seurat.assays[assay], "data", "run_mixscape", assay)

    labels_vec = named_values(_filled_meta(seurat, labels, cells))
    nt_class = ident_name(nt_class)
    nt_idx = np.where(labels_vec == nt_class)[0]
    if nt_idx.size == 0:
        raise ValueError(
            f"No non-targeting cells: column {labels!r} has no value {nt_class!r}."
        )

    genes = sorted(
        {g for g in labels_vec.tolist() if isinstance(g, str) and g != nt_class}
    )
    if not genes:
        raise ValueError(f"No target genes to test in column {labels!r}.")

    groups = _split_groups(seurat, split_by, cells)
    names = [None] if split_by is None else [
        ident_name(v) for v in pd.unique(_aligned_meta(seurat, split_by, cells))]
    guides = _aligned_meta(seurat, fine_mode_labels, cells) if fine_mode else None

    n_cells = len(cells)
    mixscape_class = np.array(
        [str(x) for x in labels_vec], dtype=object
    )                                                # NT keeps its label; genes filled below
    global_class = np.where(labels_vec == nt_class, nt_class, "NP").astype(object)
    p_prtb = np.full(n_cells, np.nan, dtype=float)
    # What is known of each target gene in each group, by (group, gene), in Seurat's order.
    found: dict[tuple, dict[str, Any]] = {}
    no_controls = []
    for name, own in zip(names, groups):
        nt_local = own[labels_vec[own] == nt_class]
        present = [g for g in dict.fromkeys(labels_vec[own].tolist())
                   if isinstance(g, str) and g != nt_class]
        if present and not nt_local.size:
            no_controls.append(f"{split_by} {name!r}")
        for gene in present:
            found[name, gene] = {"nt": nt_local, "cells": own[labels_vec[own] == gene],
                                 "n_de": 0, "de": []}
    if no_controls:
        warnings.warn(
            f"No {nt_class!r} cells in {', '.join(no_controls)}, so there is nothing to compare "
            "the cells there with. They are all called non-perturbed, as in Seurat.",
            stacklevel=2)

    # find_markers reads the active identity, so drive the gene-vs-NT DE off the
    # guide labels — restored afterwards.
    saved_ident = seurat.idents
    try:
        # Pass 1, as RunMixscape: every guide's DE genes first, a guide with
        # fewer than min_de_genes keeping none.
        for (_, gene), info in found.items():
            if info["cells"].size < min_cells or not info["nt"].size:
                continue
            sets = [info["cells"]]
            if guides is not None:
                mine = guides[info["cells"]]
                sets = [info["cells"][mine == g] for g in pd.unique(mine)
                        if not pd.isna(g) and g != nt_class]
            de: dict[str, None] = {}
            for tested in sets:
                compared = np.full(n_cells, "not compared", dtype=object)
                compared[info["nt"]], compared[tested] = nt_class, gene
                # By name: the assay need not hold every cell, nor in the object's order.
                seurat.idents = pd.Series(compared, index=cells).reindex(seurat.cell_names())
                de.update(dict.fromkeys(_de_genes(
                    seurat, gene, nt_class, de_assay, de_test,
                    logfc_threshold, min_pct, pval_cutoff)))
            info["n_de"] = len(de)
            info["de"] = list(de) if len(de) >= min_de_genes else []
    finally:
        seurat.idents = saved_ident

    # GetMissingPerturb: a DE gene the signature does not hold yet gets its
    # signature computed now, on calc_perturb_sig's neighbours, and the assay
    # keeps it — RunMixscape returns the object with PRTB extended.
    wanted = list(dict.fromkeys(f for info in found.values() for f in info["de"]))
    new_feats, new_rows = _get_missing_perturb(seurat, assay, wanted)
    if new_feats:
        seurat.assays[assay] = _with_extra_rows(seurat.assays[assay], new_feats, new_rows)
    # Only the rows some guide uses are read, densified once.
    sig = _layer_rows(seurat.assays[assay], "data", wanted)
    sig_feat_idx = {f: i for i, f in enumerate(wanted)}

    for (name, gene), info in found.items():
        gene_local, de_genes = info["cells"], info["de"]
        where = gene if name is None else f"{gene} in {name}"
        info.update(n_iter=0, n_ko=0, scores=None)
        if gene_local.size < min_cells or not de_genes:
            _assign(mixscape_class, global_class, gene_local, gene, "NP", prtb_type)
            if verbose:
                print(f"[mixscape] {where}: " + (
                    f"{gene_local.size} cells < min_cells" if gene_local.size < min_cells
                    else f"{info['n_de']} DE genes < min") + " → NP")
            continue

        state, post, n_iter, score = _mixscape_em(
            sig, [sig_feat_idx[g] for g in de_genes], info["nt"], gene_local, iter_num,
            min_cells, seed, scale=layer == "scale.data",
        )
        info["n_iter"], info["n_ko"] = n_iter, int((state == "KO").sum())
        # R's gv data.frame: one `pvec` column plus the guide-label column,
        # indexed by cell — what PlotPerturbScore reads back out.
        if score is not None:
            both = np.concatenate([info["nt"], gene_local])
            info["scores"] = pd.DataFrame(
                {"pvec": score, labels: [nt_class] * info["nt"].size + [gene] * gene_local.size},
                index=[cells[i] for i in both])

        for pos, cell in enumerate(gene_local):
            if state[pos] == "KO":
                mixscape_class[cell] = f"{gene} {prtb_type}"
                global_class[cell] = prtb_type
            else:
                # "NP" alone when too few cells stayed KO, as R labels them.
                mixscape_class[cell] = "NP" if state[pos] == "NP" else f"{gene} NP"
                global_class[cell] = "NP"
            p_prtb[cell] = post[pos]
        if verbose:
            print(
                f"[mixscape] {where}: {len(de_genes)} DE genes, "
                f"{info['n_ko']}/{gene_local.size} {prtb_type} in {n_iter} iters"
            )
    bookkeeping = {gene: _over_groups({name: info for (name, g), info in found.items()
                                       if g == gene}, split_by) for gene in genes}

    target = seurat.cell_names()

    def put(col, values):
        seurat.meta_data[col] = (
            pd.Series(list(values), index=cells).reindex(target).values
        )

    put(new_class, mixscape_class)
    put(f"{new_class}.global", global_class)
    # The posterior of an earlier call, of another type, does not go with these classes.
    types = {"KO", "KD", *(e.get("prtb_type", "KO") for e in seurat.misc.get("mixscape", {}).values())}
    drop_columns(seurat.meta_data, [f"{new_class}_p_{t.lower()}" for t in types])
    put(f"{new_class}_p_{prtb_type.lower()}", p_prtb)
    seurat.idents = list(
        pd.Series(list(mixscape_class), index=cells).reindex(target).values
    )
    seurat.misc.setdefault("mixscape", {})[assay] = {
        "genes": bookkeeping,
        "nt_class": nt_class,
        "prtb_type": prtb_type,
    }
    return seurat


# ----------------------------------------------------------------------
# Public API — LDA visualization of perturbation classes
# ----------------------------------------------------------------------


def mixscape_lda(
    seurat,
    labels: str = "gene",
    nt_class: str = "NT",
    assay: str = "PRTB",
    de_assay: str = "RNA",
    layer: str = "data",
    npcs: int = 10,
    logfc_threshold: float = 0.25,
    min_pct: float = 0.1,
    pval_cutoff: float = 0.05,
    de_test: str = "wilcox",
    reduction_name: str = "lda",
    reduction_key: str = "LDA_",
    scale_max: float = 10.0,
    seed: int = 42,
    verbose: bool = False,
):
    """Linear-discriminant projection that separates the guide classes (Seurat's ``MixscapeLDA``).

    Mirrors ``MixscapeLDA(object, pc.assay = "PRTB", labels = "gene",
    nt.class.name = "NT", npcs = 10)``, which asks a complementary question to
    :func:`run_mixscape`: not *which cells are perturbed* but *how do the whole
    guide populations differ from one another and from control*. It builds a
    single supervised 2-D-ish map on which every guide class (and NT) forms its
    own cloud, the classic mixscape LDA plot. The only prerequisite is a
    perturbation-signature assay from :func:`calc_perturb_sig`; the mixscape KO/NP
    calls are **not** used — cells are grouped by their raw guide label.

    The construction (Seurat's ``PrepLDA`` → ``RunLDA``):

    1. **Per-guide feature blocks.** For each target gene, its cells are tested
       against NT (on ``de_assay``) to find that guide's response genes; a guide
       with fewer than ``npcs + 1`` such genes is dropped (it cannot support
       ``npcs`` components). A response gene the signature does not hold is
       computed on :func:`calc_perturb_sig`'s NT neighbours, as ``PrepLDA``'s
       ``GetMissingPerturb`` does; like ``PrepLDA``, which extends only its own
       copy of the object, the ``assay`` is left unchanged. Restricted to those
       genes on the perturbation-signature
       ``assay``, a PCA is fit on that guide's cells **plus** the NT cells, and then
       **every** cell in the dataset is projected onto that guide's ``npcs``-dim
       subspace. Each surviving guide thus contributes ``npcs`` columns describing
       where all cells fall along *its* perturbation axes.
    2. **One LDA over the concatenation.** The per-guide blocks are stacked side by
       side into one cell × (guides · ``npcs``) matrix and a single linear
       discriminant analysis (``sklearn`` ``LinearDiscriminantAnalysis``) is fit
       with the guide label as the class — finding the ``n_classes − 1`` directions
       that best separate the guide populations (including NT). The discriminant
       scores are stored as a reduction (default ``"lda"``, key ``"LDA_"``), and
       the per-cell class assignment and posteriors are written to metadata
       (``lda_assignments`` and ``LDAP_<class>``).

    Two choices differ from a literal reading of R, both documented:

    * **The per-guide subspace is read from the signature's ``data`` layer, scaled
      against the guide-plus-NT reference**, in place of Seurat's ``ScaleData`` →
      ``RunPCA`` → ``ProjectCellEmbeddings`` chain. The composition is the same map:
      centre/scale each response gene by the reference cells' mean and SD (clipped
      at ``+scale_max`` only, as R does), project through the reference's
      uncentred-PCA loadings. On the THP-1 screen, run end to end from the
      counts, every one of the 20,729 assignments is Seurat 6.0.1's ``MixscapeLDA``
      (on Seurat 5.5.1, 2 cells differ, the 2 where 5.5.1 and 6.0.1 themselves
      differ); the posteriors agreed to 1e-10 when this was ported (2f688d6, 19
      Dec), which later runs, writing labels only, have not re-measured.
    * **The leave-one-out CV posterior** (MASS ``lda(..., CV = TRUE)``) that Seurat
      stashes in ``misc`` is not computed; only the resubstitution assignment and
      posterior are kept, which is all the plot and the metadata columns use.

    Parameters
    ----------
    seurat          : a :class:`~truecell.Truecell` object carrying the ``assay``
                      perturbation signature (from :func:`calc_perturb_sig`) and a
                      ``labels`` guide column.
    labels          : metadata column of per-cell target-gene / guide class.
    nt_class        : value in ``labels`` marking non-targeting controls.
    assay           : perturbation-signature assay projected for the LDA features
                      (default ``"PRTB"``).
    de_assay        : assay for the per-guide guide-vs-NT differential expression
                      (default ``"RNA"``).
    layer           : signature layer to project (default ``"data"``).
    npcs            : per-guide PCA components (Seurat default 10); a guide needs at
                      least ``npcs + 1`` DE genes to contribute.
    logfc_threshold : ``|avg_log2FC|`` DE cutoff passed to ``find_markers`` (0.25).
    min_pct         : ``min.pct`` DE cutoff passed to ``find_markers`` (0.1, as in
                      Seurat's ``TopDEGenesMixscape``).
    pval_cutoff     : adjusted-p cutoff a DE gene must clear (0.05).
    de_test         : ``find_markers`` test for the guide-vs-NT DE (``"wilcox"``).
    reduction_name  : key under which the LDA reduction is stored (default
                      ``"lda"``).
    reduction_key   : prefix for the discriminant dimension names (``"LDA_"``).
    scale_max       : clip scaled values at ``+scale_max`` (upper tail only)
                      before PCA, matching Seurat's ``ScaleData`` (default 10;
                      ``None`` to disable).
    seed            : seeds the per-guide truncated SVD's start vector
                      (determinism).
    verbose         : print each guide's DE-gene count and whether it contributed.

    Returns
    -------
    Truecell
        ``seurat``, with the ``reduction_name`` LDA reduction and the
        ``lda_assignments`` / ``LDAP_<class>`` metadata columns. ``LDAP_`` columns
        of an earlier call are removed.

    Raises
    ------
    ValueError
        If a cell has no value in ``labels``, as Seurat stops, or if ``de_assay``
        was never normalised or its layers are split.
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    have, cells = _layer_names(seurat.assays[assay], layer, "mixscape_lda", assay)

    labels_vec = named_values(_filled_meta(seurat, labels, cells))
    nt_class = ident_name(nt_class)
    nt_idx = np.where(labels_vec == nt_class)[0]
    if nt_idx.size == 0:
        raise ValueError(
            f"No non-targeting cells: column {labels!r} has no value {nt_class!r}."
        )

    genes = sorted(
        {g for g in labels_vec.tolist() if isinstance(g, str) and g != nt_class}
    )
    if not genes:
        raise ValueError(f"No target genes to test in column {labels!r}.")

    blocks: list[np.ndarray] = []
    feat_names: list[str] = []
    genes_used: list[str] = []
    gene_sets: dict[str, list[str]] = {}

    # find_markers reads the active identity — drive the guide-vs-NT DE off the
    # guide labels, restored afterwards.
    saved_ident = seurat.idents
    # By name: the assay need not hold every cell, nor in the object's order.
    seurat.idents = pd.Series(labels_vec, index=cells).reindex(seurat.cell_names())
    try:
        for gene in genes:
            gene_sets[gene] = _de_genes(
                seurat, gene, nt_class, de_assay, de_test,
                logfc_threshold, min_pct, pval_cutoff,
            )
    finally:
        seurat.idents = saved_ident

    # PrepLDA's GetMissingPerturb: the guides' DE genes the signature lacks are
    # computed on calc_perturb_sig's neighbours. PrepLDA extends only its own
    # copy of the object, so the assay is left as it was here too.
    used = {g: gs for g, gs in gene_sets.items() if len(gs) >= npcs + 1}
    order = list(dict.fromkeys(g for g in labels_vec.tolist() if g in used))
    wanted = list(dict.fromkeys(f for g in order for f in used[g]))
    if layer != "data" and any(f not in set(have) for f in wanted):
        raise ValueError(
            f"Layer {layer!r} lacks some DE genes; only the data layer can be "
            "extended with their signature."
        )
    new_feats, new_rows = _get_missing_perturb(seurat, assay, wanted)
    have_set = set(have)
    old = [f for f in wanted if f in have_set]
    sig = np.vstack([_layer_rows(seurat.assays[assay], layer, old), new_rows])
    sig_feat_idx = {f: i for i, f in enumerate(old + new_feats)}

    for gene in genes:
        gene_local = np.where(labels_vec == gene)[0]
        de_genes = gene_sets[gene]
        if gene not in used:
            if verbose:
                print(
                    f"[mixscape_lda] {gene}: {len(de_genes)} DE genes "
                    f"< npcs+1={npcs + 1} → skipped"
                )
            continue
        de_rows = [sig_feat_idx[g] for g in de_genes]
        block = _lda_guide_block(
            sig, de_rows, nt_idx, gene_local, npcs, scale_max, seed,
        )
        blocks.append(block)
        feat_names.extend(f"{gene}_PC_{k + 1}" for k in range(block.shape[1]))
        genes_used.append(gene)
        if verbose:
            print(
                f"[mixscape_lda] {gene}: {len(de_genes)} DE genes → "
                f"{block.shape[1]} PCs"
            )

    if not blocks:
        raise ValueError(
            f"No guide reached npcs+1={npcs + 1} DE genes; lower `npcs` or the DE "
            f"thresholds."
        )

    features = np.hstack(blocks)                     # cells × (guides · npcs)
    y = np.array([str(v) for v in labels_vec], dtype=object)
    n_comp = min(len(set(y.tolist())) - 1, features.shape[1])

    lda = LinearDiscriminantAnalysis(n_components=n_comp)
    lda.fit(features, y)
    embeddings, scale, posterior = _as_mass_scales(lda.transform(features), y, lda.classes_)
    loadings = np.asarray(lda.scalings_)[:, :n_comp] / scale
    assignments = lda.classes_[posterior.argmax(axis=1)]
    classes = [str(c) for c in lda.classes_]

    from .dimreduc import DimReduc, store_reduction

    dr = DimReduc(
        cell_embeddings=embeddings,
        cell_names=list(cells),
        feature_loadings=loadings,
        feature_names=list(feat_names),
        assay_used=assay,
        key=reduction_key,
        misc={
            "assignments": list(assignments),
            "posterior": posterior,
            "classes": classes,
            "genes_used": genes_used,
            "npcs": npcs,
        },
    )
    store_reduction(seurat, reduction_name, dr)

    target = seurat.cell_names()

    def put(col, values):
        seurat.meta_data[col] = (
            pd.Series(list(values), index=cells).reindex(target).values
        )

    put("lda_assignments", assignments)
    drop_meta_columns(seurat, "LDAP_")          # an earlier call's classes
    for j, cls in enumerate(classes):
        put(f"LDAP_{cls}", posterior[:, j])
    return seurat


# ----------------------------------------------------------------------
# Internals
# ----------------------------------------------------------------------


def _dense(mat) -> np.ndarray:
    if sp.issparse(mat):
        return np.asarray(mat.toarray(), dtype=float)
    return np.asarray(mat, dtype=float)


def _aligned_meta(seurat, column: str, cells) -> np.ndarray:
    """The metadata ``column`` as an array aligned to the assay's ``cells``."""
    if column not in seurat.meta_data.columns:
        raise KeyError(f"Metadata column {column!r} not found.")
    return seurat.meta_data[column].reindex(cells).to_numpy()


def _filled_meta(seurat, column: str, cells) -> np.ndarray:
    """:func:`_aligned_meta`, for a column that must have a value for every cell."""
    vals = _aligned_meta(seurat, column, cells)
    blank = pd.isna(vals)
    if blank.any():
        raise ValueError(
            f"Metadata column {column!r} has no value for {int(blank.sum())} of the "
            f"{len(cells)} cells, as Seurat finds too (\"Cannot find the following identities "
            "in the object: NA\"). Fill it in, or keep the cells that have one: "
            f"obj.subset(cells=list(obj.meta_data.index[obj.meta_data[{column!r}].notna()]))."
        )
    return vals


def _positions_of(cells, names, where: str) -> np.ndarray:
    """Where each of ``cells`` is in ``names``; stops if one is not there.

    Seurat reads every cell of the object by name and stops with "subscript out
    of bounds" when one is missing, which after a merge is an assay only some
    objects had.
    """
    at = {c: i for i, c in enumerate(names)}
    lacking = [c for c in cells if c not in at]
    if lacking:
        raise ValueError(
            f"calc_perturb_sig needs every cell of the object in {where}, as Seurat's "
            f"CalcPerturbSig does. It lacks {len(lacking)} of the {len(cells)}: "
            f"{lacking[:3]}. Subset the object to the cells it has first."
        )
    return np.array([at[c] for c in cells], dtype=np.int64)


def _taken(matrix: np.ndarray, positions: np.ndarray, axis: int) -> np.ndarray:
    """``matrix`` at ``positions`` along ``axis``, not copied when that is all of it."""
    if np.array_equal(positions, np.arange(matrix.shape[axis])):
        return matrix
    return np.take(matrix, positions, axis=axis)


def _split_groups(seurat, split_by: Optional[str], cells) -> list[np.ndarray]:
    """Index groups of cells to process independently (one group if no split)."""
    n = len(cells)
    if split_by is None:
        return [np.arange(n)]
    # A cell with no value would be in no group, and its signature left unset.
    vals = _filled_meta(seurat, split_by, cells)
    groups = []
    for level in pd.unique(vals):
        groups.append(np.where(vals == level)[0])
    return groups


def _check_nt_cells(seurat, split_by, cells, groups, nt_mask, nt_class, num_neighbors) -> None:
    """Stop when a group has no NT cells; warn when one has fewer than ``num_neighbors``.

    Seurat stops at both: "Cannot find more nearest neighbours than there are points".
    """
    values = None if split_by is None else _aligned_meta(seurat, split_by, cells)
    few = []
    for gidx in groups:
        name = "the object" if values is None else f"{split_by} {ident_name(values[gidx[0]])!r}"
        n_nt = int(nt_mask[gidx].sum())
        if n_nt == 0:
            raise ValueError(
                f"calc_perturb_sig: {name} has no {nt_class!r} cells, so its {gidx.size} "
                "cells have no controls to be compared with. Leave them out, or use "
                "split_by=None to take the controls from the whole object."
            )
        if n_nt < num_neighbors:
            few.append(f"{name} has {n_nt}")
    if few:
        warnings.warn(
            f"Fewer {nt_class!r} cells than num_neighbors ({num_neighbors}): "
            f"{', '.join(few)}. All of them are averaged for every cell there, which "
            "makes the signature noisier and can call unaffected cells perturbed.",
            stacklevel=3,
        )


def _layer_names(assay_obj, layer: str, needed_by: str = "Mixscape",
                 assay: str | None = None):
    """``(feature_names, cell_names)`` of a layer, the layer's own.

    ``scale.data`` holds only the genes that were scaled, in the order they were
    asked for, on a v3 assay as on a v5 one: the assay's list named other genes'
    rows there (#296).
    """
    from .markers import _get_expression_layer

    _, feats, cells = _get_expression_layer(assay_obj, layer, needed_by, assay)
    return list(feats), cells


def _layer_rows(assay_obj, layer: str, rows: Sequence[str]) -> np.ndarray:
    """Dense ``len(rows) × cells`` slice of a layer, subset before densifying."""
    from .markers import _get_expression_layer

    mat, feats, _ = _get_expression_layer(assay_obj, layer, "Mixscape")
    pos = {f: i for i, f in enumerate(feats)}
    missing = [f for f in rows if f not in pos]
    if missing:
        raise KeyError(
            f"{len(missing)} features not in layer {layer!r}: {missing[:5]}"
        )
    return _dense(mat[[pos[f] for f in rows], :])


def _nt_neighbor_index(emb, gidx, nt_local, k) -> np.ndarray:
    """Each cell's ``k`` nearest NT cells: ``|gidx| × k`` indices into ``nt_local``.

    Seurat's ``NNHelper(method = "rann")`` is an exact Euclidean search, as is
    this; on the THP-1 screen the two return the same neighbour sets.
    """
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k).fit(emb[nt_local])
    _, idx = nn.kneighbors(emb[gidx])
    return idx


def _perturb_diff(data, gidx, nt_local, idx) -> np.ndarray:
    """Seurat's ``PerturbDiff``: the local perturbation signature of ``gidx``.

    ``data`` is the log-normalised source (features × all cells). Each cell's NT
    neighbours are averaged in **count space** — ``log1p(mean(expm1(x)))`` —
    and the cell's own value is subtracted **from** that average, so a gene a
    knockout lowers comes out positive. A ``features × |gidx|`` matrix.
    """
    n_q, k = idx.shape
    # R's model.matrix: one column per query cell, 1 at each of its neighbours,
    # divided by the column sum.
    w = sp.csc_matrix(
        (np.ones(idx.size), (idx.ravel(), np.repeat(np.arange(n_q), k))),
        shape=(nt_local.size, n_q),
    )
    w = w.multiply(1.0 / np.asarray(w.sum(axis=0)).ravel()).tocsc()
    new_expr = np.asarray((w.T @ np.expm1(data[:, nt_local]).T).T)
    return np.log1p(new_expr) - data[:, gidx]


def _get_missing_perturb(seurat, assay: str, features: Sequence[str]):
    """Seurat's ``GetMissingPerturb``: signature rows for ``features`` not yet in ``assay``.

    Recomputes each missing gene's perturbation signature from the source
    assay and layer ``calc_perturb_sig`` used, on the NT neighbours it stored,
    so the new rows are what the signature would have held had the gene been
    included from the start. Returns ``(new_features, rows)`` with ``rows``
    aligned to the signature assay's cells; both are empty when nothing is
    missing.
    """
    have, cells = _layer_names(seurat.assays[assay], "data")
    have_set = set(have)
    new_feats = list(dict.fromkeys(f for f in features if f not in have_set))
    if not new_feats:
        return [], np.empty((0, len(cells)))
    info = seurat.misc.get("calc_perturb_sig", {}).get(assay)
    if not info or "neighbors" not in info:
        raise ValueError(
            f"{len(new_feats)} DE genes are not in the {assay!r} signature, and "
            f"there is no record of the calc_perturb_sig run that made {assay!r} "
            "to compute them from. Re-run calc_perturb_sig(new_assay="
            f"{assay!r}) with this version of truecell."
        )
    src = seurat.assays[info["assay"]]
    _, src_cells = _layer_names(src, info["layer"], assay=info["assay"])
    data = _layer_rows(src, info["layer"], new_feats)
    col = {c: i for i, c in enumerate(src_cells)}
    out = np.full((len(new_feats), len(src_cells)), np.nan)
    for grp in info["neighbors"].values():
        # A subset since then may have dropped cells; the others keep their neighbours.
        here = np.array([c in col for c in grp["cells"]], dtype=bool)
        gidx = np.array([col[c] for c in grp["cells"][here]], dtype=int)
        used, index = np.unique(np.asarray(grp["index"])[here], return_inverse=True)
        nt_cells = grp["nt_cells"][used]
        gone = [str(c) for c in nt_cells if c not in col]
        if gone:
            raise ValueError(
                f"{len(new_feats)} DE genes are not in the {assay!r} signature, and "
                f"{len(gone)} of the {len(used)} non-targeting cells they are to be "
                f"computed from are no longer in the object, e.g. {', '.join(gone[:3])}. "
                f"Re-run calc_perturb_sig(new_assay={assay!r}) on it."
            )
        nt_local = np.array([col[c] for c in nt_cells], dtype=int)
        out[:, gidx] = _perturb_diff(data, gidx, nt_local, index.reshape(-1, grp["index"].shape[1]))
    if len(info["neighbors"]) and np.isnan(out[:, [col[c] for c in cells]]).all(axis=0).any():
        raise ValueError(
            f"The object has cells that calc_perturb_sig did not see when it made {assay!r}. "
            f"Re-run calc_perturb_sig(new_assay={assay!r}) on it."
        )
    rows = out[:, [col[c] for c in cells]]
    return new_feats, rows


def _with_extra_rows(assay_obj, new_feats, rows):
    """A copy of a signature assay whose ``data`` layer has ``rows`` appended.

    Other layers keep their own span: the tutorial's ``scale.data`` stays on
    the 2,000 variable features, as ``GetMissingPerturb`` keeps it.
    """
    from .assay5 import Assay5

    if not isinstance(assay_obj, Assay5):
        raise TypeError("The perturbation-signature assay must be an Assay5.")
    old_feats, _ = _layer_names(assay_obj, "data")
    data = assay_obj.layers["data"]
    stacked = (
        sp.vstack([sp.csc_matrix(data), sp.csc_matrix(rows)]).tocsc()
        if sp.issparse(data) else np.vstack([np.asarray(data), rows])
    )
    all_feats = list(assay_obj._all_feature_names) + [
        f for f in new_feats if f not in set(assay_obj._all_feature_names)
    ]
    layers = dict(assay_obj.layers)
    layers["data"] = stacked
    layer_features = {k: list(v) for k, v in assay_obj._layer_features.items()}
    layer_features["data"] = list(old_feats) + list(new_feats)
    new = Assay5(
        layers=layers,
        feature_names=all_feats,
        cell_names=list(assay_obj._all_cell_names),
        assay_orig=assay_obj.assay_orig,
        meta_data=assay_obj.meta_data.reindex(all_feats),
        misc=dict(assay_obj.misc),
        key=assay_obj._key,
        default=assay_obj.default,
        layer_features=layer_features,
        layer_cells={k: list(v) for k, v in assay_obj._layer_cells.items()},
    )
    new._var_features = list(assay_obj._var_features)
    new._scaled_features = list(assay_obj._scaled_features)
    new._split_stems = dict(assay_obj._split_stems)
    return new


def _de_genes(
    seurat, gene, nt_class, de_assay, de_test,
    logfc_threshold, min_pct, pval_cutoff,
):
    """DE genes between ``gene`` cells and NT cells (Seurat's ``TopDEGenesMixscape``).

    Every gene that passes is returned, in ``find_markers`` order, whether or
    not the signature assay holds it yet: the caller fills the gaps with
    :func:`_get_missing_perturb`, as ``RunMixscape`` and ``PrepLDA`` call
    ``GetMissingPerturb``.
    """
    from .markers import TooFewCellsError, _check_layers_present, find_markers

    try:
        _check_layers_present(seurat.assays[de_assay], de_assay, de_test, None, "data")
    except ValueError as e:
        # Seurat's TopDEGenesMixscape hides this in a tryCatch and finds no genes,
        # so every cell is called non-perturbed.
        raise ValueError(
            f"Mixscape's DE step cannot read de_assay={de_assay!r}: it needs whole "
            f"(not split) counts and log-normalised data layers. Run "
            f"normalize_data(obj, assay={de_assay!r}) first, joining split layers before that."
        ) from e

    try:
        res = find_markers(
            seurat,
            ident_1=gene,
            ident_2=nt_class,
            assay=de_assay,
            test_use=de_test,
            logfc_threshold=logfc_threshold,
            min_pct=min_pct,
        )
    except TooFewCellsError:
        return []  # a guide with one or two cells: TopDEGenesMixscape finds no genes
    if res.empty or "p_val_adj" not in res.columns:
        return []
    return list(res.index[res["p_val_adj"] < pval_cutoff])


def _scale_rows(mat, scale_max: float = 10.0) -> np.ndarray:
    """Seurat's ``ScaleData`` on a matrix, row by row.

    Each row is centred and divided by its standard deviation with n - 1 in the
    denominator, then clipped at ``scale_max`` from above only. A constant row
    comes back as zeros.
    """
    mat = np.asarray(mat, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (mat - mat.mean(axis=1, keepdims=True)) / mat.std(axis=1, ddof=1, keepdims=True)
    out[~np.isfinite(out)] = 0.0
    out[mat.max(axis=1) == mat.min(axis=1)] = 0.0        # its SD can round to 1e-16
    return np.minimum(out, scale_max)


class _RRandom:
    """R's default generator (Mersenne Twister, Inversion), after ``set.seed(seed)``.

    ``normalmixEM`` draws its starting weights with ``runif``, so R's mixture
    depends on the generator's state. In ``RunMixscape`` that state is the same
    for every fit: each round calls ``WhichCells``, whose ``seed = 1`` runs
    ``set.seed(1)``, just before ``normalmixEM``. Seeding is R's (the seed scrambled through the 69069
    congruential generator, as in :func:`truecell.clustering._r_sample_index`);
    ``runif``, ``rnorm`` and ``rexp`` are R's ``unif_rand``, ``norm_rand``
    (inversion) and ``exp_rand``.
    """

    _Q = (
        0.6931471805599453, 0.9333736875190459, 0.9888777961838675,
        0.9984959252914960040, 0.9998292811061389, 0.9999833164100727,
        0.9999985508193485, 0.9999998906925558, 0.9999999924734159,
        0.9999999995283275, 0.9999999999728814, 0.9999999999985598,
        0.9999999999999289, 0.9999999999999968, 0.9999999999999999,
        1.0,
    )

    def __init__(self, seed: int):
        s = int(seed) & 0xFFFFFFFF
        for _ in range(50):
            s = (69069 * s + 1) & 0xFFFFFFFF
        s = (69069 * s + 1) & 0xFFFFFFFF          # the stream position, reset by R
        key = np.empty(624, dtype=np.uint32)
        for k in range(624):
            s = (69069 * s + 1) & 0xFFFFFFFF
            key[k] = s
        self._gen = np.random.MT19937()
        self._gen.state = {"bit_generator": "MT19937", "state": {"key": key, "pos": 624}}

    def _unif(self) -> float:
        u = float(self._gen.random_raw()) * 2.3283064365386963e-10
        return u if u > 0.0 else 0.5 * 2.328306437080797e-10

    def uniform(self, low=0.0, high=1.0, size=1) -> np.ndarray:
        low = np.broadcast_to(np.asarray(low, dtype=float), (size,))
        high = np.broadcast_to(np.asarray(high, dtype=float), (size,))
        return np.array([lo + (hi - lo) * self._unif() for lo, hi in zip(low, high)])

    def normal(self, mean, sd) -> np.ndarray:
        from scipy.special import ndtri

        out = []
        for m, s in zip(np.atleast_1d(mean), np.atleast_1d(sd)):
            big = 134217728
            u = int(big * self._unif()) + self._unif()
            out.append(m + s * float(ndtri(u / big)))
        return np.array(out)

    def exponential(self, scale) -> np.ndarray:
        return np.array([self._exp_rand() * sc for sc in np.atleast_1d(scale)])

    def _exp_rand(self) -> float:
        q = self._Q
        a = 0.0
        u = self._unif()
        while u <= 0.0 or u >= 1.0:
            u = self._unif()
        while True:
            u += u
            if u > 1.0:
                break
            a += q[0]
        u -= 1.0
        if u <= q[0]:
            return a + u
        i = 0
        umin = self._unif()
        while True:
            ustar = self._unif()
            umin = min(umin, ustar)
            i += 1
            if u <= q[i]:
                break
        return a + umin * q[0]


def _normpost(x, mu, sigma, lam):
    """mixtools' ``normpost``: posteriors, squared residuals and log-likelihood.

    ``x`` is n, ``mu`` / ``sigma`` / ``lam`` are k. Computed in log space, as the
    C routine guards its sum against underflow.
    """
    res = (x[:, None] - mu[None, :]) ** 2
    logd = (
        np.log(lam)[None, :] - np.log(sigma)[None, :]
        - 0.5 * np.log(2 * np.pi) - res / (2 * sigma[None, :] ** 2)
    )
    top = logd.max(axis=1, keepdims=True)
    w = np.exp(logd - top)
    tot = w.sum(axis=1, keepdims=True)
    return w / tot, res, float((top.ravel() + np.log(tot.ravel())).sum())


def _normalmix_init(x, rng):
    """mixtools' ``normalmix.init`` for k = 2 with nothing given (a restart)."""
    xs = np.sort(x)
    n = xs.size
    bins = [xs[max(1, int(np.floor(j * n / 2))) - 1:int(np.ceil((j + 1) * n / 2))]
            for j in range(2)]
    s_hyp = np.array([b.std(ddof=1) if b.size > 1 else 0.0 for b in bins])
    zero = ~(s_hyp > 0)
    s_hyp[zero] = rng.uniform(0.0, x.std(ddof=1), int(zero.sum()))
    sigma = 1.0 / rng.exponential(1.0 / s_hyp)
    mu = rng.normal(np.array([b.mean() for b in bins]), sigma)
    return _random_lambda(rng), mu, sigma


def _random_lambda(rng):
    """``normalmix.init``'s mixing weights: uniform draws, redrawn while one is < 0.05."""
    while True:
        lam = rng.uniform(size=2)
        lam = lam / lam.sum()
        if lam.min() >= 0.05:
            return lam


def _normalmix_em_pinned(x, mu, sigma, rng, epsilon=1e-8, maxit=5000, maxrestarts=100):
    """``mixtools::normalmixEM`` as ``RunMixscape`` calls it.

    Two components; the first has its mean and SD fixed at ``mu[0]`` /
    ``sigma[0]`` (``mean.constr = c(nt.mu, NA)``, ``sd.constr = c(nt.sd, NA)``),
    the second starts at ``mu[1]`` / ``sigma[1]`` and is free. With a constraint
    set, mixtools runs ECM: after the mean step the posteriors and weights are
    recomputed before the SD step. It stops once the log-likelihood rises by no
    more than ``epsilon``. The starting weights are random, as mixtools draws
    them; a free SD falling under 1e-8 restarts from random values.

    Returns ``(mu, sigma, n_restarts)``.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    mu0, s0 = float(mu[0]), float(sigma[0])
    mu = np.array(mu, dtype=float)
    sigma = np.array(sigma, dtype=float)
    lam = _random_lambda(rng)
    restarts = 0
    while True:
        post, res, obsloglik = _normpost(x, mu, sigma, lam)
        diff = epsilon + 1
        it = 0
        restart = False
        while diff > epsilon and it < maxit:
            lam = post.mean(axis=0)
            mu[0] = mu0
            mu[1] = (post[:, 1] * x).sum() / (n * lam[1])
            post, res, _ = _normpost(x, mu, sigma, lam)      # ECM
            lam = post.mean(axis=0)
            sigma[0] = s0
            sigma[1] = np.sqrt((post[:, 1] * res[:, 1]).sum() / (n * lam[1]))
            if np.any(sigma < 1e-8) or not np.all(np.isfinite(sigma)):
                restarts += 1
                if restarts > maxrestarts:
                    raise RuntimeError("normalmixEM: too many restarts")
                lam, mu, sigma = _normalmix_init(x, rng)
                restart = True
                break
            post, res, newloglik = _normpost(x, mu, sigma, lam)
            diff = newloglik - obsloglik
            obsloglik = newloglik
            it += 1
        if not restart:
            return mu, sigma, restarts


def _mixscape_em(sig, de_rows, nt_idx, gene_local, iter_num, min_cells, seed, scale=False):
    """One guide's KO / NP split: ``RunMixscape``'s loop, step for step.

    Each round, the perturbation vector is the mean signature of the cells
    currently called KO minus that of the NT cells, and every cell is projected
    onto it (``ProjectVec``). :func:`_normalmix_em_pinned` fits two normals to
    those scores, the first pinned at the NT cells' mean and SD, the second
    started at the KO cells'. A guide cell's posterior is
    ``1 / (1 + dnorm(x, NT) / dnorm(x, KO))``: the mixing weights are left out,
    as R leaves them out. Above 0.5 is KO, below 0.5 is NP, and exactly 0.5 (or
    a posterior that cannot be computed) keeps the cell's previous call. The loop
    stops when no call changes or after ``iter_num`` rounds. If fewer than
    ``min_cells`` cells are KO after a round, the cells that were KO going into
    it become plain ``"NP"`` and the loop stops, as in R.

    Returns ``(state, posterior, n_iter, score)``, aligned to ``gene_local``:
    ``state`` is ``"KO"``, ``"gene NP"`` or ``"NP"``; ``posterior`` is the last
    round's; ``score`` is the first round's projection for every cell in
    ``concatenate([nt_idx, gene_local])`` (R's ``pvec`` kept at ``n.iter == 0``,
    which :func:`~truecell.plotting.plot_perturb_score` draws).
    """
    from scipy.stats import norm

    dat = sig[np.ix_(de_rows, np.concatenate([nt_idx, gene_local]))]
    if scale:
        # RunMixscape, slot = "scale.data": ScaleData on the DE genes over the
        # guide's cells and the NT cells, once, before the loop.
        dat = _scale_rows(dat)
    n_nt = nt_idx.size
    n_gene = gene_local.size
    nt_mean = dat[:, :n_nt].mean(axis=1)

    state = np.full(n_gene, "KO", dtype=object)       # every guide cell starts KO
    post = np.full(n_gene, np.nan)
    score = None
    n_iter = 0
    while n_iter < iter_num:
        ko_in = state == "KO"
        vec = dat[:, n_nt:][:, ko_in].mean(axis=1) - nt_mean
        with np.errstate(divide="ignore", invalid="ignore"):
            pvec = (vec @ dat) / (vec @ vec)
        if n_iter == 0:
            score = pvec.copy()
        nt_p, gene_p = pvec[:n_nt], pvec[n_nt:]
        with np.errstate(invalid="ignore"):
            mu = [nt_p.mean(), gene_p[ko_in].mean()]
            sd = [nt_p.std(ddof=1), gene_p[ko_in].std(ddof=1)]
        new = state.copy()
        if np.all(np.isfinite(mu + sd)) and min(sd) > 0:
            # A fresh generator per fit: R reseeds through WhichCells each round.
            m, s, _ = _normalmix_em_pinned(pvec, mu, sd, _RRandom(seed))
            # dnorm ratio as R computes it: an Inf ratio gives 0, 0/0 gives NaN.
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                post = 1.0 / (1.0 + norm.pdf(gene_p, m[0], s[0]) / norm.pdf(gene_p, m[1], s[1]))
            new[post > 0.5] = "KO"
            new[post < 0.5] = "gene NP"
        else:
            post = np.full(n_gene, np.nan)
        if (new == "KO").sum() < min_cells:
            new[ko_in] = "NP"
            state = new
            n_iter += 1
            break
        converged = np.array_equal(new, state)
        state = new
        n_iter += 1
        if converged:
            break
    return state, post, n_iter, score


def _as_mass_scales(scores: np.ndarray, y: np.ndarray, classes: np.ndarray):
    """Discriminant scores with R's within-class variance, and the posterior they give.

    MASS ``lda`` divides the within-class sum of squares by ``cells - classes``, so its
    scores have a pooled variance of 1. scikit-learn did the same up to 1.9 and divides by
    ``cells`` from 1.10, which stretches the scores and makes every posterior a little too
    sure. Returns the scores (cells × axes), what they were divided by, and the posterior
    (cells × classes) from the distance to each class mean and the class's share of cells.
    """
    member = (y[:, None] == classes[None, :]).astype(float)      # cells × classes
    sizes = member.sum(axis=0)
    means = (member.T @ scores) / sizes[:, None]
    within = ((scores - member @ means) ** 2).sum(axis=0) / (len(y) - len(classes))
    scale = np.sqrt(within.mean()) if scores.shape[1] else 1.0
    scores, means = scores / scale, means / scale
    # Minus half the squared distance, without the cell's own term, which every class shares.
    log_posterior = np.log(sizes / len(y)) + scores @ means.T - (means ** 2).sum(axis=1) / 2
    log_posterior -= log_posterior.max(axis=1, keepdims=True)
    posterior = np.exp(log_posterior)
    return scores, scale, posterior / posterior.sum(axis=1, keepdims=True)


def _lda_guide_block(sig, de_rows, nt_idx, gene_local, npcs, scale_max, seed):
    """One guide's LDA feature block: every cell projected onto its PCA subspace.

    The reference — this guide's cells plus the NT cells — sets both the per-gene
    centring/scaling and the PCA loadings; all cells in the dataset are then pushed
    through that same map, so the block says where each cell falls along *this*
    guide's perturbation axes. Returns ``n_all_cells × npcs``.

    Each step is Seurat's own (``PrepLDA``), not just the same idea:

    * ``ScaleData`` on the reference and ``FastSparseRowScaleWithKnownStats``
      inside ``ProjectCellEmbeddings`` both clip at ``+scale_max`` **only**; a
      value far below the mean is kept. Clipping both tails moved guides whose
      signature has a long negative tail (STAT1, SMAD4, CUL3 on the THP-1 screen).
    * ``RunPCA`` is an **uncentred** truncated SVD of the scaled reference
      (``_truncated_svd``, as in :func:`~truecell.reduction.run_pca`). sklearn's
      ``PCA`` centres a second time, and on blocks with more than 500 DE genes it
      switches to a randomized solver that rotates the trailing PCs. Together the
      two changed 342 of 20,729 LDA assignments on the THP-1 screen and moved
      posteriors by up to 0.29. With both steps matched to R, the replay on R's
      inputs gives R's LDA to 1e-10 and every assignment the same.
    """
    from .reduction import _truncated_svd

    ref_cols = np.concatenate([nt_idx, gene_local])
    X = sig[de_rows, :]                              # n_de × n_all

    # ScaleData against the reference cells (sample SD, upper clip only).
    ref = X[:, ref_cols]
    mu = ref.mean(axis=1, keepdims=True)
    sd = ref.std(axis=1, ddof=1, keepdims=True)
    sd[(sd == 0).ravel() | (ref.max(axis=1) == ref.min(axis=1))] = 1.0
    scaled = (X - mu) / sd
    if scale_max is not None:
        scaled = np.minimum(scaled, scale_max)

    # RunPCA (uncentred) on guide + NT, then ProjectCellEmbeddings: every cell
    # through the reference feature loadings.
    _, _, vt = _truncated_svd(scaled[:, ref_cols].T, npcs, seed)
    return scaled.T @ vt.T


def _over_groups(by_group: dict, split_by: str | None) -> dict:
    """What ``misc["mixscape"]`` keeps of one target gene. With ``split_by``: the cells and KO
    cells of all groups, the DE genes and rounds of the group with the most, the scores
    together, as Seurat's plot reads them, and each group's own numbers under ``"groups"``."""
    counts = {name: {"n_cells": int(info["cells"].size),
                     **{k: info[k] for k in ("n_de", "n_iter", "n_ko")}}
              for name, info in by_group.items()}
    if split_by is None:
        return {**counts[None], "scores": by_group[None]["scores"]}
    scores = [info["scores"] for info in by_group.values() if info["scores"] is not None]
    return {**{k: sum(own[k] for own in counts.values()) for k in ("n_cells", "n_ko")},
            **{k: max(own[k] for own in counts.values()) for k in ("n_de", "n_iter")},
            "groups": counts, "scores": pd.concat(scores) if scores else None}


def _assign(mixscape_class, global_class, gene_local, gene, kind, prtb_type):
    """Bulk-label a gene's cells (used for the all-NP shortcut paths)."""
    label = f"{gene} {prtb_type}" if kind == prtb_type else f"{gene} {kind}"
    for cell in gene_local:
        mixscape_class[cell] = label
        global_class[cell] = kind
