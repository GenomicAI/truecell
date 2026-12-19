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
   grows from 2,000 variable genes to 4,193, row for row Seurat's.
2. **Iterative mixture classification.** Restricted to those DE genes, a
   *perturbation vector* is formed — the mean signature of the currently-KO cells
   minus the mean signature of the NT cells — and every cell is projected onto it
   to a single **perturbation score**. A two-component Gaussian mixture
   (``sklearn.mixture.GaussianMixture``) fit to those scores splits the low
   (non-perturbed, anchored by the NT cells) mode from the high (knockout) mode;
   a gene cell whose posterior for the high component exceeds 0.5 is called KO.
   Because the perturbation vector depends on which cells are currently KO, the
   fit is iterated — recompute the vector from the new KO set, re-project, re-fit
   — until the KO set stops changing or ``iter_num`` rounds elapse. This is the
   EM-style refinement that lets the true KO cells define their own axis.

Results are written to ``obj.meta_data`` under Seurat's names: ``mixscape_class``
(``"<gene> KO"`` / ``"<gene> NP"`` / ``"NT"``), which is also set as the active
identity; ``mixscape_class.global`` (``"KO"`` / ``"NP"`` / ``"NT"``); and a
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

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp


# ----------------------------------------------------------------------
# Public API — perturbation signature
# ----------------------------------------------------------------------


def calc_perturb_sig(
    seurat,
    assay: str = "RNA",
    features: Optional[Sequence[str]] = None,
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
    num_neighbors : NT neighbours averaged per cell (Seurat default 20); capped at
                    the number of NT cells available in the group.
    reduction     : reduction whose embedding defines "nearest" (default ``"pca"``).
    ndims         : leading dimensions of ``reduction`` to use (default 15).
    new_assay     : name of the perturbation-signature assay to create (default
                    ``"PRTB"``).

    Returns
    -------
    Truecell
        ``seurat``, with the perturbation-signature assay ``new_assay`` attached.
    """
    from .assay5 import create_assay5_object

    emb = seurat.embeddings(reduction)
    if ndims is not None:
        emb = emb[:, :ndims]
    emb = np.asarray(emb, dtype=float)

    src = seurat.assays[assay]
    all_feats, cells = _layer_names(src, layer)
    if features is None:
        features = list(getattr(src, "variable_features", []) or []) or all_feats
    present = set(all_feats)
    feats = [f for f in features if f in present]
    if not feats:
        raise ValueError("No features selected for the perturbation signature.")
    data = _layer_rows(src, layer, feats)

    labels_vec = _aligned_meta(seurat, labels, cells)
    nt_mask = labels_vec == nt_class
    if not nt_mask.any():
        raise ValueError(
            f"No non-targeting cells: column {labels!r} has no value {nt_class!r}."
        )

    groups = _split_groups(seurat, split_by, cells)

    signature = np.empty_like(data)
    # Keyed by group number, arrays only, so the record survives as_anndata
    # and write_h5ad (uns takes neither a list of dicts nor None).
    neighbors: dict[str, dict[str, np.ndarray]] = {}
    for gidx in groups:
        nt_local = gidx[nt_mask[gidx]]
        if nt_local.size == 0:
            # No controls in this split: every NT cell in the dataset stands in
            # as each cell's neighbours (Seurat would stop here).
            nt_local = np.where(nt_mask)[0]
            idx = np.tile(np.arange(nt_local.size), (gidx.size, 1))
        else:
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
        key=f"{new_assay.lower()}_",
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
    seed: int = 0,
    verbose: bool = False,
):
    """Classify perturbed vs. escaping cells per guide (Seurat's ``RunMixscape``).

    Mirrors ``RunMixscape(object, assay = "PRTB", labels = "gene",
    nt.class.name = "NT", de.assay = "RNA", min.de.genes = 5, iter.num = 10,
    prtb.type = "KO")``. Operating on the perturbation signature from
    :func:`calc_perturb_sig`, each target gene's cells are split into knockout
    (``KO``) and non-perturbed (``NP``) by an iterative two-component Gaussian
    mixture over their projection onto the gene's perturbation vector (see the
    module docstring). NT cells stay ``NT``.

    The object is mutated in place: ``mixscape_class`` (also set as the active
    identity), ``mixscape_class.global``, and ``mixscape_class_p_<type>`` metadata
    columns are written, and per-gene bookkeeping is stashed in
    ``obj.misc["mixscape"]``. Any DE gene the ``assay`` signature does not hold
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
    min_cells       : a gene needs at least this many cells; otherwise NP.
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
    seed            : random state for the Gaussian mixture (determinism).
    verbose         : print each gene's DE-gene count and final KO count.

    Returns
    -------
    Truecell
        ``seurat``, with the ``mixscape_class`` classification and identity.
    """
    if layer not in ("data", "scale.data"):
        raise ValueError(
            f"layer must be 'data' or 'scale.data', not {layer!r}: both read the "
            "signature's data layer, and 'scale.data' scales it first."
        )
    # RunMixscape reads the data layer whatever `slot` says; slot = "scale.data"
    # only decides whether ScaleData runs on each gene's DE genes first.
    _, cells = _layer_names(seurat.assays[assay], "data")

    labels_vec = _aligned_meta(seurat, labels, cells)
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

    n_cells = len(cells)
    mixscape_class = np.array(
        [str(x) for x in labels_vec], dtype=object
    )                                                # NT stays "NT"; genes filled below
    global_class = np.where(labels_vec == nt_class, "NT", "NP").astype(object)
    p_prtb = np.full(n_cells, np.nan, dtype=float)
    bookkeeping: dict[str, dict] = {}
    de_sets: dict[str, list[str]] = {}

    # find_markers reads the active identity, so drive the gene-vs-NT DE off the
    # guide labels — restored afterwards.
    saved_ident = pd.Categorical(list(seurat.idents))
    seurat.idents = list(labels_vec)
    try:
        # Pass 1, as RunMixscape: every guide's DE genes first, a guide with
        # fewer than min_de_genes keeping none.
        for gene in genes:
            gene_local = np.where(labels_vec == gene)[0]
            if gene_local.size < min_cells:
                continue
            de = _de_genes(
                seurat, gene, nt_class, de_assay, de_test,
                logfc_threshold, min_pct, pval_cutoff,
            )
            de_sets[gene] = de if len(de) >= min_de_genes else []
            bookkeeping[gene] = {"n_de": len(de)}
    finally:
        seurat.idents = saved_ident

    # GetMissingPerturb: a DE gene the signature does not hold yet gets its
    # signature computed now, on calc_perturb_sig's neighbours, and the assay
    # keeps it — RunMixscape returns the object with PRTB extended.
    order = list(dict.fromkeys(g for g in labels_vec.tolist() if g in de_sets))
    new_feats, new_rows = _get_missing_perturb(
        seurat, assay, [f for g in order for f in de_sets[g]]
    )
    if new_feats:
        seurat.assays[assay] = _with_extra_rows(seurat.assays[assay], new_feats, new_rows)
    # Only the rows some guide uses are read, densified once.
    sig_feats = list(dict.fromkeys(f for g in genes for f in de_sets.get(g, [])))
    sig = _layer_rows(seurat.assays[assay], "data", sig_feats)
    sig_feat_idx = {f: i for i, f in enumerate(sig_feats)}

    for gene in genes:
        gene_local = np.where(labels_vec == gene)[0]
        # Counts plus a "scores" DataFrame-or-None, so not dict[str, int].
        info: dict[str, Any] = {
            "n_cells": int(gene_local.size),
            "n_de": bookkeeping.get(gene, {}).get("n_de", 0),
            "n_iter": 0, "n_ko": 0,
        }

        if gene_local.size < min_cells:
            _assign(mixscape_class, global_class, gene_local, gene, "NP", prtb_type)
            info["scores"] = None
            bookkeeping[gene] = info
            if verbose:
                print(f"[mixscape] {gene}: {gene_local.size} cells < min_cells → NP")
            continue

        de_genes = de_sets[gene]
        if not de_genes:
            _assign(mixscape_class, global_class, gene_local, gene, "NP", prtb_type)
            info["scores"] = None
            bookkeeping[gene] = info
            if verbose:
                print(f"[mixscape] {gene}: {info['n_de']} DE genes < min → NP")
            continue

        de_rows = [sig_feat_idx[g] for g in de_genes]
        ko_pos, post, n_iter, score = _mixscape_em(
            sig, de_rows, nt_idx, gene_local, iter_num, seed,
            scale=layer == "scale.data",
        )
        info["n_iter"] = n_iter
        info["n_ko"] = int(len(ko_pos))
        # R's gv data.frame: one `pvec` column plus the guide-label column,
        # indexed by cell — what PlotPerturbScore reads back out.
        if score is None:
            info["scores"] = None
        else:
            score_cells = [
                cells[i] for i in np.concatenate([nt_idx, gene_local])
            ]
            info["scores"] = pd.DataFrame(
                {
                    "pvec": score,
                    labels: [nt_class] * nt_idx.size + [gene] * gene_local.size,
                },
                index=score_cells,
            )

        ko_set = set(int(p) for p in ko_pos)
        for pos, cell in enumerate(gene_local):
            if pos in ko_set:
                mixscape_class[cell] = f"{gene} {prtb_type}"
                global_class[cell] = prtb_type
            else:
                mixscape_class[cell] = f"{gene} NP"
                global_class[cell] = "NP"
            p_prtb[cell] = post[pos]
        bookkeeping[gene] = info
        if verbose:
            print(
                f"[mixscape] {gene}: {len(de_genes)} DE genes, "
                f"{len(ko_set)}/{gene_local.size} {prtb_type} in {n_iter} iters"
            )

    target = seurat.cell_names()

    def put(col, values):
        seurat.meta_data[col] = (
            pd.Series(list(values), index=cells).reindex(target).values
        )

    put(new_class, mixscape_class)
    put(f"{new_class}.global", global_class)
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
      counts, every one of the 20,729 assignments is ``MixscapeLDA``'s and the
      posteriors agree to 1e-10.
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
        ``lda_assignments`` / ``LDAP_<class>`` metadata columns.
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    have, cells = _layer_names(seurat.assays[assay], layer)

    labels_vec = _aligned_meta(seurat, labels, cells)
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
    saved_ident = pd.Categorical(list(seurat.idents))
    seurat.idents = list(labels_vec)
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
    embeddings = lda.transform(features)             # cells × n_comp
    loadings = np.asarray(lda.scalings_)[:, :n_comp]
    assignments = lda.predict(features)
    posterior = lda.predict_proba(features)          # cells × n_classes
    classes = [str(c) for c in lda.classes_]

    from .dimreduc import DimReduc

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
    seurat.reductions[reduction_name] = dr

    target = seurat.cell_names()

    def put(col, values):
        seurat.meta_data[col] = (
            pd.Series(list(values), index=cells).reindex(target).values
        )

    put("lda_assignments", assignments)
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


def _split_groups(seurat, split_by: Optional[str], cells) -> list[np.ndarray]:
    """Index groups of cells to process independently (one group if no split)."""
    n = len(cells)
    if split_by is None:
        return [np.arange(n)]
    vals = _aligned_meta(seurat, split_by, cells)
    groups = []
    for level in pd.unique(vals):
        groups.append(np.where(vals == level)[0])
    return groups


def _layer_names(assay_obj, layer: str):
    """``(feature_names, cell_names)`` of a layer, without reading the matrix."""
    from .assay5 import Assay5

    if isinstance(assay_obj, Assay5):
        if layer not in assay_obj.layers:
            raise KeyError(f"Layer {layer!r} not found on assay.")
        feats = list(assay_obj._layer_features.get(layer, assay_obj._all_feature_names))
        cells = list(assay_obj._layer_cells.get(layer, assay_obj._all_cell_names))
        return feats, cells
    return list(assay_obj._feature_names), list(assay_obj._cell_names)


def _layer_rows(assay_obj, layer: str, rows: Sequence[str]) -> np.ndarray:
    """Dense ``len(rows) × cells`` slice of a layer, subset before densifying."""
    from .assay5 import Assay5

    feats, _ = _layer_names(assay_obj, layer)
    pos = {f: i for i, f in enumerate(feats)}
    missing = [f for f in rows if f not in pos]
    if missing:
        raise KeyError(
            f"{len(missing)} features not in layer {layer!r}: {missing[:5]}"
        )
    if isinstance(assay_obj, Assay5):
        mat = assay_obj.layers[layer]
    else:
        mat = getattr(assay_obj, layer.replace(".", "_"), None)
        if mat is None:
            mat = assay_obj.data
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
    _, src_cells = _layer_names(src, info["layer"])
    data = _layer_rows(src, info["layer"], new_feats)
    col = {c: i for i, c in enumerate(src_cells)}
    out = np.full((len(new_feats), len(src_cells)), np.nan)
    for grp in info["neighbors"].values():
        gidx = np.array([col[c] for c in grp["cells"]], dtype=int)
        nt_local = np.array([col[c] for c in grp["nt_cells"]], dtype=int)
        out[:, gidx] = _perturb_diff(data, gidx, nt_local, np.asarray(grp["index"]))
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
    from .markers import find_markers

    res = find_markers(
        seurat,
        ident_1=gene,
        ident_2=nt_class,
        assay=de_assay,
        test_use=de_test,
        logfc_threshold=logfc_threshold,
        min_pct=min_pct,
    )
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
    return np.minimum(out, scale_max)


def _mixscape_em(sig, de_rows, nt_idx, gene_local, iter_num, seed, scale=False):
    """Iterative 2-component mixture split of one gene's cells into KO / NP.

    Returns ``(ko_positions, posterior, n_iter, score)`` where ``ko_positions``
    index into ``gene_local`` (which cells are KO), ``posterior`` is the
    KO-component posterior for every gene cell (aligned to ``gene_local``), and
    ``score`` is the *first-iteration* perturbation score for every cell in
    ``concatenate([nt_idx, gene_local])`` — R's ``pvec``, kept for
    :func:`~truecell.plotting.plot_perturb_score`. R stores it under
    ``if (n.iter == 0)``, i.e. from the round where the gene's cells are still
    taken whole, before any KO/NP split feeds back into the vector; later rounds
    would shift the axis and no longer match the published density plot.
    """
    from sklearn.mixture import GaussianMixture

    dat = sig[np.ix_(de_rows, np.concatenate([nt_idx, gene_local]))]
    if scale:
        # RunMixscape, slot = "scale.data": ScaleData on the DE genes over the
        # guide's cells and the NT cells, once, before the posterior loop.
        dat = _scale_rows(dat)
    n_nt = nt_idx.size
    n_gene = gene_local.size
    nt_cols = np.arange(n_nt)
    gene_cols = np.arange(n_nt, n_nt + n_gene)

    ko_pos = np.arange(n_gene)                  # start: all gene cells are KO
    post = np.full(n_gene, np.nan)
    nt_mean = dat[:, nt_cols].mean(axis=1)
    n_iter = 0
    score = None

    for it in range(1, iter_num + 1):
        n_iter = it
        if ko_pos.size == 0:
            break
        vec = dat[:, gene_cols[ko_pos]].mean(axis=1) - nt_mean
        proj = (vec @ dat).astype(float)        # perturbation score per local cell
        if it == 1:
            # R's ProjectVec is (v1 %*% v2) / (v2 %*% v2); the denominator is one
            # positive constant across cells, so the mixture split is unchanged by
            # it — but the score is a plotted axis, so scale it as R does.
            denom = float(vec @ vec)
            score = proj / denom if denom > 0 else proj.copy()
        if np.ptp(proj) <= 0:
            break
        try:
            gm = GaussianMixture(n_components=2, random_state=seed).fit(
                proj.reshape(-1, 1)
            )
        except Exception:
            break
        ko_comp = int(np.argmax(gm.means_.ravel()))
        prob_ko = gm.predict_proba(proj.reshape(-1, 1))[:, ko_comp]
        gene_prob = prob_ko[n_nt:]
        post = gene_prob
        new_ko = np.where(gene_prob > 0.5)[0]
        if new_ko.size == ko_pos.size and np.array_equal(np.sort(new_ko), np.sort(ko_pos)):
            ko_pos = new_ko
            break
        ko_pos = new_ko

    if np.all(np.isnan(post)):
        post = np.zeros(n_gene)
    return ko_pos, post, n_iter, score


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
    sd[sd == 0] = 1.0
    scaled = (X - mu) / sd
    if scale_max is not None:
        scaled = np.minimum(scaled, scale_max)

    # RunPCA (uncentred) on guide + NT, then ProjectCellEmbeddings: every cell
    # through the reference feature loadings.
    _, _, vt = _truncated_svd(scaled[:, ref_cols].T, npcs, seed)
    return scaled.T @ vt.T


def _assign(mixscape_class, global_class, gene_local, gene, kind, prtb_type):
    """Bulk-label a gene's cells (used for the all-NP shortcut paths)."""
    label = f"{gene} {prtb_type}" if kind == prtb_type else f"{gene} {kind}"
    for cell in gene_local:
        mixscape_class[cell] = label
        global_class[cell] = kind
