"""Tests for pooled CRISPR-screen analysis (v0.9.0 Specialized Assays).

  * calc_perturb_sig    (mixscape.py)
  * run_mixscape        (mixscape.py)
  * mixscape_lda        (mixscape.py)
  * plot_perturb_score  (plotting.py)
  * mixscape_heatmap    (plotting.py)

A synthetic ECCITE-like screen is built with *known* ground truth: non-targeting
(NT) controls, plus two target genes whose cells are a mixture of true knockouts
(KO — a set of response genes shifted up/down) and non-perturbed escapers (NP —
indistinguishable from NT). The perturbation signature is computed and mixscape
is asked to recover, per cell, whether it is KO / NP / NT. The Seurat metadata
columns (``mixscape_class`` / ``.global`` / ``_p_ko``), the identity, the misc
bookkeeping, and the KO/NP/NT recovery are all checked. Network-free and
deterministic (fixed RNG + seeds).
"""
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from truecell.mixscape import calc_perturb_sig, mixscape_lda, run_mixscape  # noqa: E402
from truecell.plotting import (  # noqa: E402
    do_heatmap,
    mixscape_heatmap,
    plot_perturb_score,
)
from truecell.preprocessing import normalize_data, scale_data  # noqa: E402
from truecell.reduction import run_pca  # noqa: E402
from truecell.truecell import create_truecell_object  # noqa: E402

N_GENES = 80
N_RESP = 12          # first N_RESP genes respond to perturbation
GENES = ["G1", "G2"]


def _screen_counts(seed=0):
    """A gene × cell count matrix plus per-cell guide class and KO/NP/NT truth."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(4.0, 12.0, size=N_GENES)
    up = np.arange(0, N_RESP // 2)             # response genes driven up in KO
    down = np.arange(N_RESP // 2, N_RESP)      # response genes driven down in KO

    cols, guide, truth = [], [], []

    def emit(lam):
        depth = rng.uniform(0.8, 1.25)         # per-cell depth, removed by PRTB
        cols.append(rng.poisson(np.clip(lam * depth, 0.0, None)))

    for _ in range(80):                        # non-targeting controls
        emit(base.copy())
        guide.append("NT")
        truth.append("NT")

    # Two guides with opposite response-gene directions (overlapping DE gene set).
    for gene, up_set, down_set in [("G1", up, down), ("G2", down, up)]:
        for i in range(50):
            lam = base.copy()
            is_ko = i < 35                     # 35 KO / 15 NP escapers per gene
            if is_ko:
                lam[up_set] *= 4.0
                lam[down_set] *= 0.2
            emit(lam)
            guide.append(gene)
            truth.append("KO" if is_ko else "NP")

    counts = np.asarray(cols).T.astype(float)  # genes × cells
    return counts, np.array(guide), np.array(truth)


def _screen_object(seed=0, split=False):
    counts, guide, truth = _screen_counts(seed)
    genes = [f"g{i}" for i in range(counts.shape[0])]
    cells = [f"c{i}" for i in range(counts.shape[1])]
    meta = pd.DataFrame({"gene": guide}, index=cells)
    if split:
        # interleaved replicate label, so every replicate carries NT + guide cells
        meta["rep"] = [f"rep{i % 2}" for i in range(len(cells))]
    obj = create_truecell_object(
        counts=sp.csc_matrix(counts), assay="RNA",
        feature_names=genes, cell_names=cells, meta_data=meta,
    )
    normalize_data(obj)
    scale_data(obj)
    run_pca(obj, n_pcs=15)
    return obj, guide, truth


# ----------------------------------------------------------------------
# calc_perturb_sig
# ----------------------------------------------------------------------


def test_creates_prtb_assay():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    assert "PRTB" in obj.assays
    prtb = obj.assays["PRTB"]
    assert prtb.features() == obj.assays["RNA"].features()
    assert prtb.cells() == obj.cell_names()


def test_perturb_sig_zeroes_controls():
    # An NT cell minus the mean of nearby NT cells should be near zero, whereas a
    # true KO cell keeps a large residual on the response genes.
    obj, guide, truth = _screen_object()
    calc_perturb_sig(obj)
    sig = obj.assays["PRTB"].layer_data("data")
    sig = np.asarray(sig.todense() if sp.issparse(sig) else sig)
    resp = np.arange(N_RESP)
    nt_mag = np.abs(sig[np.ix_(resp, np.where(truth == "NT")[0])]).mean()
    ko_mag = np.abs(sig[np.ix_(resp, np.where(truth == "KO")[0])]).mean()
    assert ko_mag > 3 * nt_mag


def test_calc_perturb_sig_requires_nt():
    obj, _, _ = _screen_object()
    obj.meta_data["gene"] = "G1"               # no NT cells left
    with pytest.raises(ValueError):
        calc_perturb_sig(obj)


def _dense_layer(obj, assay="PRTB", layer="data"):
    m = obj.assays[assay].layer_data(layer)
    return np.asarray(m.todense() if sp.issparse(m) else m)


def _r_perturb_diff(obj, features, ndims=15, k=20, split_by=None):
    """Seurat's CalcPerturbSig + PerturbDiff, written out cell by cell.

    Each cell's ``k`` nearest NT cells in its own ``split_by`` group (exact
    Euclidean search in the first ``ndims`` PCs) are averaged in count space,
    log1p(mean(expm1(x))), and the cell's own value is subtracted from that.
    """
    rna = obj.assays["RNA"]
    feats = rna.features()
    X = _dense_layer(obj, "RNA")[[feats.index(f) for f in features]]
    emb = np.asarray(obj.embeddings("pca"))[:, :ndims]
    lab = obj.meta_data["gene"].to_numpy()
    grp = (obj.meta_data[split_by].to_numpy() if split_by
           else np.zeros(len(lab), dtype=int))
    out = np.empty_like(X)
    for c in range(len(lab)):
        nt = np.where((lab == "NT") & (grp == grp[c]))[0]
        d = np.linalg.norm(emb[nt] - emb[c], axis=1)
        nb = nt[np.argsort(d, kind="stable")[:k]]
        out[:, c] = np.log1p(np.expm1(X[:, nb]).mean(axis=1)) - X[:, c]
    return out


RESP = [f"g{i}" for i in range(N_RESP)]
NON_RESP = [f"g{i}" for i in range(N_RESP, N_GENES)]


@pytest.mark.parametrize("split", [False, True])
def test_calc_perturb_sig_is_seurats_perturb_diff(split):
    # The neighbour mean is taken in count space and the cell is subtracted
    # from it: a gene a knockout raises comes out negative, as in Seurat.
    # truecell had both the sign and the averaging space wrong.
    obj, _, _ = _screen_object(split=split)
    feats = obj.assays["RNA"].features()
    calc_perturb_sig(obj, split_by="rep" if split else None)
    want = _r_perturb_diff(obj, feats, split_by="rep" if split else None)
    np.testing.assert_allclose(_dense_layer(obj), want, rtol=0, atol=1e-12)


def test_calc_perturb_sig_defaults_to_variable_features():
    obj, _, _ = _screen_object()
    obj.assays["RNA"].variable_features = NON_RESP[:20]
    calc_perturb_sig(obj)
    assert obj.assays["PRTB"].features() == NON_RESP[:20]


# ----------------------------------------------------------------------
# GetMissingPerturb — DE genes the signature does not hold yet
# ----------------------------------------------------------------------


def _signature_pair(split):
    """The same screen twice: signature over the non-response genes only, and
    over every gene. Seurat's GetMissingPerturb should make the first behave
    like the second wherever a DE gene is concerned."""
    kw = {"split_by": "rep"} if split else {}
    part, _, truth = _screen_object(split=split)
    calc_perturb_sig(part, features=NON_RESP, **kw)
    full, _, _ = _screen_object(split=split)
    calc_perturb_sig(full, **kw)
    return part, full, truth


@pytest.mark.parametrize("split", [False, True])
def test_run_mixscape_computes_missing_de_genes(split):
    part, full, truth = _signature_pair(split)
    run_mixscape(part)
    run_mixscape(full)
    feats = part.assays["PRTB"].features("data")
    # The response genes were DE but not in the signature: they are added after
    # the original rows, on the neighbours calc_perturb_sig found.
    assert feats[: len(NON_RESP)] == NON_RESP
    assert set(RESP) <= set(feats)
    full_feats = full.assays["PRTB"].features("data")
    want = _dense_layer(full)[[full_feats.index(f) for f in feats]]
    np.testing.assert_allclose(_dense_layer(part), want, rtol=0, atol=1e-12)
    # So the calls are those of the run whose signature had them all along.
    assert list(part.meta_data["mixscape_class"]) == list(full.meta_data["mixscape_class"])
    ko = truth == "KO"
    assert (part.meta_data["mixscape_class.global"].to_numpy()[ko] == "KO").mean() > 0.9


def test_missing_de_genes_follow_guide_order():
    # GetMissingPerturb appends unique(unlist(markers)): guides in the order
    # they first appear in the labels (not sorted), each guide's genes in DE
    # order. G1 is renamed Z1 so that order and the sorted order disagree.
    from truecell.mixscape import _de_genes

    obj, _, _ = _screen_object()
    obj.meta_data["gene"] = obj.meta_data["gene"].replace({"G1": "Z1"})
    calc_perturb_sig(obj, features=NON_RESP)
    obj.idents = list(obj.meta_data["gene"])
    de = {g: [f for f in _de_genes(obj, g, "NT", "RNA", "wilcox", 0.25, 0.1, 0.05)
              if f not in NON_RESP] for g in ("Z1", "G2")}
    assert de["Z1"] and de["G2"] and de["Z1"] != de["G2"]
    run_mixscape(obj)
    added = obj.assays["PRTB"].features("data")[len(NON_RESP):]
    assert added == list(dict.fromkeys(de["Z1"] + de["G2"]))


def test_extended_signature_keeps_other_layers():
    part, _, _ = _signature_pair(False)
    prtb = part.assays["PRTB"]
    part.assays["PRTB"].set_layer_data(
        "scale.data", _dense_layer(part) - _dense_layer(part).mean(1, keepdims=True),
        feature_names=list(NON_RESP),
    )
    before = _dense_layer(part, layer="scale.data")
    run_mixscape(part)
    new = part.assays["PRTB"]
    assert new is not prtb
    assert new.features("scale.data") == NON_RESP
    np.testing.assert_array_equal(_dense_layer(part, layer="scale.data"), before)
    assert new.variable_features == NON_RESP
    assert new.cells() == part.cell_names()


def test_missing_de_genes_without_a_calc_perturb_sig_record_raise():
    part, full, _ = _signature_pair(False)
    del part.misc["calc_perturb_sig"]
    with pytest.raises(ValueError, match="calc_perturb_sig"):
        run_mixscape(part)
    # Nothing missing, nothing to compute: no record needed.
    del full.misc["calc_perturb_sig"]
    run_mixscape(full)


def test_neighbour_record_survives_h5ad(tmp_path):
    # uns takes neither a list of dicts nor None; the record must still work
    # after it has been to disk and back.
    anndata = pytest.importorskip("anndata")
    from truecell.compat.anndata import as_anndata

    part, full, _ = _signature_pair(True)
    path = tmp_path / "screen.h5ad"
    as_anndata(part).write_h5ad(path)
    part.misc["calc_perturb_sig"] = anndata.read_h5ad(path).uns["calc_perturb_sig"]
    run_mixscape(part)
    run_mixscape(full)
    assert list(part.meta_data["mixscape_class"]) == list(full.meta_data["mixscape_class"])


def test_mixscape_lda_computes_missing_de_genes_without_storing_them():
    # PrepLDA extends only its own copy of the object.
    part, full, _ = _signature_pair(False)
    mixscape_lda(part, npcs=NPCS)
    mixscape_lda(full, npcs=NPCS)
    assert part.assays["PRTB"].features("data") == NON_RESP
    assert part.reductions["lda"].misc["genes_used"] == ["G1", "G2"]
    np.testing.assert_allclose(
        part.reductions["lda"].cell_embeddings,
        full.reductions["lda"].cell_embeddings, rtol=0, atol=1e-9,
    )
    assert list(part.meta_data["lda_assignments"]) == list(full.meta_data["lda_assignments"])


def test_run_mixscape_min_pct_is_top_de_genes_mixscapes():
    # RunMixscape takes its DE genes from TopDEGenesMixscape, min.pct = 0.1.
    import inspect
    assert inspect.signature(run_mixscape).parameters["min_pct"].default == 0.1


# ----------------------------------------------------------------------
# run_mixscape — metadata, identity, domain
# ----------------------------------------------------------------------


def test_writes_mixscape_columns():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj)
    for col in ("mixscape_class", "mixscape_class.global", "mixscape_class_p_ko"):
        assert col in obj.meta_data.columns


def test_mixscape_class_domain():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj)
    allowed = {"NT"} | {f"{g} KO" for g in GENES} | {f"{g} NP" for g in GENES}
    assert set(obj.meta_data["mixscape_class"]) <= allowed
    assert set(obj.meta_data["mixscape_class.global"]) <= {"KO", "NP", "NT"}


def test_idents_set_to_mixscape_class():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj)
    assert list(obj.idents) == list(obj.meta_data["mixscape_class"])


# ----------------------------------------------------------------------
# run_mixscape — recovery against ground truth
# ----------------------------------------------------------------------


def test_nt_cells_stay_nt():
    obj, _, truth = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj)
    gclass = obj.meta_data["mixscape_class.global"].to_numpy()
    assert (gclass[truth == "NT"] == "NT").all()


def test_knockouts_recovered():
    obj, _, truth = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj)
    gclass = obj.meta_data["mixscape_class.global"].to_numpy()
    ko = truth == "KO"
    assert (gclass[ko] == "KO").mean() >= 0.8


def test_escapers_recovered():
    obj, _, truth = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj)
    gclass = obj.meta_data["mixscape_class.global"].to_numpy()
    npc = truth == "NP"
    assert (gclass[npc] == "NP").mean() >= 0.6


def test_recovery_with_split_by():
    obj, _, truth = _screen_object(split=True)
    calc_perturb_sig(obj, split_by="rep")
    run_mixscape(obj)
    gclass = obj.meta_data["mixscape_class.global"].to_numpy()
    assert (gclass[truth == "KO"] == "KO").mean() >= 0.8
    assert (gclass[truth == "NT"] == "NT").all()


# ----------------------------------------------------------------------
# run_mixscape — posterior, bookkeeping, options & guards
# ----------------------------------------------------------------------


def test_posterior_column():
    obj, _, truth = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj)
    p = obj.meta_data["mixscape_class_p_ko"].to_numpy()
    assert np.isnan(p[truth == "NT"]).all()          # NT cells get no posterior
    gene_p = p[truth != "NT"]
    assert np.all((gene_p >= -1e-9) & (gene_p <= 1 + 1e-9))


def test_bookkeeping_in_misc():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj)
    info = obj.misc["mixscape"]["PRTB"]
    assert info["nt_class"] == "NT"
    assert info["prtb_type"] == "KO"
    assert set(info["genes"]) == set(GENES)
    for g in GENES:
        assert info["genes"][g]["n_de"] >= 5           # response genes are found
        assert info["genes"][g]["n_ko"] > 0


def test_min_de_genes_forces_np():
    obj, _, truth = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj, min_de_genes=1000)               # unreachable → all NP
    gclass = obj.meta_data["mixscape_class.global"].to_numpy()
    assert (gclass[truth != "NT"] == "NP").all()
    assert not (gclass == "KO").any()


def test_min_cells_forces_np():
    obj, _, truth = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj, min_cells=1000)                  # every guide too small → NP
    gclass = obj.meta_data["mixscape_class.global"].to_numpy()
    assert not (gclass == "KO").any()


def test_prtb_type_labels():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj, prtb_type="KD")                  # knock-down screen naming
    assert "mixscape_class_p_kd" in obj.meta_data.columns
    assert set(obj.meta_data["mixscape_class.global"]) <= {"KD", "NP", "NT"}


def test_deterministic():
    obj_a, _, _ = _screen_object()
    obj_b, _, _ = _screen_object()
    calc_perturb_sig(obj_a)
    calc_perturb_sig(obj_b)
    run_mixscape(obj_a)
    run_mixscape(obj_b)
    assert list(obj_a.meta_data["mixscape_class"]) == list(obj_b.meta_data["mixscape_class"])


def test_run_mixscape_requires_nt():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    obj.meta_data["gene"] = "G1"                        # no NT cells
    with pytest.raises(ValueError):
        run_mixscape(obj)


# ----------------------------------------------------------------------
# mixscape_lda
# ----------------------------------------------------------------------
#
# NPCS is held below the N_RESP response genes: a guide only contributes a block
# if it clears npcs + 1 DE genes, and the synthetic screen has ~12 to give.

NPCS = 5


def test_lda_creates_reduction():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    mixscape_lda(obj, npcs=NPCS)
    assert "lda" in obj.reductions
    lda = obj.reductions["lda"]
    assert lda.cells() == obj.cell_names()
    # 3 guide classes (NT, G1, G2) → 2 discriminant directions
    assert lda.cell_embeddings.shape == (len(obj.cell_names()), 2)


def test_lda_only_needs_calc_perturb_sig():
    # MixscapeLDA groups by the raw guide label, so run_mixscape is not required.
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    mixscape_lda(obj, npcs=NPCS)                        # no run_mixscape call
    assert "mixscape_class" not in obj.meta_data.columns
    assert "lda" in obj.reductions


def test_lda_block_features():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    mixscape_lda(obj, npcs=NPCS)
    lda = obj.reductions["lda"]
    # one npcs-wide block per contributing guide, named "<gene>_PC_<k>"
    assert lda.features() == [f"{g}_PC_{k + 1}" for g in GENES for k in range(NPCS)]
    assert lda.misc["genes_used"] == GENES
    assert lda.feature_loadings.shape == (len(GENES) * NPCS, 2)


def test_lda_separates_guide_classes():
    obj, _, truth = _screen_object()
    calc_perturb_sig(obj)
    mixscape_lda(obj, npcs=NPCS)
    guessed = obj.meta_data["lda_assignments"].to_numpy()
    guide = obj.meta_data["gene"].to_numpy()
    # NP escapers genuinely look like NT, so score only the separable cells.
    separable = truth != "NP"
    assert (guessed[separable] == guide[separable]).mean() >= 0.8


def test_lda_posterior_columns():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    mixscape_lda(obj, npcs=NPCS)
    cols = [f"LDAP_{c}" for c in ["G1", "G2", "NT"]]
    for col in cols:
        assert col in obj.meta_data.columns
    post = obj.meta_data[cols].to_numpy()
    assert np.allclose(post.sum(axis=1), 1.0)
    assert ((post >= -1e-9) & (post <= 1 + 1e-9)).all()


def test_lda_assignment_domain():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    mixscape_lda(obj, npcs=NPCS)
    assert set(obj.meta_data["lda_assignments"]) <= {"NT", *GENES}


def test_lda_preserves_idents():
    # run_mixscape leaves mixscape_class as the identity; LDA must hand it back.
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj)
    before = list(obj.idents)
    mixscape_lda(obj, npcs=NPCS)
    assert list(obj.idents) == before


def test_lda_reduction_key():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    mixscape_lda(obj, npcs=NPCS, reduction_name="prtb_lda", reduction_key="PLDA_")
    assert "prtb_lda" in obj.reductions
    assert obj.reductions["prtb_lda"].key == "PLDA_"


def test_lda_insufficient_de_raises():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    with pytest.raises(ValueError):
        mixscape_lda(obj, npcs=1000)                    # no guide clears npcs + 1


def test_lda_requires_nt():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    obj.meta_data["gene"] = "G1"                        # no NT cells
    with pytest.raises(ValueError):
        mixscape_lda(obj, npcs=NPCS)


def test_lda_deterministic():
    obj_a, _, _ = _screen_object()
    obj_b, _, _ = _screen_object()
    calc_perturb_sig(obj_a)
    calc_perturb_sig(obj_b)
    mixscape_lda(obj_a, npcs=NPCS)
    mixscape_lda(obj_b, npcs=NPCS)
    assert np.allclose(
        obj_a.reductions["lda"].cell_embeddings,
        obj_b.reductions["lda"].cell_embeddings,
    )


def _r_prep_lda_block(sig, ref_cols, npcs, scale_max=10.0):
    """Oracle: Seurat 6.0.1 ``PrepLDA``'s block, written from its source.

    ``ScaleData`` on the guide + NT reference (sample SD, clipped at +scale_max
    only), ``RunPCA`` = uncentred exact SVD of that scaled reference, then
    ``ProjectCellEmbeddings``: every cell scaled by the reference's mean/SD
    (again +scale_max only) and multiplied by the feature loadings.
    """
    ref = sig[:, ref_cols]
    mu = ref.mean(1, keepdims=True)
    sd = ref.std(1, ddof=1, keepdims=True)
    sd[sd == 0] = 1.0
    scaled = np.minimum((sig - mu) / sd, scale_max)
    _, _, vt = np.linalg.svd(scaled[:, ref_cols].T, full_matrices=False)
    return scaled.T @ vt[:npcs].T


def _lda_block_input(n_de, n_nt, n_guide, n_other, seed=0):
    """A signature with every feature R's chain is sensitive to.

    A flat noise spectrum (so trailing PCs are only pinned down by an exact
    solver), a few cells far *below* the reference mean (kept by R's
    upper-only clip), and a few far *above* it (clipped, which leaves the
    scaled reference off-centre — so a second centring changes the PCs).
    """
    rng = np.random.default_rng(seed)
    n_all = n_nt + n_guide + n_other
    sig = rng.standard_normal((n_de, n_all))
    sig[: n_de // 4, n_nt:n_nt + n_guide] += 1.5          # the guide's response
    for g in range(0, n_de, 7):
        sig[g, rng.integers(0, n_nt + n_guide)] = -60.0   # below -10 SD: kept
        sig[g, rng.integers(0, n_nt + n_guide)] = 60.0    # above +10 SD: clipped
        sig[g, n_all - 1 - (g % n_other)] = -60.0         # query-only low tail
    nt_idx = np.arange(n_nt)
    gene_local = np.arange(n_nt, n_nt + n_guide)
    return sig, nt_idx, gene_local


def _assert_same_block(got, want):
    # SVD sign is arbitrary per component; everything else must agree.
    signs = np.sign((got * want).sum(0))
    np.testing.assert_allclose(got * signs, want, rtol=0, atol=1e-8 * np.abs(want).max())


@pytest.mark.parametrize(
    "n_de, n_nt, n_guide",
    [
        (40, 150, 100),     # small block: sklearn would take an exact solver
        (600, 700, 500),    # >500-gene block: sklearn goes randomized
    ],
)
def test_lda_guide_block_is_seurats_prep_lda(n_de, n_nt, n_guide):
    """Guard: each guide block is PrepLDA's, not an sklearn PCA of it.

    Replayed on R's own inputs from the THP-1 screen, sklearn PCA plus a
    symmetric clip changed 342 of 20,729 MixscapeLDA assignments and moved
    posteriors by up to 0.29; this chain matched R to 1e-10. Mutation-tested:
    a two-sided clip, a centred PCA (exact solver), sklearn's default PCA,
    and no clip all fail one or both cases.
    """
    from truecell.mixscape import _lda_guide_block

    npcs = 10
    sig, nt_idx, gene_local = _lda_block_input(n_de, n_nt, n_guide, n_other=200)
    got = _lda_guide_block(sig, np.arange(n_de), nt_idx, gene_local, npcs, 10.0, 0)
    want = _r_prep_lda_block(sig, np.concatenate([nt_idx, gene_local]), npcs)
    assert got.shape == (sig.shape[1], npcs)
    _assert_same_block(got, want)


# ----------------------------------------------------------------------
# Perturbation scores in misc — what plot_perturb_score reads
# ----------------------------------------------------------------------


def test_scores_stored_per_gene():
    obj, guide, _ = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj)
    for g in GENES:
        scores = obj.misc["mixscape"]["PRTB"]["genes"][g]["scores"]
        assert list(scores.columns) == ["pvec", "gene"]
        # One row per NT cell plus the gene's own cells, and nothing else.
        expected = set(np.array(obj.cell_names())[(guide == "NT") | (guide == g)])
        assert set(scores.index) == expected
        assert set(scores["gene"]) == {"NT", g}
        assert np.isfinite(scores["pvec"]).all()


def test_score_separates_ko_from_nt():
    """The score is the axis mixscape splits on: KO cells sit above the controls."""
    obj, guide, truth = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj)
    cells = np.array(obj.cell_names())
    for g in GENES:
        scores = obj.misc["mixscape"]["PRTB"]["genes"][g]["scores"]
        pvec = scores["pvec"]
        ko_cells = cells[(guide == g) & (truth == "KO")]
        nt_cells = cells[guide == "NT"]
        assert pvec[ko_cells].mean() > pvec[nt_cells].mean()


def test_scores_absent_when_no_mixture_fit():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj, min_de_genes=1000)          # every gene short-circuits to NP
    for g in GENES:
        assert obj.misc["mixscape"]["PRTB"]["genes"][g]["scores"] is None


# ----------------------------------------------------------------------
# plot_perturb_score
# ----------------------------------------------------------------------


def _fitted():
    obj, guide, truth = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj)
    return obj, guide, truth


def test_perturb_score_plot_returns_figure():
    obj, _, _ = _fitted()
    fig = plot_perturb_score(obj, target_gene_ident="G1")
    assert fig.axes                                # at least the one density panel
    ax = fig.axes[0]
    assert ax.get_xlabel() == "perturbation score"
    # After mixscape the three classes are drawn: NT, "G1 NP", "G1 KO".
    labels = {t.get_text() for t in ax.get_legend().get_texts()}
    assert labels == {"NT", "G1 NP", "G1 KO"}


def test_perturb_score_before_mixscape_uses_guide_label():
    obj, _, _ = _fitted()
    fig = plot_perturb_score(obj, target_gene_ident="G1", before_mixscape=True)
    labels = {t.get_text() for t in fig.axes[0].get_legend().get_texts()}
    assert labels == {"NT", "G1"}                  # the pre-mixscape view


def test_perturb_score_prtb_type_names_the_class():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj, prtb_type="KD")
    fig = plot_perturb_score(obj, target_gene_ident="G1", prtb_type="KD")
    labels = {t.get_text() for t in fig.axes[0].get_legend().get_texts()}
    assert "G1 KD" in labels


def test_perturb_score_split_by_facets():
    obj, _, _ = _screen_object(split=True)
    calc_perturb_sig(obj)
    run_mixscape(obj)
    fig = plot_perturb_score(obj, target_gene_ident="G1", split_by="rep")
    titles = {ax.get_title() for ax in fig.axes if ax.get_title()}
    assert titles == {"rep0", "rep1"}


def test_perturb_score_unknown_gene_raises():
    obj, _, _ = _fitted()
    with pytest.raises(KeyError):
        plot_perturb_score(obj, target_gene_ident="nosuchgene")


def test_perturb_score_without_mixscape_raises():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    with pytest.raises(KeyError):
        plot_perturb_score(obj, target_gene_ident="G1")


def test_perturb_score_needs_a_fitted_score():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    run_mixscape(obj, min_de_genes=1000)          # no mixture fit → no score axis
    with pytest.raises(ValueError):
        plot_perturb_score(obj, target_gene_ident="G1")


def test_perturb_score_deterministic_jitter():
    obj, _, _ = _fitted()
    a = plot_perturb_score(obj, target_gene_ident="G1", seed=7)
    b = plot_perturb_score(obj, target_gene_ident="G1", seed=7)
    ya = a.axes[0].collections[0].get_offsets()
    yb = b.axes[0].collections[0].get_offsets()
    assert np.allclose(ya, yb)


# ----------------------------------------------------------------------
# mixscape_heatmap
# ----------------------------------------------------------------------


def test_mixscape_heatmap_returns_figure():
    obj, _, _ = _fitted()
    fig = mixscape_heatmap(obj, ident_1="NT", ident_2="G1 KO", max_genes=6)
    assert fig.axes
    rows = [t.get_text() for t in fig.axes[1].get_yticklabels()]
    assert rows                                    # DE genes are the heatmap rows
    assert all(r.startswith("g") for r in rows)


def test_mixscape_heatmap_balanced_takes_both_directions():
    obj, _, _ = _fitted()
    both = mixscape_heatmap(obj, ident_1="NT", ident_2="G1 KO",
                            balanced=True, max_genes=3)
    pos_only = mixscape_heatmap(obj, ident_1="NT", ident_2="G1 KO",
                                balanced=False, max_genes=3)
    n_both = len(both.axes[1].get_yticklabels())
    n_pos = len(pos_only.axes[1].get_yticklabels())
    assert n_both > n_pos                          # the down-regulated block is added
    assert n_pos <= 3                              # max_genes caps each direction


def test_mixscape_heatmap_orders_cells_by_probability():
    """The posterior drives the order, not the class.

    Ordering by probability normally coincides with grouping by class (every KO
    outranks every NT), so the two are told apart by handing a few NT cells the
    top posterior: they must then lead the heatmap despite their class.
    """
    obj, guide, _ = _fitted()
    planted = list(np.array(obj.cell_names())[guide == "NT"][:5])
    obj.meta_data.loc[planted, "mixscape_class_p_ko"] = 1.0

    fig = mixscape_heatmap(obj, ident_1="NT", ident_2="G1 KO", max_genes=6)
    # The colour-bar row records each cell's class in plotted order; classes are
    # indexed by sorted name, so "G1 KO" is 0 and "NT" is 1.
    bar = fig.axes[0].images[0].get_array()[0].tolist()
    assert bar[:5] == [1] * 5                      # the planted NT cells lead
    assert bar[5] == 0                             # then the real knockouts
    assert set(bar) == {0, 1}


def test_mixscape_heatmap_prob_order_differs_from_shuffle():
    obj, _, _ = _fitted()
    ordered = mixscape_heatmap(obj, ident_1="NT", ident_2="G1 KO", max_genes=6)
    shuffled = mixscape_heatmap(obj, ident_1="NT", ident_2="G1 KO",
                                max_genes=6, order_by_prob=False, seed=3)
    assert not np.array_equal(ordered.axes[0].images[0].get_array()[0],
                              shuffled.axes[0].images[0].get_array()[0])


def test_mixscape_heatmap_max_cells_group():
    obj, _, _ = _fitted()
    fig = mixscape_heatmap(obj, ident_1="NT", ident_2="G1 KO",
                           max_genes=6, max_cells_group=10)
    bar = fig.axes[0].images[0].get_array()[0]
    assert len(bar) == 20                          # 10 per class


def test_mixscape_heatmap_preserves_idents():
    obj, _, _ = _fitted()
    before = list(obj.idents)
    mixscape_heatmap(obj, ident_1="NT", ident_2="G1 KO", max_genes=6)
    assert list(obj.idents) == before


def test_mixscape_heatmap_requires_mixscape_class():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    with pytest.raises(KeyError):
        mixscape_heatmap(obj, ident_1="NT", ident_2="G1 KO")


def test_mixscape_heatmap_unshuffled_is_deterministic():
    obj, _, _ = _fitted()
    a = mixscape_heatmap(obj, ident_1="NT", ident_2="G1 KO",
                         max_genes=6, order_by_prob=False, seed=3)
    b = mixscape_heatmap(obj, ident_1="NT", ident_2="G1 KO",
                         max_genes=6, order_by_prob=False, seed=3)
    assert np.array_equal(a.axes[0].images[0].get_array()[0],
                          b.axes[0].images[0].get_array()[0])


# ----------------------------------------------------------------------
# do_heatmap gained R's `cells` argument to support the ordering above
# ----------------------------------------------------------------------


def test_do_heatmap_cells_sets_order():
    obj, _, _ = _fitted()
    cells = obj.cell_names()[:6][::-1]
    fig = do_heatmap(obj, features=["g0", "g1"], layer="data", cells=cells)
    assert len(fig.axes[0].images[0].get_array()[0]) == 6


def test_do_heatmap_rejects_unknown_cells():
    obj, _, _ = _fitted()
    with pytest.raises(KeyError):
        do_heatmap(obj, features=["g0"], layer="data", cells=["nosuchcell"])


def test_do_heatmap_does_not_warn():
    """The colour-bar row uses gridspec_kw={"hspace": ...}, which makes a
    trailing fig.tight_layout() call incompatible — matplotlib warns and
    skips it. The call was a no-op (verified: identical axes geometry,
    byte-identical PNG with or without it), so it was removed rather than
    worked around."""
    obj, _, _ = _fitted()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fig = do_heatmap(obj, features=["g0", "g1"], layer="data")
    plt.close(fig)


def test_plot_perturb_score_honours_target_gene_class():
    """`target_gene_class` was documented and never read.

    R indexes the stored score frame by name — `prtb_score[, target.gene.class]`
    — where truecell hardcoded column 1. The two agree at the defaults, which is
    why it went unnoticed; they diverge the moment `run_mixscape(labels=...)`
    names the guide column something else, and the argument's whole purpose is
    to say so.
    """
    obj, _, _ = _fitted()
    scores = obj.misc["mixscape"]["PRTB"]["genes"]["G1"]["scores"]
    guide_col = [c for c in scores.columns if c != "pvec"][0]

    # A decoy column placed *before* the real one: positional access would now
    # read the decoy, so this pins name-based selection rather than luck.
    scores.insert(1, "decoy", "NOT-A-GUIDE")
    try:
        fig = plot_perturb_score(obj, target_gene_ident="G1",
                                 target_gene_class=guide_col,
                                 before_mixscape=True)
        labels = {t.get_text() for t in fig.axes[0].get_legend().get_texts()}
        assert "G1" in labels, f"guide label missing from {labels}"
        assert "NOT-A-GUIDE" not in labels
        plt.close(fig)
    finally:
        scores.drop(columns="decoy", inplace=True)


def test_plot_perturb_score_reports_an_absent_guide_column():
    """Naming a column that is not there should say so, not read a neighbour."""
    obj, _, _ = _fitted()
    scores = obj.misc["mixscape"]["PRTB"]["genes"]["G1"]["scores"]
    only_pvec = scores[["pvec"]]
    obj.misc["mixscape"]["PRTB"]["genes"]["G1"]["scores"] = only_pvec
    with pytest.raises(KeyError, match="No guide-label column"):
        plot_perturb_score(obj, target_gene_ident="G1")
