"""Tests for the pseudobulk DESeq2 branch of find_markers (test_use='deseq2')."""
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

pytest.importorskip("pydeseq2")

from truecell import create_truecell_object, find_all_markers, find_markers  # noqa: E402
from truecell.preprocessing import normalize_data  # noqa: E402


@pytest.fixture
def pseudobulk_obj():
    """120 cells, 40 genes, 6 donors (3 per condition). gene-0 up in A, gene-1 up in B."""
    rng = np.random.default_rng(0)
    n_genes, per = 40, 20
    cond_of = {"d1": "A", "d2": "A", "d3": "A", "d4": "B", "d5": "B", "d6": "B"}
    blocks, cells, donor_col, cond_col = [], [], [], []
    for d, cond in cond_of.items():
        X = rng.poisson(2.0, size=(n_genes, per)).astype(float)
        X[0 if cond == "A" else 1] += rng.poisson(20, size=per)
        blocks.append(X)
        cells += [f"{d}_c{j}" for j in range(per)]
        donor_col += [d] * per
        cond_col += [cond] * per
    obj = create_truecell_object(
        counts=sp.csc_matrix(np.hstack(blocks)),
        feature_names=[f"gene-{i}" for i in range(n_genes)],
        cell_names=cells,
    )
    obj.meta_data["donor"] = donor_col
    obj.idents = cond_col
    normalize_data(obj)
    return obj


def test_deseq2_recovers_planted_de_genes(pseudobulk_obj):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # silence pydeseq2 small-panel convergence notes
        res = find_markers(
            pseudobulk_obj, ident_1="A", ident_2="B", test_use="deseq2",
            sample_col="donor", min_pct=0.0, logfc_threshold=0.0,
        )

    assert list(res.columns) == ["p_val", "avg_log2FC", "pct.1", "pct.2", "p_val_adj",
                                 "p_val_adj_bh"]
    # gene-0 is up in A -> positive LFC and significant.
    assert res.loc["gene-0", "avg_log2FC"] > 0
    assert res.loc["gene-0", "p_val_adj"] < 0.05
    # gene-1 is up in B -> down in A.
    assert res.loc["gene-1", "avg_log2FC"] < 0
    assert res.loc["gene-1", "p_val_adj"] < 0.05
    # A non-DE gene should not be significant.
    assert res.loc["gene-5", "p_val_adj"] > 0.05
    # Sorted by p_val ascending; a planted gene ranks first.
    assert res.index[0] in {"gene-0", "gene-1"}
    assert res["p_val"].is_monotonic_increasing


def test_deseq2_per_cell_refuses_counts_where_every_gene_has_a_zero(pseudobulk_obj):
    """Without sample_col every cell is a replicate, as in Seurat's DESeq2DETest.

    Every gene here has a zero in some cell, so DESeq2's median-of-ratios size
    factors do not exist, and estimateSizeFactors stops. So does this.
    """
    with pytest.raises(ValueError, match="at least one zero"):
        find_markers(pseudobulk_obj, ident_1="A", ident_2="B", test_use="deseq2",
                     min_pct=0.0)


def test_deseq2_unknown_sample_col_raises(pseudobulk_obj):
    with pytest.raises(KeyError, match="not found in meta_data"):
        find_markers(
            pseudobulk_obj, ident_1="A", ident_2="B",
            test_use="deseq2", sample_col="nope",
        )


def test_deseq2_warns_on_too_few_replicates(pseudobulk_obj):
    # A = 2 donors, B = 1 donor -> fewer than 2 replicates in group B.
    keep = [c for c, d in zip(pseudobulk_obj.cell_names(), pseudobulk_obj.meta_data["donor"])
            if d in ("d1", "d2", "d4")]
    sub = pseudobulk_obj.subset(cells=keep)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        with pytest.warns(RuntimeWarning, match="replicate"):
            res = find_markers(
                sub, ident_1="A", ident_2="B", test_use="deseq2",
                sample_col="donor", min_pct=0.0, logfc_threshold=0.0,
            )
    assert len(res) > 0


def test_find_all_markers_keeps_the_sample_level_column(pseudobulk_obj):
    """#426: per cluster, before `return_thresh`, and in a table with no rows too."""
    ask = {"test_use": "deseq2", "sample_col": "donor", "min_pct": 0.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = find_all_markers(pseudobulk_obj, **ask)
        one = find_markers(pseudobulk_obj, "A", **ask)
        empty = find_all_markers(pseudobulk_obj, min_cells_group=1000, **ask)
        no_gene = find_markers(pseudobulk_obj, "A", features=[], **ask)
    assert list(table.columns) == list(empty.columns)[-2:] + list(empty.columns)[:-2]
    assert table.columns[-1] == "p_val_adj_bh" and empty.empty
    in_a = table[table["cluster"] == "A"]["p_val_adj_bh"]
    assert len(in_a) and in_a.equals(one["p_val_adj_bh"][in_a.index])
    assert list(no_gene.columns) == list(one.columns)


def test_only_pos_drops_the_falling_genes_after_the_sample_level_test(pseudobulk_obj):
    """#430: the same rows as without `only_pos`, falling genes left out. The per-cell
    test drops them first, as Seurat does (test_deseq2_with_only_pos_fits_the_genes_
    seurat_fits in test_markers_fold_change_vs_seurat.py)."""
    ask = {"test_use": "deseq2", "sample_col": "donor", "min_pct": 0.0}
    for a, b in (("A", "B"), ("B", "A")):
        every = find_markers(pseudobulk_obj, a, b, **ask)
        assert (every["avg_log2FC"] < 0).any()
        pd.testing.assert_frame_equal(
            find_markers(pseudobulk_obj, a, b, only_pos=True, **ask),
            every[every["avg_log2FC"] > 0],
        )
    tables = [find_all_markers(pseudobulk_obj, only_pos=up, return_thresh=None, **ask)
              for up in (True, False)]
    pd.testing.assert_frame_equal(tables[0], tables[1][tables[1]["avg_log2FC"] > 0])


@pytest.mark.parametrize("test_use", ["wilcox", "t", "bimod", "LR", "negbinom", "poisson",
                                      "mast", "roc"])
def test_a_test_that_ignores_sample_col_says_so(pseudobulk_obj, test_use):
    """#430: once, from find_all_markers too, and with the results unchanged."""
    message = f"sample_col is only used by the test 'deseq2'. {test_use!r} ignores it"
    for function, groups in ((find_markers, ("A", "B")), (find_all_markers, ())):
        with warnings.catch_warnings(record=True) as before:
            warnings.simplefilter("always")
            want = function(pseudobulk_obj, *groups, test_use=test_use)
        with warnings.catch_warnings(record=True) as after:
            warnings.simplefilter("always")
            got = function(pseudobulk_obj, *groups, test_use=test_use, sample_col="donor")
        pd.testing.assert_frame_equal(got, want)
        said = [w for w in after if "sample_col" in str(w.message)]
        assert len(said) == 1 and message in str(said[0].message)
        assert said[0].filename == __file__
        assert not [w for w in before if "sample_col" in str(w.message)]


def test_deseq2_does_not_warn_about_sample_col(pseudobulk_obj):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        find_markers(pseudobulk_obj, "A", "B", test_use="deseq2", sample_col="donor")
        find_all_markers(pseudobulk_obj, test_use="deseq2", sample_col="donor")
    assert not [w for w in caught if "sample_col" in str(w.message)]


@pytest.mark.parametrize("test_use", ["wilcox", "t", "bimod", "roc", "deseq2"])
def test_a_test_that_ignores_latent_vars_says_so(pseudobulk_obj, test_use):
    """#426: Seurat warns that 'latent.vars' is only used for four tests."""
    ask = {"test_use": test_use, "min_pct": 0.0}
    if test_use == "deseq2":
        ask["sample_col"] = "donor"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = find_markers(pseudobulk_obj, "A", "B", **ask)
    with pytest.warns(UserWarning, match=f"latent_vars is only used .*{test_use!r} ignores it"):
        got = find_markers(pseudobulk_obj, "A", "B", latent_vars="nCount_RNA", **ask)
    assert got.equals(want)


def test_a_test_that_uses_latent_vars_does_not_warn_about_them(pseudobulk_obj):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for test_use in ("LR", "negbinom", "poisson", "mast"):
            find_markers(pseudobulk_obj, "A", "B", test_use=test_use, latent_vars="nCount_RNA")
        find_markers(pseudobulk_obj, "A", "B", test_use="wilcox")
    assert not [w for w in caught if "latent_vars" in str(w.message)]


def test_benjamini_hochberg_finds_more_of_the_real_changes():
    """The figures in the changelog and the skill (#426): four donors per group, 150 of
    1,500 genes changed 1.7- to 4-fold, biological dispersion 0.1, over four draws."""
    donors, genes, changed = 4, 1500, 150
    found = {"p_val_adj": [], "p_val_adj_bh": []}
    false = {"p_val_adj": [], "p_val_adj_bh": []}
    rising = []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        mean = np.exp(rng.normal(3.5, 1.2, genes))
        lfc = np.zeros(genes)
        lfc[:changed] = rng.choice([-1, 1], changed) * rng.uniform(0.8, 2, changed)
        profiles = []
        for d in range(2 * donors):
            mu = mean * rng.uniform(0.7, 1.4) * 2.0 ** (lfc * (d < donors))
            profiles.append(rng.poisson(mu * rng.gamma(1 / 0.1, 0.1, genes)))
        obj = create_truecell_object(
            counts=sp.csc_matrix(np.column_stack(profiles).astype(float)),
            feature_names=[f"g{i}" for i in range(genes)],
            cell_names=[f"d{d}" for d in range(2 * donors)],
        )
        obj.idents = ["A"] * donors + ["B"] * donors
        obj.meta_data["donor"] = obj.cell_names()
        normalize_data(obj)
        res = find_markers(obj, "A", "B", test_use="deseq2", sample_col="donor")
        real = np.array([int(g[1:]) < changed for g in res.index])
        for column, shares in found.items():
            called = (res[column] < 0.05).to_numpy()
            shares.append((called & real).sum() / changed)
            false[column].append((called & ~real).sum() / max(called.sum(), 1))
        up = [f"g{i}" for i in np.flatnonzero(lfc > 0)]
        res_up = find_markers(obj, "A", "B", test_use="deseq2", sample_col="donor", only_pos=True)
        pd.testing.assert_frame_equal(res_up, res[res["avg_log2FC"] > 0])
        rising.append((res_up["p_val_adj_bh"].reindex(up) < 0.05).mean())
    assert np.mean(found["p_val_adj"]) == pytest.approx(0.36, abs=0.02)
    assert np.mean(found["p_val_adj_bh"]) == pytest.approx(0.65, abs=0.02)
    assert np.mean(false["p_val_adj_bh"]) == pytest.approx(0.07, abs=0.02)
    # 0.375 while `only_pos` dropped the falling genes before the test (#430).
    assert np.mean(rising) == pytest.approx(0.73, abs=0.03)
