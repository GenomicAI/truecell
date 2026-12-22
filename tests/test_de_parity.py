"""Regression guards for the DE defects T-de found against Seurat 5.5.1.

Both defects here were invisible to the suite: `find_markers` had tests, they
passed throughout, and neither the fold-change formula nor the negative-binomial
statistic was pinned to anything outside truecell itself.

Constants marked "R:" were read off a live Seurat 5.5.1 / MASS session on pbmc3k
clusters 0 vs 1 (695 vs 477 cells), not derived from truecell's own output.
"""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from truecell import create_truecell_object
from truecell.markers import PSEUDOCOUNT, find_markers
from truecell.preprocessing import normalize_data


# ---------------------------------------------------------------------------
# avg_log2FC — where the pseudocount goes
# ---------------------------------------------------------------------------

def _seurat_log2fc(mat1, mat2, pseudocount=1.0):
    """Seurat 5's `log1pdata.mean.fxn`, transcribed.

        log2((rowSums(expm1(x)) + pseudocount) / NCOL(x))

    Written out here rather than imported so the test compares against the R
    formula, not against whatever truecell currently does.
    """
    m1 = (np.expm1(mat1).sum(axis=1) + pseudocount) / mat1.shape[1]
    m2 = (np.expm1(mat2).sum(axis=1) + pseudocount) / mat2.shape[1]
    return np.log2(m1) - np.log2(m2)


@pytest.fixture
def two_group_object():
    """40 genes x 80 cells, with a block of genes silent in group A.

    The silent block is the point: that is where adding the pseudocount to the
    mean rather than the sum does its damage.
    """
    rng = np.random.default_rng(11)
    n1 = n2 = 40
    g = 40
    counts = rng.poisson(3.0, size=(g, n1 + n2)).astype(float)
    counts[:10, :n1] = 0.0          # silent in group A only
    counts[10:15, :] = 0.0          # silent everywhere
    obj = create_truecell_object(
        sp.csc_matrix(counts), assay="RNA",
        feature_names=[f"g{i}" for i in range(g)],
        cell_names=[f"c{i}" for i in range(n1 + n2)],
    )
    normalize_data(obj)
    obj.idents = ["A"] * n1 + ["B"] * n2
    return obj


def test_an_empty_comparison_group_names_the_ident_that_was_empty(two_group_object):
    # Both empty-group errors used to be reachable, but only the ident_1 one
    # said which ident it had looked for; the ident_2 branch raised a constant
    # string that named nothing.
    with pytest.raises(ValueError, match="identities in the object: nope$"):
        find_markers(two_group_object, ident_1="nope")
    with pytest.raises(ValueError, match="identities in the object: alsonope$"):
        find_markers(two_group_object, ident_1="A", ident_2="alsonope")


def test_a_lone_ident_says_there_is_nothing_to_compare_against(two_group_object):
    # `ident_2=None` means "every other ident", so when ident_1 is the only one
    # present the message has to describe that, not a missing ident_2.
    two_group_object.idents = ["A"] * len(two_group_object)
    with pytest.raises(ValueError, match="No cells left outside ident A"):
        find_markers(two_group_object, ident_1="A")


def test_log2fc_matches_seurats_formula(two_group_object):
    obj = two_group_object
    res = find_markers(obj, "A", "B", test_use="wilcox",
                       logfc_threshold=0, min_pct=0)
    assay = obj.assays["RNA"]
    data = assay.layer_data("data")
    X = np.asarray(data.todense() if hasattr(data, "todense") else data, dtype=float)
    names = list(assay.features())
    cells = list(assay.cells())
    idents = np.asarray([str(i) for i in obj.idents])
    i1 = [k for k, c in enumerate(cells) if idents[k] == "A"]
    i2 = [k for k, c in enumerate(cells) if idents[k] == "B"]
    want = pd.Series(_seurat_log2fc(X[:, i1], X[:, i2]), index=names)
    got = res["avg_log2FC"]
    shared = got.index.intersection(want.index)
    assert np.abs(got[shared] - want[shared]).max() < 1e-12


def test_pseudocount_goes_on_the_sum_not_the_mean(two_group_object):
    """The specific error, pinned.

    Adding the pseudocount to the mean is Seurat 4's formula; it floors the fold
    change of a gene that is silent in one group at roughly -1 instead of the
    large negative value the group size implies.
    """
    obj = two_group_object
    res = find_markers(obj, "A", "B", test_use="wilcox",
                       logfc_threshold=0, min_pct=0)
    assay = obj.assays["RNA"]
    data = assay.layer_data("data")
    X = np.asarray(data.todense() if hasattr(data, "todense") else data, dtype=float)
    names = list(assay.features())
    idents = np.asarray([str(i) for i in obj.idents])
    i1 = np.where(idents == "A")[0]
    i2 = np.where(idents == "B")[0]

    # Both candidate formulas, computed from the same matrix. An earlier version
    # of this test asserted only `fc < -4`, which BOTH formulas satisfy on this
    # fixture — it carried the name of the defect while proving nothing. Assert
    # the value, and assert it is not the other one.
    sum_form = _seurat_log2fc(X[:, i1], X[:, i2])
    e1, e2 = np.expm1(X[:, i1]).mean(axis=1), np.expm1(X[:, i2]).mean(axis=1)
    mean_form = np.log2(e1 + 1.0) - np.log2(e2 + 1.0)

    silent_in_a = [f"g{i}" for i in range(10)]
    rows = [names.index(g) for g in silent_in_a]
    got = res.loc[silent_in_a, "avg_log2FC"].to_numpy()
    assert np.abs(got - sum_form[rows]).max() < 1e-12
    assert np.abs(got - mean_form[rows]).min() > 1.0, (
        "silent-gene fold changes match the mean-pseudocount formula"
    )


def test_a_gene_silent_everywhere_has_zero_fold_change(two_group_object):
    res = find_markers(two_group_object, "A", "B", test_use="wilcox",
                       logfc_threshold=0, min_pct=0)
    # Both groups reduce to log2(pseudocount / n) with equal n, so the difference
    # is exactly 0 — a real constraint, since unequal group sizes would not
    # cancel and would show up as spurious signal.
    silent = [f"g{i}" for i in range(10, 15)]
    assert np.abs(res.loc[silent, "avg_log2FC"]).max() < 1e-12


def test_unequal_group_sizes_still_cancel_for_a_silent_gene():
    """With n1 != n2 a silent gene is log2(1/n1) - log2(1/n2), not 0."""
    rng = np.random.default_rng(3)
    counts = rng.poisson(3.0, size=(5, 90)).astype(float)
    counts[0, :] = 0.0
    obj = create_truecell_object(
        sp.csc_matrix(counts), assay="RNA",
        feature_names=[f"g{i}" for i in range(5)],
        cell_names=[f"c{i}" for i in range(90)],
    )
    normalize_data(obj)
    obj.idents = ["A"] * 60 + ["B"] * 30
    res = find_markers(obj, "A", "B", test_use="wilcox",
                       logfc_threshold=0, min_pct=0)
    want = np.log2(PSEUDOCOUNT / 60) - np.log2(PSEUDOCOUNT / 30)
    assert res.loc["g0", "avg_log2FC"] == pytest.approx(want, abs=1e-12)


def test_logfc_threshold_filters_on_the_corrected_value(two_group_object):
    """The fold change is not just reported — it gates what comes back.

    This is why the formula mattered enough to be a defect rather than a display
    quirk: on pbmc3k the wrong formula returned 2,298 genes at a 0.25 threshold
    where Seurat returned 11,931.
    """
    obj = two_group_object
    loose = find_markers(obj, "A", "B", test_use="wilcox",
                         logfc_threshold=0, min_pct=0)
    strict = find_markers(obj, "A", "B", test_use="wilcox",
                          logfc_threshold=4.0, min_pct=0)
    assert set(strict.index) == set(loose.index[np.abs(loose["avg_log2FC"]) >= 4.0])
    assert len(strict) < len(loose)


# ---------------------------------------------------------------------------
# negbinom — ML dispersion + Wald, not moment dispersion + LRT
# ---------------------------------------------------------------------------

def test_negbinom_matches_glm_nb_wald():
    """Against MASS::glm.nb's own p-value, on these exact counts.

    Seurat reads `summary(glm.nb(...))$coef[2, 4]` — a Wald p-value on an
    ML-estimated dispersion. The previous implementation fixed the dispersion by
    method of moments and ran a likelihood-ratio test instead, which on pbmc3k
    put HLA-DRA at 5.5e-128 against R's 1.1e-321.

    This compared against statsmodels' `NegativeBinomial` fit until that fit was
    replaced. It is not glm.nb: on the hit below the two differ by 1.5e-3 in p.
    The reference is R's, from `tests/data/make_negbinom_reference.R`.
    """
    import json
    from pathlib import Path

    data = Path(__file__).parent / "data"
    stored = {s["name"]: s["counts"] for s in
              json.loads((data / "negbinom_reference_counts.json").read_text())["synthetic"]}
    want = {s["name"]: s["p_val"] for s in
            json.loads((data / "r_negbinom_reference.json").read_text())["synthetic"]}

    rng = np.random.default_rng(5)
    n1 = n2 = 60
    counts = np.vstack([
        np.r_[rng.poisson(8.0, n1), rng.poisson(2.0, n2)],   # clearly different
        np.r_[rng.poisson(3.0, n1), rng.poisson(3.0, n2)],   # null
    ]).astype(float)
    # R was fitted on the stored counts; if the generator draws different ones,
    # the comparison below would be against the wrong fit.
    assert counts[0].tolist() == stored["seed5_hit"]
    assert counts[1].tolist() == stored["seed5_null"]
    obj = create_truecell_object(
        sp.csc_matrix(counts), assay="RNA", feature_names=["hit", "null"],
        cell_names=[f"c{i}" for i in range(n1 + n2)],
    )
    normalize_data(obj)
    obj.idents = ["A"] * n1 + ["B"] * n2
    res = find_markers(obj, "A", "B", test_use="negbinom",
                       logfc_threshold=0, min_pct=0)

    for gene, name in (("hit", "seed5_hit"), ("null", "seed5_null")):
        got = res.loc[gene, "p_val"]
        # `abs=0` matters. `pytest.approx` carries a default *absolute* tolerance
        # of 1e-12, which is larger than these p-values, so the plain form would
        # call any two tiny numbers equal and prove nothing. Setting abs=0 leaves
        # a pure relative comparison, which works at both ends of the range.
        assert got == pytest.approx(want[name], rel=1e-5, abs=0), gene

    assert res.loc["hit", "p_val"] < 1e-6
    assert res.loc["null", "p_val"] > 0.01


def test_negbinom_is_not_a_likelihood_ratio_test():
    """Guards the statistic, not just the plumbing.

    A moment-dispersion LRT and an ML-dispersion Wald test agree in direction and
    roughly in ranking, so a test asserting only "the hit is significant" passes
    under both. This asserts the actual number.
    """
    import statsmodels.api as sm
    from scipy.stats import chi2

    rng = np.random.default_rng(9)
    n = 60
    row = np.r_[rng.poisson(9.0, n), rng.poisson(2.0, n)].astype(float)
    obj = create_truecell_object(
        sp.csc_matrix(row.reshape(1, -1)), assay="RNA", feature_names=["hit"],
        cell_names=[f"c{i}" for i in range(2 * n)],
    )
    normalize_data(obj)
    obj.idents = ["A"] * n + ["B"] * n
    got = find_markers(obj, "A", "B", test_use="negbinom",
                       logfc_threshold=0, min_pct=0).loc["hit", "p_val"]

    grp = np.r_[np.zeros(n), np.ones(n)]
    m = row.mean()
    alpha = max((row.var() - m) / (m * m), 1e-6) if row.var() > m else 1e-6
    fam = sm.families.NegativeBinomial(alpha=alpha)
    full = sm.GLM(row, np.column_stack([np.ones(2 * n), grp]), family=fam).fit()
    red = sm.GLM(row, np.ones((2 * n, 1)), family=fam).fit()
    old = float(chi2.sf(max(red.deviance - full.deviance, 0.0), df=1))
    # Orders of magnitude, for the same reason as above: `!= approx(old)` with
    # approx's default 1e-12 absolute tolerance is trivially false for any pair
    # of small p-values, so that form of the assertion could never fail.
    assert abs(np.log10(got) - np.log10(old)) > 1.0, (
        f"negbinom still matches the old moment-dispersion LRT "
        f"(got {got:.3e}, old LRT {old:.3e})"
    )


# ---------------------------------------------------------------------------
# find_all_markers — Seurat's return.thresh, and the order rows come back in
# ---------------------------------------------------------------------------
#
# T1's handoff found this. On PBMC 3k, two clusters ended up with *identical*
# cell membership on both sides; on those two, truecell returned 190 and 383
# genes against Seurat's 151 and 242. Every extra row was a gene truecell agreed
# with Seurat about numerically (max |avg_log2FC diff| 4.9e-15) and that Seurat
# simply does not return: `FindAllMarkers(return.thresh = 1e-2)` drops
# everything with p_val >= 0.01. Applying the same filter reproduced Seurat's
# gene sets exactly, 151/151 and 242/242.

def _three_cluster_object():
    """3 clusters x 30 cells, each with one strong private marker.

    The rest of the genes are pure noise, which is what makes the threshold
    test meaningful: without a filter they still pass the pct and logfc
    pre-filters often enough to reach the output table.
    """
    rng = np.random.default_rng(4)
    g, n = 30, 30
    counts = rng.negative_binomial(4, 0.4, size=(g, 3 * n)).astype(float)
    counts[0, :n] += 30          # g0 marks cluster A
    counts[1, n:2 * n] += 30     # g1 marks cluster B
    counts[2, 2 * n:] += 30      # g2 marks cluster C
    obj = create_truecell_object(
        sp.csc_matrix(counts), assay="RNA",
        feature_names=[f"g{i}" for i in range(g)],
        cell_names=[f"c{i}" for i in range(3 * n)],
    )
    normalize_data(obj)
    obj.idents = ["0"] * n + ["1"] * n + ["2"] * n
    return obj


def test_find_all_markers_applies_seurats_return_thresh():
    from truecell.markers import find_all_markers

    obj = _three_cluster_object()
    unfiltered = find_all_markers(obj, return_thresh=None)
    default = find_all_markers(obj)

    # Anti-vacuity: the fixture must actually produce rows the filter removes,
    # or "all p_val < 0.01" below would hold no matter what the code did.
    assert (unfiltered["p_val"] >= 1e-2).any(), (
        "fixture yields no non-significant rows — the threshold assertions "
        "below would be vacuous"
    )
    assert len(default) < len(unfiltered)
    assert (default["p_val"] < 1e-2).all()
    # and the filter is the *only* difference: same rows otherwise
    kept = unfiltered[unfiltered["p_val"] < 1e-2]
    assert set(zip(default["cluster"], default["gene"])) == \
        set(zip(kept["cluster"], kept["gene"]))


def test_find_all_markers_return_thresh_is_configurable():
    from truecell.markers import find_all_markers

    obj = _three_cluster_object()
    loose = find_all_markers(obj, return_thresh=0.5)
    tight = find_all_markers(obj, return_thresh=1e-6)
    assert len(tight) < len(loose)
    assert (loose["p_val"] < 0.5).all()
    assert (tight["p_val"] < 1e-6).all()


def _tied_marker_object():
    """Six markers that separate the two groups *perfectly*, at six magnitudes.

    A Wilcoxon test on a perfect separation gives the maximal U statistic no
    matter how large the gap is, so all six genes come back with the same
    p-value while their fold changes differ by an order of magnitude. That is
    the real situation this ordering exists for: on PBMC 3k, Seurat reported
    between 40 and 302 genes per cluster tied at exactly p = 0.

    The `arange` matters. Every marker must have the *same* pattern of ties
    within itself — 25 distinct positive values against 25 zeros — because the
    normal approximation carries a tie correction that depends on that pattern.
    Draw the group-A values randomly and the six p-values land within a few
    parts in a thousand of each other instead of on top of each other, which is
    close enough to look tied and not close enough to be.
    """
    rng = np.random.default_rng(7)
    g, n = 20, 25
    counts = rng.integers(0, 3, size=(g, 2 * n)).astype(float)
    for i, lift in enumerate([10, 20, 40, 80, 160, 320]):
        counts[i, :n] = lift + np.arange(n)                 # group A, well clear
        counts[i, n:] = 0.0
    obj = create_truecell_object(
        sp.csc_matrix(counts), assay="RNA",
        feature_names=[f"g{i}" for i in range(g)],
        cell_names=[f"c{i}" for i in range(2 * n)],
    )
    normalize_data(obj)
    obj.idents = ["0"] * n + ["1"] * n
    return obj


def test_find_all_markers_orders_ties_the_way_seurat_5_does():
    """Seurat 5.5.1 orders each cluster by `order(p_val, -abs(pct.1 - pct.2))`.

    This is not cosmetic. Without the tie-break, "the top N markers" — which is
    what every tutorial in the suite prints — is decided by incoming row order
    among the genes that tie, and the strongest markers are exactly the ones
    that tie.

    R, on this exact fixture (counts exported and read into Seurat 5.5.1): the
    six markers tie on p_val (9.728486e-11) *and* on |pct.1 - pct.2| (1.0), and
    come back in feature order g0..g5 in both clusters — ascending fold change.
    This test used to assert descending fold change, older Seurat's
    `-gde[, 2]`, which reverses that block.
    """
    from truecell.markers import find_all_markers

    got = find_all_markers(_tied_marker_object())
    checked = 0
    for cluster in ("0", "1"):
        block = got[got["cluster"] == cluster]
        assert list(block["gene"].iloc[:6]) == [f"g{i}" for i in range(6)]
        p = block["p_val"].to_numpy()
        gap = np.abs(block["pct.1"] - block["pct.2"]).to_numpy()
        assert np.all(np.diff(p) >= 0), f"cluster {cluster} not sorted by p_val"
        ties = p[:-1] == p[1:]
        checked += int(ties.sum())
        assert np.all(np.diff(gap)[ties] <= 0), (
            f"cluster {cluster} does not break p_val ties on |pct.1 - pct.2|"
        )
    # Anti-vacuity: the six-way tie has to exist in both clusters, or the
    # feature-order assertion above says nothing about the tie-break.
    assert checked >= 10, (
        f"fixture produced only {checked} tied adjacent pairs — the tie-break "
        f"assertion would be vacuous"
    )


def test_cluster_labels_are_ordered_numerically_past_ten():
    """`sorted()` on strings puts "10" before "2".

    Seurat's identities are a factor ordered 0, 1, ... 10, 11, so a dataset
    with eleven or more clusters came back in a different cluster order —
    silently, and only past ten clusters, which is why every tutorial in the
    suite (eight and nine clusters on PBMC 3k) missed it.
    """
    from truecell._utils import ident_sort_key as _ident_sort_key

    labels = [str(i) for i in range(12)]
    assert sorted(labels, key=_ident_sort_key) == labels
    assert sorted(labels) != labels          # the bug this replaces
    # non-numeric labels still sort, and sort after the numeric ones
    mixed = sorted(["B", "2", "10", "CD4 T"], key=_ident_sort_key)
    assert mixed == ["2", "10", "B", "CD4 T"]


# ---------------------------------------------------------------------------
# poisson — the other half of GLMDETest
# ---------------------------------------------------------------------------

def test_poisson_matches_glm_poisson_wald():
    """Against R's `glm(family = poisson)` on these exact counts.

    Seurat's `GLMDETest` reads `summary(glm(fmla, family = "poisson"))$coef[2, 4]`
    — a Wald z-test, because a Poisson GLM holds its dispersion at 1 and so
    reports z rather than t. Verified against Seurat 5.5.1 on pbmc3k clusters
    0 vs 1: 50/50 on the top 50 genes, p-value Spearman 0.9999984 on genes
    detected above 5 %.

    The reference was statsmodels' Poisson GLM until #235; it starts and stops
    IRLS by other rules than `glm` and is 8e-5 away from R on the hit. The constants
    are `sprintf("%a", summary(glm(y ~ g, family = poisson))$coef[2, 4])` in
    R 4.6.1 on the counts drawn here (written out from Python).
    """
    want = {"hit": float.fromhex("0x1.5a8a0bec6d788p-138"),
            "null": float.fromhex("0x1.bfc3dc761b64p-1")}

    rng = np.random.default_rng(5)
    n1 = n2 = 60
    counts = np.vstack([
        np.r_[rng.poisson(8.0, n1), rng.poisson(2.0, n2)],   # clearly different
        np.r_[rng.poisson(3.0, n1), rng.poisson(3.0, n2)],   # null
    ]).astype(float)
    obj = create_truecell_object(
        sp.csc_matrix(counts), assay="RNA", feature_names=["hit", "null"],
        cell_names=[f"c{i}" for i in range(n1 + n2)],
    )
    normalize_data(obj)
    obj.idents = ["A"] * n1 + ["B"] * n2
    res = find_markers(obj, "A", "B", test_use="poisson",
                       logfc_threshold=0, min_pct=0)

    for gene in ("hit", "null"):
        # `abs=0` for the same reason as the negbinom test above: approx's
        # default 1e-12 absolute tolerance exceeds these p-values, so the plain
        # form would call any two tiny numbers equal. The fit starts and stops
        # as R's does and is deterministic, so this one can be tight.
        assert res.loc[gene, "p_val"] == pytest.approx(want[gene], rel=1e-12, abs=0), gene

    assert res.loc["hit", "p_val"] < 1e-6
    assert res.loc["null", "p_val"] > 0.01


def test_poisson_reads_counts_not_the_data_layer():
    """`poisson` is one of the three counts-based tests, with negbinom and deseq2.

    Seurat's `DEmethods_counts()` is exactly `negbinom`, `poisson`, `DESeq2`, and
    `FindMarkers.Assay` switches the slot to "counts" for them. Running a Poisson
    GLM on log-normalized values instead would still return plausible p-values —
    that is what makes it worth pinning.
    """
    import statsmodels.api as sm

    rng = np.random.default_rng(17)
    n1 = n2 = 50
    row = np.r_[rng.poisson(7.0, n1), rng.poisson(2.0, n2)].astype(float)
    obj = create_truecell_object(
        sp.csc_matrix(row.reshape(1, -1)), assay="RNA", feature_names=["hit"],
        cell_names=[f"c{i}" for i in range(n1 + n2)],
    )
    normalize_data(obj)          # makes `data` differ sharply from `counts`
    obj.idents = ["A"] * n1 + ["B"] * n2
    got = find_markers(obj, "A", "B", test_use="poisson",
                       logfc_threshold=0, min_pct=0).loc["hit", "p_val"]

    grp = np.r_[np.zeros(n1), np.ones(n2)]
    X = sm.add_constant(grp)
    # R's glm(family = poisson) on these counts (#235; see the test above).
    from_counts = float.fromhex("0x1.40d67382f9f71p-81")
    data_layer = np.asarray(
        obj.assays["RNA"].layer_data("data").todense()).ravel()
    from_data = sm.GLM(data_layer, X, family=sm.families.Poisson()).fit().pvalues[1]

    assert got == pytest.approx(from_counts, rel=1e-12, abs=0)
    # Anti-vacuity: the two layers must actually give different answers, or the
    # assertion above would hold whichever layer were read.
    assert abs(np.log10(from_counts) - np.log10(from_data)) > 1.0


def test_poisson_is_not_negbinom():
    """Dispatching `poisson` to the negbinom fitter would pass a weaker test.

    The two agree closely on equidispersed data — which is what a synthetic
    Poisson fixture produces — so "poisson returns something sensible" cannot
    tell them apart. On overdispersed counts they separate by construction:
    fixing the dispersion at 1 understates the variance, so the standard error
    comes out too small and the p-value too extreme. That is also the
    anti-conservatism the `_poisson_pvalue` docstring warns about, so this
    pins the warning as well as the dispatch.
    """
    rng = np.random.default_rng(23)
    n1 = n2 = 80
    # Negative-binomial counts: mean ~6 vs ~3, variance well above the mean.
    row = np.r_[rng.negative_binomial(2, 2 / (2 + 6.0), n1),
                rng.negative_binomial(2, 2 / (2 + 3.0), n2)].astype(float)
    obj = create_truecell_object(
        sp.csc_matrix(row.reshape(1, -1)), assay="RNA", feature_names=["hit"],
        cell_names=[f"c{i}" for i in range(n1 + n2)],
    )
    normalize_data(obj)
    obj.idents = ["A"] * n1 + ["B"] * n2
    kw = dict(logfc_threshold=0, min_pct=0)
    pois = find_markers(obj, "A", "B", test_use="poisson", **kw).loc["hit", "p_val"]
    nb = find_markers(obj, "A", "B", test_use="negbinom", **kw).loc["hit", "p_val"]

    assert pois < nb, (
        f"poisson ({pois:.3e}) should be more extreme than negbinom ({nb:.3e}) "
        f"on overdispersed counts"
    )
    assert abs(np.log10(pois) - np.log10(nb)) > 0.5, (
        f"poisson and negbinom are too close ({pois:.3e} vs {nb:.3e}) — "
        f"poisson may be dispatching to the negative-binomial fitter"
    )


def test_poisson_honours_latent_vars():
    """`poisson` is in Seurat's `DEmethods_latent()`, alongside negbinom/MAST/LR.

    A covariate that carries the group signal should pull the group term's
    p-value up when it is regressed out; if `latent_vars` were silently dropped
    for this test — the failure mode when a new test is added to the dispatch
    but not to the covariate tuple — the two calls would agree exactly.
    """
    rng = np.random.default_rng(31)
    n1 = n2 = 70
    row = np.r_[rng.poisson(7.0, n1), rng.poisson(3.0, n2)].astype(float)
    obj = create_truecell_object(
        sp.csc_matrix(row.reshape(1, -1)), assay="RNA", feature_names=["hit"],
        cell_names=[f"c{i}" for i in range(n1 + n2)],
    )
    normalize_data(obj)
    obj.idents = ["A"] * n1 + ["B"] * n2
    # A covariate almost collinear with the group split.
    obj.meta_data["cov"] = np.r_[np.ones(n1), np.zeros(n2)] + rng.normal(0, 0.1, n1 + n2)

    kw = dict(logfc_threshold=0, min_pct=0)
    plain = find_markers(obj, "A", "B", test_use="poisson", **kw).loc["hit", "p_val"]
    adjusted = find_markers(obj, "A", "B", test_use="poisson",
                            latent_vars=["cov"], **kw).loc["hit", "p_val"]

    assert plain != adjusted, "latent_vars had no effect on the poisson test"
    assert adjusted > plain
