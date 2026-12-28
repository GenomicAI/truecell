"""Mixscape with options away from their defaults, against Seurat 6.0.1.

The assay, the guide column and the control label ("ctrl") all have other names than the
defaults, so a default used by mistake finds nothing. `min_pct`, `pval_cutoff` and `de_test`
are fixed inside Seurat's functions; they are checked against `find_markers`.

Regenerate with:

    Rscript tests/data/make_mixscape_options_r_reference.R
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.dimreduc import DimReduc

R = json.loads(
    (Path(__file__).parent / "data" / "mixscape_options_r_reference.json").read_text())
COUNTS = np.array(R["counts"], float)
GENES = [f"g{i:02d}" for i in range(1, COUNTS.shape[0] + 1)]
CELLS = [f"c{i:03d}" for i in range(1, COUNTS.shape[1] + 1)]
NAMES = {"labels": "target", "nt_class": "ctrl"}


@pytest.fixture(scope="module")
def signed():
    obj = tc.create_truecell_object(sp.csc_matrix(COUNTS), feature_names=GENES, cell_names=CELLS,
                                    assay="Gene")
    obj.meta_data["target"] = R["guide"]
    tc.normalize_data(obj)
    obj.reductions["pca"] = DimReduc(np.array(R["space"]), CELLS, key="PC_", assay_used="Gene")
    tc.calc_perturb_sig(obj, assay="Gene", features=GENES, ndims=5, num_neighbors=10,
                        new_assay="SIG", **NAMES)
    return obj


@pytest.fixture()
def obj(signed):
    return signed.subset(cells=CELLS)


def _mixscape(obj, **options):
    tc.run_mixscape(obj, assay="SIG", de_assay="Gene", **NAMES, **options)
    return obj


def _lda(obj, **options):
    tc.mixscape_lda(obj, assay="SIG", de_assay="Gene", npcs=4, **NAMES, **options)
    return obj


def test_each_option_changes_seurats_answer():
    assert R["versions"]["Seurat"] == "6.0.1"
    for group in ("mixscape", "lda"):
        for case, answer in R[group].items():
            assert case == "default" or answer != R[group]["default"]


def test_calc_perturb_sig_new_assay(signed):
    assert set(signed.assays) == {"Gene", "SIG"}
    data = signed.assays["SIG"].layer_data("data")
    data = data.toarray() if sp.issparse(data) else np.asarray(data)
    np.testing.assert_allclose(data[:4], R["signature"], atol=1e-12)


@pytest.mark.parametrize("case, options", [
    ("default", {}), ("logfc_threshold", {"logfc_threshold": 0.8}), ("iter_num", {"iter_num": 1})])
def test_run_mixscape(obj, case, options):
    meta, r = _mixscape(obj, **options).meta_data, R["mixscape"][case]
    assert list(meta["mixscape_class"]) == r["class"]
    # "ctrl", as Seurat writes it. This said "NT" whatever the controls were called.
    assert list(meta["mixscape_class.global"]) == r["global"]
    p = meta["mixscape_class_p_ko"].to_numpy(float)
    np.testing.assert_allclose(np.nan_to_num(p), r["p"], atol=1e-9)


@pytest.mark.parametrize("case, options", [
    ("default", {}), ("logfc_threshold", {"logfc_threshold": 0.8})])
def test_mixscape_lda(obj, case, options):
    meta, r = _lda(obj, **options).meta_data, R["lda"][case]
    assert list(meta["lda_assignments"]) == r["assigned"]
    for column, posterior in r["posterior"].items():
        np.testing.assert_allclose(meta[column].to_numpy(float), posterior, atol=1e-9)


# Options Seurat fixes ----------------------------------------------------------------

@pytest.mark.parametrize("options", [
    {}, {"de_test": "t"}, {"min_pct": 0.97}, {"pval_cutoff": 0.2}])
@pytest.mark.parametrize("call", [_mixscape, _lda])
def test_de_options_choose_find_markers_genes(obj, call, options, capsys):
    call(obj, verbose=True, **options)
    said = capsys.readouterr().out
    obj.idents = R["guide"]
    counts = {}
    for given in (options, {}):
        given = {"de_test": "wilcox", "min_pct": 0.1, "pval_cutoff": 0.05, **given}
        for guide in sorted(set(R["guide"]) - {"ctrl"}):
            table = tc.find_markers(obj, guide, "ctrl", assay="Gene", test_use=given["de_test"],
                                    min_pct=given["min_pct"], logfc_threshold=0.25)
            counts.setdefault(guide, []).append(int((table["p_val_adj"] < given["pval_cutoff"]).sum()))
    for guide, (here, _) in counts.items():
        assert f"] {guide}: {here} DE genes" in said
    assert not options or any(here != usual for here, usual in counts.values())


def _lda_by_hand(obj, matrix, scale_max):
    """Each guide's DE genes scaled by its cells and the controls', PCA, then one LDA."""
    guide, blocks = np.array(R["guide"]), []
    obj.idents = list(guide)
    for name in sorted(set(guide) - {"ctrl"}):
        table = tc.find_markers(obj, name, "ctrl", assay="Gene", logfc_threshold=0.25, min_pct=0.1)
        rows = [GENES.index(g) for g in table.index[table["p_val_adj"] < 0.05]]
        if len(rows) < 5:
            continue
        near = np.isin(guide, [name, "ctrl"])
        x = matrix[rows]
        x = (x - x[:, near].mean(axis=1)[:, None]) / x[:, near].std(axis=1, ddof=1)[:, None]
        x = np.minimum(x, scale_max)
        blocks.append(x.T @ np.linalg.svd(x[:, near].T, full_matrices=False)[2][:4].T)
    space, classes = np.hstack(blocks), sorted(set(guide))
    means = np.array([space[guide == c].mean(axis=0) for c in classes])
    apart = space - means[np.searchsorted(classes, guide)]
    inverse = np.linalg.pinv(apart.T @ apart / (len(guide) - len(classes)))
    from_mean = space[:, None, :] - means
    density = np.exp(-np.einsum("nki,ij,nkj->nk", from_mean, inverse, from_mean) / 2)
    density *= [np.mean(guide == c) for c in classes]
    return density / density.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("stretch", [np.sqrt(180 / 176), 3.0])
def test_mixscape_lda_has_rs_scale_whatever_scikit_learns(obj, monkeypatch, stretch):
    """scikit-learn 1.10 stretched its scores by sqrt(cells / (cells - classes))."""
    from sklearn import discriminant_analysis

    class Stretched(discriminant_analysis.LinearDiscriminantAnalysis):
        def fit(self, X, y):
            super().fit(X, y)
            self.scalings_ = self.scalings_ * stretch
            return self

    usual = _lda(obj).reductions["lda"]
    monkeypatch.setattr(discriminant_analysis, "LinearDiscriminantAnalysis", Stretched)
    test_mixscape_lda(obj, "default", {})
    lda = obj.reductions["lda"]
    assert lda is not usual
    np.testing.assert_allclose(lda.cell_embeddings, usual.cell_embeddings, atol=1e-9)
    np.testing.assert_allclose(lda.feature_loadings, usual.feature_loadings, atol=1e-9)
    # MASS::lda scales the axes to a pooled within-class covariance of 1.
    guide, scores = np.array(R["guide"]), lda.cell_embeddings
    within = sum((guide == c).sum() * np.cov(scores[guide == c].T, bias=True) for c in set(guide))
    np.testing.assert_allclose(within / 176, np.eye(3), atol=1e-9)


def test_mixscape_lda_scale_max_and_layer(obj):
    data = obj.assays["SIG"].layer_data("data")
    data = data.toarray() if sp.issparse(data) else np.asarray(data)
    other = data[:, np.random.default_rng(0).permutation(len(CELLS))] + data
    obj.assays["SIG"].set_layer_data("other", other)
    answers = {}
    for matrix, options in ((data, {}), (data, {"scale_max": 0.5}), (other, {"layer": "other"})):
        ours = _lda(obj, **options).reductions["lda"].misc["posterior"]
        by_hand = _lda_by_hand(obj, matrix, options.get("scale_max", 10.0))
        np.testing.assert_allclose(ours, by_hand, atol=1e-7)
        answers[str(options)] = ours
    usual = answers.pop("{}")
    assert all(abs(a - usual).max() > 0.01 for a in answers.values())


def test_seeds_reach_the_random_numbers(obj, monkeypatch):
    import truecell.mixscape
    import truecell.reduction

    asked = []
    draw, svd = truecell.mixscape._RRandom, truecell.reduction._truncated_svd
    monkeypatch.setattr(truecell.mixscape, "_RRandom",
                        lambda seed: asked.append(seed) or draw(seed))
    monkeypatch.setattr(truecell.reduction, "_truncated_svd",
                        lambda x, k, seed: asked.append(seed) or svd(x, k, seed))
    _mixscape(obj, seed=5)
    assert set(asked) == {5}
    asked.clear()
    _lda(obj, seed=6)
    assert set(asked) == {6}


def test_an_earlier_calls_columns_go_from_the_same_table(obj):
    """`meta_data` stays the same table, for a caller who holds it, and pandas has no complaint."""
    table = obj.meta_data
    table["LDAP_gone"] = table["mixscape_class_p_kd"] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        _lda(_mixscape(obj))
    assert obj.meta_data is table
    assert not {"LDAP_gone", "mixscape_class_p_kd"} & set(table.columns)
