"""find_all_markers stops on a mistyped test and warns for a cluster it could
not test (#182).

It printed one line per cluster for any exception and returned an empty
table, so a mistyped `test_use` looked like "no markers". Seurat 6.0.1's
FindAllMarkers catches each cluster's error and warns once the loop is done:
"No DE genes identified" for an empty table, then "When testing A versus all:"
with the reason (checked with a 400 x 300 Poisson matrix: one identity, and
return.thresh = 0). truecell stops on an unknown test before any cluster is
tested, which goes beyond Seurat (there it warns "No DE genes identified",
"The following tests were not performed" and once per cluster, and returns no
rows). find_conserved_markers checks the name first too.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
import truecell.markers as markers_mod


def _toy(kinds=("A", "B", "C"), n_cells=120, n_genes=80):
    rng = np.random.default_rng(0)
    kind = np.arange(n_cells) % len(kinds)
    mean = np.full((n_genes, 1), 0.5) * np.where(np.arange(n_genes)[:, None] // 10 == kind, 6.0, 1.0)
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(mean).astype(float)),
        feature_names=[f"g{i}" for i in range(n_genes)],
        cell_names=[f"c{i}" for i in range(n_cells)])
    obj.idents = pd.Categorical(np.array(kinds)[kind])
    tc.normalize_data(obj)
    return obj


def _run(obj, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = tc.find_all_markers(obj, **kw)
    return out, [x for x in w if issubclass(x.category, RuntimeWarning)]


def test_a_mistyped_test_stops_before_any_cluster(monkeypatch):
    calls = []
    real = markers_mod.find_markers
    monkeypatch.setattr(markers_mod, "find_markers", lambda *a, **k: calls.append(1) or real(*a, **k))
    with pytest.raises(ValueError, match="Unsupported test_use: 'wilcoxon_typo'. Use 'wilcox'"):
        tc.find_all_markers(_toy(), test_use="wilcoxon_typo")
    assert calls == []


def test_find_markers_stops_on_a_mistyped_test_even_when_no_gene_passes():
    """It used to check the name only after the pre-filters, so a typo with
    every gene filtered out returned an empty table."""
    with pytest.raises(ValueError, match="Unsupported test_use"):
        tc.find_markers(_toy(), ident_1="A", test_use="typo", min_pct=0.999,
                        logfc_threshold=5)


@pytest.mark.parametrize("name", ["MAST", "DESeq2", "Wilcox", "roc "])
def test_test_names_are_case_and_space_sensitive_as_seurats_are(name):
    with pytest.raises(ValueError, match="Unsupported test_use"):
        markers_mod._check_test_use(name)


def test_find_conserved_markers_stops_on_a_mistyped_test_before_any_level():
    """It warned per level and then raised a misleading "No level ... yielded
    markers"."""
    obj = _toy()
    obj.meta_data["stim"] = np.where(np.arange(obj.meta_data.shape[0]) % 2, "CTRL", "STIM")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="Unsupported test_use: 'typo'"):
            tc.find_conserved_markers(obj, ident_1="A", grouping_var="stim", test_use="typo")


def test_a_real_per_cluster_failure_is_reported():
    """DESeq2 per cell on sparse toy counts fails in every cluster for a data
    reason (every gene has a zero); each failure is a warning, not a print."""
    pytest.importorskip("pydeseq2")
    out, w = _run(_toy(), test_use="deseq2")
    assert len(out) == 0
    messages = [str(x.message) for x in w]
    assert messages[0] == "No DE genes identified"
    assert [m.split(":")[0] for m in messages[1:]] == [
        f"The test was not performed when testing {c} versus all" for c in "ABC"]


def test_every_supported_test_name_is_accepted():
    assert markers_mod._TESTS == ("wilcox", "t", "bimod", "LR", "negbinom",
                                  "poisson", "mast", "deseq2", "roc")
    for name in markers_mod._TESTS:
        markers_mod._check_test_use(name)


def test_a_cluster_that_fails_is_left_out_with_a_warning(monkeypatch, capsys):
    real = markers_mod.find_markers

    def failing_for_b(seurat, ident_1, **kw):
        if ident_1 == "B":
            raise ValueError("Cell group 1 has fewer than 3 cells")
        return real(seurat, ident_1=ident_1, **kw)

    monkeypatch.setattr(markers_mod, "find_markers", failing_for_b)
    out, w = _run(_toy())
    assert set(out["cluster"]) == {"A", "C"}
    assert [str(x.message) for x in w] == [
        ("The test was not performed when testing B versus all: "
         "Cell group 1 has fewer than 3 cells")]
    assert w[0].filename == __file__  # points at the caller
    assert capsys.readouterr().out == ""


def test_an_unexpected_error_is_raised(monkeypatch):
    def broken(*a, **k):
        raise TypeError("a bug, not a cluster that cannot be tested")

    monkeypatch.setattr(markers_mod, "find_markers", broken)
    with pytest.raises(TypeError, match="a bug"):
        tc.find_all_markers(_toy())


def test_one_identity_warns_as_seurat_does():
    out, w = _run(_toy(kinds=("A",)))
    assert len(out) == 0
    assert list(out.columns) == ["p_val", "avg_log2FC", "pct.1", "pct.2", "p_val_adj",
                                 "cluster", "gene"]
    assert [str(x.message) for x in w] == [
        "No DE genes identified",
        ("The test was not performed when testing A versus all: "
         "No cells left outside ident A to compare against.")]


def test_an_empty_table_after_return_thresh_warns():
    out, w = _run(_toy(), return_thresh=0)
    assert len(out) == 0
    assert [str(x.message) for x in w] == ["No DE genes identified"]


def test_a_normal_run_says_nothing(capsys):
    out, w = _run(_toy(), only_pos=True)
    assert set(out["cluster"]) == {"A", "B", "C"}
    assert w == []
    assert capsys.readouterr().out == ""
