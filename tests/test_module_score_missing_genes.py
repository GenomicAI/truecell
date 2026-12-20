"""add_module_score with genes missing from the assay (#201).

Seurat 6.0.1's AddModuleScore warns with the names of a programme's missing
genes and keeps the rest once each (R's ``intersect``). If a programme is left
with none, it warns and matches every programme again ignoring case
(``CaseMatch``), and stops if one is still empty. truecell left missing genes
out silently and gave an empty programme a score of 0 in every cell, which
looked like a real result.

The messages below are Seurat's, from ``AddModuleScore`` run in R on the same
kinds of input.
"""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.module_score import add_module_score, cell_cycle_scoring


def _obj():
    rng = np.random.default_rng(1)
    names = ["Cd3e", "HLA-A", "MKI67"] + [f"g{i}" for i in range(3, 300)]
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(2.0, size=(300, 60)).astype(float)),
        feature_names=names, cell_names=[f"c{i}" for i in range(60)])
    tc.normalize_data(obj)
    return obj


def _score(features, **kw):
    obj = _obj()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        add_module_score(obj, features, ctrl=5, **kw)
    return obj.meta_data, w


def test_missing_genes_are_named_and_the_rest_scored():
    got, w = _score([["g10", "g11", "nope1", "nope2"]])
    assert [str(x.message) for x in w] == [
        ("The following features are not present in the object: nope1, nope2, "
         "not searching for symbol synonyms")]
    assert w[0].category is RuntimeWarning
    want, w2 = _score([["g10", "g11"]])
    assert not w2
    np.testing.assert_array_equal(got["Cluster1"], want["Cluster1"])


def test_the_warning_points_at_the_callers_line():
    _, w = _score({"p": ["g10", "nope"]})
    assert w[0].filename == __file__


def test_a_programme_with_no_gene_in_the_assay_raises_and_writes_nothing():
    obj = _obj()
    before = list(obj.meta_data.columns)
    with pytest.warns(RuntimeWarning) as w, pytest.raises(
            ValueError, match="following feature lists do not have enough features "
                              "present in the object: a\\."):
        add_module_score(obj, {"a": ["zz1", "zz2"], "b": ["g10", "g11"]}, ctrl=5)
    assert [str(x.message) for x in w] == [
        ("The following features are not present in the object: zz1, zz2, "
         "not searching for symbol synonyms"),
        ("Could not find enough features in the object from the following "
         "feature lists: a. Attempting to match case...")]
    assert list(obj.meta_data.columns) == before


def test_an_empty_programme_rematches_every_programme_ignoring_case():
    """In R the programme that had matches is matched again too, so "a" gains
    Cd3e, which its verbatim match (g10 only) had left out."""
    got, w = _score({"a": ["CD3E", "g10"], "b": ["mki67", "hla-a"]})
    assert "Attempting to match case" in str(w[-1].message)
    want, _ = _score({"a": ["Cd3e", "g10"], "b": ["MKI67", "HLA-A"]})
    for p in "ab":
        np.testing.assert_array_equal(got[p], want[p])


def test_a_gene_listed_twice_counts_once():
    got, w = _score([["g10", "g10", "g11", "nope", "nope"]])
    assert [str(x.message) for x in w] == [
        ("The following features are not present in the object: nope, "
         "not searching for symbol synonyms")]
    want, _ = _score([["g10", "g11"]])
    np.testing.assert_array_equal(got["Cluster1"], want["Cluster1"])


def test_search_names_the_genes_it_still_cannot_find():
    got, w = _score({"p": ["HLA.A", "g10", "nope"]}, search=True)
    assert [str(x.message) for x in w] == [
        ("The following features are not present in the object: HLA.A, nope, "
         "attempting to find updated synonyms"),
        "The following features are still not present in the object: nope"]
    want, _ = _score({"p": ["HLA-A", "g10"]})
    np.testing.assert_array_equal(got["p"], want["p"])


def test_cell_cycle_scoring_warns_at_the_caller_and_stops_without_genes():
    obj = _obj()
    # MKI67 is the one cell-cycle gene in the toy assay, and a G2/M one.
    with pytest.warns(RuntimeWarning) as w, pytest.raises(
            ValueError, match="present in the object: S\\.Score\\. "):
        cell_cycle_scoring(obj)
    assert w[0].filename == __file__
    assert "S.Score" not in obj.meta_data.columns

    obj = _obj()
    with pytest.warns(RuntimeWarning, match="not present in the object: PCNA") as w:
        cell_cycle_scoring(obj, s_features=["MKI67", "g20", "PCNA"],
                           g2m_features=["g30", "g31"])
    assert w[0].filename == __file__
    assert np.isfinite(obj.meta_data["S.Score"]).all()


def test_all_genes_present_says_nothing():
    _, w = _score({"a": ["g10", "g11"], "b": ["Cd3e", "HLA-A"]})
    assert not w
