"""add_module_score with genes missing from the assay (#201).

Seurat 6.0.1's AddModuleScore warns with the names of a programme's missing
genes and keeps the rest once each (R's ``intersect``). If a programme is left
with none, it warns and matches every programme again ignoring case
(``CaseMatch``), and stops if one is still empty. truecell left missing genes
out silently and gave an empty programme a score of 0 in every cell, which
looked like a real result.

The messages follow Seurat's, from ``AddModuleScore`` run in R on the same
kinds of input; truecell names unnamed programs (``Cluster1``) and ends its
error differently.
"""
import os
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell import module_score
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

    # The good program first: nothing is written for it either.
    with pytest.warns(RuntimeWarning), pytest.raises(ValueError, match="object: a\\."):
        add_module_score(obj, {"b": ["g10", "g11"], "a": ["zz1"]}, ctrl=5)
    assert list(obj.meta_data.columns) == before


def test_program_names_that_are_not_strings_are_named_too():
    obj = _obj()
    with pytest.warns(RuntimeWarning), pytest.raises(ValueError, match="object: 2\\."):
        add_module_score(obj, {1: ["g10"], 2: ["zz"]}, ctrl=5)


def test_the_case_match_keeps_repeats_and_every_case_variant_as_r_does():
    """CaseMatch is an unlist with no unique: a feature two genes match is used
    twice. R itself fails when one gene matches two features that differ
    only in case; truecell uses both, in feature order."""
    feats = ["Cd3e", "g1", "CD3E"]
    with pytest.warns(RuntimeWarning) as w1:
        twice = module_score._match_programs([["CD3E", "cd3e"]], ["a"], ["Cd3e", "g1"], False)
    with pytest.warns(RuntimeWarning) as w2:
        both = module_score._match_programs([["cd3e"]], ["a"], feats, False)
    assert twice == [["Cd3e", "Cd3e"]]
    assert both == [["Cd3e", "CD3E"]]
    assert "Attempting to match case" in str(w1[-1].message)
    assert "Attempting to match case" in str(w2[-1].message)


def test_a_file_beside_the_package_is_not_taken_for_part_of_it():
    """A user's ``truecell_script.py`` next to the package folder, or a
    ``truecellx`` package, must not be skipped as truecell's own frames."""
    beside = module_score._PACKAGE_DIR.rstrip(os.sep) + "_script.py"
    assert not beside.startswith(module_score._PACKAGE_DIR)


def test_the_warning_finds_the_caller_through_a_dotdot_import_path(tmp_path):
    """A notebook in tutorials/ that imports truecell through sys.path ".."
    gets frame file names with "..", which the skipped prefix must match."""
    repo = Path(module_score.__file__).parent.parent
    user = tmp_path / "truecell_user.py"
    user.write_text(textwrap.dedent(f"""
        import sys, warnings
        sys.path.insert(0, {os.path.join(str(repo), "tests", "..")!r})
        import numpy as np, scipy.sparse as sp, truecell as tc
        from truecell.module_score import add_module_score
        assert ".." in tc.__file__, tc.__file__
        counts = np.random.default_rng(0).poisson(2.0, (30, 10)).astype(float)
        obj = tc.create_truecell_object(sp.csc_matrix(counts),
            feature_names=[f"g{{i}}" for i in range(30)], cell_names=[f"c{{i}}" for i in range(10)])
        tc.normalize_data(obj)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            add_module_score(obj, [["g1", "nope"]], nbin=2, ctrl=2)
        print(w[0].filename)
    """))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, str(user)], capture_output=True, text=True, env=env,
                         cwd=tmp_path, check=True)
    assert out.stdout.strip() == str(user)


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


def test_a_set_of_genes_is_scored_in_sorted_order():
    """A set's own order changes from one Python process to the next, and with it the
    controls drawn for each gene, so the same call gave other scores each time."""
    genes = [f"g{i}" for i in range(20, 60)]
    want, _ = _score(genes)
    for features in (set(genes), [set(genes)], [frozenset(genes)], {"Cluster1": set(genes)}):
        got, _ = _score(features)
        np.testing.assert_array_equal(got["Cluster1"], want["Cluster1"])


@pytest.mark.parametrize("kind", [np.array, pd.Index, pd.Series, tuple])
def test_programmes_in_any_kind_of_list(kind):
    """A list of arrays was taken for one programme, and stopped with "unhashable type"."""
    want, _ = _score([["g10", "g11"], ["g20", "g21"]])
    got, _ = _score([kind(["g10", "g11"]), kind(["g20", "g21"])])
    np.testing.assert_array_equal(got[["Cluster1", "Cluster2"]], want[["Cluster1", "Cluster2"]])
    one, _ = _score(kind(["g10", "g11"]))
    np.testing.assert_array_equal(one["Cluster1"], want["Cluster1"])


def test_one_gene_may_be_given_as_a_string():
    """It was read letter by letter."""
    want, _ = _score({"p": ["g10"]})
    np.testing.assert_array_equal(_score({"p": "g10"})[0]["p"], want["p"])
    np.testing.assert_array_equal(_score("g10")[0]["Cluster1"], want["p"])
