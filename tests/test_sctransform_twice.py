"""A second sctransform call refits the raw counts, as Seurat's does (#185).

The first call makes SCT the active assay, and truecell's `assay` defaults
to the active assay, so a second call (for example with another
vars_to_regress) modelled the SCT assay's corrected counts. Seurat 6.0.1's
default is assay = "RNA", and an explicit assay = "SCT" is switched to RNA
with a warning; two calls in a row give identical counts and scale.data
there (checked with a 400 x 300 Poisson matrix).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.sctransform import sctransform

SEURAT_WARNING = "Running SCTransform on the RNA assay while default assay is SCT."


def _toy(assay="RNA", n_cells=240, n_genes=300):
    """Counts with three planted cell types, 40 marker genes each."""
    rng = np.random.default_rng(0)
    kind = np.arange(n_cells) % 3
    mean = np.random.default_rng(1).gamma(0.6, 1.2, n_genes) + 0.05
    mean = mean[:, None] * np.where(np.arange(n_genes)[:, None] // 40 == kind, 4.0, 1.0)
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(mean).astype(float)), assay=assay,
        feature_names=[f"g{i}" for i in range(n_genes)],
        cell_names=[f"c{i}" for i in range(n_cells)])
    obj.meta_data["pm"] = rng.uniform(0, 5, n_cells)
    return obj


def _run(obj, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sctransform(obj, n_features=100, min_cells=3, seed=0, **kw)
    return [str(x.message) for x in w]


def _dense(m):
    return m.toarray() if sp.issparse(m) else np.asarray(m)


def _assert_same_sct(a, b, name_a="SCT", name_b="SCT"):
    sa, sb = a.assays[name_a], b.assays[name_b]
    for layer in ("counts", "data", "scale.data"):
        np.testing.assert_array_equal(_dense(sa.layers[layer]), _dense(sb.layers[layer]))
    assert list(sa.variable_features) == list(sb.variable_features)
    pd.testing.assert_frame_equal(sa.meta_data, sb.meta_data)


def test_a_second_call_gives_the_same_assay_as_one():
    once, twice = _toy(), _toy()
    _run(once)
    _run(twice)
    assert twice.active_assay == "SCT"
    messages = _run(twice)
    _assert_same_sct(once, twice)
    # Seurat's default path never reads the SCT assay, so it says nothing
    assert not any("Running SCTransform" in m for m in messages)


def test_a_second_call_with_vars_to_regress_is_a_single_call_with_it():
    """The issue's case: rerunning with a covariate after a plain run."""
    once, twice = _toy(), _toy()
    _run(once, vars_to_regress=["pm"])
    _run(twice)
    _run(twice, vars_to_regress=["pm"])
    _assert_same_sct(once, twice)


def test_naming_the_sct_assay_warns_and_uses_its_source():
    once, twice = _toy(), _toy()
    _run(once)
    _run(twice)
    messages = _run(twice, assay="SCT")
    assert SEURAT_WARNING in messages
    _assert_same_sct(once, twice)


def test_a_renamed_sct_assay_is_followed_back_too():
    once, twice = _toy(), _toy()
    _run(once)
    _run(twice, new_assay_name="SCT2")
    assert twice.active_assay == "SCT2"
    _run(twice)
    _assert_same_sct(once, twice)


def test_another_source_assay_is_followed_back():
    once, twice = _toy(assay="Spatial"), _toy(assay="Spatial")
    _run(once)
    _run(twice)
    _run(twice)
    _assert_same_sct(once, twice)
    assert twice.assays["SCT"].misc["SCTModel.list"]["model1"]["umi_assay"] == "Spatial"


def test_the_sct_assay_records_its_source_as_seurat_does():
    obj = _toy()
    _run(obj)
    assert obj.assays["SCT"].assay_orig == "RNA"
    assert tc.generics.default_assay(obj.assays["SCT"]) == "RNA"


def test_an_sct_assay_whose_source_is_gone_stops():
    obj = _toy()
    _run(obj)
    del obj.assays["RNA"]
    with pytest.raises(ValueError, match="no longer has"):
        _run(obj)


def test_an_unknown_assay_names_the_ones_there():
    with pytest.raises(KeyError, match="The object has"):
        _run(_toy(), assay="ADT")


def test_an_sct_assay_without_assay_orig_is_followed_by_its_model():
    """SCT assays made before assay_orig was recorded still carry the model's
    umi_assay; that is enough to find the source."""
    once, twice = _toy(assay="Spatial"), _toy(assay="Spatial")
    _run(once)
    _run(twice)
    twice.assays["SCT"].assay_orig = None
    _run(twice)
    _assert_same_sct(once, twice)
