"""loadings and stdev work on the object, as Seurat's Loadings and Stdev (#196).

generics.embeddings(obj, "pca") worked, but loadings and stdev raised
NotImplementedError on a Truecell object although they work on the reduction.
Seurat's Embeddings, Loadings and Stdev take the object and a reduction name
that defaults to "pca".
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc


@pytest.fixture(scope="module")
def obj():
    rng = np.random.default_rng(0)
    o = tc.create_truecell_object(sp.csc_matrix(rng.poisson(1.5, (120, 60)).astype(float)),
                                  feature_names=[f"g{i}" for i in range(120)],
                                  cell_names=[f"c{i}" for i in range(60)])
    tc.normalize_data(o)
    tc.find_variable_features(o, nfeatures=40)
    tc.scale_data(o)
    # "pca" is not the first reduction, so a default of "the first one" fails
    tc.run_pca(o, n_pcs=4, reduction_name="pca2", reduction_key="PCB_")
    tc.run_pca(o, n_pcs=8)
    assert list(o.reductions)[0] == "pca2"
    return o


@pytest.mark.parametrize("name", ["embeddings", "loadings", "stdev"])
def test_each_reads_the_named_reduction_and_defaults_to_pca(obj, name):
    generic = getattr(tc.generics, name)
    for reduction in ("pca", "pca2"):
        np.testing.assert_array_equal(generic(obj, reduction), generic(obj.reductions[reduction]))
    np.testing.assert_array_equal(generic(obj), generic(obj.reductions["pca"]))
    assert np.asarray(generic(obj, "pca2")).shape[-1] == 4


def test_loadings_pass_projected_through(obj):
    dr = obj.reductions["pca"]
    np.testing.assert_array_equal(tc.generics.loadings(obj, "pca", projected=True),
                                  tc.generics.loadings(dr, projected=True))


@pytest.mark.parametrize("name", ["embeddings", "loadings", "stdev"])
def test_a_reduction_the_object_lacks_is_named(obj, name):
    with pytest.raises(KeyError, match=r"'umap' not found\. The object has \['pca2', 'pca'\]"):
        getattr(tc.generics, name)(obj, "umap")
