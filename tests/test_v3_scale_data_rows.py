"""A v3 assay's scale_data read by gene name gives that gene's row (#192).

scale_data holds only the scaled (variable) features, but layer_data looked
rows up in the assay's full gene list, so most genes read another gene's row
or raised IndexError: 301 of 2,000 on PBMC 3k. The v3 layer is `scale_data`
and the v5 one `scale.data`; each refused the other's name.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc


@pytest.fixture(scope="module")
def v3():
    rng = np.random.default_rng(0)
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(1.0, (300, 120)).astype(float)),
        feature_names=[f"g{i}" for i in range(300)], cell_names=[f"c{i}" for i in range(120)],
        use_v5=False)
    tc.normalize_data(obj)
    tc.find_variable_features(obj, nfeatures=100)
    tc.scale_data(obj)
    return obj.get_assay()


def _dense(m):
    return m.toarray() if sp.issparse(m) else np.asarray(m)


def test_every_scaled_gene_read_by_name_is_its_row(v3):
    names = v3.features("scale_data")
    assert len(names) == 100 and names != v3.features()[:100]
    full = _dense(v3.layer_data("scale_data"))
    for i, gene in enumerate(names):
        np.testing.assert_array_equal(_dense(v3.layer_data("scale_data", features=[gene])).ravel(), full[i])
    picked = [names[7], names[3], names[50]]
    np.testing.assert_array_equal(_dense(v3.layer_data("scale_data", features=picked)), full[[7, 3, 50]])


def test_both_spellings_of_scale_data_work(v3):
    np.testing.assert_array_equal(_dense(v3.layer_data("scale.data")), _dense(v3.layer_data("scale_data")))
    gene = v3.features("scale.data")[5]
    np.testing.assert_array_equal(_dense(v3.layer_data("scale.data", features=[gene])),
                                  _dense(v3.layer_data("scale_data", features=[gene])))


def test_a_gene_the_layer_does_not_hold_is_an_error(v3):
    unscaled = next(g for g in v3.features() if g not in v3.features("scale_data"))
    with pytest.raises(KeyError, match="not in layer 'scale_data'"):
        v3.layer_data("scale_data", features=[unscaled])


def test_counts_and_cells_are_read_by_name_and_a_missing_cell_is_a_key_error(v3):
    counts = _dense(v3.layer_data("counts"))
    got = _dense(v3.layer_data("counts", features=["g9", "g2"], cells=["c5", "c0"]))
    np.testing.assert_array_equal(got, counts[[9, 2]][:, [5, 0]])
    with pytest.raises(KeyError, match="cell"):
        v3.layer_data("counts", cells=["nope"])


def test_names_may_come_as_a_generator_and_may_repeat(v3):
    """Names were walked twice, so a generator gave an empty selection."""
    counts = _dense(v3.layer_data("counts"))
    got = _dense(v3.layer_data("counts", features=(g for g in ["g3", "g1", "g3"]),
                               cells=iter(["c2", "c0"])))
    np.testing.assert_array_equal(got, counts[[3, 1, 3]][:, [2, 0]])
    names = v3.features("scale_data")
    full = _dense(v3.layer_data("scale_data"))
    got = _dense(v3.layer_data("scale_data", features=map(str, [names[4], names[4], names[0]])))
    np.testing.assert_array_equal(got, full[[4, 4, 0]])
