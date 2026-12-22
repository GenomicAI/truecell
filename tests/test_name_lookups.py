"""Reading an assay by cell and feature name, the same way in both classes (#255).

``Assay5.layer_data`` and the v3 ``Assay.subset`` looked each name up with
``list.index``: a scan per name, and a ``ValueError`` where the v3
``Assay.layer_data`` raised a ``KeyError`` naming what was missing.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import truecell as tc
from truecell.transfer import _data_rows

FEATURES = ["g1", "g2", "g3", "g4"]
CELLS = [f"c{i}" for i in range(1, 7)]
COUNTS = np.arange(1.0, 25.0).reshape(6, 4).T


def _dense(m):
    return m.toarray() if sp.issparse(m) else np.asarray(m)


def _object(use_v5, scaled=("g3", "g1")):
    """Counts 1 to 24 down the columns, ``data`` a tenth of them, and a scaled
    layer over two genes, as in the R snippets the expected values come from."""
    obj = tc.create_truecell_object(sp.csc_matrix(COUNTS), feature_names=FEATURES,
                                    cell_names=CELLS, use_v5=use_v5)
    assay = obj.get_assay()
    rows = COUNTS[[FEATURES.index(g) for g in scaled]]
    if use_v5:
        assay.set_layer_data("data", sp.csc_matrix(COUNTS / 10))
        assay.set_layer_data("scale.data", rows, feature_names=list(scaled))
    else:
        assay.data = sp.csc_matrix(COUNTS / 10)
        assay._set_layer("scale_data", rows, list(scaled))
    return obj


both = pytest.mark.parametrize("use_v5", [True, False])


@both
def test_rows_and_columns_come_in_the_order_asked(use_v5):
    assay = _object(use_v5).get_assay()
    got = _dense(assay.layer_data("counts", features=(g for g in ["g3", "g1", "g3"]),
                                  cells=["c5", "c2"]))
    np.testing.assert_array_equal(got, [[19, 7], [17, 5], [19, 7]])


@both
@pytest.mark.parametrize("asked, message", [
    ({"features": ["g3", "zz"]}, r"1 feature\(s\) not in layer 'counts', e.g. \['zz'\]"),
    ({"cells": ["c1", "zz"]}, r"1 cell\(s\) not in layer 'counts', e.g. \['zz'\]"),
])
def test_a_missing_name_is_the_same_key_error_in_both_classes(use_v5, asked, message):
    with pytest.raises(KeyError, match=message):
        _object(use_v5).get_assay().layer_data("counts", **asked)


@both
def test_subset_leaves_out_names_the_assay_lacks(use_v5):
    # SeuratObject 5.4.0: subset(assay, features = c("g1", "zz")) is 1 x 6 and
    # subset(assay, cells = c("c1", "zz")) is 4 x 1, for both classes. With none
    # found it stops, except that the v3 class returns no cells.
    assay = _object(use_v5).get_assay()
    assert assay.subset(features=["g1", "zz"]).features() == ["g1"]
    assert assay.subset(cells=["c1", "zz"]).cells() == ["c1"]
    with pytest.raises(KeyError, match="None of the features provided"):
        assay.subset(features=["zz"])
    with pytest.raises(KeyError, match="None of the cells provided"):
        assay.subset(cells=["zz"])
    assert assay.subset(features=[]).features() == []


class _Counted(str):
    """A name that counts how often it is compared with another."""

    compared = 0
    __hash__ = str.__hash__

    def __eq__(self, other):
        _Counted.compared += 1
        return str.__eq__(self, other)


@both
@pytest.mark.parametrize("read", [
    lambda a, cells, genes: a.layer_data("counts", cells=cells, features=genes),
    lambda a, cells, genes: a.subset(cells=cells, features=genes),
], ids=["layer_data", "subset"])
def test_a_lookup_does_not_scan_the_names(use_v5, read):
    """Counted, not timed: ``list.index`` compares about n * n / 2 names."""
    n = 600
    make = tc.create_assay5_object if use_v5 else tc.create_assay_object
    assay = make(counts=sp.csc_matrix(np.ones((n, n))),
                 feature_names=[f"g{i}" for i in range(n)],
                 cell_names=[f"c{i}" for i in range(n)])
    cells = [_Counted(f"c{i}") for i in range(n)]
    genes = [_Counted(f"g{i}") for i in range(n)]
    _Counted.compared = 0
    read(assay, cells, genes)
    assert _Counted.compared <= 20 * n


def test_mapping_names_a_missing_gene_rather_than_a_missing_layer():
    obj = _object(True)
    with pytest.raises(KeyError, match="zz"):
        _data_rows(obj, ["g1", "zz"])
    obj.get_assay()._drop_layer("data")
    with pytest.raises(ValueError, match="normalize_data"):
        _data_rows(obj, ["g1"])
