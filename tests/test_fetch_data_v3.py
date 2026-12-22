"""`fetch_data` on a v3 assay with an empty slot (#397)."""
import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.assay import Assay

GENES, CELLS = [f"g{i}" for i in range(6)], [f"c{i}" for i in range(4)]
COUNTS = np.arange(24.0).reshape(6, 4)


def _object():
    obj = tc.create_truecell_object(sp.csc_matrix(COUNTS), feature_names=GENES, cell_names=CELLS,
                                    min_cells=0, min_features=0)
    v3 = Assay(counts=sp.csc_matrix(COUNTS), feature_names=GENES, cell_names=CELLS, key="rna_")
    obj.assays["RNA"] = v3
    return obj


def test_a_gene_of_an_assay_without_the_layer_is_reported():
    """An assay made from `data` alone, as `integrate_data` makes, has no counts."""
    obj = _object()
    obj.assays["Z"] = Assay(data=sp.csc_matrix(COUNTS + 1), feature_names=[f"z{i}" for i in range(6)],
                            cell_names=CELLS, key="z_")
    with pytest.warns(UserWarning, match="were not found .*z1"):
        got = obj.fetch_data(["g5", "z1"], layer="counts")
    assert got.columns.tolist() == ["g5"]
    np.testing.assert_array_equal(got["g5"], COUNTS[5])
    with pytest.raises(KeyError, match="None of the requested variables"):
        obj.fetch_data(["z_z1"], layer="counts")


@pytest.mark.parametrize("layer", [None, "data", "counts"])
def test_counts_stand_for_an_empty_data_slot(layer):
    obj = tc.diet_truecell(_object(), layers="counts")
    assert not obj.assays["RNA"].has_layer("data")
    np.testing.assert_array_equal(obj.fetch_data(["g2"], layer=layer)["g2"], COUNTS[2])
