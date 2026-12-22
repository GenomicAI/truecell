"""`run_pca` keeps the total variance in ``misc["total.variance"]``, as RunPCA does.

The reference is ``tests/data/make_pca_total_variance_reference.R`` (Seurat 6.0.1).
"""
import json
from pathlib import Path

import numpy as np
import pytest

import truecell

REF = json.loads((Path(__file__).parent / "data" /
                  "pca_total_variance_r_reference.json").read_text())


@pytest.mark.filterwarnings("ignore")
def test_the_total_variance_is_seurats():
    x = np.array(REF["x"])
    genes = [f"g{i + 1}" for i in range(x.shape[0])]
    obj = truecell.create_truecell_object(np.abs(np.round(x)) + 1, feature_names=genes,
                                          cell_names=[f"c{i + 1}" for i in range(x.shape[1])])
    obj.get_assay().set_layer_data("scale.data", x)
    truecell.run_pca(obj, n_pcs=4, features=genes)
    pca = obj.reductions["pca"]
    np.testing.assert_allclose(pca.misc["total.variance"], REF["misc"]["total.variance"],
                               rtol=1e-12)
    # g5 is constant, so it adds nothing to the total. RunPCA leaves such a gene out
    # before the PCA too, so it is left out here to compare the SDs.
    truecell.run_pca(obj, n_pcs=4, features=[g for g in genes if g != "g5"])
    pca = obj.reductions["pca"]
    np.testing.assert_allclose(pca.misc["total.variance"], REF["misc"]["total.variance"],
                               rtol=1e-12)
    np.testing.assert_allclose(pca.stdev, REF["stdev"], rtol=1e-6)
