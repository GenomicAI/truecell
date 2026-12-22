"""Mixscape reads a layer's rows by the layer's own genes, on v3 as on v5 (#296).

The constants are Seurat 6.0.1's CalcPerturbSig(slot = "scale.data", gd.class =
"gene", nt.cell.class = "NT", num.neighbors = 4, ndims = 2) on the counts,
embedding and labels of `_obj`, with ScaleData(features = G29 ... G10); it gives
the same values on a v3 and a v5 assay.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.dimreduc import DimReduc
from truecell.mixscape import _get_missing_perturb

GENES = [f"G{i}" for i in range(30)]
CELLS = [f"c{i}" for i in range(80)]
V5 = pytest.mark.parametrize("use_v5", [True, False], ids=["v5", "v3"])
KW = {"ndims": 2, "num_neighbors": 4}


def _obj(use_v5):
    i, j = np.meshgrid(np.arange(1, 31), np.arange(1, 81), indexing="ij")
    counts = ((i * 7 + j * 5 + (i * j) % 11) % 6 + 1).astype(float)
    o = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=GENES, cell_names=CELLS,
                                  use_v5=use_v5)
    tc.normalize_data(o)
    tc.scale_data(o, features=GENES[:9:-1])
    k = np.arange(80)
    o.reductions["pca"] = DimReduc(cell_embeddings=np.c_[k % 7 + k / 100, k % 5],
                                   cell_names=CELLS, key="PC_")
    o.meta_data["gene"] = np.where(k % 2 == 1, "NT", "KO")
    return o


def _rows(o, genes):
    prtb = o.assays["PRTB"]
    names = prtb.features("data")
    data = prtb.layer_data("data")
    data = np.asarray(data.toarray() if sp.issparse(data) else data)
    return data[[names.index(g) for g in genes]]


@V5
@pytest.mark.parametrize("features, genes, expected", [
    (GENES[10:20], ["G10", "G14", "G19"],
     [[-0.529243011681, -0.0425842945351, -0.181793465808, -0.0629447570965],
      [2.602518801835, 0.4142757671703, 0.478580653144, -0.0236994834027],
      [-0.311070524824, 1.2094553852541, 0.319101666953, -0.8244597489554]]),
    (GENES[15:25], ["G15", "G19", "G24"],
     [[-0.286525998618, 1.253406070451, -0.220514196286, 1.350010502187],
      [-0.311070524824, 1.209455385254, 0.319101666953, -0.824459748955],
      [0.139245471716, -0.662876958007, 0.605913260709, 1.047578105484]]),
])
def test_signature_of_a_partial_scale_data_matches_seurat(use_v5, features, genes, expected):
    o = _obj(use_v5)
    tc.calc_perturb_sig(o, layer="scale.data", features=features, **KW)
    np.testing.assert_allclose(_rows(o, genes)[:, [0, 1, 42, 79]], expected, atol=1e-9)


@V5
def test_genes_added_to_the_signature_read_their_own_rows(use_v5):
    """run_mixscape and mixscape_lda compute the DE genes the signature lacks."""
    full, part = _obj(use_v5), _obj(use_v5)
    tc.calc_perturb_sig(full, layer="scale.data", features=GENES[10:], **KW)
    tc.calc_perturb_sig(part, layer="scale.data", features=GENES[10:20], **KW)
    new, rows = _get_missing_perturb(part, "PRTB", GENES[18:25])
    assert new == GENES[20:25]
    np.testing.assert_allclose(rows, _rows(full, new), atol=1e-12)
    with pytest.raises(KeyError, match="1 features not in layer 'scale.data'"):
        _get_missing_perturb(part, "PRTB", ["G3"])        # never scaled


@V5
def test_both_spellings_of_scale_data_are_one_layer(use_v5):
    dotted, underscored = _obj(use_v5), _obj(use_v5)
    tc.calc_perturb_sig(dotted, layer="scale.data", features=GENES[10:20], **KW)
    tc.calc_perturb_sig(underscored, layer="scale_data", features=GENES[10:20], **KW)
    np.testing.assert_array_equal(_rows(dotted, GENES[10:20]), _rows(underscored, GENES[10:20]))


@V5
def test_a_layer_the_assay_lacks_stops(use_v5):
    """On v3 an unknown name gave the `data` signature; Seurat stops."""
    o = _obj(use_v5)
    with pytest.raises(ValueError, match="^calc_perturb_sig needs the 'typo' layer"):
        tc.calc_perturb_sig(o, layer="typo", **KW)
    assert "PRTB" not in o.assays


def test_the_message_names_the_assay_to_normalise():
    o = _obj(True)
    del o.assays["RNA"].layers["data"]
    with pytest.raises(ValueError, match=r"run normalize_data\(obj, assay='RNA'\) first"):
        tc.calc_perturb_sig(o, **KW)
