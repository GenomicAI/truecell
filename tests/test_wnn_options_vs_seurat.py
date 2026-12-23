"""``find_multi_modal_neighbors`` with other options than its defaults, against Seurat (#458).

Every other test left ``sd_scale``, ``l2_norm``, ``cross_constant`` and ``prune_snn`` at
their defaults, where dropping ``sd_scale`` from the code changes nothing. The values of
Seurat 6.0.1 are in ``tests/data/wnn_options_r_reference.json``, from
``tests/data/make_wnn_options_r_reference.R``; both sides search neighbours exactly.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell import multimodal
from truecell.dimreduc import DimReduc

R = json.loads((Path(__file__).parent / "data" / "wnn_options_r_reference.json").read_text())
OPTIONS = {
    "defaults": {},
    "sd_scale": {"sd_scale": 1.7},
    "narrow": {"sd_scale": 0.1},                   # scores above 200, where they are cut
    "no_l2_norm": {"l2_norm": False},
    "cross_constant": {"cross_constant": 0.05},
    "knn_range": {"knn_range": 12},
    "prune_snn": {"prune_snn": 0.2},
}


@pytest.fixture
def two_modalities():
    n = len(R["one"])
    cells = [f"c{i:03d}" for i in range(1, n + 1)]
    obj = tc.create_truecell_object(sp.csc_matrix(np.ones((2, n))), feature_names=["g1", "g2"],
                                    cell_names=cells)
    for name, values, assay, key in (("pca", "one", "RNA", "PC_"), ("apca", "two", "ADT", "APC_")):
        obj.reductions[name] = DimReduc(np.array(R[values]), cells, assay_used=assay, key=key)
    return obj


def _run(obj, **options):
    tc.find_multi_modal_neighbors(obj, ["pca", "apca"], k_nn=R["k_nn"],
                                  **{"knn_range": 50, **options})
    return obj.meta_data["RNA.weight"].to_numpy(), obj.graphs["wknn"], obj.graphs["wsnn"]


@pytest.mark.parametrize("name", list(OPTIONS))
def test_each_option_gives_seurats_weights_and_graphs(two_modalities, name):
    expected = R["results"][name]
    weights, knn, snn = _run(two_modalities, **OPTIONS[name])
    np.testing.assert_allclose(weights, expected["rna"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(two_modalities.meta_data["ADT.weight"], expected["adt"],
                               rtol=0, atol=1e-12)
    assert knn._matrix.nnz == expected["knn_edges"]
    assert snn._matrix.nnz == expected["snn_edges"]
    np.testing.assert_allclose(snn._matrix.sum(), expected["snn_sum"], rtol=1e-12)
    np.testing.assert_allclose(snn._matrix.tocsr()[0].toarray().ravel(), expected["snn_row"],
                               atol=1e-12)


def test_each_option_changes_seurats_result():
    """An option that changed nothing here would pass however it was read."""
    default = R["results"]["defaults"]
    for name in OPTIONS.keys() - {"defaults"}:
        assert R["results"][name] != default, name
    for name in ("sd_scale", "narrow", "no_l2_norm", "cross_constant"):
        assert np.abs(np.subtract(R["results"][name]["rna"], default["rna"])).max() > 0.1, name


def test_smooth_averages_each_score_over_the_cells_neighbours(two_modalities):
    """Seurat 6.0.1 stops on ``smooth = TRUE`` with two modalities, so this follows its
    definition: each modality's score, averaged over that modality's own neighbours."""
    k = R["k_nn"]
    embs = [multimodal._l2_norm(np.array(R[name])) for name in ("one", "two")]
    n = len(embs[0])
    apart = [np.linalg.norm(e[:, None] - e[None], axis=2) for e in embs]
    near = [np.argsort(d, axis=1, kind="stable")[:, 1:k] for d in apart]      # without itself
    # The scores before smoothing, from the bandwidths the default call uses.
    _, sigmas, nearest = multimodal._modality_weights(embs, k, 1.0, 1e-4, False, 42)
    scores = []
    for m, e in enumerate(embs):
        away = [np.linalg.norm(e - e[neighbours].mean(axis=1), axis=1) for neighbours in near]
        kernel = [np.exp(-np.maximum(a - nearest[m], 0) / sigmas[m]) for a in away]
        scores.append(np.minimum(kernel[m] / (kernel[1 - m] + 1e-4), 200))
    smoothed = [np.array([s[near[m][i]].mean() for i in range(n)]) for m, s in enumerate(scores)]
    expected = 1 / (1 + np.exp(smoothed[1] - smoothed[0]))
    weights, _, _ = _run(two_modalities, smooth=True)
    np.testing.assert_allclose(weights, expected, rtol=0, atol=1e-12)
    assert np.abs(weights - R["results"]["defaults"]["rna"]).max() > 0.1
