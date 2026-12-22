"""run_ica's loadings are Seurat's: the scaled data times the embeddings (#199).

They were scikit-learn's `components_`, the unmixing matrix. On PBMC 3k those
correlated with Seurat's RunICA loadings at only 0.53 to 0.996 by component,
at tens of thousands of times smaller; the embeddings were already right. The
reference is Seurat 6.0.1's RunICA.default on this file's scaled matrix
(tests/data/make_ica_r_reference.R).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment

import truecell as tc


def _r():
    return json.loads((Path(__file__).parent / "data" / "ica_r_reference.json").read_text())


def _object(use_v5=True):
    """Six planted cell types of unequal size (30 % down to 6 %), 25 marker
    genes each at 8x. Equal-sized types leave ICA free to rotate between them,
    and R and Python then pick different rotations; unequal sizes pin each
    component down, so the two agree to |r| = 1.000."""
    rng = np.random.default_rng(199)
    n_cells, n_genes = 600, 400
    props = np.array([0.30, 0.24, 0.18, 0.13, 0.09, 0.06])
    kind = rng.choice(len(props), n_cells, p=props / props.sum())
    mean = rng.gamma(0.8, 1.0, n_genes) + 0.1
    marker = np.arange(n_genes)[:, None] // 25 == kind[None, :]
    mean = mean[:, None] * np.where(marker, 8.0, 1.0)
    obj = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(mean).astype(float)),
        feature_names=[f"g{i}" for i in range(n_genes)],
        cell_names=[f"c{i}" for i in range(n_cells)], use_v5=use_v5)
    tc.normalize_data(obj)
    tc.find_variable_features(obj, nfeatures=200)
    tc.scale_data(obj)
    return obj


def _scaled_rows(obj, features):
    a = obj.get_assay()
    if hasattr(a, "_layer_features"):  # v5
        x, rows = a.layers["scale.data"], list(a._layer_features["scale.data"])
    else:  # v3
        x, rows = a.scale_data, list(a.features("scale_data"))
    x = np.asarray(x.todense() if sp.issparse(x) else x)
    return x[[rows.index(f) for f in features]]


def _scaled():
    """The matrix the R reference was made from (features x cells)."""
    obj = _object()
    feats = list(obj.get_assay().variable_features)
    return pd.DataFrame(_scaled_rows(obj, feats), index=feats, columns=obj.cell_names())


def test_the_reference_is_seurat_6():
    assert _r()["versions"]["Seurat"] == "6.0.1"


@pytest.mark.parametrize("use_v5", [True, False])
def test_loadings_are_the_scaled_data_times_the_embeddings(use_v5):
    obj = _object(use_v5)
    tc.run_ica(obj, nics=5)
    r = obj.reductions["ica"]
    x = _scaled_rows(obj, list(r.features()))
    expected = x @ np.asarray(r.cell_embeddings)
    np.testing.assert_allclose(np.asarray(r.feature_loadings), expected,
                               rtol=1e-10, atol=1e-10 * np.abs(expected).max())


def test_loadings_match_seurats_runica():
    """ICA's order and signs are arbitrary, so components are paired by their
    loadings first. Each pair then agrees in shape and in scale."""
    obj = _object()
    tc.run_ica(obj, nics=5)
    r = obj.reductions["ica"]
    R = _r()
    feats = list(r.features())
    assert feats == R["features"]
    ours = np.asarray(r.feature_loadings)
    theirs = np.column_stack(R["loadings"])
    k = ours.shape[1]
    corr = np.abs(np.corrcoef(ours.T, theirs.T)[:k, k:])
    i, j = linear_sum_assignment(-corr)
    # The branch reaches |r| >= 0.99998 and scale within 0.1 %; the old
    # components_ reached |r| 0.993 to 0.999 here, so both bars matter.
    assert corr[i, j].min() > 0.9999
    scale = np.abs(ours[:, i]).sum(axis=0) / np.abs(theirs[:, j]).sum(axis=0)
    np.testing.assert_allclose(scale, 1.0, rtol=0.01)
