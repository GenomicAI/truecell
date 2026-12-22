"""The SCT assay's corrected counts against Seurat's, entry for entry (#363).

v2 has a minimum variance for the Pearson residuals. ``sctransform`` corrected the counts
without it, so genes with a small mean came out too high: 57,843 entries of PBMC 3k.
Seurat uses it for the residual, not for turning the residual back into a count, and
``PrepSCTFindMarkers`` does not use it at all.

R's side is ``data/sct_corrected_r_reference.json``, written by
``data/make_sct_corrected_reference.R`` from the counts below.
"""
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from truecell import create_truecell_object, prep_sct_find_markers, sctransform

REFERENCE = Path(__file__).parent / "data" / "sct_corrected_r_reference.json"


def _counts():
    """150 genes x 120 cells, many with small means; the second half is sequenced deeper."""
    rng = np.random.default_rng(363)
    mean = np.exp(rng.uniform(-4.5, 2.5, 150))
    depth = rng.lognormal(0.0, 0.4, 120) * np.repeat([1.0, 2.0], 60)
    theta = np.exp(rng.uniform(-1.0, 2.0, 150))[:, None]
    mu = np.outer(mean, depth)
    return rng.negative_binomial(theta, theta / (theta + mu)).astype(float)


def _fitted(counts, first_cell=0):
    obj = create_truecell_object(
        sp.csc_matrix(counts), assay="RNA", min_cells=0, min_features=0,
        feature_names=[f"g{i}" for i in range(counts.shape[0])],
        cell_names=[f"c{first_cell + i}" for i in range(counts.shape[1])])
    sctransform(obj, min_cells=0)
    return obj


def _corrected(obj):
    return obj.assays["SCT"].layers["counts"].toarray()


def test_corrected_counts_match_seurat():
    want = np.array(json.loads(REFERENCE.read_text())["corrected"], dtype=float)
    obj = _fitted(_counts())
    np.testing.assert_array_equal(_corrected(obj), want)
    np.testing.assert_array_equal(obj.assays["SCT"].layers["data"].toarray(), np.log1p(want))


def test_prep_sct_find_markers_corrects_without_the_minimum_variance():
    want = np.array(json.loads(REFERENCE.read_text())["prep"], dtype=float)
    counts = _counts()
    merged = _fitted(counts[:, :60]).merge(_fitted(counts[:, 60:], first_cell=60))
    prep_sct_find_markers(merged, verbose=False)
    np.testing.assert_array_equal(_corrected(merged), want)
