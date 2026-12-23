"""Anchor options away from their defaults, against Seurat 6.0.1.

`k_anchor`, `k_score`, `sd_weight` and `dims_to_integrate`, which no test set to another value
than the default. The datasets are those of tests/data/transfer and batches a and b of
tests/data/integration; Seurat ran with exact neighbours and an exact SVD.

Regenerate with:

    Rscript tests/data/make_anchor_options_r_reference.R
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import truecell as tc
from truecell.dimreduc import DimReduc
from truecell.io import read_10x

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "anchor_options_r_reference.json").read_text())
CASES = [("default", {}), ("k_anchor", {"k_anchor": 3}), ("k_score", {"k_score": 12})]


def _maker(folder):
    counts, genes, cells = read_10x(DATA / folder)
    meta = pd.read_csv(DATA / folder / "metadata.csv", index_col=0)

    def make(names):
        obj = tc.create_truecell_object(counts[:, [cells.index(c) for c in names]],
                                        feature_names=genes, cell_names=names,
                                        meta_data=meta.loc[names])
        tc.normalize_data(obj)
        return obj

    return meta, make


@pytest.fixture(scope="module")
def mapping():
    meta, make = _maker("transfer")
    reference = make(list(meta.index[meta["object"] == "reference"]))
    genes = (DATA / "transfer" / "variable_features.txt").read_text().split()
    reference.get_assay().variable_features = genes
    query = make(R["transfer"]["cells"])
    return reference, query, tc.find_transfer_anchors(reference, query, dims=range(10))


@pytest.fixture(scope="module")
def batches():
    meta, make = _maker("integration")
    objects = []
    for batch, genes in zip("ab", R["integration"]["variable_features"]):
        obj = make(list(meta.index[meta["batch"] == batch]))
        obj.get_assay().variable_features = genes
        tc.scale_data(obj)
        objects.append(obj)
    return objects, _integration_anchors(objects)


def _integration_anchors(objects, **options):
    return tc.find_integration_anchors(objects, anchor_features=R["integration"]["features"],
                                       reference=0, dims=10, k_filter=None, **options)


def _assert_same_anchors(ours, r):
    table = ours.anchors
    scores = dict(zip(zip(table["cell1"], table["cell2"]), table["score"]))
    seurat = dict(zip(zip(r["cell1"], r["cell2"]), r["score"]))
    assert set(scores) == set(seurat)
    np.testing.assert_allclose([scores[p] for p in seurat], list(seurat.values()), atol=1e-9)


def test_each_option_changes_seurats_answer():
    assert R["versions"]["Seurat"] == "6.0.1"
    for group in (R["transfer"], R["integration"]):
        for case in ("k_anchor", "k_score"):
            assert group[case] != group["default"]
    pairs = [R["transfer"]["labels"], R["integration"]["integrated"], R["integration"]["corrected"]]
    for answers in pairs:
        assert answers["sd_weight"] != answers["default"]


@pytest.mark.parametrize("case, options", CASES)
def test_find_transfer_anchors(mapping, case, options):
    reference, query, _ = mapping
    ours = tc.find_transfer_anchors(reference, query, dims=range(10), **options)
    _assert_same_anchors(ours, R["transfer"][case])


@pytest.mark.parametrize("case, options", [("default", {}), ("sd_weight", {"sd_weight": 3})])
def test_transfer_data(mapping, case, options):
    reference, _, anchors = mapping
    # Labels spread over every type: with the types themselves each score is 0 or 1.
    labels = np.resize(["x", "y", "z"], len(reference.cell_names()))
    ours = tc.transfer_data(anchors, refdata=labels, k_weight=20, **options)
    for column, scores in R["transfer"]["labels"][case].items():
        np.testing.assert_allclose(ours[column], scores, atol=1e-9)


@pytest.mark.parametrize("case, options", CASES)
def test_find_integration_anchors(batches, case, options):
    _assert_same_anchors(_integration_anchors(batches[0], **options), R["integration"][case])


@pytest.mark.parametrize("case, options", [("default", {}), ("sd_weight", {"sd_weight": 3})])
def test_integrate_data(batches, case, options):
    objects, anchors = batches
    out = tc.integrate_data(anchors, k_weight=30, new_assay="mine", **options)
    assert out.active_assay == "mine" and "integrated" not in out.assays
    assay = out.assays["mine"]
    rows = [assay.features().index(g) for g in R["integration"]["some"]]
    columns = [assay.cells().index(c) for obj in objects for c in obj.cell_names()]
    data = assay.layer_data("data")
    data = data.toarray() if hasattr(data, "toarray") else np.asarray(data)
    np.testing.assert_allclose(data[np.ix_(rows, columns)], R["integration"]["integrated"][case],
                               atol=1e-7)


@pytest.mark.parametrize("case, options", [
    ("default", {}), ("sd_weight", {"sd_weight": 3}), ("dims", {"dims_to_integrate": [0, 2]})])
def test_integrate_embeddings(batches, case, options):
    objects, anchors = batches
    cells = [c for obj in objects for c in obj.cell_names()]
    genes = R["integration"]["some"][:2]
    space = DimReduc(np.array(R["integration"]["space"]), cells, key="PC_", assay_used="RNA",
                     feature_loadings=np.arange(8.0).reshape(2, 4), feature_names=genes)
    ours = tc.integrate_embeddings(anchors, space, k_weight=30, new_reduction="my.dr", **options)
    order = [ours.cells().index(c) for c in cells]
    np.testing.assert_allclose(ours.cell_embeddings[order], R["integration"]["corrected"][case],
                               atol=1e-9)
    assert ours.key == "mydr_"
    dims = options.get("dims_to_integrate", range(4))
    np.testing.assert_array_equal(ours.feature_loadings, space.feature_loadings[:, list(dims)])
