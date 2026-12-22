"""Reciprocal PCA anchors against Seurat 6.0.1, on tests/data/integration (#230).

`tests/data/make_rpca_r_reference.R` ran `FindIntegrationAnchors(reduction = "rpca")`
on three batches with their own `pca`, and `IntegrateLayers(RPCAIntegration)` on two
or three of them merged, in several orders. The pairs must match exactly, the scores
to 1e-9.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import truecell as tc
from truecell.io import read_10x

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "rpca_r_reference.json").read_text())
FEATURES = R["integration_features"]
BATCHES = ["a", "b", "c"]


def _batches():
    """The batches normalised and scaled on R's variable features, without a pca."""
    counts, genes, cells = read_10x(DATA / "integration")
    meta = pd.read_csv(DATA / "integration" / "metadata.csv", index_col=0)
    column = {c: i for i, c in enumerate(cells)}
    objects = []
    for batch in BATCHES:
        names = list(meta.index[meta["batch"] == batch])
        obj = tc.create_truecell_object(
            counts[:, [column[c] for c in names]], feature_names=list(genes),
            cell_names=names, meta_data=meta.loc[names])
        tc.normalize_data(obj)
        obj.get_assay().variable_features = list(R["variable_features"][batch])
        tc.scale_data(obj)
        objects.append(obj)
    return objects


def _merged():
    objects = _batches()
    whole = objects[0].merge(objects[1:])
    whole.get_assay().variable_features = list(FEATURES)
    tc.scale_data(whole, features=FEATURES)
    tc.run_pca(whole, n_pcs=20, features=FEATURES)
    return whole


def _objects(run):
    if run == "split":
        whole = _merged()
        return [whole.subset(cells=o.cell_names()) for o in _batches()]
    objects = _batches()
    for obj in objects:
        if run == "anchor_pca":
            tc.scale_data(obj, features=FEATURES)
        tc.run_pca(obj, n_pcs=40 if run == "more_pcs" else 20,
                   features=FEATURES if run == "anchor_pca" else None)
    return objects


def _assert_seurats(anchors, run, reference=0):
    """The reference's anchors, listed from its side as the stored ones are."""
    ours = anchors.anchors
    back = ours["dataset2"] == reference
    turned = ours[back].rename(columns={"dataset1": "dataset2", "cell1": "cell2",
                                        "dataset2": "dataset1", "cell2": "cell1"})
    ours = pd.concat([ours[ours["dataset1"] == reference], turned])
    ours = ours.sort_values(["dataset2", "cell1", "cell2"], ignore_index=True)
    for column in ("dataset2", "cell1", "cell2"):
        assert ours[column].tolist() == run[column]
    np.testing.assert_allclose(ours["score"], run["score"], atol=1e-9)


@pytest.mark.parametrize("name", list(R["runs"]))
def test_the_anchors_are_seurats(name):
    run = R["runs"][name]
    anchors = tc.find_integration_anchors(
        _objects(name), anchor_features=FEATURES, reduction="rpca", dims=run["dims"],
        scale=run["scale"], reference=0)
    _assert_seurats(anchors, run)
    assert anchors.dims == run["dims"]


def _in_order(batches):
    """The batches merged in that order, with their part of the common PCA."""
    objects = dict(zip(BATCHES, _batches()))
    first, *rest = (objects[b] for b in batches)
    merged = first.merge(rest)
    merged.get_assay().variable_features = list(FEATURES)
    tc.scale_data(merged, features=FEATURES)
    merged.reductions["pca"] = _merged().reductions["pca"].subset(cells=merged.cell_names())
    return merged


@pytest.mark.parametrize("name", ["larger_first", "smaller_first", "three"])
def test_integrate_layers_is_rpcaintegration(monkeypatch, name):
    """It gives each batch its own PCA on the anchor features, with `dims` components,
    in place of the batch's part of the object's.

    Of two batches the larger is the reference wherever it stands; of three, the one
    named. When it comes after a batch, that one is the first object of the pair, and
    the order of its anchors was not Seurat's: a cell with more than `k_weight` of
    them kept other ones.
    """
    import truecell.anchors as module

    ref = R["layers"][name]
    merged = _in_order(ref["batches"])
    before = merged.reductions["pca"].cell_embeddings.copy()
    seen = {}
    original = module.find_integration_anchors

    def spy(*args, **kwargs):
        seen["anchors"] = original(*args, **kwargs)
        return seen["anchors"]

    monkeypatch.setattr(module, "find_integration_anchors", spy)
    largest = ref["batches"].index("a")
    tc.integrate_layers(merged, method="rpca", group_by="batch", anchor_features=FEATURES,
                        dims=ref["dims"], k_weight=ref["k_weight"],
                        **({"reference": largest} if name == "three" else {}))
    _assert_seurats(seen["anchors"], ref, largest)
    np.testing.assert_allclose(np.abs(merged.reductions["rpca"].cell_embeddings),
                               ref["abs_embedding"], atol=1e-7)
    np.testing.assert_array_equal(merged.reductions["pca"].cell_embeddings, before)


def test_three_batches_follow_the_guide_tree():
    """Seurat's default for three batches (#350): anchors for every pair, combined along
    a guide tree. More of it is in test_guide_tree_vs_seurat.py."""
    ref = R["layers"]["three_tree"]
    merged = _in_order(ref["batches"])
    tc.integrate_layers(merged, method="rpca", group_by="batch", anchor_features=FEATURES,
                        dims=ref["dims"], k_weight=ref["k_weight"])
    np.testing.assert_allclose(np.abs(merged.reductions["rpca"].cell_embeddings),
                               ref["abs_embedding"], atol=1e-7)


def test_a_pca_that_cannot_be_used_says_why():
    objects = _objects("own")

    def find(**kwargs):
        return tc.find_integration_anchors(objects, anchor_features=FEATURES,
                                           reduction="rpca", **{"dims": 20, **kwargs})

    with pytest.raises(ValueError, match="Object 0's 'pca' has 20 components, fewer than dims=30"):
        find(dims=30)
    kept = objects[1].reductions.pop("pca")
    with pytest.raises(KeyError, match="Object 1 has no .*Run run_pca"):
        find()
    objects[1].reductions["pca"] = kept.subset(cells=objects[1].cell_names()[1:])
    with pytest.raises(ValueError, match="Object 1's 'pca' lacks 1 of its cells"):
        find()
    unused = [g for g in objects[0].get_assay().features() if g not in FEATURES][:30]
    with pytest.raises(ValueError, match="None of the 30 anchor features is both scaled"):
        objects[1].reductions["pca"] = kept
        tc.find_integration_anchors(objects, anchor_features=unused, reduction="rpca", dims=20)


def test_a_pca_in_another_cell_order_is_read_by_name():
    objects = _objects("own")
    want = tc.find_integration_anchors(objects, anchor_features=FEATURES, reduction="rpca", dims=20)
    objects[2].reductions["pca"] = objects[2].reductions["pca"].subset(
        cells=objects[2].cell_names()[::-1])
    got = tc.find_integration_anchors(objects, anchor_features=FEATURES, reduction="rpca", dims=20)
    pd.testing.assert_frame_equal(got.anchors, want.anchors)


def test_projected_loadings_do_not_change_the_anchors():
    objects = _objects("own")
    want = tc.find_integration_anchors(objects, anchor_features=FEATURES, reduction="rpca", dims=20)
    pca = objects[0].reductions["pca"]
    genes = [f"EXTRA{i}" for i in range(3)] + pca.features()   # as project_dim leaves it
    pca.set_loadings(np.ones((len(genes), pca.cell_embeddings.shape[1])), feature_names=genes)
    got = tc.find_integration_anchors(objects, anchor_features=FEATURES, reduction="rpca", dims=20)
    pd.testing.assert_frame_equal(got.anchors, want.anchors)


def test_integrate_layers_needs_more_cells_than_dims_in_every_batch():
    whole = _merged()
    small = whole.subset(cells=whole.cell_names()[:260])         # 250 of a, 10 of b
    with pytest.raises(ValueError, match="Batch 'b' has 10 cells, too few for dims=15.*pass a smaller"):
        tc.integrate_layers(small, method="rpca", group_by="batch", dims=15)
    with pytest.raises(ValueError, match="12 anchor features are too few for dims=15.*pass a smaller"):
        tc.integrate_layers(whole, method="rpca", group_by="batch", dims=15,
                            anchor_features=FEATURES[:12])
    pair = [whole.subset(cells=whole.cell_names()[:250]),
            whole.subset(cells=whole.cell_names()[250:260])]
    with pytest.raises(ValueError, match="Object 1 has 10 cells, too few for dims=20"):
        tc.find_integration_anchors(pair, anchor_features=FEATURES, reduction="rpca", dims=20)
