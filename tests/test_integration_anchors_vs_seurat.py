"""Integration anchors against Seurat 6.0.1, on the planted dataset in tests/data/integration.

Three batches, each through the usual per-object steps (normalise, 100
variable features, scale on them), so each has scaled only its own variable
features: 58 of the 150 integration features are in every batch's
scale.data. Rare genes, on in two cells of batch a, take scaled values past
10, so the clip at 10 is reached. `tests/data/make_integration_r_reference.R` ran
`FindIntegrationAnchors` on them with batch a as the reference, which scales
every batch on all 150 first (`scale = TRUE`), and with `scale = FALSE`, which
runs each pair on the features both of its batches scaled. R used exact methods where
Seurat's are approximate: exact neighbours (`nn.method = "rann"`) and an exact
SVD in `RunCCA`. Each batch's variable features are taken from R, so the test
does not depend on variable-feature selection. The batches are built as v5
assays and again as v3 ones (`use_v5=False`).

The anchors are a choice of cell pairs and must match exactly; the scores are
floating point and compare to 1e-7.

Regenerate with:

    python tests/data/make_integration_bundle.py
    Rscript tests/data/make_integration_r_reference.R
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import truecell as tc
from truecell.io import read_10x

DATA = Path(__file__).parent / "data"
D = DATA / "integration"
R = json.loads((DATA / "integration_r_reference.json").read_text())
BATCHES = ["a", "b", "c"]


def _batches(use_v5=True):
    """The three batches as R prepared them: normalised, R's variable features, scaled on those."""
    counts, genes, cells = read_10x(D)
    meta = pd.read_csv(D / "metadata.csv", index_col=0)
    objects = []
    for batch in BATCHES:
        names = list(meta.index[meta["batch"] == batch])
        idx = [cells.index(c) for c in names]
        obj = tc.create_truecell_object(
            counts=counts[:, idx], feature_names=genes, cell_names=names,
            meta_data=meta.loc[names], use_v5=use_v5,
        )
        tc.normalize_data(obj)
        assay = obj.get_assay()
        if use_v5:
            assay.variable_features = list(R["variable_features"][batch])
        else:
            assay.var_features = list(R["variable_features"][batch])
        tc.scale_data(obj)
        objects.append(obj)
    return objects


@pytest.fixture(scope="module")
def batches():
    return _batches()


@pytest.fixture(scope="module", params=["v5", "v3"])
def any_batches(request, batches):
    return batches if request.param == "v5" else _batches(use_v5=False)


def _frame(anchors, objects):
    a = anchors.anchors
    names = [o.cell_names() for o in objects]
    return pd.DataFrame({
        "dataset2": [BATCHES[d] for d in a["dataset2"]],
        "cell1": [names[0][i] for i in a["cell1"]],
        "cell2": [names[d][j] for d, j in zip(a["dataset2"], a["cell2"])],
        "score": a["score"].to_numpy(),
    })


def _seurat(run):
    return pd.DataFrame({k: run[k] for k in ("dataset2", "cell1", "cell2", "score")})


@pytest.fixture(scope="module", params=list(R["runs"]))
def anchored(request, any_batches):
    run = R["runs"][request.param]
    p = run["params"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        anchors = tc.find_integration_anchors(
            any_batches, anchor_features=150, dims=len(p["dims"]), k_filter=p["k_filter"],
            scale=p["scale"], reference=0)
    left_out = [w for w in caught if "anchor features" in str(w.message)]
    # Nothing is left out when scaling; scale=False names what each pair lacks.
    assert len(left_out) == (0 if p["scale"] else 1)
    return run, anchors, any_batches


def test_reference_covers_the_cases():
    assert list(R["runs"]) == ["default", "nofilter", "unscaled", "unscaled_nofilter"]
    assert R["runs"]["default"]["params"]["k_filter"] == 200
    assert R["runs"]["nofilter"]["params"]["k_filter"] is None
    assert [r["params"]["scale"] for r in R["runs"].values()] == [True, True, False, False]
    assert R["versions"]["Seurat"] == "6.0.1"


def test_most_integration_features_were_not_scaled_in_every_batch(batches):
    """The case the bundle is for: each batch scaled its own variable features."""
    features = R["integration_features"]
    scaled = [set(o.get_assay()._scaled_features) for o in batches]
    in_all = [f for f in features if all(f in s for s in scaled)]
    assert len(features) == 150
    assert len(in_all) == 58


def test_the_clip_at_10_is_reached(batches):
    """Seurat clips scaled values above at 10; the rare genes reach it."""
    from truecell.anchors import _rescaled_feature_matrix

    scaled = _rescaled_feature_matrix(batches[0], R["integration_features"])
    assert (scaled == 10.0).sum() >= 10
    assert scaled.max() == 10.0


def test_the_integration_features_are_seurats(batches):
    assert tc.select_integration_features(batches, nfeatures=150) == R["integration_features"]


def test_anchors_use_every_integration_feature(anchored):
    run, anchors, _ = anchored
    assert list(anchors.anchor_features) == run["anchor_features"]


def test_anchors_are_seurats(anchored):
    run, anchors, objects = anchored
    ours = _frame(anchors, objects).sort_values(["dataset2", "cell1", "cell2"],
                                                ignore_index=True)
    theirs = _seurat(run)
    assert len(ours) == len(theirs)
    pd.testing.assert_frame_equal(ours.drop(columns="score"), theirs.drop(columns="score"))
    np.testing.assert_allclose(ours["score"], theirs["score"], atol=1e-7)


def test_the_batches_are_not_changed(batches):
    before = [o.get_assay().layer_data("scale.data").toarray().copy() for o in batches]
    tc.find_integration_anchors(batches, anchor_features=150, dims=10)
    after = [o.get_assay().layer_data("scale.data").toarray() for o in batches]
    for b, a in zip(before, after):
        np.testing.assert_array_equal(b, a)
    assert [len(o.get_assay()._scaled_features) for o in batches] == [100, 100, 100]


def test_a_v3_assay_is_read_at_the_layer_asked_for():
    """A v3 assay's scale.data was read whatever ``layer`` asked for (#233), so
    ``layer="data"`` dropped the 92 unscaled anchor features on v3 alone. It is
    read at ``layer`` now, as on v5 (#197), so both give the same anchors."""
    found = {}
    for use_v5 in (True, False):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            anchors = tc.find_integration_anchors(
                _batches(use_v5=use_v5), anchor_features=150, dims=10, scale=False,
                layer="data")
        found[use_v5] = anchors.anchors
    pd.testing.assert_frame_equal(found[True], found[False])


def test_without_scaling_each_pair_uses_the_features_both_batches_scaled(batches):
    """``scale=False`` runs each pair on scale.data as it is, on the features both
    of its batches scaled, as Seurat's ``scale = FALSE`` does, and says what it
    left out, at the caller's line."""
    from truecell.anchors import _pair_features

    pairs = _pair_features(batches, R["integration_features"], [(0, 1), (0, 2)], "scale.data")
    assert {d: len(f) for d, f in pairs.items()} == {(0, 1): 65, (0, 2): 62}
    with pytest.warns(UserWarning, match=r"92 of the 150 anchor features .*scale=True") as w:
        anchors = tc.find_integration_anchors(batches, anchor_features=150, dims=10,
                                              scale=False)
    assert w[0].filename == __file__
    assert len(anchors.anchor_features) == 150


def test_a_reference_that_is_not_first(batches):
    """With batch c as the reference, the query is the first object of each pair.

    The anchors are Seurat's, in Seurat's order, which `integrate_data` depends on:
    a cell keeps the first `k_weight` of its anchors. The rows were ordered from the
    reference's side whichever came first, and the filter ran in its direction.
    """
    run = R["reference_last"]
    anchors = tc.find_integration_anchors(
        batches, anchor_features=150, dims=run["dims"], k_filter=run["k_filter"], reference=2)
    ours = anchors.anchors
    for d in (0, 1):
        theirs = [row for row in zip(run["dataset2"], run["cell1"], run["cell2"]) if row[0] == d]
        rows = ours[ours["dataset2"] == d]
        assert list(zip(rows["dataset2"], rows["cell1"], rows["cell2"])) == theirs
    np.testing.assert_allclose(ours["score"], run["score"], atol=1e-7)

    merged = tc.integrate_data(anchors, k_weight=run["k_weight"])
    names = merged.cell_names()
    order = [names.index(c) for o in batches for c in o.cell_names()]
    assay = merged.assays["integrated"]
    rows = [assay.features().index(f) for f in run["features"]]
    np.testing.assert_allclose(np.asarray(assay.data)[np.ix_(rows, order)],
                               run["integrated"], atol=1e-7)


def test_add_cell_ids_go_with_their_own_dataset_when_the_reference_is_not_first():
    """The objects are merged with the reference first, so the prefixes have to be put in
    that order too (#467). Given in the list's order, they name another dataset's cells."""
    objects = _batches()
    for obj, name in zip(objects, BATCHES):
        obj.meta_data["src"] = name
    anchors = tc.find_integration_anchors(objects, anchor_features=150, dims=10, reference=2)
    merged = tc.integrate_data(anchors, k_weight=20, add_cell_ids=["A", "B", "C"])
    prefix = [cell.partition("_")[0] for cell in merged.cell_names()]
    of = dict(zip(BATCHES, "ABC"))
    assert prefix == [of[src] for src in merged.meta_data["src"]]
    assert list(dict.fromkeys(prefix)) == ["C", "A", "B"]
    names = {f"{p}_{cell}" for p, obj in zip("ABC", objects) for cell in obj.cell_names()}
    assert set(merged.cell_names()) == names
