"""Label transfer against Seurat 6.0.1, on the planted dataset in tests/data/transfer.

`tests/data/make_transfer_r_reference.R` ran `FindTransferAnchors` and
`TransferData` with their defaults on three queries cut from the same cells:
all three types in equal numbers, one type with a few cells of the other two,
and one type alone. Six more runs change one or two arguments each: the anchor
filter on (over every anchor feature, and over a strict subset picked by
`TopDimFeatures`); `reduction = "cca"` with dimensions that skip some, with and
without L2 normalisation, and with the filter on and weights on the normalised
vectors; and `scale = FALSE, l2.norm = FALSE`. R used exact methods where
Seurat's are approximate: exact neighbours throughout (`TransferData`'s
`FindWeights` included), and an exact SVD in `RunCCA`. The bundle has rare
genes whose scaled values pass 10 in both objects, so the clip at 10 is
exercised. Each run's arguments are in the
reference; truecell is called with only the ones that differ from its defaults,
so the defaults are tested too. The anchors are a choice of cell pairs and must
match exactly; the scores, the projection and the prediction scores are
floating point and compare to 1e-7 or better.

Regenerate with:

    python tests/data/make_transfer_bundle.py
    Rscript tests/data/make_transfer_r_reference.R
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
D = DATA / "transfer"
R = json.loads((DATA / "transfer_r_reference.json").read_text())


@pytest.fixture(scope="module")
def bundle():
    counts, genes, cells = read_10x(D)
    meta = pd.read_csv(D / "metadata.csv", index_col=0)
    variable = (D / "variable_features.txt").read_text().split()

    def make(names):
        idx = [cells.index(c) for c in names]
        obj = tc.create_truecell_object(
            counts=counts[:, idx], feature_names=genes, cell_names=list(names),
            meta_data=meta.loc[list(names)],
        )
        tc.normalize_data(obj)
        return obj

    reference = make(list(meta.index[meta["object"] == "reference"]))
    reference.get_assay().variable_features = variable
    return reference, make


RUNS = list(R["runs"])


def _kwargs(params):
    """The run's arguments that differ from truecell's defaults."""
    kwargs = {}
    if params["reduction"] != "pcaproject":
        kwargs["reduction"] = params["reduction"]
    if params["dims"] != list(range(30)):
        kwargs["dims"] = params["dims"]
    if params["k_filter"] is not None:
        kwargs["k_filter"] = params["k_filter"]
    if params["max_features"] != 200:
        kwargs["max_features"] = params["max_features"]
    if not params["scale"]:
        kwargs["scale"] = False
    if not params["l2_norm"]:
        kwargs["l2_norm"] = False
    return kwargs


def _run(bundle, name):
    reference, make = bundle
    run = R["runs"][name]
    query = make(run["cells"])
    anchors = tc.find_transfer_anchors(reference, query, **_kwargs(run["params"]))
    weight = {"l2_norm": True} if run["params"]["weight_l2"] else {}
    return run, query, anchors, tc.transfer_data(anchors, refdata="type", **weight)


def test_reference_covers_the_cases():
    """Guard the bundle itself: each run is there to exercise something."""
    assert RUNS == ["full", "skewed", "single", "full_filtered", "filter_subset",
                    "cca", "cca_raw", "cca_filtered", "unscaled"]
    unfiltered = len(R["runs"]["full"]["anchors"]["cell1"])
    assert len(R["runs"]["full_filtered"]["anchors"]["cell1"]) < unfiltered
    assert len(R["runs"]["filter_subset"]["anchors"]["cell1"]) < unfiltered
    # Each non-default argument changes Seurat's answer, so each run can fail.
    def pairs(name):
        a = R["runs"][name]["anchors"]
        return set(zip(a["cell1"], a["cell2"]))
    assert pairs("cca_raw") != pairs("cca")
    assert pairs("unscaled") != pairs("full")


def test_reference_was_recorded_on_seurat_6_0_1():
    assert R["seurat_version"] == "6.0.1"


@pytest.mark.parametrize("name", RUNS)
def test_anchors_and_scores_match_seurat(bundle, name):
    run, _query, anchors, _pred = _run(bundle, name)
    assert anchors.anchor_features == run["features"]
    r_pairs = list(zip(np.asarray(run["anchors"]["cell1"]) - 1,
                       np.asarray(run["anchors"]["cell2"]) - 1))
    ours = list(zip(anchors.anchors["cell1"], anchors.anchors["cell2"]))
    assert set(ours) == set(r_pairs)
    r_score = dict(zip(r_pairs, run["anchors"]["score"]))
    got = np.array([r_score[p] for p in ours])
    np.testing.assert_allclose(anchors.anchors["score"].to_numpy(), got, atol=1e-9)


@pytest.mark.parametrize("name", RUNS)
def test_predictions_match_seurat(bundle, name):
    run, _query, _anchors, pred = _run(bundle, name)
    assert list(pred["predicted.id"]) == run["predicted_id"]
    # Seurat's classes come in the order the labels first appear in the
    # reference (Tc, Mono, Bc here), not alphabetically.
    score_cols = [c for c in pred.columns if c.startswith("prediction.score.")]
    assert score_cols == run["score_columns"]
    for col in score_cols:
        np.testing.assert_allclose(pred[col].to_numpy(), run["scores"][col], atol=1e-7)


def test_projection_matches_seurat_up_to_sign(bundle):
    run, _query, anchors, _pred = _run(bundle, "full")
    r_proj = np.asarray(run["projection"]).T            # cells × 10
    ours = anchors.query_embedding[:, : r_proj.shape[1]]
    for j in range(r_proj.shape[1]):
        sign = np.sign(r_proj[:, j] @ ours[:, j])
        np.testing.assert_allclose(sign * ours[:, j], r_proj[:, j], atol=1e-8)


def test_the_clip_at_10_is_reached_on_both_sides(bundle):
    """Without it, a test that dropped or doubled the clip could still pass."""
    _run_full, query, anchors, _ = _run(bundle, "full")
    reference = bundle[0]
    feats = anchors.projection_features
    ref = reference.get_assay().layer_data("data", features=feats).toarray()
    qry = query.get_assay().layer_data("data", features=feats).toarray()
    mean, sd = anchors.feature_mean[:, None], anchors.feature_sd[:, None]
    assert ((ref - mean) / sd > 10).any()
    assert ((qry - mean) / sd > 10).any()


def test_a_cells_projection_does_not_depend_on_the_rest_of_the_query(bundle):
    """Seurat scales the query with the reference's statistics, cell by cell.

    The one-type query's cells must land exactly where the same cells land in
    the mixed query. Scaling the query by its own means and SDs, as truecell
    did before, moved them.
    """
    _run_full, full_query, full_anchors, _ = _run(bundle, "full")
    run_single, _q, single_anchors, _ = _run(bundle, "single")
    rows = [full_query.cell_names().index(c) for c in run_single["cells"]]
    np.testing.assert_allclose(single_anchors.query_embedding,
                               full_anchors.query_embedding[rows], atol=1e-12)
