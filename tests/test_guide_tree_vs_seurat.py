"""Three or more batches without a reference, against Seurat 6.0.1 (#350).

Seurat finds anchors between every pair, and combines the batches along a guide tree:
the closest pair first, the smaller corrected onto the larger, then that result with
the next. `tests/data/make_guide_tree_r_reference.R` recorded `BuildSampleTree` on
random counts, and `IntegrateLayers` and `IntegrateData` on `tests/data/integration`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import truecell as tc
from truecell.anchors import IntegrationAnchors, _sample_tree
from truecell.io import read_10x

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "guide_tree_r_reference.json").read_text())
FEATURES = json.loads((DATA / "rpca_r_reference.json").read_text())["integration_features"]
# Without the genes batch a lacks once d is taken out: see make_guide_tree_r_reference.R.
EXPRESSED = [f for f in FEATURES if f not in {f"G{i}" for i in range(151, 157)}]


def _name(run):
    given = "" if run["sample_tree"] is None else "-given"
    return f"{run['method']}-{''.join(run['batches'])}{given}{'-preserved' * run['preserve_order']}"


def _anchor_table(counts):
    pairs = [(a, b) for b in range(len(counts)) for a in range(b)
             for _ in range(int(counts[b][a]))]
    return pd.DataFrame(pairs, columns=["dataset1", "dataset2"])


def _anchors(table):
    return IntegrationAnchors(table, [], None, "cca", [], 1, {})


def test_the_tree_is_hclusts():
    """Equal distances too: hclust joins the first pair, SciPy's linkage often another."""
    tied = 0
    for tree in R["trees"]:
        steps = _sample_tree(_anchors(_anchor_table(tree["counts"])), tree["sizes"])
        assert [list(s) for s in steps] == tree["merge"]
        n = len(tree["sizes"])
        near = [min(tree["sizes"][a], tree["sizes"][b]) / tree["counts"][b][a]
                for b in range(n) for a in range(b)]
        tied += near.count(min(near)) > 1
    assert tied > 20


@pytest.fixture(scope="module")
def make():
    counts, genes, cells = read_10x(DATA / "integration")
    meta = pd.read_csv(DATA / "integration" / "metadata.csv", index_col=0)
    column = {c: i for i, c in enumerate(cells)}

    def build(batches):
        batch = meta["batch"].copy()
        if "d" in batches:
            batch[batch.index[batch == "a"][:110]] = "d"
        objects = []
        for b in batches:
            names = list(batch.index[batch == b])
            obj = tc.create_truecell_object(
                counts[:, [column[c] for c in names]], feature_names=list(genes),
                cell_names=names, meta_data=pd.DataFrame({"batch": batch[names]}))
            tc.normalize_data(obj)
            obj.get_assay().variable_features = list(FEATURES)
            objects.append(obj)
        return objects

    return build


@pytest.fixture(scope="module")
def common(make):
    """The PCA of the merged batches, which `IntegrateLayers` corrects."""
    first, *rest = make(["a", "b", "c"])
    whole = first.merge(rest)
    whole.get_assay().variable_features = list(FEATURES)
    tc.scale_data(whole, features=FEATURES)
    tc.run_pca(whole, n_pcs=20, features=FEATURES)
    return whole.reductions["pca"]


@pytest.fixture(scope="module")
def merged(make, common):
    def build(batches):
        first, *rest = make(batches)
        whole = first.merge(rest)
        whole.get_assay().variable_features = list(FEATURES)
        tc.scale_data(whole, features=FEATURES)
        whole.reductions["pca"] = common.subset(cells=whole.cell_names())
        return whole

    return build


def _order(run):
    out = {}
    if run["sample_tree"] is not None:
        out["sample_tree"] = run["sample_tree"]
    if run["preserve_order"]:
        out["preserve_order"] = True
    return out


@pytest.mark.parametrize("run", R["layers"], ids=_name)
def test_integrate_layers_is_seurats(merged, run):
    obj = merged(run["batches"])
    tc.integrate_layers(obj, method=run["method"], group_by="batch", new_reduction="new",
                        anchor_features=EXPRESSED, dims=15, k_weight=30, **_order(run))
    ours = obj.reductions["new"].subset(cells=R["cells"]).cell_embeddings[:, :2]
    np.testing.assert_allclose(np.abs(ours), run["abs_embedding"], atol=1e-7)


@pytest.fixture(scope="module")
def anchored(make):
    found = {}

    def find(run):
        key = run["method"], tuple(run["batches"])
        if key not in found:
            objects = make(run["batches"])
            for obj in objects:
                tc.scale_data(obj)
                tc.run_pca(obj, n_pcs=15)
            found[key] = tc.find_integration_anchors(
                objects, anchor_features=FEATURES, reduction=run["method"], dims=15,
                k_filter=60)
        return found[key]

    return find


@pytest.mark.parametrize("run", R["data"], ids=_name)
def test_integrate_data_is_seurats(anchored, run):
    anchors = anchored(run)
    assert anchors.reference is None and len(anchors.anchors) == run["n_anchors"]
    out = tc.integrate_data(anchors, k_weight=30, **_order(run))
    names = out.cell_names()
    assert [names[0], names[-1]] == run["cells"]            # list order
    assay = out.assays["integrated"]
    rows = [assay.features().index(f) for f in run["features"]]
    ours = np.asarray(assay.data)[np.ix_(rows, [names.index(c) for c in R["cells"]])].T
    np.testing.assert_allclose(ours, run["integrated"], atol=1e-7)


def test_two_batches_need_no_reference(make):
    """The smaller is corrected onto the larger, whichever comes first."""
    small, large = make(["c", "a"])
    kwargs = {"anchor_features": FEATURES, "dims": 15, "k_filter": 60}
    by_default = tc.integrate_data(tc.find_integration_anchors([small, large], **kwargs),
                                   k_weight=30)
    named = tc.integrate_data(tc.find_integration_anchors([small, large], reference=1, **kwargs),
                              k_weight=30)
    assert by_default.cell_names() == small.cell_names() + large.cell_names()
    at = [named.cell_names().index(c) for c in by_default.cell_names()]
    np.testing.assert_allclose(by_default.assays["integrated"].data,
                               np.asarray(named.assays["integrated"].data)[:, at], atol=1e-9)


def test_an_order_that_cannot_be_followed_says_why(make, anchored):
    anchors = anchored(R["data"][0])

    def integrate(tree, use=anchors):
        return tc.integrate_data(use, k_weight=30, sample_tree=tree)

    with pytest.raises(ValueError, match=r"must be 2 row\(s\) of two whole numbers for 3 objects"):
        integrate([[-1, -2]])
    with pytest.raises(ValueError, match=r"Step 1 of sample_tree combines -1 and -4"):
        integrate([[-1, -4], [1, -3]])
    with pytest.raises(ValueError, match=r"Step 2 of sample_tree combines -1 and -3, but only "
                       r"\[-3, 1\] are there"):
        integrate([[-1, -2], [-1, -3]])
    with pytest.raises(TypeError, match="reference must be one index, a list of them or None"):
        tc.find_integration_anchors(anchors.objects, reference="a")
    onto_one = tc.find_integration_anchors(anchors.objects, anchor_features=FEATURES, dims=15,
                                           reference=0)
    with pytest.raises(ValueError, match="these anchors were found with one reference"):
        integrate([[-1, -2], [1, -3]], onto_one)
    with pytest.raises(ValueError, match="these anchors were found with one reference"):
        tc.integrate_data(onto_one, k_weight=30, preserve_order=True)
    table = anchors.anchors
    apart = IntegrationAnchors(
        table[(table["dataset1"] != 0) | (table["dataset2"] != 1)], anchors.objects, None,
        "cca", FEATURES, 15, {})
    with pytest.raises(ValueError, match="no anchors between objects 0 and 1, so the order"):
        integrate(None, apart)
    with pytest.raises(ValueError, match=r"no anchors between objects \[.*\] and \[.*\], which step 1"):
        integrate([[-1, -2], [1, -3]], apart)
