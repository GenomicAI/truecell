"""``reference_reduction`` and SCTransform mapping against Seurat 6.0.1.

`tests/data/make_transfer_reduction_r_reference.R` ran ``FindTransferAnchors``,
``TransferData`` and ``MapQuery`` on tests/data/transfer with
``reference.reduction = "pca"``, with ``normalization.method = "SCT"``, and with
both. The searches are exact on both sides. For the SCT runs truecell is given
the parameters of R's models, so these tests compare the mapping, not the fit;
``scale.data`` and the PCA are computed here from those parameters.

Regenerate with ``Rscript tests/data/make_transfer_reduction_r_reference.R``.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import truecell as tc
from truecell.assay5 import create_assay5_object
from truecell.io import read_10x

DATA = Path(__file__).parent / "data"
D = DATA / "transfer"
R = json.loads((DATA / "transfer_reduction_r_reference.json").read_text())
VF, SCT_VF = R["variable_features"], R["sct_features"]


@pytest.fixture(scope="module")
def make():
    counts, genes, cells = read_10x(D)
    meta = pd.read_csv(D / "metadata.csv", index_col=0)

    def build(names, without=()):
        rows = [i for i, g in enumerate(genes) if g not in set(without)]
        cols = [cells.index(c) for c in names]
        obj = tc.create_truecell_object(
            counts=counts[rows][:, cols], feature_names=[genes[i] for i in rows],
            cell_names=list(names), meta_data=meta.loc[list(names)],
        )
        tc.normalize_data(obj)
        return obj

    build.reference = list(meta.index[meta["object"] == "reference"])
    build.query = R["query_cells"]
    return build


@pytest.fixture(scope="module")
def rna_reference(make):
    ref = make(make.reference)
    ref.get_assay().variable_features = list(VF)
    tc.scale_data(ref, features=VF)
    tc.run_pca(ref, n_pcs=30, features=VF)
    return ref


def with_models(obj, models, variable=SCT_VF, scaled=None):
    """Give ``obj`` an active SCT assay holding R's ``models``.

    ``scale.data`` is written out here from the parameters, by Seurat's formula:
    each cell under its own model, clipped, then centred per model.
    """
    rna = obj.assays["RNA"]
    genes = [g for g in rna.features() if all(g in m["genes"] for m in models)]
    scaled = list(scaled) if scaled is not None else genes
    counts = rna.layer_data("counts", features=scaled).toarray()
    umi = np.asarray(rna.layer_data("counts").sum(axis=0)).ravel()
    position = {c: i for i, c in enumerate(obj.cell_names())}
    residuals = np.empty(counts.shape)
    fitted = {}
    for k, m in enumerate(models):
        table = pd.DataFrame(
            {"theta": m["theta"], "(Intercept)": m["intercept"], "log_umi": m["slope"],
             "residual_mean": m["residual_mean"]}, index=m["genes"], dtype=float)
        at = [position[c] for c in m["cells"]]
        p = table.loc[scaled]
        mu = np.exp(p["(Intercept)"].to_numpy()[:, None]
                    + np.outer(p["log_umi"], np.log10(umi[at])))
        var = np.maximum(mu + mu ** 2 / p["theta"].to_numpy()[:, None], m["min_variance"])
        z = np.clip((counts[:, at] - mu) / np.sqrt(var), *m["clip"])
        residuals[:, at] = z - z.mean(axis=1, keepdims=True)
        fitted[f"model{k + 1}"] = {
            "feature_attributes": table,
            "cell_attributes": pd.DataFrame({"umi": umi[at], "log_umi": np.log10(umi[at])},
                                            index=m["cells"]),
            "umi_assay": "RNA", "clip_range": tuple(m["clip"]),
            "min_variance": m["min_variance"], "min_variance_original": "umi_median",
        }
    sct = create_assay5_object(counts=rna.layer_data("counts", features=genes),
                               feature_names=genes, cell_names=obj.cell_names())
    sct._add_layer("data", rna.layer_data("counts", features=genes).log1p())
    sct._add_layer("scale.data", residuals, feature_names=scaled)
    sct.misc["SCTModel.list"] = fitted
    sct.variable_features = list(variable)
    obj.assays["SCT"] = sct
    obj.active_assay = "SCT"
    return obj


@pytest.fixture(scope="module")
def sct_reference(make):
    def build(models="reference", scaled=None):
        cells = R["merged_cells"] if models == "merged" else make.reference
        ref = with_models(make(cells), R["models"][models])
        tc.run_pca(ref, n_pcs=30, features=SCT_VF)
        if scaled is not None:
            layer = ref.get_assay().layer_data("scale.data", features=scaled)
            ref.get_assay()._add_layer("scale.data", layer, feature_names=scaled)
        return ref

    return build


SCT = {"normalization_method": "SCT"}
STORED = {"reference_reduction": "pca"}
ARGUMENTS = {
    "lacks": STORED,
    "filtered": {**STORED, "anchor_features": VF[:40], "k_filter": 40, "max_features": 30},
    "unscaled": {**STORED, "scale": False, "l2_norm": False},
    "sct": {**STORED, **SCT},
    "sct_lacks": {**STORED, **SCT},
    "sct_own_pca": SCT,
    "sct_query": {**STORED, "recompute_residuals": False},
    "sct_models": {**STORED, **SCT},
}
WARNS = {
    "lacks": r"8 of the 70 genes of the reference's 'pca' are not in the anchor features",
    "filtered": "30 of the 70 genes",
    "sct_lacks": "8 of the 60 genes",
    "sct_query": "continuing with normalization_method='SCT'",
}


@pytest.fixture(scope="module")
def anchored(make, rna_reference, sct_reference):
    done = {}

    def run(name):
        if name not in done:
            reference = (rna_reference if not name.startswith("sct") else
                         sct_reference("merged" if name == "sct_models" else "reference",
                                       SCT_VF[:45] if name == "sct_own_pca" else None))
            lacking = {"lacks": VF[:8], "sct_lacks": SCT_VF[:8]}.get(name, ())
            query = make(make.query, without=lacking)
            if name == "sct_query":
                with_models(query, R["models"]["query"])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                anchors = tc.find_transfer_anchors(
                    reference, query, dims=R["runs"][name]["dims"], **ARGUMENTS[name])
            done[name] = anchors, [str(w.message) for w in caught]
        return done[name]

    return run


def test_the_reference_covers_the_cases():
    assert R["versions"]["Seurat"] == "6.0.1"
    assert set(R["runs"]) == set(ARGUMENTS)
    assert [len(m["cells"]) for m in R["models"]["merged"]] == [80, 160]


@pytest.mark.parametrize("name", list(ARGUMENTS))
def test_anchors_and_scores_match_seurat(anchored, name):
    anchors, caught = anchored(name)
    run = R["runs"][name]
    assert anchors.anchor_features == run["features"]
    theirs = dict(zip(zip(run["anchors"]["cell1"], run["anchors"]["cell2"]),
                      run["anchors"]["score"]))
    ours = list(zip(anchors.anchors["cell1"], anchors.anchors["cell2"]))
    assert len(ours) == len(theirs) and set(ours) == set(theirs)
    np.testing.assert_allclose(anchors.anchors["score"], [theirs[p] for p in ours], atol=1e-9)
    # A gene dropped from the projection, or a switch to SCT, is said and nothing else is.
    assert len(caught) == (name in WARNS), caught
    if name in WARNS:
        assert pd.Series(caught).str.contains(WARNS[name]).all()


@pytest.mark.parametrize("name", list(ARGUMENTS))
def test_the_projection_matches_seurat_up_to_sign(anchored, name):
    anchors, _ = anchored(name)
    for ours, theirs in zip(anchors.query_embedding.T, R["runs"][name]["projection"]):
        sign = np.sign(ours @ theirs)
        np.testing.assert_allclose(sign * ours, theirs, atol=1e-7)


@pytest.mark.parametrize("name", list(ARGUMENTS))
def test_transferred_labels_match_seurat(anchored, name):
    anchors, _ = anchored(name)
    run = R["runs"][name]
    pred = tc.transfer_data(anchors, refdata="type")
    assert list(pred["predicted.id"]) == run["predicted_id"]
    for col, theirs in run["scores"].items():
        np.testing.assert_allclose(pred[col], theirs, atol=1e-7)


@pytest.mark.parametrize("name", [n for n, r in R["runs"].items() if "ref_pca" in r])
def test_map_query_matches_seurat(anchored, name):
    anchors, _ = anchored(name)
    run = R["runs"][name]
    with warnings.catch_warnings():
        warnings.simplefilter("error")           # the anchors are in the space it corrects in
        pred = tc.map_query(anchors, refdata="type", reduction_model=None)
    assert list(pred["predicted.id"]) == run["predicted_id"]
    stored = anchors.query.reductions["ref.pca"]
    assert stored.misc["ref.dims"] == run["dims"]
    for ours, theirs in zip(stored.cell_embeddings.T, run["ref_pca"], strict=True):
        sign = np.sign(ours @ theirs)
        np.testing.assert_allclose(sign * ours, theirs, atol=1e-7)


def test_a_stored_pca_on_the_anchor_features_gives_the_computed_ones_anchors(make, rna_reference):
    query = make(make.query)
    stored = tc.find_transfer_anchors(rna_reference, query, reference_reduction="pca")
    computed = tc.find_transfer_anchors(rna_reference, query)
    pd.testing.assert_frame_equal(stored.anchors, computed.anchors, atol=1e-9)
    np.testing.assert_array_equal(stored.reference_embedding,
                                  rna_reference.reductions["pca"].cell_embeddings)


def test_projected_loadings_do_not_change_the_anchors(make, rna_reference):
    reference, query = rna_reference.subset(cells=rna_reference.cell_names()), make(make.query)
    want = tc.find_transfer_anchors(reference, query, reference_reduction="pca")
    pca = reference.reductions["pca"]
    genes = [f"EXTRA{i}" for i in range(3)] + pca.features()   # as project_dim leaves it
    pca.set_loadings(np.ones((len(genes), pca.cell_embeddings.shape[1])), feature_names=genes)
    got = tc.find_transfer_anchors(reference, query, reference_reduction="pca")
    pd.testing.assert_frame_equal(got.anchors, want.anchors)


def test_an_sct_query_is_mapped_from_its_counts(make, sct_reference, anchored):
    """``recompute_residuals=True``: the same anchors as the query's raw counts give."""
    query = with_models(make(make.query), R["models"]["query"])
    got = tc.find_transfer_anchors(sct_reference(), query, dims=20, **STORED, **SCT)
    pd.testing.assert_frame_equal(got.anchors, anchored("sct")[0].anchors)


def test_the_querys_depth_is_its_ncount_column_or_else_its_counts(make, sct_reference, anchored):
    reference = sct_reference()
    query = make(make.query)
    del query.meta_data["nCount_RNA"]
    got = tc.find_transfer_anchors(reference, query, dims=20, **STORED, **SCT)
    pd.testing.assert_frame_equal(got.anchors, anchored("sct")[0].anchors)
    query.meta_data["nCount_RNA"] = 1000.0
    other = tc.find_transfer_anchors(reference, query, dims=20, **STORED, **SCT)
    assert np.abs(other.query_embedding - got.query_embedding).max() > 0.1


def test_layers_in_another_cell_order_map_each_cell_as_itself(make, sct_reference, anchored):
    """Columns are matched to cells by the layer's own names (#250), in the counts the
    residuals come from and in ``scale.data``."""
    def turn(assay, layer):
        cells = assay.cells(layer)[::-1]
        assay._add_layer(layer, assay.layer_data(layer, cells=cells),
                         feature_names=assay.features(layer), cell_names=cells)

    reference, query = sct_reference(scaled=SCT_VF[:45]), make(make.query)
    turn(reference.get_assay(), "scale.data")
    turn(reference.assays["RNA"], "counts")
    turn(query.get_assay(), "counts")
    del query.meta_data["nCount_RNA"]
    got = tc.find_transfer_anchors(reference, query, dims=20, **SCT)
    pd.testing.assert_frame_equal(got.anchors, anchored("sct_own_pca")[0].anchors, atol=1e-9)


def test_truecells_own_sctransform_maps(make):
    """The model ``sctransform`` keeps has everything mapping reads."""
    reference, query = make(make.reference), make(make.query)
    tc.sctransform(reference, n_features=60)
    tc.run_pca(reference, n_pcs=20)
    anchors = tc.find_transfer_anchors(reference, query, dims=20, **STORED, **SCT)
    pred = tc.map_query(anchors, refdata="type", reduction_model=None)
    assert (pred["predicted.id"] == query.meta_data["type"]).mean() > 0.95
    assert query.active_assay == "RNA"


# ---- What is refused ---------------------------------------------------------


def _refused(match, reference, query, error=ValueError, **kwargs):
    with pytest.raises(error, match=match):
        tc.find_transfer_anchors(reference, query, **kwargs)


def test_a_reduction_that_cannot_be_used_is_refused(make, rna_reference):
    query = make(make.query[:80])
    _refused("'spca' not found", rna_reference, query, KeyError, reference_reduction="spca")
    _refused("has 30 dimensions, not all the ones dims asks for", rna_reference, query,
             reference_reduction="pca", dims=31)
    _refused("has 30 dimensions", rna_reference, query, reference_reduction="pca",
             dims=[0, 30])
    _refused("only goes with reduction='pcaproject'", rna_reference, query,
             reference_reduction="pca", reduction="cca")
    others = [g for g in rna_reference.get_assay().features() if g not in VF]
    _refused("None of the 70 genes of the reference's 'pca'", rna_reference, query,
             reference_reduction="pca", anchor_features=others)
    for name in ("lsiproject", "rpca"):
        _refused("Seurat's FindTransferAnchors has it; truecell does not", rna_reference,
                 query, reduction=name)


def test_a_reduction_of_another_assay_warns(make):
    reference = make(make.reference)
    tc.scale_data(reference, features=VF)
    tc.run_pca(reference, n_pcs=20, features=VF)
    with_models(reference, R["models"]["reference"])
    with pytest.warns(UserWarning, match="computed on its 'RNA' assay, but its active "
                                         "assay is 'SCT'"):
        tc.find_transfer_anchors(reference, make(make.query), dims=20,
                                 anchor_features=[g for g in VF if g in SCT_VF], **STORED, **SCT)


def test_sct_input_errors_say_what_to_do(make, rna_reference, sct_reference):
    query, reference = make(make.query[:80]), sct_reference()
    _refused("must be one of LogNormalize, SCT", rna_reference, query,
             normalization_method="CLR")
    _refused(r"active assay \('RNA'\) is not such an assay", rna_reference, query, **SCT)
    _refused("is an SCTransform assay", reference, query)
    _refused("needs reduction='pcaproject'", reference, query, reduction="cca", **SCT)
    split = make(make.query[:80])
    split.assays["RNA"] = split.get_assay().split_layers(["a", "b"] * 40, layer="counts")
    _refused("needs the 'counts' layer in one piece", reference, split, **SCT)
    gone = with_models(make(make.query), R["models"]["query"])
    del gone.assays["RNA"]
    _refused("no longer has", reference, gone, **SCT)
    with pytest.warns(UserWarning, match="k_filter is not used"):
        tc.find_transfer_anchors(reference, make(make.query), dims=20, k_filter=40,
                                 **STORED, **SCT)
    for model in reference.get_assay().misc["SCTModel.list"].values():
        del model["clip_range"]
    _refused("fitted by an older truecell", reference, query, **SCT)


def test_map_query_uses_the_reduction_the_anchors_were_found_in(make, rna_reference, anchored):
    anchors, _ = anchored("sct_own_pca")
    with pytest.raises(ValueError, match="found in the reference's own PCA"):
        tc.map_query(anchors, reduction_model=None)
    anchors = tc.find_transfer_anchors(rna_reference, make(make.query), **STORED)
    with pytest.raises(ValueError, match="found in the reference's 'pca', not in 'other'"):
        tc.map_query(anchors, reference_reduction="other", reduction_model=None)
    assert "ref.pca" not in anchors.query.reductions


def test_an_sct_assay_that_lost_its_models_in_a_file_is_refused(make, sct_reference):
    """Its counts are corrected ones, which must not be taken for raw counts."""
    lost = {"model1": "it has no feature table"}
    query = with_models(make(make.query), R["models"]["query"])
    query.get_assay().misc["SCTModel.dropped"] = lost
    del query.get_assay().misc["SCTModel.list"]
    reference = sct_reference()
    _refused("query's active assay .* lost SCTransform model", reference, query, **SCT)
    _refused("is an SCTransform assay", reference, query)
    reference.get_assay().misc["SCTModel.dropped"] = lost
    _refused("reference's active assay .* lost SCTransform model", reference,
             make(make.query), **SCT)


def test_an_sct_reference_read_back_from_anndata_maps_the_same(make, sct_reference, anchored):
    from truecell.compat.anndata import as_anndata, from_anndata

    reference = sct_reference()
    for model in reference.get_assay().misc["SCTModel.list"].values():
        model["median_umi"] = float(model["cell_attributes"]["umi"].median())
    back = from_anndata(as_anndata(reference, assay="SCT"))
    got = tc.find_transfer_anchors(back, make(make.query), dims=20, **STORED, **SCT)
    pd.testing.assert_frame_equal(got.anchors, anchored("sct")[0].anchors)
