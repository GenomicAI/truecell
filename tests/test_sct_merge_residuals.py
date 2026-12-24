"""Merging SCTransform assays that scaled different genes, against Seurat 6.0.1 (#248).

``merge.SCTAssay`` first gives every object the residuals of every gene any of them
scaled, from its own model and raw counts, and keeps the genes all of them then have.
truecell kept only the genes every object had scaled.

``tests/data/sct_merge_r_reference.json`` comes from ``make_sct_merge_r_reference.R``.
The objects here are given the models R fitted, and R's stored residuals, so what is
compared is the merge and not the fit.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp

import truecell as tc
from truecell.lazy import LazyMatrix, open_lazy_matrix, write_lazy_matrix
from truecell.sctransform import _counts_at_depth, _log1p_sparse

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "sct_merge_r_reference.json").read_text())


def _transfer():
    import gzip

    folder = DATA / "transfer"

    def read(stem):
        path = next(folder.glob(f"{stem}*"))
        return gzip.open(path) if path.suffix == ".gz" else open(path, "rb")

    with read("matrix") as fh:
        counts = sp.csc_matrix(scipy.io.mmread(fh))
    names = []
    for stem, column in (("features", 1), ("barcodes", 0)):
        with read(stem) as fh:
            names.append([line.decode().rstrip("\n").split("\t")[column] for line in fh])
    return counts, *names


COUNTS, GENES, CELLS = _transfer()


def _object(key, raw="RNA", **raw_kw):
    """An object holding the SCT assay R fitted as ``key``."""
    spec = R["objects"][key]
    rows = [GENES.index(g) for g in spec["genes"]]
    cols = [CELLS.index(c) for c in spec["cells"]]
    counts = COUNTS[rows][:, cols].astype(float)
    o = tc.create_truecell_object(counts, feature_names=spec["genes"], cell_names=spec["cells"],
                                  assay=raw, project=key, **raw_kw)
    fitted = spec["fitted"]
    model = pd.DataFrame({"theta": [float(t) for t in spec["theta"]],
                          "(Intercept)": spec["intercept"], "log_umi": spec["log_umi"]}, index=fitted)
    depth = pd.DataFrame({"umi": spec["umi"], "log_umi": spec["cell_log_umi"]}, index=spec["cells"])
    corrected, _ = _counts_at_depth(
        counts.tocsr()[[spec["genes"].index(g) for g in fitted]],
        {"intercept": model["(Intercept)"].to_numpy(), "slope": model["log_umi"].to_numpy(),
         "theta": model["theta"].to_numpy()},
        depth["log_umi"].to_numpy(), float(np.median(depth["log_umi"])),
        min_variance=float(spec["min_variance"]))
    sct = tc.Assay5(layers={"counts": corrected, "data": _log1p_sparse(corrected)},
                    feature_names=fitted, cell_names=spec["cells"], key="sct_", assay_orig=raw,
                    misc={"SCTModel.list": {"model1": {
                        "feature_attributes": model, "cell_attributes": depth,
                        "median_umi": spec["median_umi"], "umi_assay": raw,
                        "clip_range": tuple(spec["clip"]),
                        "min_variance": float(spec["min_variance"])}}})
    scaled = spec["scale.data"]
    sct.set_layer_data("scale.data", sp.csc_matrix(np.array(scaled["values"])),
                       feature_names=scaled["features"])
    sct.variable_features = scaled["features"]
    o.assays["SCT"] = sct
    o.active_assay = "SCT"
    return o


def _check(merged, want, values=None):
    sct = merged.assays["SCT"]
    assert sct.features("scale.data") == want["features"]
    assert sct.cells() == want["cells"]
    assert sct.variable_features == want["variable"] == []
    models = sct.misc["SCTModel.list"]
    assert list(models) == want["models"]
    assert [list(m["cell_attributes"].index) for m in models.values()] == want["model_cells"]
    if values is None:
        values = np.array(want["values"])
    np.testing.assert_allclose(_residuals(merged), values, atol=1e-8)


def _residuals(merged):
    return merged.assays["SCT"].layer_data("scale.data").toarray()


@pytest.mark.parametrize("case, first, others", [
    ("two", "s1", ["s2"]),
    ("three", "s1", ["s2", "s3"]),     # s3's model lacks two genes the others scaled
    ("v1", "v1", ["w1"]),              # no variance floor
    ("clip", "clip", ["s2"]),          # each object's own clip
    ("cut", "cut", ["s2"]),            # the floor stays the fitted one after a subset
])
def test_the_merge_has_seurats_genes_and_residuals(case, first, others):
    scaled = [set(R["objects"][k]["scale.data"]["features"]) for k in (first, *others)]
    assert len(R[case]["features"]) > len(set.intersection(*scaled))
    _check(_object(first).merge([_object(k) for k in others]), R[case])


def test_scale_data_follows_the_merged_assays_gene_order():
    """The genes were sorted by name, which the first reference could not show."""
    want = R["two"]["features"]
    assert want != sorted(want)
    sct = _object("s1").merge(_object("s2")).assays["SCT"]
    assert want == [g for g in sct.features() if g in want]
    alone = _object("s1").assays["SCT"].merge(_object("s2").assays["SCT"])
    kept = alone.features("scale.data")
    assert kept == [g for g in alone.features() if g in kept] != sorted(kept)


def test_the_reference_covers_genes_a_model_lacks():
    union = {g for k in ("s1", "s2", "s3") for g in R["objects"][k]["scale.data"]["features"]}
    lacking = union - set(R["objects"]["s3"]["fitted"])
    assert lacking
    assert set(R["three"]["features"]) == union - lacking


def test_a_merge_can_be_merged_again():
    """Each model takes its own cells. Seurat stops here once RNA's layers are joined."""
    two, three = _object("s1").merge(_object("s2")), _object("s1").merge([_object("s2"), _object("s3")])
    _check(two.merge(_object("s3")), R["before"], _residuals(three))
    at = {c: j for j, c in enumerate(R["three"]["cells"])}
    _check(_object("s3").merge(two), R["last"], _residuals(three)[:, [at[c] for c in R["last"]["cells"]]])


def test_repeated_cell_names():
    s1, twin = _object("s1"), _object("s2")
    twin = twin.rename_cells(R["objects"]["s1"]["cells"][:35])
    with pytest.warns(UserWarning, match="duplicated across objects"):
        merged = s1.merge(twin)
    _check(merged, R["repeated"], np.array(R["two"]["values"]))


# ---------------------------------------------------------------------------
# What follows a merge
# ---------------------------------------------------------------------------

def test_prep_and_find_markers_after_the_merge():
    merged = _object("s1").merge(_object("s2"))
    tc.prep_sct_find_markers(merged, verbose=False)
    merged.idents = pd.Categorical(["a"] * 40 + ["b"] * 35)
    got = tc.find_markers(merged, "a", "b", assay="SCT", test_use="t", logfc_threshold=0, min_pct=0)
    want = pd.DataFrame(R["markers"]).set_index("genes")
    got = got.loc[want.index]
    np.testing.assert_allclose(got["avg_log2FC"], want["avg_log2FC"], atol=1e-8)
    np.testing.assert_allclose(got["p_val"], want["p_val"], rtol=1e-6)


def test_pca_and_plots_read_the_recomputed_genes():
    merged = _object("s1").merge(_object("s2"))
    genes = R["two"]["features"]
    tc.run_pca(merged, features=genes, n_pcs=5)
    np.testing.assert_allclose(merged.reductions["pca"].stdev, R["stdev"], rtol=1e-6)
    only_one = sorted(set(genes) - set(R["objects"]["s1"]["scale.data"]["features"]))[:2]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tc.do_heatmap(merged, features=only_one)
    tc.vln_plot(merged, only_one[:1], layer="scale.data")


# ---------------------------------------------------------------------------
# Raw counts, memory and what is left alone
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw_kw", [{"raw": "Spatial"}, {"use_v5": False}])
def test_the_raw_counts_are_the_assay_the_model_names(raw_kw):
    """Seurat looks only in "RNA"; fitted on "Spatial", its merge loses the genes."""
    merged = _object("s1", **raw_kw).merge(_object("s2", **raw_kw))
    _check(merged, R["two"])


def test_split_raw_counts_are_read_by_cell():
    s1 = _object("s1")
    s1.assays["RNA"] = s1.assays["RNA"].split_layers(["x", "y"] * 20, layer="counts")
    _check(s1.merge(_object("s2")), R["two"])


def test_only_the_missing_genes_are_read_from_disk(tmp_path, monkeypatch):
    s1 = _object("s1")
    write_lazy_matrix(s1.assays["RNA"].layers["counts"], tmp_path / "m")
    s1.assays["RNA"].layers["counts"] = open_lazy_matrix(tmp_path / "m")
    read, take = [], LazyMatrix.__getitem__

    def spy(self, key):
        out = take(self, key)
        read.append(out.shape)
        return out

    monkeypatch.setattr(LazyMatrix, "__getitem__", spy)
    from truecell.sctransform import _sct_assays_to_merge

    first, _ = _sct_assays_to_merge([s1, _object("s2")], "SCT")
    missing = set(R["two"]["features"]) - set(R["objects"]["s1"]["scale.data"]["features"])
    assert read == [(len(missing), 40)]
    assert first.features("scale.data") == R["two"]["features"]


def test_the_objects_merged_are_left_as_they_were():
    s1, s2 = _object("s1"), _object("s2")
    before = _residuals(s1)
    s1.merge(s2)
    assert s1.assays["SCT"].features("scale.data") == R["objects"]["s1"]["scale.data"]["features"]
    np.testing.assert_array_equal(_residuals(s1), before)


@pytest.mark.parametrize("spoil", [
    lambda o: o.assays.pop("RNA"),
    lambda o: o.assays["SCT"].misc["SCTModel.list"]["model1"].pop("clip_range"),  # an older object
])
def test_without_raw_counts_only_the_objects_own_genes_are_kept(spoil):
    """As Seurat's: 'first without RNA' keeps the genes that object scaled."""
    s1 = _object("s1")
    spoil(s1)
    with pytest.warns(UserWarning, match=r"object\(s\) \[1\] .*left out of scale\.data"):
        merged = s1.merge(_object("s2"))
    own = R["objects"]["s1"]["scale.data"]["features"]
    assert merged.assays["SCT"].features("scale.data") == [
        g for g in R["objects"]["s1"]["genes"] if g in own]


def test_no_gene_in_every_model_leaves_no_scale_data():
    """Seurat's merge of SCT assays over genes 1-45 and 46-90 has counts and data."""
    halves = [tc.create_truecell_object(COUNTS[g][:, c], feature_names=GENES[g], cell_names=CELLS[c])
              for g, c in ((slice(0, 45), slice(0, 150)), (slice(45, 90), slice(260, 400)))]
    for o in halves:
        tc.sctransform(o, n_features=20, min_cells=1)
    assert list(halves[0].merge(halves[1]).assays["SCT"].layers) == ["counts", "data"]


def test_sctransform_records_what_the_merge_needs():
    """Fitted by truecell: recomputing a scaled gene gives the residuals it stored."""
    from truecell.sctransform import _new_residuals

    for flavor in ("v1", "v2"):
        o = tc.create_truecell_object(COUNTS[:, :150], feature_names=GENES, cell_names=CELLS[:150])
        tc.sctransform(o, n_features=30, min_cells=1, vst_flavor=flavor)
        sct = o.assays["SCT"]
        scaled = sct.features("scale.data")
        again = _new_residuals(sct, o.assays["RNA"], "RNA", scaled)
        np.testing.assert_allclose(again.toarray(), sct.layer_data("scale.data").toarray(), atol=1e-12)
