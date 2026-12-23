"""scale.data's rows are in the assay's gene order, as Seurat's (#244).

The R values are Seurat 6.0.1's on the first 60 genes and 30 cells of the planted
transfer bundle, the same for ``Assay`` and ``Assay5`` unless said.
"""
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.io import read_10x

DATA = Path(__file__).parent / "data" / "transfer"
# rownames(GetAssayData(ScaleData(o)[["RNA"]], layer = "scale.data"))
SCALED = [f"G{i:03d}" for i in (*range(1, 12), 14, 15, 19, 28)]
# rownames(Loadings(RunPCA(o, npcs = 3)[["pca"]])), the order of VariableFeatures(o)
LOADINGS = [f"G{i:03d}" for i in (14, 9, 15, 5, 10, 8, 2, 11, 3, 6, 28, 7, 1, 4, 19)]


@pytest.fixture(params=[True, False], ids=["v5", "v3"])
def obj(request):
    counts, genes, cells = read_10x(DATA)
    o = tc.create_truecell_object(counts[:60][:, :30], feature_names=genes[:60],
                                  cell_names=cells[:30], use_v5=request.param)
    tc.normalize_data(o)
    tc.find_variable_features(o, nfeatures=15)
    return o


def _rows(assay):
    mat = assay.layer_data("scale.data")
    mat = mat.toarray() if sp.issparse(mat) else np.asarray(mat)
    return dict(zip(assay.features("scale.data"), mat))


def test_the_rows_are_in_the_assays_order(obj):
    tc.scale_data(obj)
    assay = obj.get_assay()
    assert assay.features("scale.data") == assay._scaled_features == SCALED
    data = assay.layer_data("data", features=["G014"]).toarray()[0]
    np.testing.assert_allclose(_rows(assay)["G014"], (data - data.mean()) / data.std(ddof=1))


def test_the_order_asked_for_does_not_matter(obj):
    tc.scale_data(obj)
    want = _rows(obj.get_assay())
    tc.scale_data(obj, features=LOADINGS[::-1])
    got = _rows(obj.get_assay())
    assert list(got) == SCALED
    np.testing.assert_array_equal(list(got.values()), list(want.values()))
    # ScaleData(o, features = c("G009", "zz", "G003", "G009")): G003 G009
    tc.scale_data(obj, features=["G009", "zz", "G003", "G009"])
    assert obj.get_assay().features("scale.data") == ["G003", "G009"]


def test_a_gene_regressed_on_keeps_its_row(obj):
    tc.scale_data(obj, vars_to_regress=["G005"])
    rows = _rows(obj.get_assay())
    assert list(rows) == SCALED
    g5 = obj.get_assay().layer_data("data", features=["G005"]).toarray()[0]
    assert abs(np.corrcoef(rows["G014"], g5)[0, 1]) < 1e-9


def test_a_pca_keeps_the_variable_features_order(obj):
    tc.scale_data(obj)
    tc.run_pca(obj, n_pcs=3)
    assert obj.reductions["pca"].features() == obj.get_assay().variable_features == LOADINGS


def test_a_subset_keeps_the_rows_in_its_own_order(obj):
    # subset(a, features = c("G014", "G002", "G005")): the assay and its scale.data are
    # both G002 G005 G014 for Assay5, and both G014 G002 G005 for Assay.
    tc.scale_data(obj)
    want = _rows(obj.get_assay())
    small = obj.get_assay().subset(features=["G014", "G002", "G005"])
    order = ["G002", "G005", "G014"] if hasattr(small, "layers") else ["G014", "G002", "G005"]
    got = _rows(small)
    assert small.features() == list(got) == order
    for gene in order:
        np.testing.assert_array_equal(got[gene], want[gene])


def test_sctransform_and_an_assay_of_ranked_genes(obj):
    # SCTransform's scale.data is in gene order too; an integrated assay's genes are the
    # anchor features by rank, and ScaleData keeps that order.
    tc.sctransform(obj, n_features=10, verbose=False)
    sct = obj.assays["SCT"]
    held = set(sct.features("scale.data"))
    assert sct.features("scale.data") == [g for g in sct.features() if g in held]
    rna = obj.assays["RNA"]
    obj.assays["integrated"] = tc.create_assay5_object(
        data=rna.layer_data("data", features=LOADINGS), feature_names=LOADINGS,
        cell_names=obj.cell_names())
    tc.scale_data(obj, assay="integrated", features=LOADINGS[::-1])
    assert obj.assays["integrated"].features("scale.data") == LOADINGS


def _merged_objects():
    """G060 to G001 in 30 cells, and G041 to G090 in 30 others."""
    counts, genes, cells = read_10x(DATA)
    pair = []
    for rows, cols, scaled in ((range(59, -1, -1), range(30), ["G005", "G020", "G050"]),
                               (range(40, 90), range(260, 290), ["G045", "G070", "G050"])):
        o = tc.create_truecell_object(
            counts[list(rows)][:, list(cols)], feature_names=[genes[i] for i in rows],
            cell_names=[cells[j] for j in cols])
        tc.normalize_data(o)
        tc.scale_data(o, features=scaled)
        pair.append(o)
    return pair


def test_a_merge_and_scale_data_after_it_use_the_merged_assays_order():
    # Features(JoinLayers(merge(a, b))[["RNA"]], layer = "scale.data"), which listed the
    # first object's scaled genes and then the second's here.
    first, second = _merged_objects()
    merged = first.merge(second)
    assay = merged.assays["RNA"]
    assert assay.features("scale.data") == ["G050", "G045", "G020", "G005", "G070"]
    np.testing.assert_array_equal(
        assay.layer_data("scale.data", features=["G020"], cells=first.cell_names()).toarray(),
        first.assays["RNA"].layer_data("scale.data", features=["G020"]).toarray())
    tc.scale_data(merged, features=["G070", "G005", "G045", "G050"])
    assert assay.features("scale.data") == ["G050", "G045", "G005", "G070"]


def test_scale_data_after_merging_sctransform_assays_keeps_the_order():
    objects = _merged_objects()
    for o in objects:
        tc.sctransform(o, n_features=10, min_cells=1)
    merged = objects[0].merge(objects[1])
    sct = merged.assays["SCT"]
    held = sct.features("scale.data")
    assert held == [g for g in sct.features() if g in held] != sorted(held)
    tc.scale_data(merged, features=held[::-1])
    assert sct.features("scale.data") == held


def test_joining_a_split_scale_data_uses_the_assays_order():
    o = _merged_objects()[0]
    assay = o.assays["RNA"]
    rows = ["G005", "G050", "G020"]
    assay.set_layer_data("scale.data", assay.layer_data("scale.data", features=rows), feature_names=rows)
    joined = assay.split_layers(["x", "y"] * 15, layer="scale.data").join_layers()
    assert joined.features("scale.data") == ["G050", "G020", "G005"]
    np.testing.assert_array_equal(joined.layer_data("scale.data", features=rows).toarray(),
                                  assay.layer_data("scale.data").toarray())


def test_one_gene_may_be_given_as_a_string(obj):
    """It was read letter by letter, and scale.data came out empty."""
    tc.scale_data(obj, features="G005")
    assert obj.get_assay().features("scale.data") == ["G005"]


def test_genes_the_assay_lacks(obj):
    """Seurat stops with "features are not found" when it has none of them. With some, it
    scales the rest and says nothing; truecell names those it left out."""
    with pytest.raises(ValueError, match=r"features are not found: none of the 2 genes given "
                                         r"\(nope1, nope2\) is in assay 'RNA'"):
        tc.scale_data(obj, features=["nope2", "nope1"])
    with pytest.raises(ValueError, match="features is empty"):
        tc.scale_data(obj, features=[])
    with pytest.warns(UserWarning, match="1 of the 2 features are not in assay 'RNA' and are "
                                         "left out: nope1") as w:
        tc.scale_data(obj, features=["G005", "nope1"])
    assert w[0].filename == __file__
    assert obj.get_assay().features("scale.data") == ["G005"]
