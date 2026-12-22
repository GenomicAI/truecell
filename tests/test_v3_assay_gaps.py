"""A v3 assay made from ``data`` alone, and v3 objects in variable_feature_plot,
hvf_info and project_data (#265).

The R values are Seurat 6.0.1's (SeuratObject 5.4.0) on ``CreateAssayObject(data = d)``
with 60 genes and 80 cells.
"""
import copy

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.object_helpers import hvf_info

GENES, CELLS = [f"g{i}" for i in range(60)], [f"c{i}" for i in range(80)]


def _object(use_v5, genes=60, cells=80):
    rng = np.random.default_rng(0)
    counts = rng.poisson(rng.gamma(2, 2, (genes, 1)), (genes, cells)).astype(float) + 1
    obj = tc.create_truecell_object(
        sp.csc_matrix(counts), feature_names=[f"g{i}" for i in range(genes)],
        cell_names=[f"c{i}" for i in range(cells)], use_v5=use_v5)
    tc.normalize_data(obj)
    return obj


@pytest.fixture
def data_only():
    obj = _object(False)
    obj.assays["RNA"] = tc.create_assay_object(
        data=obj.assays["RNA"].data, feature_names=GENES, cell_names=CELLS)
    return obj


def test_counts_are_empty(data_only):
    # dim(GetAssayData(a, "counts")): 0 0, and so after subset() and RenameCells()
    assay = data_only.assays["RNA"]
    assert assay.counts.shape == (0, 0)
    assert not assay.has_layer("counts") and assay.has_layer("data")
    small = data_only.subset(cells=CELLS[:7]).assays["RNA"]
    assert small.counts.shape == (0, 0) and small.data.shape == (60, 7)
    assert data_only.rename_cells(add_cell_id="z").assays["RNA"].counts.shape == (0, 0)
    assert tc.diet_truecell(data_only).assays["RNA"].counts.shape == (0, 0)
    assay.set_assay_data("counts", assay.data)
    assert assay.has_layer("counts")


def test_vst_uses_data_with_seurats_warning(data_only):
    # Warning: selection.method set to 'vst' but count slot is empty; will use data slot instead
    with pytest.warns(UserWarning, match="count slot is empty; will use data slot instead"):
        tc.find_variable_features(data_only, nfeatures=10)
    assert len(data_only.assays["RNA"].variable_features) == 10


@pytest.mark.parametrize("read", [
    lambda o: o.fetch_data(["g1"], layer="counts"),
    lambda o: o.assays["RNA"].layer_data("counts", cells=CELLS[:2]),
])
def test_reading_the_missing_counts_is_an_error(data_only, read):
    with pytest.raises(KeyError, match="'counts' is empty in this assay"):
        read(data_only)


@pytest.mark.parametrize("call", [
    # Seurat's NormalizeData empties `data` here without a word.
    pytest.param(tc.normalize_data, id="normalize_data"),
    pytest.param(lambda o: tc.percentage_feature_set(o, "^g1"), id="percentage_feature_set"),
    pytest.param(lambda o: tc.scale_data(o, layer="counts"), id="scale_data"),
    pytest.param(lambda o: tc.find_markers(o, "a", "b", layer="counts"), id="find_markers"),
    *[pytest.param(lambda o, t=t: tc.find_markers(o, "a", "b", test_use=t), id=t)
      for t in ("negbinom", "poisson", "deseq2")],
    pytest.param(lambda o: tc.add_module_score(o, [GENES[:3]], layer="counts", nbin=4, ctrl=3),
                 id="add_module_score"),
    pytest.param(lambda o: tc.leverage_score(o, features=GENES, layer="counts"), id="leverage_score"),
    pytest.param(lambda o: tc.hto_demux(o, assay="RNA"), id="hto_demux"),
    pytest.param(lambda o: tc.multiseq_demux(o, assay="RNA"), id="multiseq_demux"),
    pytest.param(lambda o: tc.glm_pca(o, features=GENES, n_components=2), id="glm_pca"),
])
def test_functions_that_need_counts_name_the_missing_layer(data_only, call):
    """leverage_score raised an IndexError once the empty slot was 0 x 0."""
    data_only.idents = pd.Categorical(["a", "b"] * 40)
    before = data_only.assays["RNA"].data.copy()
    with pytest.raises(ValueError, match=r"needs the 'counts' layer|Layer 'counts' is empty in assay 'RNA'"):
        call(data_only)
    assert (data_only.assays["RNA"].data != before).nnz == 0


def test_prep_sct_find_markers_names_the_missing_counts():
    halves = [_object(False), _object(False).rename_cells(add_cell_id="b").subset(
        cells=[f"b_{c}" for c in CELLS[:50]])]
    halves[1].assays["RNA"].counts = halves[1].assays["RNA"].counts * 3
    for half in halves:
        tc.sctransform(half, n_features=20, min_cells=1)
    merged = halves[0].merge(halves[1])
    rna = merged.assays["RNA"]
    merged.assays["RNA"] = tc.create_assay_object(
        data=rna.data, feature_names=rna.features(), cell_names=rna.cells())
    with pytest.raises(ValueError, match="'RNA' has no counts layer"):
        tc.prep_sct_find_markers(merged)


def test_other_functions_say_so(data_only):
    with pytest.raises(ValueError, match="requires a counts layer"):
        tc.sctransform(data_only, verbose=False)
    # DietSeurat(o, layers = "counts"): None of the requested layers found
    with pytest.raises(ValueError, match="None of the requested layers found"):
        tc.diet_truecell(data_only, layers="counts")


@pytest.mark.parametrize("first", ["data only", "both"])
def test_a_merge_fills_the_missing_counts_with_zeros(data_only, first):
    # merge(a, f): counts 60 x 160, colSums 0 over a's cells; data as each had it
    full = _object(False).rename_cells(add_cell_id="f")
    pair = (data_only, full) if first == "data only" else (full, data_only)
    assay = pair[0].merge(pair[1]).assays["RNA"]
    for layer in ("counts", "data"):
        whole = assay.layer_data(layer, cells=full.cell_names())
        assert (whole != full.assays["RNA"].layer_data(layer)).nnz == 0
    assert assay.layer_data("counts", cells=CELLS).sum() == 0
    assert (assay.layer_data("data", cells=CELLS) != data_only.assays["RNA"].data).nnz == 0


def test_a_subset_to_no_cells_still_has_its_layers():
    assay = _object(False).assays["RNA"].subset(cells=[])
    assert assay.has_layer("counts") and assay.counts.shape == (60, 0)


@pytest.mark.parametrize("method", ["vst", "mvp", "disp"])
def test_the_statistics_and_the_plot_are_the_v5_ones(method):
    import matplotlib.pyplot as plt

    drawn, tables = [], []
    for use_v5 in (True, False):
        obj = _object(use_v5, 200, 90)
        tc.find_variable_features(obj, selection_method=method, nfeatures=30)
        ax = tc.variable_feature_plot(obj).axes[0]
        drawn.append([ax.get_xscale(), ax.get_ylabel(), [t.get_text() for t in ax.texts],
                      [np.asarray(c.get_offsets()).tolist() for c in ax.collections]])
        tables.append(hvf_info(obj, status=True))
        plt.close("all")
    assert drawn[0] == drawn[1]
    pd.testing.assert_frame_equal(*tables)


def test_variable_feature_plot_with_no_statistics():
    assert tc.variable_feature_plot(_object(False)).axes[0].get_ylabel() == "Dispersion"


def test_project_data_gives_the_v5_result():
    out = []
    for use_v5 in (True, False):
        obj = _object(use_v5, 100, 150)
        obj.meta_data["ct"] = np.array(["A", "B", "C"])[np.arange(150) % 3]
        tc.find_variable_features(obj, nfeatures=40)
        tc.scale_data(obj)
        tc.run_pca(obj, n_pcs=6)
        sketch = tc.sketch_data(copy.deepcopy(obj), ncells=80, seed=1)
        tc.find_variable_features(sketch, nfeatures=40)
        tc.scale_data(sketch)
        tc.run_pca(sketch, n_pcs=6)
        tc.project_data(obj, sketch, dims=range(6), refdata="ct")
        out.append(obj)
    np.testing.assert_allclose(out[0].reductions["pca.full"].cell_embeddings,
                               out[1].reductions["pca.full"].cell_embeddings, atol=1e-8)
    assert out[0].meta_data["ct"].tolist() == out[1].meta_data["ct"].tolist()
