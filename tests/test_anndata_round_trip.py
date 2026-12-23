"""An object survives the trip through AnnData, in memory and through an ``.h5ad``.

`as_anndata` wrote a PCA's loadings only when the PCA had used every gene, and no
SDs, keys, assay names or order of the variable features; `from_anndata` called ``X``
the counts whatever it was, which lost a v3 assay's ``data`` (#195).

The names are Scanpy's (``X_pca``, ``PCs``, ``uns["pca"]["variance"]``,
``highly_variable``), so a file Scanpy wrote loads too. Scanpy is not a dependency:
`_scanpy_file` builds what ``sc.pp.highly_variable_genes(flavor="seurat_v3")``,
``sc.pp.pca`` and ``sc.pp.neighbors`` leave behind, by hand. Seurat has no AnnData
bridge, so there is no R reference.
"""
import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

anndata = pytest.importorskip("anndata", reason="anndata not installed")

import truecell
from truecell.compat.anndata import as_anndata, from_anndata
from truecell.dimreduc import DimReduc
from truecell.jackstraw import jack_straw
from truecell.preprocessing import scale_data
from truecell.reduction import run_pca

N_GENES, N_CELLS, N_VARIABLE, N_PCS = 60, 40, 20, 5
GENES = [f"g{i}" for i in range(N_GENES)]
CELLS = [f"c{i}" for i in range(N_CELLS)]


def _counts():
    return sp.csc_matrix(np.random.default_rng(0).poisson(2, (N_GENES, N_CELLS)).astype(float))


def _standard(use_v5=True, assay="RNA"):
    obj = truecell.create_truecell_object(
        _counts(), feature_names=GENES, cell_names=CELLS, use_v5=use_v5, assay=assay,
        project="study")
    truecell.normalize_data(obj)
    truecell.find_variable_features(obj, nfeatures=N_VARIABLE)
    truecell.scale_data(obj)
    truecell.run_pca(obj, n_pcs=N_PCS)
    truecell.find_neighbors(obj, dims=range(N_PCS), k_param=5)
    truecell.find_clusters(obj, resolution=1.0)
    even = np.arange(N_CELLS) % 2 == 0
    obj.meta_data["celltype"] = pd.Categorical(np.where(even, "T", "B"),
                                               categories=["T", "NK", "B"], ordered=True)
    obj.meta_data["donor"] = np.where(even, "z", "a")
    obj.idents = pd.Categorical(np.where(even, "T", "B"), categories=["T", "B"])
    return obj


def _dense(matrix):
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)


@pytest.fixture(params=["memory", "h5ad"])
def trip(request, tmp_path):
    """obj -> AnnData -> obj, with an ``.h5ad`` in between or not."""
    def go(obj, change=None, **back):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="as_anndata left out 'scale")
            adata = as_anndata(obj)
        if change is not None:
            adata = change(adata)
        if request.param == "h5ad":
            adata.write_h5ad(tmp_path / "x.h5ad")
            adata = anndata.read_h5ad(tmp_path / "x.h5ad")
        return from_anndata(adata, **back)
    return go


# ---------------------------------------------------------------------------
# There and back
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("use_v5", [True, False])
def test_a_pca_comes_back_whole(trip, use_v5):
    obj = _standard(use_v5)
    was, now = obj.reductions["pca"], trip(obj).reductions["pca"]
    np.testing.assert_array_equal(now.cell_embeddings, was.cell_embeddings)
    assert now.features() == was.features() and len(now.features()) == N_VARIABLE
    np.testing.assert_array_equal(now.feature_loadings, was.feature_loadings)
    np.testing.assert_array_equal(now.stdev, was.stdev)      # to the last bit
    assert (now.key, now.assay_used, now.is_global()) == ("PC_", "RNA", False)


def test_the_pca_is_where_scanpy_looks():
    obj = _standard()
    with pytest.warns(UserWarning, match="left out 'scale.data'"):
        adata = as_anndata(obj)
    pca = obj.reductions["pca"]
    np.testing.assert_allclose(adata.uns["pca"]["variance"], pca.stdev ** 2, rtol=1e-12)
    loadings = pd.DataFrame(adata.varm["PCs"], index=GENES)
    np.testing.assert_array_equal(loadings.loc[pca.features()], pca.feature_loadings)
    assert not loadings.drop(index=pca.features()).to_numpy().any()
    chosen = adata.var[adata.var["highly_variable"]].sort_values("highly_variable_rank")
    assert list(chosen.index) == obj.get_assay().variable_features


@pytest.mark.parametrize("use_v5", [True, False])
def test_the_variable_features_keep_their_order(trip, use_v5):
    obj = _standard(use_v5)
    wanted = obj.get_assay().variable_features
    assert wanted != sorted(wanted, key=GENES.index)
    back = trip(obj)
    assert back.get_assay().variable_features == wanted
    assert "highly_variable_rank" not in back.get_assay().meta_data


def test_variable_features_set_by_hand_replace_an_older_column(trip):
    obj = _standard()
    obj.get_assay()._var_features = ["g9", "g2", "g5"]
    assert trip(obj).get_assay().variable_features == ["g9", "g2", "g5"]


def test_identities_and_factors_keep_their_levels(trip):
    obj = _standard()
    back = trip(obj)
    assert list(back.idents) == list(obj.idents)
    assert list(back.idents.categories) == ["T", "B"]
    pd.testing.assert_frame_equal(back.meta_data, obj.meta_data, check_names=False,
                                  check_index_type=False)


def test_levels_ordered_since_are_kept(trip):
    def reorder(adata):
        adata.obs["donor"] = pd.Categorical(adata.obs["donor"], categories=["z", "a"])
        return adata

    assert list(trip(_standard(), reorder).meta_data["donor"].cat.categories) == ["z", "a"]


def test_a_v3_assay_keeps_its_data(trip):
    obj = _standard(use_v5=False)
    truecell.scale_data(obj, features=GENES)
    back = trip(obj).get_assay()
    assert set(back.layers) == {"counts", "data", "scale.data"}
    for name, was in (("counts", obj.get_assay().counts), ("data", obj.get_assay().data),
                      ("scale.data", obj.get_assay().scale_data)):
        np.testing.assert_array_equal(_dense(back.layers[name]), _dense(was))


def test_an_assay_with_only_data_does_not_gain_counts(trip):
    assay = truecell.create_assay5_object(data=_counts(), feature_names=GENES, cell_names=CELLS)
    obj = truecell.Truecell({"RNA": assay}, pd.DataFrame(index=CELLS), "RNA")
    assert list(trip(obj).get_assay().layers) == ["data"]


def test_layers_held_in_another_order_come_back_by_name(trip):
    obj = _standard()
    ranked = GENES[::-1]
    scaled = np.arange(N_GENES * N_CELLS, dtype=float).reshape(N_GENES, N_CELLS)
    obj.get_assay().set_layer_data("mine", scaled, feature_names=ranked)
    assay = trip(obj).get_assay()
    assert list(assay.layers) == ["counts", "data", "mine"]
    got = pd.DataFrame(_dense(assay.layers["mine"]), index=assay.features("mine"))
    np.testing.assert_array_equal(got.loc[ranked], scaled)


@pytest.mark.parametrize("order", ["the assay's", "another"])
def test_a_layer_on_disk_is_read_once(trip, tmp_path, monkeypatch, order):
    """A LazyMatrix has no ``.T``, so one in the usual order raised AttributeError."""
    obj = _standard()
    rows = GENES if order == "the assay's" else GENES[::-1]
    columns = CELLS if order == "the assay's" else CELLS[::-1]
    was = {}
    for name in ("counts", "data"):
        matrix = obj.get_assay().layers[name]
        was[name] = matrix.toarray()
        if order == "another":
            matrix = matrix[::-1, ::-1]
        lazy = truecell.write_lazy_matrix(matrix, tmp_path / name)
        obj.get_assay().set_layer_data(name, lazy, feature_names=rows, cell_names=columns)
        assert truecell.lazy.is_lazy(obj.get_assay().layers[name])

    reads = []

    def counting(real):
        def counted(self, *args):
            reads.append(self.path.name)
            return real(self, *args)
        return counted

    for method in ("to_scipy", "_read_columns"):
        real = getattr(truecell.lazy.LazyMatrix, method)
        monkeypatch.setattr(truecell.lazy.LazyMatrix, method, counting(real))
    back = trip(obj).get_assay()
    assert sorted(reads) == ["counts", "data"]
    for name, matrix in was.items():
        np.testing.assert_array_equal(_dense(back.layers[name]), matrix)


def test_the_assay_name_and_keys_come_back(trip):
    obj = _standard(assay="Spatial")
    obj.get_assay().key = "tissue_"
    back = trip(obj)
    assert back.active_assay == "Spatial" and list(back.assays) == ["Spatial"]
    assert back.get_assay().key == "tissue_"
    assert back.project_name == "study"
    assert back.misc == {}


def test_assay_renames_it(trip):
    back = trip(_standard(assay="Spatial"), assay="RNA")
    assert back.get_assay().key == "rna_"
    assert back.reductions["pca"].assay_used == "RNA"
    assert back.graphs["Spatial_snn"].assay_used == "RNA"


def test_graphs_keep_their_assay(trip):
    obj = _standard()
    back = trip(obj)
    assert list(back.graphs) == list(obj.graphs)
    for name, was in obj.graphs.items():
        assert back.graphs[name].assay_used == "RNA"
        np.testing.assert_array_equal(back.graphs[name].toarray(), was.toarray())


def test_a_graph_over_some_cells_comes_back_over_those(trip):
    """``obsp`` covers every cell, so a cell the graph lacks has an empty row there."""
    obj = _standard()
    some = CELLS[30:10:-1]
    was = obj.graphs["some"] = obj.graphs["RNA_snn"].subset(some)
    assert was.nnz > len(some)
    with pytest.warns(UserWarning, match="left out 'scale.data'"):
        obsp = pd.DataFrame(as_anndata(obj).obsp["some"].toarray(), CELLS, CELLS)
    np.testing.assert_array_equal(obsp.loc[some, some], was.toarray())
    assert not obsp.drop(index=some).to_numpy().any()
    assert not obsp.drop(columns=some).to_numpy().any()

    back = trip(obj)
    assert back.graphs["some"].cells() == some and back.graphs["some"].assay_used == "RNA"
    np.testing.assert_array_equal(back.graphs["some"].toarray(), was.toarray())
    assert back.graphs["RNA_snn"].cells() == CELLS

    # Cells taken out of the AnnData leave the graph too.
    kept = CELLS[20:]
    part = trip(obj, lambda adata: adata[kept].copy()).graphs["some"]
    assert part.cells() == [c for c in some if c in kept]
    np.testing.assert_array_equal(part.toarray(), was.subset(part.cells()).toarray())


def test_a_reduction_over_some_cells(trip):
    """It came back over every cell, with rows of NaN."""
    obj = _standard()
    some = CELLS[30:10:-1]
    obj.reductions["some"] = obj.reductions["pca"].subset(cells=some)
    dr = trip(obj).reductions["some"]
    assert dr.cells() == CELLS[11:31]
    np.testing.assert_array_equal(dr.subset(cells=some).cell_embeddings,
                                  obj.reductions["some"].cell_embeddings)


def test_names_that_differ_in_case_only_and_projected_loadings(trip):
    obj = _standard()
    pca = obj.reductions["pca"]
    pca.set_loadings(np.random.default_rng(1).normal(size=(N_GENES, N_PCS)), projected=True,
                     feature_names=GENES[::-1])
    obj.reductions["PCA"] = pca.subset(dims=[0, 1])
    obj.reductions["pc"] = pca.subset(dims=[2])
    back = trip(obj)
    assert set(back.reductions) == {"pca", "PCA", "pc"}
    for name, was in obj.reductions.items():
        np.testing.assert_array_equal(back.reductions[name].cell_embeddings, was.cell_embeddings)
        np.testing.assert_array_equal(back.reductions[name].feature_loadings,
                                      was.feature_loadings)
        assert back.reductions[name].features() == was.features()
    now = back.reductions["pca"]
    assert now.features(projected=True) == GENES[::-1]
    np.testing.assert_array_equal(now.loadings(True), pca.loadings(True))


def test_the_command_log_comes_back(trip):
    obj = _standard()
    back = trip(obj)
    assert [c.key for c in back.commands] == [c.key for c in obj.commands]
    for now, was in zip(back.commands, obj.commands):
        assert (now.time_stamp, now.call_string) == (was.time_stamp, was.call_string)
    assert back.commands[3].n_pcs == N_PCS


def test_twice_is_the_same_as_once(trip):
    once = trip(_standard())
    twice = trip(once)
    assert list(twice.get_assay().layers) == list(once.get_assay().layers)
    assert twice.get_assay().default_layer == once.get_assay().default_layer
    np.testing.assert_array_equal(twice.reductions["pca"].stdev, once.reductions["pca"].stdev)
    pd.testing.assert_frame_equal(twice.get_assay().meta_data, once.get_assay().meta_data)


def test_strings_with_numbers_in_them_come_back_as_strings(trip):
    """AnnData sorts a string column's levels naturally, S2 before S10."""
    obj = _standard()
    obj.meta_data["sample"] = [f"S{i % 12 + 1}" for i in range(N_CELLS)]
    obj.meta_data["type"] = np.array(["CD14 Mono", "CD4 T", "B"])[np.arange(N_CELLS) % 3]
    back = trip(obj).meta_data
    for name in ("sample", "type"):
        assert not isinstance(back[name].dtype, pd.CategoricalDtype)
        assert list(back[name]) == list(obj.meta_data[name])


def test_counts_equal_to_data_are_both_kept(trip):
    counts = _counts()
    assay = truecell.create_assay5_object(counts=counts, data=counts.copy(),
                                          feature_names=GENES, cell_names=CELLS)
    obj = truecell.Truecell({"RNA": assay}, pd.DataFrame(index=CELLS), "RNA")
    assert list(trip(obj).get_assay().layers) == ["counts", "data"]


def test_the_total_variance_gives_scanpy_its_variance_ratio(trip):
    obj = _standard()
    pca = obj.reductions["pca"]
    total = pca.misc["total.variance"]
    with pytest.warns(UserWarning, match="left out 'scale.data'"):
        ratio = as_anndata(obj).uns["pca"]["variance_ratio"]
    np.testing.assert_allclose(ratio, pca.stdev ** 2 / total)
    assert 0 < ratio.sum() < 1
    back = trip(obj)
    assert back.reductions["pca"].misc == {"total.variance": total} and back.misc == {}


# ---------------------------------------------------------------------------
# X changed since, and what it is then called
# ---------------------------------------------------------------------------

def _change_x(to):
    def change(adata):
        adata.X = to(adata)
        return adata
    return change


@pytest.mark.parametrize("use_v5, was, now", [(True, "counts", "data"), (False, "data", "counts")])
def test_x_that_is_another_layer_now_is_that_layer(trip, use_v5, was, now):
    """``adata.X = adata.layers["data"]`` came back as the counts."""
    obj = _standard(use_v5)
    with pytest.warns(UserWarning, match=f"X was the '{was}' layer .* holds the '{now}' layer now"):
        back = trip(obj, _change_x(lambda a: a.layers[now].copy())).get_assay()
    assert list(back.layers) == [now] and back.default_layer == now
    want = getattr(obj.get_assay(), "layers", None)
    want = want[now] if want is not None else getattr(obj.get_assay(), now)
    np.testing.assert_array_equal(_dense(back.layers[now]), _dense(want))


def _log1p(adata):
    return np.log1p(_dense(adata.X))


def _scaled(adata):
    values = _dense(adata.X)
    return (values - values.mean(axis=0)) / values.std(axis=0)


@pytest.mark.parametrize("cut", [False, True])
@pytest.mark.parametrize("to", [_log1p, _scaled])
@pytest.mark.parametrize("use_v5, was, other", [(True, "counts", "data"), (False, "data", "counts")])
def test_x_with_other_values_has_no_layers_name(trip, use_v5, was, other, to, cut):
    def change(adata):
        if cut:
            adata = adata[CELLS[5:25], GENES[::2]].copy()
        return _change_x(to)(adata)

    with pytest.warns(UserWarning, match=f"X was the '{was}' layer .* not the ones written"):
        back = trip(_standard(use_v5), change).get_assay()
    assert set(back.layers) == {"X", other}


def test_one_changed_gene_is_seen(trip):
    def change(adata):
        adata.X = _dense(adata.X)
        adata.X[:, 3] = 0
        return adata

    with pytest.warns(UserWarning, match="not the ones written"):
        assert "counts" not in trip(_standard(), change).get_assay().layers


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("change", [
    lambda a: a[CELLS[25:5:-1], GENES[::2]].copy(),
    lambda a: a[:, GENES[:3]].copy(),
    _change_x(lambda a: a.X.astype(np.float32)),
    _change_x(lambda a: _dense(a.X)),
])
def test_x_cut_or_stored_another_way_keeps_its_name(trip, use_v5, change):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="X was the")
        back = trip(_standard(use_v5), change).get_assay()
    assert set(back.layers) == {"counts", "data"}


@pytest.mark.parametrize("to", [lambda x: x, lambda x: 10 * x])
def test_x_with_no_entry_left_to_check_has_no_layers_name(trip, monkeypatch, to):
    """Whole numbers passed for the counts, whatever had been done to them."""
    monkeypatch.setattr("truecell.compat.anndata._X_SAMPLE", 5)

    def change(adata):
        looked_at = set(adata.uns["truecell"]["x_check"]["features"])
        adata = adata[:, [g for g in GENES if g not in looked_at][:3]].copy()
        return _change_x(lambda a: to(a.X))(adata)

    with pytest.warns(UserWarning, match="X was the 'counts' layer .* does not show"):
        back = trip(_standard(), change).get_assay()
    assert set(back.layers) == {"X", "data"}


def test_x_kept_as_a_layer_before_it_changed(trip):
    """What the warning advises."""
    def change(adata):
        adata.layers["counts"] = adata.X.copy()
        return _change_x(lambda a: a.layers["data"].copy())(adata)

    obj = _standard()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="X was the")
        back = trip(obj, change).get_assay()
    for name in ("counts", "data"):
        np.testing.assert_array_equal(_dense(back.layers[name]), _dense(obj.get_assay().layers[name]))


# ---------------------------------------------------------------------------
# An assay's misc: the SCT models
# ---------------------------------------------------------------------------

def _sct(prefix, depth, seed):
    """An SCTransformed object with two groups of cells, at one sequencing depth."""
    rng = np.random.default_rng(seed)
    genes, cells = 80, 90
    mean = rng.gamma(2.0, 1.0, size=(genes, 1)) * depth * rng.uniform(0.7, 1.3, size=(1, cells))
    mean[:15, cells // 2:] *= 3
    obj = truecell.create_truecell_object(
        sp.csc_matrix(rng.poisson(mean).astype(float)),
        feature_names=[f"g{i}" for i in range(genes)],
        cell_names=[f"{prefix}{i}" for i in range(cells)])
    obj.meta_data["group"] = ["a"] * (cells // 2) + ["b"] * (cells // 2)
    truecell.sctransform(obj, verbose=False)
    return obj


def _same_models(now, was):
    assert list(now) == list(was)
    for name, model in was.items():
        assert list(now[name]) == list(model)
        for field in ("feature_attributes", "cell_attributes"):
            pd.testing.assert_frame_equal(now[name][field], model[field],
                                          check_index_type=False, check_column_type=False)
        for field in ("median_umi", "clip_range", "min_variance"):
            assert now[name][field] == model[field]
        assert now[name]["umi_assay"] == model["umi_assay"] == "RNA"


def _markers(obj):
    truecell.prep_sct_find_markers(obj, verbose=False)
    obj.idents = pd.Categorical(obj.meta_data["group"])
    return truecell.find_markers(obj, "a", "b", assay="SCT")


@pytest.fixture(scope="module")
def sct_objects():
    return _sct("x", 1.0, 1), _sct("y", 4.0, 2)


def test_sct_models_come_back(trip, sct_objects):
    """They were lost without a word, and prep_sct_find_markers then skipped the
    re-correction of a merge, which changed its markers."""
    merged = sct_objects[0].merge([sct_objects[1]])
    was = merged.assays["SCT"].misc["SCTModel.list"]
    assert len(was) == 2
    back = trip(merged)
    _same_models(back.assays["SCT"].misc["SCTModel.list"], was)
    assert back.assays["SCT"].assay_orig == "RNA"

    with pytest.raises(KeyError, match="'RNA' holds the raw counts"):
        truecell.prep_sct_find_markers(back, verbose=False)
    back.assays["RNA"] = merged.assays["RNA"]          # an AnnData holds one assay
    before = _dense(back.assays["SCT"].layers["counts"])
    now, want = _markers(back), _markers(merged)
    assert (_dense(back.assays["SCT"].layers["counts"]) != before).any()
    pd.testing.assert_frame_equal(now, want, check_index_type=False)


def test_reloaded_sct_objects_merge_and_are_known_as_sct(trip, sct_objects):
    x, y = sct_objects
    want = x.merge([y]).assays["SCT"].misc["SCTModel.list"]
    now = trip(x).merge([trip(y)])
    _same_models(now.assays["SCT"].misc["SCTModel.list"], want)
    # Two SCT assays switch to normalization_method="SCT", which needs the query's raw
    # counts. The AnnData holds the SCT assay alone.
    with (pytest.warns(UserWarning, match="both SCTransform assays"),
          pytest.raises(ValueError, match="made from 'RNA', which the query no longer has")):
        truecell.find_transfer_anchors(trip(x), trip(y))


def test_cells_taken_out_leave_their_sct_model(trip, sct_objects):
    merged = sct_objects[0].merge([sct_objects[1]])
    kept = merged.cell_names()[80:90]                   # the first object's only
    models = trip(merged, lambda a: a[kept].copy()).assays["SCT"].misc["SCTModel.list"]
    assert list(models) == ["model1"]
    assert list(models["model1"]["cell_attributes"].index) == kept
    renamed = trip(merged, lambda a: a[kept].copy())
    assert renamed.assays["SCT"].misc.keys() == {"SCTModel.list"}


def _entry(held, name):
    """Where `to_plain` put one entry of a dict."""
    return held["values"], str([str(k) for k in np.atleast_1d(held["keys"])].index(name))


def _spoil_model(field, to):
    """Puts ``to(old)`` in place of one field of the merge's second model; drops it if None."""
    def change(adata):
        values, at = _entry(adata.uns["truecell"]["assay_misc"], "SCTModel.list")
        model = values[at]["values"][_entry(values[at], "model1.1")[1]]
        inside, at = _entry(model, field)
        new = to(inside[at])
        if new is not None:
            inside[at] = new
            return adata
        kept = [k for k in model["keys"] if k != field]
        model["values"] = {str(i): inside[_entry(model, k)[1]] for i, k in enumerate(kept)}
        model["keys"] = np.array(kept, dtype=object)
        return adata
    return change


def _twice(table):
    return table.set_axis([table.index[1], *table.index[1:]])


@pytest.mark.parametrize("field, to, why", [
    ("median_umi", lambda m: None, "it has no median_umi"),
    ("feature_attributes", lambda t: None, "it has no feature_attributes"),
    ("feature_attributes", lambda t: t.drop(columns="theta"), "has no column theta"),
    ("cell_attributes", lambda t: t.drop(columns="umi"), "has no column umi"),
    ("feature_attributes", lambda t: t.assign(theta="a"), "theta of its .* not hold numbers"),
    ("feature_attributes", lambda t: t.assign(theta=np.nan), "no gene .* has a fit"),
    ("cell_attributes", lambda t: t.assign(umi=np.nan), "a cell without a depth"),
    ("cell_attributes", lambda t: t.iloc[:50], "has 50 rows and had 90"),
    ("feature_attributes", _twice, "names a row twice"),
    ("feature_attributes", lambda t: t.set_axis([f"n{i}" for i in range(len(t))]), "80 of the 80 names"),
    ("cell_attributes", lambda t: t.set_axis([f"n{i}" for i in range(len(t))]), "90 of the 90 names"),
    ("cell_attributes", lambda t: np.arange(3), "is not a table"),
    ("median_umi", lambda m: "many", "median_umi is 'many'"),
    ("umi_assay", lambda m: 3, "umi_assay is 3"),
    ("min_variance", lambda m: "low", "min_variance does not hold numbers"),
    ("clip_range", lambda m: np.array([2.0, -2.0]), "clip_range is"),
])
def test_an_sct_model_that_is_not_whole_is_dropped_by_name(trip, sct_objects, field, to, why):
    """With one of two models gone, the re-correction said "only one model" and stopped."""
    merged = sct_objects[0].merge([sct_objects[1]])
    with pytest.warns(UserWarning, match=f"dropped SCT model 'model1.1': .*{why}"):
        back = trip(merged, _spoil_model(field, to))
    assert list(back.assays["SCT"].misc["SCTModel.list"]) == ["model1"]
    back.assays["RNA"] = merged.assays["RNA"]
    for obj in (back, back.subset(cells=back.cell_names()[:120])):
        with pytest.raises(KeyError, match="'model1.1'"):
            truecell.prep_sct_find_markers(obj, verbose=False)
        obj.idents = pd.Categorical(obj.meta_data["group"])
        with pytest.raises(ValueError, match="lost 'model1.1'"):
            truecell.find_markers(obj, "a", "b", assay="SCT")

    # The cells of the model that is whole need no other.
    whole = back.cell_names()[:90]
    tables = []
    for obj in (back, merged):
        obj = obj.subset(cells=whole)
        obj.idents = pd.Categorical(obj.meta_data["group"])
        truecell.prep_sct_find_markers(obj, verbose=False)
        tables.append(truecell.find_markers(obj, "a", "b", assay="SCT"))
    pd.testing.assert_frame_equal(*tables, check_index_type=False)


@pytest.mark.parametrize("kept, gone", [
    (slice(0, None, 2), ["model1", "model1.1"]),        # some cells of each model
    (slice(100, 150), ["model1", "model1.1"]),          # of the second only
])
def test_cells_renamed_after_others_were_taken_out(trip, sct_objects, kept, gone):
    """The names no model knew passed for the cells taken out, and both models went
    without a word."""
    merged = sct_objects[0].merge([sct_objects[1]])

    def change(adata):
        adata = adata[merged.cell_names()[kept]].copy()
        adata.obs_names = [f"new{i}" for i in range(adata.n_obs)]
        return adata

    with pytest.warns(UserWarning, match="cells are in no model, so they have been renamed"):
        back = trip(merged, change)
    assert list(back.assays["SCT"].misc) == ["SCTModel.dropped"]
    assert list(back.assays["SCT"].misc["SCTModel.dropped"]) == gone
    back.assays["RNA"] = merged.subset(cells=merged.cell_names()[kept]).rename_cells(
        back.cell_names()).assays["RNA"]
    with pytest.raises(KeyError, match="'model1.1'"):
        truecell.prep_sct_find_markers(back, verbose=False)
    back.idents = pd.Categorical(back.meta_data["group"])
    with pytest.raises(ValueError, match="lost 'model1', 'model1.1'"):
        truecell.find_markers(back, "a", "b", assay="SCT")


def test_genes_renamed_after_others_were_taken_out(trip, sct_objects):
    merged = sct_objects[0].merge([sct_objects[1]])
    models = merged.assays["SCT"].misc["SCTModel.list"]
    for model, rows in zip(models.values(), (slice(0, 45), slice(35, 80))):
        model["feature_attributes"] = model["feature_attributes"].iloc[rows]

    def change(adata):
        adata = adata[:, ::3].copy()
        adata.var_names = [f"new{i}" for i in range(adata.n_vars)]
        return adata

    with pytest.warns(UserWarning, match="genes are in no model, so they have been renamed"):
        back = trip(merged, change)
    assert list(back.assays["SCT"].misc["SCTModel.dropped"]) == ["model1", "model1.1"]


def test_a_model_gone_and_the_cells_renamed(trip, sct_objects):
    merged = sct_objects[0].merge([sct_objects[1]])

    def change(adata):
        adata = _spoil_model("median_umi", lambda m: None)(adata)[::4].copy()
        adata.obs_names = [f"new{i}" for i in range(adata.n_obs)]
        return adata

    with pytest.warns(UserWarning, match="'model1': none of its cells are in the AnnData"):
        back = trip(merged, change)
    assert set(back.assays["SCT"].misc["SCTModel.dropped"]) == {"model1", "model1.1"}


def _no_models(adata):
    adata.uns["truecell"]["assay_misc"] = np.arange(3)
    return adata


def _another_list(adata):
    values, at = _entry(adata.uns["truecell"]["assay_misc"], "SCTModel.list")
    values[at] = np.arange(3)
    return adata


@pytest.mark.parametrize("change", [_no_models, _another_list])
def test_an_sct_assay_without_any_of_its_models_is_still_one(trip, sct_objects, change):
    x, y = sct_objects
    with pytest.warns(UserWarning, match="dropped SCT model 'model1': it is not in the file"):
        back = trip(x, change)
    assert "SCTModel.list" not in back.assays["SCT"].misc
    with pytest.raises(ValueError, match="is an SCTransform assay"):
        truecell.find_transfer_anchors(back, trip(y))
    for merged in (back.merge([trip(y)]), trip(y).merge([back]), trip(back)):
        with pytest.raises(KeyError, match="'model1': it is not in the file"):
            truecell.prep_sct_find_markers(merged, verbose=False)


def test_genes_taken_out_leave_the_sct_models(trip, sct_objects):
    merged = sct_objects[0].merge([sct_objects[1]])
    want = merged.assays["SCT"].misc["SCTModel.list"]
    genes = merged.assays["SCT"].features()[::2]
    _same_models(trip(merged, lambda a: a[:, genes].copy()).assays["SCT"].misc["SCTModel.list"], want)
    cut = merged.subset(features=genes)
    _same_models(trip(cut).assays["SCT"].misc["SCTModel.list"],
                 cut.assays["SCT"].misc["SCTModel.list"])


def test_an_assay_s_plain_misc_comes_back_and_the_rest_is_named(trip):
    obj = _standard()
    kept = {"z/first": [1, "two", None, 2.5], "a": {"nested": (True, np.arange(3))}, "empty": {},
            "table": pd.DataFrame({"n": [1, 2], "s": ["u", "v"]}, index=["r1", "r2"])}
    obj.get_assay().misc = {**kept, "model": object(), "deep": {"f": len, "x": 1}}
    with pytest.warns(UserWarning, match="left out misc/model, misc/deep/f of assay 'RNA'"):
        back = trip(obj).get_assay().misc
    assert list(back) == [*kept, "deep"] and back["deep"] == {"x": 1}
    assert back["z/first"] == kept["z/first"] and back["empty"] == {}
    assert back["a"]["nested"][0] is True
    np.testing.assert_array_equal(back["a"]["nested"][1], np.arange(3))
    pd.testing.assert_frame_equal(back["table"], kept["table"], check_index_type=False,
                                  check_column_type=False)


# ---------------------------------------------------------------------------
# A record this version cannot read whole
# ---------------------------------------------------------------------------

def test_a_command_that_cannot_be_read_is_left_out(trip):
    obj = _standard()

    def spoil(adata):
        log = [json.loads(text) for text in adata.uns["truecell"]["commands"]]
        log[0]["added_later"] = 1
        del log[1]["time_stamp"]
        texts = [json.dumps(entry) for entry in log]
        texts[2] = "not JSON"
        adata.uns["truecell"]["commands"] = np.array([*texts, "[1]"], dtype=object)
        return adata

    with pytest.warns(UserWarning, match=f"left out 3 of the command log's {len(obj.commands) + 1}"):
        back = trip(obj, spoil)
    keys = [c.key for c in obj.commands]
    assert [c.key for c in back.commands] == [keys[0], *keys[3:]]


def test_a_command_nested_too_deep_is_left_out(trip):
    def spoil(adata):
        log = list(adata.uns["truecell"]["commands"])
        log[0] = '{"name": ' + "[" * 200_000 + "]" * 200_000 + "}"
        adata.uns["truecell"]["commands"] = np.array(log, dtype=object)
        return adata

    obj = _standard()
    with pytest.warns(UserWarning, match="left out 1 of the command log's"):
        back = trip(obj, spoil)
    assert [c.key for c in back.commands] == [c.key for c in obj.commands][1:]


def test_one_bad_entry_of_the_misc_leaves_the_others(trip):
    def spoil(adata):
        values, at = _entry(adata.uns["truecell"]["assay_misc"], "bad")
        values[at] = {"type": "dict", "values": {"0": 1}}
        return adata

    obj = _standard()
    obj.get_assay().misc = {"bad": {"x": 1}, "good": 2}
    with pytest.warns(UserWarning, match="left out 'bad' of"):
        assert trip(obj, spoil).get_assay().misc == {"good": 2}


def test_entries_of_another_kind_are_left_out(trip):
    def spoil(adata):
        record = adata.uns["truecell"]
        record["reductions"]["X_umap"] = "text"
        record["reductions"]["X_pca"].update(key=np.array(["PC_", "x"], dtype=object),
                                             stdev=np.array(["a"] * N_PCS, dtype=object))
        record["reductions"]["X_pca"]["global"] = np.array([True, False])
        record["graphs"] = np.arange(3)
        record["assay_misc"] = {"type": "dict", "values": {"0": 1}}
        adata.obsm["X_umap"] = adata.obsm["X_pca"][:, :2]
        return adata

    with pytest.warns(UserWarning) as seen:
        back = trip(_standard(), spoil)
    said = " ".join(str(w.message) for w in seen)
    for part in ("'X_umap' of", "'key' (ndarray)", "'global' (ndarray)", '["graphs"]', "assay_misc"):
        assert part in said, part
    assert back.reductions["pca"].key == "PC_" and not back.reductions["pca"].is_global()
    assert back.reductions["pca"].stdev.shape == (N_PCS,)     # from Scanpy's variance
    assert back.reductions["umap"].key == "umap_"
    assert set(back.graphs) == {"RNA_nn", "RNA_snn"}


# ---------------------------------------------------------------------------
# What AnnData cannot hold is named, not lost quietly
# ---------------------------------------------------------------------------

def test_split_layers_are_joined_with_a_warning():
    obj = _standard()
    whole = obj.get_assay().layers["counts"]
    obj.assays["RNA"] = obj.get_assay().split_layers(["x", "y"] * (N_CELLS // 2))
    with pytest.warns(UserWarning, match=r"joined the split layers \['counts.x'"):
        adata = as_anndata(obj)
    np.testing.assert_array_equal(_dense(adata.X).T, _dense(whole))
    assert "data" in adata.layers


def test_loadings_on_another_assay_s_features_are_named():
    obj = _standard()
    obj.reductions["apca"] = DimReduc(
        np.zeros((N_CELLS, 2)) + 1, CELLS, feature_loadings=np.ones((3, 2)),
        feature_names=["p1", "p2", "p3"], assay_used="ADT", stdev=np.array([2.0, 1.0]),
        key="apca_")
    with pytest.warns(UserWarning, match="left out the loadings of 'apca'"):
        adata = as_anndata(obj)
    dr = from_anndata(adata).reductions["apca"]
    assert dr.features() == [] and dr.assay_used == "ADT" and list(dr.stdev) == [2.0, 1.0]


def test_an_assay_some_cells_have_says_how_to_convert_it():
    obj = _standard()
    obj.assays["ADT"] = truecell.create_assay5_object(
        counts=np.ones((3, 10)), feature_names=["p1", "p2", "p3"], cell_names=CELLS[:10])
    with pytest.raises(ValueError, match="10 of the object's 40 cells.*subset"):
        as_anndata(obj, assay="ADT")


def test_pickle_keeps_the_whole_object():
    """What the page on saving an object recommends."""
    obj = _standard()
    back = pickle.loads(pickle.dumps(obj))
    np.testing.assert_array_equal(_dense(back.get_assay().layers["scale.data"]),
                                  _dense(obj.get_assay().layers["scale.data"]))
    assert [c.key for c in back.commands] == [c.key for c in obj.commands]
    np.testing.assert_array_equal(back.graphs["RNA_snn"].toarray(),
                                  obj.graphs["RNA_snn"].toarray())


# ---------------------------------------------------------------------------
# AnnData changed in between
# ---------------------------------------------------------------------------

def test_a_subset_of_the_genes_and_cells(trip):
    obj = _standard()
    genes, cells = GENES[::2], CELLS[5:25]
    back = trip(obj, lambda adata: adata[cells, genes].copy())
    pca = obj.reductions["pca"]
    kept = [g for g in pca.features() if g in genes]
    now = back.reductions["pca"]
    assert now.features() == kept and now.cells() == cells
    np.testing.assert_array_equal(
        now.feature_loadings, pca.feature_loadings[[pca.features().index(g) for g in kept]])
    assert back.get_assay().variable_features == [
        g for g in obj.get_assay().variable_features if g in genes]


def test_a_pca_scanpy_ran_since_wins(trip):
    """The record in ``uns["truecell"]`` describes the PCA `as_anndata` wrote."""
    new = np.zeros((N_GENES, N_PCS))
    new[:7] = 1.5

    def rerun(adata):
        adata.varm["PCs"] = new
        adata.uns["pca"] = {"params": {"zero_center": True}, "variance": np.full(N_PCS, 9.0)}
        adata.var["highly_variable"] = [g in GENES[:7] for g in adata.var_names]
        return adata

    back = trip(_standard(), rerun)
    pca = back.reductions["pca"]
    np.testing.assert_allclose(pca.stdev, 3.0)
    assert pca.features() == GENES[:7] and (pca.feature_loadings == 1.5).all()
    assert back.get_assay().variable_features == GENES[:7]


# ---------------------------------------------------------------------------
# Files from elsewhere
# ---------------------------------------------------------------------------

def _scanpy_file(key_added=None, mask=True):
    """The layout Scanpy leaves after counts -> layers, normalise, HVG, PCA, neighbours."""
    rng = np.random.default_rng(3)
    counts = sp.csr_matrix(_counts().T)
    chosen = np.zeros(N_GENES, dtype=bool)
    chosen[[4, 8, 15, 16, 23, 42]] = True
    rank = np.full(N_GENES, np.nan, dtype=np.float32)
    rank[[42, 4, 23, 8, 16, 15]] = np.arange(6)
    loadings = np.zeros((N_GENES, 3))
    loadings[chosen] = rng.normal(size=(6, 3))
    loadings[16] = 0                               # used, but constant
    params = {"zero_center": True, "use_highly_variable": mask}
    if mask:
        params["mask_var"] = "highly_variable"
    obsm_key, varm_key, uns_key = (("X_pca", "PCs", "pca") if key_added is None
                                   else (key_added,) * 3)
    logged = counts.copy()
    logged.data = np.log1p(logged.data)
    graph = sp.random(N_CELLS, N_CELLS, 0.1, format="csr", random_state=0)
    return anndata.AnnData(
        X=logged,
        obs=pd.DataFrame({"leiden": pd.Categorical(np.where(np.arange(N_CELLS) % 2, "1", "0"))},
                         index=CELLS),
        var=pd.DataFrame({"highly_variable": chosen, "highly_variable_rank": rank}, index=GENES),
        layers={"counts": counts},
        obsm={obsm_key: rng.normal(size=(N_CELLS, 3)).astype(np.float32),
              "X_umap": rng.normal(size=(N_CELLS, 2)).astype(np.float32)},
        varm={varm_key: loadings},
        obsp={"connectivities": graph, "distances": graph},
        uns={"log1p": {}, "hvg": {"flavor": "seurat_v3"},
             uns_key: {"params": params, "variance": np.array([9.0, 4.0, 1.0]),
                       "variance_ratio": np.array([9, 4, 1]) * 0.8 / 14}},
    )


@pytest.mark.parametrize("key_added", [None, "X_mine"])
def test_a_scanpy_file(tmp_path, key_added):
    adata = _scanpy_file(key_added)
    adata.write_h5ad(tmp_path / "scanpy.h5ad")
    adata = anndata.read_h5ad(tmp_path / "scanpy.h5ad")
    obj = from_anndata(adata)
    pca = obj.reductions["pca" if key_added is None else "mine"]
    np.testing.assert_allclose(pca.stdev, [3, 2, 1])
    assert pca.features() == ["g4", "g8", "g15", "g16", "g23", "g42"]   # g16 is in the mask
    np.testing.assert_array_equal(pca.feature_loadings,
                                  adata[:, pca.features()].varm["PCs" if key_added is None
                                                                else key_added])
    assert pca.key == ("PC_" if key_added is None else "mine_")
    assert obj.reductions["umap"].key == "umap_"
    assert obj.get_assay().variable_features == ["g42", "g4", "g23", "g8", "g16", "g15"]
    # Scanpy's raw counts are the counts, and the normalised X is not lost.
    np.testing.assert_array_equal(_dense(obj.get_assay().layers["counts"]), _counts().toarray())
    np.testing.assert_allclose(_dense(obj.get_assay().layers["data"]),
                               np.log1p(_counts().toarray()))
    assert obj.active_assay == "RNA" and set(obj.graphs) == {"connectivities", "distances"}
    assert obj.fetch_data([pca.key + "1"]).shape == (N_CELLS, 1)


def test_a_scanpy_file_with_no_mask_keeps_the_genes_with_loadings():
    pca = from_anndata(_scanpy_file(mask=False)).reductions["pca"]
    assert pca.features() == ["g4", "g8", "g15", "g23", "g42"]


def test_scanpys_own_figures_go_back_with_the_same_pca_only():
    obj = from_anndata(_scanpy_file())
    assert set(as_anndata(obj).uns["pca"]) == {"params", "variance", "variance_ratio"}
    old = obj.reductions["pca"]
    np.testing.assert_allclose(as_anndata(obj).uns["pca"]["variance_ratio"],
                               np.array([9, 4, 1]) * 0.8 / 14)
    obj.reductions["pca"] = DimReduc(old.cell_embeddings, CELLS, stdev=np.array([5.0, 4.0, 3.0]))
    assert set(as_anndata(obj).uns["pca"]) == {"variance"}


def test_jack_straw_looks_at_a_pca_scanpy_ran(trip):
    """Scanpy's PCA is usually one of data that were not scaled. Pure noise then had
    p = 1e-8, and its record of the variance passed for `run_pca`'s."""
    adata = _scanpy_file()
    data = adata.X.toarray()
    u, d, vt = np.linalg.svd(data - data.mean(axis=0), full_matrices=False)
    adata.obsm["X_pca"], adata.varm["PCs"] = u[:, :3] * d[:3], vt[:3].T
    adata.uns["pca"] = {"variance": d[:3] ** 2 / (N_CELLS - 1),
                        "variance_ratio": d[:3] ** 2 / (d ** 2).sum()}
    obj = from_anndata(adata)
    scale_data(obj, features=obj.feature_names())
    for read in (obj, trip(obj)):
        with pytest.raises(ValueError, match="'pca' is not a PCA of layer 'scale.data'"):
            jack_straw(read, dims=3, num_replicate=2)
    run_pca(obj, n_pcs=3, features=obj.feature_names())
    jack_straw(trip(obj), dims=3, num_replicate=2)


def test_missing_counts_in_a_file_are_announced():
    adata = _scanpy_file()
    adata.layers["counts"] = adata.layers["counts"].astype(float) if "counts" in adata.layers else (
        adata.X.copy())
    adata.layers["counts"].data[:2] = np.nan
    with pytest.warns(UserWarning, match="counts has 2 missing or infinite values"):
        from_anndata(adata)


def test_x_alone_is_still_the_counts():
    adata = anndata.AnnData(X=_counts().T.tocsr(), obs=pd.DataFrame(index=CELLS),
                            var=pd.DataFrame(index=GENES))
    assert list(from_anndata(adata).get_assay().layers) == ["counts"]
    adata.layers["counts"] = adata.X.copy()        # Scanpy's first step, before normalising
    assert list(from_anndata(adata).get_assay().layers) == ["counts"]


@pytest.mark.parametrize("every_gene", [True, False])
def test_a_file_truecell_2_2_wrote(tmp_path, every_gene):
    """``varm["PCAs"]``, only from a PCA on every gene, and no SDs, ranks or record."""
    rng = np.random.default_rng(5)
    loadings = rng.normal(size=(N_GENES, N_PCS))
    loadings[3] = 0                                # a constant gene
    names = np.where(np.arange(N_CELLS) % 2, "B", "T")
    adata = anndata.AnnData(
        X=_counts().T.tocsr(),
        obs=pd.DataFrame({"orig.ident": pd.Categorical(["study"] * N_CELLS),
                          "ident": pd.Categorical(names, categories=["T", "B"])}, index=CELLS),
        var=pd.DataFrame({"highly_variable": [i < 9 for i in range(N_GENES)]}, index=GENES),
        layers={"data": _counts().T.tocsr() * 0.5},
        obsm={"X_pca": rng.normal(size=(N_CELLS, N_PCS))},
        varm={"PCAs": loadings} if every_gene else {},
        obsp={"RNA_snn": sp.identity(N_CELLS, format="csr")},
        uns={"project_name": "study", "active_assay": "RNA"},
    )
    adata.write_h5ad(tmp_path / "old.h5ad")
    obj = from_anndata(anndata.read_h5ad(tmp_path / "old.h5ad"))
    pca = obj.reductions["pca"]
    assert pca.features() == (GENES if every_gene else [])
    if every_gene:
        np.testing.assert_array_equal(pca.feature_loadings, loadings)
    assert pca.stdev.size == 0 and pca.key == "PC_"
    assert list(obj.get_assay().layers) == ["counts", "data"]
    assert obj.get_assay().variable_features == GENES[:9]
    assert list(obj.idents.categories) == ["T", "B"] and obj.project_name == "study"
    assert obj.misc == {}


def _arrays(x, seen):
    """Every array under ``x``, whatever holds it."""
    if id(x) in seen or isinstance(x, (str, bytes, type)):
        return
    seen[id(x)] = x
    if isinstance(x, np.ndarray):
        yield x
    elif isinstance(x, pd.DataFrame):
        for i in range(x.shape[1]):
            yield from _arrays(np.asarray(x.iloc[:, i].array), seen)
    elif isinstance(x, (dict, list, tuple)):
        for value in (x.values() if isinstance(x, dict) else x):
            yield from _arrays(value, seen)
    else:
        slots = [s for c in type(x).__mro__ for s in getattr(c, "__slots__", ()) if s != "__weakref__"]
        for value in [*getattr(x, "__dict__", {}).values(), *(getattr(x, s, None) for s in slots)]:
            yield from _arrays(value, seen)


@pytest.mark.parametrize("use_v5", [True, False])
@pytest.mark.parametrize("make", [lambda x: x, lambda x: x.toarray(), sp.csr_matrix])
def test_the_two_share_no_array(use_v5, make):
    """`sc.pp.normalize_total(adata)` writes into X, and changed the object's counts."""
    obj = _standard(use_v5)
    counts = make(obj.assays["RNA"].layer_data("counts"))
    (obj.assays["RNA"].set_layer_data if use_v5 else obj.assays["RNA"].set_assay_data)("counts", counts)
    obj.misc["table"] = {"a": np.arange(5.0)}
    adata = as_anndata(obj)
    parts = [adata.X, dict(adata.layers), dict(adata.obsm), dict(adata.varm), dict(adata.obsp),
             dict(adata.uns), adata.obs, adata.var]
    back = from_anndata(adata)
    for other in (obj, back):
        ours, theirs = list(_arrays(other, {})), list(_arrays(parts, {}))
        assert len(ours) > 10 and len(theirs) > 10
        assert not [(a.shape, b.shape) for a in ours for b in theirs
                    if a.dtype != object and np.shares_memory(a, b, max_work=1)]
    adata.X[:] = 0
    np.testing.assert_array_equal(_dense(obj.assays["RNA"].layer_data("counts")), _counts().toarray())
    np.testing.assert_array_equal(_dense(back.assays["RNA"].layer_data("counts")), _counts().toarray())


def test_a_column_called_ident_is_kept(trip):
    """The identities overwrote it without a word."""
    obj = _standard()
    obj.meta_data["ident"] = [f"mine{i % 3}" for i in range(N_CELLS)]
    with pytest.warns(UserWarning, match=r"so the column goes to obs\['ident_meta_data'\]"):
        back = trip(obj)
    assert list(back.meta_data["ident_meta_data"]) == list(obj.meta_data["ident"])
    assert list(back.idents) == list(obj.idents)
    obj.meta_data["ident"] = list(obj.idents)               # the same values: nothing is lost
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="meta_data has a column called 'ident'")
        assert "ident_meta_data" not in as_anndata(obj).obs


@pytest.mark.parametrize("dtype", ["string", "Int64", object])
def test_a_column_called_ident_with_missing_values(dtype):
    obj = _standard()
    values = pd.array([1, None, 2] * (N_CELLS // 3) + [1] * (N_CELLS % 3), dtype="Int64")
    obj.meta_data["ident"] = values if dtype == "Int64" else pd.Series(values).astype("string").astype(dtype).array
    with pytest.warns(UserWarning, match=r"so the column goes to obs\['ident_meta_data'\]"):
        obs = as_anndata(obj).obs
    assert obs["ident_meta_data"].isna().sum() == N_CELLS // 3
    obj.idents = [None if pd.isna(v) else str(v) for v in values]      # the same: nothing is lost
    assert "ident_meta_data" not in as_anndata(obj).obs


def test_raw_is_named_as_not_read():
    """Scanpy's pbmc3k has the scaled values of 1,838 genes in X, and the rest in raw."""
    full = anndata.AnnData(_counts().T.tocsr(), obs=pd.DataFrame(index=CELLS),
                           var=pd.DataFrame(index=GENES))
    adata = full[:, :10].copy()
    adata.raw = full
    with pytest.warns(UserWarning, match=r"does not read adata.raw \(40 cells x 60 features\)"):
        assert len(from_anndata(adata).feature_names()) == 10
    whole = from_anndata(adata.raw.to_adata())              # what the warning says to do
    np.testing.assert_array_equal(_dense(whole.assays["RNA"].layer_data("counts")), _counts().toarray())
