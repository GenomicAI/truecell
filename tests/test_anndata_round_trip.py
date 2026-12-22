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
                       "variance_ratio": np.array([0.5, 0.2, 0.1])}},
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
    obj.reductions["pca"].stdev = np.array([5.0, 4.0, 3.0])
    assert set(as_anndata(obj).uns["pca"]) == {"variance"}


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
