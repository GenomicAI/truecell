"""Nothing run on diet_truecell's copy changes its input, and the reverse (#257).

R's DietSeurat gives an independent object (copy on modify). Here the matrices stay
shared, to save memory, and everything that holds them is the copy's own.
"""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from test_layer_order_readers import N_CELLS
from test_layer_order_readers import _object as _screen
from test_rename_cells_ways import _full, _shared

import truecell as tc
from truecell import generics
from truecell.lazy import open_lazy_matrix, write_lazy_matrix


def _state(x):
    """Everything an object holds, at any depth, in a form that compares."""
    if isinstance(x, np.ndarray):
        return x.shape, x.astype(str).tolist() if x.dtype == object else x.tobytes()
    if sp.issparse(x):
        return x.shape, x.tocoo().row.tobytes(), x.tocoo().data.tobytes()
    if isinstance(x, (pd.DataFrame, pd.Series)):
        return x.to_csv()
    if isinstance(x, pd.Categorical):
        return list(x), list(x.categories)
    if isinstance(x, dict):
        return [(k, _state(v)) for k, v in x.items()]
    if isinstance(x, (list, tuple)):
        return [_state(v) for v in x]
    if type(x).__module__.startswith("truecell"):
        names = [s for c in type(x).__mro__ for s in vars(c).get("__slots__", ())]
        return [(n, _state(getattr(x, n, None))) for n in [*names, *getattr(x, "__dict__", {})]]
    return repr(x)


def _diet(obj):
    return tc.diet_truecell(obj, dimreducs=list(obj.reductions), graphs=list(obj.graphs))


def _set_everywhere(function, *args, **kwargs):
    def run(o):
        for part in (*o.reductions.values(), *o.graphs.values(), *o.images.values(),
                     *o.assays.values()):
            try:
                function(part, *args, **kwargs)
            except NotImplementedError:
                pass
    return run


def _nested(o):
    o.misc["hto_demux"]["HTO"]["cutoffs"]["H1"] = -1
    o.assays["RNA"].misc.setdefault("a", {})["b"] = 1
    o.commands[0].params["mine"] = 1
    o.tools["run"]["mine"] = 1


def _tables(o):
    o.images["fov"].boundaries["centroids"]._coords["mine"] = 1
    o.images["fov"].boundaries["more"] = o.images["fov"].boundaries["centroids"]
    o._active_ident[0] = o._active_ident[1]


CHANGES = {
    "jack_straw": lambda o: tc.jack_straw(o, dims=2, num_replicate=2),
    "score_jackstraw": lambda o: tc.score_jackstraw(o, dims=2),
    "set_misc": _set_everywhere(generics.set_misc, 1, slot="mine"),
    "set_key": _set_everywhere(generics.set_key, "mine_"),
    "set_default_assay": _set_everywhere(generics.set_default_assay, "HTO"),
    "set_loadings": lambda o: generics.set_loadings(
        o.reductions["pca"], np.ones_like(o.reductions["pca"].feature_loadings),
        projected=False),
    "hto_demux": lambda o: tc.hto_demux(o, assay="HTO", positive_quantile=0.5),
    "multiseq_demux": lambda o: tc.multiseq_demux(o, assay="HTO", quantile=0.3),
    "calc_perturb_sig": lambda o: tc.calc_perturb_sig(o, labels="guide", num_neighbors=9, ndims=4),
    "run_mixscape": lambda o: tc.run_mixscape(o, labels="guide", min_de_genes=500),
    "nested values": _nested,
    "tables": _tables,
}


@pytest.fixture(scope="module")
def screen():
    obj = _screen()
    tc.run_pca(obj, n_pcs=8)
    tc.find_neighbors(obj, dims=range(5))
    tc.jack_straw(obj, dims=3, num_replicate=2)
    tc.hto_demux(obj, assay="HTO")
    tc.multiseq_demux(obj, assay="HTO", quantile=0.7)
    tc.calc_perturb_sig(obj, labels="guide", num_neighbors=5, ndims=8)
    tc.scale_data(obj, assay="PRTB", features=obj.assays["RNA"].features(), do_scale=False)
    tc.run_mixscape(obj, labels="guide", min_de_genes=2, logfc_threshold=0.1, pval_cutoff=1.1)
    obj.misc["hto_demux"]["HTO"].setdefault("cutoffs", {})
    obj.tools["run"] = {"result": 1}
    assert obj.commands
    return obj


@pytest.mark.parametrize("change", CHANGES)
def test_a_change_to_one_leaves_the_other(screen, change):
    kept, changed = _diet(screen), _diet(screen)
    before = _state(kept)
    assert _state(screen) == before == _state(changed)
    CHANGES[change](changed)
    assert _state(changed) != before
    assert _state(screen) == before


@pytest.mark.parametrize("use_v5", [True, False])
def test_only_matrices_are_shared(use_v5):
    obj = _full(use_v5)
    slim = _diet(obj)
    paths = _shared(obj, slim)
    assert any("layers" in p or p.endswith(".counts") for p in paths)
    matrices = ("counts", "data", "scale_data", "_matrix", "nn_idx", "nn_dist", "image", "stdev",
                "cell_embeddings", "feature_loadings", "feature_loadings_projected", "score",
                "empirical_p_values", "fake_reduction_scores", "['scale.data']", "['counts']",
                "['data']", "['result'][0]")
    assert [p for p in paths if not p.endswith(matrices)] == []
    for name, layer in getattr(obj.assays["RNA"], "layers", {}).items():
        assert slim.assays["RNA"].layers[name] is layer
    assert slim.reductions["pca"].cell_embeddings is obj.reductions["pca"].cell_embeddings
    assert slim.graphs["RNA_snn"]._matrix is obj.graphs["RNA_snn"]._matrix
    assert slim.images["im"].image is obj.images["im"].image


def test_what_cannot_be_copied_is_shared(tmp_path):
    obj = _full(True)
    write_lazy_matrix(sp.csc_matrix(obj.assays["RNA"].layers["counts"]), tmp_path / "m")
    lazy = open_lazy_matrix(tmp_path / "m")
    obj.assays["RNA"].set_layer_data("counts", lazy)
    obj.neighbors["nn"].alg_idx = index = object()
    with open(tmp_path / "f", "w") as handle:
        obj.misc["open"] = {"file": handle}
        slim = _diet(obj)
        assert slim.misc["open"]["file"] is handle
    assert slim.misc["open"] is not obj.misc["open"]
    assert slim.assays["RNA"].layers["counts"] is lazy
    assert slim.neighbors["nn"].alg_idx is index


def test_what_is_kept(screen):
    # R (Seurat 6.0.1, SeuratObject 5.4.0), an object with two assays and all of these:
    # DietSeurat(o) keeps its neighbors, images, misc, tools, commands and metadata, and
    # DietSeurat(o, assays = "RNA", dimreducs = c("pca", "apca"), graphs = ...) keeps a
    # reduction and a graph made from the assay that went.
    screen.reductions["hpca"] = _diet(screen).reductions["pca"]
    screen.reductions["hpca"].assay_used = "HTO"
    slim = tc.diet_truecell(screen, assays="RNA", dimreducs="hpca")
    del screen.reductions["hpca"]
    assert (list(slim.assays), list(slim.reductions), list(slim.graphs)) == (["RNA"], ["hpca"], [])
    assert list(slim.images) == ["fov"] and len(slim.commands) == len(screen.commands)
    assert list(slim.misc) == list(screen.misc) and list(slim.tools) == ["run"]
    assert list(slim.meta_data) == list(screen.meta_data) and len(slim.cell_names()) == N_CELLS
    assert tc.diet_truecell(screen, misc=False).misc == {}
