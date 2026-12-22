"""Functions that read a layer find its cells and genes by the layer's own names (#250).

A v5 layer may hold the assay's cells and features in another order. Each function
below runs on an object whose layers follow the assay's order and on a copy with one
layer stored shuffled, and must give the same answer. Seurat cannot hold such a layer
(``LayerData<-`` puts the values in the assay's order), so its answer is the first.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.assay5 import create_assay5_object

N_CELLS, N_GENES = 90, 60
CELLS = [f"c{i}" for i in range(N_CELLS)]
GENES = [f"MT-{i}" if i < 4 else f"g{i}" for i in range(N_GENES)]
MARKERS = GENES[4:16]


def _counts(seed):
    rng = np.random.default_rng(seed)
    kind = np.arange(N_CELLS) % 3
    mean = np.random.default_rng(1).gamma(2.0, 1.5, N_GENES)[:, None] + 0.3
    mean = mean * np.where(np.arange(N_GENES)[:, None] // 20 == kind, 3.0, 1.0)
    return rng.poisson(mean * rng.uniform(0.5, 2.0, N_CELLS)).astype(float)


def _hashtags():
    rng = np.random.default_rng(5)
    mat = rng.poisson(5, (3, N_CELLS)).astype(float) + 1
    mat[np.arange(N_CELLS) * 7 % 3, np.arange(N_CELLS)] += rng.poisson(300, N_CELLS)
    return mat


def _object(seed=0, prefix=""):
    cells = [prefix + c for c in CELLS]
    obj = tc.create_truecell_object(sp.csc_matrix(_counts(seed)), feature_names=GENES,
                                    cell_names=cells)
    tc.normalize_data(obj)
    tc.find_variable_features(obj, nfeatures=30)
    tc.scale_data(obj, features=GENES)
    obj.idents = np.array(["A", "B", "C"])[np.arange(N_CELLS) % 3]
    obj.meta_data["batch"] = np.where(np.arange(N_CELLS) % 2, "x", "y")
    obj.meta_data["guide"] = np.where(np.arange(N_CELLS) % 3 == 0, "NT", "g1")
    rng = np.random.default_rng(3)
    obj.images["fov"] = tc.create_fov(pd.DataFrame(
        {"x": rng.uniform(0, 10, N_CELLS), "y": rng.uniform(0, 10, N_CELLS), "cell": cells}))
    obj.assays["HTO"] = create_assay5_object(
        sp.csc_matrix(_hashtags()), feature_names=["H1", "H2", "H3"], cell_names=cells)
    tc.normalize_data(obj, assay="HTO", normalization_method="CLR")
    return obj


def _shuffle(obj, layer, assay="RNA"):
    """Store ``layer`` with its cells and features in another order."""
    held = obj.assays[assay]
    rng = np.random.default_rng(7)
    rows, cols = rng.permutation(len(held.features(layer))), rng.permutation(len(held.cells(layer)))
    features, cells = held.features(layer), held.cells(layer)
    held.set_layer_data(layer, sp.csc_matrix(held.layers[layer])[rows][:, cols],
                        cell_names=[cells[i] for i in cols],
                        feature_names=[features[i] for i in rows])
    return obj


def _shuffle_assay(obj, name):
    """Replace an assay by the same one with its cells in another order."""
    held = obj.assays[name]
    cols = np.random.default_rng(8).permutation(len(held.cells()))
    cells = [held.cells()[i] for i in cols]
    new = create_assay5_object(held.layers["counts"][:, cols], feature_names=held.features(),
                               cell_names=cells)
    for layer in list(held.layers)[1:]:
        at = {c: i for i, c in enumerate(held.cells(layer))}
        new.set_layer_data(layer, held.layers[layer][:, [at[c] for c in cells]],
                           feature_names=held.features(layer))
    new.meta_data = held.meta_data.copy()
    new.variable_features = held.variable_features
    obj.assays[name] = new
    return obj


def _same(got, want, where="result"):
    if isinstance(want, dict):
        assert set(got) == set(want), where
        for key in want:
            _same(got[key], want[key], f"{where}[{key!r}]")
    elif isinstance(want, (list, tuple)):
        assert len(got) == len(want), where
        for i, (g, w) in enumerate(zip(got, want)):
            _same(g, w, f"{where}[{i}]")
    elif isinstance(want, pd.DataFrame):
        assert list(got.columns) == list(want.columns), where
        for col in want:
            _same(got[col].reindex(want.index), want[col], f"{where}[{col!r}]")
    else:
        want, got = np.asarray(want), np.asarray(got)
        if want.dtype.kind in "fiub":
            np.testing.assert_allclose(got.astype(float), want.astype(float),
                                       rtol=1e-5, atol=1e-6, err_msg=where)
        else:
            assert got.astype(str).tolist() == want.astype(str).tolist(), where


def _reduction(obj, name):
    """A reduction by cell and feature name, up to each component's sign."""
    dr = obj.reductions[name]
    rows = {c: np.abs(v) for c, v in zip(dr.cells(), dr.cell_embeddings)}
    loadings = {f: np.abs(v) for f, v in zip(dr.features(), dr.feature_loadings)}
    return rows, loadings


def _drawn(fig):
    """The numbers and the text of a figure."""
    import matplotlib.pyplot as plt

    fig.canvas.draw()
    out = []
    for ax in fig.axes:
        for c in ax.collections:
            out += [np.ma.filled(np.ma.asarray(x, dtype=float), -99) for x in
                    (c.get_offsets(), c.get_array() if c.get_array() is not None else [],
                     c.get_facecolors())]
            out += [p.vertices for p in c.get_paths()[:20]]
        out += [np.ma.filled(np.ma.asarray(i.get_array(), dtype=float), -99) for i in ax.images]
        out += [np.asarray(x.get_xydata(), dtype=float) for x in ax.lines]
        out.append([t.get_text() for t in ax.texts])
    plt.close(fig)
    return out


def _meta(obj, *columns):
    return obj.meta_data[list(columns)]


def _percentage(o):
    tc.percentage_feature_set(o, "^MT-", col_name="mt", layer="counts")
    tc.percentage_feature_set(o, "^MT-", col_name="mt_data", layer="data")
    return _meta(o, "mt", "mt_data")


def _hvf(method):
    def run(o):
        tc.find_variable_features(o, selection_method=method, nfeatures=12,
                                  mean_cutoff=(0, 99), dispersion_cutoff=(0, 99))
        a = o.assays["RNA"]
        return a.variable_features, tc.hvf_info(o)
    return run


def _hto(function, **kwargs):
    def run(o):
        columns = set(o.meta_data)
        function(o, assay="HTO", **kwargs)
        return _meta(o, *[c for c in o.meta_data if c not in columns])
    return run


def _reduced(function, name, **kwargs):
    def run(o):
        function(o, **kwargs)
        return _reduction(o, name)
    return run


def _jackstraw(o):
    tc.run_pca(o, n_pcs=5)
    js = tc.jack_straw(o, dims=3, num_replicate=5)
    return dict(zip(o.reductions["pca"].features(), js.empirical_p_values))


def _anndata(o):
    pytest.importorskip("anndata")
    from truecell.compat.anndata import as_anndata

    a = as_anndata(o)
    frames = {"X": a.X, **dict(a.layers)}
    return {k: pd.DataFrame(np.asarray(m.todense() if sp.issparse(m) else m),
                            index=a.obs_names, columns=a.var_names) for k, m in frames.items()}


def _module(o):
    tc.add_module_score(o, [MARKERS, GENES[30:40]], ctrl=5, nbin=4, name="m")
    tc.cell_cycle_scoring(o, s_features=MARKERS, g2m_features=GENES[30:40], ctrl=5, nbin=4)
    return _meta(o, "m1", "m2", "S.Score", "G2M.Score", "Phase")


def _leverage(**kwargs):
    def run(o):
        scores = tc.leverage_score(o, **kwargs)
        return scores, _meta(o, "leverage.score")
    return run


def _sketch(o):
    return tc.sketch_data(o, ncells=30).cell_names()


def _project_data(o):
    sketch = o.subset(cells=o.cell_names()[::2])
    tc.run_pca(sketch, n_pcs=5)
    tc.project_data(o, sketch, project_umap=False, refdata={"kind": "batch"},
                    k_weight=10)
    return _reduction(o, "pca.full"), _meta(o, "kind")


def _transfer(role, reduction="pcaproject"):
    def run(o):
        other = _object(9, "q_")
        reference, query = (o, other) if role == "reference" else (other, o)
        tc.run_pca(reference, n_pcs=8)
        anchors = tc.find_transfer_anchors(reference, query, dims=8, reduction=reduction)
        return anchors.anchors, tc.transfer_data(anchors, "batch", k_weight=10)
    return run


def _integrate_layers(o):
    tc.run_pca(o, n_pcs=8)
    tc.integrate_layers(o, method="cca", group_by="batch", anchor_features=30, dims=8,
                        k_weight=5, new_reduction="new")
    return _reduction(o, "new")


def _perturb(o):
    tc.run_pca(o, n_pcs=8)
    tc.calc_perturb_sig(o, labels="guide", num_neighbors=5, ndims=8)
    a = o.assays["PRTB"]
    return a.cells("data"), a.features("data"), a.layers["data"].toarray()


def _calc_n(o):
    return o.assays["RNA"].calc_n()


def _mixscape(o):
    tc.run_pca(o, n_pcs=8)
    tc.calc_perturb_sig(o, labels="guide", num_neighbors=5, ndims=8)
    tc.scale_data(o, assay="PRTB", features=GENES, do_scale=False)
    tc.run_mixscape(o, labels="guide", min_de_genes=2, logfc_threshold=0.1, pval_cutoff=1.1)
    return o.meta_data[[c for c in o.meta_data if c.startswith("mixscape")]]


def _values(o):
    """Every layer after a subset and a merge."""
    small = o.subset(cells=CELLS[10:40], features=GENES[5:25])
    both = small.merge(_object(9, "q_"))
    return [pd.DataFrame(a.layers[n].toarray(), index=a.features(n), columns=a.cells(n)).sort_index()
            .sort_index(axis=1) for a in (small.assays["RNA"], both.assays["RNA"])
            for n in ("counts", "data")]


def _split(o):
    a = o.assays["RNA"]                      # the groups follow the assay's cells
    a = a.split_layers(list(o.meta_data["batch"][a.cells()]), layer="counts")
    return {n: {c: dict(zip(a.features(n), col)) for c, col in
                zip(a.cells(n), a.layers[n].toarray().T)} for n in a.layers if "counts." in n}


def _fetch(o):
    return [o.fetch_data(MARKERS, layer=layer) for layer in ("counts", "data", "scale.data")]


def _join(o):
    a = o.assays["RNA"]
    a = a.split_layers(list(o.meta_data["batch"][a.cells()]), layer="counts").join_layers()
    m = a.layers["counts"].toarray()
    return pd.DataFrame(m, index=a.features("counts"), columns=a.cells("counts"))[CELLS].loc[GENES]


def _markers(test):
    def run(o):
        out = tc.find_markers(o, "A", "B", test_use=test, logfc_threshold=0, min_pct=0)
        return out.sort_index()
    return run


def _plot(function, *args, **kwargs):
    def run(o):
        pytest.importorskip("matplotlib")
        return _drawn(function(o, *args, **kwargs))
    return run


def _variable_plot(o):
    pytest.importorskip("matplotlib")
    a = o.assays["RNA"]
    a.meta_data = pd.DataFrame(index=a.meta_data.index)     # no statistics stored
    return _drawn(tc.variable_feature_plot(o))


def _dim_heatmap(o):
    pytest.importorskip("matplotlib")
    tc.run_pca(o, n_pcs=3)
    dr = o.reductions["pca"]
    dr.cell_embeddings *= np.sign(dr.feature_loadings[dr.features().index("g4")])
    dr.feature_loadings *= np.sign(dr.feature_loadings[dr.features().index("g4")])
    return _drawn(tc.dim_heatmap(o, dims=1))


CASES = {
    "percentage_feature_set": _percentage,
    "calc_n": _calc_n,
    "find_variable_features-vst": _hvf("vst"),
    "find_variable_features-disp": _hvf("disp"),
    "find_variable_features-mvp": _hvf("mvp"),
    "hto_demux": _hto(tc.hto_demux),
    "hto_demux-data": _hto(tc.hto_demux, normalize=False),
    "multiseq_demux": _hto(tc.multiseq_demux),
    "multiseq_demux-data": _hto(tc.multiseq_demux, normalize=False),
    "run_pca": _reduced(tc.run_pca, "pca", n_pcs=5),
    "run_ica": _reduced(tc.run_ica, "ica", nics=2),
    "glm_pca": _reduced(tc.glm_pca, "glmpca", n_components=2),
    "jack_straw": _jackstraw,
    "leverage_score": _leverage(),
    "leverage_score-sketched": _leverage(nsketch=40),
    "leverage_score-scaled": _leverage(layer="scale.data"),
    "sketch_data": _sketch,
    "project_data": _project_data,
    "find_transfer_anchors-reference": _transfer("reference"),
    "find_transfer_anchors-query": _transfer("query"),
    "integrate_layers": _integrate_layers,
    "calc_perturb_sig": _perturb,
    "run_mixscape": _mixscape,
    "subset-merge": _values,
    "as_anndata": _anndata,
    "add_module_score": _module,
    "find_markers-wilcox": _markers("wilcox"),
    "find_markers-negbinom": _markers("negbinom"),
    "find_all_markers": lambda o: tc.find_all_markers(o, logfc_threshold=0).sort_values(
        ["cluster", "gene"]).reset_index(drop=True),
    "find_conserved_markers": lambda o: tc.find_conserved_markers(
        o, "A", grouping_var="batch", logfc_threshold=0).sort_index(),
    "aggregate_expression": lambda o: tc.aggregate_expression(o, assays="RNA"),
    "average_expression": lambda o: [tc.average_expression(o, assays="RNA", layer=layer)
                                     for layer in ("data", "counts", "scale.data")],
    "fetch_data": _fetch,
    "split_layers": _split,
    "join_layers": _join,
    "find_spatially_variable_features": lambda o: [
        tc.find_spatially_variable_features(o, layer=layer).sort_index()
        for layer in ("data", "scale.data")],
    "do_heatmap": _plot(tc.do_heatmap, MARKERS),
    "dim_heatmap": _dim_heatmap,
    "dot_plot": _plot(tc.dot_plot, MARKERS),
    "vln_plot": _plot(tc.vln_plot, MARKERS[:2]),
    "ridge_plot": _plot(tc.ridge_plot, MARKERS[:2]),
    "feature_scatter": _plot(tc.feature_scatter, *MARKERS[:2]),
    "image_feature_plot": _plot(tc.image_feature_plot, MARKERS[0]),
    "variable_feature_plot": _variable_plot,
}


@pytest.fixture(scope="module")
def expected():
    return {}


@pytest.mark.parametrize("layer", ["counts", "data", "scale.data", "every"])
@pytest.mark.parametrize("case", list(CASES))
def test_a_shuffled_layer_gives_the_same_answer(case, layer, expected):
    assay = "HTO" if "demux" in case else "RNA"
    if assay == "HTO" and layer == "scale.data":
        pytest.skip("the hashtag assay has no scale.data")
    if case == "do_heatmap" and layer == "every":
        pytest.skip("draws each group's cells in the assay's order")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if case not in expected:
            expected[case] = CASES[case](_object())
        shuffled = (_shuffle_assay(_object(), assay) if layer == "every"
                    else _shuffle(_object(), layer, assay))
        got = CASES[case](shuffled)
    _same(got, expected[case])


def test_a_layer_in_order_is_not_copied(tmp_path):
    from truecell._layers import in_order, layer_names
    from truecell.lazy import write_lazy_matrix

    obj = _object()
    assay = obj.assays["RNA"]
    lazy = write_lazy_matrix(assay.layers["counts"], tmp_path / "counts")
    assay.set_layer_data("counts", lazy)
    for layer in ("counts", "data"):
        mat = assay.layers[layer]
        assert in_order(mat, layer_names(assay, layer), features=assay.features(),
                        cells=obj.cell_names()) is mat


def test_an_absent_cell_is_named():
    from truecell._layers import in_order

    with pytest.raises(ValueError, match=r"^Layer 'data' \(cells\) lacks 1 of the 3 .* c9\.$"):
        in_order(np.zeros((1, 2)), (["g"], ["c1", "c2"]), cells=["c2", "c9", "c1"],
                 what="Layer 'data'")


def test_counts_over_some_cells():
    # R: LayerData(a, "counts", cells = c("c2", "c4")) <- m; DefaultLayer(a) <- "counts"
    # .CalcN(a): nCount 8, 10; nFeature 3, 3 for c2 and c4 only.
    # PercentageFeatureSet(o, pattern = "MT-1", assay = "B"): c2 12.5, c4 70.
    counts = np.array([[4, 1, 0, 7], [0, 5, 3, 1], [6, 2, 3, 2]], dtype=float)
    features, cells = ["MT-1", "MT-2", "MT-3"], ["c1", "c2", "c3", "c4"]
    obj = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=features,
                                    cell_names=cells)
    assay = obj.assays["RNA"]
    assay.set_layer_data("counts", sp.csc_matrix(counts[:, [3, 1]]), cell_names=["c4", "c2"])
    n = assay.calc_n()
    assert n.to_dict("list") == {"nCount": [8, 10], "nFeature": [3, 3]}
    assert list(n.index) == ["c2", "c4"]
    tc.percentage_feature_set(obj, "MT-1", col_name="p")
    np.testing.assert_allclose(obj.meta_data["p"], [np.nan, 12.5, np.nan, 70])


def test_find_variable_features_on_a_layer_over_some_genes():
    obj = _object()
    assay = obj.assays["RNA"]
    some = GENES[50:10:-1]
    assay.set_layer_data("counts", assay.layer_data("counts", features=some), feature_names=some)
    tc.find_variable_features(obj, nfeatures=5)
    table = assay.meta_data
    assert list(table.index) == GENES
    assert set(table.index[table["variance"].notna()]) == set(some)
    assert set(table.index[table["highly_variable"]]) == set(assay.variable_features) <= set(some)


def test_as_anndata_names_ranked_genes_by_name():
    """No layer is shuffled here: scale_data stores the variable features by rank, and
    with every gene variable the layer and the loadings are as wide as var."""
    pytest.importorskip("anndata")
    from truecell.compat.anndata import as_anndata

    obj = _object()
    tc.find_variable_features(obj, nfeatures=N_GENES)
    tc.scale_data(obj)
    tc.run_pca(obj, n_pcs=3)
    assay, pca = obj.assays["RNA"], obj.reductions["pca"]
    assert assay.features("scale.data") != GENES
    adata = as_anndata(obj)
    want = assay.layer_data("scale.data", features=GENES).toarray()
    got = adata.layers["scale.data"]
    np.testing.assert_allclose(got.toarray() if sp.issparse(got) else got, want.T)
    rank = [pca.features().index(g) for g in GENES]
    np.testing.assert_allclose(adata.varm["PCAs"], pca.feature_loadings[rank])


def test_as_anndata_finds_a_graphs_cells_by_name():
    pytest.importorskip("anndata")
    from truecell.compat.anndata import as_anndata
    from truecell.graph import Graph

    obj = _object()
    weights = sp.random(N_CELLS, N_CELLS, 0.1, format="csc", random_state=0)
    order = np.random.default_rng(2).permutation(N_CELLS)
    obj.graphs["g"] = Graph(weights[order][:, order], [CELLS[i] for i in order])
    np.testing.assert_allclose(as_anndata(obj).obsp["g"].toarray(), weights.toarray())
