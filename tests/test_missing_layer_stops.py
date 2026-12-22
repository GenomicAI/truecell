"""A missing layer stops, or warns where Seurat does; never another one quietly (#289).

What Seurat does was checked in R (Seurat 6.0.1, SeuratObject 5.4.0) on v5 and v3
assays that hold only counts or only data:

* AddModuleScore, CellCycleScoring, HTODemux and MULTIseqDemux stop.
* FeaturePlot, RidgePlot, FeatureScatter and SpatialFeaturePlot name the ``data``
  layer and stop: 'layer "data" is not found in the object'. With a scale.data they
  draw it without a word, where truecell stops too, on purpose.
* VlnPlot, DotPlot and ImageFeaturePlot warn and draw counts, or scale.data when
  the assay has one, because their search for "data" finds it.
* CreateAssayObject(counts) copies counts to ``data``, so every one of them runs
  on an un-normalised v3 assay.
"""
from __future__ import annotations

import re
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.dimreduc import DimReduc
from truecell.lazy import LazyMatrix, open_lazy_matrix, write_lazy_matrix
from truecell.plotting import _dot_plot_data
from truecell.spatial.fov import create_fovs

CELLS = [f"c{i}" for i in range(90)]
GENES = [f"g{i}" for i in range(120)]
V5 = pytest.mark.parametrize("use_v5", [True, False], ids=["v5", "v3"])


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _obj(have=("counts", "data"), use_v5=True):
    x = np.random.default_rng(0).poisson(2.0, (120, 90)).astype(float)
    x[:10, :45] *= 4
    o = tc.create_truecell_object(sp.csc_matrix(x), feature_names=GENES, cell_names=CELLS,
                                  use_v5=use_v5)
    o.meta_data["ct"] = np.where(np.arange(90) < 45, "A", "B")
    o.idents = pd.Categorical(o.meta_data["ct"])
    if "data" in have:
        tc.normalize_data(o)
    return o if "counts" in have else tc.diet_truecell(o, layers=["data"])


def _hto(use_v5=True, normalise=True):
    """The panel test_the_calls_match_seurat's R run used."""
    n = 120
    i, j = np.meshgrid(np.arange(1, 4), np.arange(1, n + 1), indexing="ij")
    x = ((i * 7 + j * 5) % 6 + (j % 4)).astype(float)
    cell = np.arange(1, n + 1)
    x[(cell - 1) % 3, cell - 1] += 60 + cell % 11
    x[1, cell % 20 == 1] = 70
    o = tc.create_truecell_object(sp.csc_matrix(x), feature_names=["h1", "h2", "h3"],
                                  cell_names=[f"c{k}" for k in cell], assay="HTO", use_v5=use_v5)
    if normalise:
        tc.normalize_data(o, normalization_method="CLR")
    return o


def _score(o, **kw):
    tc.add_module_score(o, [["g1", "g2"]], ctrl=5, nbin=4, **kw)
    return o.meta_data["Cluster1"].to_numpy()


def _phase(o, **kw):
    tc.cell_cycle_scoring(o, s_features=GENES[:20], g2m_features=GENES[20:40], ctrl=5, nbin=4, **kw)


def _glm(o, **kw):
    tc.glm_pca(o, n_components=2, features=GENES[:20], max_iter=5, **kw)


# ---------------------------------------------------------------------------
# Scores, GLM-PCA, preprocessing
# ---------------------------------------------------------------------------

@V5
@pytest.mark.parametrize("have, layer", [("data", "counts"), ("data", "scale.data"),
                                         ("data", "typo")])
@pytest.mark.parametrize("name, call", [
    ("add_module_score", _score), ("cell_cycle_scoring", _phase), ("glm_pca", _glm),
    ("scale_data", tc.scale_data),
    ("find_variable_features",
     lambda o, layer: tc.find_variable_features(o, selection_method="dispersion", layer=layer)),
])
def test_a_layer_the_assay_lacks_stops_and_is_named(use_v5, have, layer, name, call):
    o = _obj((have,), use_v5)
    before = list(o.meta_data.columns), list(o.reductions)
    with pytest.raises(ValueError, match=rf"^{name} needs the '{layer}' layer.*it has \['data'\]"):
        call(o, layer=layer)
    assert (list(o.meta_data.columns), list(o.reductions)) == before


@pytest.mark.parametrize("name, call", [
    ("add_module_score", _score), ("cell_cycle_scoring", _phase),
])
def test_scores_on_a_v5_assay_never_normalised_stop(name, call):
    with pytest.raises(ValueError, match=rf"^{name} needs the 'data' layer.*run normalize_data\(.*\) first"):
        call(_obj(("counts",)))
    call(_obj(("counts",)), layer="counts")     # named on purpose


def test_scores_with_split_data_say_so():
    """`counts` still joined was scored in place of the split `data`."""
    o = _obj()
    o.assays["RNA"] = o.assays["RNA"].split_layers(np.array(["x", "y"])[np.arange(90) % 2],
                                                   layer="data")
    with pytest.raises(ValueError, match=r"'data' is split into \['data\.x', 'data\.y'\]"):
        _score(o)


@V5
def test_module_score_of_scale_data_reads_scale_data(use_v5):
    """A v3 assay gave the `data` scores for layer="scale.data". One bin and every
    gene as a control, so the score is a difference of plain means."""
    o = _scaled(use_v5)
    mat, names = o.get_assay().layer_data("scale.data"), o.get_assay().features("scale.data")
    mat = np.asarray(mat.toarray() if sp.issparse(mat) else mat)
    program = [names.index("g1"), names.index("g2")]
    expected = mat[program].mean(axis=0) - mat.mean(axis=0)
    for spelling in ("scale.data", "scale_data"):
        tc.add_module_score(o, [["g1", "g2"]], ctrl=60, nbin=1, layer=spelling)
        np.testing.assert_allclose(o.meta_data["Cluster1"], expected, atol=1e-10)


def _scaled(use_v5):
    o = _obj(use_v5=use_v5)
    tc.scale_data(o, features=GENES[5::-1] + GENES[6:60])
    return o


@pytest.mark.parametrize("call", [
    _score, _phase, tc.scale_data, lambda o: _glm(o, layer="data"),
    lambda o: tc.find_variable_features(o, selection_method="dispersion", nfeatures=5),
    lambda o: tc.vln_plot(o, ["g1"]), lambda o: tc.ridge_plot(o, ["g1"]),
    lambda o: tc.do_heatmap(o, ["g1", "g2"], layer="data"),
])
@pytest.mark.parametrize("empty_data", [False, True])
def test_an_unnormalised_v3_assay_still_runs_without_a_word(call, empty_data):
    """Its `data` is a copy of the counts in Seurat, so no layer is missing."""
    o = _obj(("counts",), use_v5=False)
    if empty_data:
        o.assays["RNA"].data = sp.csc_matrix((0, 0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        call(o)


@V5
def test_normalize_data_without_counts_stops_and_keeps_data(use_v5):
    """On a v3 assay it replaced `data` by an empty matrix."""
    o = _obj(("data",), use_v5)
    with pytest.raises(ValueError, match="^normalize_data needs the 'counts' layer"):
        tc.normalize_data(o)
    assert o.get_assay().layer_data("data").shape == (120, 90)


@V5
def test_percentage_feature_set_without_counts_stops(use_v5):
    with pytest.raises(ValueError, match="^percentage_feature_set needs the 'counts' layer"):
        tc.percentage_feature_set(_obj(("data",), use_v5), "^g1")


@pytest.mark.parametrize("layer", ["counts", "typo"])
def test_spatially_variable_features_on_a_v3_assay_do_not_read_data_instead(layer):
    o = _spatial(_obj(("data",), use_v5=False))
    with pytest.raises(ValueError, match=f"^find_spatially_variable_features needs the '{layer}' layer"):
        tc.find_spatially_variable_features(o, layer=layer)


# ---------------------------------------------------------------------------
# Hashtags
# ---------------------------------------------------------------------------

@V5
@pytest.mark.parametrize("normalize", [True, False])
def test_hto_demux_without_counts_stops(use_v5, normalize):
    """The background is fitted to the counts: on `data` no doublet was called."""
    o = tc.diet_truecell(_hto(use_v5), layers=["data"])
    with pytest.raises(ValueError, match="^hto_demux needs the 'counts' layer"):
        tc.hto_demux(o, normalize=normalize)
    assert "hash.ID" not in o.meta_data


@pytest.mark.parametrize("name", ["hto_demux", "multiseq_demux"])
def test_normalize_false_without_data_stops(name):
    """It CLR-normalised the counts instead, whatever normalize said."""
    with pytest.raises(ValueError, match=f"^{name} needs the 'data' layer"):
        getattr(tc, name)(_hto(normalise=False), normalize=False)


@V5
def test_multiseq_demux_needs_counts_only_to_normalise(use_v5):
    """Seurat's MULTIseqDemux reads `data` alone: 4 doublets, 38, 40 and 38
    singlets with or without counts."""
    o = tc.diet_truecell(_hto(use_v5), layers=["data"])
    with pytest.raises(ValueError, match="^multiseq_demux needs the 'counts' layer"):
        tc.multiseq_demux(o)
    tc.multiseq_demux(o, normalize=False)
    assert pd.Series(o.meta_data["MULTI_ID"].astype(str)).value_counts().to_dict() == {
        "h2": 40, "h1": 38, "h3": 38, "Doublet": 4}


@pytest.mark.parametrize("normalise, doublets", [(True, 24), (False, 4)])
def test_the_calls_match_seurat(normalise, doublets):
    """HTODemux on this panel as a v3 assay: 24 doublets after CLR, and 4 when it
    was never normalised, where Seurat clusters on the counts themselves."""
    o = _hto(use_v5=False, normalise=normalise)
    tc.hto_demux(o, normalize=False)
    calls = o.meta_data["HTO_classification.global"].value_counts().to_dict()
    assert calls == {"Singlet": 120 - doublets, "Doublet": doublets}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _spatial(o):
    xy = np.random.default_rng(1).uniform(0, 100, (90, 2))
    o.images.update(create_fovs(pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "cell": CELLS})))
    return o


def _embedded(o):
    o.reductions["umap"] = DimReduc(
        cell_embeddings=np.random.default_rng(2).normal(size=(90, 2)), key="umap_",
        assay_used="RNA", cell_names=CELLS)
    return o


STOP = {
    "feature_plot": lambda o, f, **kw: tc.feature_plot(_embedded(o), [f], **kw),
    "ridge_plot": lambda o, f, **kw: tc.ridge_plot(o, [f], **kw),
    "feature_scatter": lambda o, f, **kw: tc.feature_scatter(o, f, f, **kw),
    "spatial_feature_plot": lambda o, f, **kw: tc.spatial_feature_plot(_spatial(o), f, **kw),
}
WARN = {
    "vln_plot": lambda o, f, **kw: tc.vln_plot(o, [f], **kw),
    "dot_plot": lambda o, f, **kw: tc.dot_plot(o, [f], **kw),
    "image_feature_plot": lambda o, f, **kw: tc.image_feature_plot(_spatial(o), f, **kw),
}


@pytest.mark.parametrize("name", STOP)
def test_plots_that_name_data_stop_without_it(name):
    with pytest.raises(ValueError, match=r"needs the 'data' layer.*run normalize_data\(.*\) first"):
        STOP[name](_obj(("counts",)), "g1")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        STOP[name](_obj(("counts",)), "g1", layer="counts")
        STOP[name](_obj(("counts",)), "nCount_RNA")      # metadata is in no layer


@pytest.mark.parametrize("name", WARN)
def test_plots_that_fall_back_warn_once(name):
    message = ('Default search for "data" layer in "RNA" assay yielded no results; utilizing '
               '"counts" layer instead.' if name == "vln_plot" else
               "data layer is not found and counts layer is used.")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        WARN[name](_obj(("counts",)), "g1")
    ours = [w for w in seen if issubclass(w.category, RuntimeWarning)]
    assert [str(w.message).startswith(message) for w in ours] == [True]
    assert ours[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        WARN[name](_obj(("counts",)), "nCount_RNA")
    with pytest.raises(ValueError, match="needs the 'data' layer"):
        WARN[name](_obj(("counts",)), "g1", layer="data")


@pytest.mark.parametrize("name", WARN)
def test_plots_that_fall_back_read_scale_data_first(name):
    o = _obj()
    tc.scale_data(o, features=GENES)
    del o.get_assay().layers["data"]
    with pytest.warns(RuntimeWarning, match='utilizing "scale.data" layer instead'):
        WARN[name](o, "g1")


@pytest.mark.parametrize("name", [*STOP, *WARN])
def test_plots_of_split_data_do_not_draw_counts(name):
    o = _obj()
    o.assays["RNA"] = o.assays["RNA"].split_layers(np.array(["x", "y"])[np.arange(90) % 2],
                                                   layer="data")
    with pytest.raises(ValueError, match=r"'data' is split into"):
        {**STOP, **WARN}[name](o, "g1")


def test_dot_plot_undoes_the_log_on_the_counts_it_falls_back_to():
    """As DotPlot does: mean(expm1(counts)), 6.11e8 in the R run."""
    o = _obj(("counts",))
    with pytest.warns(RuntimeWarning, match="counts layer is used"):
        _, avg, *_ = _dot_plot_data(o, ["g1"], None, None, None, True, -2.5, 2.5)
    x = o.get_assay().layers["counts"][1].toarray().ravel()
    np.testing.assert_allclose(avg[0], [np.expm1(x[:45]).mean(), np.expm1(x[45:]).mean()])


def test_variable_feature_plot_with_nothing_stored_and_no_data_stops():
    with pytest.raises(ValueError, match="needs the 'data' layer"):
        tc.variable_feature_plot(_obj(("counts",)))


@pytest.mark.parametrize("name", STOP)
def test_plots_that_name_data_do_not_draw_scale_data_either(name):
    """A deliberate difference: Seurat's draw scale.data here without a word."""
    o = _obj()
    tc.scale_data(o, features=GENES)
    del o.get_assay().layers["data"]
    with pytest.raises(ValueError, match="needs the 'data' layer"):
        STOP[name](o, "g1")


# ---------------------------------------------------------------------------
# The advice in the message
# ---------------------------------------------------------------------------

def _with_hto():
    """RNA active and normalised, HTO as it was counted."""
    o = _obj()
    tags = _hto(normalise=False).assays["HTO"].layers["counts"][:, :90]
    o.assays["HTO"] = tc.create_assay5_object(tags, feature_names=["h1", "h2", "h3"],
                                              cell_names=CELLS, key="hto_")
    return o


def _follow(message, o):
    """Run the calls a message tells the user to make, as they are written."""
    calls = re.findall(r"(?:normalize_data|scale_data)\(obj, [^)]*\)", message)
    calls += re.findall(r"obj\.assays\[.*\] = .*join_layers\(\)", message)
    assert calls, message
    for call in calls:
        exec(call, {"obj": o, "normalize_data": tc.normalize_data,  # noqa: S102
                    "scale_data": tc.scale_data})


HTO_CALLS = {
    "hto_demux": lambda o: tc.hto_demux(o, assay="HTO", normalize=False),
    "multiseq_demux": lambda o: tc.multiseq_demux(o, assay="HTO", normalize=False),
    "feature_plot": lambda o: tc.feature_plot(_embedded(o), ["h1"], assay="HTO"),
    "ridge_plot": lambda o: tc.ridge_plot(o, ["h1"], assay="HTO"),
    "scale_data": lambda o: tc.scale_data(o, assay="HTO"),
    "add_module_score": lambda o: tc.add_module_score(o, [["h1"]], assay="HTO", ctrl=1, nbin=1),
    "find_variable_features": lambda o: tc.find_variable_features(
        o, assay="HTO", selection_method="dispersion", nfeatures=2),
    "find_markers": lambda o: tc.find_markers(o, ident_1="A", ident_2="B", assay="HTO"),
    "glm_pca": lambda o: tc.glm_pca(o, assay="HTO", layer="data", n_components=1,
                                    features=["h1", "h2", "h3"], max_iter=2),
}


@pytest.mark.parametrize("name", HTO_CALLS)
def test_following_the_message_works_for_an_assay_that_is_not_active(name):
    """`run normalize_data() first` normalised RNA, and the same error came back."""
    o = _with_hto()
    with pytest.raises(ValueError) as stopped:
        HTO_CALLS[name](o)
    _follow(str(stopped.value), o)
    HTO_CALLS[name](o)
    assert o.active_assay == "RNA"


@pytest.mark.parametrize("name", ["hto_demux", "multiseq_demux"])
def test_the_demux_functions_offer_their_own_normalize(name):
    o = _with_hto()
    with pytest.raises(ValueError, match="pass normalize=True, or run normalize_data"):
        HTO_CALLS[name](o)
    getattr(tc, name)(o, assay="HTO", normalize=True)
    slim = tc.diet_truecell(_hto(), layers=["data"])
    with pytest.raises(ValueError, match="pass normalize=False"):
        tc.multiseq_demux(slim)
    tc.multiseq_demux(slim, normalize=False)


@pytest.mark.parametrize("call", [
    lambda o: tc.run_pca(o, assay="HTO", n_pcs=2, features=["h1", "h2", "h3"]),
    lambda o: tc.run_ica(o, assay="HTO", nics=2, features=["h1", "h2", "h3"]),
])
def test_following_the_message_works_for_scale_data(call):
    o = _with_hto()
    tc.normalize_data(o, assay="HTO", normalization_method="CLR")
    with pytest.raises(ValueError) as stopped:
        call(o)
    _follow(str(stopped.value), o)
    call(o)


def test_following_the_message_joins_split_layers():
    o = _with_hto()
    o.assays["HTO"] = o.assays["HTO"].split_layers(["x", "y"] * 45, layer="counts")
    with pytest.raises(ValueError, match="in one piece.*is split into") as stopped:
        tc.hto_demux(o, assay="HTO")
    assert "raw counts" not in str(stopped.value)          # nothing to make, only to join
    _follow(str(stopped.value), o)
    tc.hto_demux(o, assay="HTO")


# ---------------------------------------------------------------------------
# On-disk counts
# ---------------------------------------------------------------------------

@V5
def test_checking_for_a_layer_does_not_read_a_lazy_matrix(use_v5, tmp_path, monkeypatch):
    """On a v3 assay np.asarray read the whole store to see if it was empty."""
    o = _obj(("counts",), use_v5)
    expected = _obj(use_v5=use_v5)
    tc.percentage_feature_set(expected, "^g1", col_name="p")
    write_lazy_matrix(sp.csc_matrix(o.get_assay().layer_data("counts")), tmp_path / "m")
    lazy = open_lazy_matrix(tmp_path / "m")
    if use_v5:
        o.get_assay().layers["counts"] = lazy
    else:
        o.get_assay().counts = lazy

    def whole(self, *args, **kwargs):
        raise AssertionError("the whole matrix was read into memory")

    for method in ("__array__", "toarray", "to_scipy"):
        monkeypatch.setattr(LazyMatrix, method, whole)
    tc.normalize_data(o)
    tc.percentage_feature_set(o, "^g1", col_name="p")
    np.testing.assert_allclose(o.get_assay().layer_data("data").toarray(),
                               expected.get_assay().layer_data("data").toarray())
    np.testing.assert_allclose(o.meta_data["p"], expected.meta_data["p"])
