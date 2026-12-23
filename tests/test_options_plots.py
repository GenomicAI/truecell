"""Plot options that choose which data is drawn, and that no test noticed.

Each plot is compared with the one the option's default draws when the same data is where that
default looks. Options that only change the look (sizes, colours, columns) are not here.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.dimreduc import DimReduc

pytest.importorskip("matplotlib")

GENES = [f"g{i}" for i in range(30)]
CELLS = [f"c{i}" for i in range(48)]
GROUP = np.repeat(["a", "b"], 24)


def _values(seed):
    rng = np.random.default_rng(seed)
    return rng.poisson(rng.gamma(2.0, 2.0, (30, 1)) * np.where(GROUP == "a", 1, 2)).astype(float)


@pytest.fixture()
def obj():
    """Two assays with the same genes and other values, two slides, two reductions."""
    rng = np.random.default_rng(0)
    obj = tc.create_truecell_object(sp.csc_matrix(_values(1)), feature_names=GENES, cell_names=CELLS)
    obj.assays["ADT"] = tc.create_assay5_object(counts=sp.csc_matrix(_values(2)),
                                                feature_names=GENES, cell_names=CELLS)
    obj.idents = list(GROUP)
    for assay in ("RNA", "ADT"):
        tc.normalize_data(obj, assay=assay)
        tc.find_variable_features(obj, nfeatures=5, assay=assay)
    obj.get_assay("RNA").set_layer_data("extra", obj.get_assay("ADT").layer_data("data"))
    for name in ("pca", "other"):
        obj.reductions[name] = DimReduc(rng.normal(size=(48, 6)), CELLS, key=name.upper() + "_",
                                        feature_loadings=rng.normal(size=(30, 6)),
                                        feature_names=GENES, stdev=np.arange(6.0, 0, -1))
    obj.reductions["umap"] = DimReduc(rng.normal(size=(48, 2)), CELLS, key="UMAP_")
    for name, cells in (("p", CELLS[:30]), ("q", CELLS[30:])):
        obj.images[name] = tc.create_fov(pd.DataFrame(
            {"x": rng.uniform(0, 9, len(cells)), "y": rng.uniform(0, 9, len(cells)), "cell": cells}))
    return obj


def _drawn(fig):
    """The numbers behind a figure: points, their values and colours, lines, bars and limits."""
    import matplotlib.pyplot as plt

    fig.canvas.draw()
    out = []
    for ax in fig.axes:
        out += [np.array([*ax.get_xlim(), *ax.get_ylim()])]
        for c in ax.collections:
            values = c.get_array()
            out += [np.asarray(c.get_offsets()), np.asarray(c.get_facecolor()),
                    np.asarray(c.get_sizes()) if hasattr(c, "get_sizes") else np.empty(0),
                    np.empty(0) if values is None else np.asarray(values, float),
                    *[path.vertices for path in c.get_paths()[:1]]]
        out += [np.asarray(line.get_xydata()) for line in ax.lines]
        out += [np.array([*p.get_xy(), p.get_width(), p.get_height()])
                for p in ax.patches if hasattr(p, "get_width")]
    plt.close(fig)
    return out


def _same(a, b):
    return len(a) == len(b) and all(
        x.shape == y.shape and np.allclose(x, y, equal_nan=True) for x, y in zip(a, b))


def _moved(obj, change):
    """`obj` with the option's data put where its default looks."""
    if change == "layer":
        obj.get_assay("RNA").set_layer_data("data", obj.get_assay("RNA").layer_data("extra"))
    elif change == "assay":
        obj.active_assay = "ADT"
    elif change == "image":
        del obj.images["p"]
    elif change == "reduction":
        obj.reductions["pca"] = obj.reductions["other"]


GIVEN = {"layer": "extra", "assay": "ADT", "image": "q", "reduction": "other"}


@pytest.mark.parametrize("option, plot", [
    ("layer", lambda o, **k: tc.dot_plot(o, GENES[:4], **k)),
    ("layer", lambda o, **k: tc.vln_plot(o, GENES[:2], **k)),
    ("layer", lambda o, **k: tc.image_feature_plot(o, "g1", **k)),
    ("layer", lambda o, **k: tc.spatial_feature_plot(o, "g1", **k)),
    ("assay", lambda o, **k: tc.dot_plot(o, GENES[:4], **k)),
    ("assay", lambda o, **k: tc.vln_plot(o, GENES[:2], **k)),
    ("assay", lambda o, **k: tc.image_feature_plot(o, "g1", **k)),
    ("assay", lambda o, **k: tc.spatial_feature_plot(o, "g1", **k)),
    ("assay", tc.variable_feature_plot),
    ("image", tc.image_dim_plot),
    ("image", lambda o, **k: tc.image_feature_plot(o, "g1", **k)),
    ("image", tc.spatial_dim_plot),
    ("image", lambda o, **k: tc.spatial_feature_plot(o, "g1", **k)),
    ("reduction", tc.viz_dim_loadings),
], ids=lambda v: v if isinstance(v, str) else getattr(v, "__name__", ""))
def test_the_option_draws_the_data_it_names(obj, option, plot):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")             # both assays have the gene names
        ours, usual = _drawn(plot(obj, **{option: GIVEN[option]})), _drawn(plot(obj))
        _moved(obj, option)
        expected = _drawn(plot(obj))
    assert _same(ours, expected)
    assert not _same(ours, usual)


def test_feature_plot_order(obj):
    """Highest last, on top; or as the cells come."""
    values = np.asarray(obj.fetch_data(["g1"])["g1"], float)
    shown = values[values > values.min()]
    for order, expected in ((True, np.sort(shown)), (False, shown)):
        drawn = tc.feature_plot(obj, "g1", order=order).axes[0].collections[1].get_array()
        np.testing.assert_allclose(np.asarray(drawn), expected)
    assert (np.sort(shown) != shown).any()


@pytest.mark.parametrize("plot", [
    tc.image_dim_plot, lambda o, **k: tc.image_feature_plot(o, "g1", **k)])
def test_flip_y(obj, plot):
    for flip in (True, False):
        for ax in plot(obj, flip_y=flip).axes[:2]:
            assert ax.yaxis_inverted() == flip


def test_elbow_plot_ndims(obj):
    line = tc.elbow_plot(obj, ndims=4).axes[0].lines[0]
    np.testing.assert_array_equal(line.get_xydata(), np.c_[[1, 2, 3, 4], [6, 5, 4, 3]])


def test_variable_feature_plot_labels(obj):
    def names(**options):
        return [t.get_text() for t in tc.variable_feature_plot(obj, **options).axes[0].texts]

    chosen = obj.get_assay().variable_features
    assert names() == chosen and names(n_label=2) == chosen[:2] and names(label=False) == []


def test_dim_plot_label(obj):
    for label in (True, False):
        texts = {t.get_text() for t in tc.dim_plot(obj, label=label).axes[0].texts}
        assert texts == ({"a", "b"} if label else set())


# Mixscape ----------------------------------------------------------------------------

GENES_40 = [f"g{i}" for i in range(40)]


@pytest.fixture(scope="module")
def screen():
    """A screen whose assay, guide column, class column and class names are not the defaults."""
    rng = np.random.default_rng(3)
    guide = np.repeat(["NT", "G1"], [40, 60])
    mean = np.repeat(rng.gamma(4.0, 2.0, (40, 1)), 100, axis=1)
    mean[:12, 40:75] *= np.r_[np.full(6, 3.0), np.full(6, 0.3)][:, None]
    genes, cells = GENES_40, [f"c{i}" for i in range(100)]
    obj = tc.create_truecell_object(sp.csc_matrix(rng.poisson(mean).astype(float)),
                                    feature_names=genes, cell_names=cells, assay="Gene")
    obj.meta_data["target"] = guide
    tc.normalize_data(obj)
    obj.reductions["pca"] = DimReduc(rng.normal(size=(100, 5)), cells, key="PC_", assay_used="Gene")
    tc.calc_perturb_sig(obj, assay="Gene", features=genes, ndims=5, num_neighbors=10,
                        new_assay="SIG", labels="target", nt_class="NT")
    tc.run_mixscape(obj, assay="SIG", de_assay="Gene", labels="target", new_class="called",
                    prtb_type="KD")
    return obj


def _heat(obj, **options):
    options = {"assay": "Gene", "mixscape_class": "called", "prtb_type": "KD", **options}
    axes = tc.mixscape_heatmap(obj, "NT", "G1 KD", **options).axes
    return [t.get_text() for ax in axes for t in ax.get_yticklabels() if t.get_text() in GENES_40]


@pytest.mark.parametrize("options", [
    {}, {"logfc_threshold": 1.2}, {"test_use": "t"}, {"pval_cutoff": 1e-9}, {"fc_name": "pct.2"}])
def test_mixscape_heatmap_gene_options(screen, options):
    """The genes it draws are find_markers', by the same rules."""
    from truecell.markers import find_markers

    def genes(logfc_threshold=0.25, test_use="wilcox", pval_cutoff=0.05, fc_name="avg_log2FC"):
        screen.idents = list(screen.meta_data["called"])
        table = find_markers(screen, "NT", "G1 KD", assay="Gene", test_use=test_use,
                             logfc_threshold=logfc_threshold)
        table = table[table["p_val"] < pval_cutoff]
        return list(table.index[table[fc_name] > logfc_threshold]) \
            + list(table.index[table[fc_name] < -logfc_threshold])

    assert _heat(screen, **options) == genes(**options)
    assert not options or genes(**options) != genes()


def test_mixscape_heatmap_prtb_type_and_seed(screen, monkeypatch):
    import truecell.plotting

    asked = []
    draw = truecell.plotting.do_heatmap
    monkeypatch.setattr(truecell.plotting, "do_heatmap",
                        lambda obj, **k: asked.append(k["cells"]) or draw(obj, **k))
    _heat(screen)
    p = screen.meta_data["called_p_kd"].fillna(0)[asked[0]].to_numpy()
    assert (np.diff(p) <= 0).all() and p[0] > 0.9
    with pytest.raises(KeyError, match="called_p_ko"):
        _heat(screen, prtb_type="KO")
    for seed in (0, 0, 1):
        _heat(screen, order_by_prob=False, seed=seed)
    assert asked[1] == asked[2] != asked[3]


def test_plot_perturb_score_names_and_seed(screen):
    scores = screen.misc["mixscape"]["SIG"]["genes"]["G1"]["scores"]["pvec"]
    called = screen.meta_data["called"]

    def points(**options):
        ax = tc.plot_perturb_score(screen, "G1", **{
            "assay": "SIG", "mixscape_class": "called", "target_gene_class": "target",
            "prtb_type": "KD", **options}).axes[0]
        return [np.asarray(c.get_offsets()) for c in ax.collections]

    ours = points()
    for drawn, name in zip(ours, ["NT", "G1 NP", "G1 KD"], strict=True):
        np.testing.assert_allclose(drawn[:, 0], scores[called[scores.index] == name])
    assert len(points(prtb_type="KO")) == 2                     # no cell is "G1 KO"
    assert _same(ours, points()) and not _same(ours, points(seed=1))
    with pytest.raises(KeyError, match="'PRTB'"):
        points(assay="PRTB")
    with pytest.raises(KeyError, match="'mixscape_class'"):
        points(mixscape_class="mixscape_class")
