"""Tests for the spatial-analysis / composition / loader features."""
import gzip

import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp

from truecell import (
    build_niche_assay,
    composition_test,
    create_truecell_object,
    get_tissue_coordinates,
    local_neighborhood,
    nearest_neighbor_distance,
    spatial_knn,
)
from truecell.spatial import create_fov, create_fovs, create_segmentation, load_xenium


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def spatial_seurat():
    """40 cells over 2 FOVs; cell_type (Mast/Other) and condition (A/B)."""
    rng = np.random.default_rng(0)
    n, g = 40, 15
    counts = sp.csc_matrix(rng.poisson(1.0, size=(g, n)).astype(float))
    feats = [f"gene-{i}" for i in range(g)]
    cells = [f"cell_{i}" for i in range(n)]
    obj = create_truecell_object(counts, assay="Xenium", feature_names=feats,
                               cell_names=cells)
    # Two 20-cell FOVs laid on a jittered grid.
    xs, ys, fov = [], [], []
    for f in range(2):
        for i in range(20):
            xs.append((i % 5) * 10 + rng.uniform(-0.5, 0.5))
            ys.append((i // 5) * 10 + rng.uniform(-0.5, 0.5))
            fov.append(f"fov{f}")
    coords = pd.DataFrame({"x": xs, "y": ys, "cell": cells})
    obj.images = create_fovs(coords, fov=np.array(fov))
    # Mast cells over-represented in condition B.
    cell_type = (["Mast"] * 4 + ["Other"] * 16) + (["Mast"] * 12 + ["Other"] * 8)
    condition = ["A"] * 20 + ["B"] * 20
    obj.meta_data["cell_type"] = cell_type
    obj.meta_data["condition"] = condition
    return obj


# ---------------------------------------------------------------------------
# Low-level KNN (FNN replacement)
# ---------------------------------------------------------------------------

def test_spatial_knn_self_excluded_matches_bruteforce():
    rng = np.random.default_rng(1)
    coords = rng.uniform(0, 100, size=(30, 2))
    dist, idx = spatial_knn(coords, k=3)
    assert dist.shape == (30, 3) and idx.shape == (30, 3)
    # brute-force check for point 0
    d0 = np.linalg.norm(coords - coords[0], axis=1)
    d0[0] = np.inf                       # exclude self
    expected = np.sort(d0)[:3]
    np.testing.assert_allclose(np.sort(dist[0]), expected, rtol=1e-6)
    assert 0 not in idx[0]               # self never returned


def test_spatial_knn_query_mode():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]])
    query = np.array([[0.1, 0.0]])
    dist, idx = spatial_knn(coords, k=1, query=query)
    assert idx[0, 0] == 0                # nearest to (0.1,0) is (0,0)


# ---------------------------------------------------------------------------
# Coordinate access
# ---------------------------------------------------------------------------

def test_get_tissue_coordinates(spatial_seurat):
    coords = get_tissue_coordinates(spatial_seurat)
    assert list(coords.columns) == ["x", "y", "cell", "image"]
    assert len(coords) == 40
    assert set(coords["image"]) == {"fov0", "fov1"}
    # object-level accessor agrees
    assert spatial_seurat.image_names() == ["fov0", "fov1"]
    assert len(spatial_seurat.get_tissue_coordinates("fov0")) == 20


# ---------------------------------------------------------------------------
# Nearest-neighbour distance / local neighbourhood
# ---------------------------------------------------------------------------

def test_nearest_neighbor_distance_same_type(spatial_seurat):
    df = nearest_neighbor_distance(spatial_seurat, "cell_type", "Mast")
    assert set(df.columns) == {"cell", "image", "reference", "target", "distance"}
    assert (df["distance"] >= 0).all()
    assert (df["reference"] == "Mast").all() and (df["target"] == "Mast").all()


def test_local_neighborhood_density(spatial_seurat):
    nb = local_neighborhood(spatial_seurat, "cell_type", reference="Mast", k=5)
    assert "prop_Mast" in nb.columns and "n_Other" in nb.columns
    props = nb["prop_Mast"]
    assert ((props >= 0) & (props <= 1)).all()
    # each row sums k neighbours
    ncols = [c for c in nb.columns if c.startswith("n_")]
    assert (nb[ncols].sum(axis=1) == 5).all()


def _with_polygons(obj, keep_centroids=True):
    """Every image given square outlines, which become its default boundary."""
    for fov in obj.images.values():
        points = fov.get_tissue_coordinates()
        corners = pd.concat([points.assign(x=points.x + dx, y=points.y + dy)
                             for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        fov.boundaries["segmentation"] = create_segmentation(corners.reset_index(drop=True))
        fov.set_default_boundary("segmentation")
        if not keep_centroids:
            del fov.boundaries["centroids"]
    return obj


@pytest.mark.parametrize("keep_centroids", [True, False])
def test_a_cell_is_one_point_when_the_polygons_are_the_default_boundary(spatial_seurat,
                                                                        keep_centroids):
    """The corners were taken for cells: five rows a cell, and a cell's nearest
    neighbours were its own corners."""
    want = [get_tissue_coordinates(spatial_seurat),
            nearest_neighbor_distance(spatial_seurat, "cell_type", "Mast", target="Other"),
            nearest_neighbor_distance(spatial_seurat, "cell_type", "Mast"),
            local_neighborhood(spatial_seurat, "cell_type", k=5)]
    obj = _with_polygons(spatial_seurat, keep_centroids)
    got = [get_tissue_coordinates(obj),
           nearest_neighbor_distance(obj, "cell_type", "Mast", target="Other"),
           nearest_neighbor_distance(obj, "cell_type", "Mast"),
           local_neighborhood(obj, "cell_type", k=5)]
    for g, w in zip(got, want):
        pd.testing.assert_frame_equal(g, w)
    assert len(obj.images["fov0"].get_tissue_coordinates()) == 100       # the image's own: corners


def test_images_left_out_are_named(spatial_seurat):
    md = spatial_seurat.meta_data
    with pytest.warns(UserWarning, match=r"\['fov0', 'fov1'\] have fewer than k \+ 1 = 21 cells"):
        assert local_neighborhood(spatial_seurat, "cell_type", k=20).empty
    md["one_side"] = ["Mast"] * 21 + ["Other"] * 19                       # fov0 has no Other cell
    with pytest.warns(UserWarning, match=r"\['fov0'\] have 'Mast' cells and no 'Other' cell"):
        near = nearest_neighbor_distance(spatial_seurat, "one_side", "Mast", target="Other")
    assert list(near["image"]) == ["fov1"]
    with pytest.warns(UserWarning, match=r"\['fov1'\] have 'Mast' cells and no other cell"):
        near = nearest_neighbor_distance(spatial_seurat, "one_side", "Mast")   # one in fov1
    assert set(near["image"]) == {"fov0"}


def test_a_label_no_cell_has_is_an_error(spatial_seurat):
    message = r"No cell has cell_type 'mast'\. Present: \['Mast', 'Other'\]"
    with pytest.raises(ValueError, match=message):
        nearest_neighbor_distance(spatial_seurat, "cell_type", "mast")
    with pytest.raises(ValueError, match=message):
        nearest_neighbor_distance(spatial_seurat, "cell_type", "Mast", target="mast")
    with pytest.raises(ValueError, match=message):
        local_neighborhood(spatial_seurat, "cell_type", reference="mast", k=5)


def test_two_labels_for_one_image_name_are_an_error():
    """The second took the first one's place, and its cells were in no image."""
    coords = pd.DataFrame({"x": [0.0, 1, 2], "y": [0.0, 1, 2], "cell": ["a", "b", "c"]})
    with pytest.raises(ValueError, match="'s 1' and 's_1' would both name the image 's_1'"):
        create_fovs(coords, fov=["s 1", "s_1", "s 1"])
    assert list(create_fovs(coords, fov=["s 1", "s 2", "s 1"])) == ["s_1", "s_2"]


def test_a_cell_with_no_fov_label_is_in_no_image():
    coords = pd.DataFrame({"x": [0.0, 1, 2], "y": [0.0, 1, 2], "cell": ["a", "b", "c"]})
    with pytest.warns(UserWarning, match="1 cells have no fov label"):
        images = create_fovs(coords, fov=["p", None, "p"])
    assert {name: fov.cells() for name, fov in images.items()} == {"p": ["a", "c"]}


# ---------------------------------------------------------------------------
# Niche assay
# ---------------------------------------------------------------------------

def test_build_niche_assay(spatial_seurat):
    build_niche_assay(spatial_seurat, "cell_type", k=5, niches=2)
    assert "niche" in spatial_seurat.assays
    assert "niches" in spatial_seurat.meta_data.columns
    niche_assay = spatial_seurat.assays["niche"]
    assert sorted(niche_assay.features()) == ["Mast", "Other"]


# ---------------------------------------------------------------------------
# Composition test
# ---------------------------------------------------------------------------

def test_composition_test_direction_and_stats(spatial_seurat):
    res = composition_test(spatial_seurat, group_by="cell_type",
                           split_by="condition", reference="A")
    assert {"group", "log2_ratio", "p", "padj", "sig", "enriched_in"} <= set(res.columns)
    assert "chisq_p" in res.attrs
    # Mast were seeded as enriched in condition B (16 in B vs 4 in A)
    mast = res.set_index("group").loc["Mast"]
    assert mast["log2_ratio"] > 0
    assert mast["enriched_in"] == "B"
    assert (res["padj"] >= res["p"] - 1e-12).all()


def test_composition_test_requires_two_levels(small_seurat):
    small_seurat.meta_data["grp"] = ["a"] * 10 + ["b"] * 10
    small_seurat.meta_data["cond3"] = (["x"] * 7 + ["y"] * 7 + ["z"] * 6)
    with pytest.raises(ValueError):
        composition_test(small_seurat, "grp", "cond3")


# ---------------------------------------------------------------------------
# add_module_score(search=)
# ---------------------------------------------------------------------------

def test_resolve_symbols_matching():
    from truecell.module_score import _resolve_symbols
    feats = ["HLA-A", "cd8a", "MS4A1", "CD3D"]     # mixed case / punctuation
    # search resolves case + punctuation differences
    assert _resolve_symbols(["HLA.A", "CD8A"], feats, search=True) == ["HLA-A", "cd8a"]
    # without search, non-verbatim aliases resolve to nothing
    assert _resolve_symbols(["HLA.A", "CD8A"], feats, search=False) == []
    # verbatim matches always pass through
    assert _resolve_symbols(["MS4A1"], feats, search=False) == ["MS4A1"]


def test_add_module_score_search_writes_column():
    from truecell import add_module_score
    from truecell.preprocessing import normalize_data
    rng = np.random.default_rng(3)
    counts = sp.csc_matrix(rng.poisson(1.0, size=(6, 40)).astype(float))
    feats = ["HLA-A", "cd8a", "MS4A1", "CD3D", "GENE5", "GENE6"]
    obj = create_truecell_object(counts, feature_names=feats,
                               cell_names=[f"c{i}" for i in range(40)])
    normalize_data(obj)
    # Aliases resolve only when search=True. Without it a programme with no
    # verbatim match is matched again ignoring case (#201): CD8A finds cd8a,
    # and HLA.A finds nothing. Seurat's CaseMatch reads HLA.A as a regular
    # expression and would find HLA-A too; truecell compares text.
    with pytest.warns(RuntimeWarning) as w:
        add_module_score(obj, {"hit": ["HLA.A", "CD8A"]}, nbin=3, ctrl=2, search=True, seed=1)
    assert "attempting to find updated synonyms" in str(w[0].message)
    with pytest.warns(RuntimeWarning) as w:
        add_module_score(obj, {"miss": ["HLA.A", "CD8A"]}, nbin=3, ctrl=2, search=False, seed=1)
    assert "Attempting to match case" in str(w[-1].message)
    add_module_score(obj, {"cd8a": ["cd8a"]}, nbin=3, ctrl=2, seed=1)
    assert "hit" in obj.meta_data.columns
    np.testing.assert_array_equal(obj.meta_data["miss"], obj.meta_data["cd8a"])


# ---------------------------------------------------------------------------
# Spatial plots
# ---------------------------------------------------------------------------

def test_image_plots_return_figures(spatial_seurat):
    import matplotlib
    matplotlib.use("Agg")
    from truecell import image_dim_plot, image_feature_plot
    from truecell.preprocessing import normalize_data
    normalize_data(spatial_seurat, assay="Xenium")
    fig1 = image_dim_plot(spatial_seurat, group_by="cell_type")
    fig2 = image_feature_plot(spatial_seurat, "gene-0")
    assert fig1 is not None and fig2 is not None
    assert len(fig1.axes) >= 2          # one panel per FOV (+ maybe colourbar)


@pytest.mark.parametrize("plot", ["image_dim_plot", "image_feature_plot"])
def test_image_plots_put_x_horizontal_and_y_downward(plot):
    """Seurat 6.0 changed the default orientation of ``ImageDimPlot`` / ``ImageFeaturePlot``.

    Measured in R on three cells at (10, 10), (90, 10) and (50, 80): 5.5.1 plotted
    ``x = (10, 10, 80)``, ``y = (10, 90, 50)``, the axes swapped by ``flip_xy = TRUE``;
    6.0.1 plots ``x = (10, 90, 50)`` and ``y = (-10, -10, -80)`` on a reversed y scale,
    so the first cell is top-left, the second top-right and the third bottom-middle.
    truecell already draws x horizontally with y increasing downward, which is the 6.0
    orientation, so a port of ``flip_xy`` must not be bolted on as the default.
    """
    import matplotlib
    matplotlib.use("Agg")
    import truecell
    from truecell.preprocessing import normalize_data

    cells = ["a", "b", "c"]
    obj = create_truecell_object(sp.csc_matrix(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])),
                                 assay="Xenium", feature_names=["g1", "g2"], cell_names=cells)
    coords = pd.DataFrame({"x": [10.0, 90.0, 50.0], "y": [10.0, 10.0, 80.0], "cell": cells})
    obj.images = create_fovs(coords, fov=np.array(["fov"] * 3))
    obj.meta_data["grp"] = ["A", "B", "C"]
    normalize_data(obj, assay="Xenium")

    fig = (truecell.image_dim_plot(obj, group_by="grp") if plot == "image_dim_plot"
           else truecell.image_feature_plot(obj, "g1"))
    ax = fig.axes[0]
    points = np.vstack([c.get_offsets() for c in ax.collections if len(c.get_offsets())])
    by_x = {tuple(p) for p in np.round(points, 6).tolist()}
    assert by_x == {(10.0, 10.0), (90.0, 10.0), (50.0, 80.0)}, "x and y must not be swapped"
    assert ax.yaxis_inverted(), "y must increase downward"
    assert not ax.xaxis_inverted()


# ---------------------------------------------------------------------------
# from_anndata spatial round-trip (the P0 regression)
# ---------------------------------------------------------------------------

def test_from_anndata_builds_images_not_reduction():
    anndata = pytest.importorskip("anndata")
    rng = np.random.default_rng(5)
    n, g = 30, 10
    X = sp.csr_matrix(rng.poisson(1.0, size=(n, g)).astype(float))
    obs = pd.DataFrame({"fov": ["s1"] * 15 + ["s2"] * 15},
                       index=[f"cell{i}" for i in range(n)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(g)])
    xy = rng.uniform(0, 50, size=(n, 2))
    adata = anndata.AnnData(X=X, obs=obs, var=var, obsm={"spatial": xy})

    from truecell.compat.anndata import from_anndata
    obj = from_anndata(adata, assay="Xenium")
    # spatial must become images, NOT a reduction
    assert "spatial" not in obj.reductions
    assert obj.image_names() == ["s1", "s2"]
    coords = obj.get_tissue_coordinates()
    assert len(coords) == 30
    # coordinates round-trip
    got = coords.set_index("cell").loc["cell0", ["x", "y"]].to_numpy(dtype=float)
    np.testing.assert_allclose(got, xy[0], rtol=1e-6)


# ---------------------------------------------------------------------------
# Xenium loader (synthetic on-disk bundle)
# ---------------------------------------------------------------------------

def test_load_xenium(tmp_path):
    genes = ["KIT", "TPSAB1", "CD3D"]
    cells = [f"cell-{i}" for i in range(6)]
    mat = sp.csc_matrix(np.array([[1, 0, 2, 0, 1, 3],
                                  [0, 1, 1, 0, 2, 0],
                                  [2, 2, 0, 1, 0, 1]], dtype=float))
    mtx_dir = tmp_path / "cell_feature_matrix"
    mtx_dir.mkdir()
    with gzip.open(mtx_dir / "matrix.mtx.gz", "wb") as fh:
        scipy.io.mmwrite(fh, mat)
    with gzip.open(mtx_dir / "features.tsv.gz", "wt") as fh:
        for gname in genes:
            fh.write(f"{gname}\t{gname}\tGene Expression\n")
    with gzip.open(mtx_dir / "barcodes.tsv.gz", "wt") as fh:
        for c in cells:
            fh.write(c + "\n")
    pd.DataFrame({
        "cell_id": cells,
        "x_centroid": np.arange(6, dtype=float),
        "y_centroid": np.arange(6, dtype=float)[::-1],
        "fov": ["A", "A", "A", "B", "B", "B"],
    }).to_csv(tmp_path / "cells.csv", index=False)

    obj = load_xenium(tmp_path, fov_column="fov")
    assert obj.active_assay == "Xenium"
    assert set(obj.feature_names()) == set(genes)
    assert obj.image_names() == ["A", "B"]
    assert len(obj.get_tissue_coordinates()) == 6


def test_load_xenium_drops_control_features(tmp_path):
    # Two real genes + two control-probe rows; controls dropped by default,
    # kept with keep_controls=True (mirrors Seurat's LoadXenium assay split).
    rows = [("KIT", "Gene Expression"), ("TPSAB1", "Gene Expression"),
            ("NegControlProbe-1", "Negative Control Probe"),
            ("BLANK-1", "Blank Codeword")]
    cells = [f"cell-{i}" for i in range(4)]
    mat = sp.csc_matrix(np.array([[1, 0, 2, 1],
                                  [0, 1, 1, 0],
                                  [5, 5, 5, 5],       # control noise
                                  [7, 7, 7, 7]], dtype=float))
    mtx_dir = tmp_path / "cell_feature_matrix"
    mtx_dir.mkdir()
    with gzip.open(mtx_dir / "matrix.mtx.gz", "wb") as fh:
        scipy.io.mmwrite(fh, mat)
    with gzip.open(mtx_dir / "features.tsv.gz", "wt") as fh:
        for name, ftype in rows:
            fh.write(f"{name}\t{name}\t{ftype}\n")
    with gzip.open(mtx_dir / "barcodes.tsv.gz", "wt") as fh:
        fh.write("\n".join(cells) + "\n")
    pd.DataFrame({"cell_id": cells,
                  "x_centroid": np.arange(4, dtype=float),
                  "y_centroid": np.arange(4, dtype=float)}).to_csv(
        tmp_path / "cells.csv", index=False)

    obj = load_xenium(tmp_path)
    assert set(obj.feature_names()) == {"KIT", "TPSAB1"}   # controls gone

    obj_all = load_xenium(tmp_path, keep_controls=True)
    assert set(obj_all.feature_names()) == {n for n, _ in rows}


def test_load_xenium_csv_fallback_without_parquet_engine(tmp_path, monkeypatch):
    # A cells.parquet is preferred, but if no parquet engine is available the
    # loader must transparently fall back to cells.csv[.gz].
    genes = ["KIT", "TPSAB1"]
    cells = ["c0", "c1", "c2"]
    mat = sp.csc_matrix(np.array([[1, 2, 0], [0, 1, 3]], dtype=float))
    mtx_dir = tmp_path / "cell_feature_matrix"
    mtx_dir.mkdir()
    with gzip.open(mtx_dir / "matrix.mtx.gz", "wb") as fh:
        scipy.io.mmwrite(fh, mat)
    with gzip.open(mtx_dir / "features.tsv.gz", "wt") as fh:
        for g in genes:
            fh.write(f"{g}\t{g}\tGene Expression\n")
    with gzip.open(mtx_dir / "barcodes.tsv.gz", "wt") as fh:
        fh.write("\n".join(cells) + "\n")
    coords = pd.DataFrame({"cell_id": cells,
                           "x_centroid": [0.0, 1.0, 2.0],
                           "y_centroid": [2.0, 1.0, 0.0]})
    coords.to_csv(tmp_path / "cells.csv.gz", index=False)
    (tmp_path / "cells.parquet").write_bytes(b"not-a-real-parquet")  # unreadable

    def _boom(*a, **k):
        raise ImportError("no parquet engine")
    monkeypatch.setattr(pd, "read_parquet", _boom)

    obj = load_xenium(tmp_path)          # must not raise; uses the csv
    assert len(obj.cell_names()) == 3
    assert len(obj.get_tissue_coordinates()) == 3


# --- cells that share coordinates (#456) ----------------------------------------------


def _placed(xy, types):
    cells = [f"c{i}" for i in range(len(xy))]
    obj = create_truecell_object(sp.csc_matrix(np.ones((2, len(xy)))),
                                 feature_names=["a", "b"], cell_names=cells)
    obj.meta_data["type"] = types
    obj.images["fov"] = create_fov(
        pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "cell": cells}), assay="RNA")
    return obj


def test_a_cell_sharing_its_place_is_not_its_own_neighbour():
    # Four cells at one point, more than k + 1. The first is the only one of type A.
    xy = np.array([[0.0, 0], [0, 0], [0, 0], [0, 0], [5, 5], [6, 6]])
    around = local_neighborhood(_placed(xy, list("ABBBCC")), "type", k=2)
    assert around.loc[0, ["n_A", "n_B", "n_C"]].tolist() == [0, 2, 0]
    assert (around[["n_A", "n_B", "n_C"]].sum(axis=1) == 2).all()


@pytest.mark.parametrize("k", [1, 3, 10])
def test_no_cell_is_counted_among_its_own_neighbours_on_a_grid(k):
    # Rounded coordinates: 60 cells on 9 points. With a type of its own for each cell,
    # a cell's own column says whether it was counted.
    rng = np.random.default_rng(0)
    xy = rng.integers(0, 3, (60, 2)).astype(float)
    types = [f"t{i:02d}" for i in range(60)]
    around = local_neighborhood(_placed(xy, types), "type", k=k)
    counts = around[[f"n_{t}" for t in types]].to_numpy()
    assert not np.diag(counts).any()
    assert (counts.sum(axis=1) == k).all()
    # They are k of the nearest others: as far away, in order, as the k smallest distances.
    apart = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    np.fill_diagonal(apart, np.inf)
    for i in range(60):
        np.testing.assert_allclose(np.sort(apart[i][counts[i] > 0]), np.sort(apart[i])[:k])


def test_a_reference_types_cells_are_dropped_from_their_own_rows_only():
    xy = np.array([[0.0, 0], [0, 0], [0, 0], [9, 9], [9, 9]])
    around = local_neighborhood(_placed(xy, list("ABBAB")), "type", reference="A", k=1)
    assert around["cell"].tolist() == ["c0", "c3"]
    assert around[["n_A", "n_B"]].to_numpy().tolist() == [[0, 1], [0, 1]]


def test_k_is_a_whole_number_of_at_least_one():
    obj = _placed(np.array([[0.0, 0], [1, 0], [3, 0]]), list("ABC"))
    for k in (0, -1, 1.5):
        with pytest.raises(ValueError, match="k must be a whole number of at least 1"):
            local_neighborhood(obj, "type", k=k)
    pd.testing.assert_frame_equal(local_neighborhood(obj, "type", k=4 / 2),
                                  local_neighborhood(obj, "type", k=2))
