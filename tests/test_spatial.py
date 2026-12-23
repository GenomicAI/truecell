import numpy as np
import pandas as pd
import pytest
from truecell import (
    Centroids,
    Segmentation,
    create_centroids,
    create_fov,
    create_molecules,
    create_segmentation,
)


@pytest.fixture
def centroid_coords(cell_names):
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "x": rng.uniform(0, 100, 20),
        "y": rng.uniform(0, 100, 20),
        "cell": cell_names,
    })
    return df


@pytest.fixture
def seg_coords(cell_names):
    rows = []
    rng = np.random.default_rng(8)
    for c in cell_names[:5]:
        for _ in range(4):  # 4 polygon vertices per cell
            rows.append({"x": rng.uniform(0, 10), "y": rng.uniform(0, 10), "cell": c})
    return pd.DataFrame(rows)


@pytest.fixture
def mol_coords(cell_names):
    rng = np.random.default_rng(9)
    n = 100
    df = pd.DataFrame({
        "x": rng.uniform(0, 100, n),
        "y": rng.uniform(0, 100, n),
        "gene": [f"gene-{i % 10}" for i in range(n)],
        "cell": [cell_names[i % 20] for i in range(n)],
    })
    return df


# ---- Centroids ----

def test_centroids_cells(centroid_coords, cell_names):
    c = create_centroids(centroid_coords)
    assert c.cells() == cell_names


def test_centroids_coords(centroid_coords):
    c = create_centroids(centroid_coords)
    df = c.get_tissue_coordinates()
    # As Seurat's GetTissueCoordinates returns it: cell as a column and as the index.
    assert list(df.columns) == ["x", "y", "cell"]
    assert list(df["cell"]) == list(df.index)
    assert len(df) == 20


def test_centroids_subset(centroid_coords, cell_names):
    c = create_centroids(centroid_coords)
    sub = c.subset(cell_names[:5])
    assert len(sub.cells()) == 5


def test_centroids_rename(centroid_coords):
    c = create_centroids(centroid_coords)
    new_names = [f"new_{i}" for i in range(20)]
    renamed = c.rename_cells(new_names)
    assert renamed.cells() == new_names


# ---- Segmentation ----

def test_seg_cells(seg_coords):
    s = create_segmentation(seg_coords)
    assert len(s.cells()) == 5


def test_seg_subset(seg_coords):
    s = create_segmentation(seg_coords)
    cells = s.cells()[:2]
    sub = s.subset(cells)
    assert set(sub.cells()) == set(cells)


def test_seg_simplify(seg_coords):
    s = create_segmentation(seg_coords)
    simplified = s.simplify(tol=0.1)
    assert isinstance(simplified, Segmentation)


def _area(ring):
    x, y = ring["x"].to_numpy(), ring["y"].to_numpy()
    return abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])) / 2


def _circle(cell, n=100, radius=10.0, at=(0.0, 0.0)):
    turn = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return pd.DataFrame({"x": at[0] + radius * np.cos(turn), "y": at[1] + radius * np.sin(turn),
                         "cell": cell})


def test_simplify_keeps_every_vertex_within_tol_of_the_new_outline():
    """It dropped each vertex less than `tol` from the one before, however far the outline
    then moved: a circle drawn in short steps became a line, or stayed as it was."""
    seg = create_segmentation(pd.concat([_circle("big"), _circle("small", 60, 4.0, (30, 5))]))
    for tol in (0.05, 0.5, 0.7):
        new = seg.simplify(tol)
        assert new.cells() == ["big", "small"]
        for cell, full in (("big", 314.0), ("small", 50.2)):
            old_ring = seg._coords[seg._coords["cell"] == cell][["x", "y"]].to_numpy()
            ring = new._coords[new._coords["cell"] == cell]
            assert 4 <= len(ring) < len(old_ring) and _area(ring) > 0.85 * full
            corners = ring[["x", "y"]].to_numpy()
            assert (corners[0] == corners[-1]).all()                    # still closed
            a, b = corners[:-1], corners[1:]
            t = np.einsum("pei,ei->pe", old_ring[:, None] - a, b - a) / ((b - a) ** 2).sum(1)
            near = a + np.clip(t, 0, 1)[..., None] * (b - a)
            assert np.hypot(*(old_ring[:, None] - near).T).min(axis=0).max() <= tol + 1e-12
    big = seg.simplify(0.5)._coords
    assert (big["cell"] == "big").sum() == 17                           # 16 corners, closed


def test_simplify_leaves_at_least_a_triangle_and_no_vertex_on_a_straight_edge():
    square = pd.DataFrame({"x": [0, 1, 2, 2, 2, 1, 0, 0], "y": [0, 0, 0, 1, 2, 2, 2, 1],
                           "cell": "s"})
    corners = create_segmentation(square).simplify(0.0)._coords
    assert corners[["x", "y"]].to_numpy().tolist() == [[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]
    ring = create_segmentation(_circle("c")).simplify(1e6)._coords
    assert len(ring) == 4 and _area(ring) > 0
    point = create_segmentation(pd.DataFrame({"x": [1.0] * 6, "y": [2.0] * 6, "cell": "p"}))
    assert point.simplify(0.5).cells() == ["p"]


# ---- Molecules ----

def test_mol_cells(mol_coords, cell_names):
    m = create_molecules(mol_coords)
    assert len(m.cells()) > 0


def test_mol_features(mol_coords):
    m = create_molecules(mol_coords)
    assert len(m.features()) == 10


def test_mol_subset(mol_coords, cell_names):
    m = create_molecules(mol_coords)
    sub = m.subset(cell_names[:5])
    sub_cells = set(sub.cells())
    assert sub_cells <= set(cell_names[:5])


# ---- FOV ----

def test_fov_cells(centroid_coords, cell_names):
    fov = create_fov(centroid_coords, type_="centroids")
    assert fov.cells() == cell_names


def test_fov_get_boundary(centroid_coords):
    fov = create_fov(centroid_coords, type_="centroids")
    b = fov.get_boundaries("centroids")
    assert isinstance(b, Centroids)


def test_fov_subset(centroid_coords, cell_names):
    fov = create_fov(centroid_coords, type_="centroids")
    sub = fov.subset(cell_names[:5])
    assert len(sub.cells()) == 5


def test_fov_repr(centroid_coords):
    fov = create_fov(centroid_coords, type_="centroids")
    assert "FOV" in repr(fov)


@pytest.mark.parametrize("with_cells", [True, False])
def test_crop_takes_the_molecules_in_the_box(centroid_coords, mol_coords, with_cells):
    """As Seurat's Crop, by where each molecule is. They went by their cell: those of a
    kept cell all stayed, and a table with no cell column was not cropped at all."""
    fov = create_fov(centroid_coords, type_="centroids")
    table = mol_coords if with_cells else mol_coords.drop(columns="cell")
    fov.molecules = {"rna": create_molecules(table)}
    cropped = fov.crop((0, 50), (20, 60))
    want = table[table["x"].between(0, 50) & table["y"].between(20, 60)]
    assert 0 < len(want) < len(table)
    pd.testing.assert_frame_equal(cropped.molecules["rna"]._coords, want)
    assert len(fov.molecules["rna"]._coords) == len(table)              # the FOV is as it was
    inside = centroid_coords["x"].between(0, 50) & centroid_coords["y"].between(20, 60)
    assert cropped.cells() == list(centroid_coords["cell"][inside])


def test_overlay_is_the_cells_inside_the_polygons():
    """It took the box around them."""
    points = {"inside": (2, 2), "edge": (5, 5), "corner": (0, 0), "box_only": (9, 9),
              "far": (40, 40), "notch": (25, 6), "arm": (21, 6), "level": (15, 5)}
    fov = create_fov(pd.DataFrame({"x": [x for x, _ in points.values()],
                                   "y": [y for _, y in points.values()], "cell": list(points)}))
    triangle = pd.DataFrame({"x": [0, 10, 0], "y": [0, 0, 10], "cell": "triangle"})
    # A U: "notch" is between its arms, and the ray from "level" runs along its floor.
    u = pd.DataFrame({"x": [20, 30, 30, 28, 28, 22, 22, 20], "y": [0, 0, 10, 10, 5, 5, 10, 10],
                      "cell": "u"})
    region = create_segmentation(pd.concat([triangle, u]))
    assert fov.overlay(region) == ["inside", "edge", "corner", "arm"]
    # A FOV stands for its box, as in Seurat's Overlay(fov, fov).
    assert fov.overlay(create_fov(triangle, type_="segmentation")) == [
        "inside", "edge", "corner", "box_only"]


def test_overlay_agrees_with_matplotlibs_point_in_polygon():
    path = pytest.importorskip("matplotlib.path")
    rng = np.random.default_rng(4)
    turn = np.sort(rng.uniform(0, 2 * np.pi, 40))
    reach = rng.uniform(5, 50, 40)
    star = pd.DataFrame({"x": 50 + reach * np.cos(turn), "y": 50 + reach * np.sin(turn),
                         "cell": "star"})
    xy = rng.uniform(0, 100, (3000, 2))
    fov = create_fov(pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1],
                                   "cell": [f"c{i}" for i in range(len(xy))]}))
    inside = path.Path(star[["x", "y"]].to_numpy()).contains_points(xy)
    assert fov.overlay(create_segmentation(star)) == [f"c{i}" for i in np.where(inside)[0]]
    assert 100 < inside.sum() < 2000
