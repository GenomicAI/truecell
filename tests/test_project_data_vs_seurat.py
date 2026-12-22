"""project_data against Seurat's ProjectData, on the transfer bundle (#205).

The R side is ``tests/data/make_project_data_r_reference.R``: all 510 cells of
``tests/data/transfer`` are the full object, every third cell the sketch, with a
20-component PCA and a UMAP model (30 neighbours). ``ProjectData`` then projects
every cell, transfers two labels and places every cell in the sketch's UMAP,
with ``TransferSketchLabels``' neighbour search made exact, as truecell's is.

A third run uses another sketch, in which each of three rare variable genes is
on in one sketch cell, so the full data's other cells that express it scale
past 10 and the clip at 10 matters (on the first sketch no value reaches it).

Checked here: the projection (``pca.full``), the labels and their scores, the
sketch neighbours each cell is placed in the UMAP from and their distances, and
that the sketch's own cells land on their sketch-PCA coordinates. uwot and
umap-learn lay out different UMAPs, so coordinates are not compared.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import truecell as tc
from truecell.io import read_10x
from truecell.sketch import _sketch_neighbours, project_data

DATA = Path(__file__).parent / "data"
D = DATA / "transfer"
R = json.loads((DATA / "project_data_r_reference.json").read_text())
RUNS = list(R["runs"])


def _sketch_of(run):
    """The run's sketch cells and R's PCA of them (the clip run has its own)."""
    return run.get("sketch_cells", R["sketch_cells"]), run.get("sketch_pca", R["sketch_pca"])


@pytest.fixture(scope="module")
def full_object():
    counts, genes, cells = read_10x(D)
    assert cells == R["cells"]
    meta = pd.read_csv(D / "metadata.csv", index_col=0)
    full = tc.create_truecell_object(counts=counts, feature_names=genes,
                                     cell_names=cells, meta_data=meta.loc[cells])
    tc.normalize_data(full)
    return full


@pytest.fixture(scope="module")
def sketches(full_object):
    """Each sketch, scaled, with its PCA and UMAP, and each PC's sign against R's."""
    out = {}
    for run in R["runs"].values():
        cells, theirs = _sketch_of(run)
        if tuple(cells) in out:
            continue
        sketch = full_object.subset(cells=cells)
        sketch.get_assay().variable_features = (D / "variable_features.txt").read_text().split()
        tc.scale_data(sketch)
        tc.run_pca(sketch, n_pcs=20)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="n_jobs value")
            tc.run_umap(sketch, dims=range(20), seed=42)
        ours = np.asarray(sketch.reductions["pca"].cell_embeddings)
        sign = np.sign((np.column_stack(theirs) * ours).sum(axis=0))
        out[tuple(cells)] = (sketch, sign)
    return out


@pytest.fixture(scope="module", params=RUNS)
def projected(request, full_object, sketches):
    run = R["runs"][request.param]
    sketch, sign = sketches[tuple(_sketch_of(run)[0])]
    full = full_object.subset(cells=full_object.cell_names())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        project_data(full, sketch, dims=run["params"]["dims"],
                     k_weight=run["params"]["k_weight"],
                     refdata={"type.full": "type", "object.full": "object"})
    caught = [w for w in caught if "n_jobs value" not in str(w.message)]
    return request.param, run, full, sketch, sign, caught


def test_the_runs_cover_the_cases():
    """All 20 PCs with k.weight 50 (more than the model's 30 neighbours), 10 PCs
    with k.weight 20 (fewer), and a sketch on which the clip at 10 is reached."""
    assert RUNS == ["default", "fewer", "clip"]
    assert R["umap_n_neighbors"] == 30
    assert R["runs"]["default"]["params"]["k_weight"] > 30
    assert R["runs"]["fewer"]["params"]["k_weight"] < 30
    assert len(R["runs"]["fewer"]["pca_full"]) == 10
    assert R["values_past_10"] == 0
    clip = R["runs"]["clip"]
    assert clip["values_past_10"] >= 30
    assert set(clip["sketch_cells"]) < set(R["sketch_cells"])


def test_the_reference_was_recorded_on_seurat_6_0_1():
    assert R["versions"]["Seurat"] == "6.0.1"


def test_the_sketchs_pca_is_seurats(projected):
    _name, run, _full, sketch, sign, _w = projected
    ours = np.asarray(sketch.reductions["pca"].cell_embeddings) * sign
    np.testing.assert_allclose(ours, np.column_stack(_sketch_of(run)[1]), atol=1e-9)


def test_pca_full_is_seurats_projection(projected):
    """The full data scaled with the sketch's means and SDs (ProjectCellEmbeddings)."""
    _name, run, full, _sketch, sign, _w = projected
    dims = run["params"]["dims"]
    ours = full.reductions["pca.full"].cell_embeddings
    theirs = np.column_stack(run["pca_full"])
    assert ours.shape == theirs.shape
    np.testing.assert_allclose(ours * sign[dims], theirs, atol=1e-9)
    # Scaled with the full data's own statistics instead, it is several % off.
    assert np.abs(theirs).max() > 5


def test_the_sketchs_cells_land_on_their_own_coordinates(projected):
    _name, run, full, sketch, _sign, _w = projected
    dims = run["params"]["dims"]
    rows = [full.cell_names().index(c) for c in sketch.cell_names()]
    np.testing.assert_allclose(
        full.reductions["pca.full"].cell_embeddings[rows],
        np.asarray(sketch.reductions["pca"].cell_embeddings)[:, dims], atol=1e-10)


@pytest.mark.parametrize("column", ["type.full", "object.full"])
def test_labels_and_scores_are_seurats(projected, column):
    """``object`` (reference or query) is barely separated, so its scores spread."""
    _name, run, full, _sketch, _sign, _w = projected
    assert list(full.meta_data[column].astype(str)) == run["labels"][column]
    np.testing.assert_allclose(full.meta_data[f"{column}.score"],
                               run["labels"][f"{column}.score"], atol=1e-8)


@pytest.mark.parametrize("which", ["full", "sketch", "both"])
def test_split_data_layers_give_what_one_layer_does(full_object, sketches, which):
    """ProjectCellEmbeddings projects each ``data`` layer of the full object, with
    the means and SDs over all of the sketch's; Seurat's result does not move (#231)."""
    seurat = R["split"]
    assert seurat["layers"] == seurat["sketch_layers"] == ["data.reference", "data.query"]
    assert seurat["same_labels"]
    assert max(seurat["largest_move"], seurat["largest_score_move"]) < 1e-9
    run = R["runs"]["default"]
    sketch, sign = sketches[tuple(_sketch_of(run)[0])]
    full, sketch = (o.subset(cells=o.cell_names()) for o in (full_object, sketch))
    # By position in the cell, so that the layers do not follow the cells' order.
    for obj in {"full": [full], "sketch": [sketch], "both": [full, sketch]}[which]:
        batch = [f"b{i % 3}" for i in range(len(obj))]
        obj.assays[obj.active_assay] = obj.get_assay().split_layers(batch, layer="data")
        assert "data" not in obj.get_assay().layers
    project_data(full, sketch, k_weight=50, project_umap=False,
                 refdata={"type.full": "type", "object.full": "object"})
    np.testing.assert_allclose(full.reductions["pca.full"].cell_embeddings * sign,
                               np.column_stack(run["pca_full"]), atol=1e-9)
    for column in ("type.full", "object.full"):
        assert list(full.meta_data[column].astype(str)) == run["labels"][column]
        np.testing.assert_allclose(full.meta_data[f"{column}.score"],
                                   run["labels"][f"{column}.score"], atol=1e-8)


def test_the_object_labels_are_not_trivial():
    scores = R["runs"]["default"]["labels"]["object.full.score"]
    assert min(scores) < 0.6


def test_umap_neighbours_are_transfersketchlabels_neighbours(projected):
    """The UMAP model places each cell from the nearest of its k.weight sketch
    neighbours, as many as the model was trained with (30), or all k.weight
    when there are fewer, with Seurat's warning."""
    name, run, full, _sketch, _sign, caught = projected
    ours = full.reductions["ref.umap"].misc["neighbors"]
    k = min(run["params"]["k_weight"], R["umap_n_neighbors"])
    assert ours.shape == (len(full), k)
    assert all(set(a) == set(b[:k]) for a, b in zip(ours.tolist(), run["neighbours"]))
    placed_from = [str(w.message) for w in caught if "nearest sketch cells" in str(w.message)]
    assert len(placed_from) == (1 if name == "fewer" else 0)
    assert len(caught) == len(placed_from)


def test_every_one_of_the_k_weight_neighbours_is_seurats(projected):
    """All k.weight neighbours weight the vote, not only the ones the UMAP keeps:
    the same sketch cells at the same distances, for each cell."""
    _name, run, full, sketch, _sign, _w = projected
    emb = full.reductions["pca.full"].cell_embeddings
    rows = [full.cell_names().index(c) for c in sketch.cell_names()]
    dist, idx = _sketch_neighbours(emb, emb[rows], run["params"]["k_weight"])
    assert dist.shape == (len(full), run["params"]["k_weight"])
    np.testing.assert_allclose(dist, np.array(run["distances"]), atol=1e-9)
    assert all(set(a) == set(b) for a, b in zip(idx.tolist(), run["neighbours"]))


def test_the_neighbours_are_at_seurats_distances(projected):
    """RANN's exact Euclidean distances, which weight the vote and place the UMAP;
    a sketch cell is at 0 from itself."""
    _name, run, full, sketch, _sign, _w = projected
    ours = full.reductions["ref.umap"].misc["neighbor_distances"]
    k = ours.shape[1]
    theirs = np.array([d[:k] for d in run["distances"]])
    np.testing.assert_allclose(ours, theirs, atol=1e-9)
    rows = [full.cell_names().index(c) for c in sketch.cell_names()]
    assert (ours[rows, 0] == 0).all()
