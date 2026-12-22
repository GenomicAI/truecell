"""find_spatially_variable_features uses one image and ranks by |I|, as Seurat (#206).

``tests/data/r_svf_ranking_reference.json`` is written by
``tests/data/make_svf_ranking_reference.R`` with Seurat 6.0.1: Moran's I, the
permutation p-value and the rank of each gene on an object with two sections.
All images were pooled in one coordinate frame, so cells of different sections
became neighbours, and a checkerboard gene, with a strong negative I, came last.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.spatial import create_fovs

REF = json.loads((Path(__file__).parent / "data" / "r_svf_ranking_reference.json").read_text())


def _build(shift=0.0, assay="RNA"):
    cells = list(REF["cells"])
    obj = tc.create_truecell_object(sp.csc_matrix(np.asarray(REF["counts"], dtype=float)),
                                    feature_names=[g.replace("_", "-") for g in REF["genes"]],
                                    cell_names=cells)
    tc.normalize_data(obj)
    tc.scale_data(obj, features=obj.assays["RNA"].features())
    n = REF["n_one"]
    x = np.asarray(REF["x"], dtype=float) + np.where(np.arange(len(cells)) < n, 0.0, shift)
    coords = pd.DataFrame({"x": x, "y": REF["y"], "cell": cells})
    obj.images = create_fovs(coords, fov=np.where(np.arange(len(cells)) < n, "one", "two"),
                             assay=assay)
    return obj


@pytest.mark.parametrize("call", ["default", "one", "two"])
def test_each_call_gives_seurats_moransi_and_ranks(call):
    ref = pd.DataFrame(REF[call]).set_index("gene")
    res = tc.find_spatially_variable_features(
        _build(), method="moransi", image=None if call == "default" else call)
    np.testing.assert_allclose(res["moransi"].reindex(ref.index), ref["moransi"], rtol=1e-9, atol=1e-12)
    # Above the floor Seurat's p-values, and so its ranks, are random.
    at_floor = ref.index[ref["pval"] <= REF["p_floor"]]
    assert len(at_floor) >= 2 and "checker" in at_floor
    assert res.loc[at_floor, "moransi_rank"].tolist() == ref.loc[at_floor, "rank"].tolist()
    assert res["moransi_rank"].tolist() == list(range(1, len(res) + 1))


def test_the_default_does_not_depend_on_where_the_second_section_lies():
    near = tc.find_spatially_variable_features(_build(0.0), method="moransi")
    far = tc.find_spatially_variable_features(_build(10_000.0), method="moransi")
    pd.testing.assert_frame_equal(near, far)


def test_the_default_is_the_first_image_of_the_assay():
    obj = _build()
    obj.images["one"].assay = "other"
    two = tc.find_spatially_variable_features(_build(), method="moransi", image="two")
    pd.testing.assert_frame_equal(tc.find_spatially_variable_features(obj, method="moransi"), two)
    # No image names the assay: the first one, where Seurat stops.
    one = tc.find_spatially_variable_features(_build(), method="moransi", image="one")
    pd.testing.assert_frame_equal(
        tc.find_spatially_variable_features(_build(assay=""), method="moransi"), one)


def test_a_list_of_images_is_one_coordinate_frame():
    """For the fields of view of one section, which share their coordinates."""
    obj = _build(20.0)
    pooled = tc.find_spatially_variable_features(obj, method="moransi", image=["one", "two"])
    merged = _build(20.0)
    merged.images = create_fovs(
        merged.get_tissue_coordinates()[["x", "y", "cell"]], assay="RNA", default_name="all")
    pd.testing.assert_frame_equal(
        pooled, tc.find_spatially_variable_features(merged, method="moransi"))


def test_genes_with_the_same_score_keep_their_order():
    obj = _build()
    layer = obj.assays["RNA"]
    genes = layer.features()
    counts = np.asarray(REF["counts"], dtype=float)
    counts[genes.index("noise7")] = counts[genes.index("noise0")]
    twin = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=genes,
                                     cell_names=list(REF["cells"]))
    twin.images = obj.images
    res = tc.find_spatially_variable_features(twin, layer="counts", method="moransi")
    assert res.loc["noise7", "moransi_rank"] == res.loc["noise0", "moransi_rank"] + 1
