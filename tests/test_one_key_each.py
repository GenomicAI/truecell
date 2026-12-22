"""No two reductions or assays of an object have the same key (#406)."""
import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc


@pytest.fixture
def obj():
    rng = np.random.default_rng(3)
    counts = rng.poisson(rng.uniform(1, 9, (50, 1)), (50, 120)).astype(float)
    counts[:15, :60] *= 4
    o = tc.create_truecell_object(sp.csc_matrix(counts), min_cells=0, min_features=0,
                                  feature_names=[f"g{i}" for i in range(50)],
                                  cell_names=[f"c{i}" for i in range(120)])
    genes = o.get_assay().features()
    tc.normalize_data(o)
    o.get_assay().variable_features = genes
    tc.scale_data(o, features=genes)
    tc.run_pca(o, n_pcs=10, features=genes)
    return o


def test_a_key_that_is_taken_is_changed(obj):
    """Seurat 6.0.1: "Key 'PC_' taken, using 'pcb_' instead"."""
    genes = obj.get_assay().features()
    with pytest.warns(UserWarning, match="Key 'PC_' taken, using 'pcb_' instead") as got:
        tc.run_pca(obj, n_pcs=5, features=genes[:30], reduction_name="pc.B")
    assert got[0].filename == __file__
    assert obj.reductions["pc.B"].key == "pcb_" and obj.reductions["pca"].key == "PC_"
    got = obj.fetch_data(["PC_1", "pcb_1"])
    np.testing.assert_array_equal(got["PC_1"], obj.reductions["pca"].cell_embeddings[:, 0])
    np.testing.assert_array_equal(got["pcb_1"], obj.reductions["pc.B"].cell_embeddings[:, 0])


def test_running_again_under_the_same_name_keeps_the_key(obj, recwarn):
    tc.run_pca(obj, n_pcs=5, features=obj.get_assay().features())
    assert obj.reductions["pca"].key == "PC_"
    assert not [w for w in recwarn if "taken" in str(w.message)]


def test_an_assays_key_is_taken_too_and_so_may_the_name_be(obj):
    genes = obj.get_assay().features()
    with pytest.warns(UserWarning, match="Key 'rna_' taken, using 'new_' instead"):
        tc.run_pca(obj, n_pcs=5, features=genes, reduction_name="new", reduction_key="rna_")
    with pytest.warns(UserWarning, match="Key 'rna_' taken, using 'newx2_' instead"):
        tc.run_pca(obj, n_pcs=5, features=genes, reduction_name="ne.w", reduction_key="rna_")


def test_two_harmony_runs(obj):
    pytest.importorskip("harmonypy")
    obj.meta_data["batch"] = ["a", "b"] * 60
    tc.run_harmony(obj, group_by="batch")
    with pytest.warns(UserWarning, match="Key 'harmony_' taken, using 'h2_' instead"):
        tc.run_harmony(obj, group_by="batch", reduction_name="h2", theta=0)
    np.testing.assert_array_equal(
        obj.fetch_data(["h2_1"])["h2_1"], obj.reductions["h2"].cell_embeddings[:, 0])


def test_a_sketch_and_its_projection(obj):
    sketch = tc.sketch_data(obj, ncells=60)
    assert sketch.get_assay().key == "sketch_"
    np.testing.assert_array_equal(
        sketch.fetch_data(["sketch_g3"])["sketch_g3"], sketch.fetch_data(["g3"])["g3"])
    genes = sketch.get_assay().features()
    tc.scale_data(sketch, features=genes)
    tc.run_pca(sketch, n_pcs=10, features=genes)
    tc.project_data(obj, sketch, project_umap=False)
    assert obj.reductions["pca.full"].key == "pcafull_"
    np.testing.assert_array_equal(obj.fetch_data(["pcafull_2"])["pcafull_2"],
                                  obj.reductions["pca.full"].cell_embeddings[:, 1])
