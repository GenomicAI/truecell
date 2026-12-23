"""Where Seurat draws at random, truecell draws the same cells and genes.

Every expected number is Seurat 6.0.1's, on the counts `_counts` makes; `set.seed` was
the function's own. 5.5.1 gives the same, except the sketched leverage scores: it drew
each cell's bucket and sign in turn, where 6.0.1 draws all the buckets first.
"""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell
from truecell._r_random import RRandom
from truecell.module_score import _equal_count_bins


def _counts(zero=()):
    i, j = np.arange(1, 121)[:, None], np.arange(1, 91)[None, :]
    counts = ((i * i * 7 + j * 13 + i * j * j * 3) % 23) * ((i * 5 + j * j) % 4 < 2) * (i % 7 + 1)
    counts[list(zero), :] = 0
    return counts.astype(float)


def _object(zero=()):
    counts = _counts(zero)
    obj = truecell.create_truecell_object(
        sp.csc_matrix(counts), feature_names=[f"g{i}" for i in range(1, counts.shape[0] + 1)],
        cell_names=[f"c{i}" for i in range(1, counts.shape[1] + 1)], min_cells=0, min_features=0)
    truecell.normalize_data(obj)
    return obj


def _genes(*numbers):
    return [f"g{i}" for i in numbers]


def test_the_generator():
    rng = RRandom(7)                                             # c(rnorm(3), runif(2))
    np.testing.assert_allclose(
        rng.normals(3), [2.2872471613405234, -1.1967716822223493, -0.6942925104354587], rtol=1e-14)
    np.testing.assert_allclose(rng.uniforms(2), [0.34006235282868147, 0.97206250065937638])
    rng = RRandom(3)
    assert (rng.indices(5000, 8) + 1).tolist() == [2821, 3770, 652, 2923, 392, 788, 330, 2231]
    assert (rng.indices(2, 6) * 2 - 1).tolist() == [1, 1, 1, 1, -1, 1]
    assert (rng.indices(70000, 3) + 1).tolist() == [14956, 8453, 39305]
    assert (RRandom(4).choices([1 / 6, 2 / 3, 1 / 6], 12) - 1).tolist() == [
        0, 0, 0, 0, 1, 0, 1, -1, -1, 0, 1, 0]


def test_a_long_weighted_draw():
    rng, prob = RRandom(5), np.arange(1, 9001) % 97 + .5
    first, second = rng.sample_prob(prob, 3000) + 1, rng.sample_prob(prob, 3000) + 1
    assert first[:6].tolist() == [3869, 2576, 3810, 6871, 4844, 1895]
    assert second[-3:].tolist() == [1692, 7873, 6674]


def test_bins_are_cut_numbers():
    values = np.array([0, 0, 0, 0, 1, 1, 2, 3, 4, 5, 5, 6.])
    got = _equal_count_bins(values + RRandom(1).normals(12) / 1e30, 4)
    assert got.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]


def test_module_score():
    obj = _object()
    truecell.add_module_score(obj, [_genes(3, 50, 77), _genes(10, 11)], nbin=6, ctrl=8, name="p")
    np.testing.assert_allclose(obj.meta_data["p1"].to_numpy()[:5], [
        1.03659011288941, 0.120137491806537, 0.964343641055841, -0.0574222047752468,
        0.59359327108137], rtol=1e-11)
    np.testing.assert_allclose(obj.meta_data["p2"].to_numpy()[:5], [
        2.11185807114678, -1.53220787063706, 1.5152298153811, -1.65299285622867,
        1.74161648361254], rtol=1e-11)


@pytest.mark.parametrize("store", ["sparse", "dense", "lazy"])
def test_module_score_on_counts(store, tmp_path):
    """Counts tie: 120 genes have 16 different totals here. scipy's sparse mean multiplies
    by 1/90 before it adds, so tied genes had averages a last bit apart, went to other bins
    and drew other controls than Seurat's."""
    i, j = np.arange(1, 121)[:, None], np.arange(1, 91)[None, :]
    counts = np.maximum((i * i * 7 + j * 13 + i * j * j * 3) % 23 - 19, 0).astype(float)
    assert len(set(counts.sum(axis=1))) == 16
    obj = truecell.create_truecell_object(
        sp.csc_matrix(counts), feature_names=_genes(*range(1, 121)),
        cell_names=[f"c{k}" for k in range(1, 91)], min_cells=0, min_features=0)
    if store == "dense":
        obj.assays["RNA"].layers["counts"] = counts
    elif store == "lazy":
        obj.assays["RNA"].layers["counts"] = truecell.write_lazy_matrix(
            sp.csc_matrix(counts), tmp_path / "counts.lazy")
    truecell.add_module_score(obj, [_genes(3, 50, 77), _genes(10, 11)], nbin=6, ctrl=8,
                              name="p", layer="counts")
    np.testing.assert_allclose(obj.meta_data["p1"].to_numpy()[:8], [
        0.333333333333333, -0.285714285714286, 0.476190476190476, 0, 0, -0.19047619047619,
        0.19047619047619, -0.0952380952380952], atol=1e-14)
    np.testing.assert_allclose(obj.meta_data["p2"].to_numpy()[:8], [
        -0.25, 0, -0.4375, 0, 0.4375, 0.25, -0.125, -0.0625], atol=1e-14)


def test_module_score_on_a_split_layer_goes_on_drawing():
    obj = _object()
    obj.assays["RNA"] = obj.assays["RNA"].split_layers(["a", "b"] * 45)
    truecell.add_module_score(obj, [_genes(3, 50, 77), _genes(10, 11)], nbin=6, ctrl=8, name="p")
    np.testing.assert_allclose(obj.meta_data["p1"].to_numpy()[:6], [      # a, b, a, b, a, b
        0.1136459881760623, 0.0433772283346956, 0.0563896078367869, -0.1165952678415889,
        -0.3051911620283514, -0.0763037818653396], rtol=1e-11)
    np.testing.assert_allclose(obj.meta_data["p2"].to_numpy()[:6], [
        0.6149286947450525, 0, 0.0142379005695341, 0, 0.1752680864062084, 0], rtol=1e-11)


def test_no_seed_draws_differently_each_time():
    obj = _object()
    for name in ("p", "q"):
        truecell.add_module_score(obj, [_genes(3, 50, 77)], nbin=6, ctrl=8, name=name, seed=None)
    assert not np.allclose(obj.meta_data["p1"], obj.meta_data["q1"])
    obj.idents = ["a"] * 40 + ["b"] * 50
    assert len(truecell.find_markers(obj, ident_1="a", max_cells_per_ident=20, random_seed=None))


def test_a_weighted_draw_never_takes_a_weight_of_zero():
    with pytest.raises(ValueError, match="too few positive probabilities: 5 for a sample of 8"):
        RRandom(1).sample_prob([1.0] * 5 + [0.0] * 15, 8)
    assert set(RRandom(1).sample_prob([1.0] * 5 + [0.0] * 15, 5)) == set(range(5))


def test_jack_straw():
    obj = _object()
    every = obj.get_assay().features()
    truecell.scale_data(obj, features=every)
    truecell.run_pca(obj, n_pcs=5, features=every)
    js = truecell.jack_straw(obj, dims=4, num_replicate=6, prop_freq=.05)
    np.testing.assert_allclose(js.empirical_p_values[:3], np.array([
        0, .375, 1 / 3, .5, 0, 22 / 24, 19 / 24, 22 / 24, .875, 0, 13 / 24, 22 / 24,
    ]).reshape(3, 4), atol=1e-12)
    np.testing.assert_allclose(js.fake_reduction_scores[:4, 0], [
        0.0237341078155686, 0.00845077875869313, 0.0138925717602431, 0.0341166995070454],
        rtol=1e-9)


@pytest.mark.parametrize("order", [1, -1])
def test_sketched_leverage_in_the_layers_order(order):
    obj = _object()
    with pytest.warns(UserWarning, match="5 of the 20 genes do not vary"):
        scores = truecell.leverage_score(
            obj, features=_genes(*range(1, 21))[::order], nsketch=30)
    np.testing.assert_allclose(scores[:6], [
        30.6457952737194, 4.65128675347399, 3.57871812987155, 4.07952264094973,
        5.46562407636892, 4.28104565844835], rtol=1e-10)


def test_sketched_cells():
    obj = _object()
    with pytest.warns(UserWarning, match="do not vary"):
        sketch = truecell.sketch_data(obj, ncells=12, features=_genes(*range(1, 21)), nsketch=30)
    assert sketch.cell_names() == [f"c{i}" for i in (1, 3, 6, 29, 32, 39, 55, 61, 65, 67, 77, 78)]
    uniform = truecell.sketch_data(obj, ncells=12, method="Uniform", seed=5)
    assert uniform.cell_names() == [
        f"c{i}" for i in (10, 11, 20, 26, 27, 45, 49, 63, 65, 75, 84, 88)]


def test_markers_on_drawn_cells():
    obj = _object()
    obj.idents = pd.Categorical(["a", "a", "b"] * 30)
    genes = _genes(1, 3, 4, 5)
    got = truecell.find_markers(obj, "a", "b", max_cells_per_ident=20, logfc_threshold=0,
                                min_pct=0, features=genes)
    np.testing.assert_allclose(got.loc[genes, "p_val"], [
        0.864808357852215, 0.786755651138996, 0.786696812178033, 0.854786747877172], rtol=1e-10)
