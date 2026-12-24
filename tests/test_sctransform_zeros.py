"""sctransform can turn a raw count of 0 into a count (#470).

The correction to the median depth gives a cell of a shallow sample the counts the model
expects at that depth, also for a gene none of the sample's cells had a read of. Seurat does
the same, so the default stays, with a warning that names the genes. ``keep_zeros=True``
keeps the zeros, in ``prep_sct_find_markers`` too.
"""
import functools
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.sctransform import _warn_zeros_filled

CELLS, GENES = 80, 300


def _example(seed=1, scale=1.0, cells=CELLS, genes=GENES):
    """As many shallow cells as deep ones. The first 20 genes have no read in the shallow
    cells and 12 a cell in the deep ones. The issue has 300 cells of each and 800 genes."""
    rng = np.random.default_rng(seed)
    mean = np.random.default_rng(99).gamma(0.5, 1.2, (genes, 1)) * scale
    depth = np.r_[rng.uniform(0.25, 0.5, cells), rng.uniform(1.5, 2.5, cells)]
    x = rng.poisson(mean * depth)
    x[:20, :cells] = 0
    x[:20, cells:] = rng.poisson(12, (20, cells))
    return x


def _object(x, prefix="c"):
    return tc.create_truecell_object(
        sp.csc_matrix(x), feature_names=[f"g{i}" for i in range(x.shape[0])],
        cell_names=[f"{prefix}{i}" for i in range(x.shape[1])])


def _layer(obj, layer="counts", assay="SCT"):
    a = obj.assays[assay]
    return pd.DataFrame(a.layer_data(layer).toarray(), index=a.features(layer),
                        columns=a.cells(layer))


def _raw_like(obj, table):
    return _layer(obj, assay="RNA").loc[table.index, table.columns]


def _messages(run):
    """The warnings about zeros that ``run`` gives, at a line of this file."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run()
    caught = [w for w in caught if "no read of the gene" in str(w.message)]
    assert all(w.filename == __file__ for w in caught)
    return [str(w.message) for w in caught]


@pytest.fixture(scope="module")
def example():
    x = _example(cells=300, genes=800)
    default, kept = _object(x), _object(x)
    said = _messages(lambda: tc.sctransform(default))
    silent = _messages(lambda: tc.sctransform(kept, keep_zeros=True))
    return default, said, kept, silent


def test_the_default_is_the_models_counts_as_before_with_a_warning(example):
    """Every corrected count is recomputed here from the stored model, zeros included."""
    obj, said, _, _ = example
    counts, raw = _layer(obj), _raw_like(obj, _layer(obj))
    shallow = counts.columns[:300]
    absent = [f"g{i}" for i in range(20)]
    assert raw.loc[absent, shallow].to_numpy().sum() == 0
    assert (counts.loc[absent, shallow].to_numpy() > 0).all()

    model = obj.assays["SCT"].misc["SCTModel.list"]["model1"]
    assert "keep_zeros" not in model
    fit = model["feature_attributes"]
    depth = model["cell_attributes"]["log_umi"].to_numpy()
    b0, b1, theta = (fit[[c]].to_numpy() for c in ("(Intercept)", "log_umi", "theta"))
    there, common = np.exp(b0 + b1 * depth), np.exp(b0 + b1 * np.median(depth))
    residual = (raw - there) / np.sqrt(np.maximum(there + there ** 2 / theta,
                                                  model["min_variance"]))
    want = np.maximum(np.rint(common + residual * np.sqrt(common + common ** 2 / theta)), 0)
    np.testing.assert_array_equal(counts, want)
    np.testing.assert_allclose(_layer(obj, "data"), np.log1p(want), rtol=1e-15)

    filled = ((raw == 0) & (counts > 0)).sum(axis=1)
    listed = int((filled >= 60).sum())                         # 10 % of the 600 cells
    assert listed > 20
    assert len(said) == 1
    assert said[0].startswith("sctransform gave counts to cells with no read of the gene, for "
                              f"{listed} genes in 10% or more of the cells: g0 (50% of the 600 "
                              "cells), g1 (50% of the 600 cells), ")
    assert "keep_zeros=True" in said[0]


def test_keep_zeros_changes_the_raw_zeros_and_nothing_else(example):
    default, _, kept, silent = example
    assert silent == []
    raw = _raw_like(kept, _layer(kept))
    for layer in ("counts", "data"):
        before, after = _layer(default, layer), _layer(kept, layer)
        assert (after.to_numpy()[raw.to_numpy() == 0] == 0).all()
        pd.testing.assert_frame_equal(after, before.where(raw != 0, 0.0))
    assert kept.assays["SCT"].layers["counts"].data.all()          # none stored as a 0
    pd.testing.assert_frame_equal(_layer(kept, "scale.data"), _layer(default, "scale.data"))
    a, b = kept.assays["SCT"], default.assays["SCT"]
    assert a.variable_features == b.variable_features
    pd.testing.assert_frame_equal(a.meta_data, b.meta_data)


def test_sample_col_finds_a_shallow_sample_among_many_cells():
    """15 shallow cells of 175 are 9 % of all cells, and every cell of their sample."""
    x = np.hstack([_example()[:, CELLS - 15:], _example(seed=2)[:, CELLS:]])
    obj = _object(x)
    obj.meta_data["sample"] = ["small"] * 15 + ["big"] * 2 * CELLS
    assert _messages(lambda: tc.sctransform(obj)) == []
    before = _layer(obj)
    obj.active_assay = "RNA"
    said = _messages(lambda: tc.sctransform(obj, sample_col="sample"))
    assert len(said) == 1 and "g0 (100% of the 15 cells of 'small')" in said[0]
    assert "'big'" not in said[0] and "10% or more of the cells of a sample" in said[0]
    pd.testing.assert_frame_equal(_layer(obj), before)             # it only reports


def test_the_samples_are_those_of_the_assays_own_cells():
    """The assay lacks the object's first 30 cells and holds the others back to front."""
    x = np.hstack([_example(seed=2)[:, CELLS:], _example(seed=3)[:, CELLS:],
                   _example()[:, CELLS - 15:]])
    obj = _object(x)
    cells = obj.cell_names()
    obj.meta_data["sample"] = [0.5] * 2 * CELLS + [2.0] * 15 + [None] * CELLS
    obj.assays["ADT"] = obj.assays["RNA"]
    held = np.arange(30, len(cells))[::-1]
    obj.assays["RNA"] = tc.create_assay5_object(
        sp.csc_matrix(x[:, held]).astype(float), feature_names=obj.feature_names(),
        cell_names=[cells[i] for i in held])
    said = _messages(lambda: tc.sctransform(obj, sample_col="sample"))
    assert len(said) == 1 and "g0 (100% of the 15 cells of '2')" in said[0]
    assert "'0.5'" not in said[0]
    obj.meta_data["sample"] = obj.meta_data["sample"].map({0.5: 2.0, 2.0: 0.5})
    obj.active_assay = "RNA"
    again = _messages(lambda: tc.sctransform(obj, sample_col="sample"))
    assert again == [said[0].replace("'2'", "'0.5'")]


def test_which_genes_the_warning_names():
    """10 % of the cells is enough and 9 cells are not; the first five are named."""
    def said(filled, sizes, **options):
        filled = np.array(filled)
        genes = [f"g{i}" for i in range(len(filled))]
        return _messages(lambda: _warn_zeros_filled("f", filled, genes, np.array(sizes),
                                                    **options))

    assert said([[9], [0]], [10]) == [] and said([[19]], [200]) == []
    one, = said([[10], [9]], [100])
    assert "for 1 gene in 10% or more of the cells: g0 (10% of the 100 cells). " in one
    five, = said([[20], [50], [30], [30], [40]], [100])
    assert ("for 5 genes in 10% or more of the cells: g1 (50% of the 100 cells), g4 (40% of "
            "the 100 cells), g2 (30% of the 100 cells), g3 (30% of the 100 cells), g0 (20% of "
            "the 100 cells). ") in five
    six, = said([[20], [50], [30], [30], [40], [15]], [100])
    assert "for 6 genes" in six and "g0 (20% of the 100 cells) and 1 more. " in six and "g5" not in six
    assert said([[6, 6]], [20, 20], samples=["a", "b"]) == []       # not 10 in one sample
    two, = said([[10, 12]], [100, 20], samples=["a", "b"], kind="model")
    assert "10% or more of the cells of a model: g0 (60% of the 20 cells of 'b'). " in two


def test_a_few_cells_or_a_cell_of_no_sample_do_not_set_the_warning_off():
    obj = _object(_example()[:, CELLS - 9:])
    obj.meta_data["sample"] = ["tiny"] * 9 + ["big"] * CELLS
    assert _messages(lambda: tc.sctransform(obj, sample_col="sample")) == []
    obj = _object(_example())
    obj.meta_data["sample"] = [None] * CELLS + ["deep"] * CELLS
    assert _messages(lambda: tc.sctransform(obj, sample_col="sample")) == []


def test_sex_linked_genes_across_donors_of_both_sexes():
    """XIST is read in the women only and RPS4Y1 in the men only. The donors sequenced
    deeply keep that; in the shallow ones the correction gives each sex the other's gene."""
    rng = np.random.default_rng(3)
    n = 60
    donors = {"woman_deep": (2.0, True), "man_deep": (2.0, False),
              "woman_shallow": (0.35, True), "man_shallow": (0.35, False)}
    mean = np.random.default_rng(99).gamma(0.5, 1.2, (GENES, 1))
    blocks = []
    for depth, woman in donors.values():
        block = rng.poisson(mean * depth * rng.uniform(0.8, 1.2, n))
        block[0] = rng.poisson(12 * depth, n) if woman else 0
        block[1] = 0 if woman else rng.poisson(12 * depth, n)
        blocks.append(block)
    x = np.hstack(blocks)
    names = ["XIST", "RPS4Y1", *(f"g{i}" for i in range(2, GENES))]

    def run(**options):
        obj = tc.create_truecell_object(sp.csc_matrix(x), feature_names=names,
                                        cell_names=[f"c{i}" for i in range(x.shape[1])])
        obj.meta_data["donor"] = np.repeat(list(donors), n)
        said = _messages(lambda: tc.sctransform(obj, sample_col="donor", **options))
        seen = (_layer(obj).loc[["XIST", "RPS4Y1"]] > 0).T.groupby(
            obj.meta_data["donor"].to_numpy()).mean()
        return obj, said, seen

    obj, said, seen = run()
    assert seen.loc["man_deep", "XIST"] == 0 and seen.loc["woman_deep", "RPS4Y1"] == 0
    assert seen.loc["man_shallow", "XIST"] > 0.9 and seen.loc["woman_shallow", "RPS4Y1"] > 0.9
    assert len(said) == 1
    assert "of 'man_shallow'" in said[0] and "of 'woman_shallow'" in said[0]
    kept, said, zeros = run(keep_zeros=True)
    assert said == []
    assert zeros.loc[["man_shallow", "man_deep"], "XIST"].eq(0).all()
    assert zeros.loc[["woman_shallow", "woman_deep"], "RPS4Y1"].eq(0).all()
    women = kept.cell_names()[:n]                       # where the gene was read, no change
    pd.testing.assert_series_equal(_layer(kept).loc["XIST", women], _layer(obj).loc["XIST", women])


def test_sample_col_is_checked_before_anything_is_fitted():
    obj = _object(_example())
    with pytest.raises(KeyError, match="sample_col 'donor' not found"):
        tc.sctransform(obj, sample_col="donor")
    obj.meta_data["donor"] = None
    with pytest.raises(ValueError, match="'donor' has no value in any cell"):
        tc.sctransform(obj, sample_col="donor")
    assert list(obj.assays) == ["RNA"]


# ---------------------------------------------------------------------------
# prep_sct_find_markers
# ---------------------------------------------------------------------------

@functools.cache
def _part(prefix, keep):
    seed, scale = {"a": (1, 1.0), "b": (2, 1.4)}[prefix]
    part = _object(_example(seed, scale), prefix)
    _messages(lambda: tc.sctransform(part, keep_zeros=keep))
    return part


def _merged(first, second):
    """Two samples with different median depths, each with its own ``keep_zeros``."""
    return _part("a", first).merge(_part("b", second))


def _zeros_filled(obj):
    """Per sample, how many raw zeros have a count above 0 in the SCT assay."""
    counts = _layer(obj)
    filled = ((_raw_like(obj, counts) == 0) & (counts > 0)).sum()
    return [int(filled[[c.startswith(p) for c in filled.index]].sum()) for p in "ab"]


@pytest.mark.parametrize("first, second", [(False, False), (True, True), (False, True)])
def test_prep_keeps_the_zeros_of_the_samples_that_kept_them(first, second):
    obj, default = _merged(first, second), _merged(False, False)
    said = _messages(lambda: tc.prep_sct_find_markers(obj, verbose=False))
    gained = (_raw_like(obj, _layer(obj)) == 0) & (_layer(obj) > 0)
    a, b = _zeros_filled(obj)
    assert (a == 0) is first and (b == 0) is second
    kept_by = {"model1": first, "model1.1": second}
    assert len(said) == sum(not kept for kept in kept_by.values())
    for message, name in zip(said, [n for n, kept in kept_by.items() if not kept], strict=True):
        assert message.startswith("prep_sct_find_markers gave counts to cells")
        own = [c.startswith("a" if name == "model1" else "b") for c in gained.columns]
        share = gained.loc[:, own].mean(axis=1).max()              # of the model's own cells
        assert f"of the cells of a model: g0 ({share:.0%} of the 160 cells of {name!r})" in message

    # The other values are those of a run without the option.
    _messages(lambda: tc.prep_sct_find_markers(default, verbose=False))
    raw, want = _raw_like(obj, _layer(obj)), _layer(default)
    keep = np.array([first if c.startswith("a") else second for c in want.columns])
    want = want.mask((raw == 0) & keep[None, :], 0.0)
    pd.testing.assert_frame_equal(_layer(obj), want)
    np.testing.assert_allclose(_layer(obj, "data"), np.log1p(want), rtol=1e-15)


def test_the_option_outlives_a_file_a_subset_and_a_second_prep(tmp_path):
    ad = pytest.importorskip("anndata")
    from truecell.compat.anndata import as_anndata, from_anndata

    obj = _merged(True, True)
    as_anndata(obj).write_h5ad(tmp_path / "x.h5ad")
    back = from_anndata(ad.read_h5ad(tmp_path / "x.h5ad"))
    models = back.assays["SCT"].misc["SCTModel.list"]
    assert [bool(m["keep_zeros"]) for m in models.values()] == [True, True]

    tc.prep_sct_find_markers(obj, verbose=False)
    # Without its shallowest cells the depth changes, so the counts are corrected again.
    deep = obj.subset(cells=[c for c in obj.cell_names() if int(c[1:]) >= 40])
    assert _messages(lambda: tc.prep_sct_find_markers(deep, verbose=False)) == []
    assert _zeros_filled(deep) == [0, 0]
    assert not np.array_equal(_layer(deep), _layer(obj)[deep.cell_names()])
