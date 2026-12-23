"""Guards for parameters that used to be accepted and never read.

An AST sweep of `truecell/` for parameters never loaded in their own function
body turned up nine real cases after triage; these cover the user-facing ones.
The pattern they share with the `nn_name` defect that prompted the sweep is that
the docstring promised behaviour the code did not deliver, so each test drives
the parameter to a value where ignoring it gives a *different, wrong* answer.

R-derived expectations are marked "R:" and were read off a live Seurat 5.5.1
session, not from truecell's own output.
"""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell import DimReduc, create_truecell_object


# ---------------------------------------------------------------------------
# calc_n(margin)
# ---------------------------------------------------------------------------

_A = np.array([[1.0, 0.0, 2.0],
               [0.0, 0.0, 3.0],
               [4.0, 5.0, 0.0]])


@pytest.mark.parametrize("mat", [_A, sp.csc_matrix(_A), sp.csr_matrix(_A)],
                         ids=["dense", "csc", "csr"])
def test_calc_n_margin_selects_the_axis(mat):
    """`margin` was documented and ignored — margin=1 returned column results.

    R's `apply` convention: 1 is rows, 2 is columns. The fixture is deliberately
    not square in its answers (column sums are all 5, row sums are 3/3/9), so a
    function ignoring `margin` cannot accidentally agree on both.
    """
    from truecell._utils import calc_n

    ncount_c, nfeat_c = calc_n(mat, margin=2)
    ncount_r, nfeat_r = calc_n(mat, margin=1)

    assert np.array_equal(ncount_c, _A.sum(axis=0))
    assert np.array_equal(nfeat_c, (_A != 0).sum(axis=0))
    assert np.array_equal(ncount_r, _A.sum(axis=1))
    assert np.array_equal(nfeat_r, (_A != 0).sum(axis=1))
    # Anti-vacuity: the two margins must actually differ on this fixture.
    assert not np.array_equal(ncount_c, ncount_r)


def test_calc_n_margin_works_on_a_lazy_matrix(tmp_path):
    """The out-of-core path has its own branch, and must not densify to serve it."""
    from truecell import open_lazy_matrix, write_lazy_matrix
    from truecell._utils import calc_n

    path = tmp_path / "m"
    write_lazy_matrix(sp.csc_matrix(_A), str(path))
    lazy = open_lazy_matrix(str(path))

    assert np.array_equal(calc_n(lazy, margin=2)[0], _A.sum(axis=0))
    assert np.array_equal(calc_n(lazy, margin=1)[0], _A.sum(axis=1))
    assert np.array_equal(calc_n(lazy, margin=1)[1], (_A != 0).sum(axis=1))


def test_calc_n_rejects_a_margin_that_is_neither():
    from truecell._utils import calc_n

    with pytest.raises(ValueError, match="margin must be 1"):
        calc_n(_A, margin=0)


# ---------------------------------------------------------------------------
# DimReduc.features(projected)
# ---------------------------------------------------------------------------

def _dr(n_feat=6, n_proj=0):
    rng = np.random.default_rng(0)
    kw = {}
    if n_proj:
        kw = {"feature_loadings_projected": rng.normal(size=(n_proj, 3)),
              "feature_names_projected": [f"p{i}" for i in range(n_proj)]}
    return DimReduc(
        cell_embeddings=rng.normal(size=(10, 3)),
        cell_names=[f"c{i}" for i in range(10)],
        feature_loadings=rng.normal(size=(n_feat, 3)),
        feature_names=[f"g{i}" for i in range(n_feat)],
        **kw,
    )


def test_features_projected_is_empty_when_there_are_no_projected_loadings():
    """It used to claim N features for a 0-row matrix.

    R: `Features.DimReduc` returns `rownames(Loadings(projected = projected))`,
    and NULL when that is empty. truecell never populates projected loadings
    (there is no `ProjectDim`), so every reduction hit this.
    """
    dr = _dr()
    assert dr.loadings(projected=True).shape[0] == 0
    assert dr.features(projected=True) == []
    assert dr.features() == [f"g{i}" for i in range(6)]


def test_features_projected_reports_its_own_axis():
    """The projected axis is a different feature set, not the same one.

    `ProjectDim` scores every gene in the assay where the reduction itself was
    computed on the variable features, so the two lists differ in length and
    content — which is why one shared list could not have been right.
    """
    dr = _dr(n_feat=6, n_proj=9)
    assert dr.features(projected=True) == [f"p{i}" for i in range(9)]
    assert dr.features(projected=False) == [f"g{i}" for i in range(6)]
    assert len(dr.features(True)) != len(dr.features(False))


@pytest.mark.parametrize("projected", [False, True])
def test_features_follows_the_loadings_not_the_stored_names(projected):
    """Names without a matrix must report nothing — R reads `rownames(Loadings())`.

    The realistic case is a reduction that carries feature names but no loadings
    at all (UMAP, t-SNE). Without this the accessor would announce N features
    for a matrix with zero rows, which is the same inconsistency the projected
    side had. Both branches are covered because each has its own guard, and a
    fixture that only ever supplies loadings cannot tell either of them apart.
    """
    rng = np.random.default_rng(2)
    kw = {"feature_names_projected": ["p0", "p1"]} if projected else \
         {"feature_names": ["g0", "g1"]}
    dr = DimReduc(
        cell_embeddings=rng.normal(size=(6, 2)),
        cell_names=[f"c{i}" for i in range(6)],
        **kw,
    )
    assert dr.loadings(projected=projected).shape[0] == 0
    assert dr.features(projected=projected) == []


def test_set_loadings_can_name_the_projected_features():
    dr = _dr()
    rng = np.random.default_rng(1)
    dr.set_loadings(rng.normal(size=(4, 3)), projected=True,
                    feature_names=["a", "b", "c", "d"])
    assert dr.features(projected=True) == ["a", "b", "c", "d"]


def test_the_projected_axis_survives_subset_and_rename():
    dr = _dr(n_feat=6, n_proj=4)
    kept = dr.subset(cells=[f"c{i}" for i in range(5)])
    assert kept.features(projected=True) == [f"p{i}" for i in range(4)]
    renamed = dr.rename_cells([f"x{i}" for i in range(10)])
    assert renamed.features(projected=True) == [f"p{i}" for i in range(4)]


def test_the_generic_routes_projected_through(_generic_check=None):
    """`Features(dr, projected=True)` is the public path this reaches users by."""
    from truecell import generics

    dr = _dr(n_feat=6, n_proj=4)
    assert generics.features(dr, True) == [f"p{i}" for i in range(4)]
    assert generics.features(dr, False) == [f"g{i}" for i in range(6)]


# ---------------------------------------------------------------------------
# Truecell.reorder_ident(var)
# ---------------------------------------------------------------------------

@pytest.fixture
def four_idents():
    rng = np.random.default_rng(1)
    obj = create_truecell_object(
        sp.csc_matrix(rng.poisson(5.0, (60, 40)).astype(float)),
        assay="RNA", min_cells=0, min_features=0,
        feature_names=[f"g{i}" for i in range(60)],
        cell_names=[f"c{i}" for i in range(40)])
    obj.idents = ["A"] * 10 + ["B"] * 10 + ["C"] * 10 + ["D"] * 10
    # per-ident means A=3 B=2 C=4 D=1, so ascending order is D,B,A,C
    obj.meta_data["score"] = [3.0] * 10 + [2.0] * 10 + [4.0] * 10 + [1.0] * 10
    return obj


def test_reorder_ident_orders_by_the_variable(four_idents):
    """R: `ReorderIdent(o, var="score")` gives levels D,B,A,C on this fixture.

    The old signature was `reorder_ident(ident, order)` and never read `ident` —
    it just applied `order`. This is Seurat's function instead.
    """
    got = list(four_idents.reorder_ident("score").idents.categories)
    assert got == ["D", "B", "A", "C"]


def test_reorder_ident_reverse_actually_reverses(four_idents):
    """A deliberate divergence: R's `reverse` is a no-op.

    R applies `max(x)+1-x` to the values of an already-sorted named vector and
    reads `names()` off the result, which leaves the order untouched — verified
    on Seurat 5.5.1, which returns D,B,A,C either way. Replicating that would
    ship yet another argument that does nothing.
    """
    assert list(four_idents.reorder_ident("score", reverse=True).idents.categories) \
        == ["C", "A", "B", "D"]


def test_reorder_ident_honours_afxn(four_idents):
    """`afxn` picks the summary; a spread-out ident reorders under max but not mean."""
    obj = four_idents
    # One outlier in B, sized so its *mean* stays below A's (2.8 < 3) while its
    # *max* clears C's (10 > 4). Too large a value moves both and the test would
    # pass for the wrong reason.
    scores = list(obj.meta_data["score"])
    scores[10] = 10.0
    obj.meta_data["score"] = scores
    by_mean = list(obj.reorder_ident("score", afxn=np.mean).idents.categories)
    obj.idents = ["A"] * 10 + ["B"] * 10 + ["C"] * 10 + ["D"] * 10
    by_max = list(obj.reorder_ident("score", afxn=np.max).idents.categories)
    assert by_mean != by_max
    assert by_max[-1] == "B"


def test_reorder_ident_leaves_ties_in_their_order(four_idents):
    """Medians of a sparse gene are often all 0. R's sort() keeps the levels' order; here
    they went back to the alphabet's, or to any."""
    before = list(four_idents.idents.categories)[::-1]
    four_idents.idents = pd.Categorical(four_idents.idents.astype(str), categories=before)
    got = four_idents.reorder_ident("score", afxn=lambda x: 0.0).idents.categories
    assert list(got) == before


def test_reorder_ident_accepts_a_gene(four_idents):
    """R fetches `var` with FetchData, so a gene name works as well as metadata."""
    got = four_idents.reorder_ident("g0")
    assert set(got.idents.categories) == {"A", "B", "C", "D"}


def test_reorder_ident_keeps_every_cell_assigned(four_idents):
    """Levels missing from the summary would silently turn their cells into NaN."""
    out = four_idents.reorder_ident("score")
    assert not pd_isna(out.idents).any()
    assert set(map(str, out.idents)) == {"A", "B", "C", "D"}


def pd_isna(cat):
    import pandas as pd

    return pd.isna(pd.Categorical(cat))


# ---------------------------------------------------------------------------
# stitch_matrix is gone
# ---------------------------------------------------------------------------

def test_stitch_matrix_is_removed():
    """It had no callers, no tests, and ignored both of its name arguments —
    it `hstack`ed the blocks, where a real `StitchMatrix` aligns *by* the names."""
    import truecell._sparse as _sparse
    from truecell import generics

    assert not hasattr(_sparse, "stitch_matrix")
    assert not hasattr(generics, "stitch_matrix")


# ---------------------------------------------------------------------------
# seed handed to helpers that ignore it (#214)
# ---------------------------------------------------------------------------

def _load_tool():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "tools" / "find_dead_args.py"
    spec = importlib.util.spec_from_file_location("find_dead_args", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def _dead(findings):
    return {(f["func"], f["param"]): f["passed_to"] for f in findings}


_HAND_OFFS = '''
def _helper(x, seed=42):
    return x


def _reader(x, seed=42):
    return x + seed


def _middle(x, seed):
    return _helper(x, seed)


def _twice(x, seed=42):
    return x


def by_position(x, seed=42):
    return _helper(x, seed)


def by_keyword(x, seed=42):
    return _helper(x, seed=seed)


def two_levels(x, seed=42):
    return _middle(x, seed)


def one_reader_among_them(x, seed=42):
    return _helper(x, seed) + _reader(x, seed)


def read_here_too(x, seed=42):
    print(seed)
    return _helper(x, seed)


def through_an_attribute(x, seed=42):
    import mod
    return mod._helper(x, seed)


def to_a_name_defined_twice(x, seed=42):
    return _twice(x, seed)


def after_a_star(x, args, seed=42):
    return _helper(*args, seed)
'''


def test_find_dead_args_follows_a_parameter_into_helpers(tmp_path):
    """The sweep missed `find_neighbors(seed)`: it was read, but only to be handed
    to `_build_knn`, which never read it. A parameter that only reaches helpers
    that ignore it is as dead as one never read, through any number of helpers.
    """
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "mod.py").write_text(_HAND_OFFS)
    (pkg / "other.py").write_text("def _twice(x, seed=42):\n    return x\n")

    dead = _dead(_load_tool().scan(pkg))

    assert dead[("_helper", "seed")] == []
    assert dead[("by_position", "seed")] == ["_helper(seed)"]
    assert dead[("by_keyword", "seed")] == ["_helper(seed)"]
    assert dead[("_middle", "seed")] == ["_helper(seed)"]
    assert dead[("two_levels", "seed")] == ["_middle(seed)"]
    # Any real read keeps it alive: in the function, or in one of the helpers.
    # A helper reached through an attribute, defined twice, or at a position a
    # `*args` hides cannot be resolved, so the hand-off counts as a read.
    for func in ("_reader", "one_reader_among_them", "read_here_too",
                 "through_an_attribute", "to_a_name_defined_twice", "after_a_star"):
        assert (func, "seed") not in dead, func
    assert ("by_position", "x") not in dead


def test_find_dead_args_reports_the_seeds_that_do_nothing():
    """The four public functions of #214, each through the helper it hands `seed` to.

    `find_transfer_anchors` never read it at all, and was the one already reported.
    """
    dead = _dead(_load_tool().scan())

    # Which private helper each one reaches is left out on purpose, so that
    # renaming a helper does not fail an unrelated change.
    for func in ("find_neighbors", "find_integration_anchors",
                 "find_multi_modal_neighbors", "find_transfer_anchors"):
        assert (func, "seed") in dead, func
    # integrate_data's seed reaches run_pca, which uses it.
    assert ("integrate_data", "seed") not in dead


def _toy(n_cells=120, n_genes=300, prefix="c", seed=0):
    import pandas as pd

    rng = np.random.default_rng(seed)
    kind = np.arange(n_cells) % 3
    mean = np.random.default_rng(1).gamma(0.6, 1.2, n_genes) + 0.05
    mean = mean[:, None] * np.where(np.arange(n_genes)[:, None] // 40 == kind, 4.0, 1.0)
    obj = create_truecell_object(
        sp.csc_matrix(rng.poisson(mean).astype(float)),
        feature_names=[f"g{i}" for i in range(n_genes)],
        cell_names=[f"{prefix}{i}" for i in range(n_cells)])
    obj.meta_data["type"] = np.array(["A", "B", "C"])[kind]
    obj.idents = pd.Categorical(obj.meta_data["type"])
    tc.normalize_data(obj)
    tc.find_variable_features(obj, nfeatures=150)
    tc.scale_data(obj)
    tc.run_pca(obj, n_pcs=15)
    return obj


def test_seed_has_no_effect_where_the_docstrings_say_so():
    """What the docstrings now say: every seed gives the same result."""
    obj = _toy()
    graphs = []
    for seed in (1, 2):
        tc.find_neighbors(obj, dims=range(10), seed=seed)
        graphs.append(obj.graphs["RNA_snn"].toarray())
    assert np.array_equal(graphs[0], graphs[1])

    ref, query = _toy(prefix="r", seed=3), _toy(prefix="q", seed=4)
    for reduction in ("cca", "rpca"):
        a, b = (tc.find_integration_anchors(
            [ref, query], anchor_features=100, reduction=reduction, dims=10,
            k_filter=50, k_score=20, seed=seed).anchors for seed in (1, 2))
        assert len(a) and a.equals(b), reduction
    a, b = (tc.find_transfer_anchors(ref, query, dims=10, k_score=20, seed=seed).anchors
            for seed in (1, 2))
    assert len(a) and a.equals(b)
