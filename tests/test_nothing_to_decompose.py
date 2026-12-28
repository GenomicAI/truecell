"""Input that holds nothing to work with stops with the reason (#479, #481).

Seurat 6.0.1 stops on each of these calls, mostly with irlba's "starting vector near the
null space".
"""
import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc
from truecell.graph import Graph

EMPTY = [f"g{i}" for i in range(60)]


def _object(prefix="c", seed=0, dense=False):
    x = np.random.default_rng(seed).poisson(1.0, (150, 200)).astype(float)
    x[:60] = 0
    o = tc.create_truecell_object(sp.csc_matrix(x), feature_names=[f"g{i}" for i in range(150)],
                                  cell_names=[f"{prefix}{i}" for i in range(200)])
    tc.normalize_data(o)
    if dense:
        o.assays["RNA"].layers["data"] = o.assays["RNA"].layers["data"].toarray()
    return o


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("nsketch", [50, 5000])          # Seurat's two branches
def test_leverage_score_of_genes_without_counts(nsketch, dense):
    with pytest.raises(ValueError, match=r"the 60 feature\(s\) are 0 in every cell"):
        tc.leverage_score(_object(dense=dense), features=EMPTY, nsketch=nsketch)


def test_leverage_score_of_one_gene():
    with pytest.raises(ValueError, match=r"1 feature\(s\) and 200 cell\(s\): at least two"):
        tc.leverage_score(_object(), features="g99")


def test_genes_without_counts_among_others_are_no_reason_to_stop():
    o = _object()
    scores = tc.leverage_score(o, features=o.feature_names())
    np.testing.assert_allclose(scores, tc.leverage_score(o, features=o.feature_names()[60:]))


@pytest.mark.parametrize("features", [[f"g{i}" for i in range(100, 106)], None])
def test_run_spca_on_a_graph_without_edges(features):
    o = _object()
    tc.scale_data(o, features=o.feature_names())
    o.graphs["empty"] = Graph(matrix=sp.csc_matrix((200, 200)), cell_names=o.cell_names(),
                              assay_used="RNA")
    with pytest.raises(ValueError, match="graph 'empty' has no edges"):
        tc.run_spca(o, graph="empty", features=features or o.feature_names(), npcs=5)
    assert "spca" not in o.reductions


def test_integration_anchors_on_genes_without_counts():
    with pytest.raises(ValueError, match="None of the 60 anchor features varies"):
        tc.find_integration_anchors([_object("a", 0), _object("b", 1)], anchor_features=EMPTY,
                                    dims=5)
