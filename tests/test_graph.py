import numpy as np
import pytest
import scipy.sparse as sp
from truecell import Graph, Neighbor
from truecell.graph import as_graph


@pytest.fixture
def simple_graph(cell_names):
    mat = sp.eye(20, format="csc")
    return Graph(matrix=mat, cell_names=cell_names)


def test_cells(simple_graph, cell_names):
    assert simple_graph.cells() == cell_names


def test_shape(simple_graph):
    assert simple_graph.shape == (20, 20)


def test_assay_used_default(simple_graph):
    assert simple_graph.default_assay() is None


def test_set_assay(simple_graph):
    simple_graph.set_default_assay("RNA")
    assert simple_graph.default_assay() == "RNA"


def test_as_graph_from_matrix(cell_names):
    mat = sp.eye(20, format="csc")
    g = as_graph(mat, cell_names=cell_names)
    assert isinstance(g, Graph)
    assert g.shape == (20, 20)


def test_as_neighbor(simple_graph):
    n = simple_graph.as_neighbor()
    assert isinstance(n, Neighbor)


def test_repr(simple_graph):
    assert "Graph" in repr(simple_graph)


def test_as_neighbor_puts_the_nearest_first():
    """Seurat's as.Neighbor on the same graph: equal values keep the cells' order, and a
    stored zero is an entry."""
    rows = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    cols = [0, 1, 2, 3, 1, 0, 2, 0, 1, 3, 2, 1]
    dist = [9, 1, 5, 2, 2, 0, 3, 1, 1, 0, 4, 2.5]
    graph = Graph(sp.csc_matrix((dist, (rows, cols)), shape=(4, 4)), cell_names=list("abcd"))
    nn = graph.as_neighbor()
    assert nn.nn_idx.tolist() == [[1, 2, 0], [0, 1, 3], [0, 1, 2], [3, 1, 2]]
    assert nn.nn_dist.tolist() == [[1, 5, 9], [0, 2, 2], [1, 1, 3], [0, 2.5, 4]]


def test_as_neighbor_refuses_cells_with_different_numbers_of_neighbours():
    """The short rows were filled up with cell 0 at distance 0."""
    graph = Graph(sp.csc_matrix(np.array([[1.0, 2, 0], [3, 4, 5], [0, 6, 7]])),
                  cell_names=["a", "b", "c"])
    with pytest.raises(ValueError, match="equal number of neighbors: 'a' has 2 and 'b' has 3"):
        graph.as_neighbor()
