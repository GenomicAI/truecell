"""How `layer_data` finds the rows and columns it was asked for (#213).

`fetch_data` hands every cell of the object to `Assay5.layer_data` on every
call, and the lookup was a `list.index` per name: quadratic in the number of
cells, 13 to 21 s per gene at 80,000 cells. The positions now come from one
pass over each span.

Pinned as a counted property rather than a time limit, for the reason
`test_module_score_performance.py` gives: a wall-clock threshold is flaky on a
loaded machine and does not say *why* it was slow, while the count of name
comparisons does. The layer's own names are the ones that count, so a
`list.index` walks past them one by one and the count grows with the square of
the cell count.
"""
import numpy as np
import scipy.sparse as sp

from truecell import create_assay5_object

N_GENES, N_CELLS = 10, 200


class _Counted(str):
    """A name that counts how often something is compared against it."""

    comparisons = 0

    def __eq__(self, other):
        _Counted.comparisons += 1
        return str.__eq__(self, other)

    def __hash__(self):
        return str.__hash__(self)

    def __ne__(self, other):
        return not self.__eq__(other)


def _assay():
    rng = np.random.default_rng(0)
    counts = sp.csc_matrix(rng.poisson(1.0, size=(N_GENES, N_CELLS)).astype(float))
    return create_assay5_object(
        counts=counts,
        feature_names=[f"g{i}" for i in range(N_GENES)],
        cell_names=[_Counted(f"c{j}") for j in range(N_CELLS)],
    )


def test_reading_every_cell_costs_a_pass_not_a_search_per_cell():
    assay = _assay()
    _Counted.comparisons = 0
    # Reversed, so the request is not the layer's own span and the positions
    # really are looked up.
    asked = [f"c{j}" for j in reversed(range(N_CELLS))]

    got = assay.layer_data("counts", cells=asked)

    # A dict lookup compares only on a hash collision; `list.index` compares
    # against every name it walks past, which averages half the list.
    assert _Counted.comparisons < 10 * N_CELLS, (
        f"{_Counted.comparisons} name comparisons for {N_CELLS} cells — "
        f"the lookup is still a search per name"
    )
    assert got.shape == (N_GENES, N_CELLS)


def test_the_whole_span_in_order_is_not_copied():
    """It selects nothing, so it comes back as the layer itself."""
    assay = _assay()
    full = assay.layer_data("counts")
    assert assay.layer_data("counts", cells=assay.cells("counts"),
                            features=assay.features("counts")) is full


def test_a_subset_and_a_reordered_request_still_select():
    assay = _assay()
    counts = assay.layer_data("counts")
    picked = assay.layer_data("counts", cells=["c5", "c0"], features=["g9", "g2"])
    np.testing.assert_array_equal(
        counts.toarray()[np.ix_([9, 2], [5, 0])], picked.toarray())
    # Repeated names give repeated columns, in the order asked.
    twice = assay.layer_data("counts", cells=["c3", "c3"])
    np.testing.assert_array_equal(twice.toarray(), counts[:, [3, 3]].toarray())


def test_a_name_the_layer_lacks_is_still_a_value_error():
    assay = _assay()
    try:
        assay.layer_data("counts", cells=["nope"])
    except ValueError as e:
        assert "not in list" in str(e)
    else:  # pragma: no cover
        raise AssertionError("a missing cell name was accepted")
