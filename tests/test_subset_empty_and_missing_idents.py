"""subset stops on an empty selection and keeps missing identities missing (#261).

An empty selection returned an object with no cells, which then failed later and
less clearly; Seurat's subset stops with "No cells found". A cell with no
identity came out of a subset with the real level "nan", which which_cells could
then select although it cannot on the object itself; in R the identity stays NA
and ``WhichCells(idents = NA)`` stops.

Reference (Seurat 6.0.1, SeuratObject 5.4.0), on ten cells c1..c10 with
identities A A B B NA C C A B NA (levels C, A, B)::

    subset(x, cells = c("c1", "c3", "c5", "c10"))  # Idents: A B NA NA; levels A B
    subset(x, idents = character(0))                # "No cells found"
    subset(x, cells = "c3", idents = "A")           # "No cells found"
    subset(x, cells = character(0))                 # "No cells found"
    x[, character(0)]                               # "No cells found"
    WhichCells(s, idents = NA)                      # "Cannot find the following
                                                    #  identities in the object: NA"
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import truecell as tc

CELLS = [f"c{i}" for i in range(1, 11)]


@pytest.fixture
def obj():
    rng = np.random.default_rng(1)
    o = tc.create_truecell_object(
        sp.csc_matrix(rng.poisson(3.0, (6, 10)).astype(float)),
        feature_names=[f"g{i}" for i in range(1, 7)], cell_names=CELLS)
    o.idents = pd.Categorical(["A", "A", "B", "B", None, "C", "C", "A", "B", None],
                              categories=["C", "A", "B"])
    return o


@pytest.mark.parametrize("call", [
    lambda o: o.subset(idents=[]),
    lambda o: o.subset(cells=["c3"], idents="A"),
    lambda o: o.subset(cells=[]),
    lambda o: o[[]],
])
def test_an_empty_selection_stops_subset(obj, call):
    with pytest.raises(ValueError, match="^No cells found$"):
        call(obj)


def test_a_cell_with_no_identity_stays_missing_after_a_subset(obj):
    sub = obj.subset(cells=["c1", "c3", "c5", "c10"])
    idents = pd.Categorical(sub.idents)
    # R: Idents A B NA NA, levels A B.
    assert list(idents.categories) == ["A", "B"]
    assert list(idents.isna()) == [False, False, True, True]
    assert list(idents[:2]) == ["A", "B"]
    assert "nan" not in idents.categories


def test_a_missing_identity_cannot_be_selected_after_a_subset_either(obj):
    with pytest.raises(KeyError, match="nan"):
        obj.which_cells(ident="nan")
    sub = obj.subset(cells=["c1", "c5", "c10"])
    with pytest.raises(KeyError, match="nan"):
        sub.which_cells(ident="nan")
    # And a second subset still finds the cells by name, identity still missing.
    again = sub.subset(cells=["c5", "c10"])
    assert again.cell_names() == ["c5", "c10"]
    assert pd.Categorical(again.idents).isna().all()


def test_a_selection_by_identity_leaves_the_missing_ones_out(obj):
    # R: subset(x, idents = c("A", "B")) keeps c1 c2 c3 c4 c8 c9, levels A B.
    sub = obj.subset(idents=["A", "B"])
    assert sub.cell_names() == ["c1", "c2", "c3", "c4", "c8", "c9"]
    assert list(pd.Categorical(sub.idents).categories) == ["A", "B"]
