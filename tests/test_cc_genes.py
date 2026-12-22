"""The bundled cell-cycle gene lists are Seurat's (#202).

``CC_GENES`` claimed to be Seurat's ``cc.genes.updated.2019`` but mixed the two
lists Seurat ships: its S list was ``cc.genes`` with MCM7 for MCM2, so it had
RPA2 and BRIP1 where the 2019 list has POLR1B and MRPL36, and three of its
symbols (MLF1IP, FAM64A, HN1) were names HGNC has since changed.

``tests/data/seurat_cc_genes.json`` holds both lists as Seurat 6.0.1 ships
them (``tests/data/make_seurat_cc_genes.R``).
"""
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import truecell
from truecell import module_score

REF = json.loads((Path(__file__).parent / "data" / "seurat_cc_genes.json").read_text())


@pytest.mark.parametrize(("ours", "theirs"), [
    ("CC_GENES_2016", "cc.genes"),
    ("CC_GENES_UPDATED_2019", "cc.genes.updated.2019"),
])
def test_each_list_is_seurats_in_seurats_order(ours, theirs):
    lists = getattr(module_score, ours)
    assert lists["s_genes"] == REF[theirs]["s.genes"]
    assert lists["g2m_genes"] == REF[theirs]["g2m.genes"]


def test_the_default_is_the_2019_list():
    assert truecell.CC_GENES is module_score.CC_GENES_UPDATED_2019


def test_the_lists_differ_where_seurats_do():
    old, new = module_score.CC_GENES_2016, module_score.CC_GENES_UPDATED_2019
    renamed = {"MLF1IP": "CENPU", "RPA2": "POLR1B", "BRIP1": "MRPL36",
               "FAM64A": "PIMREG", "HN1": "JPT1", "MCM2": "MCM7"}
    for key in ("s_genes", "g2m_genes"):
        assert len(old[key]) == len(new[key])
        swapped = [(a, b) for a, b in zip(old[key], new[key]) if a != b]
        assert all(renamed[a] == b for a, b in swapped)
    assert sum(a != b for k in old for a, b in zip(old[k], new[k])) == len(renamed)


def test_cell_cycle_scoring_defaults_to_the_2019_list(monkeypatch):
    seen = {}

    def fake(seurat, features, **kw):
        seen.update(features)
        raise StopIteration

    monkeypatch.setattr(module_score, "add_module_score", fake)
    # An object, as cell_cycle_scoring first checks the assay holds every cell (#304).
    obj = truecell.create_truecell_object(sp.csc_matrix(np.ones((2, 3))),
                                          feature_names=["a", "b"], cell_names=["c1", "c2", "c3"])
    truecell.normalize_data(obj)
    with pytest.raises(StopIteration):
        module_score.cell_cycle_scoring(obj)
    assert seen["S.Score"] == REF["cc.genes.updated.2019"]["s.genes"]
    assert seen["G2M.Score"] == REF["cc.genes.updated.2019"]["g2m.genes"]
