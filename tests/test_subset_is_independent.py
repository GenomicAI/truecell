"""Work on a subset leaves the object it came from as it was (#399)."""
import copy

import numpy as np
import pytest
from test_mixscape import _screen_object

import truecell as tc
from truecell.mixscape import calc_perturb_sig


def test_a_signature_on_the_subset_keeps_the_originals_neighbours():
    obj, _, _ = _screen_object()
    calc_perturb_sig(obj)
    before = copy.deepcopy(obj.misc)
    part = obj.subset(cells=obj.cell_names()[::2])
    calc_perturb_sig(part)
    was, now = (m["calc_perturb_sig"]["PRTB"]["neighbors"] for m in (before, obj.misc))
    assert was.keys() == now.keys()
    for group in was:
        for name in ("cells", "nt_cells", "index"):
            np.testing.assert_array_equal(was[group][name], now[group][name])


@pytest.mark.parametrize("use_v5", [True, False])
def test_no_record_is_shared(use_v5):
    counts = np.arange(1, 25.0).reshape(6, 4)
    obj = tc.create_truecell_object(counts, use_v5=use_v5, min_cells=0, min_features=0)
    obj.misc["a"] = {"b": [1]}
    obj.tools["a"] = {"b": np.zeros(2)}
    obj.get_assay().misc["a"] = {"b": {"c": 1}}
    part = obj.subset(cells=obj.cell_names()[:2])
    part.misc["a"]["b"].append(2)
    part.tools["a"]["b"][:] = 9
    part.get_assay().misc["a"]["b"]["c"] = 2
    assert obj.misc["a"] == {"b": [1]}
    assert obj.tools["a"]["b"].tolist() == [0, 0]
    assert obj.get_assay().misc["a"] == {"b": {"c": 1}}
