"""merge keeps the first object's order of layers and assays (#190).

The shared layers, and the shared assays, were gathered in a set, so their
order after merge, and with it the default layer, changed with Python's hash
seed: the same script ended with counts, data or scale.data as the default
layer from one run to the next. Seurat's merge keeps the first object's layers
in order and the first object's default layer, checked in R 4.6.1 with Seurat
6.0.1 ("counts.1 counts.2 data.1 scale.data.1 data.2 scale.data.2", default
"counts.1 counts.2"; with the first object's default set to data, the merged
default is "data.1 data.2").
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = textwrap.dedent('''
    import json
    import numpy as np, scipy.sparse as sp, truecell as tc

    def toy(prefix, seed):
        rng = np.random.default_rng(seed)
        counts = sp.csc_matrix(rng.poisson(1.0, (60, 40)).astype(float))
        obj = tc.create_truecell_object(counts, feature_names=[f"g{i}" for i in range(60)],
                                        cell_names=[f"{prefix}{i}" for i in range(40)])
        adt = sp.csc_matrix(rng.poisson(5.0, (4, 40)).astype(float))
        for name in ("ADT", "HTO", "SCT2"):
            obj.assays[name] = tc.create_assay5_object(
                counts=adt, feature_names=[f"P{i}" for i in range(4)], cell_names=obj.cell_names())
        tc.normalize_data(obj)
        tc.find_variable_features(obj, nfeatures=30)
        tc.scale_data(obj)
        return obj

    m = toy("a", 0).merge(toy("b", 1))
    a = m.get_assay()
    print(json.dumps({"layers": list(a.layers), "default": a.default_layer,
                      "assays": list(m.assays)}))
''')


def _run(seed: int) -> dict:
    env = {**os.environ, "PYTHONHASHSEED": str(seed), "PYTHONPATH": str(ROOT)}
    out = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True,
                         text=True, check=True, cwd=ROOT)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_order_after_merge_is_the_first_objects_whatever_the_hash_seed():
    runs = [_run(seed) for seed in range(5, 13)]
    for run in runs:
        assert run == {"layers": ["counts", "data", "scale.data"], "default": "counts",
                       "assays": ["RNA", "ADT", "HTO", "SCT2"]}


def test_the_default_layer_is_the_first_objects():
    import numpy as np
    import scipy.sparse as sp

    import truecell as tc

    def obj(prefix):
        o = tc.create_truecell_object(sp.csc_matrix(np.ones((5, 4))),
                                      feature_names=[f"g{i}" for i in range(5)],
                                      cell_names=[f"{prefix}{i}" for i in range(4)])
        tc.normalize_data(o)
        o.get_assay().default_layer = "data"
        return o

    assert obj("a").merge(obj("b")).get_assay().default_layer == "data"


def test_the_default_is_named_not_counted():
    """A layer only the first assay has sits ahead of its default; the default
    must still be counts, named, not whatever sits at its position."""
    import numpy as np
    import scipy.sparse as sp

    import truecell as tc

    def obj(prefix, extra):
        layers = {"counts": sp.csc_matrix(np.ones((5, 4)))}
        if extra:
            layers = {"aaa": sp.csc_matrix(np.ones((5, 4))), **layers}
        layers["data"] = sp.csc_matrix(np.ones((5, 4)))
        assay = tc.Assay5(layers=layers, feature_names=[f"g{i}" for i in range(5)],
                          cell_names=[f"{prefix}{i}" for i in range(4)])
        assay.default_layer = "counts"
        return assay

    # A layer only the first assay has is dropped, with a warning (#189), and
    # the default stays the named layer rather than the one at its position.
    with pytest.warns(UserWarning, match="aaa"):
        merged = obj("a", True).merge(obj("b", False))
    assert list(merged.layers) == ["counts", "data"]
    assert merged.default_layer == "counts"
