"""An assay stored in an object gets its own key (#409).

The keys are SeuratObject 5.4.0's for the same steps with ``obj[["ADT"]] <- assay``.
"""
import copy
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import truecell as tc

CELLS = [f"c{i}" for i in range(1, 5)]


def _assay(prefix, make=tc.create_assay5_object, cells=CELLS, **kwargs):
    return make(np.arange(1.0, 13).reshape(3, 4)[:, :len(cells)], cell_names=cells,
                feature_names=[f"{prefix}{i}" for i in range(1, 4)], **kwargs)


def _obj(assay="RNA"):
    return tc.create_truecell_object(
        np.arange(1.0, 13).reshape(3, 4), feature_names=["g1", "g2", "g3"], cell_names=CELLS,
        assay=assay, min_cells=0, min_features=0)


def _keys(obj):
    return {name: assay.key for name, assay in obj.assays.items()}


@pytest.mark.parametrize("make", [tc.create_assay5_object, tc.create_assay_object])
def test_an_assay_without_a_key_gets_one_from_its_name(make):
    obj = _obj()
    assay = _assay("p", make)
    assert assay.key == ""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        obj.assays["ADT"] = assay
        obj.assays["10x"] = _assay("t", make)
        obj.assays["ADT"] = _assay("p", make)            # again: the name's own key is free
    assert _keys(obj) == {"RNA": "rna_", "ADT": "adt_", "10x": "x10x_"}
    assert list(obj.fetch_data(["adt_p1"], layer="counts")["adt_p1"]) == [1, 2, 3, 4]


def test_a_key_that_is_taken_is_changed():
    obj = _obj()
    given = _assay("q", key="rna_")
    with pytest.warns(UserWarning, match="Key 'rna_' taken, using 'xy1_' instead") as got:
        obj.assays["X.y_1"] = given
    assert got[0].filename == __file__
    with pytest.warns(UserWarning, match="Key 'rna_' taken, using 'rna2_' instead"):
        obj.assays["RNA2"] = obj.assays["RNA"]
    assert _keys(obj) == {"RNA": "rna_", "X.y_1": "xy1_", "RNA2": "rna2_"}
    assert given.key == "rna_"                            # another object may hold it


def test_a_free_key_is_kept():
    obj = _obj()
    obj.assays["ADT"] = _assay("p", key="prot_")
    obj.assays["ADT"] = _assay("p", key="mine_")
    assert _keys(obj) == {"RNA": "rna_", "ADT": "mine_"}
    obj.assays["RNA"] = obj.assays["RNA"].split_layers(["a", "b"] * 2)
    assert _keys(obj)["RNA"] == "rna_"


def test_a_reductions_key_is_taken_too():
    obj = _obj()
    obj.reductions["pca"] = tc.DimReduc(np.eye(4)[:, :2], cell_names=CELLS, key="pca_")
    with pytest.warns(UserWarning, match="Key 'pca_' taken, using 'z_' instead"):
        obj.assays["Z"] = _assay("p", key="pca_")


@pytest.mark.parametrize("store", [
    lambda obj, new: obj.assays.update(new),
    lambda obj, new: [obj.assays.setdefault(*item) for item in new.items()],
    lambda obj, new: setattr(obj, "assays", {**obj.assays, **new}),
    lambda obj, new: obj.assays.__ior__(new),
])
def test_every_way_of_storing(store):
    obj = _obj()
    store(obj, {"ADT": _assay("p"), "HTO": _assay("h")})
    assert _keys(obj) == {"RNA": "rna_", "ADT": "adt_", "HTO": "hto_"}


def test_an_object_made_from_its_parts():
    parts = {"RNA": _assay("g", key="rna_"), "ADT": _assay("p", key="rna_")}
    with pytest.warns(UserWarning, match="Key 'rna_' taken, using 'adt_' instead"):
        obj = tc.Truecell(parts, pd.DataFrame(index=CELLS), "RNA")
    assert _keys(obj) == {"RNA": "rna_", "ADT": "adt_"}


@pytest.mark.parametrize("again", [
    copy.copy, copy.deepcopy, lambda obj: pickle.loads(pickle.dumps(obj)),
    lambda obj: obj.subset(cells=CELLS[:3]), lambda obj: obj.rename_cells(list("wxyz"))])
def test_a_copy_works_the_same(again):
    obj = _obj()
    obj.assays["ADT"] = _assay("p")
    new = again(obj)
    assert _keys(new) == {"RNA": "rna_", "ADT": "adt_"}
    new.assays["HTO"] = _assay("h", cells=new.cell_names())
    assert _keys(new)["HTO"] == "hto_"


def test_a_pickle_from_before_opens():
    """`assays` was a plain slot, and two assays in it could have one key."""
    obj = _obj()
    state = {name: getattr(obj, name) for name in tc.Truecell.__slots__ if name != "_assays"}
    state["assays"] = {"RNA": _assay("g", key="rna_"), "ADT": _assay("p", key="rna_")}
    old = tc.Truecell.__new__(tc.Truecell)
    assays = state.pop("assays")
    with pytest.warns(UserWarning, match="Key 'rna_' taken, using 'adt_' instead"):
        old.assays = assays
    for name, value in state.items():
        setattr(old, name, value)
    assert _keys(old) == {"RNA": "rna_", "ADT": "adt_"}


def test_an_assay_named_with_dots():
    """v3 stopped on the key made from such a name, and v5 kept one that is not valid."""
    assert _keys(_obj("my.RNA")) == {"my.RNA": "myrna_"}


@pytest.mark.parametrize("name", ["\u86cb\u767d", "\u00e9", "...", "_"])
def test_a_name_with_no_ascii_letter_or_digit(name):
    """truecell's own: Seurat's depends on the locale, is random, or it stops."""
    assert _keys(_obj(name)) == {name: "x_"}
    obj = _obj()
    obj.assays[name] = _assay("p")
    obj.assays[name + "-"] = _assay("q")
    with pytest.warns(UserWarning, match="Key 'rna_' taken, using 'xx3_' instead"):
        obj.assays[name + "+"] = _assay("r", key="rna_")
    assert list(_keys(obj).values()) == ["rna_", "x_", "xx2_", "xx3_"]


@pytest.mark.parametrize("put", [
    lambda obj, held: obj.misc.update(ref=held),
    lambda obj, held: obj.tools.update(ref={"deep": [held]}),
    lambda obj, held: obj.misc.update(ref=held.assays)])
def test_diet_with_an_object_inside(put):
    obj, held = _obj(), _obj("ADT")
    put(obj, held)
    slim = tc.diet_truecell(obj)
    ref = slim.misc.get("ref") or slim.tools["ref"]["deep"][0]
    assays = getattr(ref, "assays", ref)
    assert assays["ADT"].key == "adt_" and assays["ADT"] is not held.assays["ADT"]


def test_a_sketch_does_not_take_a_key_in_use():
    rng = np.random.default_rng(0)
    obj = tc.create_truecell_object(rng.poisson(3.0, (30, 60)).astype(float),
                                    feature_names=[f"g{i}" for i in range(30)],
                                    cell_names=[f"c{i}" for i in range(60)],
                                    min_cells=0, min_features=0)
    tc.normalize_data(obj)
    obj.assays["other"] = tc.create_assay5_object(
        np.ones((2, 60)), feature_names=["p1", "p2"], cell_names=obj.cell_names(), key="sketch_")
    with pytest.warns(UserWarning, match="Key 'sketch_' taken, using 'sketchx2_' instead"):
        sketch = tc.sketch_data(obj, ncells=20, method="Uniform")
    assert _keys(sketch) == {"other": "sketch_", "sketch": "sketchx2_"}
    named = tc.sketch_data(obj, ncells=20, method="Uniform", sketched_assay="mySketch")
    assert _keys(named)["mySketch"] == "mySketch_"         # Seurat keeps the case here
    assert "mySketch_g1" in named.fetch_data(["mySketch_g1"])
