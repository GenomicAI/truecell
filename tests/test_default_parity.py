"""Every default a ported function shares with Seurat must match Seurat's, or say why not.

`tools/compare_defaults.py` does the comparison. This runs it against
`tests/data/seurat_formals.json`, which `python tools/compare_defaults.py
--refresh` dumps from a live Seurat, so nothing here needs R.

`find_markers` shipped Seurat 4's thresholds for months after Seurat 5 changed
them, and it was the second such miss to be found by accident. A default reads
correctly in a diff and nobody re-derives it; this is the check that does.
"""
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "compare_defaults", ROOT / "tools" / "compare_defaults.py")
cd = importlib.util.module_from_spec(_spec)
# Registered before it runs: `@dataclass` resolves the module's annotations
# through sys.modules, and a module loaded from a path is not in it otherwise.
sys.modules[_spec.name] = cd
_spec.loader.exec_module(cd)


@pytest.fixture(scope="module")
def reference():
    return cd.load_reference()


@pytest.fixture(scope="module")
def comparison(reference):
    return cd.compare(reference)


def test_the_reference_is_the_seurat_the_port_targets(reference):
    versions = reference["versions"]
    assert (versions["Seurat"], versions["SeuratObject"]) == ("6.0.1", "5.4.0")


def test_every_mapped_function_exists_on_both_sides(reference):
    assert cd.missing_functions(reference) == []


def test_no_default_differs_from_seurats_without_a_reason(comparison):
    mismatches, _ = comparison
    unexplained = cd.unexplained(mismatches)
    assert not unexplained, (
        "defaults that differ from Seurat's with no reason written down — fix the "
        "default, or add an entry to tools/compare_defaults.py saying why:\n"
        + "\n".join(f"  {m}" for m in unexplained))


def test_no_listed_reason_outlives_the_difference_it_explains(comparison):
    mismatches, _ = comparison
    stale = cd.stale(mismatches)
    assert not stale, f"entries that no longer describe a live difference, delete them: {stale}"


def test_every_reason_says_something():
    for key, why in {**cd.EQUIVALENT, **cd.KNOWN_DIVERGENCES, **cd.UNEVALUATED}.items():
        assert len(why) > 30, f"{key}: a reason has to be a reason"
    for function, args in cd.load_not_ported().items():
        for argument, why in args.items():
            assert why is None or len(why) > 30, f"{function}({argument}): a reason has to be a reason"


def test_every_default_not_evaluated_is_named(comparison):
    """A default written as an expression is skipped, so it must say what it is (#217)."""
    _, stats = comparison
    unlisted = cd.unlisted_unevaluated(stats)
    assert not unlisted, (
        "Seurat defaults this does not evaluate, not named in UNEVALUATED in "
        "tools/compare_defaults.py; teach r_value() to read them, or say what they are:\n"
        + "\n".join(f"  {f}({a}): Seurat {r}, truecell {py}" for f, a, r, py in unlisted))
    assert not cd.stale_unevaluated(stats), "UNEVALUATED entries that are evaluated now"


def test_every_seurat_argument_without_a_counterpart_is_recorded(reference, comparison):
    """An argument with no truecell parameter has no default to compare, so it must be
    on record (#217): mapped in FUNCTION_RENAMES, or listed in
    tests/data/seurat_arguments_not_ported.json. One that truecell has since ported
    fails too until its line goes: left in place, it would hide a later rename of
    the parameter, as the old name would still be on the list."""
    _, stats = comparison
    changes = cd.not_ported_changes(reference, stats, cd.load_not_ported())
    assert not changes["new"], (
        "Seurat arguments with no truecell parameter and no record; map each in "
        "FUNCTION_RENAMES, or run python tools/compare_defaults.py --write-not-ported:\n"
        + "\n".join(f"  {f}({a})" for f, a in changes["new"]))
    assert not changes["unknown"], f"listed, but Seurat has no such argument: {changes['unknown']}"
    assert not changes["ported"], (
        "listed as not ported, but truecell has the parameter now; run python "
        "tools/compare_defaults.py --write-not-ported to remove them:\n"
        + "\n".join(f"  {f}({a})" for f, a in changes["ported"]))


def test_no_two_seurat_arguments_land_on_one_parameter(comparison):
    """A rename that lands on another formal's truecell name leaves one of the two
    unread. Only a global alias beside its formal (`slot` beside `layer`) may."""
    _, stats = comparison
    assert stats["collisions"] == []


def test_every_mapped_r_function_declares_its_arguments(reference):
    """An S3 generic declares only (object, ...), so mapping one compares nothing:
    add_module_score pointed at the AddModuleScore generic for that reason (#217)."""
    generic_only = [spec for specs in cd.FUNCTIONS.values() for spec in specs
                    if set(reference["functions"][spec]) <= {"object", "..."}]
    assert generic_only == []


def test_the_comparison_is_not_vacuous(comparison):
    """A parser that evaluated nothing would report no mismatch and pass the above."""
    mismatches, stats = comparison
    assert stats["compared"] >= 400
    # A difference that stays on purpose, so this does not go stale as fixes land.
    assert ("truecell.dim_plot", "pt_size") in {m.key for m in mismatches}


@pytest.mark.parametrize("name", ["find_markers", "find_all_markers", "find_conserved_markers"])
def test_marker_thresholds_are_seurat_5s(name):
    """The miss that prompted the guard, pinned by name too. R: `formals(FindMarkers.default)`
    and `formals(FindAllMarkers)` give logfc.threshold = 0.1 and min.pct = 0.01."""
    import truecell

    params = inspect.signature(getattr(truecell, name)).parameters
    assert params["logfc_threshold"].default == 0.1
    assert params["min_pct"].default == 0.01


def test_a_deprecated_alias_does_not_stand_in_for_the_formal_it_renames(monkeypatch):
    """FindSpatiallyVariableFeatures.Seurat declares `layer = "scale.data"` and the
    deprecated `slot = NULL`. Both map to truecell's `layer`; the real formal decides."""
    name = "truecell.find_spatially_variable_features"
    reference = cd.load_reference()
    spec = cd.FUNCTIONS[name][0]
    assert {"layer", "slot"} <= set(reference["functions"][spec])
    monkeypatch.setattr(cd, "FUNCTIONS", {name: cd.FUNCTIONS[name]})
    mismatches, stats = cd.compare(reference)
    assert stats["compared"] > 0
    assert (name, "layer") not in {m.key for m in mismatches}


@pytest.mark.parametrize("deparsed, value", [
    ('"\\t"', "\t"),            # ReadMtx(cell.sep = "\t"), as deparse() writes it
    ('"a\\\\b"', "a\\b"),
    ('"say \\"hi\\""', 'say "hi"'),
    ('"plain"', "plain"),
])
def test_r_string_escapes_are_decoded(deparsed, value):
    """deparse() escapes a tab as two characters; read raw, "\\t" never equals a tab."""
    assert cd.r_value(deparsed) == value


def _compare_one(monkeypatch, r_formals, fn):
    """The comparison run on one made-up function against made-up Seurat formals."""
    monkeypatch.setattr(cd, "FUNCTIONS", {"fake.f": ("Seurat::F",)})
    monkeypatch.setattr(cd, "_python_function", lambda dotted: fn)
    reference = {"functions": {"Seurat::F": r_formals}}
    return reference, *cd.compare(reference)


def _with_default(name, default):
    def fn(obj, **kwargs):
        pass
    fn.__signature__ = inspect.Signature([
        inspect.Parameter("obj", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default)])
    return fn


@pytest.mark.parametrize("r_text, py_default, differs", [
    ("1:10", range(10), False),        # find_neighbors(dims = 1:10) as range(10)
    ("1:10", range(30), True),
    ("1:10", range(1, 11), True),      # off by one
    ("1:10", 10, False),               # a count of the first ten
    ("1:5", 10, True),
    ("1:5", (1, 2, 3, 4, 5), False),   # 1-based indices, as the plots take them
    ("1:5", (1, 2, 3), True),
    ("NA", None, True),                # only EQUIVALENT can say None means NA
    ("NA_integer_", 200, True),
    ("NA_real_", None, True),
    ("NA_character_", None, True),
    ('c("lightgrey", "blue")', ("lightgrey", "blue"), False),
    ('c("lightgrey", "blue")', ("blue", "lightgrey"), True),
    ('c("moransi", "markvariogram")', "moransi", False),     # match.arg's first
    ('c("moransi", "markvariogram")', "markvariogram", True),
])
def test_ranges_na_and_string_vectors_are_compared(monkeypatch, r_text, py_default, differs):
    """`1:10` and `NA` used to be skipped as unreadable, so find_neighbors' dims and
    find_transfer_anchors' k.filter were never compared (#217)."""
    _, mismatches, stats = _compare_one(monkeypatch, {"x": r_text}, _with_default("x", py_default))
    assert stats["compared"] == 1 and stats["unevaluated"] == []
    assert bool(mismatches) is differs


def test_an_unreadable_default_is_named_until_it_is_listed(monkeypatch):
    _, mismatches, stats = _compare_one(
        monkeypatch, {"assay": "DefaultAssay(object = object)"}, _with_default("assay", None))
    assert mismatches == [] and stats["compared"] == 0
    assert cd.unlisted_unevaluated(stats) == [
        ("fake.f", "assay", "DefaultAssay(object = object)", "None")]
    monkeypatch.setattr(cd, "UNEVALUATED", {("fake.f", "assay"): "the active assay, as None is"})
    assert cd.unlisted_unevaluated(stats) == [] and cd.stale_unevaluated(stats) == []
    monkeypatch.setattr(cd, "UNEVALUATED", {("fake.f", "assay"): "the active assay, as None is",
                                            ("fake.f", "gone"): "a default read since, or removed"})
    assert cd.stale_unevaluated(stats) == [("fake.f", "gone")]


def test_an_argument_without_a_counterpart_is_new_until_recorded(monkeypatch, tmp_path):
    reference, _, stats = _compare_one(
        monkeypatch, {"x": "1", "min.cells.group": "3"}, _with_default("x", 1))
    assert stats["not_ported"] == [("fake.f", "min.cells.group")]
    assert cd.not_ported_changes(reference, stats, {})["new"] == [("fake.f", "min.cells.group")]

    cd.write_not_ported(stats, tmp_path / "np.json")
    recorded = cd.load_not_ported(tmp_path / "np.json")
    assert recorded == {"fake.f": {"min.cells.group": None}}
    assert cd.not_ported_changes(reference, stats, recorded) == {"new": [], "unknown": [], "ported": []}

    # A reason survives a rewrite; an argument Seurat does not have is flagged.
    recorded["fake.f"]["min.cells.group"] = "not ported yet, and here is why it matters"
    recorded["fake.f"]["no.such.arg"] = None
    (tmp_path / "np.json").write_text(__import__("json").dumps(recorded))
    assert cd.not_ported_changes(reference, stats, recorded)["unknown"] == [("fake.f", "no.such.arg")]
    cd.write_not_ported(stats, tmp_path / "np.json")
    assert cd.load_not_ported(tmp_path / "np.json") == {
        "fake.f": {"min.cells.group": "not ported yet, and here is why it matters"}}


def test_an_argument_ported_since_it_was_listed_fails_until_its_line_goes(
        monkeypatch, tmp_path, capsys):
    reference, _, stats = _compare_one(
        monkeypatch, {"min.cells.group": "3"}, _with_default("min_cells_group", 3))
    changes = cd.not_ported_changes(reference, stats, {"fake.f": {"min.cells.group": None}})
    assert changes == {"new": [], "unknown": [], "ported": [("fake.f", "min.cells.group")]}

    # The command line counts it as its one problem, and --write-not-ported clears it.
    for table in ("EQUIVALENT", "KNOWN_DIVERGENCES", "UNEVALUATED"):
        monkeypatch.setattr(cd, table, {})
    listed, formals = tmp_path / "np.json", tmp_path / "formals.json"
    listed.write_text('{"fake.f": {"min.cells.group": null}}')
    formals.write_text(json.dumps({"versions": {"Seurat": "6.0.1", "SeuratObject": "5.4.0"}, **reference}))
    # The defaults are bound when the functions are defined, so patch them there.
    monkeypatch.setattr(cd.load_reference, "__defaults__", (formals,))
    monkeypatch.setattr(cd.load_not_ported, "__defaults__", (listed,))
    monkeypatch.setattr(cd.write_not_ported, "__defaults__", (listed,))
    assert cd.main([]) == 1
    out = capsys.readouterr().out
    assert "PORTED      f(min.cells.group)" in out and "1 problem(s)" in out
    assert cd.main(["--write-not-ported"]) == 0
    assert json.loads(listed.read_text()) == {}


@pytest.mark.parametrize("renames, collides", [
    ({"fake.f": {"cols": "palette"}}, True),     # lands on the real `palette` formal
    ({}, False),
])
def test_a_rename_onto_another_formal_is_a_collision(monkeypatch, renames, collides):
    monkeypatch.setattr(cd, "FUNCTION_RENAMES", renames)
    fn = _with_default("palette", None)
    fn.__signature__ = fn.__signature__.replace(parameters=[
        *fn.__signature__.parameters.values(),
        inspect.Parameter("cols", inspect.Parameter.KEYWORD_ONLY, default=None)])
    _, _, stats = _compare_one(monkeypatch, {"palette": "NULL", "cols": "NULL"}, fn)
    assert bool(stats["collisions"]) is collides
    if collides:
        assert stats["collisions"] == [("fake.f", "palette", ("palette", "cols"))]


def test_a_global_alias_beside_its_formal_is_not_a_collision(monkeypatch):
    """`slot` beside `layer` is the one overlap allowed, and only from RENAMES: the
    same overlap written in FUNCTION_RENAMES is a collision."""
    _, _, stats = _compare_one(
        monkeypatch, {"layer": '"data"', "slot": "NULL"}, _with_default("layer", "data"))
    assert stats["collisions"] == [] and stats["compared"] == 1
    monkeypatch.setattr(cd, "FUNCTION_RENAMES", {"fake.f": {"slot": "layer"}})
    monkeypatch.setattr(cd, "RENAMES", {})
    _, _, stats = _compare_one(
        monkeypatch, {"layer": '"data"', "slot": "NULL"}, _with_default("layer", "data"))
    assert stats["collisions"] == [("fake.f", "layer", ("layer", "slot"))]


@pytest.mark.parametrize("formals, renames, param", [
    # A function rename moves `slot` onto another formal: no longer the alias.
    ({"x": "1", "slot": "NULL"}, {"slot": "x"}, "x"),
    # `slot` lands on `layer` beside a renamed argument, not beside the formal.
    ({"slot": "NULL", "foo": '"data"'}, {"foo": "layer"}, "layer"),
    # Another global rename beside the formal it renames is not a deprecated alias.
    ({"seed": "1", "seed.use": "1"}, {}, "seed"),
])
def test_only_slot_beside_its_formal_is_an_alias(monkeypatch, formals, renames, param):
    monkeypatch.setattr(cd, "FUNCTION_RENAMES", {"fake.f": renames})
    _, _, stats = _compare_one(monkeypatch, formals, _with_default(param, 1))
    assert [(f, p) for f, p, _ in stats["collisions"]] == [("fake.f", param)]


def test_the_command_line_fails_on_a_collision(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cd, "FUNCTION_RENAMES", {"fake.f": {"cols": "palette"}})
    reference, _, stats = _compare_one(
        monkeypatch, {"palette": "NULL", "cols": "NULL"}, _with_default("palette", None))
    assert stats["collisions"]
    for table in ("EQUIVALENT", "KNOWN_DIVERGENCES", "UNEVALUATED"):
        monkeypatch.setattr(cd, table, {})
    formals, listed = tmp_path / "formals.json", tmp_path / "np.json"
    formals.write_text(json.dumps({"versions": {"Seurat": "6.0.1", "SeuratObject": "5.4.0"}, **reference}))
    listed.write_text("{}")
    monkeypatch.setattr(cd.load_reference, "__defaults__", (formals,))
    monkeypatch.setattr(cd.load_not_ported, "__defaults__", (listed,))
    assert cd.main([]) == 1
    out = capsys.readouterr().out
    assert "COLLISION   f: palette, cols all map to palette" in out and "1 problem(s)" in out


def test_no_r_default_is_not_unevaluated(monkeypatch):
    """An R formal with no default has nothing to compare, however truecell spells
    its own; it is neither compared nor listed as unevaluated."""
    _, mismatches, stats = _compare_one(monkeypatch, {"x": None}, _with_default("x", {"a": 1}))
    assert mismatches == [] and stats["compared"] == 0 and stats["unevaluated"] == []


def test_an_argument_in_a_later_spec_is_not_unknown(monkeypatch):
    """FindMarkers' arguments are split between the Seurat method and the default
    method; a listed argument from the second is still Seurat's, so once truecell
    ports it the entry is reported as ported, not as an argument Seurat lacks."""
    monkeypatch.setattr(cd, "FUNCTIONS", {"fake.f": ("Seurat::F", "Seurat::F.default")})
    reference = {"functions": {"Seurat::F": {"x": "1"}, "Seurat::F.default": {"y": "2"}}}
    monkeypatch.setattr(cd, "_python_function", lambda dotted: _with_default("x", 1))
    _, stats = cd.compare(reference)
    assert stats["not_ported"] == [("fake.f", "y")]

    def both(obj, x=1, y=2):
        pass
    monkeypatch.setattr(cd, "_python_function", lambda dotted: both)
    _, stats = cd.compare(reference)
    changes = cd.not_ported_changes(reference, stats, {"fake.f": {"y": None}})
    assert changes == {"new": [], "unknown": [], "ported": [("fake.f", "y")]}


def test_a_renamed_argument_has_its_default_compared(reference):
    """The renames this check gained in #217 each bring a default into the comparison,
    and three of them a difference nobody had written down. One, viz_dim_loadings's
    15 against 30, is fixed (#281): its default is compared and now agrees."""
    mismatches, stats = cd.compare(reference)
    compared = {m.key for m in mismatches}
    assert ("truecell.viz_dim_loadings", "n_features") not in compared    # 30 against 30
    assert ("truecell.viz_dim_loadings", "nfeatures") not in set(stats["not_ported"])
    assert ("truecell.calc_perturb_sig", "labels") in compared            # "gene" against "guide_ID"
    # Compared under its other name, and Seurat's since #282.
    svf = "truecell.find_spatially_variable_features"
    assert (svf, "method") not in compared
    assert (svf, "selection.method") not in stats["not_ported"]
    assert ("truecell.load_visium", "filter.matrix") not in {k for k in stats["not_ported"]}
    # Mapped after review: a default required by truecell, one that differs, and two
    # colour scales Seurat writes as an `if (blend)` expression.
    assert ("truecell.integrate_embeddings", "reduction") in compared
    assert ("truecell.spatial_feature_plot", "resolution") in compared
    unevaluated = {(u[0], u[1]) for u in stats["unevaluated"]}
    assert {("truecell.feature_plot", "colormap"),
            ("truecell.image_feature_plot", "cmap")} <= unevaluated
    not_ported = set(stats["not_ported"])
    for key in [("truecell.sctransform", "ncells"), ("truecell.dim_plot", "cols"),
                ("truecell.spatial_feature_plot", "features"),
                ("truecell.do_heatmap", "group.colors")]:
        assert key not in not_ported
