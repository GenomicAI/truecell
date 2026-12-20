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
    assert (reference["seurat"], reference["seurat_object"]) == ("6.0.1", "5.4.0")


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
    is not a failure, as a change that ports it cannot know about the list."""
    _, stats = comparison
    changes = cd.not_ported_changes(reference, stats, cd.load_not_ported())
    assert not changes["new"], (
        "Seurat arguments with no truecell parameter and no record; map each in "
        "FUNCTION_RENAMES, or run python tools/compare_defaults.py --write-not-ported:\n"
        + "\n".join(f"  {f}({a})" for f, a in changes["new"]))
    assert not changes["unknown"], f"listed, but Seurat has no such argument: {changes['unknown']}"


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


def test_an_argument_ported_since_it_was_listed_does_not_fail(monkeypatch):
    reference, _, stats = _compare_one(
        monkeypatch, {"min.cells.group": "3"}, _with_default("min_cells_group", 3))
    changes = cd.not_ported_changes(reference, stats, {"fake.f": {"min.cells.group": None}})
    assert changes == {"new": [], "unknown": [], "ported": [("fake.f", "min.cells.group")]}


def test_a_renamed_argument_has_its_default_compared(reference):
    """The renames this check gained in #217 each bring a default into the comparison,
    and three of them a difference nobody had written down."""
    mismatches, stats = cd.compare(reference)
    compared = {m.key for m in mismatches}
    assert ("truecell.viz_dim_loadings", "n_features") in compared        # 15 against 30
    assert ("truecell.calc_perturb_sig", "labels") in compared            # "gene" against "guide_ID"
    assert ("truecell.find_spatially_variable_features", "method") in compared
    assert ("truecell.load_visium", "filter.matrix") not in {k for k in stats["not_ported"]}
