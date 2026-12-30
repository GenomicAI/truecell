"""Every function Seurat exports has been classified, and the claims are true.

``tests/data/seurat_exports.json`` is Seurat's own export list, dumped by
``python tools/seurat_parity.py --refresh``. When a new Seurat release adds a
function, the first test here fails until someone decides what truecell does about
it, which is the point: a release should not slip past unread.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import seurat_parity as sp

MILESTONES = {"M1", "M2", "M3", "M4", "M5", "M6"}


def test_the_reference_is_the_seurat_the_port_targets():
    exports, parity = sp.load()
    assert exports["versions"]["Seurat"] == parity["seurat"] == "6.0.1"


def test_every_export_is_classified_and_every_claim_holds():
    assert sp.problems() == []


def test_planned_work_names_a_milestone_that_exists():
    _, parity = sp.load()
    bad = {n: e["milestone"] for n, e in parity["entries"].items()
           if e["status"] == "planned" and e["milestone"] not in MILESTONES}
    assert not bad


def test_the_page_is_what_the_data_says():
    page = (ROOT / "docs" / "parity.md").read_text()
    assert page == sp.render(), "run: python tools/seurat_parity.py --write"


def test_an_unclassified_export_is_reported(monkeypatch):
    # The guard has to fail when it should: a new Seurat export nobody classified.
    exports, parity = sp.load()
    exports["exports"] = exports["exports"] + ["BrandNewSeuratFunction"]
    monkeypatch.setattr(sp, "load", lambda: (exports, parity))
    assert any("BrandNewSeuratFunction" in line for line in sp.problems())


def test_a_claim_about_a_function_truecell_lacks_is_reported(monkeypatch):
    exports, parity = sp.load()
    entries = json.loads(json.dumps(parity["entries"]))
    entries["NormalizeData"]["truecell"] = "no_such_function"
    monkeypatch.setattr(sp, "load", lambda: (exports, {**parity, "entries": entries}))
    assert any("NormalizeData" in line for line in sp.problems())


def _with(monkeypatch, name, **changes):
    exports, parity = sp.load()
    parity = json.loads(json.dumps(parity))
    entry = next(e[name] for e in (parity["entries"], parity["object_entries"]) if name in e)
    entry.update(changes)
    monkeypatch.setattr(sp, "load", lambda: (exports, parity))
    return "\n".join(line for line in sp.problems() if line.startswith(f"{name}: "))


def test_an_unclassified_method_or_object_function_is_reported(monkeypatch):
    exports, parity = sp.load()
    exports["object_exports"] = exports["object_exports"] + ["rotate.Seurat"]
    monkeypatch.setattr(sp, "load", lambda: (exports, parity))
    assert any("rotate.Seurat: SeuratObject exports it" in line for line in sp.problems())


GOOD = {"test": "tests/test_core_calls_vs_seurat.py", "seurat": "6.0.1", "agreement": "rounding"}


@pytest.mark.parametrize("wrong,says", [
    ({"test": "tests/test_nothing_of_the_kind.py"}, "there is no test"),
    ({"test": "tools/seurat_parity.py"}, "there is no test"),
    ({"test": "tests/test_marker_calls_vs_seurat.py"}, "does not name scale_data"),
    ({"seurat": "5.5.1"}, "checked against Seurat 5.5.1"),
    ({"agreement": "perfect"}, "unknown agreement"),
])
def test_evidence_that_does_not_hold_is_reported(monkeypatch, wrong, says):
    assert says in _with(monkeypatch, "ScaleData", checked={**GOOD, **wrong})


def test_a_test_that_does_not_say_which_seurat_is_reported(monkeypatch):
    evidence = {**GOOD, "test": "tests/test_anndata_compat.py"}
    assert "does not say it is about Seurat 6.0.1" in _with(monkeypatch, "ScaleData", checked=evidence)


def test_only_what_is_ported_can_be_checked(monkeypatch):
    assert "checked, but not ported" in _with(monkeypatch, "RenameAssays", checked=GOOD)


def test_a_result_cannot_be_called_nothing_to_compare(monkeypatch):
    says = "nothing to compare, but"
    assert says in _with(monkeypatch, "ScaleData", nothing_to_compare=True)
    assert says in _with(monkeypatch, "RenameAssays", nothing_to_compare=True)


def test_every_ported_name_has_its_evidence():
    """Part A of the roadmap: a comparison with Seurat, or that there is nothing to compare."""
    parity = sp.load()[1]
    assert [name for part in ("entries", "object_entries") for name, e in parity[part].items()
            if e["status"] == "ported" and not {"checked", "nothing_to_compare"} & set(e)] == []


def test_the_page_shows_what_was_checked_and_what_was_not():
    rows = {line.split("|")[1].strip(" `"): line for line in sp.render().splitlines() if line.startswith("| `")}
    assert "| rounding, 6.0.1 ([test](" in rows["ScaleData"]
    assert "| none recorded |" in rows["SVFInfo"]
    assert "| nothing to compare |" in rows["Misc"]
    assert "| exact, 6.0.1 ([test](" in rows["merge.Seurat"]


@pytest.mark.parametrize("name", ["normalize_data", "FOV.radius", "io.read_10x",
                                  "spatial.visium.read_scale_factors", "Truecell.set_ident"])
def test_resolve_finds_what_it_is_given(name):
    assert sp.resolve(name) is not None


def test_resolve_refuses_what_does_not_exist():
    with pytest.raises(LookupError):
        sp.resolve("not_a_thing.at_all")
