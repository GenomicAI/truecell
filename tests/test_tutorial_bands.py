"""Every tutorial's ``--report`` exits with an error on a number outside its band, or missing.

Three scripts of seventeen did, and the others printed whatever they measured and exited 0.
The runs need the tutorials' data and Seurat's output, so these tests hand each script the
numbers. ``data/tutorial_report_values.json`` holds what the reports measured against Seurat
5.5.1 and 6.0.1 on 22 December 2026, on a Mac.
"""
import importlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests._r_outputs import record_r_versions
from tutorials import bands as B

TUTORIALS = Path(B.__file__).parent
VALUES = json.loads((Path(__file__).parent / "data/tutorial_report_values.json").read_text())
SEURATS = ("5.5.1", "6.0.1")

#: Scripts that compare two saved runs under ``--report``.
FROM_FILES = {
    "anchors_tutorial", "cbmc_citeseq_tutorial", "compare_xenium_anchors",
    "lazy_bpcells_tutorial", "pbmc3k_de_tutorial", "pbmc3k_sctransform_tutorial",
    "pbmc3k_tutorial", "pbmc8k_subclustering_tutorial", "visium_tutorial",
    "xenium_svf_tutorial",
}
#: Scripts that run the analysis and compare it with R's saved run in one go.
RUN_AND_COMPARE = {
    "ifnb_integration_tutorial", "ifnb_sketch_tutorial", "panc8_reference_mapping_tutorial",
    "pbmc3k_dimreduc_tutorial", "pbmc3k_objects_tutorial", "pbmc_hashing_tutorial",
    "thp1_cellcycle_tutorial", "thp1_mixscape_tutorial",
}
SCRIPTS = sorted(FROM_FILES | RUN_AND_COMPARE)


def _module(name):
    return importlib.import_module(f"tutorials.{name}")


def _bands(module, seurat="6.0.1") -> dict:
    return getattr(module, "BANDS_BY_SEURAT", {}).get(seurat, module.BANDS)


def _exit_status(monkeypatch, module, values, *, args=("--report",), seurat="6.0.1"):
    """Run the script's ``main`` with ``values`` as what it measured; its exit status."""
    summary = {"concordance": {**values, "seurat": seurat}}
    monkeypatch.setattr(module, "run_full", lambda **kw: (None, summary), raising=False)
    monkeypatch.setattr(module, "report_concordance", lambda *a, **kw: True, raising=False)
    monkeypatch.setattr(module, "report", lambda: values, raising=False)
    monkeypatch.setattr(module, "measure_bands", lambda *a: values, raising=False)
    try:
        module.main(list(args))
    except SystemExit as stop:
        return stop.code
    return 0


def _script_names() -> set[str]:
    """Every script that reads R's output to compare numbers, not to draw them."""
    return {p.stem for p in TUTORIALS.glob("*.py")
            if "check_r_versions(" in p.read_text()
            and not p.stem.startswith("generate_") and p.stem != "r_versions"}


def test_every_script_that_compares_with_r_is_here():
    assert set(SCRIPTS) == _script_names() == set(VALUES)


@pytest.mark.parametrize("seurat", SEURATS)
@pytest.mark.parametrize("name", SCRIPTS)
def test_the_published_numbers_are_inside_the_bands(monkeypatch, name, seurat):
    module, values = _module(name), VALUES[name][seurat]
    assert set(values) == set(_bands(module, seurat))
    assert _exit_status(monkeypatch, module, values, seurat=seurat) == 0


@pytest.mark.parametrize("seurat", SEURATS)
@pytest.mark.parametrize("name", SCRIPTS)
def test_a_number_just_outside_any_band_exits_with_an_error(monkeypatch, capsys, name, seurat):
    module, values = _module(name), VALUES[name][seurat]
    for number, band in _bands(module, seurat).items():
        for limit, towards in ((band.low, -np.inf), (band.high, np.inf)):
            wrong = {**values, number: np.nextafter(limit, towards)}
            assert _exit_status(monkeypatch, module, wrong, seurat=seurat) == 1, number
            assert f"OUT  {number} " in capsys.readouterr().out


@pytest.mark.parametrize("name", SCRIPTS)
def test_a_missing_number_exits_with_an_error(monkeypatch, name):
    module, values = _module(name), VALUES[name]["6.0.1"]
    for number in _bands(module):
        without = {k: v for k, v in values.items() if k != number}
        assert _exit_status(monkeypatch, module, without) == 1, number
        assert _exit_status(monkeypatch, module, {**values, number: np.nan}) == 1, number


@pytest.mark.parametrize("name", sorted(FROM_FILES))
def test_a_missing_file_exits_with_an_error(monkeypatch, tmp_path, name):
    module = _module(name)
    folder = {"anchors_tutorial": "FIG", "compare_xenium_anchors": "FIG"}.get(name, "FIGURES")
    monkeypatch.setattr(module, folder, tmp_path)
    with pytest.raises(SystemExit) as stop:
        module.main(["--report"])
    assert stop.value.code not in (0, None)


@pytest.mark.parametrize("name", sorted(RUN_AND_COMPARE))
def test_without_r_s_run_only_report_is_an_error(monkeypatch, name):
    """The analysis alone, before R has run, is how a reader starts, and what CI runs."""
    module = _module(name)
    assert _exit_status(monkeypatch, module, {}) == 1
    assert _exit_status(monkeypatch, module, {}, args=()) == 0


@pytest.mark.parametrize("name", sorted(RUN_AND_COMPARE))
def test_a_number_outside_its_band_is_an_error_without_report_too(monkeypatch, name):
    module = _module(name)
    number, band = next(iter(_bands(module).items()))
    wrong = {number: np.nextafter(band.low, -np.inf)}
    assert _exit_status(monkeypatch, module, wrong, args=()) == 1


@pytest.mark.parametrize("name", SCRIPTS)
def test_every_number_without_a_band_says_why(name):
    module = _module(name)
    reasons = getattr(module, "NOT_BANDED", {})
    assert not set(reasons) & set(_bands(module))
    assert all(len(why.split()) > 4 for why in reasons.values())


# pbmc3k_dimreduc_tutorial picks the names in BANDS out of a larger summary
@pytest.mark.parametrize("name", [n for n in SCRIPTS if n != "pbmc3k_dimreduc_tutorial"])
def test_a_new_number_needs_a_band_or_a_reason(monkeypatch, name):
    with pytest.raises(ValueError, match="no band, and no reason.*: a new number"):
        _exit_status(monkeypatch, _module(name),
                     {**VALUES[name]["6.0.1"], "a new number": 1.0})


# ---------------------------------------------------------------------------
# From R's file to the exit status
# ---------------------------------------------------------------------------

def _spatial(tmp_path, monkeypatch, change):
    """The Xenium comparison, whose two files are in the repository, on a changed copy."""
    module = _module("compare_xenium_anchors")
    for name in ("anchors.json", "r_reference.json"):
        shutil.copy(module.FIG / name, tmp_path / name)
    r = json.loads((tmp_path / "r_reference.json").read_text())
    change(r)
    (tmp_path / "r_reference.json").write_text(json.dumps(r))
    record_r_versions(tmp_path)
    monkeypatch.setattr(module, "FIG", tmp_path)
    return module


def test_the_committed_xenium_numbers_pass(tmp_path, monkeypatch):
    _spatial(tmp_path, monkeypatch, lambda r: None).main(["--report"])


@pytest.mark.parametrize("change,number", [
    (lambda r: r.update(focal_nn_median=r["focal_nn_median"] * 1.001), "anchors that differ"),
    (lambda r: r["composition"]["OPC"].update(odds_ratio=2.2), "odds ratios"),
    (lambda r: r.update(n_clusters=30), "clusters, truecell - R"),
    (lambda r: r.update(n_niches=5), "niches, truecell - R"),
])
def test_a_wrong_xenium_number_exits_with_an_error(tmp_path, monkeypatch, capsys, change, number):
    module = _spatial(tmp_path, monkeypatch, change)
    with pytest.raises(SystemExit) as stop:
        module.main(["--report"])
    assert stop.value.code == 1
    assert re.search(rf"OUT  {re.escape(number)}", capsys.readouterr().out)
