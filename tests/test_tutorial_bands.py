"""Every tutorial's ``--report`` exits with an error on a number outside its band, or missing.

Three scripts of seventeen did, and the others printed whatever they measured and exited 0.
The runs need the tutorials' data and Seurat's output, so these tests hand each script the
numbers. ``data/tutorial_report_values.json`` holds what the reports measured against Seurat
5.5.1 and 6.0.1 on 22 December 2026, on a Mac, and against 6.0.1 on 28 December 2026 for the two
SCTransform tutorials that came later.
"""
import importlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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
    "ifnb_integration_tutorial", "ifnb_sct_integration_tutorial", "ifnb_sketch_tutorial",
    "panc8_reference_mapping_tutorial", "panc8_sct_reference_tutorial",
    "pbmc3k_dimreduc_tutorial", "pbmc3k_objects_tutorial", "pbmc_hashing_tutorial",
    "thp1_cellcycle_tutorial", "thp1_mixscape_tutorial",
}
SCRIPTS = sorted(FROM_FILES | RUN_AND_COMPARE)
#: Each script with each Seurat it was checked against.
CHECKED = [(name, seurat) for name in SCRIPTS for seurat in VALUES[name]]


def _module(name):
    return importlib.import_module(f"tutorials.{name}")


def _bands(module, seurat="6.0.1") -> dict:
    return getattr(module, "BANDS_BY_SEURAT", {}).get(seurat, module.BANDS)


def _exit_status(monkeypatch, module, values, *, args=("--report",), seurat="6.0.1"):
    """Run the script's ``main`` with ``values`` as what it measured; its exit status."""
    summary = {"concordance": {**values, "seurat": seurat}}
    monkeypatch.setattr(module, "run_full", lambda **kw: (None, summary), raising=False)
    monkeypatch.setattr(module, "report_concordance", lambda *a, **kw: True, raising=False)
    monkeypatch.setattr(module, "report", lambda **kw: values, raising=False)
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
    for name in SCRIPTS:
        assert tuple(VALUES[name]) == getattr(_module(name), "SEURATS", SEURATS)


@pytest.mark.parametrize("name,seurat", CHECKED)
def test_the_published_numbers_are_inside_the_bands(monkeypatch, name, seurat):
    module, values = _module(name), VALUES[name][seurat]
    assert set(values) == set(_bands(module, seurat))
    assert _exit_status(monkeypatch, module, values, seurat=seurat) == 0


@pytest.mark.parametrize("name,seurat", CHECKED)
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
def test_every_script_has_a_band_on_how_much_it_compared(name):
    """A row that one tool lost, or a NaN, is left out of every other number."""
    counts = {number: band for number, band in _bands(_module(name)).items()
              if re.search(r"compared|comparison", number)}
    assert counts
    assert all(band.low > 1 for band in counts.values())


#: What ``--report`` measured on 22 December 2026 with something wrong planted in one tool's
#: saved run. Each used to pass.
PLANTED = [
    ("cbmc_citeseq_tutorial", "cells compared", 6617),              # 2,000 cells gone
    ("cbmc_citeseq_tutorial", "proteins compared", 10),
    ("pbmc3k_tutorial", "genes compared", 13214),
    ("pbmc3k_tutorial", "cells compared", 1638),
    ("pbmc3k_tutorial", "marker p-values, largest |log10 ratio|, same cells", 1.0),   # x10
    ("pbmc3k_tutorial", "marker pct.1 and pct.2, largest difference, same cells", 0.99),
    ("pbmc3k_sctransform_tutorial", "genes compared, fewest of the columns", 10572),
    ("pbmc3k_sctransform_tutorial", "genes with a finite theta in both", 7384),
    ("pbmc3k_sctransform_tutorial", "theta, largest relative difference", 0.3),       # x1.3
    ("pbmc3k_sctransform_tutorial", "intercept, largest relative difference", 0.025),  # +0.1
    ("pbmc3k_sctransform_tutorial", "variable features in R's place, of 3,000", 2998),  # 2 swapped
    ("pbmc3k_sctransform_tutorial", "sum of the corrected counts, truecell - R", 1),
    ("ifnb_integration_tutorial", "harmony: clusters, best ARI with Seurat", 0.7657),  # RPCA's
    ("ifnb_integration_tutorial", "harmony: clusters, best ARI with Seurat", 0.9435),  # CCA's
    ("ifnb_integration_tutorial", "harmony: clusters, best ARI with Seurat", 0.8076),  # 10 % shuffled
    ("ifnb_integration_tutorial", "rpca: clusters, best ARI with Seurat", 0.7624),     # Harmony's
    ("ifnb_integration_tutorial", "rpca: clusters, best ARI with Seurat", 0.7857),     # 10 % shuffled
    ("ifnb_integration_tutorial", "cca: clusters, best ARI with Seurat", 0.8836),      # Harmony's
    # integrate_layers without normalization_method="SCT"
    ("ifnb_sct_integration_tutorial", "integrated, smallest correlation", 0.998703),
    ("ifnb_sct_integration_tutorial", "clusters after integration, ARI", 0.9200),
    # 2,000 integration genes and not 3,000; and 20 dimensions for the mapping and not 30
    ("panc8_sct_reference_tutorial", "integration genes in both, of 3,000", 1998),
    ("panc8_sct_reference_tutorial", "cells labelled the same", 0.9958),
    ("panc8_sct_reference_tutorial", "transfer anchors, truecell - R", 220),
    ("anchors_tutorial", "rpca: Seurat's anchors found", 0.9908),   # 6 of 654 lost
    ("anchors_tutorial", "rpca: anchors compared", 648),
    ("pbmc3k_dimreduc_tutorial", "pca_basis_median_r", 0.9580),
    ("pbmc3k_dimreduc_tutorial", "ica_mean_abs_r", 0.9363),         # fun = "cube"
    ("xenium_svf_tutorial", "Moran's I over every gene, largest difference", 1e-6),
    ("xenium_svf_tutorial", "genes with Moran's I compared", 247),
    ("pbmc_hashing_tutorial", "MULTIseqDemux, call the same", 0.9467),  # before #204
]


@pytest.mark.parametrize("name,number,value", PLANTED)
def test_what_a_planted_error_measured_is_outside_its_band(monkeypatch, name, number, value):
    wrong = {**VALUES[name]["6.0.1"], number: value}
    assert _exit_status(monkeypatch, _module(name), wrong) == 1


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

def _spatial(tmp_path, monkeypatch, change=lambda r: None, niches=lambda py, r: (py, r)):
    """The Xenium comparison on a changed copy of its files. The anchors are in the repository;
    the niches, which are not, are made up."""
    module = _module("compare_xenium_anchors")
    for name in ("anchors.json", "r_reference.json"):
        shutil.copy(module.FIG / name, tmp_path / name)
    r = json.loads((tmp_path / "r_reference.json").read_text())
    change(r)
    (tmp_path / "r_reference.json").write_text(json.dumps(r))
    n = r["n_cells_qc"]
    table = pd.DataFrame({"Astrocyte": np.arange(n) % 7, "OPC": np.arange(n) % 5,
                          "niches": np.arange(n) % 6 + 1}, index=np.arange(n) + 1)
    # R numbers the same six niches from another start
    py, theirs = niches(table, table.assign(niches=table["niches"] % 6 + 1))
    py.to_csv(tmp_path / "py_niches.csv")
    theirs.to_csv(tmp_path / "r_niches.csv")
    record_r_versions(tmp_path)
    monkeypatch.setattr(module, "FIG", tmp_path)
    return module


def test_the_committed_xenium_numbers_pass(tmp_path, monkeypatch, capsys):
    _spatial(tmp_path, monkeypatch).main(["--report"])
    assert "adjusted Rand index of the niches 1.0000" in capsys.readouterr().out
    # The anchors alone, which is what a clone has
    for side in ("py", "r"):
        (tmp_path / f"{side}_niches.csv").unlink()
    _module("compare_xenium_anchors").main([])
    with pytest.raises(SystemExit):
        _module("compare_xenium_anchors").main(["--report"])


@pytest.mark.parametrize("change,number", [
    (lambda r: r.update(focal_nn_median=r["focal_nn_median"] * 1.001), "anchors that differ"),
    (lambda r: r["composition"]["OPC"].update(odds_ratio=2.2), "odds ratios"),
    (lambda r: r.update(n_clusters=30), "clusters, truecell - R"),
    # A p-value of 3e-33, and a ratio near 0: both were held to an absolute difference
    (lambda r: r["composition"]["OPC"].update(p=9e-5), "anchors that differ"),
    (lambda r: r["composition"]["OPC"].update(p=r["composition"]["OPC"]["p"] * 1.001),
     "anchors that differ"),
    (lambda r: r["composition"]["OPC"].update(p=0.0), "anchors that differ"),
    (lambda r: r["composition"]["Immune"].update(
        log2_ratio=r["composition"]["Immune"]["log2_ratio"] * (1 + 5e-6)), "anchors that differ"),
])
def test_a_wrong_xenium_number_exits_with_an_error(tmp_path, monkeypatch, capsys, change, number):
    module = _spatial(tmp_path, monkeypatch, change)
    with pytest.raises(SystemExit) as stop:
        module.main(["--report"])
    assert stop.value.code == 1
    assert re.search(rf"OUT  {re.escape(number)}", capsys.readouterr().out)


@pytest.mark.parametrize("niches,number", [
    (lambda py, r: (py.iloc[1000:], r), "cells in the niche comparison"),
    (lambda py, r: (py.assign(OPC=py["OPC"].where(py.index > 50, 9)), r),
     "cells whose niche counts differ"),
    (lambda py, r: (py.drop(columns="OPC"), r), "cells whose niche counts differ"),
    (lambda py, r: (py, r.drop(columns="OPC")), "cells whose niche counts differ"),
    (lambda py, r: (py.assign(niches=py["Astrocyte"]), r), "niches, adjusted Rand index"),
])
def test_wrong_xenium_niches_exit_with_an_error(tmp_path, monkeypatch, capsys, niches, number):
    module = _spatial(tmp_path, monkeypatch, niches=niches)
    with pytest.raises(SystemExit) as stop:
        module.main(["--report"])
    assert stop.value.code == 1
    assert re.search(rf"OUT  {re.escape(number)}", capsys.readouterr().out)


def _out_of_core(tmp_path, monkeypatch, change=lambda py: None):
    """The out-of-core comparison on made-up numbers, the same on both sides, that ``change``
    can spoil in truecell's file."""
    module = _module("lazy_bpcells_tutorial")
    steps = {"normalize_head": [1.6, 2.2], "normalize_sum": 4.5e6, "scale_head": [-0.06, 0.4],
             "scale_abs_sum": 1.2e7, "vst_mean_head": [0.003, 0.2],
             "vst_variance_head": [0.004, 0.3], "vst_var_std_head": [0.9, 1.1],
             "vst_selected_head": ["PPBP", "LYZ"]}
    same = {"calcn.ncount_head": [2419, 4903], "calcn.nfeature_head": [779, 1352],
            "markers.n_genes": 13714, "markers.wilcox_top10": ["BIN1"],
            "store.nrow": 13714, "store.ncol": 2638, "store.nnz": 2238732}
    r = {**{f"mem.{k}": v for k, v in steps.items()}, **same}
    py = {**r, **{f"lazy.{k}": v for k, v in steps.items()}}
    change(py)
    (tmp_path / "py_anchors.json").write_text(json.dumps(py))
    (tmp_path / "r_anchors.json").write_text(json.dumps(r))
    for name in ("py_variable_features.txt", "r_variable_features_mem.txt",
                 "r_variable_features.txt"):
        (tmp_path / name).write_text("".join(f"g{i}\n" for i in range(2000)))
    record_r_versions(tmp_path)
    monkeypatch.setattr(module, "FIGURES", tmp_path)
    return module


_LAZY = [f"lazy.{k}" for k in (
    "normalize_head", "normalize_sum", "scale_head", "scale_abs_sum", "vst_mean_head",
    "vst_variance_head", "vst_var_std_head", "vst_selected_head")]


def test_the_out_of_core_numbers_pass_when_they_are_seurat_s(tmp_path, monkeypatch):
    _out_of_core(tmp_path, monkeypatch).main(["--report"])


@pytest.mark.parametrize("change,number", [
    (lambda py, key: py.pop(key), "anchors compared"),
    (lambda py, key: py.update({key: 2 * np.asarray(py[key], dtype=float)
                                if "selected" not in key else np.asarray(["LYZ", "PPBP"])}),
     "anchors that differ"),
], ids=["missing", "wrong"])
@pytest.mark.parametrize("key", _LAZY)
def test_an_out_of_core_number_is_not_replaced_by_the_in_memory_one(
        tmp_path, monkeypatch, capsys, key, change, number):
    """truecell's in-memory run stood in for each of them, so none was judged."""
    def spoil(py):
        change(py, key)
        if key in py:
            py[key] = py[key].tolist()
    module = _out_of_core(tmp_path, monkeypatch, spoil)
    with pytest.raises(SystemExit) as stop:
        module.main(["--report"])
    assert stop.value.code == 1
    assert re.search(rf"OUT  {number}", capsys.readouterr().out)


@pytest.mark.parametrize("change,compared,largest", [
    (lambda t: t, 248, 0.0),
    (lambda t: t.drop(index="g200"), 247, 0.0),
    (lambda t: t.assign(moransi=t["moransi"].where(t.index != "g200")), 247, np.nan),
    (lambda t: t.assign(moransi=t["moransi"] + 1e-6 * (t.index == "g200")), 248, 1e-6),
])
def test_moran_s_i_is_compared_for_every_gene(tmp_path, monkeypatch, change, compared, largest):
    """The anchors hold the top ten genes, the largest and the smallest."""
    module = _module("xenium_svf_tutorial")
    genes = pd.Index([f"g{i}" for i in range(248)])
    table = pd.DataFrame({"moransi": np.linspace(0.9, 0.001, 248)}, index=genes)
    change(table).to_csv(tmp_path / "py_moransi.csv")
    table.rename(columns={"moransi": "observed"}).assign(**{"p.value": 0.0}).to_csv(
        tmp_path / "r_moransi.csv")
    for side in ("py", "r"):
        (tmp_path / f"{side}_anchors.json").write_text("{}")
    record_r_versions(tmp_path)
    monkeypatch.setattr(module, "FIGURES", tmp_path)
    monkeypatch.setattr(module, "compare_anchors",
                        lambda *a, **kw: pd.DataFrame({"match": [True] * 39}))
    monkeypatch.setattr(module, "_print_report", lambda table: None)
    measured = module.measure_bands(module.report_concordance())
    assert measured["genes with Moran's I compared"] == compared
    assert measured["Moran's I over every gene, largest difference"] == pytest.approx(
        largest, abs=1e-15, nan_ok=True)
