"""Every R reference says which R, Seurat, SeuratObject and sctransform it came from.

Without that, an output made on another Seurat reads like a difference between Seurat
and truecell. The files under ``tests/data`` carry a ``versions`` block, which has to be
``renv.lock``'s, the library the references are regenerated in. The tutorials' ``r_*``
files are not committed, so ``--report`` checks the ``r_versions.json`` beside them, and
accepts the two Seurats the tutorials' numbers are published against. One of them,
``figures_spatial/r_reference.json``, is committed, and its record with it.
"""
import ast
import json
import re
import shutil
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests._r_outputs import record_r_versions
from tutorials.bands import StaleReferenceError
from tutorials.r_versions import REQUIRED, SEURAT_VERSIONS, VERIFY_SCRIPTS, check_r_versions

DATA = ROOT / "tests" / "data"
TUTORIALS = ROOT / "tutorials"
LOCK = json.loads((ROOT / "renv.lock").read_text())
LOCKED = {"R": LOCK["R"]["Version"],
          **{name: p["Version"] for name, p in LOCK["Packages"].items()}}

#: The data files that R did not work anything out for.
NOT_REFERENCES = {
    "negbinom_reference_counts.json": "the counts make_negbinom_reference.R reads",
    "seurat_arguments_not_ported.json": "written by tools/compare_defaults.py",
    "seurat_parity.json": "written by hand; tests/test_seurat_parity.py checks its version",
    "tutorial_report_values.json": "what the tutorials' --report measured, on both Seurats",
    "visium_h5/spatial/scalefactors_json.json": "part of a made-up Space Ranger folder",
}
#: The tables in the folders of inputs: made-up data that the generators and tests read.
INPUTS = {
    "integration/metadata.csv", "transfer/metadata.csv", "transfer/variable_features.txt",
    *(f"object_helpers/{name}.csv" for name in (
        "embeddings", "loadings", "loadings_projected", "metadata", "nn_idx")),
    "visium_h5/spatial/tissue_positions.csv",
    "readers/mtx_csv/cells.csv", "readers/mtx_csv/genes.csv",
    "readers/parse/all_genes.csv", "readers/parse/cell_metadata.csv",
    *(f"loaders/cosmx/Run1{name}.csv" for name in (
        "-polygons", "_exprMat_file", "_metadata_file", "_tx_file")),
    "loaders/merscope/cell_by_gene.csv", "loaders/merscope/cell_metadata.csv",
}
#: The names a 10x folder gives its rows and columns.
TENX = ("barcodes.tsv", "features.tsv", "genes.tsv")
#: Generators that print what a test quotes and write no file.
PRINTS_ONLY = {"make_create_stored_zeros_reference.R"}


def _references() -> list[str]:
    """Every JSON under tests/data, and whatever else could be R's answer: any file that
    lies beside them and is not a script, and in a folder of inputs any ``r_*`` file and
    any table that is not one of the inputs."""
    found = [p for p in DATA.rglob("*") if p.is_file() and p.suffix not in (".R", ".py", ".pyc")
             and not p.name.startswith(".")
             and (p.suffix in (".json", ".csv", ".tsv", ".txt") or p.parent == DATA
                  or p.name.startswith("r_"))]
    names = {p.relative_to(DATA).as_posix() for p in found}
    return sorted(n for n in names - INPUTS if Path(n).name not in TENX)


def _problems(path: Path) -> list[str]:
    if path.suffix != ".json":
        return ["has no room for versions; write it as JSON"]
    content = json.loads(path.read_text())
    versions = content.get("versions") if isinstance(content, dict) else None
    if not isinstance(versions, dict):
        return [("has no `versions`; its make_*.R should source tutorials/r_versions.R and "
                 "write `versions = r_versions()`")]
    out = [f"no version for {name}" for name in REQUIRED if name not in versions]
    return out + [f"{name} {v}, and renv.lock has {LOCKED.get(name)}"
                  for name, v in versions.items() if LOCKED.get(name) != v]


def test_the_files_that_are_not_references_exist():
    assert set(NOT_REFERENCES) <= set(_references())
    assert all((DATA / name).exists() for name in INPUTS)
    assert all((DATA / name).exists() for name in PRINTS_ONLY)


@pytest.mark.parametrize("name", [n for n in _references() if n not in NOT_REFERENCES])
def test_a_reference_names_the_versions_it_came_from(name):
    assert _problems(DATA / name) == []


@pytest.mark.parametrize("content,expected", [
    ({"values": [1]}, "has no `versions`"),
    ({"seurat": "6.0.1", "versions": {"R": LOCKED["R"], "Seurat": "6.0.1"}}, "no version for"),
    ({"versions": {**{n: LOCKED[n] for n in REQUIRED}, "Seurat": "5.5.1"}}, "Seurat 5.5.1, and"),
    ([1, 2], "has no `versions`"),
])
def test_a_reference_without_them_is_caught(tmp_path, content, expected):
    path = tmp_path / "new_r_reference.json"
    path.write_text(json.dumps(content))
    assert any(expected in p for p in _problems(path))


def test_a_table_beside_the_inputs_is_a_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "DATA", tmp_path)
    (tmp_path / "transfer").mkdir()
    for name in ("metadata.csv", "genes.tsv", "expected_scores.csv"):
        (tmp_path / "transfer" / name).write_text("cell\n")
    assert _references() == ["transfer/expected_scores.csv"]
    assert _problems(tmp_path / "transfer/expected_scores.csv")


def test_every_generator_writes_them():
    scripts = [p for p in DATA.glob("make_*.R") if p.name not in PRINTS_ONLY]
    assert len(scripts) > 25
    assert [p.name for p in scripts
            if not re.search(r"^[^#\n]*\bversions (=|<-) .*\br_versions\(",
                             p.read_text(), re.MULTILINE)] == []


def test_the_lock_file_is_the_seurat_the_port_targets():
    assert LOCKED["Seurat"] == "6.0.1" and LOCKED["Seurat"] in SEURAT_VERSIONS
    for name, package in LOCK["Packages"].items():
        assert package["Package"] == name and package["Version"]
        assert package["Source"] in ("Repository", "Bioconductor", "GitHub")
        assert package["Source"] != "GitHub" or package["RemoteSha"]
    # its R package is in a folder of its repository, where renv has to look for it
    assert LOCK["Packages"]["BPCells"]["RemoteSubdir"] == "r"


# ---------------------------------------------------------------------------
# The tutorials
# ---------------------------------------------------------------------------

VERIFY = sorted(TUTORIALS.glob("*_verify.R"))


@pytest.mark.parametrize("script", VERIFY, ids=lambda p: p.name)
def test_every_verify_script_records_its_versions_last(script):
    lines = script.read_text().splitlines()

    def at(start):
        found = [i for i, line in enumerate(lines) if line.startswith(start)]
        assert len(found) == 1, f"{script.name}: {start} on {len(found)} lines"
        return found[0]

    begin, end = at("begin_r_outputs("), at("write_r_versions(")
    writes = [i for i, line in enumerate(lines)
              if re.search(r"\b(write|write\.csv|write_json|writeLines|fwrite|ggsave)\(", line)]
    assert at("source(file.path(") < begin < min(writes) <= max(writes) < end


@pytest.mark.parametrize("script", VERIFY, ids=lambda p: p.name)
def test_every_comparison_checks_them(script):
    name = {"xenium_spatial_verify.R": "compare_xenium_anchors.py"}.get(
        script.name, script.name.replace("_verify.R", "_tutorial.py"))
    assert re.search(r"^\s*(versions = )?check_r_versions\(",
                     (TUTORIALS / name).read_text(), re.MULTILINE)


def _literals(node: ast.AST) -> set[str]:
    """The strings in ``node``, an f-string's fields as ``*``, without docstrings and
    without what goes to a message."""
    out, stack = set(), [node]
    while stack:
        n = stack.pop()
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant):
            continue
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") in (
                "print", "SystemExit", "add_argument"):
            continue
        if isinstance(n, ast.JoinedStr):
            out.add("".join(v.value if isinstance(v, ast.Constant) else "*" for v in n.values))
            continue
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            out.add(n.value)
        stack.extend(ast.iter_child_nodes(n))
    return out


def _r_files(strings: set[str]) -> set[str]:
    return {s for s in strings if re.fullmatch(r"r_[\w*]+\.(csv|json|txt)", s)}


def _unchecked(source: str) -> set[str]:
    """The R files a script names and does not hand to ``check_r_versions``: neither in
    the call nor in a variable of the function that the call is given."""
    tree = ast.parse(source)
    checked: set[str] = set()
    for function in [tree, *(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))]:
        calls = [n for n in ast.walk(function) if isinstance(n, ast.Call)
                 and getattr(n.func, "id", "") == "check_r_versions"]
        names, seen = {n.id for c in calls for n in ast.walk(c) if isinstance(n, ast.Name)}, set()
        for call in calls:
            checked |= _literals(call)
        while names - seen:
            name = (names - seen).pop()
            seen.add(name)
            for n in ast.walk(function):
                if isinstance(n, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == name
                        for target in n.targets for t in ast.walk(target)):
                    checked |= _literals(n.value)
                    names |= {v.id for v in ast.walk(n.value) if isinstance(v, ast.Name)}
    return {f for f in _r_files(_literals(tree)) if not any(fnmatch(f, c) for c in checked)}


@pytest.mark.parametrize("script", sorted(
    p for p in TUTORIALS.glob("*.py") if p.name != "r_versions.py"), ids=lambda p: p.name)
def test_every_r_file_a_script_reads_is_checked(script):
    assert _unchecked(script.read_text()) == set()


def test_a_file_left_out_of_the_check_is_found():
    source = ('def report():\n    need = ["r_a.csv", "py_a.csv"]\n'
              '    check_r_versions(FIG, [f for f in need if f])\n'
              '    read(FIG / "r_a.csv")\n    read(FIG / f"r_{b}.csv")\n')
    assert _unchecked(source) == {"r_*.csv"}


def test_each_folder_is_written_by_the_script_the_message_names():
    named = {}
    for folder, command in VERIFY_SCRIPTS.items():
        script = TUTORIALS / re.fullmatch(r"`Rscript tutorials/(\w+\.R)`", command).group(1)
        assert f'"{folder}"' in script.read_text(), folder
        named[script.name] = folder
    assert sorted(named) == [p.name for p in VERIFY]


def test_the_committed_tutorial_output_has_its_record():
    versions = check_r_versions(TUTORIALS / "figures_spatial", ["r_reference.json"])
    assert versions["Seurat"] == "6.0.1"


@pytest.fixture
def figures(tmp_path):
    (tmp_path / "r_calls.csv").write_text("cell\nc1\n")
    record_r_versions(tmp_path)
    return tmp_path


@pytest.mark.parametrize("seurat", ["5.5.1", "6.0.1"])
def test_either_published_seurat_is_accepted_and_named(figures, capsys, seurat):
    record_r_versions(figures, seurat)
    assert check_r_versions(figures, ["r_calls.csv"])["Seurat"] == seurat
    assert f"Seurat {seurat} " in capsys.readouterr().out


def test_another_seurat_is_refused(figures):
    record_r_versions(figures, "6.1.0")
    with pytest.raises(StaleReferenceError, match="came from Seurat 6.1.0"):
        check_r_versions(figures, ["r_calls.csv"])


def test_an_output_without_a_record_is_refused(figures):
    (figures / "r_versions.json").unlink()
    with pytest.raises(StaleReferenceError, match="is missing"):
        check_r_versions(figures, ["r_calls.csv"])


@pytest.mark.parametrize("text", ["", "{", "[]", "null", "{}", '{"versions": []}',
                                  '{"versions": {"R": "4.6.1"}, "files": null}'])
def test_a_record_that_cannot_be_read_is_refused(tmp_path, text):
    folder = tmp_path / "figures_hashing"
    folder.mkdir()
    (folder / "r_calls.csv").write_text("cell\n")
    (folder / "r_versions.json").write_text(text)
    with pytest.raises(StaleReferenceError, match=(
            r"cannot be read .*`Rscript tutorials/pbmc_hashing_verify\.R` again")):
        check_r_versions(folder, ["r_calls.csv"])


@pytest.mark.parametrize("name", REQUIRED)
def test_a_record_without_a_version_is_refused(figures, name):
    path = figures / "r_versions.json"
    record = json.loads(path.read_text())
    del record["versions"][name]
    path.write_text(json.dumps(record))
    with pytest.raises(StaleReferenceError, match=f"no version for {name}"):
        check_r_versions(figures, ["r_calls.csv"])


def test_a_file_from_another_run_is_refused(figures):
    """The record names the files it is about: one left behind by an older run, or
    written over since, has no known version."""
    (figures / "r_old.csv").write_text("cell\n")
    with pytest.raises(StaleReferenceError, match="r_old.csv was not written by"):
        check_r_versions(figures, ["r_calls.csv", "r_old.csv"])
    (figures / "r_calls.csv").write_text("cell\nc2\n")
    with pytest.raises(StaleReferenceError, match="r_calls.csv was changed after"):
        check_r_versions(figures, ["r_calls.csv"])


def _r_has_seurat() -> bool:
    if shutil.which("Rscript") is None:
        return False
    code = 'q(status = !all(sapply(c("Seurat", "jsonlite"), requireNamespace, quietly = TRUE)))'
    return subprocess.run(["Rscript", "-e", code], capture_output=True, check=False).returncode == 0


@pytest.mark.skipif(not _r_has_seurat(), reason="needs R with Seurat")
def test_what_r_writes_is_what_the_check_reads(tmp_path):
    script = tmp_path / "run.R"
    script.write_text(
        f'source("{TUTORIALS / "r_versions.R"}")\n'
        f'fig <- "{tmp_path}"\n'
        'writeLines("old", file.path(fig, "r_old.csv"))\n'
        'Sys.setFileTime(file.path(fig, "r_old.csv"), Sys.time() - 60)\n'
        "begin_r_outputs(fig)\n"
        'write.csv(data.frame(cell = "c1"), file.path(fig, "r_calls.csv"))\n'
        'write_r_versions(fig, c("Matrix", "notapackage"))\n')
    subprocess.run(["Rscript", str(script)], check=True, capture_output=True)
    record = json.loads((tmp_path / "r_versions.json").read_text())
    assert list(record["files"]) == ["r_calls.csv"]
    assert record["versions"]["notapackage"] == "not installed"
    assert set(REQUIRED) | {"Matrix"} <= set(record["versions"])
    if record["versions"]["Seurat"] in SEURAT_VERSIONS:
        assert check_r_versions(tmp_path, ["r_calls.csv"]) == record["versions"]
