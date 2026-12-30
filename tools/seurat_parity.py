#!/usr/bin/env python
"""Say, for every function Seurat exports, what truecell does about it.

Seurat's own export list is the one thing a new release changes without anyone
here noticing, so the list is kept in the repository and every entry on it has to
be classified. A release that adds an export turns ``tests/test_seurat_parity.py``
red until someone decides what truecell does about it.

    python tools/seurat_parity.py --refresh   # re-read the exports from R's Seurat
    python tools/seurat_parity.py --write     # regenerate docs/parity.md
    python tools/seurat_parity.py             # check the classification, print the tally

The classification lives in ``tests/data/seurat_parity.json``. Each export is one of

``ported``          truecell has it; ``truecell`` names where.
``partial``         truecell covers part of it; ``note`` says what is missing.
``planned``         not yet; ``milestone`` says which one of ROADMAP.md.
``not_applicable``  R plumbing or a service truecell will not call; ``note`` says why.

``object_entries`` classifies, in the same way, what SeuratObject has and Seurat does not
export again: its functions, and the methods R's own functions (``merge``, ``subset``, ``[[``)
have for a Seurat object. Names that start with a dot are SeuratObject's own business.

A ported or partial entry may carry ``checked``, how truecell's result was compared with
Seurat's: the ``test`` that does it in CI, the ``seurat`` version its numbers come from, and the
``agreement``, one of ``AGREEMENTS``. An entry without it is shown as having none recorded,
unless it carries ``"nothing_to_compare": true``: a class, or a name that only reads or sets what
the object stores.
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPORTS = ROOT / "tests" / "data" / "seurat_exports.json"
PARITY = ROOT / "tests" / "data" / "seurat_parity.json"
PAGE = ROOT / "docs" / "parity.md"

STATUSES = ("ported", "partial", "planned", "not_applicable")
AGREEMENTS = {
    "exact": "the same names, order and whole numbers",
    "rounding": "the same numbers up to rounding",
    "close": "a small difference, explained in the note or in the fidelity report",
}
# A bare name is looked up in these, in order. A dotted name is a path from the
# first module that has its head: "FOV.radius", "io.read_10x", "spatial.visium.read_scale_factors".
BASES = ("truecell", "truecell.spatial", "truecell.io", "truecell.plotting", "truecell.compat.anndata")

R_DUMP = """
suppressMessages(library(Seurat)); library(jsonlite)
source(commandArgs(TRUE)[2])
e <- sort(getNamespaceExports("Seurat"))
own <- function(f) {
  home <- environment(get(f, asNamespace("SeuratObject")))
  !is.null(home) && environmentName(topenv(home)) == "SeuratObject"
}
o <- grep("^[.%]", setdiff(getNamespaceExports("SeuratObject"), e), value = TRUE, invert = TRUE)
o <- Filter(own, o)
m <- getNamespaceInfo("SeuratObject", "S3methods")
m <- m[(m[, 2] == "Seurat" & !m[, 1] %in% c(o, e, ".DollarNames")) |
         (m[, 1] == "split" & m[, 2] == "Assay5"), 1:2]
o <- sort(c(o, paste0(m[, 1], ".", m[, 2])))
write_json(list(versions = r_versions(), exports = e, object_exports = o),
           commandArgs(TRUE)[1], auto_unbox = TRUE, pretty = TRUE)
"""


def load() -> tuple[dict, dict]:
    return json.loads(EXPORTS.read_text()), json.loads(PARITY.read_text())


def resolve(target: str):
    """Return the truecell object that ``target`` names, or raise ``LookupError``."""
    head, *rest = target.split(".")
    for base in BASES:
        try:
            obj = getattr(importlib.import_module(base), head)
        except (ImportError, AttributeError):
            continue
        try:
            for part in rest:
                obj = getattr(obj, part)
        except AttributeError:
            # "io.read_10x": the head was a submodule that import_module returned.
            continue
        return obj
    # A path through submodules that are not imported yet: "spatial.visium.read_scale_factors".
    for base in BASES[:1]:
        obj = importlib.import_module(base)
        try:
            for part in target.split("."):
                try:
                    obj = getattr(obj, part)
                except AttributeError:
                    obj = importlib.import_module(f"{obj.__name__}.{part}")
            return obj
        except (ImportError, AttributeError):
            pass
    raise LookupError(target)


def problems() -> list[str]:
    exports, parity = load()
    out = []
    for package, listed, entries in (("Seurat", exports["exports"], parity["entries"]),
                                     ("SeuratObject", exports["object_exports"], parity["object_entries"])):
        for name in listed:
            if name not in entries:
                out.append(f"{name}: {package} exports it and nothing says what truecell does about it")
        for name in entries:
            if name not in listed:
                out.append(f"{name}: classified, but {package} {exports['versions'][package]} "
                           "does not export it")
    for name, e in [*parity["entries"].items(), *parity["object_entries"].items()]:
        status = e.get("status")
        if status not in STATUSES:
            out.append(f"{name}: unknown status {status!r}")
        elif status in ("ported", "partial"):
            try:
                resolve(e["truecell"])
            except LookupError:
                out.append(f"{name}: truecell has no {e.get('truecell')!r}")
        elif status == "planned" and not e.get("milestone"):
            out.append(f"{name}: planned with no milestone")
        elif status == "not_applicable" and len(e.get("note", "")) < 15:
            out.append(f"{name}: not applicable needs a reason")
        if "nothing_to_compare" in e and ("checked" in e or status not in ("ported", "partial")):
            out.append(f"{name}: nothing to compare, but it is checked or not ported")
        if "checked" in e:
            out += [f"{name}: {what}" for what in _wrong_evidence(e, parity["seurat"])]
    return out


def _wrong_evidence(e: dict, target: str) -> list[str]:
    checked, out = e["checked"], []
    if e.get("status") not in ("ported", "partial"):
        out.append("checked, but not ported")
    if checked.get("agreement") not in AGREEMENTS:
        out.append(f"unknown agreement {checked.get('agreement')!r}")
    if checked.get("seurat") != target:
        out.append(f"checked against Seurat {checked.get('seurat')}, and the port follows {target}")
    test = ROOT / str(checked.get("test"))
    if not (test.is_file() and test.name.startswith("test_")):
        out.append(f"there is no test {checked.get('test')!r}")
    else:
        text, name = test.read_text(), str(e.get("truecell")).split(".")[-1]
        if not re.search(rf"\b{re.escape(name)}\b", text):
            out.append(f"{checked['test']} does not name {name}")
        if target not in text:
            out.append(f"{checked['test']} does not say it is about Seurat {target}")
    return out


def _evidence(e: dict) -> str:
    if e.get("nothing_to_compare"):
        return "nothing to compare"
    if "checked" not in e:
        return "none recorded"
    test = e["checked"]["test"]
    return (f"{e['checked']['agreement']}, {e['checked']['seurat']} "
            f"([test](https://github.com/GenomicAI/truecell/blob/main/{test}))")


def tally(entries: str = "entries") -> Counter:
    return Counter(e["status"] for e in load()[1][entries].values())


def render() -> str:
    exports, parity = load()
    entries = parity["entries"]
    t = tally()
    lines = [
        "# Seurat parity",
        "",
        (f"Every function, S4 class (shown as `.__C__<name>`) and operator Seurat {exports['versions']['Seurat']} exports, "
         "and what truecell does about it. "
         "The page is generated by `tools/seurat_parity.py` from "
         "`tests/data/seurat_parity.json`. A test fails when Seurat exports something "
         "nobody has classified, so a new Seurat release cannot slip past unnoticed."),
        "",
        (f"**{len(entries)} exports:** {t['ported']} ported, {t['partial']} partly covered, "
         f"{t['planned']} planned, {t['not_applicable']} not applicable "
         "(R plumbing, or a service truecell will not call)."),
        "",
        "Milestones are those of [`ROADMAP.md`](https://github.com/GenomicAI/truecell/blob/main/ROADMAP.md).",
        "",
        ("**Checked** says how the result was compared with Seurat's in a test that runs in CI, "
         "and with which version:"),
        "",
        *[f"- *{level}*: {what};" for level, what in AGREEMENTS.items()],
        ("- *nothing to compare*: a class, or a name that only reads or sets what the object "
         "stores, so there is no result;"),
        ("- *none recorded*: nobody has written the evidence down here yet. Many of these have a "
         "test or a tutorial against Seurat all the same; see the "
         "[fidelity report](fidelity.md)."),
        "",
    ]
    lines += _sections(entries, "##")
    extra = parity["object_entries"]
    t = tally("object_entries")
    lines += [
        f"## SeuratObject ({len(extra)})", "",
        (f"What SeuratObject {exports['versions']['SeuratObject']} has and Seurat does not export again: "
         "its functions, and the methods that R's own functions have for a Seurat object "
         "(`merge.Seurat` is what `merge(object)` runs). Names that start with a dot are left out. "
         f"{t['ported']} ported, {t['partial']} partly covered, {t['planned']} planned, "
         f"{t['not_applicable']} not applicable."),
        "",
    ]
    lines += _sections(extra, "###")
    return "\n".join(lines)


def _sections(entries: dict, heading: str) -> list[str]:
    lines = []
    titles = {"ported": "Ported", "partial": "Partly covered", "planned": "Planned",
              "not_applicable": "Not applicable"}
    for status in STATUSES:
        rows = [(n, e) for n, e in entries.items() if e["status"] == status]
        if not rows:
            continue
        lines += [f"{heading} {titles[status]} ({len(rows)})", ""]
        if status in ("ported", "partial"):
            lines += ["| Seurat | truecell | Checked | Note |", "|---|---|---|---|"]
            lines += [f"| `{n}` | `{e['truecell']}` | {_evidence(e)} | {e.get('note', '')} |" for n, e in rows]
        elif status == "planned":
            lines += ["| Seurat | Milestone | Note |", "|---|---|---|"]
            lines += [f"| `{n}` | {e['milestone']} | {e.get('note', '')} |"
                      for n, e in sorted(rows, key=lambda r: (r[1]["milestone"], r[0]))]
        else:
            lines += ["| Seurat | Why not |", "|---|---|"]
            lines += [f"| `{n}` | {e['note']} |" for n, e in rows]
        lines.append("")
    return lines


def refresh() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "dump.R"
        script.write_text(R_DUMP)
        subprocess.run(["Rscript", str(script), str(EXPORTS), str(ROOT / "tutorials" / "r_versions.R")],
                       check=True)
    # one export per line, so a new release shows as the lines it adds
    EXPORTS.write_text(json.dumps(json.loads(EXPORTS.read_text()), indent=1))
    print(f"wrote {EXPORTS.relative_to(ROOT)}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--refresh", action="store_true", help="re-read the export list from R's Seurat")
    p.add_argument("--write", action="store_true", help="regenerate docs/parity.md")
    args = p.parse_args(argv)
    if args.refresh:
        refresh()
    if args.write:
        PAGE.write_text(render())
        print(f"wrote {PAGE.relative_to(ROOT)}")
    bad = problems()
    for line in bad:
        print("PROBLEM", line)
    t = tally()
    print(", ".join(f"{k} {t[k]}" for k in STATUSES), f"({sum(t.values())} exports)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
