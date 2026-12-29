"""Which Seurat an R output came from, checked before anything is compared with it.

Each ``tutorials/*_verify.R`` ends by writing ``r_versions.json`` beside its ``r_*``
files: the versions of R, Seurat, SeuratObject, sctransform and the packages the
tutorial leans on, and the md5 of every file that run wrote (``tutorials/r_versions.R``).
A CSV has no room for a version, and without one an output made on another Seurat reads
like a difference between Seurat and truecell. The comparisons call
:func:`check_r_versions` on the files they are about to read.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from .bands import StaleReferenceError

#: The Seurat versions the tutorials' published numbers were taken on.
SEURAT_VERSIONS = ("5.5.1", "6.0.1")
#: What every record names, spelled as in ``renv.lock``.
REQUIRED = ("R", "Seurat", "SeuratObject", "sctransform")
RECORD = "r_versions.json"
#: The script that writes each folder's R files.
VERIFY_SCRIPTS = {folder: f"`Rscript tutorials/{script}_verify.R`" for folder, script in {
    "figures": "pbmc3k",
    "figures_advanced": "pbmc8k_subclustering",
    "figures_anchors": "anchors",
    "figures_cellcycle": "thp1_cellcycle",
    "figures_de": "pbmc3k_de",
    "figures_dimreduc": "pbmc3k_dimreduc",
    "figures_hashing": "pbmc_hashing",
    "figures_integration": "ifnb_integration",
    "figures_lazy": "lazy_bpcells",
    "figures_mixscape": "thp1_mixscape",
    "figures_multimodal": "cbmc_citeseq",
    "figures_objects": "pbmc3k_objects",
    "figures_refmap": "panc8_reference_mapping",
    "figures_sct_integration": "ifnb_sct_integration",
    "figures_sct_reference": "panc8_sct_reference",
    "figures_sctransform": "pbmc3k_sctransform",
    "figures_sketch": "ifnb_sketch",
    "figures_spatial": "xenium_spatial",
    "figures_svf": "xenium_svf",
    "figures_visium": "visium",
}.items()}


def check_r_versions(folder: Path, files: Iterable[str], verbose: bool = True,
                     seurats: tuple[str, ...] = SEURAT_VERSIONS) -> dict[str, str]:
    """The versions the R run that wrote ``files`` in ``folder`` recorded.

    Raises :class:`~tutorials.bands.StaleReferenceError` when there is no record, when
    it cannot be read or lacks a version, when it names a Seurat not in ``seurats``, the ones
    the tutorial was checked against, and when one of ``files`` is not the file that run wrote.
    """
    script = VERIFY_SCRIPTS.get(folder.name, "the tutorial's *_verify.R")
    again = f"Run {script} again to write {folder.name}/ anew."
    path = folder / RECORD
    if not path.exists():
        raise StaleReferenceError(f"{folder.name}/{RECORD} is missing, so nothing says which "
                                  f"Seurat the R files there came from. {again}")
    try:
        record = json.loads(path.read_text())
    except ValueError:          # empty, cut short, not text
        record = None
    parts = [record.get(k) for k in ("versions", "files")] if isinstance(record, dict) else []
    if not parts or not all(isinstance(part, dict) for part in parts):
        raise StaleReferenceError(f"{folder.name}/{RECORD} cannot be read as the record of an "
                                  f"R run. {again}")
    versions, written = parts
    unnamed = [name for name in REQUIRED if not versions.get(name)]
    if unnamed:
        raise StaleReferenceError(f"{folder.name}/{RECORD} has no version for "
                                  f"{', '.join(unnamed)}. {again}")
    if versions["Seurat"] not in seurats:
        checked = ("The tutorials are" if seurats == SEURAT_VERSIONS else "This tutorial is")
        raise StaleReferenceError(
            f"The R files in {folder.name}/ came from Seurat {versions['Seurat']}. {checked} "
            f"checked against {' and '.join(seurats)}. {again}")
    for name in files:
        if written.get(name) != hashlib.md5((folder / name).read_bytes()).hexdigest():
            why = "changed after" if name in written else "not written by"
            raise StaleReferenceError(f"{folder.name}/{name} was {why} the run "
                                      f"{RECORD} describes. {again}")
    if verbose:
        print(f"R side: Seurat {versions['Seurat']} (SeuratObject {versions['SeuratObject']}, "
              f"sctransform {versions['sctransform']}, R {versions['R']})")
    return versions
