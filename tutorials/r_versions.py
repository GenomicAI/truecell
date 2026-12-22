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


def check_r_versions(folder: Path, files: Iterable[str], verbose: bool = True) -> dict[str, str]:
    """The versions the R run that wrote ``files`` in ``folder`` recorded.

    Raises :class:`~tutorials.bands.StaleReferenceError` when there is no record, when
    it lacks a version, when it names a Seurat not in :data:`SEURAT_VERSIONS`, and when
    one of ``files`` is not the file that run wrote.
    """
    again = f"Run the tutorial's *_verify.R again to write {folder.name}/ anew."
    path = folder / RECORD
    if not path.exists():
        raise StaleReferenceError(f"{folder.name}/{RECORD} is missing, so nothing says which "
                                  f"Seurat the R files there came from. {again}")
    record = json.loads(path.read_text())
    versions = record.get("versions") or {}
    unnamed = [name for name in REQUIRED if not versions.get(name)]
    if unnamed:
        raise StaleReferenceError(f"{folder.name}/{RECORD} has no version for "
                                  f"{', '.join(unnamed)}. {again}")
    if versions["Seurat"] not in SEURAT_VERSIONS:
        raise StaleReferenceError(
            f"The R files in {folder.name}/ came from Seurat {versions['Seurat']}. The tutorials "
            f"are checked against {' and '.join(SEURAT_VERSIONS)}. {again}")
    written = record.get("files") or {}
    for name in files:
        if written.get(name) != hashlib.md5((folder / name).read_bytes()).hexdigest():
            why = "changed after" if name in written else "not written by"
            raise StaleReferenceError(f"{folder.name}/{name} was {why} the run "
                                      f"{RECORD} describes. {again}")
    if verbose:
        print(f"R side: Seurat {versions['Seurat']} (SeuratObject {versions['SeuratObject']}, "
              f"sctransform {versions['sctransform']}, R {versions['R']})")
    return versions
