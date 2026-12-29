"""An object in one file, with its on-disk matrices left on disk.

:func:`save_truecell` and :func:`load_truecell` are Seurat's ``SaveSeuratRds`` and
``LoadSeuratRds``. The file is a pickle in which a :class:`~truecell.LazyMatrix`, in any
layer of any assay, is a reference to its folder: where the folder is, and enough of the
matrix to recognise it. A plain ``pickle.dump`` keeps the whole matrix instead.
"""
from __future__ import annotations

import copyreg
import hashlib
import os
import pickle
import shutil
import uuid
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .lazy import LazyMatrix, open_lazy_matrix

if TYPE_CHECKING:
    from .truecell import Truecell

ON_DISK = ("keep", "copy", "move")


def save_truecell(obj: Truecell, file: str | os.PathLike, on_disk: str = "keep") -> Path:
    """Save an object to a file. Its on-disk matrices are not read into the file.

    Mirrors R's ``SaveSeuratRds()``. The file has everything the object has, except that
    a :class:`~truecell.LazyMatrix` is a reference to its folder, so keep the folder.
    Read it back with :func:`load_truecell`.

    Parameters
    ----------
    file    : the file to write. One that exists is replaced, once the new one is complete
    on_disk : what happens to the folders of the on-disk matrices. ``"keep"`` leaves them
              where they are. ``"copy"`` puts a copy next to ``file``, so that the two can
              be moved or sent together; the object goes on using the original. ``"move"``
              moves them there, and the object uses the new place. Another object that uses
              a moved folder has to be given the new one. Nothing is overwritten: if the
              name is taken by something else, the folder becomes ``counts_2``, and so on.
              Seurat's default is to move (``move = TRUE``)

    Returns
    -------
    Path
        The file, as an absolute path.
    """
    from .truecell import Truecell

    if not isinstance(obj, Truecell):
        raise TypeError(f"save_truecell saves a Truecell object, not a {type(obj).__name__}.")
    if on_disk not in ON_DISK:
        raise ValueError(f"on_disk {on_disk!r} is not one of 'keep', 'copy' and 'move'.")
    target = Path(file).expanduser().absolute()
    if target.is_dir():
        raise IsADirectoryError(f"'{target}' is a folder; give the name of a file.")
    if not target.parent.is_dir():
        raise FileNotFoundError(f"There is no folder '{target.parent}' to save in.")

    # Written under another name first, so that an error leaves an older file as it was.
    real = target.resolve()                     # a link stays a link
    unfinished = real.with_name(f".{real.name}.{uuid.uuid4().hex}")
    try:
        with open(unfinished, "xb") as out:
            pickler = pickle.Pickler(out, protocol=pickle.HIGHEST_PROTOCOL)
            pickler.dispatch_table = copyreg.dispatch_table.copy()
            pickler.dispatch_table[LazyMatrix] = _References(real.parent, on_disk)
            pickler.dump(obj)
        if real.exists():
            shutil.copymode(real, unfinished)
        os.replace(unfinished, real)
    except BaseException:
        unfinished.unlink(missing_ok=True)
        raise
    return target


def load_truecell(
    file: str | os.PathLike, folder: str | os.PathLike | None = None
) -> Truecell:
    """Read an object that :func:`save_truecell`, or ``pickle``, wrote.

    Mirrors R's ``LoadSeuratRds()``. On-disk matrices are opened, not read. Each is looked
    for where it was relative to the file, then where it was on the computer that saved it.
    One that is missing, or a folder that now holds another matrix, raises an error that
    names the folder; Seurat warns and returns the object without the layer.

    Load only files you trust: reading a pickle can run any code its author put in it.

    Parameters
    ----------
    file   : the file to read
    folder : where the on-disk matrices are now, if they have moved: the folder of the
             matrix, or the one that has the folders of all of them. They are recognised by
             their content, so they may have new names
    """
    from .truecell import Truecell

    source = Path(file).expanduser().absolute()
    if folder is not None:
        folder = Path(folder).expanduser().absolute()
        if not folder.is_dir():
            raise FileNotFoundError(f"There is no folder '{folder}'.")
    with open(source, "rb") as stream:
        if stream.read(1) != b"\x80":           # how every binary pickle starts
            raise ValueError(f"'{source}' was not written by save_truecell or pickle.")
        stream.seek(0)
        obj = _Unpickler(stream, source.resolve().parent, folder).load()
    if not isinstance(obj, Truecell):
        raise TypeError(f"'{source}' holds a {type(obj).__name__}, not a Truecell object.")
    return obj


def _fingerprint(matrix: LazyMatrix) -> dict[str, Any]:
    """What a matrix is recognised by, without reading it whole.

    Its size, how many values each cell has, and up to 64 stretches of 4,096 values with
    their genes. A change to single values between those goes unnoticed.
    """
    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.asarray(matrix._indptr).astype("<i8").tobytes())
    length, stretches = 4096, 64
    if matrix.nnz <= length * stretches:
        starts = np.arange(0, matrix.nnz, length)
    else:
        starts = np.linspace(0, matrix.nnz - length, stretches).astype(np.int64)
    for start in starts:
        digest.update(np.asarray(matrix._data[start:start + length]).tobytes())
        digest.update(np.asarray(matrix._indices[start:start + length]).astype("<i8").tobytes())
    return {"shape": matrix.shape, "nnz": matrix.nnz, "dtype": str(matrix.dtype),
            "digest": digest.hexdigest()}


def _opened(folder: Path, fingerprint: dict[str, Any]) -> tuple[LazyMatrix | None, str]:
    """The matrix in ``folder`` if it is the one described, or why not."""
    if not folder.is_dir():
        return None, "is not there"
    try:
        matrix = open_lazy_matrix(folder)
        found = _fingerprint(matrix)
    except FileNotFoundError:
        return None, "has no complete on-disk matrix in it"
    except (OSError, ValueError, KeyError, AttributeError, TypeError, EOFError) as e:
        return None, f"cannot be read ({e})"
    if found == fingerprint:
        return matrix, ""
    if found["shape"] != fingerprint["shape"]:
        sizes = [f"{rows:,} × {columns:,}"
                 for rows, columns in (found["shape"], fingerprint["shape"])]
        return None, f"holds another matrix ({sizes[0]}, not {sizes[1]})"
    return None, "holds another matrix of the same size"


class _References:
    """What a pickler writes for a :class:`LazyMatrix`: how to call :func:`_open_saved`."""

    def __init__(self, beside: Path, on_disk: str) -> None:
        self.beside, self.on_disk = beside, on_disk
        self.moved: dict[Path, Path] = {}       # from where to where

    def __call__(self, matrix: LazyMatrix) -> tuple[Callable, tuple]:
        if matrix._indptr is None:
            raise ValueError(f"The on-disk matrix '{matrix.path}' is closed. Open it again with "
                             "open_lazy_matrix and put it back in its layer.")
        fingerprint = _fingerprint(matrix)
        folder = _folder_of(matrix)
        if folder in self.moved:                # two matrices opened from one folder
            folder = self.moved[folder]
            _use(matrix, open_lazy_matrix(folder))
        stored, why_not = _opened(folder, fingerprint)
        if stored is None:
            raise ValueError(
                f"The folder of an on-disk matrix, '{folder}', {why_not}, so the file cannot "
                "refer to it. The object may still have the matrix: write it to a new folder with "
                "write_lazy_matrix, put that in the layer and save again.")
        if self.on_disk != "keep":
            folder = self._placed(matrix, folder, fingerprint)
        try:
            relative = Path(os.path.relpath(folder.resolve(), self.beside)).as_posix()
        except ValueError:                      # another drive, on Windows
            relative = None
        return _open_saved, (str(folder), relative, fingerprint)

    def _placed(self, matrix: LazyMatrix, folder: Path, fingerprint: dict[str, Any]) -> Path:
        """The folder's place next to the file, after it was copied or moved there."""
        n = 1
        place = self.beside / folder.name
        while place.exists() or place.is_symlink():
            if place.resolve() == folder.resolve():
                return place
            if self.on_disk == "copy" and _opened(place, fingerprint)[0] is not None:
                return place                    # an earlier save's copy
            n += 1
            place = self.beside / f"{folder.name}_{n}"
        if self.on_disk == "copy":
            try:
                shutil.copytree(folder, place)
            except BaseException:
                shutil.rmtree(place, ignore_errors=True)
                raise
        else:
            # Let go of the files first: Windows does not move one that is open.
            for name in ("_data", "_indices", "_indptr"):
                setattr(matrix, name, None)
            try:
                shutil.move(folder, place)
            except BaseException:
                _use(matrix, open_lazy_matrix(folder))
                raise
            _use(matrix, open_lazy_matrix(place))
            self.moved[folder] = place
        return place


def _folder_of(matrix: LazyMatrix) -> Path:
    """The folder a matrix is read from, also if it was opened by a relative path and the
    working directory has changed since."""
    name = getattr(matrix._indptr, "filename", None)
    return Path(name).parent if name else matrix.path.absolute()


def _use(matrix: LazyMatrix, opened: LazyMatrix) -> None:
    for name in ("_path", "_data", "_indices", "_indptr"):
        setattr(matrix, name, getattr(opened, name))


def _open_saved(
    path: str, relative: str | None, fingerprint: dict[str, Any],
    beside: Path | None = None, folder: Path | None = None,
) -> LazyMatrix:
    """Open a matrix a file refers to. ``pickle.load`` gives the first three."""
    name = Path(path).name
    if folder is not None:
        inside = sorted(meta.parent for meta in folder.glob("*/meta.json"))
        places = [folder / name, folder, *inside]
    else:
        places = [Path(path)]
        if beside is not None and relative is not None:
            places.insert(0, Path(os.path.normpath(beside / relative)))
    reasons = {}
    for place in dict.fromkeys(places):
        matrix, why_not = _opened(place, fingerprint)
        if matrix is not None:
            return matrix
        reasons[place] = why_not
    looked = "; ".join(f"'{place}' {why_not}" for place, why_not in reasons.items())
    missing = all(why_not == "is not there" for why_not in reasons.values())
    raise (FileNotFoundError if missing else ValueError)(
        f"The on-disk matrix '{name}' of this object was not found: {looked}. If it has moved, "
        "give its folder: load_truecell(file, folder=...).")


class _Unpickler(pickle.Unpickler):
    """Opens on-disk matrices relative to the file, or in the folder given."""

    def __init__(self, stream, beside: Path, folder: Path | None) -> None:
        super().__init__(stream)
        self.beside, self.folder = beside, folder

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == (_open_saved.__module__, _open_saved.__name__):
            return partial(_open_saved, beside=self.beside, folder=self.folder)
        return super().find_class(module, name)
