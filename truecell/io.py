"""Read count matrices from disk: Seurat's ``Read10X`` family.

=====================================  ======================================
truecell                               Seurat
=====================================  ======================================
:func:`read_10x`                       ``Read10X``
:func:`read_10x_h5`                    ``Read10X_h5``
:func:`read_mtx`                       ``ReadMtx``
:func:`read_starsolo`                  ``ReadSTARsolo``
:func:`read_parse_bio`                 ``ReadParseBio``
:func:`read_10x_probe_metadata`        ``Read10X_probe_metadata``
=====================================  ======================================

Every reader returns ``(matrix, feature_names, cell_names)``, the matrix a
features x cells ``scipy.sparse.csc_matrix`` in the dtype the file stores. Where
Seurat returns a list of matrices (several feature types, or several genomes in
one HDF5 file) the reader returns a ``dict`` of those tuples, keyed and ordered the
way Seurat names and orders its list.

Each function follows its Seurat counterpart's rules, which are checked against
Seurat 6.0.1 on planted cases in ``tests/test_readers_vs_seurat.py``: duplicate
names made unique with R's ``make.unique``, a feature literally named ``NA``
replaced by its ID, barcodes prefixed when several runs are read together, and the
order feature types and genomes come back in.
"""
from __future__ import annotations

import csv
import gzip
import io as _io
import re
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp

PathLike = str | Path
Triple = tuple[sp.csc_matrix, list[str], list[str]]
# A Triple and each feature's type, None where the file names none.
TypedMatrix = tuple[sp.csc_matrix, list[str], list[str], list[str | None] | None]

#: Seurat moves this type to the front of the list ``Read10X`` returns.
_GENE_EXPRESSION = "Gene Expression"


# ---------------------------------------------------------------------------
# Read10X
# ---------------------------------------------------------------------------

def read_10x(
    data_dir: PathLike | Sequence[PathLike] | Mapping[str, PathLike],
    gene_column: int = 2,
    cell_column: int = 1,
    unique_features: bool = True,
    strip_suffix: bool = False,
    *,
    var_names: str | None = None,
    make_unique: bool | None = None,
) -> Triple | dict[str, Triple]:
    """Read Cell Ranger's matrix-market output (Seurat's ``Read10X``).

    Reads ``matrix.mtx``, ``barcodes.tsv`` and ``genes.tsv`` (Cell Ranger 2), or
    the gzipped ``matrix.mtx.gz``, ``barcodes.tsv.gz`` and ``features.tsv.gz``
    (Cell Ranger 3 and later).

    Parameters
    ----------
    data_dir        : one directory, or several. Several are read in order and their
                      cells put side by side, each barcode prefixed as Seurat does:
                      ``"<name>_<barcode>"`` when given as a ``dict`` of
                      ``{name: directory}``, ``"<i>_<barcode>"`` (1-based) when given
                      as a list. A single directory leaves barcodes as they are.
    gene_column     : 1-based column of the features file to name features by;
                      2 (gene symbols, Seurat's default) or 1 (Ensembl IDs).
    cell_column     : 1-based column of the barcodes file, when it has more than one.
    unique_features : make duplicate feature names unique with R's ``make.unique``
                      (default ``True``). With ``False`` Seurat leaves the matrix
                      without row names; truecell returns the names as read.
    strip_suffix    : drop the ``-1`` Cell Ranger appends to barcodes. As in Seurat,
                      only when *every* barcode ends in ``-1``.
    var_names       : older spelling of ``gene_column``: ``"gene_symbols"`` is 2 and
                      ``"gene_ids"`` is 1.
    make_unique     : older spelling of ``unique_features``.

    Returns
    -------
    ``(matrix, feature_names, cell_names)``, or, when the features file has a type
    column with more than one type (CITE-seq antibody capture, CRISPR guides), a
    ``dict`` of those tuples keyed by type: ``"Gene Expression"`` first, then the
    rest in alphabetical (code-point) order, as Seurat's ``factor()`` orders them
    under the C locale.

    Notes
    -----
    A feature whose name is missing (an empty field is not missing, but the string
    ``NA`` is, as R reads it) takes its name from the other column, with a warning.

    Two departures from Seurat, both where Seurat would go on silently: a directory
    holding the uncompressed Cell Ranger 3 files (``features.tsv`` and no
    ``genes.tsv``) is read, where Seurat stops for want of ``barcodes.tsv.gz``; and
    several directories whose features differ raise an error, where Seurat binds the
    matrices by position and labels them with the first directory's names.
    """
    if isinstance(gene_column, str):
        # The second positional argument used to be `var_names`.
        gene_column, var_names = 2, gene_column
    gene_column = _resolve_alias("gene_column", gene_column, 2, "var_names", var_names,
                                 {"gene_symbols": 2, "gene_ids": 1})
    unique_features = _resolve_alias("unique_features", unique_features, True,
                                     "make_unique", make_unique, None)

    dirs: list[Path]
    if isinstance(data_dir, Mapping):
        dirs = [Path(v) for v in data_dir.values()]
        prefixes = [f"{name}_" for name in data_dir]
    else:
        given = [data_dir] if isinstance(data_dir, (str, Path)) else list(data_dir)
        dirs = [Path(d) for d in given]
        prefixes = [""] if len(dirs) < 2 else [f"{i}_" for i in range(1, len(dirs) + 1)]

    per_run: list[dict[str, Triple]] = []
    for run_dir, prefix in zip(dirs, prefixes):
        parts = _read_10x_run(run_dir, gene_column, cell_column, unique_features, strip_suffix)
        per_run.append({k: (m, f, [prefix + c for c in bc]) for k, (m, f, bc) in parts.items()})

    types = list(per_run[0])
    for k, parts in enumerate(per_run[1:], start=2):
        if list(parts) != types:
            raise ValueError(
                f"Directory {k} has feature types {list(parts)}, but the first has {types}.")
    combined: dict[str, Triple] = {}
    for t in types:
        mats: list[sp.csc_matrix] = []
        cells: list[str] = []
        features = per_run[0][t][1]
        for k, parts in enumerate(per_run, start=1):
            m, f, c = parts[t]
            if f != features:
                raise ValueError(
                    f"Directory {k} lists different {t!r} features from the first; "
                    "Seurat would bind them by position and keep the first directory's "
                    "names, which mislabels every row that differs.")
            mats.append(m)
            cells.extend(c)
        combined[t] = (sp.hstack(mats, format="csc"), list(features), cells)
    if len(combined) == 1:
        return next(iter(combined.values()))
    return combined


def _read_10x_all_features(run: PathLike, gene_column: int = 2) -> TypedMatrix:
    """One directory with every feature in file order, and each feature's type.

    For truecell's own loaders (``load_xenium``, ``load_visium``, the bundled
    datasets), which take the whole matrix and sort the features by type themselves, as
    Seurat's ``ReadXenium`` does with the list ``Read10X`` returns. The types are
    ``None`` when the features file has no type column, and one is ``None`` when its line
    ends before that column.
    """
    return _read_10x_files(Path(run), gene_column, 1, True, False)


def _read_10x_run(run: Path, gene_column: int, cell_column: int,
                  unique_features: bool, strip_suffix: bool) -> dict[str, Triple]:
    """One directory, split by feature type. The key is ``""`` when it names no types."""
    data, names, cells, types = _read_10x_files(run, gene_column, cell_column,
                                                unique_features, strip_suffix)
    if types is None or None in types:
        return {"": (data, names, cells)}
    levels = sorted({t for t in types if t is not None})
    if _GENE_EXPRESSION in levels:
        levels = [_GENE_EXPRESSION] + [t for t in levels if t != _GENE_EXPRESSION]
    out: dict[str, Triple] = {}
    for t in levels:
        idx = [i for i, x in enumerate(types) if x == t]
        out[t] = (data[idx, :], [names[i] for i in idx], list(cells))
    return out


def _read_10x_files(run: Path, gene_column: int, cell_column: int,
                    unique_features: bool, strip_suffix: bool) -> TypedMatrix:
    """The three files of one directory: matrix, feature names, cells, feature types."""
    if not run.is_dir():
        raise FileNotFoundError(f"Directory provided does not exist: {run}")
    if (run / "genes.tsv").exists():
        barcodes, features, matrix = run / "barcodes.tsv", run / "genes.tsv", run / "matrix.mtx"
    elif (run / "features.tsv.gz").exists() or not (run / "features.tsv").exists():
        barcodes, features, matrix = (run / "barcodes.tsv.gz", run / "features.tsv.gz",
                                      run / "matrix.mtx.gz")
    else:
        # Uncompressed Cell Ranger 3 layout; Seurat does not read this one.
        barcodes, features, matrix = run / "barcodes.tsv", run / "features.tsv", run / "matrix.mtx"
    for label, path in (("Barcode", barcodes), ("Gene name or features", features),
                        ("Expression matrix", matrix)):
        if not path.exists():
            raise FileNotFoundError(f"{label} file missing. Expecting {path.name} in {run}")

    data = _read_mtx(matrix)
    barcode_rows = _read_table(barcodes, sep="\t")
    if any(len(r) > 1 for r in barcode_rows):
        cells = [_column(r, cell_column, "cell_column", barcodes) for r in barcode_rows]
    else:
        # Seurat reads a one-column file whole, line by line.
        cells = _read_lines(barcodes)
    if strip_suffix:
        cells = _strip_suffix(cells)

    rows = _read_table(features, sep="\t")
    ncol = min(len(r) for r in rows) if rows else 0
    if gene_column > ncol:
        raise ValueError(
            f"gene_column was set to {gene_column} but {features.name} only has {ncol} "
            f"columns. Try setting gene_column to a value <= {ncol}.")
    raw = [r[gene_column - 1] for r in rows]
    if any(n is None for n in raw):
        warnings.warn("Some features names are NA. Replacing NA names with ID from the "
                      "opposite column requested", stacklevel=4)
        other = 1 if gene_column == 2 else 2
        raw = [r[other - 1] if n is None else n for n, r in zip(raw, rows)]
    names = _na_as_text(raw)
    if unique_features:
        names = _make_unique(names)
    _check_shape(data, names, cells)
    types = [_na_as_text(r[2:3])[0] if len(r) > 2 else None for r in rows]
    return data, names, cells, types if any(types) else None


# ---------------------------------------------------------------------------
# ReadMtx and the readers built on it
# ---------------------------------------------------------------------------

def read_mtx(
    mtx: PathLike,
    cells: PathLike,
    features: PathLike,
    cell_column: int = 1,
    feature_column: int = 2,
    cell_sep: str = "\t",
    feature_sep: str = "\t",
    skip_cell: int = 0,
    skip_feature: int = 0,
    mtx_transpose: bool = False,
    unique_features: bool = True,
    strip_suffix: bool = False,
) -> Triple:
    """Read a Matrix Market file and its barcode and feature lists (Seurat's ``ReadMtx``).

    For count matrices that are not laid out the way Cell Ranger writes them. Any of
    the three files may be gzipped.

    Parameters
    ----------
    mtx             : the Matrix Market file.
    cells           : the barcode list.
    features        : the feature list.
    cell_column     : 1-based column of ``cells`` holding the cell names.
    feature_column  : 1-based column of ``features`` holding the feature names.
    cell_sep        : field separator of ``cells``.
    feature_sep     : field separator of ``features``.
    skip_cell       : lines to skip at the top of ``cells`` (a header is one).
    skip_feature    : lines to skip at the top of ``features``.
    mtx_transpose   : the file stores cells x features; transpose it.
    unique_features : make duplicate feature names unique with R's ``make.unique``.
    strip_suffix    : drop a ``-1`` suffix, only if every barcode has one.

    Notes
    -----
    Seurat also accepts URLs here and downloads them. truecell reads local files
    only and raises on a URL rather than reach the network.
    """
    paths = {"expression matrix": mtx, "barcode list": cells, "feature list": features}
    for label, value in paths.items():
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", str(value)):
            raise NotImplementedError(
                f"The {label} is a URL ({value}); truecell reads local files only. "
                "Download it first.")
        if not Path(value).exists():
            raise FileNotFoundError(f"Cannot find {label} at {value}")

    cell_rows = _read_table(Path(cells), sep=cell_sep, skip=skip_cell)
    bcols = min((len(r) for r in cell_rows), default=0)
    if bcols < cell_column:
        raise ValueError(
            f"cell_column was set to {cell_column} but {cells} only has {bcols} columns. "
            f"Try setting cell_column to a value <= {bcols}.")
    cell_names = _na_as_text([r[cell_column - 1] for r in cell_rows])
    if strip_suffix:
        cell_names = _strip_suffix(cell_names)

    feature_rows = _read_table(Path(features), sep=feature_sep, skip=skip_feature)
    fcols = min((len(r) for r in feature_rows), default=0)
    if fcols < feature_column:
        raise ValueError(
            f"feature_column was set to {feature_column} but {features} only has {fcols} "
            f"column(s). Try setting feature_column to a value <= {fcols}.")
    raw = [r[feature_column - 1] for r in feature_rows]
    if any(n is None for n in raw):
        other = 1 if feature_column == 2 else 2
        if other > fcols:
            raise ValueError(f"Some features names are NA in column {feature_column}. "
                             "Try specifiying a different column.")
        warnings.warn(f"Some features names are NA in column {feature_column}. Replacing NA "
                      f"names with ID from column {other}.", stacklevel=2)
        raw = [r[other - 1] if n is None else n for n, r in zip(raw, feature_rows)]
    names = _na_as_text(raw)
    if unique_features:
        names = _make_unique(names)

    data = _read_mtx(Path(mtx))
    if mtx_transpose:
        data = data.T.tocsc()
    if len(cell_names) != data.shape[1]:
        hint = "Try increasing `skip_cell`. " if len(cell_names) > data.shape[1] else ""
        raise ValueError(f"Matrix has {data.shape[1]} columns but found {len(cell_names)} "
                         f"barcodes. {hint}")
    if len(names) != data.shape[0]:
        hint = "Try increasing `skip_feature`. " if len(names) > data.shape[0] else ""
        raise ValueError(f"Matrix has {data.shape[0]} rows but found {len(names)} "
                         f"features. {hint}")
    return data, names, cell_names


def read_starsolo(data_dir: PathLike, **kwargs) -> Triple:
    """Read STARsolo's output (Seurat's ``ReadSTARsolo``).

    ``data_dir`` is one of STARsolo's matrix directories, such as
    ``Solo.out/Gene/filtered``, holding ``matrix.mtx``, ``barcodes.tsv`` and
    ``features.tsv``. Other keyword arguments go to :func:`read_mtx`, as Seurat's
    ``...`` go to ``ReadMtx``.
    """
    d = Path(data_dir)
    return read_mtx(d / "matrix.mtx", d / "barcodes.tsv", d / "features.tsv", **kwargs)


def read_parse_bio(data_dir: PathLike) -> Triple:
    """Read Parse Biosciences split-pipe output (Seurat's ``ReadParseBio``).

    ``data_dir`` is a ``DGE_filtered`` (or ``DGE_unfiltered``) directory holding one
    ``.mtx`` file, stored cells x genes, with ``cell_metadata.csv`` and
    ``all_genes.csv``. Cells are named by the first column of the metadata and genes
    by the second column of the gene list, each after its header line.

    Seurat's ``ReadParseBio`` takes ``...`` and never passes them on, so there is
    nothing to forward here.
    """
    d = Path(data_dir)
    # Seurat's list.files(pattern = ".mtx"): a regular expression, so the dot
    # matches any character.
    found = sorted(p for p in d.iterdir() if re.search(r".mtx", p.name)) if d.is_dir() else []
    if len(found) != 1:
        raise FileNotFoundError(
            f"Expected one .mtx file in {d}, found {len(found)}: {[p.name for p in found]}")
    return read_mtx(found[0], d / "cell_metadata.csv", d / "all_genes.csv",
                    cell_column=1, feature_column=2, cell_sep=",", feature_sep=",",
                    skip_cell=1, skip_feature=1, mtx_transpose=True)


# ---------------------------------------------------------------------------
# HDF5
# ---------------------------------------------------------------------------

def read_10x_h5(
    filename: PathLike,
    use_names: bool = True,
    unique_features: bool = True,
) -> Triple | dict:
    """Read a Cell Ranger HDF5 matrix (Seurat's ``Read10X_h5``).

    Reads both layouts: Cell Ranger 3 and later (one ``matrix`` group with a
    ``features`` subgroup) and Cell Ranger 2 (one group per genome). Needs
    ``h5py``, which the ``anndata`` extra installs.

    Parameters
    ----------
    filename        : the ``.h5`` file, such as ``filtered_feature_bc_matrix.h5``.
    use_names       : name features by gene symbol (``True``) or by ID.
    unique_features : make duplicate feature names unique with R's ``make.unique``.

    Returns
    -------
    ``(matrix, feature_names, cell_names)`` for a file with one genome and one
    feature type. Several feature types give a ``dict`` keyed by type, in the
    order the types first appear in the file (not sorted, unlike
    :func:`read_10x`), with ``"Protein Expression"`` divided by the file's
    ``protein_scaling_factor`` when it has one. A file with one feature type is
    not scaled, whatever the type, as in Seurat. Several genomes (Cell Ranger 2)
    give a ``dict`` keyed by genome, in name order.
    """
    try:
        import h5py
    except ImportError as err:  # pragma: no cover - h5py ships with the anndata extra
        raise ImportError("read_10x_h5 needs h5py: pip install h5py "
                          "(or truecell[anndata]).") from err
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    output: dict = {}
    with h5py.File(path, "r") as f:
        if "matrix" in f:
            feature_slot = "features/name" if use_names else "features/id"
        else:
            feature_slot = "gene_names" if use_names else "genes"
        # HDF5 lists links in name order, which is the order hdf5r's names() gives.
        for genome in sorted(k for k in f if isinstance(f[k], h5py.Group)):
            g = f[genome]
            shape = tuple(int(x) for x in g["shape"][()])
            mat = sp.csc_matrix((g["data"][()], g["indices"][()], g["indptr"][()]), shape=shape)
            features = _decode(g[feature_slot][()])
            barcodes = _decode(g["barcodes"][()])
            if unique_features:
                features = _make_unique(features)
            result: Triple | dict = (mat, features, barcodes)
            if "features" in g and "feature_type" in g["features"]:
                types = _decode(g["features/feature_type"][()])
                kinds = list(dict.fromkeys(types))
                if len(kinds) > 1:
                    split = {}
                    for t in kinds:
                        idx = [i for i, x in enumerate(types) if x == t]
                        split[t] = (mat[idx, :], [features[i] for i in idx], list(barcodes))
                    if "Protein Expression" in split and "protein_scaling_factor" in f.attrs:
                        factor = 1.0 / float(np.asarray(f.attrs["protein_scaling_factor"]).ravel()[0])
                        m, ft, bc = split["Protein Expression"]
                        split["Protein Expression"] = ((m * factor).tocsc(), ft, bc)
                    result = split
            output[genome] = result
    if len(output) == 1:
        return next(iter(output.values()))
    return output


def _read_10x_h5_all_features(filename: PathLike) -> TypedMatrix:
    """One HDF5 matrix with every feature in file order, and each feature's type.

    For :func:`truecell.load_visium`, as :func:`_read_10x_all_features` is for a
    matrix folder: the same matrix, features, barcodes and types, the names made unique
    with R's ``make.unique``, and the ``"Protein Expression"`` rows divided by the
    file's ``protein_scaling_factor``, as :func:`read_10x_h5` and Seurat's
    ``Read10X_h5`` divide them: only when the file holds more than one feature
    type, so a file of protein features alone keeps its counts. Reads Cell
    Ranger 3's layout and Cell Ranger 2's with one genome; a file with several
    genomes is an error, since there is no one matrix to read
    (``Load10X_Spatial`` keeps one layer per genome).
    """
    import h5py

    with h5py.File(Path(filename), "r") as f:
        genomes = sorted(k for k in f if isinstance(f[k], h5py.Group))
        if "matrix" in f:
            g, name_slot = f["matrix"], "features/name"
        elif len(genomes) == 1:
            g, name_slot = f[genomes[0]], "gene_names"
        else:
            raise ValueError(f"{filename} holds several genomes ({', '.join(genomes)}); "
                             "load_visium reads one matrix.")
        shape = tuple(int(x) for x in g["shape"][()])
        mat = sp.csc_matrix((g["data"][()], g["indices"][()], g["indptr"][()]), shape=shape)
        features = _make_unique(_decode(g[name_slot][()]))
        barcodes = _decode(g["barcodes"][()])
        types: list[str | None] | None = None
        if "features/feature_type" in g:
            types = list(_decode(g["features/feature_type"][()]))
        if types is not None and "protein_scaling_factor" in f.attrs:
            protein = np.array(types) == "Protein Expression"
            # Read10X_h5 scales only when it splits the file by type, so a file
            # whose features are all "Protein Expression" keeps its counts.
            if protein.any() and not protein.all():
                factor = float(np.asarray(f.attrs["protein_scaling_factor"]).ravel()[0])
                scale = np.where(protein, 1.0 / factor, 1.0)
                mat = sp.csc_matrix(sp.diags(scale) @ mat)
    return mat, features, barcodes, types


def read_10x_probe_metadata(data_dir: PathLike, filename: str = "raw_probe_bc_matrix.h5"):
    """Probe names and regions from a Cell Ranger probe-level HDF5 file.

    Seurat's ``Read10X_probe_metadata``. Returns a ``pandas.DataFrame`` with columns
    ``probe.name`` and ``probe.region``, one row per probe (names are not made
    unique), or ``None`` when the file has no ``matrix/features/probe_region``,
    as Seurat returns ``NULL``.
    """
    import h5py
    import pandas as pd

    path = Path(data_dir) / filename
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with h5py.File(path, "r") as f:
        if "matrix/features/probe_region" not in f:
            return None
        return pd.DataFrame({
            "probe.name": _decode(f["matrix/features/name"][()]),
            "probe.region": _decode(f["matrix/features/probe_region"][()]),
        })


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_alias(name, value, default, alias_name, alias_value, mapping):
    """Reconcile a Seurat-named argument with the older truecell spelling of it.

    The older spelling wins when given, unless the new one was also set, to
    something other than its default, and the two disagree.
    """
    if alias_value is None:
        return value
    if mapping is not None and alias_value not in mapping:
        raise ValueError(f"{alias_name} must be one of {sorted(mapping)}, got {alias_value!r}.")
    converted = mapping[alias_value] if mapping is not None else alias_value
    if value != default and value != converted:
        raise ValueError(f"{name}={value!r} and {alias_name}={alias_value!r} disagree; "
                         f"pass only {name}.")
    return converted


def _open_file(path: Path):
    """Open plain or gzipped text."""
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return open(path, "r", encoding="utf-8", newline="")


def _read_mtx(path: Path) -> sp.csc_matrix:
    """A (possibly gzipped) Matrix Market file, as CSC in the dtype it stores."""
    if str(path).endswith(".gz"):
        with gzip.open(path, "rb") as fh:
            return sp.csc_matrix(scipy.io.mmread(_io.BytesIO(fh.read())))
    return sp.csc_matrix(scipy.io.mmread(str(path)))


def _read_table(path: Path, sep: str, skip: int = 0) -> list[list[str | None]]:
    """Rows of a delimited file, ``None`` for a field R reads as missing.

    R's readers (``data.table::fread`` and ``read.delim`` alike) take the string
    ``NA`` as missing by default, and keep an empty field as ``""`` in a character
    column. Blank lines are dropped, as both readers drop them, and fields are
    stripped of surrounding spaces, as ``fread`` strips them.
    """
    with _open_file(path) as fh:
        lines = fh.read().splitlines()
    rows = []
    for fields in csv.reader(lines[skip:], delimiter=sep):
        if not fields or (len(fields) == 1 and fields[0].strip() == ""):
            continue
        rows.append([None if v.strip() == "NA" else v.strip() for v in fields])
    return rows


def _na_as_text(values: list[str | None]) -> list[str]:
    """A missing field as the text ``"NA"``, which is what R prints for it as a name."""
    return ["NA" if v is None else v for v in values]


def _read_lines(path: Path) -> list[str]:
    """Lines of a file, as R's ``readLines``: whole lines, no splitting or trimming."""
    with _open_file(path) as fh:
        return fh.read().splitlines()


def _column(row: list, column: int, arg: str, path: Path) -> str:
    if column > len(row):
        raise ValueError(f"{arg} was set to {column} but {path.name} has rows with only "
                         f"{len(row)} columns.")
    value = row[column - 1]
    return "NA" if value is None else value


def _strip_suffix(cells: list[str]) -> list[str]:
    """Seurat drops ``-1`` only when every barcode ends with it, keeping the first field."""
    if cells and all(re.search(r"-1$", c) for c in cells):
        return [c.split("-")[0] for c in cells]
    return cells


def _check_shape(data, features: list, cells: list) -> None:
    if data.shape[0] != len(features):
        raise ValueError(f"Matrix rows ({data.shape[0]}) != feature count ({len(features)}).")
    if data.shape[1] != len(cells):
        raise ValueError(f"Matrix cols ({data.shape[1]}) != barcode count ({len(cells)}).")


def _decode(values) -> list[str]:
    return [v.decode() if isinstance(v, bytes) else str(v) for v in np.asarray(values).ravel()]


def _make_unique(names: Sequence[str], sep: str = ".") -> list[str]:
    """R's ``make.unique``.

    The first occurrence of a name is kept; later ones get ``.1``, ``.2`` and so on,
    skipping any candidate that is already a name in the input or was handed out
    earlier. So ``["a", "a", "a.1"]`` becomes ``["a", "a.2", "a.1"]``: the naive
    rule would give ``["a", "a.1", "a.1"]``, two features with one name. Each name
    keeps its own counter, so the next duplicate of ``"a"`` continues from where the
    last one stopped, as R's does.
    """
    names = list(names)
    taken = set(names)
    first: set[str] = set()
    counters: dict[str, int] = {}
    out = []
    for name in names:
        if name not in first:
            first.add(name)
            out.append(name)
            continue
        k = counters.get(name, 1)
        while f"{name}{sep}{k}" in taken:
            k += 1
        candidate = f"{name}{sep}{k}"
        taken.add(candidate)
        counters[name] = k + 1
        out.append(candidate)
    return out
