"""The `Read10X` family against Seurat 6.0.1, on the planted bundles in tests/data/readers.

`tests/data/make_reader_r_reference.R` read every bundle with Seurat and recorded
the result; each case below makes the same call in truecell and must return the
same thing exactly: the same feature and cell names in the same order, the same
counts, and the same list structure (which keys, in which order) where Seurat
returns a list. Nothing here is approximate, because nothing a reader does should
change a number, except the protein scaling, which is a division R and numpy both
round to nearest.

Regenerate with:

    python tests/data/make_reader_bundles.py
    Rscript tests/data/make_reader_r_reference.R
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from truecell.io import (
    _make_unique,
    read_10x,
    read_10x_h5,
    read_10x_probe_metadata,
    read_mtx,
    read_parse_bio,
    read_starsolo,
)

DATA = Path(__file__).parent / "data"
B = DATA / "readers"
REFERENCE = json.loads((DATA / "reader_r_reference.json").read_text())

CASES = {
    "read10x_v3": lambda: read_10x(B / "mex_v3"),
    "read10x_v3_strip": lambda: read_10x(B / "mex_v3", strip_suffix=True),
    "read10x_v3_ids": lambda: read_10x(B / "mex_v3", gene_column=1),
    "read10x_v3_not_unique": lambda: read_10x(B / "mex_v3", unique_features=False),
    "read10x_two_named": lambda: read_10x({"first": B / "mex_v3", "second": B / "mex_v3_run2"}),
    "read10x_two_unnamed": lambda: read_10x([B / "mex_v3", B / "mex_v3_run2"]),
    "read10x_v2": lambda: read_10x(B / "mex_v2"),
    "read10x_cell_column_1": lambda: read_10x(B / "mex_v2_cell_column"),
    "read10x_cell_column_2": lambda: read_10x(B / "mex_v2_cell_column", cell_column=2),
    "readmtx_csv": lambda: read_mtx(
        B / "mtx_csv" / "counts.mtx.gz", B / "mtx_csv" / "cells.csv", B / "mtx_csv" / "genes.csv",
        cell_column=2, feature_column=2, cell_sep=",", feature_sep=",",
        skip_cell=1, skip_feature=1),
    "readstarsolo": lambda: read_starsolo(B / "starsolo"),
    "readstarsolo_ids": lambda: read_starsolo(B / "starsolo", feature_column=1),
    "readparsebio": lambda: read_parse_bio(B / "parse"),
    "read10x_h5_v3": lambda: read_10x_h5(B / "v3_gene_only.h5"),
    "read10x_h5_v3_ids": lambda: read_10x_h5(B / "v3_gene_only.h5", use_names=False),
    "read10x_h5_protein": lambda: read_10x_h5(B / "v3_protein.h5"),
    "read10x_h5_interleaved": lambda: read_10x_h5(B / "v3_interleaved.h5"),
    "read10x_h5_v2": lambda: read_10x_h5(B / "v2_two_genomes.h5"),
    "probe_metadata": lambda: read_10x_probe_metadata(B / "probe"),
    "probe_metadata_absent": lambda: read_10x_probe_metadata(B / "probe", filename="no_region.h5"),
}


def test_reference_is_from_seurat_6_0_1():
    assert REFERENCE["versions"]["Seurat"] == "6.0.1"


def test_every_recorded_case_is_checked():
    """A case R recorded and nobody compares would pass by being absent."""
    assert set(CASES) == set(REFERENCE["cases"])


def _check(got, want, where: str) -> None:
    if want is None:
        assert got is None, f"{where}: Seurat returned NULL"
        return
    if want["kind"] == "list":
        assert isinstance(got, dict), f"{where}: Seurat returned a list, truecell {type(got)}"
        assert list(got) == want["names"], f"{where}: keys or their order differ"
        for name, item in zip(want["names"], want["items"]):
            _check(got[name], item, f"{where}[{name!r}]")
        return
    if want["kind"] == "data.frame":
        assert list(got.columns) == want["columns"], where
        for col in want["columns"]:
            assert [str(v) for v in got[col]] == want["values"][col], f"{where}: {col}"
        return
    matrix, features, cells = got
    assert sp.issparse(matrix) and matrix.format == "csc", where
    assert list(matrix.shape) == want["dim"], f"{where}: shape"
    assert cells == want["colnames"], f"{where}: cell names"
    if want["rownames"] is not None:
        assert features == want["rownames"], f"{where}: feature names"
    np.testing.assert_array_equal(matrix.toarray(), np.asarray(want["values"], dtype=float),
                                  err_msg=f"{where}: counts")


@pytest.mark.parametrize("case", sorted(CASES))
def test_reader_matches_seurat(case):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the NA-name warning is R's too
        got = CASES[case]()
    _check(got, REFERENCE["cases"][case], case)


def test_not_unique_keeps_the_names_as_read():
    """Seurat leaves the matrix without row names; truecell returns them unaltered."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        names = read_10x(B / "mex_v3", unique_features=False)["Gene Expression"][1]
    assert names == ["CD3E", "DUP", "DUP", "DUP.1", "ENSG05", "", "MS4A1"]


# ---------------------------------------------------------------------------
# Rules worth pinning on their own
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("names, expected", [
    (["A", "A", "A"], ["A", "A.1", "A.2"]),
    # R skips a candidate that is already a name in the input...
    (["a", "a", "a.1"], ["a", "a.2", "a.1"]),
    # ...and each name keeps its counter. Recorded in R 4.6.1.
    (["a", "a", "a.1", "a", "b", "a.2"], ["a", "a.3", "a.1", "a.4", "b", "a.2"]),
    (["", ""], ["", ".1"]),
])
def test_make_unique_is_rs(names, expected):
    assert _make_unique(names) == expected


def test_na_feature_name_warns_and_takes_the_id():
    with pytest.warns(UserWarning, match="NA names"):
        names = read_10x(B / "mex_v3")["Gene Expression"][1]
    assert "ENSG05" in names and "NA" not in names


def test_old_argument_spellings_still_work():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        by_keyword = read_10x(B / "mex_v2", var_names="gene_ids")
        positional = read_10x(B / "mex_v2", "gene_ids")
        modern = read_10x(B / "mex_v2", gene_column=1)
        raw = read_10x(B / "mex_v2", make_unique=False)
    assert by_keyword[1] == positional[1] == modern[1] == [f"ENSG0{i}" for i in range(1, 8)]
    assert raw[1].count("DUP") == 2


def test_conflicting_spellings_are_refused():
    with pytest.raises(ValueError, match="disagree"):
        read_10x(B / "mex_v2", gene_column=3, var_names="gene_ids")


def test_runs_with_different_features_are_refused():
    """Seurat would bind them by position and mislabel the rows; truecell stops."""
    with pytest.raises(ValueError, match="feature types|different"):
        read_10x([B / "mex_v3", B / "mex_v2"])


def test_runs_with_the_same_types_but_different_features_are_refused(tmp_path):
    import shutil
    other = tmp_path / "other"
    shutil.copytree(B / "mex_v2", other)
    genes = (other / "genes.tsv").read_text().replace("MS4A1", "CD19")
    (other / "genes.tsv").write_text(genes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(ValueError, match="different 'Gene Expression' features|different"):
            read_10x([B / "mex_v2", other])


def test_strip_suffix_needs_every_barcode_to_end_in_minus_one():
    from truecell.io import _strip_suffix
    assert _strip_suffix(["A-1", "B-1"]) == ["A", "B"]
    assert _strip_suffix(["A-1", "B-2"]) == ["A-1", "B-2"]


def test_read_mtx_refuses_urls():
    with pytest.raises(NotImplementedError, match="local files only"):
        read_mtx("https://example.org/m.mtx.gz", B / "mtx_csv" / "cells.csv",
                 B / "mtx_csv" / "genes.csv")


def test_read_mtx_reports_a_header_it_was_not_told_to_skip():
    """Seurat's message, and its hint: a header line counts as a barcode."""
    with pytest.raises(ValueError, match="Try increasing `skip_cell`"):
        read_mtx(B / "mtx_csv" / "counts.mtx.gz", B / "mtx_csv" / "cells.csv",
                 B / "mtx_csv" / "genes.csv", cell_column=2, cell_sep=",",
                 feature_sep=",", skip_feature=1)


def test_missing_directory_and_file_errors():
    with pytest.raises(FileNotFoundError, match="does not exist"):
        read_10x(B / "no_such_dir")
    with pytest.raises(FileNotFoundError, match="File not found"):
        read_10x_h5(B / "no_such.h5")
