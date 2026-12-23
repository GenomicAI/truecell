"""A dataset file appears under its own name only when all of it has arrived (#455).

The loaders ask whether a file exists, so a download cut short, or an extraction that
stopped part-way, was read as the whole dataset from then on. The files here come from a
server on this machine; nothing is downloaded from the internet.
"""
from __future__ import annotations

import http.server
import io
import os
import tarfile
import threading
from pathlib import Path

import numpy as np
import pytest

from truecell import datasets
from truecell.datasets import (
    _download_and_extract,
    _download_file,
    _read_table_cached,
    pbmc3k,
)

GENES = "".join(f"ENSG{i}\tg{i}\n" for i in range(3))
CELLS = "".join(f"c{i}-1\n" for i in range(2))
MATRIX = ("%%MatrixMarket matrix coordinate integer general\n%\n3 2 3\n1 1 5\n2 2 7\n3 1 1\n")


@pytest.fixture
def server():
    """``server.files`` maps a path to ``(bytes sent, length announced)``."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            sent, announced = self.server.files[self.path]
            self.server.asked.append(self.path)
            self.send_response(200)
            if announced is not None:
                self.send_header("Content-Length", str(announced))
            self.end_headers()
            self.wfile.write(sent)

        def log_message(self, *args):
            pass

    running = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    running.files, running.asked = {}, []
    running.url = f"http://127.0.0.1:{running.server_port}"
    thread = threading.Thread(target=running.serve_forever, daemon=True)
    thread.start()
    yield running
    running.shutdown()
    running.server_close()
    thread.join()


def _archive(files: dict[str, str]) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tf:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(text)
            tf.addfile(info, io.BytesIO(text.encode()))
    return out.getvalue()


def _bundle(folder: str) -> bytes:
    """A 10x bundle with the matrix first, the worst order for a loader that looks for it."""
    return _archive({f"{folder}/matrix.mtx": MATRIX, f"{folder}/genes.tsv": GENES,
                     f"{folder}/barcodes.tsv": CELLS})


def _all_files(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


@pytest.mark.parametrize("announced", [1000, None])
def test_a_whole_file_is_kept(server, tmp_path, announced):
    server.files["/f"] = (b"x" * 1000, announced)
    _download_file(f"{server.url}/f", tmp_path / "f.gz", "demo")
    assert (tmp_path / "f.gz").read_bytes() == b"x" * 1000
    assert _all_files(tmp_path) == ["f.gz"]


def test_a_short_download_is_an_error_and_leaves_no_file(server, tmp_path):
    server.files["/f"] = (b"x" * 400, 1000)
    with pytest.raises(OSError, match="stopped after 400 of 1,000 bytes"):
        _download_file(f"{server.url}/f", tmp_path / "f.gz", "demo")
    assert _all_files(tmp_path) == []


def test_a_failed_download_leaves_the_file_that_was_there(server, tmp_path):
    (tmp_path / "f.gz").write_bytes(b"the one before")
    server.files["/f"] = (b"x" * 400, 1000)
    with pytest.raises(OSError):
        _download_file(f"{server.url}/f", tmp_path / "f.gz", "demo")
    assert (tmp_path / "f.gz").read_bytes() == b"the one before"


def test_an_interrupted_download_leaves_no_file(server, tmp_path, monkeypatch):
    server.files["/f"] = (b"x" * 1000, 1000)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.print", lambda *a, **k: interrupted() if k.get("end") == "" else None)
    with pytest.raises(KeyboardInterrupt):
        _download_file(f"{server.url}/f", tmp_path / "f.gz", "demo")
    assert _all_files(tmp_path) == []


def test_the_loader_downloads_again_after_a_short_download(server, tmp_path, monkeypatch):
    whole = _bundle(datasets._PBMC3K_DIR)
    monkeypatch.setattr(datasets, "_PBMC3K_URLS", [f"{server.url}/pbmc"])
    server.files["/pbmc"] = (whole[:200], len(whole))
    with pytest.raises(RuntimeError, match="Could not download") as stopped:
        pbmc3k(data_dir=tmp_path)
    assert "200 of" in str(stopped.value.__cause__)
    assert _all_files(tmp_path) == []

    server.files["/pbmc"] = (whole, len(whole))
    counts, genes, cells = pbmc3k(data_dir=tmp_path)
    np.testing.assert_array_equal(counts.toarray(), [[5, 0], [0, 7], [1, 0]])
    assert (genes, len(cells)) == (["g0", "g1", "g2"], 2)
    assert _all_files(tmp_path) == [f"{datasets._PBMC3K_DIR}/{f}"
                                    for f in ("barcodes.tsv", "genes.tsv", "matrix.mtx")]
    pbmc3k(data_dir=tmp_path)
    assert server.asked == ["/pbmc", "/pbmc"]          # the third call read the disk


def test_a_second_source_is_tried_after_a_short_download(server, tmp_path, monkeypatch):
    whole = _bundle(datasets._PBMC3K_DIR)
    server.files |= {"/a": (whole[:200], len(whole)), "/b": (whole, len(whole))}
    monkeypatch.setattr(datasets, "_PBMC3K_URLS", [f"{server.url}/a", f"{server.url}/b"])
    assert pbmc3k(data_dir=tmp_path)[0].sum() == 13


def _extracted(server, whole: bytes, folder: Path) -> None:
    server.files["/bundle"] = (whole, len(whole))
    _download_and_extract(f"{server.url}/bundle", folder, "demo")


def test_an_extraction_that_stops_leaves_nothing_a_loader_would_find(server, tmp_path):
    # Cut inside the last member: the matrix and the genes come out before it fails.
    whole = _archive({"m/matrix.mtx": MATRIX, "m/genes.tsv": GENES,
                      "m/barcodes.tsv": os.urandom(4000).hex()})
    with pytest.raises((EOFError, tarfile.ReadError)):
        _extracted(server, whole[: len(whole) // 2], tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_damaged_archive_moves_on_to_the_next_source(server, tmp_path, monkeypatch):
    whole = _bundle(datasets._PBMC3K_DIR)
    server.files |= {"/a": (b"not an archive", 14), "/b": (whole, len(whole))}
    monkeypatch.setattr(datasets, "_PBMC3K_URLS", [f"{server.url}/a", f"{server.url}/b"])
    assert pbmc3k(data_dir=tmp_path)[0].sum() == 13


def test_extracting_again_replaces_the_bundles_files_and_keeps_others(server, tmp_path):
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "matrix.mtx").write_text("old")
    (tmp_path / "m" / "notes.txt").write_text("mine")
    _extracted(server, _bundle("m"), tmp_path)
    assert (tmp_path / "m" / "matrix.mtx").read_text() == MATRIX
    assert (tmp_path / "m" / "notes.txt").read_text() == "mine"
    assert _all_files(tmp_path) == ["m/barcodes.tsv", "m/genes.tsv", "m/matrix.mtx", "m/notes.txt"]


def test_the_matrix_is_moved_last(server, tmp_path, monkeypatch):
    # Into a folder that is there already, files are moved one by one. Stopped between
    # two, the loader must not find the matrix without the names beside it.
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "notes.txt").write_text("mine")
    moved, move = [], datasets.shutil.move
    monkeypatch.setattr(datasets.shutil, "move", lambda a, b: (moved.append(Path(b).name),
                                                               move(a, b)))
    _extracted(server, _bundle("m"), tmp_path)
    assert moved == ["barcodes.tsv", "genes.tsv", "matrix.mtx"]


def test_an_archive_cannot_write_outside_its_folder(server, tmp_path):
    (tmp_path / "in").mkdir()
    with pytest.raises(tarfile.OutsideDestinationError):
        _extracted(server, _archive({"../../../outside.txt": "x"}), tmp_path / "in")
    assert _all_files(tmp_path) == []


def test_two_downloads_of_one_file_at_once_do_not_mix(server, tmp_path):
    """They shared a temporary file, and one could empty what the other had written."""
    halfway, go_on = threading.Event(), threading.Event()

    class Slow:
        """A response that stops after its first half until it is told to go on."""
        headers = {"Content-Length": "200"}
        parts = [b"a" * 100, b"a" * 100, b""]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self, size):
            if len(self.parts) == 2:
                halfway.set()
                go_on.wait(10)
            return self.parts.pop(0)

    dest = tmp_path / "f.gz"
    server.files["/f"] = (b"b" * 200, 200)
    real = datasets.urllib.request.urlopen
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(datasets.urllib.request, "urlopen",
                      lambda req, timeout: Slow() if req.full_url.endswith("slow")
                      else real(req, timeout=timeout))
        slow = threading.Thread(target=_download_file, args=("http://127.0.0.1/slow", dest, "slow"))
        slow.start()
        assert halfway.wait(10)
        _download_file(f"{server.url}/f", dest, "quick")
        assert dest.read_bytes() == b"b" * 200
        go_on.set()
        slow.join()
    assert dest.read_bytes() == b"a" * 200
    assert _all_files(tmp_path) == ["f.gz"]


def test_a_bundle_that_appears_while_it_is_downloaded_is_no_error(server, tmp_path, monkeypatch):
    """Another process was quicker: both finish, and the files are whole."""
    move_into = datasets._move_into

    def later(source, dest):
        monkeypatch.setattr(datasets, "_move_into", move_into)
        _extracted(server, _bundle("m"), tmp_path)
        move_into(source, dest)

    monkeypatch.setattr(datasets, "_move_into", later)
    _extracted(server, _bundle("m"), tmp_path)
    assert (tmp_path / "m" / "matrix.mtx").read_text() == MATRIX
    assert _all_files(tmp_path) == ["m/barcodes.tsv", "m/genes.tsv", "m/matrix.mtx"]


def test_a_parsed_table_cut_short_is_parsed_again(tmp_path, monkeypatch):
    table = tmp_path / "t.csv"
    table.write_text(",a,b\ng1,1,2\ng2,0,3\n")

    def stopped(fh, matrix, *args, **kwargs):
        fh.write(b"half of it")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(datasets.sp, "save_npz", stopped)
        with pytest.raises(KeyboardInterrupt):
            _read_table_cached(table, sep=",")
    for _ in range(2):                                    # parsed, then read from the cache
        counts, genes, cells = _read_table_cached(table, sep=",")
        np.testing.assert_array_equal(counts.toarray(), [[1, 2], [0, 3]])
        assert (genes, cells) == (["g1", "g2"], ["a", "b"])
    assert _all_files(tmp_path) == ["t.csv", "t.csv.parsed.names.npz", "t.csv.parsed.npz"]


def test_half_a_cache_of_an_older_version_is_not_read(tmp_path, monkeypatch):
    # An older version stopped while it wrote the matrix, and this one before it could.
    table = tmp_path / "t.csv"
    table.write_text(",a,b\ng1,1,2\n")
    (tmp_path / "t.csv.parsed.npz").write_bytes(b"half of it")
    with monkeypatch.context() as patch:
        patch.setattr(datasets.sp, "save_npz", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            _read_table_cached(table, sep=",")
    np.testing.assert_array_equal(_read_table_cached(table, sep=",")[0].toarray(), [[1, 2]])
