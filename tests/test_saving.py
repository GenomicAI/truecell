"""save_truecell and load_truecell: an object in a file, its on-disk matrices on disk."""
import os
import pickle
import shutil
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import truecell
from truecell import is_lazy, load_truecell, open_lazy_matrix, save_truecell, write_lazy_matrix


def _counts(seed=0, genes=60, cells=200):
    return sp.csc_matrix(np.random.default_rng(seed).poisson(0.6, (genes, cells)).astype(float))


def _object(folder, seed=0, **size):
    """An object whose counts are in ``folder`` and whose data are in memory."""
    counts = _counts(seed, **size)
    obj = truecell.create_truecell_object(
        write_lazy_matrix(counts, folder),
        feature_names=[f"g{i}" for i in range(counts.shape[0])],
        cell_names=[f"c{i}" for i in range(counts.shape[1])])
    truecell.normalize_data(obj)
    return obj, counts


def _layer(obj, name="counts", assay="RNA"):
    return obj.assays[assay].layers[name]


def _on_disk(matrix):
    """The type is no proof: an unpickled ``np.memmap`` is one too, in memory."""
    return is_lazy(matrix) and all(
        getattr(a, "_mmap", None) is not None
        for a in (matrix._data, matrix._indices, matrix._indptr))


def _same(matrix, wanted):
    assert _on_disk(matrix)
    assert (matrix.to_scipy() != wanted).nnz == 0


@pytest.fixture
def here(tmp_path):
    for name in ("work", "saved"):
        (tmp_path / name).mkdir()
    return tmp_path


# ---------------------------------------------------------------- what is kept

def test_counts_stay_on_disk_and_the_rest_comes_back(here):
    obj, counts = _object(here / "work/counts")
    truecell.find_variable_features(obj, nfeatures=30)
    truecell.scale_data(obj)
    truecell.run_pca(obj, n_pcs=5)
    obj.misc["note"] = {"by": "hand"}
    file = save_truecell(obj, here / "saved/obj.pkl")
    assert file == here / "saved/obj.pkl"
    got = load_truecell(file)
    _same(_layer(got), counts)
    assert _layer(got).path == here / "work/counts"
    for name in ("data", "scale.data"):
        assert (_layer(got, name) != _layer(obj, name)).nnz == 0
    np.testing.assert_array_equal(got.reductions["pca"].cell_embeddings,
                                  obj.reductions["pca"].cell_embeddings)
    assert got.meta_data.equals(obj.meta_data)
    assert got.misc["note"] == {"by": "hand"}
    assert [str(c) for c in got.commands] == [str(c) for c in obj.commands]


def test_the_file_does_not_hold_the_matrix_and_neither_step_reads_it(here):
    obj, _ = _object(here / "work/counts", genes=2000, cells=4000)
    del obj.assays["RNA"].layers["data"]
    stored = sum(f.stat().st_size for f in (here / "work/counts").iterdir())
    assert stored > 30e6
    peaks = []
    for step in (lambda: save_truecell(obj, here / "obj.pkl"),
                 lambda: load_truecell(here / "obj.pkl")):
        tracemalloc.start()
        step()
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert (here / "obj.pkl").stat().st_size < stored / 20
    assert max(peaks) < stored / 5


def test_an_object_without_matrices_on_disk(here):
    obj = truecell.create_truecell_object(_counts())
    got = load_truecell(save_truecell(obj, str(here / "obj.pkl")))
    assert (_layer(got) != _layer(obj)).nnz == 0
    with open(here / "obj.pkl", "rb") as f:             # then it is a plain pickle
        assert (_layer(pickle.load(f)) != _layer(obj)).nnz == 0


def test_every_layer_and_assay_on_disk_and_one_matrix_in_two_layers(here):
    obj, counts = _object(here / "work/counts")
    data = _layer(obj, "data")
    assay = obj.assays["RNA"]
    assay.set_layer_data("data", write_lazy_matrix(data, here / "work/data"))
    assay.set_layer_data("again", _layer(obj))
    other = _counts(5, genes=10)
    obj.assays["ADT"] = truecell.create_assay5_object(
        write_lazy_matrix(other, here / "work/adt"), feature_names=[f"p{i}" for i in range(10)],
        cell_names=obj.cell_names())
    got = load_truecell(save_truecell(obj, here / "obj.pkl"))
    _same(_layer(got), counts)
    _same(_layer(got, "data"), data)
    _same(_layer(got, assay="ADT"), other)
    assert _layer(got, "again") is _layer(got)


def test_a_matrix_without_values(here):
    empty = sp.csc_matrix((5, 7))
    obj = truecell.create_truecell_object(_counts(genes=5, cells=7))
    obj.assays["RNA"].set_layer_data("none", write_lazy_matrix(empty, here / "none"))
    assert _layer(load_truecell(save_truecell(obj, here / "o.pkl")), "none").nnz == 0


# ---------------------------------------------------------------- where the folder is

def test_file_and_folder_moved_together_are_found(here):
    obj, counts = _object(here / "saved/counts")
    save_truecell(obj, here / "saved/obj.pkl")
    (here / "saved").rename(here / "elsewhere")
    got = load_truecell(here / "elsewhere/obj.pkl")
    _same(_layer(got), counts)
    assert _layer(got).path == here / "elsewhere/counts"


def test_a_copy_of_file_and_folder_uses_its_own_folder(here):
    obj, counts = _object(here / "saved/counts")
    save_truecell(obj, here / "saved/obj.pkl")
    shutil.copytree(here / "saved", here / "backup")
    got = load_truecell(here / "backup/obj.pkl")
    _same(_layer(got), counts)
    assert _layer(got).path == here / "backup/counts"


def test_the_file_moved_alone_finds_the_folder_where_it_was(here):
    obj, counts = _object(here / "work/counts")
    file = save_truecell(obj, here / "saved/obj.pkl")
    (here / "a/b/c").mkdir(parents=True)
    file.rename(here / "a/b/c/obj.pkl")
    _same(_layer(load_truecell(here / "a/b/c/obj.pkl")), counts)


def test_another_matrix_at_the_relative_place_is_passed_over(here):
    obj, counts = _object(here / "work/counts")
    file = save_truecell(obj, here / "saved/obj.pkl")
    (here / "new/saved").mkdir(parents=True)
    write_lazy_matrix(_counts(9), here / "new/work/counts")
    shutil.copy(file, here / "new/saved/obj.pkl")
    got = load_truecell(here / "new/saved/obj.pkl")
    _same(_layer(got), counts)
    assert _layer(got).path == here / "work/counts"


def test_a_relative_path_and_a_changed_working_directory(here, monkeypatch):
    monkeypatch.chdir(here / "work")
    obj, counts = _object("counts")
    monkeypatch.chdir(here / "saved")
    save_truecell(obj, "obj.pkl")
    monkeypatch.chdir(here)
    _same(_layer(load_truecell("saved/obj.pkl")), counts)


@pytest.mark.parametrize("where", ["one", "."])
def test_a_new_folder_can_be_given(here, where):
    """The matrix's own folder, or the one it is in, whatever its name is now."""
    obj, counts = _object(here / "work/counts")
    file = save_truecell(obj, here / "obj.pkl")
    (here / "new").mkdir()
    (here / "work/counts").rename(here / "new/one")
    write_lazy_matrix(_counts(9), here / "new/counts")      # the old name, another matrix
    write_lazy_matrix(_counts(9, genes=3), here / "new/another")
    (here / "new/a_list").mkdir()
    (here / "new/a_list/meta.json").write_text("[1, 2]")    # not one of ours
    got = load_truecell(file, folder=here / "new" / where)
    _same(_layer(got), counts)
    assert _layer(got).path == here / "new/one"


def test_two_matrices_with_one_name_are_told_apart_in_a_new_folder(here):
    obj, counts = _object(here / "work/a/counts")
    twice = counts * 2                                      # the same pattern, other values
    obj.assays["RNA"].set_layer_data("twice", write_lazy_matrix(twice, here / "work/b/counts"))
    file = save_truecell(obj, here / "obj.pkl")
    (here / "work/a/counts").rename(here / "saved/x")
    (here / "work/b/counts").rename(here / "saved/y")
    got = load_truecell(file, folder=here / "saved")
    _same(_layer(got), counts)
    _same(_layer(got, "twice"), twice)


def test_a_missing_folder_is_named(here):
    obj, _ = _object(here / "work/counts")
    file = save_truecell(obj, here / "obj.pkl")
    shutil.rmtree(here / "work/counts")
    with pytest.raises(FileNotFoundError, match="work/counts' is not there.*folder="):
        load_truecell(file)
    with pytest.raises(FileNotFoundError, match="no folder '.*nowhere'"):
        load_truecell(file, folder=here / "nowhere")
    with pytest.raises(ValueError, match="saved' has no complete on-disk matrix"):
        load_truecell(file, folder=here / "saved")


def test_another_matrix_in_the_folder_is_named(here):
    obj, counts = _object(here / "work/counts")
    file = save_truecell(obj, here / "obj.pkl")
    write_lazy_matrix(_counts(1, cells=50), here / "work/counts", overwrite=True)
    with pytest.raises(ValueError, match=r"work/counts' holds another matrix \(60 × 50, not 60 × 200"):
        load_truecell(file)
    changed = counts.copy()
    changed.data[1000] += 1
    write_lazy_matrix(changed, here / "work/counts", overwrite=True)
    with pytest.raises(ValueError, match="work/counts' holds another matrix of the same size"):
        load_truecell(file)
    write_lazy_matrix(counts, here / "work/counts", overwrite=True)
    _same(_layer(load_truecell(file)), counts)


def test_genes_that_changed_place_are_another_matrix(here):
    """The same values and cell totals, but on other genes."""
    counts = sp.csc_matrix(np.array([[1.0, 2.0], [0.0, 0.0], [3.0, 4.0]]))
    obj = truecell.create_truecell_object(write_lazy_matrix(counts, here / "m"),
                                          feature_names=list("abc"), cell_names=list("xy"))
    file = save_truecell(obj, here / "obj.pkl")
    write_lazy_matrix(counts[[0, 2, 1]], here / "m", overwrite=True)
    with pytest.raises(ValueError, match="holds another matrix"):
        load_truecell(file)


def test_values_that_belong_to_other_cells_are_another_matrix(here):
    """The same values on the same genes in the same order, split over the cells elsewhere."""
    genes, values = np.array([0, 1, 2]), np.array([1.0, 2.0, 3.0])
    first, second = (sp.csc_matrix((values, genes, ends), shape=(3, 2))
                     for ends in ([0, 1, 3], [0, 2, 3]))
    obj = truecell.create_truecell_object(write_lazy_matrix(first, here / "m"),
                                          feature_names=list("abc"), cell_names=list("xy"))
    file = save_truecell(obj, here / "obj.pkl")
    write_lazy_matrix(second, here / "m", overwrite=True)
    with pytest.raises(ValueError, match="holds another matrix"):
        load_truecell(file)


def test_a_damaged_folder_is_named(here):
    obj, _ = _object(here / "work/counts")
    file = save_truecell(obj, here / "obj.pkl")
    data = here / "work/counts/data.npy"
    data.write_bytes(data.read_bytes()[:500])
    with pytest.raises(ValueError, match="work/counts' cannot be read"):
        load_truecell(file)


def test_a_large_matrix_is_sampled_from_end_to_end(here):
    """Above 64 stretches of values not all are read, but the first and the last are."""
    from truecell.saving import _fingerprint

    counts = sp.csc_matrix(np.ones((500, 700)))
    whole = _fingerprint(write_lazy_matrix(counts, here / "m"))
    for at in (0, -1):
        changed = counts.copy()
        changed.data[at] = 2
        assert _fingerprint(write_lazy_matrix(changed, here / "m", overwrite=True)) != whole


# ---------------------------------------------------------------- copy and move

def test_copy_puts_the_folder_next_to_the_file(here):
    obj, counts = _object(here / "work/counts")
    file = save_truecell(obj, here / "saved/obj.pkl", on_disk="copy")
    assert _layer(obj).path == here / "work/counts"         # the object goes on as before
    _same(_layer(obj), counts)
    shutil.rmtree(here / "work")
    (here / "saved").rename(here / "sent")
    got = load_truecell(here / "sent" / file.name)
    _same(_layer(got), counts)
    assert _layer(got).path == here / "sent/counts"


def test_copying_again_uses_the_copy_and_overwrites_nothing(here):
    obj, counts = _object(here / "work/counts")
    for _ in range(2):
        save_truecell(obj, here / "saved/obj.pkl", on_disk="copy")
    assert sorted(os.listdir(here / "saved")) == ["counts", "obj.pkl"]
    other, theirs = _object(here / "work/2/counts", seed=3)
    save_truecell(other, here / "saved/other.pkl", on_disk="copy")
    assert sorted(os.listdir(here / "saved")) == ["counts", "counts_2", "obj.pkl", "other.pkl"]
    shutil.rmtree(here / "work")
    _same(_layer(load_truecell(here / "saved/obj.pkl")), counts)
    _same(_layer(load_truecell(here / "saved/other.pkl")), theirs)


def test_move_takes_the_folder_along_and_the_object_uses_it(here):
    obj, counts = _object(here / "work/counts")
    (here / "saved/counts").write_text("a file of that name")
    save_truecell(obj, here / "saved/obj.pkl", on_disk="move")
    assert not (here / "work/counts").exists()
    assert (here / "saved/counts").read_text() == "a file of that name"
    for matrix in (_layer(obj), _layer(load_truecell(here / "saved/obj.pkl"))):
        _same(matrix, counts)
        assert matrix.path == here / "saved/counts_2"
    save_truecell(obj, here / "saved/obj.pkl", on_disk="move")      # there already
    assert sorted(os.listdir(here / "saved")) == ["counts", "counts_2", "obj.pkl"]


def test_move_with_two_layers_opened_from_one_folder(here):
    obj, counts = _object(here / "work/counts")
    obj.assays["RNA"].set_layer_data("again", open_lazy_matrix(here / "work/counts"))
    save_truecell(obj, here / "saved/obj.pkl", on_disk="move")
    got = load_truecell(here / "saved/obj.pkl")
    for o in (obj, got):
        for name in ("counts", "again"):
            _same(_layer(o, name), counts)
            assert _layer(o, name).path == here / "saved/counts"
    assert sorted(os.listdir(here / "saved")) == ["counts", "obj.pkl"]


def test_a_move_that_fails_leaves_the_object_usable(here, monkeypatch):
    obj, counts = _object(here / "work/counts")

    def full(*_):
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "move", full)
    with pytest.raises(OSError, match="disk full"):
        save_truecell(obj, here / "saved/obj.pkl", on_disk="move")
    _same(_layer(obj), counts)
    assert os.listdir(here / "saved") == []


def test_a_copy_that_fails_is_taken_away(here, monkeypatch):
    obj, _ = _object(here / "work/counts")

    def partly(source, place):
        Path(place).mkdir()
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copytree", partly)
    with pytest.raises(OSError, match="disk full"):
        save_truecell(obj, here / "saved/obj.pkl", on_disk="copy")
    assert os.listdir(here / "saved") == []


# ---------------------------------------------------------------- what cannot be saved or read

def test_a_folder_that_is_gone_or_replaced_stops_the_save(here):
    obj, counts = _object(here / "work/counts")
    save_truecell(obj, here / "obj.pkl")
    before = (here / "obj.pkl").read_bytes()
    (here / "work/counts").rename(here / "work/kept")
    with pytest.raises(ValueError, match="work/counts', is not there"):
        save_truecell(obj, here / "obj.pkl")
    write_lazy_matrix(counts * 2, here / "work/counts")
    with pytest.raises(ValueError, match="holds another matrix"):
        save_truecell(obj, here / "obj.pkl")
    assert (here / "obj.pkl").read_bytes() == before        # the older file is as it was
    assert sorted(os.listdir(here)) == ["obj.pkl", "saved", "work"]


def test_a_closed_matrix_stops_the_save(here):
    obj, _ = _object(here / "counts")
    _layer(obj).close()
    with pytest.raises(ValueError, match="is closed"):
        save_truecell(obj, here / "obj.pkl")


@pytest.mark.parametrize("call, error, words", [
    (lambda o, d: save_truecell({"a": 1}, d / "x.pkl"), TypeError, "not a dict"),
    (lambda o, d: save_truecell(o, d / "x.pkl", on_disk="link"), ValueError, "'link' is not one"),
    (lambda o, d: save_truecell(o, d), IsADirectoryError, "is a folder"),
    (lambda o, d: save_truecell(o, d / "no/x.pkl"), FileNotFoundError, "no folder '.*no'"),
    (lambda o, d: load_truecell(d / "none.pkl"), FileNotFoundError, "none.pkl"),
    (lambda o, d: load_truecell(d / "text.pkl"), ValueError, "not written by save_truecell"),
    (lambda o, d: load_truecell(d / "dict.pkl"), TypeError, "holds a dict"),
])
def test_wrong_arguments_are_named(tmp_path, call, error, words):
    (tmp_path / "text.pkl").write_text("hello")
    (tmp_path / "dict.pkl").write_bytes(pickle.dumps({"a": 1}))
    with pytest.raises(error, match=words):
        call(truecell.create_truecell_object(_counts()), tmp_path)
    assert not (tmp_path / "x.pkl").exists()


@pytest.mark.skipif(os.name == "nt", reason="links and permissions as on Unix")
def test_a_link_stays_a_link_and_permissions_stay(here):
    obj, counts = _object(here / "work/counts")
    save_truecell(obj, here / "plain.pkl")
    (here / "ref").write_text("")
    assert (here / "plain.pkl").stat().st_mode == (here / "ref").stat().st_mode
    (here / "plain.pkl").chmod(0o600)
    (here / "saved/link.pkl").symlink_to(here / "plain.pkl")
    save_truecell(obj, here / "saved/link.pkl")
    assert (here / "saved/link.pkl").is_symlink()
    assert (here / "plain.pkl").stat().st_mode & 0o777 == 0o600
    _same(_layer(load_truecell(here / "saved/link.pkl")), counts)
    # The folder is looked for next to the file, not next to the link.
    save_truecell(obj, here / "plain.pkl", on_disk="move")
    here.rename(here.with_name("renamed"))
    now = here.with_name("renamed")
    (now / "saved/link.pkl").unlink()
    (now / "saved/link.pkl").symlink_to(now / "plain.pkl")
    _same(_layer(load_truecell(now / "saved/link.pkl")), counts)


# ---------------------------------------------------------------- pickle

def test_pickle_still_holds_everything(here):
    obj, counts = _object(here / "work/counts")
    whole = pickle.dumps(obj)
    (here / "whole.pkl").write_bytes(whole)
    shutil.rmtree(here / "work")
    for got in (pickle.loads(whole), load_truecell(here / "whole.pkl")):
        assert is_lazy(_layer(got)) and not _on_disk(_layer(got))
        assert (_layer(got).to_scipy() != counts).nnz == 0


def test_pickle_reads_a_saved_file_while_the_folder_is_in_place(here):
    obj, counts = _object(here / "work/counts")
    with open(save_truecell(obj, here / "obj.pkl"), "rb") as f:
        _same(_layer(pickle.load(f)), counts)


def test_an_object_from_a_pickle_can_refer_to_the_folder_again(here):
    """Its matrix is in memory, but still knows the folder it came from."""
    obj, counts = _object(here / "work/counts")
    obj = pickle.loads(pickle.dumps(obj))
    assert not _on_disk(_layer(obj))
    _same(_layer(load_truecell(save_truecell(obj, here / "obj.pkl"))), counts)
