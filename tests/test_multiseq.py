"""Tests for MULTI-seq demultiplexing (v0.9.0 Specialized Assays).

  * multiseq_demux  (multiseq.py)

Like the HTODemux tests, a synthetic barcode matrix with *known* ground truth —
clean singlets per barcode, doublets spanning barcode pairs, empty-ish negatives —
is built and ``multiseq_demux`` is asked to recover it. The Seurat metadata
columns (``MULTI_ID`` / ``MULTI_classification``), the identity, and the
singlet / doublet / negative accuracy are checked against ground truth, for both
the single-pass and ``autothresh`` paths. Network-free and deterministic.

Two more panels carry the calls Seurat 6.0.1's ``MULTIseqDemux`` makes on them,
which ``multiseq_demux`` has to repeat cell for cell.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from truecell.multiseq import (  # noqa: E402
    _bkde,
    _classify_cells,
    _local_maxima,
    multiseq_demux,
)
from truecell.preprocessing import normalize_data  # noqa: E402
from truecell.truecell import create_truecell_object  # noqa: E402

TAGS = ["HTO-A", "HTO-B", "HTO-C", "HTO-D"]
DOUBLET_PAIRS = [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]


def _hashing_counts(seed=0):
    """A barcode count matrix (4 × N) plus per-cell ground-truth labels."""
    rng = np.random.default_rng(seed)
    H = len(TAGS)
    cols, truth = [], []

    bg = 1.0
    for h in range(H):                       # 30 singlets per barcode
        for _ in range(30):
            col = rng.poisson(bg, size=H).astype(float)
            col[h] = rng.poisson(100.0)
            cols.append(col)
            truth.append(TAGS[h])

    for _ in range(4):                       # 20 doublets across barcode pairs
        for a, b in DOUBLET_PAIRS:
            col = rng.poisson(bg, size=H).astype(float)
            col[a] = rng.poisson(70.0)
            col[b] = rng.poisson(70.0)
            cols.append(col)
            truth.append("Doublet")

    for _ in range(15):                      # 15 negatives (only background)
        cols.append(rng.poisson(bg, size=H).astype(float))
        truth.append("Negative")

    counts = np.asarray(cols).T              # H × N
    return counts, np.asarray(truth)


def _hashing_object(seed=0):
    counts, truth = _hashing_counts(seed)
    cells = [f"c{i}" for i in range(counts.shape[1])]
    obj = create_truecell_object(
        counts=sp.csc_matrix(counts), assay="HTO",
        feature_names=TAGS, cell_names=cells,
        meta_data=pd.DataFrame(index=cells),
    )
    return obj, truth


# ----------------------------------------------------------------------
# metadata columns & identity
# ----------------------------------------------------------------------


def test_writes_multi_metadata_columns():
    obj, _ = _hashing_object()
    multiseq_demux(obj)
    for col in ("MULTI_ID", "MULTI_classification"):
        assert col in obj.meta_data.columns
    # the two differ on doublets only, where the classification names the barcodes
    ids = obj.meta_data["MULTI_ID"].to_numpy()
    named = obj.meta_data["MULTI_classification"].to_numpy()
    assert set(ids[ids != named]) == {"Doublet"}
    assert "Doublet" not in named


def test_multi_id_domain():
    obj, _ = _hashing_object()
    multiseq_demux(obj)
    vals = set(obj.meta_data["MULTI_ID"])
    assert vals <= set(TAGS) | {"Doublet", "Negative"}


def test_idents_set_to_multi_id():
    obj, _ = _hashing_object()
    multiseq_demux(obj)
    assert len(obj.idents) == len(obj.cell_names())
    assert list(obj.idents) == list(obj.meta_data["MULTI_ID"])


# ----------------------------------------------------------------------
# recovery against ground truth
# ----------------------------------------------------------------------


def test_singlets_recovered():
    obj, truth = _hashing_object()
    multiseq_demux(obj)
    call = obj.meta_data["MULTI_ID"].to_numpy()
    singlet = np.isin(truth, TAGS)
    # a called singlet is neither Doublet nor Negative, and names its true barcode
    assert (call[singlet] == truth[singlet]).mean() >= 0.9


def test_doublets_recovered():
    obj, truth = _hashing_object()
    multiseq_demux(obj)
    call = obj.meta_data["MULTI_ID"].to_numpy()
    doublet = truth == "Doublet"
    assert (call[doublet] == "Doublet").mean() >= 0.7


def test_negatives_recovered():
    obj, truth = _hashing_object()
    multiseq_demux(obj)
    call = obj.meta_data["MULTI_ID"].to_numpy()
    negative = truth == "Negative"
    assert (call[negative] == "Negative").mean() >= 0.7


# ----------------------------------------------------------------------
# options, autothresh, bookkeeping & guards
# ----------------------------------------------------------------------


def test_thresholds_stored_in_misc():
    obj, _ = _hashing_object()
    multiseq_demux(obj)
    info = obj.misc["multiseq_demux"]["HTO"]
    assert set(info["thresholds"]) == set(TAGS)
    assert info["quantile"] == 0.7
    assert info["autothresh"] is False
    # well-separated barcodes each learn a finite threshold
    assert all(np.isfinite(t) for t in info["thresholds"].values())


def test_quantile_shifts_threshold():
    obj_lo, _ = _hashing_object()
    obj_hi, _ = _hashing_object()
    multiseq_demux(obj_lo, quantile=0.3)
    multiseq_demux(obj_hi, quantile=0.9)
    lo = obj_lo.misc["multiseq_demux"]["HTO"]["thresholds"]
    hi = obj_hi.misc["multiseq_demux"]["HTO"]["thresholds"]
    # a larger quantile pushes each cutoff toward the positive peak
    for tag in TAGS:
        assert hi[tag] >= lo[tag] - 1e-9


def test_autothresh_recovers_singlets():
    obj, truth = _hashing_object()
    multiseq_demux(obj, autothresh=True)
    info = obj.misc["multiseq_demux"]["HTO"]
    assert info["autothresh"] is True
    call = obj.meta_data["MULTI_ID"].to_numpy()
    singlet = np.isin(truth, TAGS)
    assert (call[singlet] == truth[singlet]).mean() >= 0.9


def test_autothresh_sweeps_only_the_given_qrange():
    # `qrange` had no coverage at all — the sweep quietly used its own default
    # whatever you passed. The chosen quantile is reported in misc, so a
    # deliberately off-default single-element range makes the wiring visible.
    obj, _ = _hashing_object()
    multiseq_demux(obj, autothresh=True, qrange=[0.42])
    assert obj.misc["multiseq_demux"]["HTO"]["quantile"] == pytest.approx(0.42)

    obj_two, _ = _hashing_object()
    multiseq_demux(obj_two, autothresh=True, qrange=[0.11, 0.13])
    assert obj_two.misc["multiseq_demux"]["HTO"]["quantile"] in (0.11, 0.13)


def test_normalize_false_uses_data_layer():
    obj, truth = _hashing_object()
    normalize_data(obj, normalization_method="CLR", margin=1, assay="HTO")
    multiseq_demux(obj, normalize=False)
    call = obj.meta_data["MULTI_ID"].to_numpy()
    singlet = np.isin(truth, TAGS)
    assert (call[singlet] == truth[singlet]).mean() >= 0.9


def test_deterministic():
    obj_a, _ = _hashing_object()
    obj_b, _ = _hashing_object()
    multiseq_demux(obj_a)
    multiseq_demux(obj_b)
    assert list(obj_a.meta_data["MULTI_ID"]) == list(obj_b.meta_data["MULTI_ID"])


def test_requires_two_barcodes():
    rng = np.random.default_rng(0)
    counts = sp.csc_matrix(rng.poisson(5.0, size=(1, 20)).astype(float))
    cells = [f"c{i}" for i in range(20)]
    obj = create_truecell_object(
        counts=counts, assay="HTO",
        feature_names=["HTO-A"], cell_names=cells,
        meta_data=pd.DataFrame(index=cells),
    )
    with pytest.raises(ValueError):
        multiseq_demux(obj)


# ----------------------------------------------------------------------
# the same calls as Seurat (#204)
# ----------------------------------------------------------------------

# Seurat 6.0.1, written by tests/data/make_multiseq_r_reference.R.
_REF = json.loads(
    (Path(__file__).parent / "data" / "multiseq_r_reference.json").read_text()
)["panels"]


def _panel_object(name):
    ref = _REF[name]
    counts = np.asarray(ref["counts"], dtype=float)
    cells = [f"c{i}" for i in range(counts.shape[1])]
    obj = create_truecell_object(
        counts=sp.csc_matrix(counts), assay="HTO",
        feature_names=ref["tags"], cell_names=cells,
        meta_data=pd.DataFrame(index=cells),
    )
    return obj, ref


@pytest.mark.parametrize("name", ["distinct", "ties"])
def test_every_call_is_seurats(name):
    obj, ref = _panel_object(name)
    multiseq_demux(obj)
    assert list(obj.meta_data["MULTI_ID"]) == ref["multi_id"]


@pytest.mark.parametrize("name", ["distinct", "ties"])
def test_every_autothresh_call_is_seurats(name):
    obj, ref = _panel_object(name)
    multiseq_demux(obj, autothresh=True)
    assert list(obj.meta_data["MULTI_ID"]) == ref["auto_multi_id"]


def test_doublets_are_named_as_seurat_names_them():
    obj, ref = _panel_object("distinct")
    multiseq_demux(obj)
    assert list(obj.meta_data["MULTI_classification"]) == ref["multi_classification"]
    assert sum("_" in c for c in ref["multi_classification"]) == 7


@pytest.mark.parametrize("autothresh", [False, True])
def test_a_doublet_is_named_by_its_own_two_highest_barcodes(autothresh):
    # Seurat reads these names by position, which slips after a cell whose
    # second-highest value is shared, and after autoThresh has dropped negatives.
    obj, ref = _panel_object("ties")
    multiseq_demux(obj, autothresh=autothresh)
    data = obj.assays["HTO"].layers["counts"].toarray()
    clr = np.log1p(data / np.exp(np.log1p(data).mean(axis=1, keepdims=True)))
    ids = obj.meta_data["MULTI_ID"].to_numpy()
    named = obj.meta_data["MULTI_classification"].to_numpy()
    assert (ids == "Doublet").any()
    for j in np.flatnonzero(ids == "Doublet"):
        first, second = np.argsort(-clr[:, j], kind="stable")[:2]
        assert named[j] == "_".join(sorted([ref["tags"][first], ref["tags"][second]]))
    if not autothresh:
        assert list(named) != ref["multi_classification"]


def test_bkde_is_kernsmooths():
    # KernSmooth::bkde(x, kernel = "normal") at points 1, 60, 100, 201, 300 and 401.
    x = np.array([0.1, 0.3, 0.35, 0.6, 1.2, 4, 4.1, 5.5])
    grid, dens = _bkde(x)
    at = [0, 59, 99, 200, 299, 400]
    np.testing.assert_allclose(grid[at], [
        -6.402577760999935, -3.6878173215049541, -1.8473017693049671,
        2.7999999999999998, 7.3552759916949677, 12.002577760999934], rtol=1e-12)
    np.testing.assert_allclose(dens[at], [
        7.2481198217805992e-06, 0.0062323227376487808, 0.055360532502645027,
        0.11153016281089292, 0.023797934258018391, 7.2481198218354836e-06], rtol=1e-9)


@pytest.mark.parametrize("y, peaks", [
    ([1, 1, 2, 1], [2]), ([1, 1, 0, 2], [3]), ([3, 1, 2, 2, 1, 5], [0, 2, 5]),
    ([0, 1, 0], [1]), ([2, 2, 2], []),
])
def test_local_maxima_are_seurats(y, peaks):
    # Seurat:::LocalMaxima, less one for zero-based indices.
    assert _local_maxima(np.array(y, dtype=float)).tolist() == peaks


def test_the_background_is_the_tallest_low_peak_not_the_leftmost():
    # Peaks at 0, 10 and 25, the one at 10 the tallest: at q = 0.5 the cutoff is
    # 17.5, not 12.5. Seurat:::ClassifyCells(d, 0.5) calls the 300 cells at 25 A
    # and leaves the 10 at 15 Negative.
    data = np.vstack([np.repeat([0.0, 10, 15, 25], [100, 590, 10, 300]), np.ones(1000)])
    calls, _ = _classify_cells(data, ["A", "B"], 0.5)
    assert list(calls) == ["Negative"] * 700 + ["A"] * 300


def test_a_cell_on_the_threshold_is_positive():
    # At q = 1 the cutoff is the positive mode itself, where 10 and 20 cells sit.
    # Seurat:::ClassifyCells(d, 1) calls 10 B, 10 Doublet and 30 Negative.
    data = np.zeros((2, 50))
    data[0, 40:] = 5
    data[1, 30:] = 5
    calls, _ = _classify_cells(data, ["A", "B"], 1.0)
    assert list(calls) == ["Negative"] * 30 + ["B"] * 10 + ["Doublet"] * 10


@pytest.mark.parametrize("autothresh", [False, True])
def test_a_hashtag_without_a_threshold_is_named(autothresh):
    # H1's background is so high that its own cells make no second peak, so all of
    # them are Negative. Seurat prints "No threshold found for H1"; this said nothing.
    # With autothresh the later rounds find one, once its cells are already gone.
    rng = np.random.default_rng(0)
    n = 600
    tags = ["H0", "H1", "H2", "H3"]
    background = np.array([3, 60, 8, 8.0])
    counts = rng.poisson(background[:, None] * rng.gamma(5, 1 / 5, size=(4, n))).astype(float)
    truth = rng.integers(0, 4, n)
    for c in range(n):
        counts[truth[c], c] += rng.poisson(120 * rng.gamma(5, 1 / 5))
    obj = create_truecell_object(counts=sp.csc_matrix(counts), assay="HTO",
                                 feature_names=tags, cell_names=[f"c{i}" for i in range(n)])
    with pytest.warns(UserWarning, match="no threshold for 1 of the 4 hashtags .*: H1.*hto_demux"):
        multiseq_demux(obj, autothresh=autothresh)
    calls = obj.meta_data["MULTI_ID"].to_numpy()
    assert (calls[truth == 1] == "Negative").mean() > 0.9
    assert (calls[truth == 0] == "H0").mean() > 0.9


def test_hashtags_that_all_have_a_threshold_give_no_warning():
    obj, _ = _hashing_object()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        multiseq_demux(obj)
