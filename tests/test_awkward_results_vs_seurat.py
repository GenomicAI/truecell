"""Hashing, Mixscape, SCTransform, JackStraw, ICA, leverage scores and the spatial statistics on
awkward input, against Seurat 6.0.1 (#522, #523, #524).

One panel of 200 genes and 360 cells: types of 200, 120, 36 and 4 cells, a gene without counts
and one with counts in a single cell, guides in 4 and in 2 cells, a hashtag in no cell and one in
3, a cell without any tag, two pairs of cells in the same place. The numbers are in
``tests/data/awkward_results_r_reference.json``.

Regenerate with:

    Rscript tests/data/make_awkward_results_r_reference.R
"""
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

import truecell as tc
from truecell.spatial.fov import create_fovs

R = json.loads((Path(__file__).parent / "data" / "awkward_results_r_reference.json").read_text())
COUNTS = np.array(R["counts"], float)
GENES = [f"g{i:03d}" for i in range(1, COUNTS.shape[0] + 1)]
CELLS = [f"c{i:03d}" for i in range(1, COUNTS.shape[1] + 1)]
TAGS = pd.DataFrame(R["tags"], index=[f"T{i}" for i in range(1, 7)], columns=CELLS, dtype=float)
META = pd.DataFrame({c: R[c] for c in ("guide", "batch", "type")}, index=CELLS)


def _object(counts=COUNTS, cells=CELLS, assay="RNA"):
    obj = tc.create_truecell_object(sp.csc_matrix(counts), feature_names=GENES,
                                    cell_names=list(cells), assay=assay)
    for column in META:
        obj.meta_data[column] = META.loc[list(cells), column].to_numpy()
    tc.normalize_data(obj)
    return obj


@pytest.fixture(scope="module")
def reduced():
    """For functions that write nothing another test reads; the others take a copy."""
    obj = _object()
    obj.get_assay().variable_features = GENES[:150]
    tc.scale_data(obj, features=GENES)
    tc.run_pca(obj, n_pcs=20, features=GENES[:150])
    return obj


def _copy(obj):
    return obj.subset(cells=obj.cell_names())


def _dense(x):
    return x.toarray() if sp.issparse(x) else np.asarray(x)


def _numbers(values):
    return np.array(values, dtype=float)            # None, R's NA, becomes nan


def _signed(ours, theirs):
    return ours * np.sign((ours * theirs).sum(axis=0))


def test_the_reference_was_recorded_on_seurat_6_0_1():
    assert R["versions"]["Seurat"] == "6.0.1"


def test_the_input_is_as_awkward_as_it_says():
    assert COUNTS[198].sum() == 0 and (COUNTS[199] > 0).sum() == 1
    assert META["type"].value_counts().to_dict() == {"t1": 200, "t2": 120, "t3": 36, "t4": 4}
    assert (META["guide"] == "C").sum() == 4 and (META["guide"] == "D").sum() == 2
    assert TAGS.loc["T5"].sum() == 0 and (TAGS.loc["T6"] > 0).sum() == 3
    assert TAGS["c007"].sum() == 0
    places = set(zip(R["spatial"]["x"], R["spatial"]["y"]))
    assert len(places) == len(CELLS) - 2


# ------------------------------------------------------------------- hashtags (#522)

HASHED = ["clean", "empty_cell", "two_tags", "few_cells"]
UNEVEN = ["rare_tag", "unused_tag"]


def _tagged(panel):
    want = R["hashing"][panel]
    counts = TAGS.loc[want["tags"], want["cells"]]
    obj = tc.create_truecell_object(sp.csc_matrix(counts.to_numpy()), assay="HTO",
                                    feature_names=want["tags"], cell_names=want["cells"])
    tc.normalize_data(obj, assay="HTO", normalization_method="CLR")
    return obj, want


@pytest.mark.parametrize("kfunc", ["clara", "kmeans"])
@pytest.mark.parametrize("panel", HASHED)
def test_hto_demux(panel, kfunc):
    obj, want = _tagged(panel)
    meta, want = tc.hto_demux(obj, kfunc=kfunc).meta_data, want[kfunc]
    assert list(meta["HTO_classification"]) == want["classification"]
    assert list(meta["HTO_classification.global"]) == want["global"]
    assert list(meta["hash.ID"].astype(str)) == want["id"]
    np.testing.assert_allclose(meta["HTO_margin"], want["margin"], atol=1e-9)


@pytest.mark.parametrize("kfunc", ["clara", "kmeans"])
@pytest.mark.parametrize("panel", UNEVEN)
def test_hto_demux_stops_where_seurat_does(panel, kfunc):
    obj, want = _tagged(panel)
    assert want[kfunc]["error"] == "Cells with zero counts exist as a cluster."
    with pytest.raises(ValueError, match="Cells with zero counts exist as a cluster"):
        tc.hto_demux(obj, kfunc=kfunc)


@pytest.mark.filterwarnings("ignore:multiseq_demux found no threshold")
@pytest.mark.parametrize("panel", HASHED + UNEVEN)
def test_multiseq_demux(panel):
    obj, want = _tagged(panel)
    meta = tc.multiseq_demux(obj).meta_data
    assert list(meta["MULTI_ID"].astype(str)) == want["multiseq"]["id"]
    assert list(meta["MULTI_classification"].astype(str)) == want["multiseq"]["classification"]


@pytest.mark.filterwarnings("ignore:multiseq_demux found no threshold")
@pytest.mark.parametrize("panel", HASHED + UNEVEN)
def test_multiseq_demux_that_finds_its_threshold(panel):
    """Only the names of doublets differ: Seurat takes them from the wrong rows."""
    obj, want = _tagged(panel)
    meta = tc.multiseq_demux(obj, autothresh=True).meta_data
    ours, theirs = meta["MULTI_ID"].astype(str).to_numpy(), want["autothresh"]
    assert list(ours) == theirs["id"]
    differ = meta["MULTI_classification"].astype(str).to_numpy() != np.array(theirs["classification"])
    assert set(ours[differ]) <= {"Doublet"}
    assert differ.mean() < 0.04


def test_one_hashtag_is_refused():
    """Seurat calls the cells. With one hashtag no doublet can be told from a singlet."""
    obj, want = _tagged("one_tag")
    assert set(want["clara"]["global"]) == {"Negative", "Singlet"}
    assert "Doublet" not in want["multiseq"]["id"]
    with pytest.raises(ValueError, match="at least 2 hashtags"):
        tc.hto_demux(obj)
    with pytest.raises(ValueError, match="at least 2 barcodes"):
        tc.multiseq_demux(obj)


# ------------------------------------------------------------------- Mixscape (#522)

def _sign(obj, split_by=None):
    tc.calc_perturb_sig(obj, features=GENES, labels="guide", ndims=10, num_neighbors=20,
                        split_by=split_by)
    return obj


@pytest.fixture(scope="module")
def signed(reduced):
    return _sign(_copy(reduced))


@pytest.mark.parametrize("split_by, case", [(None, "signature"), ("batch", "signature_by_batch")])
def test_calc_perturb_sig(reduced, split_by, case):
    ours = _dense(_sign(_copy(reduced), split_by).assays["PRTB"].layer_data("data"))
    ours = ours[np.ix_(R["some_genes"], R["some_cells"])]
    np.testing.assert_allclose(ours, R["mixscape"][case], atol=1e-9)
    assert R["mixscape"]["signature"] != R["mixscape"]["signature_by_batch"]


def test_calc_perturb_sig_stops_for_a_group_without_controls(reduced):
    assert R["mixscape"]["signature_by_type"].startswith("Cannot find more nearest neighbours")
    with pytest.raises(ValueError, match="'t4' has no 'NT' cells"):
        _sign(_copy(reduced), "type")


@pytest.mark.parametrize("case, options", [
    ("default", {}), ("low_bar", {"min_de_genes": 1, "min_cells": 2})])
def test_run_mixscape(signed, case, options):
    meta = tc.run_mixscape(_copy(signed), layer="data", labels="guide", **options).meta_data
    want = R["mixscape"][case]
    assert list(meta["mixscape_class"]) == want["class"]
    assert list(meta["mixscape_class.global"]) == want["global"]
    p, theirs = meta["mixscape_class_p_ko"].to_numpy(float), np.array(want["p"])
    np.testing.assert_allclose(np.nan_to_num(p), theirs, atol=1e-9)
    # Seurat writes 0 for the cells no mixture was fitted to.
    assert np.isnan(p).any() and set(theirs[np.isnan(p)]) == {0.0}


def test_mixscape_lda(signed):
    obj = tc.mixscape_lda(_copy(signed), npcs=5, labels="guide")
    ours, want = obj.reductions["lda"].cell_embeddings[R["some_cells"]], np.array(R["mixscape"]["lda"])
    np.testing.assert_allclose(_signed(ours, want), want, atol=1e-8)


# ------------------------------------------------------------------- SCTransform (#523)

def _same_counts(assay, cells, want):
    """The corrected counts, all of them by their md5 and first by their sums, which say where."""
    counts = _dense(assay.layer_data("counts"))
    assert (list(assay.features()), list(cells)) == (want["genes"], want["cells"])
    np.testing.assert_array_equal(counts.sum(axis=1), want["by_gene"])
    np.testing.assert_array_equal(counts.sum(axis=0), want["by_cell"])
    text = ",".join(str(int(x)) for x in counts.ravel(order="F"))
    assert hashlib.md5(text.encode()).hexdigest() == want["md5"]


@pytest.mark.filterwarnings("ignore:sctransform gave counts to cells")
@pytest.mark.parametrize("case, options", [
    ("v2", {}), ("v1", {"vst_flavor": "v1"}), ("some_cells", {"n_cells": 150}),
    ("regressed", {"vars_to_regress": ["nCount_RNA", "batch"]}), ("forty_cells", {})])
def test_sctransform(case, options):
    obj = _object(COUNTS[:, ::9], CELLS[::9]) if case == "forty_cells" else _object()
    tc.sctransform(obj, **options)
    assay, want = obj.assays["SCT"], R["sctransform"][case]
    _same_counts(assay, obj.cell_names(), want)
    assert list(assay.variable_features) == want["variable"]
    residuals = pd.DataFrame(_dense(assay.layer_data("scale.data")),
                             index=assay.features("scale.data"), columns=obj.cell_names())
    np.testing.assert_allclose(residuals.loc[want["residual_genes"], want["residual_cells"]],
                               want["residuals"], atol=1e-8)


@pytest.mark.filterwarnings("ignore:(sctransform|prep_sct_find_markers) gave counts to cells")
def test_prep_sct_find_markers():
    halves = []
    for batch in ("r1", "r2"):
        own = (META["batch"] == batch).to_numpy()
        halves.append(tc.sctransform(_object(COUNTS[:, own], META.index[own])))
    merged = halves[0].merge(halves[1])
    before = _dense(merged.assays["SCT"].layer_data("counts")).copy()
    tc.prep_sct_find_markers(merged, verbose=False)
    want = R["sctransform"]["prepared"]
    _same_counts(merged.assays["SCT"], merged.cell_names(), want)
    assert (before != _dense(merged.assays["SCT"].layer_data("counts"))).any()


def _emptied(*cells):
    counts = COUNTS.copy()
    counts[:, list(cells)] = 0
    return counts


NO_COUNTS = "no counts, where Seurat's SCTransform stops"


@pytest.mark.parametrize("cells, says", [((8,), "1 cell has"), ((8, 20, 21), "3 cells have")])
def test_sctransform_says_how_many_cells_have_no_counts(cells, says):
    assert "log_umi" in R["sctransform"]["empty_cell"]
    with pytest.warns(UserWarning, match=f"^{says} {NO_COUNTS}") as caught:
        obj = tc.sctransform(_object(_emptied(*cells)))
    assert len([w for w in caught if NO_COUNTS in str(w.message)]) == 1
    assert caught[0].filename == __file__
    assert obj.assays["SCT"].cells() == CELLS                   # none is left out


def test_the_cells_without_counts_of_every_layer_are_added_up():
    obj = _object(_emptied(8, 20, 21))                          # r2, r2 and r1
    obj.assays["RNA"] = obj.assays["RNA"].split_layers(list(META["batch"]))
    with pytest.warns(UserWarning, match=f"^3 cells have {NO_COUNTS}"):
        tc.sctransform(obj)


def test_the_cells_without_counts_of_a_layer_on_disk(tmp_path):
    obj = _object(_emptied(8, 20))
    layers = obj.assays["RNA"].layers
    layers["counts"] = tc.write_lazy_matrix(layers["counts"], tmp_path / "counts")
    with pytest.warns(UserWarning, match=f"^2 cells have {NO_COUNTS}"):
        tc.sctransform(obj)


def test_a_cell_with_a_single_read_is_not_one_of_them():
    counts = _emptied(8)
    counts[0, 8] = 1
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=f".*{NO_COUNTS}")
        tc.sctransform(_object(counts))


# ------------------------------------------------- JackStraw, ICA, leverage scores (#523)

@pytest.mark.parametrize("case", ["default", "tenth", "thousandth"])
def test_jack_straw(reduced, case):
    want, obj = R["jackstraw"][case], _copy(reduced)
    found = tc.jack_straw(obj, dims=5, num_replicate=20, prop_freq=want["prop_freq"])
    np.testing.assert_allclose(found.empirical_p_values, want["empirical"], atol=1e-9)
    np.testing.assert_allclose(tc.score_jackstraw(obj, dims=5), want["score"], rtol=1e-8)


def test_run_ica(reduced):
    obj = _copy(reduced)
    tc.run_ica(obj, nics=6, features=GENES[:100])
    want = np.array(R["ica"])
    ours = np.asarray(obj.reductions["ica"].cell_embeddings)[R["some_cells"]]
    np.testing.assert_allclose(_signed(ours, want), want, atol=1e-8)


@pytest.mark.parametrize("case, seurats_error", [("many_genes", 1e-3), ("few_genes", 0.5)])
def test_leverage_scores_are_the_exact_ones(reduced, case, seurats_error):
    """Seurat's come from an iterative solver that starts at random: they are near the exact
    scores with 150 genes, and not with 30, where it warns that it did not converge."""
    want = R["leverage"][case]
    ours = tc.leverage_score(reduced, features=GENES[:want["genes"]])
    np.testing.assert_allclose(ours, want["exact"], atol=1e-9)
    errors = want["largest_error"]
    assert 1e-6 < min(errors) and max(errors) < seurats_error and len(set(errors)) == len(errors)
    np.testing.assert_allclose(ours, want["seurat"], atol=max(errors) + 1e-9)


# ------------------------------------------------------------------- spatial (#524)

def _placed(cells=None):
    cells = CELLS if cells is None else cells
    at = [CELLS.index(c) for c in cells]
    obj = _object(COUNTS[:, at], cells, assay="Spatial")
    tc.scale_data(obj, features=GENES)
    where = pd.DataFrame({"x": _numbers(R["spatial"]["x"])[at],
                          "y": _numbers(R["spatial"]["y"])[at], "cell": cells})
    obj.images = create_fovs(where, fov=np.repeat("im", len(cells)), assay="Spatial")
    return obj


def test_mark_variogram_with_cells_in_the_same_place():
    ours = tc.find_spatially_variable_features(_placed(), features=GENES).loc[GENES]
    want = R["spatial"]["markvariogram"]
    np.testing.assert_allclose(ours["markvariogram"], _numbers(want["value"]), rtol=1e-8)
    ranks = _numbers(want["rank"])
    known = ~np.isnan(ranks)
    assert list(np.flatnonzero(~known)) == [198]                # the gene without counts
    np.testing.assert_array_equal(ours["markvariogram_rank"][known], ranks[known])
    assert ours["markvariogram_rank"].iloc[198] == len(GENES)


def test_morans_i_stops_for_cells_in_the_same_place():
    """Seurat finds nothing for any gene, and still ranks them in the order they came in."""
    want = R["spatial"]["moransi"]
    assert np.isnan(_numbers(want["observed"])).all()
    assert [r for r in want["rank"] if r is not None] == list(range(1, len(GENES)))
    with pytest.raises(ValueError, match="share the same coordinates"):
        tc.find_spatially_variable_features(_placed(), features=GENES, method="moransi")


def test_morans_i_once_they_are_apart():
    apart = [c for c in CELLS if c not in ("c002", "c010")]
    ours = tc.find_spatially_variable_features(_placed(apart), features=GENES, method="moransi")
    want = _numbers(R["spatial"]["moransi_apart"]["observed"])
    assert np.isnan(want).sum() == 1
    np.testing.assert_allclose(ours["moransi"].loc[GENES], want, rtol=1e-8, atol=1e-10)


def test_build_niche_assay():
    obj, want = _placed(), R["spatial"]["niche"]
    tc.build_niche_assay(obj, "type", image="im", k=10, niches=3)
    assert obj.assays["niche"].features() == want["groups"]
    np.testing.assert_array_equal(_dense(obj.assays["niche"].layer_data("counts")), want["counts"])
    # k-means numbers the niches at random: the partition is compared.
    assert adjusted_rand_score(want["niches"], obj.meta_data["niches"].astype(str)) == 1.0
