"""Tests for reference mapping (v0.3.0).

  * find_transfer_anchors  (transfer.py)
  * transfer_data          (transfer.py)

Builds an annotated reference and an unlabelled query (same two cell types, the
query carrying a batch-effect gene block the reference never sees), then checks
that projecting the query into the reference and transferring the ``celltype``
label recovers the query's true cell types. Network-free.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from truecell.truecell import create_truecell_object  # noqa: E402
from truecell.preprocessing import (  # noqa: E402
    normalize_data,
    find_variable_features,
    scale_data,
)
from truecell.transfer import (  # noqa: E402
    find_transfer_anchors,
    transfer_data,
    TransferAnchors,
)


def _labelled_object(batch, seed=0, n_per=60, G=200):
    """Two cell types (A/B); batch '2' carries a batch-effect gene block."""
    rng = np.random.default_rng(seed)
    mat = np.zeros((G, 2 * n_per))
    celltype, cells = [], []
    c = 0
    for t in ("A", "B"):
        for _ in range(n_per):
            base = rng.gamma(0.3, size=G) + 0.05
            if t == "A":
                base[0:50] += 5.0
            else:
                base[50:100] += 5.0
            if batch == "2":
                base[100:150] += 4.0          # batch-specific gene block
            mat[:, c] = rng.poisson(base * 3000.0 / base.sum())
            celltype.append(t)
            cells.append(f"b{batch}_c{c}")
            c += 1

    meta = pd.DataFrame({"celltype": celltype, "batch": batch}, index=cells)
    obj = create_truecell_object(
        counts=sp.csc_matrix(mat), assay="RNA",
        feature_names=[f"g{i}" for i in range(G)], cell_names=cells,
        meta_data=meta,
    )
    normalize_data(obj)
    find_variable_features(obj, selection_method="vst", nfeatures=150)
    scale_data(obj)
    return obj, np.array(celltype)


def _ref_query(seed=0):
    reference, ct_ref = _labelled_object("1", seed=seed)
    query, ct_query = _labelled_object("2", seed=seed + 1)
    return reference, query, ct_ref, ct_query


# ----------------------------------------------------------------------
# find_transfer_anchors
# ----------------------------------------------------------------------


def test_find_transfer_anchors_returns_scored_anchors():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, k_filter=0)

    assert isinstance(anchors, TransferAnchors)
    df = anchors.anchors
    assert list(df.columns) == ["cell1", "cell2", "score"]
    assert len(df) > 0
    assert df["cell1"].between(0, len(reference) - 1).all()
    assert df["cell2"].between(0, len(query) - 1).all()
    assert df["score"].between(0.0, 1.0).all()
    assert anchors.query_embedding.shape[0] == len(query)


def test_find_transfer_anchors_rejects_unknown_reduction():
    reference, query, _, _ = _ref_query()
    with pytest.raises(ValueError):
        find_transfer_anchors(reference, query, reduction="mnn")


def test_find_transfer_anchors_is_deterministic():
    reference, query, _, _ = _ref_query()
    a1 = find_transfer_anchors(reference, query)
    a2 = find_transfer_anchors(reference, query)
    pd.testing.assert_frame_equal(a1.anchors, a2.anchors)


def test_find_transfer_anchors_cca_reduction():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query, reduction="cca")
    assert anchors.reduction == "cca"
    assert len(anchors.anchors) > 0
    assert anchors.loadings is None and anchors.feature_mean is None


def _drop_scale_data(obj):
    assay = obj.get_assay()
    assay.layers.pop("scale.data", None)
    assay._layer_features.pop("scale.data", None)
    assay._layer_cells.pop("scale.data", None)


def test_query_needs_no_scale_data():
    """The query is scaled with the reference's statistics, inside the call."""
    reference, query, _, ct_query = _ref_query()
    with_scaled = find_transfer_anchors(reference, query)
    _drop_scale_data(query)
    assert "scale.data" not in query.get_assay().layers
    without = find_transfer_anchors(reference, query)
    pd.testing.assert_frame_equal(with_scaled.anchors, without.anchors)
    pred = transfer_data(without, refdata="celltype")
    assert _accuracy(pred["predicted.id"], ct_query) > 0.85


def test_query_is_scaled_with_the_reference_statistics():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    feats = anchors.anchor_features
    ref_data = reference.get_assay().layer_data("data", features=feats).toarray()
    np.testing.assert_allclose(anchors.feature_mean, ref_data.mean(axis=1))
    np.testing.assert_allclose(anchors.feature_sd, ref_data.std(axis=1, ddof=1))
    q = query.get_assay().layer_data("data", features=feats).toarray()
    scaled = np.minimum((q - anchors.feature_mean[:, None]) / anchors.feature_sd[:, None], 10)
    np.testing.assert_allclose(anchors.query_embedding, scaled.T @ anchors.loadings, atol=1e-10)


def test_default_features_are_the_reference_variable_features():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    in_query = set(query.get_assay().features())
    expected = [f for f in reference.get_assay().variable_features if f in in_query]
    assert anchors.anchor_features == expected


def test_reference_without_variable_features_raises():
    reference, query, _, _ = _ref_query()
    reference.get_assay().variable_features = []
    with pytest.raises(ValueError, match="variable features"):
        find_transfer_anchors(reference, query)


def test_missing_anchor_features_are_dropped_with_a_warning():
    reference, query, _, _ = _ref_query()
    feats = list(reference.get_assay().variable_features[:60]) + ["not_a_gene"]
    with pytest.warns(UserWarning, match="1 of the 61 anchor_features"):
        anchors = find_transfer_anchors(reference, query, anchor_features=feats)
    assert "not_a_gene" not in anchors.anchor_features


def test_layer_argument_is_deprecated():
    reference, query, _, _ = _ref_query()
    with pytest.warns(FutureWarning, match="layer"):
        find_transfer_anchors(reference, query, layer="scale.data")


def test_k_anchor_larger_than_the_query_raises():
    reference, query, _, _ = _ref_query()
    small = query.subset(cells=query.cell_names()[:5])
    with pytest.raises(ValueError, match="k_anchor"):
        find_transfer_anchors(reference, small)


def test_k_filter_larger_than_the_query_turns_the_filter_off():
    reference, query, _, _ = _ref_query()
    with pytest.warns(UserWarning, match="without anchor filtering"):
        filtered = find_transfer_anchors(reference, query, k_filter=10_000)
    pd.testing.assert_frame_equal(filtered.anchors,
                                  find_transfer_anchors(reference, query).anchors)


def test_dims_accepts_a_count_or_0_based_indices():
    reference, query, _, _ = _ref_query()
    by_count = find_transfer_anchors(reference, query, dims=10)
    by_range = find_transfer_anchors(reference, query, dims=range(10))
    assert by_count.dims == by_range.dims == 10
    pd.testing.assert_frame_equal(by_count.anchors, by_range.anchors)


def test_dims_below_one_raises():
    reference, query, _, _ = _ref_query()
    with pytest.raises(ValueError, match="dims must be at least 1"):
        find_transfer_anchors(reference, query, dims=0)


@pytest.mark.parametrize("reduction", ["pcaproject", "cca"])
def test_dims_above_what_the_data_allow_are_capped_with_a_warning(reduction):
    reference, query, _, _ = _ref_query()
    with pytest.warns(UserWarning, match=r"dims \(10000\) is more than") as record:
        anchors = find_transfer_anchors(reference, query, reduction=reduction,
                                        dims=10_000)
    assert anchors.dims < 10_000
    # The warning points at the caller's line, on both paths.
    assert [w.filename for w in record if "dims" in str(w.message)] == [__file__]


def test_split_data_layers_get_a_clear_error():
    reference, query, _, _ = _ref_query()
    half = len(query.cell_names()) // 2
    split = query.get_assay().split_layers(
        ["a" if i < half else "b" for i in range(len(query.cell_names()))],
        layer="data",
    )
    query.assays[query.active_assay] = split
    assert "data" not in query.get_assay().layers
    with pytest.raises(ValueError, match="query's 'data' is split into layers"):
        find_transfer_anchors(reference, query)


def test_k_filter_larger_than_the_reference_keeps_every_anchor_with_a_warning():
    reference, query, _, _ = _ref_query()
    small = reference.subset(cells=reference.cell_names()[:90])
    assert len(small.cell_names()) < 100 <= len(query.cell_names())
    with pytest.warns(UserWarning, match="larger than the number of cells in the reference"):
        filtered = find_transfer_anchors(small, query, k_filter=100)
    pd.testing.assert_frame_equal(filtered.anchors,
                                  find_transfer_anchors(small, query).anchors)


def test_features_missing_from_a_data_layer_are_left_out_with_a_warning():
    """A v5 layer can hold a subset of the assay's features."""
    reference, query, _, _ = _ref_query()
    assay = reference.get_assay()
    gone = assay.variable_features[0]
    names = assay.features(layer="data")
    keep = [i for i, f in enumerate(names) if f != gone]
    assay.layers["data"] = assay.layers["data"][keep]
    assay._layer_features["data"] = [names[i] for i in keep]
    with pytest.warns(UserWarning, match=f"does not hold: {gone}"):
        anchors = find_transfer_anchors(reference, query)
    assert gone not in anchors.anchor_features
    assert len(anchors.anchors) > 0


def test_features_constant_in_the_reference_stay_in_anchor_features():
    """RunPCA drops them from the projection; anchor.features keeps them."""
    reference, query, _, _ = _ref_query()
    assay = reference.get_assay()
    flat = assay.variable_features[0]
    row = assay.features(layer="data").index(flat)
    data = assay.layers["data"].tolil()
    data[row, :] = 1.0
    assay.layers["data"] = data.tocsc()
    anchors = find_transfer_anchors(reference, query)
    assert flat in anchors.anchor_features
    assert flat not in anchors.projection_features
    assert len(anchors.projection_features) == len(anchors.anchor_features) - 1
    assert anchors.loadings.shape[0] == len(anchors.projection_features)


# ----------------------------------------------------------------------
# transfer_data — classification
# ----------------------------------------------------------------------


def _accuracy(predicted, truth):
    return float(np.mean(np.asarray(predicted) == np.asarray(truth)))


def test_transfer_data_predicts_query_celltypes():
    reference, query, _, ct_query = _ref_query()
    anchors = find_transfer_anchors(reference, query, reduction="pcaproject")

    pred = transfer_data(anchors, refdata="celltype")

    assert list(pred.index) == query.cell_names()
    assert "predicted.id" in pred.columns
    assert "prediction.score.max" in pred.columns
    # Projection should annotate the query despite its batch block.
    assert _accuracy(pred["predicted.id"], ct_query) > 0.85


def test_transfer_data_scores_form_a_distribution():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    pred = transfer_data(anchors, refdata="celltype")

    score_cols = [c for c in pred.columns if c.startswith("prediction.score.")
                  and c != "prediction.score.max"]
    assert set(score_cols) == {"prediction.score.A", "prediction.score.B"}
    # Per-class scores are a probability distribution over the classes.
    row_sums = pred[score_cols].sum(axis=1).to_numpy()
    assert np.allclose(row_sums, 1.0)
    assert (pred["prediction.score.max"] >= 0.5).all()
    assert pred[score_cols].to_numpy().min() >= 0.0


def test_transfer_data_accepts_label_array():
    reference, query, ct_ref, ct_query = _ref_query()
    anchors = find_transfer_anchors(reference, query)

    # Same labels, passed as a raw per-reference-cell array instead of a column.
    pred = transfer_data(anchors, refdata=ct_ref)
    assert _accuracy(pred["predicted.id"], ct_query) > 0.85


def test_transfer_data_classes_follow_first_appearance():
    """TransferData orders the classes as `unique(refdata)`, not alphabetically."""
    reference, query, ct_ref, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    renamed = np.where(ct_ref == "A", "zeta", "alpha")
    first = renamed[0]
    pred = transfer_data(anchors, refdata=renamed)
    cols = [c for c in pred.columns if c.startswith("prediction.score.")]
    other = "alpha" if first == "zeta" else "zeta"
    assert cols == [f"prediction.score.{first}", f"prediction.score.{other}",
                    "prediction.score.max"]


def test_transfer_data_l2_norm_weights_on_the_normalised_embedding():
    reference, query, _, ct_query = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    l2 = transfer_data(anchors, refdata="celltype", l2_norm=True)
    assert _accuracy(l2["predicted.id"], ct_query) > 0.85
    # The two toy types separate perfectly, so every label score is 1 either
    # way; imputed expression shows that the weights themselves differ.
    feats = ["g10", "g60"]
    expr = reference.get_assay().layer_data("data", features=feats).toarray()
    raw_imp = transfer_data(anchors, refdata=expr, refdata_features=feats)
    l2_imp = transfer_data(anchors, refdata=expr, refdata_features=feats, l2_norm=True)
    assert not np.allclose(raw_imp.to_numpy(), l2_imp.to_numpy())


def test_transfer_data_unknown_column_raises():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    with pytest.raises(KeyError):
        transfer_data(anchors, refdata="no_such_column")


def test_transfer_data_wrong_length_array_raises():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    with pytest.raises(ValueError):
        transfer_data(anchors, refdata=np.array(["A", "B", "A"]))


# ----------------------------------------------------------------------
# transfer_data — continuous imputation
# ----------------------------------------------------------------------


def test_transfer_data_imputes_expression():
    reference, query, _, ct_query = _ref_query()
    anchors = find_transfer_anchors(reference, query)

    # Impute the two cell-type marker blocks from the reference onto the query.
    feats = ["g10", "g60"]     # g10 ↑ in type A, g60 ↑ in type B
    ref_expr = reference.get_assay().layer_data("data", features=feats)
    ref_expr = ref_expr.toarray() if sp.issparse(ref_expr) else np.asarray(ref_expr)

    imputed = transfer_data(anchors, refdata=ref_expr, refdata_features=feats)

    assert list(imputed.index) == feats
    assert list(imputed.columns) == query.cell_names()
    assert imputed.shape == (2, len(query))

    # g10 should read higher in the query cells the reference calls type A.
    a_mask = ct_query == "A"
    assert imputed.loc["g10"].to_numpy()[a_mask].mean() > \
        imputed.loc["g10"].to_numpy()[~a_mask].mean()
    assert imputed.loc["g60"].to_numpy()[~a_mask].mean() > \
        imputed.loc["g60"].to_numpy()[a_mask].mean()


def test_imputation_wants_one_column_per_reference_cell():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    n = len(reference)
    for width in (n - 1, n + 3):
        for make in (np.asarray, sp.csc_matrix, pd.DataFrame):
            with pytest.raises(ValueError, match=f"{width} columns but the reference has {n} cells"):
                transfer_data(anchors, refdata=make(np.ones((2, width))))


def test_imputation_matches_a_named_frame_by_name():
    # Seurat 6.0.1's ValidateParams_TransferData: refdata[, reference.cells].
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    cells, feats = reference.cell_names(), ["g10", "g60"]
    expr = np.random.default_rng(0).random((2, len(cells)))
    want = transfer_data(anchors, refdata=expr, refdata_features=feats)

    frame = pd.DataFrame(expr, index=feats, columns=cells)
    shuffled = frame[list(np.random.default_rng(1).permutation(cells))]
    for refdata in (frame, shuffled):
        pd.testing.assert_frame_equal(transfer_data(anchors, refdata=refdata), want)
    named = transfer_data(anchors, refdata=shuffled, refdata_features=["x", "y"])
    assert list(named.index) == ["x", "y"]

    # Without names of its own a frame is taken by position, like an array.
    plain = transfer_data(anchors, refdata=pd.DataFrame(expr))
    np.testing.assert_array_equal(plain, want)
    assert list(plain.index) == ["feature_0", "feature_1"]


def test_imputation_refuses_a_frame_named_for_other_cells():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    cells = reference.cell_names()
    expr = np.ones((2, len(cells)))
    with pytest.raises(ValueError, match="not the reference's cells .*'other'"):
        transfer_data(anchors, refdata=pd.DataFrame(expr, columns=[*cells[:-1], "other"]))
    with pytest.raises(ValueError, match="not the reference's cells .*is there twice"):
        transfer_data(anchors, refdata=pd.DataFrame(expr, columns=[*cells[:-1], cells[0]]))


def test_imputation_takes_a_sparse_layer():
    """The example in tutorials/README.md hands over the data layer as it is stored."""
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    feats = ["g10", "g60"]
    layer = reference.get_assay().layer_data("data", features=feats)
    assert sp.issparse(layer)
    np.testing.assert_allclose(
        transfer_data(anchors, refdata=layer, refdata_features=feats),
        transfer_data(anchors, refdata=layer.toarray(), refdata_features=feats))


def test_transfer_data_no_anchors_raises():
    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    anchors.anchors = anchors.anchors.iloc[0:0]  # drop every anchor
    with pytest.raises(ValueError):
        transfer_data(anchors, refdata="celltype")


def test_a_constant_row_scales_to_zero_whatever_its_value():
    """Rounding gives a constant row an SD near 1e-16, and scaled it to ±1."""
    from truecell.mixscape import _scale_rows as mixscape_scale
    from truecell.transfer import _row_mean_sd, _scale_rows

    rows = np.repeat(np.arange(1, 41)[:, None] / 7, 75, axis=1)
    scaled, _, sd = _scale_rows(rows, True)
    # ScaleData in Seurat 6.0.1 leaves at most 1e-7 of such a row.
    assert np.abs(scaled).max() < 1e-7 and not sd.any()
    assert not mixscape_scale(rows).any()
    for mat in (rows, sp.csr_matrix(rows)):
        assert (_row_mean_sd(mat, True)[1] == 1).all()


@pytest.mark.parametrize("blank", [None, np.nan, pd.NA])
@pytest.mark.parametrize("as_column", [True, False])
def test_unlabelled_reference_cells_are_no_class(blank, as_column):
    """As in Seurat, their anchors add no score to any class (#405)."""
    reference, query, ct_ref, ct_query = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    labels = np.array(ct_ref, dtype=object)
    labels[::3] = blank
    if as_column:
        reference.meta_data["part"] = labels
    pred = transfer_data(anchors, refdata="part" if as_column else labels)
    scores = [c for c in pred if c.startswith("prediction.score.") and not c.endswith(".max")]
    assert sorted(scores) == ["prediction.score.A", "prediction.score.B"]
    assert set(pred["predicted.id"]) == {"A", "B"}
    assert _accuracy(pred["predicted.id"], ct_query) > 0.85
    # What is left of each score is the weight of the labelled anchors of its class.
    whole = transfer_data(anchors, refdata=ct_ref)
    assert (pred[scores] <= whole[scores] + 1e-12).all().all()
    assert (pred[scores].sum(axis=1) < 1 - 1e-6).any()


def test_a_reference_without_any_label_raises():
    reference, query, ct_ref, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    with pytest.raises(ValueError, match="None of the .* reference cells has a label"):
        transfer_data(anchors, refdata=np.full(len(ct_ref), None))


def test_a_named_series_of_labels_is_matched_by_name():
    # It was read in the order of its rows, so a sorted one gave the wrong labels.
    reference, query, _, ct_query = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    whole = transfer_data(anchors, refdata="celltype")
    labels = reference.meta_data["celltype"]
    mixed = labels.sample(frac=1, random_state=0)
    pred = transfer_data(anchors, refdata=mixed)
    assert _accuracy(pred["predicted.id"], ct_query) > 0.85
    pd.testing.assert_series_equal(pred["predicted.id"], whole["predicted.id"])
    # Without names of its own, by position, as an array is.
    pd.testing.assert_frame_equal(transfer_data(anchors, labels.reset_index(drop=True)), whole)

    other = labels.rename(index={labels.index[0]: "someone_else"})
    with pytest.raises(ValueError, match="not the reference's cells .*'someone_else'"):
        transfer_data(anchors, refdata=other)
    # The default index, in another order: its numbers are not cell names.
    with pytest.raises(ValueError, match="not the reference's cells"):
        transfer_data(anchors, refdata=labels.reset_index(drop=True)[::-1])
    with pytest.raises(ValueError, match="has 119 labels but the reference has 120"):
        transfer_data(anchors, refdata=labels.iloc[1:])


def test_a_cell_with_no_score_has_no_predicted_id():
    # Seurat gives it the first class, a label with nothing behind it.
    reference, query, ct_ref, ct_query = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    labels = np.array(ct_ref, dtype=object)
    labels[ct_ref == "B"] = np.nan
    labels[np.flatnonzero(ct_ref == "B")[-1]] = "B"
    with pytest.warns(UserWarning, match="score of 0 for every label.*without a label"):
        pred = transfer_data(anchors, refdata=labels, k_weight=5)
    none = pred["prediction.score.max"].to_numpy() == 0
    assert none.sum() > 10 and (ct_query[none] == "B").all()
    np.testing.assert_array_equal(pred["predicted.id"].isna(), none)


def test_k_weight_below_2_is_refused():
    # Every weight is then 0: Seurat's TransferData stops, its IntegrateData gives NaN.
    from truecell.anchors import find_integration_anchors, integrate_data

    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    with pytest.raises(ValueError, match="k_weight must be at least 2, not 1"):
        transfer_data(anchors, refdata="celltype", k_weight=1)
    pair = find_integration_anchors([reference, query], dims=10)
    with pytest.raises(ValueError, match="k_weight must be at least 2, not 1"):
        integrate_data(pair, k_weight=1)


def test_one_anchor_is_refused():
    """`k_weight` was lowered to 1 for it, so every weight was 0 and every label missing."""
    from truecell.anchors import find_integration_anchors, integrate_data

    reference, query, _, _ = _ref_query()
    anchors = find_transfer_anchors(reference, query)
    pair = find_integration_anchors([reference, query], dims=10)
    for found, use in ((anchors, lambda: transfer_data(anchors, refdata="celltype")),
                       (pair, lambda: integrate_data(pair))):
        found.anchors = found.anchors.iloc[:1]
        with pytest.raises(ValueError, match="Only 1 anchor was found"):
            use()


@pytest.mark.parametrize("which", [0, 1])
def test_anchors_are_refused_once_the_cells_are_in_another_order(which):
    """Anchors name cells by position: after sorting the metadata in place, two query cells
    in three got another cell's label, without a message."""
    from truecell.anchors import find_integration_anchors, integrate_data
    from truecell.mapping import map_query

    objects = _ref_query()[:2]
    anchors = find_transfer_anchors(*objects)
    pair = find_integration_anchors(list(objects), dims=10)
    before = transfer_data(anchors, refdata="celltype")
    objects[which].meta_data = objects[which].meta_data.iloc[::-1]      # back in its own order
    pd.testing.assert_frame_equal(transfer_data(anchors, refdata="celltype"), before)

    objects[which].meta_data.sort_index(ascending=False, inplace=True)
    role = ("the reference", "the query")[which]
    for call in (lambda: transfer_data(anchors, refdata="celltype"),
                 lambda: map_query(anchors, refdata="celltype")):
        with pytest.raises(ValueError, match=f"The cells of {role} are not .* Find the anchors again"):
            call()
    with pytest.raises(ValueError, match=f"The cells of object {which} are not"):
        integrate_data(pair)
