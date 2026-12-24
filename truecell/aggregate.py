"""Pseudobulk aggregation.

Mirrors Seurat's AggregateExpression(), which sums raw counts within groups of
cells (e.g. per cell type × donor) to produce a pseudobulk matrix — the standard
input for sample-level differential expression (DESeq2 / edgeR-style testing).
"""
from __future__ import annotations

import re
import warnings
from typing import Optional, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._utils import ident_name, name_list
from .markers import _cells_held, _get_expression_layer

# Metadata keys that resolve to the object's active identities rather than a
# meta_data column, matching Seurat's group.by = "ident".
_IDENT_KEYS = ("ident", "idents")


def _levels(values: pd.Series) -> tuple[list[str], pd.Series]:
    """R's ``as.factor`` of a grouping column: its levels and each cell's level.

    A categorical keeps its categories, unused ones included, in their order; a
    number column is sorted as numbers, ``FALSE`` before ``TRUE``; anything else
    as text, by code point, which is R's order in the C locale.
    """
    if isinstance(values.dtype, pd.CategoricalDtype):
        levels = [ident_name(c) for c in values.cat.categories]
    elif pd.api.types.is_bool_dtype(values) or pd.api.types.is_numeric_dtype(values):
        levels = [ident_name(v) for v in sorted(values.unique())]
    else:
        levels = sorted({ident_name(v) for v in values})
    return levels, values.astype(object).map(ident_name)


def _groups(seurat, group_by: list[str]):
    """The groups Seurat 6.0.1's ``PseudobulkExpression`` forms (#212).

    - A cell whose value is missing for any grouping column is left out, with
      Seurat's message.
    - A column with one level is ignored, with Seurat's message; with none left,
      every cell is in one group, ``"all"``.
    - The groups are the combinations of the remaining columns' levels that some
      cell has, the first column varying slowest, each named by its levels joined
      with ``"_"``. A ``"_"`` within a level becomes ``"-"``, and a name that does
      not start with a letter (or a ``.`` and a non-digit) gets a ``"g"`` in front,
      each with Seurat's message.

    Returns each kept cell's group (a Series of positions in the groups, indexed by
    cell), the groups in
    Seurat's order and the grouping columns kept.
    """
    cells = seurat.cell_names()
    meta = seurat.meta_data
    columns = {}
    for col in group_by:
        if col in _IDENT_KEYS and col not in meta.columns:
            idents = seurat.idents
            if not isinstance(idents, pd.Categorical):
                idents = pd.Categorical(np.asarray(idents))
            columns[col] = pd.Series(idents, index=cells)
        elif col in meta.columns:
            columns[col] = meta.loc[cells, col]
        else:
            raise KeyError(
                f"group_by column {col!r} not found in meta_data "
                f"(columns: {list(meta.columns)})."
            )
    missing = np.zeros(len(cells), dtype=bool)
    for values in columns.values():
        missing |= values.isna().to_numpy()
    if missing.any():
        warnings.warn("Removing cells with NA for 1 or more grouping variables",
                      UserWarning, stacklevel=3)
    kept_cells = [c for c, m in zip(cells, missing) if not m]

    levels, text = {}, {}
    for col, values in columns.items():
        levels[col], text[col] = _levels(values[~missing])
    single = [col for col in group_by if len(levels[col]) <= 1]
    if single:
        warnings.warn("The following grouping variables have 1 value and will be ignored: "
                      + ", ".join(single), UserWarning, stacklevel=3)
    kept = [col for col in group_by if col not in single]
    if not kept:
        # Seurat names this group "all" too, though the name is lost on the way out.
        warnings.warn("All grouping variables have 1 value only. Computing across all cells.",
                      UserWarning, stacklevel=3)
        return pd.Series(0, index=kept_cells), ["all"], kept

    codes = np.stack([pd.Categorical(text[col], categories=levels[col]).codes for col in kept],
                     axis=1)
    combos = sorted({tuple(row) for row in codes.tolist()})
    parts = [[levels[col][i] for col, i in zip(kept, combo)] for combo in combos]
    if any("_" in part for combo in parts for part in combo):
        warnings.warn("Names of identity class contain underscores ('_'), replacing with "
                      "dashes ('-')", UserWarning, stacklevel=3)
    names = ["_".join(part.replace("_", "-") for part in combo) for combo in parts]
    valid = re.compile(r"[a-zA-Z]|\.[^0-9]")
    if not all(valid.match(name) for name in names):
        warnings.warn(f"First group.by variable `{kept[0]}` starts with a number, appending "
                      "`g` to ensure valid variable names", UserWarning, stacklevel=3)
        names = [name if valid.match(name) else "g" + name for name in names]
    number = {combo: i for i, combo in enumerate(combos)}
    labels = pd.Series([number[tuple(row)] for row in codes.tolist()], index=kept_cells)
    return labels, names, kept


def _assays(seurat, assays) -> list[str]:
    """Seurat's choice of assays: every assay by default; ones asked for that the
    object lacks are dropped with its warning, and none present is an error."""
    if assays is None:
        return list(seurat.assays)
    asked = [assays] if isinstance(assays, str) else list(assays)
    present = [a for a in asked if a in seurat.assays]
    if not present:
        raise ValueError("None of the requested assays are present in the object")
    if len(present) < len(asked):
        warnings.warn("Requested assays that do not exist in object. Proceeding with "
                      "existing assays only.", UserWarning, stacklevel=3)
    return present


def _seurat_layers(assay_obj, layer: str) -> list[str]:
    """The layers SeuratObject's ``Layers(search = layer)`` finds on a v5 assay:
    the layer itself, else those matching ``^layer``, else ``layer$``, else
    ``layer`` anywhere (each a regular expression, as R's ``grep``)."""
    names = list(assay_obj.layers)
    if layer in names:
        return [layer]
    for pattern in (f"^{layer}", f"{layer}$", layer):
        found = [n for n in names if re.search(pattern, n)]
        if found:
            return found
    return []


def _v3_has_layer(assay_obj, layer: str) -> bool:
    from ._sparse import is_matrix_empty

    attr = {"counts": "counts", "data": "data",
            "scale.data": "scale_data", "scale_data": "scale_data"}.get(layer)
    mat = getattr(assay_obj, attr, None) if attr else None
    return mat is not None and not is_matrix_empty(mat)


def _layer_parts(seurat, name, layer, needed_by, back_transform):
    """The matrices Seurat's ``PseudobulkExpression`` sums for one assay, each as
    (matrix, its features, its cells, whether to ``expm1`` it); an empty list
    when it finds none, and None when it skips the assay.

    On a v5 assay that is every layer ``Layers(search = layer)`` finds, so
    split layers (``counts.x``, ``counts.y``) are each summed over their own
    cells, as Seurat sums them. Seurat back-transforms only a layer named
    ``data``: it averages split ``data`` layers on the log scale, unlike the
    joined layer, and that stops here. A search that finds some other layer
    (``scale.data`` for a missing ``data``) stops too, rather than read it in
    the layer's place.
    """
    from .assay5 import Assay5, missing_layer_message

    assay_obj = seurat.assays[name]
    if not isinstance(assay_obj, Assay5):
        if not _v3_has_layer(assay_obj, layer):
            warnings.warn(f"The {layer} layer for the {name} assay is empty. Skipping assay.",
                          UserWarning, stacklevel=4)
            return None
        data, features, cells = _get_expression_layer(assay_obj, layer, needed_by, name)
        return [(data, list(features), list(cells), back_transform and layer == "data")]

    key = "scale.data" if layer in ("scale_data", "scale.data") else layer
    found = _seurat_layers(assay_obj, key)
    if not found:
        # Seurat finds no layer and returns zeros.
        warnings.warn("No layers found matching search pattern provided",
                      UserWarning, stacklevel=4)
        return []
    if found != [key]:
        split = all(n.startswith(key + ".") for n in found)
        why = None
        if not split:
            why = (f" Seurat's search for {key!r} finds {found} and would read "
                   "them in its place.")
        elif back_transform and key == "data":
            why = (" Seurat's AverageExpression averages split 'data' layers without "
                   "undoing the log1p, so its numbers are not the joined layer's.")
        if why is not None:
            raise ValueError(missing_layer_message(key, list(assay_obj.layers), needed_by, name)
                             + why)
    parts = []
    for n in found:
        parts.append((assay_obj.layers[n],
                      list(assay_obj._layer_features.get(n, assay_obj._all_feature_names)),
                      list(assay_obj._layer_cells.get(n, assay_obj._all_cell_names)),
                      back_transform and n == "data"))
    return parts


def _summed(seurat, name, layer, features, labels, groups, needed_by,
            back_transform=False):
    """One assay's ``layer`` summed within each group, or None when the assay is
    skipped, with Seurat's warning saying why.

    Returns the sums (features x groups), each group's size, and how many features
    there are to sum when every one is asked for. The rows are the
    features asked for that the assay has (in every layer summed): on a v5
    assay in the assay's own order and on a v3 assay in the order asked, as
    Seurat returns them. Cells are found by name, not by position: after
    ``merge`` an assay may hold only some of the object's cells, and a group
    with none of them is left out, as Seurat's ``PseudobulkExpression`` leaves
    it out (#304). A v5 layer may hold fewer cells than its assay; the sizes
    count the group's cells in the assay, not in the layer, as
    ``AverageExpression`` divides by them. ``back_transform`` applies ``expm1``
    to a ``data`` layer first, as ``AverageExpression`` does.
    """
    from .assay5 import Assay5
    from .markers import expm1_keeping_sparsity

    if features is not None:
        features = name_list(features)             # one gene may be given as a string
    assay_obj = seurat.assays[name]
    parts = _layer_parts(seurat, name, layer, needed_by, back_transform)
    if parts is None:
        return None
    v5 = isinstance(assay_obj, Assay5)
    assay_features = list(assay_obj.features()) if v5 else (parts[0][1])
    if features is not None:
        present = set(assay_features)
        bad = [f for f in dict.fromkeys(features) if f not in present]
        if bad:
            warnings.warn(f"The following {len(bad)} features were not found in the {name} "
                          f"assay: {', '.join(map(str, bad))}", UserWarning, stacklevel=3)
    usable = set(assay_features)
    for _, part_features, _, _ in parts:
        usable &= set(part_features)
    if features is None or v5:
        asked = usable if features is None else usable & set(features)
        feature_names = [f for f in assay_features if f in asked]
    else:
        feature_names = [f for f in dict.fromkeys(features) if f in usable]
    if not feature_names:
        warnings.warn(f"None of the features specified were found in the {name} assay.",
                      UserWarning, stacklevel=3)
        return None

    assay_cells = list(assay_obj.cells())
    object_cells = seurat.cell_names()
    if assay_cells != list(object_cells) or any(p[2] != assay_cells for p in parts):
        _cells_held(seurat, name)
        known = set(object_cells)
        foreign = [c for c in assay_cells if c not in known]
        if foreign:
            raise ValueError(
                f"Assay {name!r} holds {len(foreign)} cells the object does not "
                f"have, e.g. {foreign[:3]}."
            )
        in_assay = set(assay_cells)
        for _, _, part_cells, _ in parts:
            foreign = [c for c in part_cells if c not in in_assay]
            if foreign:
                raise ValueError(
                    f"Layer {layer!r} of assay {name!r} holds {len(foreign)} cells the "
                    f"assay does not have, e.g. {foreign[:3]}."
                )
    # The assay's cells that are in a group (a cell with a missing group_by
    # value is in none), and the groups they make, in Seurat's order.
    group_of = labels.to_dict()
    assay_labels = [group_of[c] for c in assay_cells if c in group_of]
    held = sorted(set(assay_labels))
    groups = [groups[g] for g in held]
    group_index = {g: j for j, g in enumerate(held)}
    sizes = np.bincount([group_index[g] for g in assay_labels], minlength=len(groups))

    summed = np.zeros((len(feature_names), len(groups)))
    for data, part_features, part_cells, expm1 in parts:
        row = {f: i for i, f in enumerate(part_features)}
        data = data[[row[f] for f in feature_names], :]
        if expm1:
            data = expm1_keeping_sparsity(data)
        # One-hot layer cells x groups indicator; data (features x cells) @
        # indicator sums each group's columns in a single sparse matmul.
        rows_, cols_ = [], []
        for i, cell in enumerate(part_cells):
            g = group_of.get(cell)
            if g is not None:
                rows_.append(i)
                cols_.append(group_index[g])
        indicator = sp.csr_matrix((np.ones(len(rows_)), (rows_, cols_)),
                                  shape=(len(part_cells), len(groups)))
        part = data @ indicator
        summed += part.toarray() if sp.issparse(part) else np.asarray(part)
    return (pd.DataFrame(summed, index=feature_names, columns=groups),
            sizes.astype(float), len(usable))


def aggregate_expression(
    seurat,
    group_by: Union[str, list[str]] = "ident",
    assays: Optional[Union[str, list[str]]] = None,
    features: str | list[str] | None = None,
    layer: str = "counts",
    return_object: bool = False,
    normalization_method: str = "LogNormalize",
    scale_factor: float = 10000.0,
    totals_from_all_features: bool = False,
):
    """Sum counts within cell groups to form a pseudobulk profile.

    Mirrors R's ``AggregateExpression(obj, group.by = c("celltype", "donor"))``.

    Parameters
    ----------
    group_by      : metadata column(s) defining the groups. Multiple columns are
                    combined into a single label joined by ``"_"`` (as Seurat
                    does). ``"ident"`` uses the object's active identities.
    assays        : assay name(s) to aggregate. Default every assay, as in
                    Seurat; one the object lacks is dropped with a warning.
    features      : restrict to these features (default: all). An assay is
                    warned about the ones it lacks, and skipped with a warning
                    if it has none of them. They come back in a v5 assay's own
                    order and, from a v3 assay, in the order asked, as in
                    Seurat.
    layer         : layer to aggregate (default ``"counts"`` — pseudobulk is
                    defined on raw counts). Seurat's ``AggregateExpression`` has
                    no such argument and always sums ``counts``; this is a
                    superset with a matching default. On a v5 assay split
                    layers (``counts.x``, ``counts.y``) are summed together, as
                    Seurat sums them. A v5 assay without the layer sums to
                    zeros and a v3 assay with it empty is skipped, each with
                    Seurat's warning.
    return_object : if True, return a new :class:`Truecell` object with one "cell"
                    per group; if False (default), return a ``pd.DataFrame``
                    (features × groups), or a ``dict`` of them when several
                    assays are requested.
    normalization_method : how to fill the returned object's ``data`` layer when
                    ``return_object=True``. ``"LogNormalize"`` (Seurat's default)
                    or ``None`` to leave ``data`` as the raw sums. (Seurat
                    6.0.1 log-normalizes when given ``NULL`` too.)
    scale_factor  : the scale factor for that normalization (Seurat: 10000).
    totals_from_all_features : which total a group's sums are divided by when ``features``
                    and ``return_object=True`` are used together. False (the default), the
                    total of the ``features`` asked for, as in Seurat: a gene's ``data``
                    value then depends on which other genes are in the list, and a short
                    list can hide a difference between the groups (one gene alone has the
                    same value in each that has counts of it), so a warning is given. True, the total of
                    every feature: a gene's ``data`` value is the one it has without
                    ``features``. ``counts``, ``nCount_`` and ``nFeature_`` are those of
                    the features asked for either way. Not in Seurat.

    Notes
    -----
    Groups are formed as Seurat 6.0.1 forms them (#212):

    - a cell with a missing value in any ``group_by`` column is left out, with
      a warning;
    - a column with one value is ignored, with a warning; with none left,
      every cell is in one group, ``"all"``;
    - the groups follow the columns' levels: a categorical's categories in
      order, numbers as numbers, other text sorted by code point (R's order in
      the C locale), the first column varying slowest;
    - a name joins the levels with ``"_"``. An ``"_"`` inside a level becomes
      ``"-"``, and a name that does not start with a letter gets a ``"g"`` in
      front, so clusters ``0``, ``1``, ... come back as ``g0``, ``g1``, ...,
      each with Seurat's message.

    The object ``return_object=True`` gives is named and labelled as Seurat's:
    its cells are the group names, which are also its identities; a
    ``group_by`` column other than the identities holds the name's field for
    it (``g0``, not ``0``); and ``orig.ident`` holds the identity field, or
    the name when ``group_by`` has no identities.

    ``return_object=True`` **normalizes**, which is easy to miss and was wrong
    here until it was checked against R: Seurat's ``return.seurat = TRUE`` runs
    ``NormalizeData`` over the pseudobulk, so ``data`` holds
    ``log1p(sums / colSums × 10000)`` and not the sums (with ``features``, see
    ``totals_from_all_features`` for whose ``colSums``). Leaving the sums in
    ``data`` — which is what this did — hands every downstream function that
    reads that layer un-normalized library-size-confounded values.

    This is the one place ``AggregateExpression`` and ``AverageExpression``
    diverge on their object output: :func:`average_expression` writes plain
    ``log1p`` of the averages, with no library-size step. Verified against
    Seurat 5.5.1 for both.

    Returns
    -------
    ``pd.DataFrame`` | ``dict[str, pd.DataFrame]`` | ``Truecell``
        A single DataFrame when one assay is aggregated, a dict keyed by assay
        name when several are (the default on an object with several assays),
        or a Truecell object when ``return_object=True``.
    """
    group_cols = [group_by] if isinstance(group_by, str) else list(group_by)
    assay_names = _assays(seurat, assays)
    labels, groups, group_cols = _groups(seurat, group_cols)

    agg_frames: dict[str, pd.DataFrame] = {}
    # What to normalize in place of the sums asked for, where the two are not the same.
    all_sums: dict[str, pd.DataFrame] = {}
    by_total = normalization_method in ("LogNormalize", "RC")
    for name in assay_names:
        result = _summed(seurat, name, layer, features, labels, groups,
                         "aggregate_expression")
        if result is None:
            continue
        agg_frames[name] = result[0]
        n_asked, n_features = len(result[0]), result[2]
        if not (return_object and by_total and n_asked < n_features):
            continue
        if totals_from_all_features:
            with warnings.catch_warnings():             # given above, for the same layers
                warnings.simplefilter("ignore", UserWarning)
                every = _summed(seurat, name, layer, None, labels, groups,
                                "aggregate_expression")
            if every is not None:
                all_sums[name] = every[0]
        else:
            warnings.warn(
                f"The 'data' layer of {name} is normalized by the total of the features asked "
                f"for ({n_asked} of {n_features}), as in Seurat. A value then depends on the "
                "rest of the list, and a short list can hide a difference between the groups. "
                "totals_from_all_features=True divides by the total of every feature.",
                UserWarning, stacklevel=2)
    if not agg_frames:
        raise ValueError(f"No assay had the {layer!r} layer and the features asked for.")
    assay_names = list(agg_frames)

    if return_object:
        obj = _to_truecell(seurat, agg_frames, groups, group_cols, "Aggregate")
        from .preprocessing import _normalized, _set_layer, normalize_data
        for name in assay_names:
            if normalization_method is None:
                _set_layer(obj.assays[name], "data", obj.assays[name].layer_data("counts").copy())
            else:
                normalize_data(obj, assay=name,
                               normalization_method=normalization_method,
                               scale_factor=scale_factor)
            if name in all_sums:
                data = _normalized(sp.csc_matrix(all_sums[name].to_numpy()),
                                   normalization_method, scale_factor, margin=1)
                rows = all_sums[name].index.get_indexer(agg_frames[name].index)
                _set_layer(obj.assays[name], "data", data[rows], like="counts")
        return obj

    if len(assay_names) == 1:
        return agg_frames[assay_names[0]]
    return agg_frames


def average_expression(
    seurat,
    group_by: Union[str, list[str]] = "ident",
    assays: Optional[Union[str, list[str]]] = None,
    features: str | list[str] | None = None,
    layer: str = "data",
    return_object: bool = False,
):
    """Mean expression within cell groups.

    Mirrors R's ``AverageExpression(obj, group.by = "celltype")``, which is a
    different function from :func:`aggregate_expression` and not a rescaling of
    it. Two things differ, and both matter.

    **It averages rather than sums**, and **on the ``data`` layer it averages the
    back-transformed values**: ``mean(expm1(x))``, not ``mean(x)`` and not
    ``expm1(mean(x))``. The ``data`` layer holds log1p-normalized expression, so
    a mean taken on it is a geometric-ish mean of nothing in particular; Seurat
    undoes the log first, averages on the linear scale, and returns that. The
    difference is not cosmetic — on a small Poisson object the first gene reads
    **332.84** under ``AverageExpression`` against a count mean of **3.17**.

    The back-transform applies to the ``data`` layer **only**. ``counts`` and
    ``scale.data`` are not log-normalized, so those are averaged as they stand.
    Verified against Seurat 5.5.1 for all three layers.

    Parameters
    ----------
    group_by      : metadata column(s) defining the groups; ``"ident"`` uses the
                    object's active identities. Several are joined by ``"_"``;
                    the groups are formed and named as in
                    :func:`aggregate_expression`.
    assays        : assay name(s) to average. Default every assay, as in Seurat.
    features      : restrict to these features (default: all), as in
                    :func:`aggregate_expression`.
    layer         : layer to average (default ``"data"``, as Seurat's is). A v5
                    assay without the layer averages to zeros and a v3 assay
                    with it empty is skipped, each with Seurat's warning; the
                    layer was read from another one, so ``expm1`` could be
                    applied to counts. Split ``counts`` layers are averaged
                    together; split ``data`` layers stop with an error (join
                    them first), as Seurat averages them without undoing the
                    ``log1p``.
    return_object : if True, return a :class:`Truecell` with one "cell" per group.
                    Seurat puts the averaged matrix in that object's ``counts``
                    layer and ``log1p`` of it in ``data``; this does the same.
                    The cells are named after the groups, as in Seurat. (On an
                    object with no ``data`` layer Seurat names them ``Cell_1``,
                    ``Cell_2``, ... and loses the groups; truecell keeps them.)

    Returns
    -------
    ``pd.DataFrame`` | ``dict[str, pd.DataFrame]`` | ``Truecell``

    See Also
    --------
    aggregate_expression : sums raw counts, which is what pseudobulk DE wants.
    """
    group_cols = [group_by] if isinstance(group_by, str) else list(group_by)
    assay_names = _assays(seurat, assays)
    labels, groups, group_cols = _groups(seurat, group_cols)

    avg_frames: dict[str, pd.DataFrame] = {}
    for name in assay_names:
        result = _summed(seurat, name, layer, features, labels, groups,
                         "average_expression", back_transform=True)
        if result is not None:
            # Divide by the group's own size, not by the mean size: the groups
            # are rarely balanced and Seurat averages within each. The size
            # counts the group's cells in the assay, even those a v5 layer
            # lacks, as Seurat's.
            frame, sizes, _ = result
            avg_frames[name] = frame / sizes
    if not avg_frames:
        raise ValueError(f"No assay had the {layer!r} layer and the features asked for.")
    assay_names = list(avg_frames)

    if return_object:
        obj = _to_truecell(seurat, avg_frames, groups, group_cols, "Average")
        # Seurat leaves the averaged values in `counts` and writes log1p of them
        # to `data`, rather than running NormalizeData over a matrix that is
        # already a per-group average.
        from .preprocessing import _set_layer
        for name in assay_names:
            _set_layer(obj.assays[name], "data",
                       np.log1p(avg_frames[name].to_numpy()))
        return obj

    if len(assay_names) == 1:
        return avg_frames[assay_names[0]]
    return avg_frames


def _to_truecell(seurat, agg_frames, groups, group_cols, project):
    """Assemble aggregated frames into a Truecell object (one 'cell' per group).

    Identities, metadata, ``orig.ident`` and the project are set as Seurat's
    ``PseudobulkExpression`` sets them: the identities are the group names, in
    the groups' order; each ``group_by`` column other than the identities is
    the group name's field for it (split at ``"_"``, so it keeps the ``"g"``
    and the ``"-"`` the name was given); ``orig.ident`` is the identity field
    when ``group_by`` includes the identities and the group name otherwise; and
    the project is ``"Aggregate"`` or ``"Average"``. Left to
    ``create_truecell_object`` they would be read from the names' first ``_``
    field.

    An assay that only some cells have has only the groups of its cells (#304),
    and is kept over those groups, as Seurat keeps it. The object's groups are
    every group, so it is built from an assay that has them all: the active
    assay if it does, else the first that does. The active assay stays active,
    as Seurat keeps the object's ``DefaultAssay``.
    """
    from .truecell import create_truecell_object

    repeated = sorted({g for g in groups if groups.count(g) > 1})
    if repeated:
        raise ValueError(
            f"More than one group is named {', '.join(map(repr, repeated))}, once '_' in a level "
            "is written '-' and the levels are joined, and an object's cells need names of their "
            "own. Rename the levels, or leave return_object=False."
        )
    held = set().union(*(frame.columns for frame in agg_frames.values()))
    groups = [g for g in groups if g in held]
    fields = pd.DataFrame([g.split("_") for g in groups], index=groups,
                          columns=group_cols) if group_cols else pd.DataFrame(index=groups)
    is_ident = [c in _IDENT_KEYS and c not in seurat.meta_data.columns for c in group_cols]
    group_meta = fields.loc[:, [c for c, i in zip(group_cols, is_ident) if not i]]

    whole = [name for name, frame in agg_frames.items() if list(frame.columns) == groups]
    if not whole:
        raise ValueError(
            "No assay aggregated has every group, so none can be the object's: "
            + "; ".join(f"{name!r} has {list(frame.columns)}"
                        for name, frame in agg_frames.items())
            + ". Aggregate the assays one at a time."
        )
    primary = seurat.active_assay if seurat.active_assay in whole else whole[0]
    base = agg_frames[primary]
    obj = create_truecell_object(
        counts=sp.csc_matrix(base.to_numpy()),
        assay=primary,
        feature_names=list(base.index),
        cell_names=groups,
        meta_data=group_meta,
        project=project,
    )
    obj.idents = pd.Categorical(groups, categories=groups)
    ident_cols = [c for c, i in zip(group_cols, is_ident) if i]
    origin = fields[ident_cols[0]] if ident_cols else pd.Series(groups, index=groups)
    obj.meta_data["orig.ident"] = origin.astype(str).to_numpy().astype(object)
    # Attach any additional aggregated assays as extra Assay5 layers-of-record.
    for name, frame in agg_frames.items():
        if name == primary:
            continue
        from .assay5 import create_assay5_object

        obj.assays[name] = create_assay5_object(
            counts=sp.csc_matrix(frame.to_numpy()),
            feature_names=list(frame.index),
            cell_names=list(frame.columns),
        )
    if seurat.active_assay in agg_frames:
        obj.active_assay = seurat.active_assay
    return obj
