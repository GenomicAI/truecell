"""Residuals and variable genes from the models an SCTransform assay holds.

Seurat's ``FetchResiduals``, ``GetResidual`` and ``SelectSCTIntegrationFeatures``. Each works
model by model, on an assay with one (:func:`~truecell.sctransform`) or several (split
counts, or a merge).
"""
from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._layers import in_order
from ._sparse import as_dense
from ._utils import name_list
from .assay5 import DROPPED_SCT_MODELS, Assay5, _is_sct_assay, read_joined
from .preprocessing import _consensus_features
from .sctransform import _model_residuals, _raw_for_residuals

_PARAMETERS = ["theta", "(Intercept)", "log_umi"]


def _named(names: Sequence[str], show: int = 10) -> str:
    return ", ".join(map(str, names[:show])) + (
        f" and {len(names) - show} more" if len(names) > show else "")


def _warn(message: str) -> None:
    warnings.warn(message, UserWarning,
                  skip_file_prefixes=(os.path.join(os.path.dirname(__file__), ""),))


def _sct_assay(obj, assay: str | None) -> tuple[str, Any, dict[str, dict]]:
    """The assay's name, the assay and its models; an error if it has none."""
    name = obj.active_assay if assay is None else assay
    if name not in obj.assays:
        raise KeyError(f"The object has no assay {name!r}; it has {', '.join(obj.assays)}.")
    found = obj.assays[name]
    if not isinstance(found, Assay5) or not _is_sct_assay(found):
        raise ValueError(f"Assay {name!r} was not made by sctransform().")
    lost = found.misc.get(DROPPED_SCT_MODELS)
    if lost:
        raise ValueError(f"Assay {name!r} lost SCTransform model(s) when it was read from a "
                         f"file: {_named(list(lost))}. Run sctransform() again.")
    return name, found, found.misc["SCTModel.list"]


def _residuals(obj, features, assay, umi_assay, clip_range, reference_model,
               replace_value: bool, na_rm: bool) -> tuple[Any, list[str], np.ndarray, list[str]]:
    """The assay, the genes, their residuals (genes × the assay's cells), and the genes
    asked for that some model has and that were left out."""
    name, sct, models = _sct_assay(obj, assay)
    asked = list(dict.fromkeys(name_list(features)))
    tables = {m: entry["feature_attributes"] for m, entry in models.items()}
    anywhere = {g for table in tables.values() for g in table.index}
    unknown = [g for g in asked if g not in anywhere]
    if unknown:
        _warn(f"No model of assay {name!r} has {len(unknown)} of the features asked for: "
              f"{_named(unknown)}.")
        asked = [g for g in asked if g in anywhere]
    wanted = asked
    if na_rm:
        wanted = [g for g in asked if all(g in table.index for table in tables.values())]

    cells = sct.cells()
    out = np.full((len(wanted), len(cells)), np.nan)
    row = {g: i for i, g in enumerate(wanted)}
    column = {c: j for j, c in enumerate(cells)}
    own_cells = [[c for c in entry["cell_attributes"].index if c in column]
                 for entry in models.values()]

    if "scale.data" in sct.layers and not replace_value and reference_model is None:
        kept = [g for g in sct.features("scale.data") if g in row]
        if kept:
            block, rows, columns = read_joined(sct, "scale.data", "fetch_residuals", name,
                                               features=kept)
            out[np.ix_([row[g] for g in rows], [column[c] for c in columns])] = as_dense(block)

    # What each model still has to compute: Seurat takes a stored gene model by model.
    todo = []
    for own, table in zip(own_cells, tables.values()):
        at = [column[c] for c in own]
        usable = table.index[table[_PARAMETERS].notna().all(axis=1)]
        if reference_model is not None:
            usable = usable.intersection(reference_model["feature_attributes"].index)
        lacking = np.isnan(out[:, at]).any(axis=1)
        have = set(usable)
        todo.append([g for g in wanted if lacking[row[g]] and g in have])
    needed = list(dict.fromkeys(g for genes in todo for g in genes))
    if needed:
        found = _raw_for_residuals(obj, sct, umi_assay)
        if found is None:
            raise ValueError(
                f"The residuals of {_named(needed)} are not in {name!r}'s scale.data and cannot "
                "be computed: that takes the raw counts of every cell, in the assay the models "
                "were fitted on (umi_assay= names another), and models that hold their clip "
                "range and variance floor, as sctransform() makes them.")
        raw, raw_name, _ = found
        counts, held, raw_cells = read_joined(raw, "counts", "fetch_residuals", raw_name,
                                              features=needed)
        counts = sp.csr_matrix(counts)
        at_row = {g: i for i, g in enumerate(held)}
        at_column = {c: j for j, c in enumerate(raw_cells)}
        for entry, own, genes in zip(models.values(), own_cells, todo):
            genes = [g for g in genes if g in at_row]
            if not genes or not own:
                continue
            by = entry if reference_model is None else reference_model
            table = by["feature_attributes"].loc[genes]
            mine = counts[[at_row[g] for g in genes]][:, [at_column[c] for c in own]]
            values = _model_residuals(
                mine, table, entry["cell_attributes"].loc[own, "log_umi"].to_numpy(dtype=float),
                by["min_variance"], by["clip_range"] if clip_range is None else
                (min(clip_range), max(clip_range)),
                center=True if reference_model is None
                else table["residual_mean"].to_numpy(dtype=float))
            out[np.ix_([row[g] for g in genes], [column[c] for c in own])] = values

    if na_rm:
        whole = ~np.isnan(out).any(axis=1)
        out, wanted = out[whole], [g for g, ok in zip(wanted, whole) if ok]
    kept_genes = set(wanted)
    return sct, wanted, out, [g for g in asked if g not in kept_genes]


def fetch_residuals(
    obj,
    features: str | list[str],
    assay: str | None = None,
    umi_assay: str | None = None,
    clip_range: tuple[float, float] | None = None,
    reference_model: dict | None = None,
    replace_value: bool = False,
    na_rm: bool = True,
) -> pd.DataFrame:
    """Pearson residuals of any gene an SCTransform assay has a model of.

    Mirrors ``FetchResiduals(object, features)``. ``scale.data`` holds the variable genes
    only; another gene's residuals are computed from the raw counts with the stored models,
    each for its own cells, clipped and then centred as :func:`~truecell.sctransform` does.
    The object is not changed. :func:`get_residual` stores them.

    Parameters
    ----------
    features        : the genes.
    assay           : the SCTransform assay (default: the active one).
    umi_assay       : the assay with the raw counts. Default: the one the models were fitted
                      on. (Seurat's default is ``"RNA"``.)
    clip_range      : lowest and highest residual before centring. Default: each model's.
                      It reaches only the genes computed here, so add ``replace_value=True``
                      for the genes ``scale.data`` holds.
    reference_model : a model to use in place of the assay's own, an entry of
                      ``assay.misc["SCTModel.list"]``. Its coefficients, clip and variance
                      floor are used, and the residuals are centred on its ``residual_mean``.
    replace_value   : compute the genes ``scale.data`` already holds too.
    na_rm           : leave out a gene that some of the models lack (default). ``False``
                      keeps it, with ``NaN`` in the cells of those models.

    Returns
    -------
    DataFrame, genes × cells, the genes in the order asked for.

    Warns
    -----
    When no model has a gene, and when a gene is left out because a model lacks it.

    Notes
    -----
    Residuals from ``sctransform(vars_to_regress=...)`` were regressed after they were
    computed. The ones computed here are not, as in Seurat.

    Where no gene can be given, Seurat returns the whole ``scale.data``. This raises.
    """
    sct, genes, values, left_out = _residuals(obj, features, assay, umi_assay, clip_range,
                                              reference_model, replace_value, na_rm)
    if not genes:
        raise ValueError("None of the features has residuals in every cell"
                         + (f": {_named(left_out)}. na_rm=False gives the cells that do."
                            if left_out else "."))
    if left_out:
        _warn(f"Left out {len(left_out)} feature(s) that a model lacks: {_named(left_out)}.")
    return pd.DataFrame(values, index=genes, columns=sct.cells())


def get_residual(
    obj,
    features: str | list[str],
    assay: str | None = None,
    umi_assay: str | None = None,
    clip_range: tuple[float, float] | None = None,
    replace_value: bool = False,
    na_rm: bool = True,
):
    """Add the residuals of more genes to an SCTransform assay's ``scale.data``.

    Mirrors ``GetResidual(object, features)``. Use it before a function that reads
    ``scale.data``, such as :func:`~truecell.do_heatmap` or :func:`~truecell.run_pca`, for
    genes that are not variable ones. The genes there already stay, and all of them are in
    the assay's gene order. The arguments are those of :func:`fetch_residuals`.

    With ``na_rm=True`` a gene without residuals in every cell is not in the result, one
    ``scale.data`` held before included. With ``na_rm=False`` it is, with ``NaN``.

    Returns
    -------
    ``obj``, its assay changed in place.
    """
    sct, genes, values, left_out = _residuals(obj, features, assay, umi_assay, clip_range,
                                              None, replace_value, na_rm)
    if left_out:
        _warn(f"Residuals not computed for {len(left_out)} of the features asked for: "
              f"{_named(left_out)}.")
    if not genes:
        return obj
    cells = sct.cells()
    order, blocks = list(genes), [sp.csr_matrix(values)]
    if "scale.data" in sct.layers:
        new = set(genes)
        old = [g for g in sct.features("scale.data") if g not in new]
        if old:
            block, rows, columns = read_joined(sct, "scale.data", "get_residual", assay,
                                               features=old)
            if len(columns) < len(cells):
                full = np.full((len(rows), len(cells)), np.nan)
                at = {c: j for j, c in enumerate(cells)}
                full[:, [at[c] for c in columns]] = as_dense(block)
                stored: Any = sp.csr_matrix(full)
            else:
                stored = sp.csr_matrix(in_order(block, (rows, columns), cells=cells))
            if na_rm:
                whole = ~np.isnan(np.asarray(stored.sum(axis=1)).ravel())
                stored, rows = stored[whole], [g for g, ok in zip(rows, whole) if ok]
            order, blocks = order + list(rows), [*blocks, stored]
    place = {g: i for i, g in enumerate(order)}
    final = [g for g in sct.features() if g in place]
    merged = sp.vstack(blocks, format="csr")[[place[g] for g in final]]
    sct.set_layer_data("scale.data", merged.tocsc(), feature_names=final, cell_names=cells)
    sct._scaled_features = final
    return obj


def select_sct_integration_features(obj, nfeatures: int = 3000,
                                    assay: str | None = None) -> list[str]:
    """Variable genes shared by the models of one SCTransform assay.

    Mirrors ``SelectSCTIntegrationFeatures(object)``. Each model's ``nfeatures`` genes with
    the highest residual variance are pooled, a gene that some model lacks is dropped, and
    the ones most models chose are kept, ordered by their median rank. Ties go by name, in
    code point order. :func:`~truecell.select_integration_features` does this for a list of
    objects.

    A merged SCTransform assay has no variable genes, as in Seurat, so this is the step
    before its PCA::

        merged = a.merge(b)                       # each through sctransform()
        genes = truecell.select_sct_integration_features(merged)
        merged.assays["SCT"].variable_features = genes
        truecell.run_pca(merged)

    Parameters
    ----------
    nfeatures : how many genes to return.
    assay     : the SCTransform assay (default: the active one).
    """
    if isinstance(nfeatures, bool) or int(nfeatures) != nfeatures or nfeatures < 1:
        raise ValueError(f"nfeatures must be a whole number, 1 or more; got {nfeatures!r}")
    name, sct, models = _sct_assay(obj, assay)
    lists, present = [], []
    for model, entry in models.items():
        table = entry["feature_attributes"]
        if "residual_variance" in table:
            variance = table["residual_variance"]
        elif len(models) == 1 and "residual_variance" in sct.meta_data:
            variance = sct.meta_data["residual_variance"].reindex(table.index)
        else:
            raise ValueError(
                f"{model!r} of assay {name!r} does not hold its genes' residual variance: it "
                "was fitted by truecell 3.0 or older. Run sctransform() again on each sample.")
        order = np.argsort(-variance.to_numpy(dtype=float), kind="stable")[:int(nfeatures)]
        lists.append([table.index[i] for i in order])
        present.append(set(table.index))
    return _consensus_features(lists, present, int(nfeatures))
