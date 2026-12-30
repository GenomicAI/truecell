"""Leverage-score sketching — Seurat's ``SketchData`` / ``ProjectData``.

A million-cell atlas is mostly redundant: thousands of near-identical cells sit
on top of each other in the common states, while the rare states — the ones you
usually care about — are a handful of points each. Clustering, UMAP and marker
tests on the whole thing are slow *and* dominated by the redundant majority.
Sketching fixes both: pick a small, information-dense subset ("the sketch"),
do the expensive analysis on that, then :func:`project_data` the answers back
onto every cell.

The subset is not a uniform random sample — that would just reproduce the
majority. Cells are drawn with probability proportional to their **statistical
leverage**. Leverage measures how much a cell influences the geometry of the
data: a cell in a dense, redundant cloud has low leverage (drop it and the
subspace is unchanged), while a cell in a sparse, distinctive corner has high
leverage (it is the only evidence that corner exists). Sampling by leverage
therefore keeps the rare states that uniform sampling throws away.

**Computing leverage without an SVD of the whole matrix.** The exact leverage of
row *i* of an *n × d* matrix ``A`` is ``ℓ_i = ‖U_i‖²``, where ``U`` are the left
singular vectors — an *O(n d²)* SVD, the very cost we are trying to avoid. The
classical fix (Drineas et al. 2012) is a **subspace embedding**: hit the *n* rows
with a sparse random ``CountSketch`` ``S`` (one signed entry per column, so ``SA``
costs a single pass over the non-zeros) to get a small ``nsketch × d`` matrix with
the same Gram matrix up to distortion, whiten ``A`` against *its* triangular
factor, and read the row norms off a further random projection.

Seurat picks between two regimes, and :func:`leverage_score` mirrors both:

* **Few cells** (``ncells < nsketch * 1.5``) — no sketch is worth taking, so the
  scores come from a **rank-50 truncated SVD** of the *(features × cells)* matrix:
  ``ℓ = rowSums(V²)`` over the leading 50 right singular vectors. The scores then
  sum to 50, not to the rank.
* **Many cells** — ``CountSketch`` → ``QR`` → back-substitution → a
  Johnson–Lindenstrauss projection (``JLEmbed``), with ``ℓ_i = ‖Z_i‖²``.

**The truncation is the whole point, and getting it wrong is silent.** Leverage
scores sum to whatever rank you whiten against. Whiten against the *full* rank of
a typical single-cell matrix — 2000 variable features over a few thousand cells —
and every score is crushed towards ``d/n`` with a ceiling of 1: on PBMC 3k that is
a mean of 0.74 spanning only 0.54–0.99. Sampling weights that flat are
indistinguishable from uniform, which defeats the entire method, and nothing about
the output *looks* broken. truecell did exactly this until the sketching tutorial
compared it with R (see ``sketch_vignette.md``); truncating to 50 restores R's
spread (max/median 6.5 rather than 1.3).

:func:`leverage_score` is that computation on its own; :func:`sketch_data` draws
the weighted subset and returns it as a standalone object; :func:`project_data`
is the inverse map — it scales every full-dataset cell with the *sketch's* means
and SDs and pushes it through the sketch's PCA loadings, finds each cell's
nearest sketch cells there, and from them carries the sketch's labels out to
every cell by the weighted k-nearest-neighbour vote Seurat uses and places the
cell in the sketch's UMAP. Not through integration anchors: anchor finding
against the full dataset costs precisely what sketching is for.
"""
from __future__ import annotations

import copy
import warnings
from collections.abc import Hashable, Mapping, Sequence
from typing import Optional, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._keys import key_from_name
from ._layers import in_order, layer_names
from ._r_random import RRandom
from ._utils import ident_name, ident_names
from .assay5 import split_parts
from .dimreduc import DimReduc, store_reduction
from .lazy import LazyMatrix
from .mixins.key_mixin import update_key
from .reduction import _default_features, _get_scaled_data, _layer_feature_names


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------


def leverage_score(
    obj,
    nsketch: int = 5000,
    ndims: Optional[int] = None,
    features: str | list[str] | None = None,
    assay: Optional[str] = None,
    layer: str = "data",
    var_name: Optional[str] = "leverage.score",
    eps: float = 0.5,
    seed: int = 123,
) -> np.ndarray:
    """Per-cell statistical leverage (Seurat's ``LeverageScore``).

    A cell's leverage is how much it influences the column space of the data — low
    in a dense, redundant cloud, high in a sparse, distinctive corner — so sampling
    proportional to it keeps the rare states a uniform draw would lose.

    Which of the two regimes runs is decided exactly as Seurat decides it. With
    fewer than ``nsketch * 1.5`` cells the scores come from a rank-``50`` truncated
    SVD and sum to 50, or to the data's rank when that is lower; above that a
    ``CountSketch`` embedding, a ``QR`` and a Johnson–Lindenstrauss projection stand
    in for the SVD, and the scores are on the projection's scale. Compare scores
    *within* one call, never across the two regimes.

    Parameters
    ----------
    obj      : a :class:`~truecell.Truecell` object (normalized).
    nsketch  : rows of the random sketch, and the threshold that picks the regime.
    ndims    : dimension the JL projection targets before ``eps`` shrinks it
               (default: the cell count, as in Seurat). Sketched regime only.
    features : features to score on (default: the assay's variable features).
    assay    : assay to use (default: active assay).
    layer    : layer to draw the data from. Defaults to ``"data"`` — the
               log-normalized values, which is what Seurat scores — *not*
               ``"scale.data"``. When it is split (``data.x``, ``data.y``), each part is
               scored by itself, on the variable features
               :func:`~truecell.find_variable_features` found in that part, as in Seurat.
               Variable features you set yourself are used for every part, where Seurat
               goes on using those it had found.
    var_name : if given, the scores are also written to ``obj.meta_data[var_name]``.
    eps      : Johnson–Lindenstrauss distortion, ``0 < eps <= 1`` (Seurat's 0.5).
               Smaller keeps more projected dimensions. Sketched regime only.
    seed     : random seed for the sketch and the projection.

    Returns
    -------
    numpy.ndarray
        One leverage score per cell, in ``obj.cell_names()`` order; NaN for a cell the
        assay lacks, as after a ``merge``.
    """
    assay_name = assay or obj.active_assay
    assay_obj = obj.assays[assay_name]
    everyone, held = obj.cell_names(), set(assay_obj.cells())
    parts = split_parts(assay_obj, layer)
    scores = np.full(len(everyone), np.nan)
    for part in parts or [layer]:
        own = set(assay_obj.cells(part)) if parts else held
        at = [i for i, c in enumerate(everyone) if c in own]
        if parts and features is None:
            feats = assay_obj.variable_in_part(part) or assay_obj.features(part)
        else:
            feats = _default_features(assay_obj, features)
        # (n_features × n_cells), left sparse when it already is: sketching exists to
        # keep large data cheap, and densifying here would give that away up front.
        A = in_order(_leverage_matrix(assay_obj, feats, part, assay_name),
                     layer_names(assay_obj, part), cells=[everyone[i] for i in at],
                     what=f"Layer {part!r} of assay {assay_name!r}")
        # The width of the projection follows the cells of the assay, not of the layer.
        scores[at] = _leverage(A, nsketch, ndims or len(held), eps, seed,
                               f"layer {part!r} of assay {assay_name!r}")
    if var_name is not None:
        obj.meta_data[var_name] = scores
    return scores


def _leverage(A, nsketch: int, ndims: int, eps: float, seed: int, where: str) -> np.ndarray:
    """The leverage of the columns of ``A`` (features × cells), in Seurat's regime."""
    n_cells = A.shape[1]
    # Seurat stops in both cases too, in its SVD or its projection.
    if not (A.count_nonzero() if sp.issparse(A) else np.count_nonzero(A)):
        raise ValueError(
            f"leverage_score has nothing to score: the {A.shape[0]} feature(s) are 0 in every "
            f"cell in {where}. Pass other features=.")
    if n_cells < nsketch * 1.5:
        if min(A.shape) < 2:
            raise ValueError(
                f"Cannot compute leverage scores from {A.shape[0]} feature(s) and {n_cells} "
                f"cell(s): at least two of each are needed, in {where}.")
        return _leverage_exact(A)
    try:
        return _leverage_sketched(A, nsketch, ndims, eps, seed)
    except np.linalg.LinAlgError:
        # Seurat's second try: without the genes that do not vary.
        varies = np.flatnonzero(_row_ranges(A) > 0)
        if len(varies) == A.shape[0]:
            raise
        warnings.warn(
            f"leverage_score: {A.shape[0] - len(varies)} of the {A.shape[0]} genes do "
            "not vary among the cells and are left out.",
            stacklevel=3,
        )
        return _leverage_sketched(A[varies, :], nsketch, ndims, eps, seed)


def _cells_per_part(ncells, parts: list[str], layer: str) -> list[int]:
    """How many cells to draw from each of ``parts``: one number for all, a list in their
    order, or a dict by name (``"data.x"``, or ``"x"`` alone)."""
    if isinstance(ncells, Mapping):
        named = {name: key for key in parts for name in (key.removeprefix(f"{layer}."), key)}
        given = {ident_name(name): number for name, number in ncells.items()}
        unknown = [name for name in given if name not in named]
        by_part = {named[name]: number for name, number in given.items() if name in named}
        missing = [part for part in parts if part not in by_part]
        if unknown or missing or len(by_part) < len(given):
            raise ValueError(
                f"ncells must have one number for each of {parts}, and it names {list(given)}.")
        numbers = [by_part[part] for part in parts]
    elif np.ndim(ncells):
        numbers = list(ncells)
        if len(numbers) != len(parts):
            raise ValueError(f"ncells has {len(numbers)} numbers, and there are {len(parts)} "
                             f"layers to draw from: {parts}.")
    else:
        numbers = [ncells] * len(parts)
    for number in numbers:
        if isinstance(number, bool) or not isinstance(number, (int, float, np.integer, np.floating)
                                                      ) or number < 0 or number != int(number):
            raise ValueError(f"ncells must be a whole number of cells, not {number!r}.")
    return [int(number) for number in numbers]


def sketch_data(
    obj,
    ncells: int | Sequence[int] | Mapping[str, int] = 5000,
    method: str = "LeverageScore",
    features: str | list[str] | None = None,
    assay: Optional[str] = None,
    layer: str = "data",
    nsketch: int = 5000,
    sketched_assay: str = "sketch",
    var_name: Optional[str] = "leverage.score",
    seed: int = 123,
):
    """Draw a leverage-weighted subset of cells (Seurat's ``SketchData``).

    Mirrors ``SketchData(object, ncells = 5000, method = "LeverageScore")``. Each
    cell is sampled without replacement with probability proportional to its
    :func:`leverage_score`, so the rare states a uniform sample would drop are kept
    (indeed over-represented). The leverage scores are written back onto ``obj``'s
    metadata, and the drawn subset is returned as a **standalone**
    :class:`~truecell.Truecell` object — run the expensive analysis (PCA, clustering,
    UMAP) on it and use :func:`project_data` to extend the results to every cell.

    This departs from Seurat, which stores the sketch as an extra assay on the same
    object; here it is a separate object, matching the roadmap and truecell's
    ``subset`` model. Its active assay is renamed to ``sketched_assay`` so the
    provenance is visible, and ``obj.misc["sketch"]`` records how it was drawn.

    Parameters
    ----------
    obj            : a :class:`~truecell.Truecell` object (normalized).
    ncells         : cells to keep (capped at the number available). When ``layer`` is
                     split (``data.x``, ``data.y``), each part is scored and drawn from by
                     itself, as in Seurat, and this many cells are kept from each. A list
                     has a number for each part, in the order of the layers, and a dict
                     has them by name: ``{"x": 50, "y": 90}``, or with ``"data.x"``.
    method         : ``"LeverageScore"`` (leverage-weighted) or ``"Uniform"``
                     (equal weights), as in Seurat. ``"Uniform"`` is the control
                     that shows what leverage weighting is buying.
    features       : features to score on (default: variable features).
    assay          : assay to use (default: active assay).
    layer          : layer to draw the data from (default ``"data"``).
    nsketch        : sketch size passed to :func:`leverage_score`.
    sketched_assay : name the returned object's active assay is renamed to.
    var_name       : metadata column the scores are written to on ``obj``.
    seed           : random seed for scoring and sampling.

    Returns
    -------
    Truecell
        The sketched subset (a new object).
    """
    if method not in ("LeverageScore", "Uniform"):
        raise ValueError(
            f"Unknown sketch method {method!r}; expected 'LeverageScore' or 'Uniform'."
        )

    # Only the cells the assay has can be drawn, as in Seurat.
    source = assay or obj.active_assay
    assay_obj = obj.assays[source]
    cell_names = assay_obj.cells()
    row = {c: i for i, c in enumerate(obj.cell_names())}
    n = len(cell_names)
    parts = split_parts(assay_obj, layer)
    numbers = _cells_per_part(ncells, parts or [layer], layer)
    if method == "Uniform":
        scores = np.ones(len(obj))
        if var_name is not None:
            obj.meta_data[var_name] = scores
    else:
        scores = leverage_score(
            obj, nsketch=nsketch, features=features, assay=assay, layer=layer,
            var_name=var_name, seed=seed,
        )

    # A draw per part of a split layer, each from the same seed.
    cells = []
    for part, wanted in zip(parts or [layer], numbers):
        held = assay_obj.cells(part) if parts else cell_names
        if len(held) < wanted:
            cells += held
            continue
        probs = scores[[row[c] for c in held]]
        if not probs.sum() > 0:
            probs = np.ones(len(held))
        cells += [held[i] for i in np.sort(RRandom(seed).sample_prob(probs, wanted))]

    view = copy.copy(obj)
    view.active_assay = source      # the assay sketched is the one renamed below
    sketched = view.subset(cells=cells)
    if sketched_assay and sketched_assay != sketched.active_assay:
        src = sketched.active_assay
        renamed = sketched.assays.pop(src)
        renamed._key = key_from_name(sketched_assay)
        sketched.assays[sketched_assay] = renamed
        sketched.active_assay = sketched_assay
    sketched.misc["sketch"] = {
        "method": method,
        "ncells": len(cells),
        "from_cells": n,
        "source_assay": source,
        "leverage_var": var_name,
    }
    return sketched


def project_data(
    full,
    sketch,
    reduction: str = "pca",
    full_reduction: str = "pca.full",
    umap_reduction: str = "umap",
    full_umap_reduction: str = "ref.umap",
    refdata: Optional[Union[str, list[str], dict]] = None,
    project_umap: bool = True,
    dims: Optional[Union[list[int], range]] = None,
    k_weight: int = 50,
    sd_weight: float = 1.0,
    layer: str | None = None,
):
    """Extend a sketch's analysis to the full dataset (Seurat's ``ProjectData``).

    The inverse of :func:`sketch_data`: once the sketch has been reduced and
    (optionally) clustered, every full-dataset cell is placed into the sketch's
    coordinate system and, if asked, given the sketch's labels.

    1. **PCA** (``ProjectCellEmbeddings``). Each cell's ``data`` is scaled with
       the sketch's per-gene means and SDs (from the sketch's ``data``),
       clipped above at 10, and pushed through the sketch's PCA loadings over
       ``dims``; stored as ``full.reductions[full_reduction]``. The full object
       needs no ``scale.data``, its cells go through in blocks, and the sketch's
       own cells land on their sketch-PCA coordinates. Genes of the sketch's
       PCA that the full object lacks are left out with a warning. ``data`` may
       be split into layers (``data.<batch>``) in either object: each layer is
       projected, as in Seurat, and the result is the same as for one layer.
    2. **Neighbours** (``TransferSketchLabels``). Each cell's ``k_weight``
       nearest sketch cells in that projection (Euclidean, exact, at exact
       distances; Seurat's default search, annoy, is approximate), the sketch
       cells' own rows of the projection being the reference.
    3. **Labels** (when ``refdata`` is given): a weighted vote over those
       neighbours, written onto ``full.meta_data``.
    4. **UMAP** (when ``project_umap`` and the sketch carries a fitted UMAP
       model): the model places each cell from the nearest of those neighbours,
       as many as it was trained with (when ``k_weight`` is smaller, from
       ``k_weight``, with a warning, as in Seurat). Stored as
       ``full.reductions[full_umap_reduction]``, with the neighbours in
       ``misc["neighbors"]`` as positions in ``sketch.cell_names()``. Seurat
       names this reduction ``full.umap``.

    Step 3 is deliberately **not** the :mod:`truecell.transfer` anchor path, which
    is what an earlier version of this function used. Seurat does not use anchors
    here, and the difference is not academic: finding anchors between the sketch
    and the full dataset costs exactly what sketching exists to avoid, so on the
    million-cell objects this is written for the anchor route is unusable rather
    than merely different.

    An SCTransform sketch, or full object, is refused: Seurat projects SCT data
    with ``normalization.method = "SCT"`` (the full data's residuals under the
    sketch's model), which truecell does not offer. So is a sketch PCA run on
    another assay than the sketch's active one. Everything is checked before
    ``full`` is changed. ``full`` is mutated in place and returned.

    Where it differs from Seurat:

    - Seurat's ``ProjectData`` skips the projection when ``full`` already holds
      ``full_reduction``, and ``TransferSketchLabels`` reuses the neighbours it
      found for the same reduction and ``dims``, even for another ``k_weight``.
      So in Seurat a second call, after another sketch or with another
      ``k_weight``, gives the first call's projection or neighbours.
      ``project_data`` projects and searches again each time: every call gives
      what a first call gives in Seurat.
    - Seurat indexes ``dims`` into the already-reduced projection, so it runs
      only with ``dims`` from the first; any ``dims`` works here.
    - Labels come back as they are. Seurat's ``TransferLablesNN`` turns ``_``
      in a label into ``-``, gives NA for a factor label holding ``_``, and
      gives every cell ``"all"`` when the sketch has a single label.
    - A cell whose ``k_weight`` neighbours are all at distance 0 (as many
      identical sketch cells) weights them equally; Seurat's weights are NaN.

    Parameters
    ----------
    full                : the full :class:`~truecell.Truecell` object, normalized.
                          It holds every cell of the sketch.
    sketch              : the sketched object from :func:`sketch_data`, carrying a
                          PCA (and optionally a fitted UMAP).
    reduction           : sketch reduction whose loadings project the full data.
    full_reduction      : storage key for the projected PCA on ``full``.
    umap_reduction      : sketch reduction holding the fitted UMAP model.
    full_umap_reduction : storage key for the projected UMAP on ``full``.
    refdata             : sketch metadata to transfer, as in Seurat: a ``dict``
                          ``{new_col: sketch_col}`` writes each label under
                          ``new_col`` plus ``new_col.score``. A bare ``str`` is
                          shorthand for ``{col: col}``, and a list of names for
                          the same with each (Seurat 6.0.1 stops on an unnamed
                          list of several). Must name a column on the *sketch* —
                          like R, raw label arrays are not taken.
                          ``None`` skips transfer.
    project_umap        : also project the sketch's UMAP when a fitted model exists.
    dims                : the sketch reduction's dimensions to project on: a list
                          or range, 0-based (default: all). The projection holds these, and the
                          neighbours are found over them.
    k_weight            : neighbours each cell votes over (Seurat's ``k.weight``);
                          at least 2, and at most the sketch's cells.
    sd_weight           : bandwidth of the distance kernel, above 0 (Seurat fixes
                          this at 1).
    layer               : no longer used; passing it gives a ``FutureWarning``.

    Returns
    -------
    Truecell
        ``full``, now carrying the projected reduction(s) and any transferred labels.
    """
    from .mapping import (
        _checked_dims,
        _place_from_neighbours,
        _trained_k,
        _umap_cells,
    )

    if layer is not None:
        warnings.warn(
            "project_data(layer=...) is ignored and will be removed: the full "
            "data is projected from its 'data' layer, scaled with the sketch's "
            "means and SDs, as Seurat's ProjectData does.",
            FutureWarning,
            stacklevel=2,
        )
    if reduction not in sketch.reductions:
        raise KeyError(
            f"Sketch reduction {reduction!r} not found; run run_pca(sketch) first."
        )
    from .assay5 import _is_sct_assay

    for role, obj in (("sketch", sketch), ("full object", full)):
        if _is_sct_assay(obj.get_assay()):
            raise ValueError(
                f"The {role}'s active assay ({obj.active_assay!r}) is an "
                "SCTransform assay. project_data scales its 'data' as "
                "log-normalised expression, as Seurat's ProjectData does by "
                "default; Seurat projects SCT data with normalization.method = "
                "\"SCT\", which truecell does not offer. Use an assay normalised "
                "with normalize_data()."
            )
    sketch_pca = sketch.reductions[reduction]
    used = getattr(sketch_pca, "assay_used", None)
    if used and used != sketch.active_assay:
        raise ValueError(
            f"The sketch's {reduction!r} was run on assay {used!r}, but its active "
            f"assay is {sketch.active_assay!r}; the projection scales with the "
            "active assay's means and SDs. Set sketch.active_assay to "
            f"{used!r}, or run the PCA again."
        )
    n_components = np.asarray(sketch_pca.cell_embeddings).shape[1]
    dims = _checked_dims(
        range(n_components) if dims is None else dims, n_components, reduction,
        role="sketch",
    )
    if isinstance(sd_weight, bool) or not isinstance(
            sd_weight, (int, float, np.integer, np.floating)) \
            or not np.isfinite(sd_weight) or sd_weight <= 0:
        raise ValueError(f"sd_weight must be a positive number, not {sd_weight!r}.")
    sketch_cells = list(sketch.cell_names())
    position = {c: i for i, c in enumerate(full.cell_names())}
    missing = [c for c in sketch_cells if c not in position]
    if missing:
        raise ValueError(
            f"{len(missing)} of the sketch's {len(sketch_cells)} cells are not in "
            f"the full object ({', '.join(missing[:3])}"
            f"{', ...' if len(missing) > 3 else ''}); the two were not drawn "
            "from the same data."
        )
    if isinstance(k_weight, bool) or not isinstance(k_weight, (int, float, np.integer, np.floating)) \
            or not float(k_weight).is_integer() or k_weight < 1:
        raise ValueError(f"k_weight must be a positive whole number, not {k_weight!r}.")
    k_weight = int(k_weight)
    if k_weight < 2:
        raise ValueError(
            "k_weight must be at least 2: each cell's distances are rescaled by "
            "its furthest neighbour's, so with one neighbour every weight is 0 "
            "(Seurat's scores are then NaN)."
        )
    if k_weight > len(sketch_cells):
        raise ValueError(
            f"k_weight ({k_weight}) is more than the sketch's {len(sketch_cells)} "
            "cells."
        )
    columns = _refdata_columns(sketch, refdata)
    model = None
    if project_umap and umap_reduction in sketch.reductions:
        model = sketch.reductions[umap_reduction].misc.get("umap_model")
    if model is not None:
        umap_cells = _umap_cells(sketch, umap_reduction, model, role="sketch")
        in_sketch, in_umap = set(sketch_cells), set(umap_cells)
        stray = [c for c in umap_cells if c not in in_sketch]
        lacking = [c for c in sketch_cells if c not in in_umap]
        if stray or lacking:
            which = stray or lacking
            raise ValueError(
                f"The UMAP in {umap_reduction!r} was not run on the sketch's cells: "
                + ("it holds cells the sketch does not" if stray
                   else "it lacks some of the sketch's cells")
                + f" ({', '.join(which[:3])}{', ...' if len(which) > 3 else ''}). "
                "Run run_umap(sketch, dims=...) again."
            )

    full_pca = _project_onto_sketch(full, sketch, reduction, dims, stacklevel=3)
    ref_rows = [position[c] for c in sketch_cells]
    distances, neighbours = _sketch_neighbours(full_pca, full_pca[ref_rows], k_weight)

    labels = {}
    if columns:
        labels = _vote(sketch, columns, _sketch_weights(distances, sd_weight), neighbours)

    coords = None
    if model is not None:
        trained_k = _trained_k(model)
        idx, dist = neighbours[:, :trained_k], distances[:, :trained_k]
        to_umap = {c: i for i, c in enumerate(umap_cells)}
        train_rows = np.array([to_umap[c] for c in sketch_cells])
        coords = _place_from_neighbours(
            train_rows[idx], dist, model, umap_reduction,
            hint=f"pass k_weight={trained_k} or more to place from as many as "
            "the model was trained with",
            stacklevel=3,
            role="sketch",
        )

    # Every step has run: only now is ``full`` changed.
    loadings = np.asarray(sketch_pca.feature_loadings)
    store_reduction(full, full_reduction, DimReduc(
        cell_embeddings=full_pca,
        cell_names=full.cell_names(),
        feature_loadings=loadings[:, dims] if loadings.shape[0] else None,
        feature_names=list(sketch_pca.features(projected=False)),
        assay_used=full.active_assay,
        key=update_key(full_reduction),
        misc={"projected_from": reduction, "sketch_reduction": reduction,
              "dims": dims},
    ))
    for column, values in labels.items():
        full.meta_data[column] = values
    if coords is not None:
        umap_key = update_key(full_umap_reduction)
        dim_names = [f"{umap_key}{i + 1}" for i in range(coords.shape[1])]
        store_reduction(full, full_umap_reduction, DimReduc(
            cell_embeddings=coords,
            cell_names=full.cell_names(),
            feature_names=dim_names,
            assay_used=full.active_assay,
            key=umap_key,
            misc={"projected_from": umap_reduction, "reference_reduction": reduction,
                  "reference_dims": dims, "query_reduction": full_reduction,
                  "neighbors": idx, "neighbor_distances": dist},
        ))

    return full


# ----------------------------------------------------------------------
# Internals
# ----------------------------------------------------------------------


# Seurat truncates the exact regime's SVD at this many components, and the choice
# is load-bearing: the scores sum to it, so it sets how much spread the sampling
# weights can have. See the module docstring.
_EXACT_NDIMS = 50


def _leverage_matrix(assay_obj, features: list[str], layer: str, assay: str | None = None):
    """The ``(features × cells)`` matrix to score, sparse if the layer is sparse."""
    from .assay5 import Assay5, one_part, read_layer
    from .reduction import _select_features

    layer = one_part(assay_obj, layer) or layer

    # Which names label the layer's rows is `_layer_feature_names`'s business —
    # only `scale.data` holds a subset, and this function used to carry its own
    # copy of that rule. The filtering and the dropped-feature warning come from
    # `_select_features` for the same reason: two implementations of one rule
    # drift, and the drift is silent by construction.
    if isinstance(assay_obj, Assay5) and layer in assay_obj.layers:
        mat = assay_obj.layers[layer]
        stored = _layer_feature_names(assay_obj, layer, "leverage_score")
    elif not isinstance(assay_obj, Assay5) and layer in ("data", "counts"):
        mat = read_layer(assay_obj, layer, "leverage_score", assay)[1]
        stored = list(assay_obj._feature_names)
    else:
        # Anything else (notably "scale.data") goes through the shared accessor,
        # which stops when the layer is missing and returns dense.
        return np.asarray(
            _get_scaled_data(assay_obj, features, layer, "leverage_score", assay), dtype=float)

    idx, _ = _select_features(stored, features, layer, action="score")
    # In the assay's order, each once, whatever order they were given in. Seurat
    # reads them so, and the sketched scores depend on it: the projection draws one
    # row of numbers per gene.
    place = {name: i for i, name in enumerate(assay_obj.features())}
    idx = sorted(set(idx), key=lambda i: place[stored[i]])
    if sp.issparse(mat):
        return sp.csr_matrix(mat)[idx, :].astype(float)
    if isinstance(mat, LazyMatrix):    # on disk: the genes asked for, a block of cells at a time
        return sp.hstack([block[idx, :] for _, _, block in mat.col_blocks()],
                         format="csr").astype(float)
    return np.asarray(mat, dtype=float)[idx, :]


def _row_ranges(A) -> np.ndarray:
    """How far apart each gene's lowest and highest values are."""
    low, high = (np.asarray(f(axis=1).todense() if sp.issparse(A) else f(axis=1)).ravel()
                 for f in (A.min, A.max))
    return high - low


def _count_sketch(n: int, nsketch: int, seed: int) -> sp.csr_matrix:
    """A CountSketch subspace embedding — an ``nsketch × n`` sparse sign matrix.

    Each of the ``n`` columns has exactly one non-zero, a random ``±1`` in a random
    row, so ``S @ A`` hashes the cells into ``nsketch`` signed buckets in a single
    pass over the data's non-zeros. Mirrors Seurat's ``CountSketch``, draws included.
    """
    rng = RRandom(seed)
    rows = rng.indices(nsketch, n)
    signs = np.array([-1.0, 1.0])[rng.indices(2, n)]
    cols = np.arange(n)
    return sp.csr_matrix((signs, (rows, cols)), shape=(nsketch, n))


def _jl_embed(nrow: int, ncol: int, eps: float, seed: int) -> np.ndarray:
    """Seurat's ``JLEmbed`` — Li's sparse Johnson–Lindenstrauss projection.

    ``eps`` first *replaces* the requested width with the JL bound
    ``4 log(ncol) / (eps²/2 - eps³/3)``, then entries are drawn from
    ``{-1, 0, +1}`` with ``P(±1) = 1/2s`` for ``s = ceil(sqrt(ncol))``. As in
    Seurat the result is left unscaled, so the row norms it produces are on the
    projection's own scale rather than the exact regime's.
    """
    if not 0.0 < eps <= 1.0:
        raise ValueError(f"eps must satisfy 0 < eps <= 1; got {eps!r}")
    ncol = int(np.floor(4.0 * np.log(ncol) / ((eps ** 2) / 2.0 - (eps ** 3) / 3.0)))
    s = int(np.ceil(np.sqrt(ncol)))
    probs = [1.0 / (2 * s), 1.0 - 1.0 / s, 1.0 / (2 * s)]
    drawn = RRandom(seed).choices(probs, nrow * ncol) - 1.0
    return drawn.reshape((nrow, ncol), order="F")


def _leverage_exact(A) -> np.ndarray:
    """Leverage from a rank-50 truncated SVD of ``A`` (``features × cells``).

    Seurat's small-data branch: ``rowSums(irlba(A, nv = 50)$v ^ 2)``. The right
    singular vectors are per-*cell*, so no transpose is needed and the scores sum
    to the number of components kept.

    Seurat hardcodes 50 and would fail on a matrix with fewer rows than that (it
    computes the smaller fallback and then does not use it); the fallback its own
    code names is applied here instead.

    A component whose singular value is zero to rounding is left out: its vector is
    any one the data does not span, so counting it gave each call other scores.
    """
    n_features, n_cells = A.shape
    k = min(_EXACT_NDIMS, min(n_features, n_cells) - 1)

    if sp.issparse(A):
        from scipy.sparse.linalg import svds

        # Without v0 the start comes from numpy's global stream. The scores then moved in
        # their last digit, which is enough to draw other cells where some are equal.
        v0 = np.random.default_rng(0).standard_normal(min(A.shape))
        _, d, vt = svds(A, k=k, v0=v0)
    else:
        _, d, vt = np.linalg.svd(A, full_matrices=False)
        d, vt = d[:k], vt[:k]
    vt = vt[d > d.max() * max(A.shape) * np.finfo(float).eps]
    return np.einsum("ij,ij->j", vt, vt)


def _leverage_sketched(A, nsketch: int, ndims: int, eps: float,
                       seed: int) -> np.ndarray:
    """Leverage via CountSketch → QR → JL, Seurat's large-data branch.

    ``S A ᵀ`` is a small subspace embedding of the cells-by-features matrix, so its
    triangular factor ``R`` satisfies ``RᵀR ≈ AᵀA`` and ``Aᵀ R⁻¹`` is approximately
    orthonormal. Its row norms are then read off a JL projection rather than formed
    directly, which is what keeps the cost independent of the cell count.
    """
    n_features, n_cells = A.shape

    # Seurat's two hard stops, ported as-is: the sketch has to be a *reduction*,
    # and the QR needs more rows than columns to give a square R.
    if n_features > 5000:
        raise ValueError(
            f"Scoring {n_features} features in the sketched regime is too slow; "
            f"Seurat refuses above 5000. Pass a smaller `features` list "
            f"(the variable features are the usual choice)."
        )
    if n_features > n_cells / 1.1:
        raise ValueError(
            f"Matrix is too square to sketch: {n_features} features against "
            f"{n_cells} cells. Sketching needs many more cells than features."
        )
    if nsketch < 1.1 * n_features:
        bumped = int(1.1 * n_features)
        warnings.warn(
            f"nsketch ({nsketch}) is too close to the number of features "
            f"({n_features}); raising it to {bumped}.",
            stacklevel=3,
        )
        nsketch = bumped
    nsketch = min(nsketch, ndims)

    At = A.T                                            # (cells × features)
    sa = _count_sketch(At.shape[0], nsketch, seed) @ At  # (nsketch × features)
    sa = np.asarray(sa.todense() if sp.issparse(sa) else sa, dtype=float)

    # mode="r" returns the R factor alone; asarray pins that for the type checker,
    # which types np.linalg.qr by its multi-mode signature. LAPACK gives R the signs R's own
    # `qr` does, and they matter: each multiplies one row of the projection below.
    r = np.asarray(np.linalg.qr(sa, mode="r"))

    jl = _jl_embed(r.shape[1], ndims, eps, seed)
    # solve_triangular(R, JL) is R⁻¹ @ JL without ever forming the inverse.
    from scipy.linalg import solve_triangular

    proj = solve_triangular(r, jl, lower=False)
    z = np.asarray(At @ proj)
    return np.einsum("ij,ij->i", z, z)


def _sketch_neighbours(query_emb, ref_emb, k_weight: int):
    """Each cell's ``k_weight`` nearest sketch cells, nearest first (exact, Euclidean).

    Seurat's ``TransferSketchLabels`` searches them with annoy's default
    (Euclidean) metric. Returns the distances and the neighbours as rows of
    ``ref_emb``; ties go to the earlier sketch cell.
    """
    from sklearn.neighbors import NearestNeighbors

    # scikit-learn's brute search ranks by sqrt(|q|² - 2 q·r + |r|²), which
    # loses precision as |q| and |r| grow against the distances themselves: a
    # cell's distance to itself is about 1e-7, and far from the sketch's mean the
    # wrong cells can come back. So it only proposes candidates, twice as many as
    # needed. Their distances are computed exactly, as RANN's are, and the
    # nearest k kept. scikit-learn's error on a squared distance is under
    # `bound`, so when the last candidate's squared distance less `bound` is
    # still beyond the k-th kept, no cell outside the candidates can be nearer.
    # Rows where that cannot be shown (ties, cells far from the mean) are
    # searched exactly over the whole sketch. Centring on the sketch's mean first
    # keeps |q| and |r|, and so `bound`, small.
    ref = np.asarray(ref_emb, dtype=np.float64)
    centre = ref.mean(axis=0) if len(ref) else 0.0
    ref = ref - centre
    query = np.asarray(query_emb, dtype=np.float64) - centre
    n_ref, n_dims = ref.shape
    k = int(min(k_weight, n_ref))
    if k < 1:
        raise ValueError("the sketch has no cells to transfer from")
    n_cand = min(n_ref, 2 * k)
    approx, cand = NearestNeighbors(n_neighbors=n_cand, algorithm="brute").fit(ref).kneighbors(query)

    def exact(rows, cols):
        diff = ref[cols] - query[rows, None, :]
        return np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))

    budget = 4_000_000
    dist = np.empty(cand.shape)
    step = max(1, budget // max(1, n_cand * n_dims))
    for start in range(0, len(query), step):
        rows = np.arange(start, min(start + step, len(query)))
        dist[rows] = exact(rows, cand[rows])
    order = np.argsort(dist, axis=1, kind="stable")[:, :k]
    dist = np.take_along_axis(dist, order, axis=1)
    idx = np.take_along_axis(cand, order, axis=1)

    if n_cand < n_ref:
        eps = np.finfo(np.float64).eps
        q_sq = np.einsum("ij,ij->i", query, query)
        r_sq = float(np.einsum("ij,ij->i", ref, ref).max())
        last_sq = approx[:, -1] ** 2
        bound = 4 * (n_dims + 4) * eps * (q_sq + r_sq) + 4 * eps * last_sq
        unsure = np.flatnonzero(~(last_sq - bound > dist[:, -1] ** 2))
        everyone = np.arange(n_ref)
        step = max(1, budget // max(1, n_ref * n_dims))
        for start in range(0, len(unsure), step):
            rows = unsure[start:start + step]
            full = exact(rows, np.broadcast_to(everyone, (len(rows), n_ref)))
            nearest = np.argsort(full, axis=1, kind="stable")[:, :k]
            dist[rows] = np.take_along_axis(full, nearest, axis=1)
            idx[rows] = nearest
    return dist, idx


def _sketch_weights(dist, sd_weight: float):
    """Seurat's ``FindWeightsNN`` — each cell's weights over its nearest sketch cells.

    1. distances rescaled per row against the furthest of the k,
       ``d' = 1 - d/d_k``, so the nearest neighbour scores 1 and the furthest 0;
    2. the Seurat kernel ``w = 1 - exp(-d' / (2/sd)²)``, normalized to sum to 1.

    Verified against ``Seurat:::FindWeightsC`` term for term: distances
    ``(0, 0.25, 0.5, 1.0)`` give ``(0, 0.151737, 0.2942806, 0.5539824)`` in both.
    """
    furthest = dist[:, -1:].copy()
    furthest[furthest == 0] = 1.0            # a cell sitting on all k neighbours
    scaled = 1.0 - dist / furthest
    w = 1.0 - np.exp(-scaled / (2.0 / sd_weight) ** 2)
    total = w.sum(axis=1, keepdims=True)
    total[total == 0] = 1.0
    return w / total


def _data_layers(obj, role: str) -> list[str]:
    """The layers ``obj``'s ``data`` is in: ``["data"]``, or its parts when split.

    A layer named ``data`` is used alone, as Seurat's ``Layers(search = "data")``
    does. Together the layers must hold each of the object's cells once.
    """
    from ._sparse import is_matrix_empty
    from .assay5 import Assay5

    assay = obj.get_assay()
    if isinstance(assay, Assay5):
        parts = ["data"] if "data" in assay.layers else [
            name for name in assay.layers if name.startswith("data.")]
    else:
        parts = [] if is_matrix_empty(assay.data) else ["data"]
    if not parts:
        raise ValueError(
            f"project_data reads the 'data' layer of the full object and the sketch, "
            f"and the {role} has none; run normalize_data() on it first."
        )
    if not isinstance(assay, Assay5):
        return parts
    held = [c for name in parts for c in assay.cells(layer=name)]
    lacking = set(obj.cell_names()) - set(held)
    if parts == ["data"]:
        if lacking:
            raise ValueError(
                f"The {role}'s 'data' layer lacks {len(lacking)} of its cells; "
                "project_data needs every cell in it. Normalize those too, or leave "
                "them out of the object."
            )
        return parts
    if lacking or len(held) != len(set(held)):
        raise ValueError(
            f"The {role}'s 'data' is split into {', '.join(parts)}, which "
            + (f"lack {len(lacking)} of its cells" if lacking
               else "hold some of its cells more than once")
            + "; project_data needs each cell in one of them."
        )
    return parts


def _project_onto_sketch(full, sketch, reduction: str, dims: list[int],
                         stacklevel: int) -> np.ndarray:
    """Seurat's ``ProjectCellEmbeddings``: every full cell in the sketch's PCA.

    ``full``'s ``data`` is scaled with the per-gene means and SDs of the sketch's,
    clipped above at 10, and multiplied by the sketch's loadings. Either ``data``
    may be split into layers: the sketch's statistics are over all its layers'
    cells, and the full object's layers are projected one by one.
    """
    from .mapping import _row_mean_sd
    from .transfer import _data_rows, _named, _project_rows

    sketch_pca = sketch.reductions[reduction]
    genes = list(sketch_pca.features(projected=False))
    loadings = np.asarray(sketch_pca.feature_loadings)       # (genes × PCs)
    if loadings.ndim != 2 or loadings.shape[0] != len(genes) or not genes:
        raise ValueError(
            f"Sketch reduction {reduction!r} carries no feature loadings, so the "
            "full object cannot be projected onto it. Use run_pca(sketch)."
        )
    sketch_layers = _data_layers(sketch, "sketch")
    full_layers = _data_layers(full, "full object")

    def held(obj, layers):
        return set.intersection(*(
            set(_layer_feature_names(obj.get_assay(), name, "project_data"))
            for name in layers))

    in_both = held(sketch, sketch_layers) & held(full, full_layers)
    keep = [i for i, g in enumerate(genes) if g in in_both]
    if not keep:
        raise ValueError(
            f"The full object shares none of the {len(genes)} genes of the "
            f"sketch's {reduction!r} in its 'data'."
        )
    if len(keep) < len(genes):
        warnings.warn(
            f"{len(genes) - len(keep)} of the {len(genes)} genes of the sketch's "
            f"{reduction!r} are not in the 'data' of the full object (or the "
            "sketch) and are left out of the projection: "
            f"{_named([g for g in genes if g not in in_both])}.",
            stacklevel=stacklevel,
        )
    features = [genes[i] for i in keep]
    loadings = loadings[np.ix_(keep, dims)]

    def rows(obj, name):
        if name == "data":
            return _data_rows(obj, features)
        return obj.get_assay().layer_data(name, features=features)

    parts = [rows(sketch, name) for name in sketch_layers]
    if len(parts) == 1:
        stats = parts[0]
    elif any(sp.issparse(p) for p in parts):
        stats = sp.hstack(parts, format="csr")
    else:
        stats = np.hstack(parts)
    mean, sd = _row_mean_sd(stats, True)
    if full_layers == ["data"]:          # _data_rows gives it in the object's cell order
        return _project_rows(rows(full, "data"), mean, sd, loadings)
    assay = full.get_assay()
    row = {c: i for i, c in enumerate(full.cell_names())}
    out = np.empty((len(row), len(dims)))
    for name in full_layers:
        at = [row[c] for c in assay.cells(layer=name)]
        out[at] = _project_rows(rows(full, name), mean, sd, loadings)
    return out


def _refdata_columns(sketch, refdata) -> list[tuple[str, str]]:
    """``refdata`` as ``(output column, sketch column)`` pairs, checked."""
    if refdata is None:
        return []
    if isinstance(refdata, dict):
        items = list(refdata.items())
    elif isinstance(refdata, (list, tuple)):
        items = [(col, col) for col in refdata]
    else:
        items = [(refdata, refdata)]
    for _, src in items:
        if not isinstance(src, Hashable):
            raise TypeError(
                "refdata must be the name of a column in the sketch's meta_data, a "
                "list of names, or a dict {new column: sketch column}; got a "
                f"{type(src).__name__}."
            )
    columns = [(str(out), src) for out, src in items]
    for _, src in columns:
        if src not in sketch.meta_data.columns:
            raise KeyError(f"refdata column {src!r} not found in the sketch's meta_data.")
    return columns


def _vote(sketch, columns, weights, neighbours) -> dict:
    """The sketch's labels for every cell (``TransferLablesNN``).

    Each cell's weights over its sketch neighbours are summed per label; the
    label with the largest sum wins and the sum is its score. Returns the
    columns to write, ``{column: values}``, label then score for each.
    """
    sketch_meta = sketch.meta_data
    out: dict = {}
    n = weights.shape[0]
    for out_col, src_col in columns:
        values = sketch_meta.loc[sketch.cell_names(), src_col]
        # A sketch cell without a label votes for nothing. Seurat stops on one.
        known = values.notna().to_numpy()
        if not known.any():
            raise ValueError(f"No sketch cell has a value in {src_col!r}.")
        labels = ident_names(values[known])
        classes = sorted(set(labels))
        index = {c: i for i, c in enumerate(classes)}
        code = np.zeros(len(values), dtype=int)
        code[known] = [index[x] for x in labels]
        weights_known = weights * known[neighbours]

        # Weighted vote: sum each neighbour's weight into its label's column.
        scores = np.zeros((n, len(classes)))
        for j in range(neighbours.shape[1]):
            np.add.at(scores, (np.arange(n), code[neighbours[:, j]]), weights_known[:, j])

        predicted = np.asarray(classes, dtype=object)[scores.argmax(axis=1)]
        source = sketch_meta[src_col]
        if isinstance(source.dtype, pd.CategoricalDtype):
            # Seurat 6.0.0 (TransferLablesNN): a factor in gives a factor out, with the
            # source's levels in the source's order, unused ones included, and `ordered`
            # carried over. 5.5.1 returned plain strings. The vote itself is unchanged: ties
            # still go to the alphabetically first class, as `which.max` over the columns of
            # `CreateCategoryMatrix` does.
            # The vote ran on the labels as strings, so each is mapped back to
            # its category: integer or boolean categories would not match a
            # string and come back NaN.
            category = {ident_name(c): c for c in source.cat.categories}
            predicted = pd.Categorical([category[x] for x in predicted],
                                       categories=source.cat.categories,
                                       ordered=source.cat.ordered)
        out[out_col] = predicted
        out[f"{out_col}.score"] = scores.max(axis=1)
    return out
