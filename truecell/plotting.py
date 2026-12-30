"""Plotting module for Truecell — Python equivalent of Seurat's plotting functions.

Mirrors the R Seurat plotting API:
  VlnPlot       → vln_plot
  FeaturePlot   → feature_plot
  DimPlot       → dim_plot
  ElbowPlot     → elbow_plot
  FeatureScatter → feature_scatter
  VariableFeaturePlot → variable_feature_plot
  DimHeatmap    → dim_heatmap
  DoHeatmap     → do_heatmap
  RidgePlot     → ridge_plot
  PlotPerturbScore  → plot_perturb_score
  MixscapeHeatmap   → mixscape_heatmap

All functions return a matplotlib Figure so the caller can save or display it:

    fig = dim_plot(pbmc, reduction="umap", label=True)
    fig.savefig("umap.png", dpi=150, bbox_inches="tight")
    # or in a Jupyter notebook just call the function — the figure displays inline
"""
from __future__ import annotations

import os
import re
import warnings
from collections.abc import Mapping
from contextlib import contextmanager
from functools import wraps
from typing import TYPE_CHECKING, Callable, Optional, TypeVar, Union

import numpy as np
import pandas as pd

from ._layers import in_order
from ._utils import (
    group_order,
    ident_labels,
    ident_name,
    ident_names,
    name_list,
    named_values,
    unknown_idents_message,
)
from .truecell import _warn_name_clash, _warn_user

if TYPE_CHECKING:
    # Annotation-only, so matplotlib stays an optional runtime dependency: the
    # block never executes, and `from __future__ import annotations` above keeps
    # every signature below a string. Without it the return annotations name a
    # symbol that exists nowhere in the module, which is invisible at runtime
    # but leaves a type checker — and any doc generator that resolves
    # annotations — with nothing to point at.
    from matplotlib.figure import Figure

# ---------------------------------------------------------------------------
# Lazy matplotlib import — keeps the package importable without matplotlib
# ---------------------------------------------------------------------------

def _mpl():
    try:
        import matplotlib.pyplot as plt
        return plt
    except ImportError as e:
        raise ImportError(
            "matplotlib is required for plotting. Install it with:\n"
            "  pip install matplotlib"
        ) from e


# ---------------------------------------------------------------------------
# Theme — one place that sets the look of every figure in this module
# ---------------------------------------------------------------------------

# Every function here used to name absolute point sizes (fontsize=8, 9, 11, 12,
# 13 across 37 call sites), so changing the house style meant editing the source.
# They now scale off one base size through the named roles below.
#
# The multipliers are chosen so that the default base of 10.0 reproduces the
# previous absolute sizes exactly — 0.8 * 10 == 8, and so on. Calling nothing
# leaves every figure byte-identical to before this layer existed; the point is
# to make the sizes adjustable, not to change them.
_FONT_ROLES = {
    "tiny": 0.7,       # dense tick labels — heatmap rows, HVG annotations
    "small": 0.8,      # axis labels, legends, colourbar labels
    "label": 0.9,      # tick labels, panel titles in grids
    "title": 1.1,      # per-panel titles
    "large": 1.2,      # single-panel figure titles
    "suptitle": 1.3,   # figure-level suptitles
}

_THEME_DEFAULTS: dict = {
    "base_size": 10.0,
    "palette": None,     # None -> ggplot's hue_pal, matching Seurat
    "font": None,        # None -> leave matplotlib's family alone
    "dpi": None,         # None -> leave matplotlib's figure.dpi alone
    "style": None,       # None -> apply no rcParams at all
}
_THEME: dict = dict(_THEME_DEFAULTS)

# rcParams per style preset. Deliberately small: these set the frame the plots
# are drawn in, not the plots themselves, so they compose with the explicit
# per-artist styling each function already does.
_STYLES: dict = {
    # Seurat's own look, which is cowplot's: no grid, no top/right spine,
    # black axis lines and ticks, sans-serif throughout.
    "seurat": {
        "axes.grid": False,
        "axes.edgecolor": "black",
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "black",
        "ytick.color": "black",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    },
    # Lighter-weight variant: faint grid, grey spines, for on-screen reading.
    "minimal": {
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.6,
        "axes.edgecolor": "#666666",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    },
}


def _fs(role: str) -> float:
    """Point size for a named text role, scaled by the theme's base size."""
    return _THEME["base_size"] * _FONT_ROLES[role]


def _apply_rc() -> None:
    """Push the active theme's rcParams into matplotlib.

    ``font.size`` is the load-bearing one. The roles above only reach text this
    module sizes explicitly; axis labels and tick labels are left to matplotlib,
    so without this a larger ``base_size`` grew the titles and left the axis
    furniture at 10pt — half a theme. Setting it here makes one knob move
    everything, and costs nothing at the default because matplotlib's own
    ``font.size`` is already 10.0.
    """
    plt = _mpl()
    style = _THEME["style"]
    rc: dict = {"font.size": _THEME["base_size"]}
    if style is not None:
        if style not in _STYLES:
            raise ValueError(
                f"Unknown style {style!r}. Available: {sorted(_STYLES)}"
            )
        rc.update(_STYLES[style])
    if _THEME["font"] is not None:
        rc["font.family"] = _THEME["font"]
    if _THEME["dpi"] is not None:
        rc["figure.dpi"] = _THEME["dpi"]
        rc["savefig.dpi"] = _THEME["dpi"]
    plt.rcParams.update(rc)


def set_theme(
    base_size: Optional[float] = None,
    palette: Optional[list] = None,
    font: Optional[str] = None,
    dpi: Optional[float] = None,
    style: Optional[str] = None,
) -> dict:
    """Set the look of every plot this module draws.

    The Python counterpart of applying a ggplot theme once and having Seurat's
    plots pick it up, rather than passing the same overrides to every call.

    Only the arguments you pass are changed; the rest keep their current values.
    Use :func:`reset_theme` to go back to the defaults, or :func:`theme_context`
    to scope a change to a ``with`` block.

    Parameters
    ----------
    base_size : float, optional
        Base font size in points (default 10.0). Every text element scales from
        it, so this is the one knob for "make the labels bigger" — a figure
        destined for a slide wants 13-14, a dense multi-panel figure wants 8.
    palette : list, optional
        Categorical colours to use instead of ggplot's ``hue_pal``. Ignored for
        any plot with more groups than the list has entries, which falls back to
        ``hue_pal`` rather than repeating a colour.
    font : str, optional
        matplotlib font family, e.g. ``"Helvetica"``, ``"DejaVu Sans"``.
    dpi : float, optional
        Figure and savefig dpi.
    style : str, optional
        ``"seurat"`` (cowplot's look — no grid, black spines) or ``"minimal"``
        (faint grid, grey spines). ``None`` leaves matplotlib's rcParams
        untouched.

    Returns
    -------
    dict
        The theme as applied, so a caller can stash it and restore it later.

    Examples
    --------
    >>> import truecell as tc
    >>> tc.set_theme(base_size=13, style="seurat")   # doctest: +SKIP
    >>> tc.dim_plot(pbmc)                            # doctest: +SKIP
    """
    if base_size is not None:
        if base_size <= 0:
            raise ValueError(f"base_size must be positive, got {base_size!r}")
        _THEME["base_size"] = float(base_size)
    if palette is not None:
        _THEME["palette"] = name_list(palette)
    if font is not None:
        _THEME["font"] = font
    if dpi is not None:
        _THEME["dpi"] = float(dpi)
    if style is not None:
        if style not in _STYLES:
            raise ValueError(
                f"Unknown style {style!r}. Available: {sorted(_STYLES)}"
            )
        _THEME["style"] = style
    _apply_rc()
    return dict(_THEME)


def get_theme() -> dict:
    """Return a copy of the active theme."""
    return dict(_THEME)


def reset_theme() -> dict:
    """Restore the default theme and matplotlib's own rcParams."""
    _THEME.update(_THEME_DEFAULTS)
    _THEME["palette"] = None
    try:
        plt = _mpl()
    except ImportError:
        return dict(_THEME)
    plt.rcdefaults()
    return dict(_THEME)


def _legend_of(where, handles: list, names, **style):
    """A legend on a figure or panel with every one of ``names``.

    matplotlib leaves out a name that starts with ``"_"``: before 3.10 also when it is given
    with its handle. So those are put in without it first, then named.
    """
    names = [str(name) for name in names]
    legend = where.legend(handles, [name.lstrip("_") or " " for name in names], **style)
    for text, name in zip(legend.get_texts(), names):
        text.set_text(name)
    return legend


_Plot = TypeVar("_Plot", bound=Callable)


def _closes_on_error(plot: _Plot) -> _Plot:
    """``plot``, closing the figure it opened when it stops, which no one else can."""
    @wraps(plot)
    def drawn(*args, **kwargs):
        plt = _mpl()
        before = set(plt.get_fignums())
        try:
            return plot(*args, **kwargs)
        except BaseException:
            for number in set(plt.get_fignums()) - before:
                plt.close(number)
            raise
    return drawn  # type: ignore[return-value]


@contextmanager
def theme_context(**kwargs):
    """Apply a theme for the duration of a ``with`` block, then restore it.

    >>> with theme_context(base_size=14, style="seurat"):   # doctest: +SKIP
    ...     fig = dim_plot(pbmc)
    """
    previous = dict(_THEME)
    try:
        plt = _mpl()
        saved_rc = dict(plt.rcParams)
    except ImportError:
        saved_rc = None
    try:
        set_theme(**kwargs)
        yield get_theme()
    finally:
        _THEME.update(previous)
        if saved_rc is not None:
            # `rcParams.update` rather than assignment: a few keys are
            # read-only derived entries that raise if written back.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _mpl().rcParams.update(saved_rc)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _hcl_to_hex(h: float, c: float, lum: float) -> str:
    """R's ``hcl(h, c, l)`` — polarLUV to sRGB, D65 white point, ``fixup = TRUE``.

    Written out rather than delegated to a colour library because the whole point
    is to reproduce R's numbers exactly, and the nearest equivalents disagree in
    the last step: colorspace libraries typically *reject* out-of-gamut values or
    scale the whole triplet back into range, where R clamps each channel
    independently. That clamp is what produces ggplot's actual palette — several
    of its colours are out of the sRGB gamut before it.
    """
    if lum <= 0:
        return "#000000"
    hr = np.deg2rad(h)
    u_star, v_star = c * np.cos(hr), c * np.sin(hr)

    # D65, the white point R's hcl() uses.
    xn, yn, zn = 95.047, 100.0, 108.883
    y = yn * (lum / 903.3 if lum <= 8 else ((lum + 16) / 116) ** 3)
    denom = xn + 15 * yn + 3 * zn
    un, vn = 4 * xn / denom, 9 * yn / denom
    u = u_star / (13 * lum) + un
    v = v_star / (13 * lum) + vn
    x = 9 * y * u / (4 * v)
    z = -x / 3 - 5 * y + 3 * y / v

    # XYZ -> linear sRGB, then gamma companding.
    m = np.array([[3.240479, -1.537150, -0.498535],
                  [-0.969256, 1.875992, 0.041556],
                  [0.055648, -0.204043, 1.057311]])
    rgb = m @ (np.array([x, y, z]) / 100.0)
    out = np.where(rgb <= 0.0031308,
                   12.92 * rgb,
                   1.055 * np.abs(rgb) ** (1 / 2.4) - 0.055)
    out = np.clip(out, 0.0, 1.0)  # fixup = TRUE
    return "#" + "".join(f"{int(round(float(ch) * 255)):02X}" for ch in out)


def hue_pal(n: int, h: tuple = (15, 375), c: float = 100, lum: float = 65) -> list[str]:
    """``n`` evenly-spaced HCL hues — ggplot2's default discrete colour scale.

    The Python counterpart of ``scales::hue_pal()(n)``, which is what Seurat's
    ``DimPlot``/``VlnPlot``/``DoHeatmap`` colour groups with. Verified exact
    against R for n = 1-6, 8 and 9 in ``tests/test_plotting_theme.py``.

    Computing the ramp beats carrying a fixed list, for two reasons. The palette
    depends on ``n`` — ggplot spreads the same hue circle across however many
    groups there are, so the colours for 9 clusters are *not* the colours for 8
    plus one more — and a fixed list therefore only matches Seurat at the one
    length it was copied from. It also cannot run out or repeat.
    """
    if n < 1:
        return []
    return [_hcl_to_hex(x, c, lum) for x in np.linspace(h[0], h[1], n + 1)[:n]]


# Seurat's mixscape plots default to R colour names that matplotlib does not know.
# Keeping the R spellings in the signatures (so the call reads like the R one) means
# translating them here.
_R_COLOURS = {"orange2": "#EE9A00"}


def _r_colour(name):
    """Translate an R colour name to a matplotlib-readable one, else pass through."""
    if not isinstance(name, str):
        return name
    if name in _R_COLOURS:
        return _R_COLOURS[name]
    m = re.fullmatch(r"gr[ea]y(\d{1,3})", name)     # greyNN is NN% grey in R
    if m and int(m.group(1)) <= 100:
        level = round(int(m.group(1)) * 255 / 100)
        return f"#{level:02x}{level:02x}{level:02x}"
    return name


def _palette(n: int) -> list[str]:
    """Return n categorical colours — the active theme's palette, else ggplot's.

    The previous implementation sliced a hard-coded 36-entry list that held only
    30 distinct colours, so an object with 30-36 groups drew two clusters in the
    identical colour with no warning, and the `tab20` fallback that would have
    produced distinct ones only engaged above 36. `hue_pal` has neither problem
    and matches Seurat at every n rather than only at 8.
    """
    if _THEME["palette"] is not None:
        pal = list(_THEME["palette"])
        if n <= len(pal):
            return pal[:n]
        # A user palette too short for the data: cycling would repeat colours,
        # which is the defect this function exists to avoid. Fall through.
    return hue_pal(n)


def _first_colours(palette, n: int) -> list:
    """The first ``n`` colours of ``palette``, or :func:`_palette`'s when none is given.

    Too few is an error, as ggplot's manual scale makes it in Seurat. A group with no
    colour was not drawn, or was drawn in another group's.
    """
    if palette is None or len(palette) == 0:
        return _palette(n)
    palette = name_list(palette)
    if len(palette) < n:
        raise ValueError(f"palette has {len(palette)} colours and {n} are needed, one for "
                         "each group drawn.")
    return list(palette)[:n]


# Seurat's own threshold: `SingleDimPlot` rasterises when the layer holds more
# than 1e5 points. Matching it keeps `raster=None` meaning the same thing here.
_RASTER_THRESHOLD = 100_000


def _should_raster(raster: Optional[bool], n_points: int) -> bool:
    """Resolve ``raster=None`` to Seurat's automatic rule.

    Rasterising matters only for vector output, where an unrasterised scatter
    embeds one path per cell — a 100k-cell `dim_plot` saved to PDF becomes 100k
    circles that no vector editor will open comfortably. It costs resolution,
    though, so it should not be unconditional either: below the threshold the
    points stay vector and scale cleanly.
    """
    if raster is not None:
        return bool(raster)
    return n_points > _RASTER_THRESHOLD


def _get_assay_obj(obj, assay: Optional[str]):
    return obj.assays[assay or obj.active_assay]


def _get_data_matrix(assay_obj, layer: Optional[str] = None,
                     assay: str | None = None):
    """Return the gene-expression matrix (genes × cells) from an assay.

    ``data`` when no ``layer`` is named. A missing layer is an error: this used to
    draw ``data`` (or ``counts``) in its place, so a heatmap with no ``scale.data``
    showed unscaled values and ``vln_plot(layer="counts")`` on split counts showed
    ``data`` (#197), and every plot drew ``counts`` when there was no ``data``
    (#289). The plots where Seurat does that go through :func:`_layer_to_draw`.
    """
    from .assay5 import read_layer

    return read_layer(assay_obj, layer, "This plot", assay)[1]


def _named_feature(obj, feature: str, assay: str | None) -> tuple[str, str]:
    """``(assay, feature)`` to read for a name that is not a metadata column.

    ``"rna_MKI67"``, with an assay's key in front, is ``MKI67`` of that assay, as in
    Seurat, unless the assay read has a feature of that very name.
    """
    name = assay or obj.active_assay
    if feature not in obj.assays[name].features():
        for other, held in obj.assays.items():
            if held.key and feature.startswith(held.key):
                bare = feature[len(held.key):]
                if bare in held.features():
                    return other, bare
    return name, feature


def _layers_to_draw(obj, features, assay: str | None, layer: str | None,
                    violin: bool = False) -> dict[str, str | None]:
    """The layer :func:`_layer_to_draw` gives each feature, asked once an assay."""
    layers: dict[str, str | None] = {}
    by_assay: dict[str, str | None] = {}
    for feature in features:
        if feature in obj.meta_data.columns:
            layers[feature] = layer
            continue
        name, _ = _named_feature(obj, feature, assay)
        if name not in by_assay:
            by_assay[name] = _layer_to_draw(obj, name, layer, violin)
        layers[feature] = by_assay[name]
    return layers


def _layer_to_draw(obj, assay: str, layer: str | None, violin: bool = False) -> str | None:
    """The layer ``vln_plot``, ``dot_plot`` and ``image_feature_plot`` read.

    ``layer`` itself, but for a v5 assay with no ``data`` when none is named.
    Seurat's ``VlnPlot``, and the ``FetchData`` default ``DotPlot`` and
    ``ImageFeaturePlot`` use, then warn and read ``scale.data`` if there is one
    (their search for "data" finds it), else ``counts``. Its other plots name
    ``data`` and stop when neither is there, but with a ``scale.data`` they draw it
    without a word; truecell's stop then too, a deliberate difference.
    """
    from .aggregate import _seurat_layers
    from .assay5 import Assay5, split_parts

    assay_obj = _get_assay_obj(obj, assay)
    if layer is not None or not isinstance(assay_obj, Assay5):
        return layer
    found = _seurat_layers(assay_obj, "data")
    if found == ["scale.data"]:
        used = "scale.data"
        why = ('Default search for "data" layer yielded no results; utilizing '
               '"scale.data" layer instead.')
    elif not found and ("counts" in assay_obj.layers or split_parts(assay_obj, "counts")):
        used = "counts"
        why = (f'Default search for "data" layer in "{assay}" assay '
               'yielded no results; utilizing "counts" layer instead.' if violin else
               "data layer is not found and counts layer is used.")
    else:
        return None        # `data`, whole or split
    warnings.warn(f"{why} Run normalize_data(obj, assay={assay!r}) for "
                  "log-normalised values.",
                  RuntimeWarning, skip_file_prefixes=(os.path.dirname(__file__),))
    return used


def _resolve_layer(assay_obj, layer: Optional[str] = None, assay: str | None = None):
    """Return ``(matrix, feature_names)`` for *layer*, rows and names aligned.

    ``scale_data(obj, features = [...])`` scales only a subset, leaving a
    ``scale.data`` layer with fewer rows than the assay has features — so row *i*
    of the matrix is not feature *i* of the assay. Callers that index rows by gene
    must go through the layer's own feature list, which is what this returns.
    """
    from .assay5 import Assay5

    mat = _get_data_matrix(assay_obj, layer, assay)
    if isinstance(assay_obj, Assay5):
        for name, candidate in assay_obj.layers.items():
            if candidate is mat:
                return mat, list(
                    assay_obj._layer_features.get(name, assay_obj._all_feature_names)
                )
        return mat, list(assay_obj._all_feature_names)
    if layer in ("scale.data", "scale_data"):
        return mat, list(assay_obj.features(layer="scale_data"))
    return mat, list(assay_obj.features())


def _layer_cell_names(assay_obj, mat) -> list:
    """The cell of each column of ``mat``, a layer `_resolve_layer` returned.

    Not the object's cells: after a merge an assay may hold only some of them,
    and a v5 layer may hold its own.
    """
    from .assay5 import Assay5

    if isinstance(assay_obj, Assay5):
        for name, candidate in assay_obj.layers.items():
            if candidate is mat:
                return list(assay_obj._layer_cells.get(name, assay_obj._all_cell_names))
        return list(assay_obj._all_cell_names)
    return list(assay_obj.cells())


def _get_expression(obj, feature: str, assay: Optional[str] = None,
                    layer: Optional[str] = None) -> np.ndarray:
    """Return a 1-D expression vector for *feature* (gene or metadata col).

    The gene is looked up in *layer's own* feature list, not the assay's:
    ``scale.data`` holds only the features that were scaled (the variable ones, by
    default), so a gene's position in the assay is not its row in that layer.
    A gene of any assay can be named with the assay's key in front.

    The vector is the object's cells, in the object's order, found among the
    layer's cells by name. After ``merge`` an assay may hold only some of the
    cells (#304); a cell the layer lacks gets NaN, as Seurat's ``FetchData``
    gives it ``NA``. The parts of a split layer are read together, as it reads them.
    """
    import scipy.sparse as sp

    # Metadata columns (nFeature_RNA, percent.mt, nCount_RNA, …)
    if feature in obj.meta_data.columns:
        return obj.meta_data[feature].values.astype(float)

    assay, feature = _named_feature(obj, feature, assay)
    assay_obj = _get_assay_obj(obj, assay)
    from .assay5 import read_joined, split_parts

    parts = split_parts(assay_obj, layer)
    if parts:
        mat, feat_names, layer_cells = read_joined(
            assay_obj, layer, "This plot", assay, features=[feature])
    else:
        mat, feat_names = _resolve_layer(assay_obj, layer, assay)
        layer_cells = _layer_cell_names(assay_obj, mat)

    try:
        idx = feat_names.index(feature)
    except ValueError:
        # Say so when the gene exists but this layer does not hold it, rather than
        # claiming it is missing, or reading some other gene's row.
        n_assay = len(assay_obj.features())
        n_held = len({f for p in parts for f in assay_obj.features(p)} if parts else feat_names)
        if n_held < n_assay and feature in assay_obj.features():
            raise KeyError(
                f"Feature '{feature}' is not in layer '{layer or 'data'}': that layer holds "
                f"{n_held} of the assay's {n_assay} features (scale_data() scales "
                f"only the variable features unless it is given others)."
            ) from None
        raise KeyError(f"Feature '{feature}' not found in assay or metadata.") from None

    row = mat[idx, :]
    if sp.issparse(row):
        row = np.asarray(row.todense()).flatten()
    else:
        row = np.asarray(row).flatten()
    cells = obj.cell_names()
    if layer_cells == cells:
        return row
    _require_cells_named(obj, assay, layer_cells)
    column = {c: i for i, c in enumerate(layer_cells)}
    have = [i for i, c in enumerate(cells) if c in column]
    values = np.full(len(cells), np.nan,
                     dtype=row.dtype if np.issubdtype(row.dtype, np.floating) else float)
    values[have] = row[[column[cells[i]] for i in have]]
    return values


def _require_cells_named(obj, assay: str, layer_cells: list) -> None:
    """Stop when an assay's layer names none of the object's cells.

    An assay made without ``cell_names`` names its cells ``cell_0``, ...; read by
    name, it would give every cell NaN without a word.
    """
    from .markers import _cells_held

    if layer_cells and not set(layer_cells) & set(obj.cell_names()):
        _cells_held(obj, assay)  # names the assay's first cell and the object's
        raise ValueError(f"No cell of a layer of assay {assay!r} is in the object.")


def _layer_holds(obj, assay: str | None, layer: str | None) -> np.ndarray:
    """Which of the object's cells the layer `_get_expression` reads holds.

    A boolean mask in the object's order: after ``merge`` an assay, or one v5
    layer of it, may hold only some of the cells (#304).
    """
    assay_obj = _get_assay_obj(obj, assay)
    from .assay5 import split_parts

    parts = split_parts(assay_obj, layer)
    if parts:
        layer_cells = [c for p in parts for c in assay_obj.cells(p)]
    else:
        mat, _ = _resolve_layer(assay_obj, layer, assay or obj.active_assay)
        layer_cells = _layer_cell_names(assay_obj, mat)
    cells = obj.cell_names()
    if layer_cells == cells:
        return np.ones(len(cells), dtype=bool)
    own = set(layer_cells)
    return np.array([c in own for c in cells], dtype=bool)


def _feature_held(obj, feature: str, assay: str | None,
                  layer: str | None) -> np.ndarray:
    """Which of the object's cells have a value of ``feature`` to read.

    Every cell for a metadata column, even one whose value is NaN: that NaN is
    the object's own, and is read as before. For a feature of the assay, the cells
    of the layer `_get_expression` reads, which after ``merge`` may be only some
    of them (#304); the others get NaN, which Seurat's ``FetchData`` gives NA.
    """
    if feature in obj.meta_data.columns:
        return np.ones(len(obj.cell_names()), dtype=bool)
    return _layer_holds(obj, _named_feature(obj, feature, assay)[0], layer)


def _assay_cells(obj, assay: str | None) -> np.ndarray:
    """Which of the object's cells ``assay`` holds, as a boolean mask.

    Seurat's ``VlnPlot``, ``RidgePlot`` and ``DotPlot`` draw the cells of the
    assay they read (``Cells(object, assay = assay)``): after ``merge`` an assay
    may hold only some of them, and a group with none of its cells is not drawn
    (#304).
    """
    name = assay or obj.active_assay
    held = obj.assays[name].cells()
    cells = obj.cell_names()
    if held == cells:
        return np.ones(len(cells), dtype=bool)
    _require_cells_named(obj, name, held)
    own = set(held)
    return np.array([c in own for c in cells], dtype=bool)


def _values_to_draw(obj, features, assay: str | None, layer: str | None, held,
                    violin: bool = False) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(values, valued)`` of each feature in the cells ``held``, for a violin or a ridge.

    A cell a v5 layer lacks has no value, and ggplot leaves its row out: ``valued`` is
    ``False`` there. It is ``False`` too for a missing or infinite value of the object's own,
    such as the percentage of a cell without counts, with a warning as in ggplot.
    """
    _warn_name_clash(obj, features, assay or obj.active_assay)
    layers = (_layers_to_draw(obj, features, assay, layer, violin=True) if violin
              else dict.fromkeys(features, layer))
    out = []
    for feat in features:
        values = _get_expression(obj, feat, assay, layers[feat])[held]
        valued = _feature_held(obj, feat, assay, layers[feat])[held]
        drawn = valued & np.isfinite(values)
        if not drawn.any():
            raise ValueError(f"No cell to draw has a value of {feat!r}.")
        if (left_out := int(valued.sum() - drawn.sum())):
            _warn_user(f"{feat!r} is missing or infinite in {left_out} of the cells to draw, "
                       "which are left out.")
        out.append((values, drawn))
    return out


def _get_embedding(obj, reduction: str, function: str, dims=(1, 2)) -> np.ndarray:
    """Return two dimensions of *reduction* (n_cells × 2), in the object's order.

    ``dims`` are counted from 1, as in Seurat.

    The plots pair these rows with the object's metadata by position, so the
    rows are taken by cell name (#291); a reduction over other cells, or over
    some of the object's, stops here rather than colour a point by another cell.
    """
    if reduction not in obj.reductions:
        available = list(obj.reductions.keys())
        raise KeyError(
            f"Reduction '{reduction}' not found. Available: {available}"
        )
    from .neighbors import _rows_by_cell

    rows, _ = _rows_by_cell(obj, reduction, function, some_cells=False)
    embedding = np.asarray(obj.reductions[reduction].cell_embeddings)
    dims = list(dims) if pd.api.types.is_list_like(dims) else [dims]
    held = embedding.shape[1]
    if len(dims) != 2 or any(isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer))
                             or not 1 <= d <= held for d in dims):
        raise ValueError(f"dims are two dimensions of {reduction!r}, numbered from 1 to {held}, "
                         f"not {tuple(dims)!r}.")
    return embedding[rows][:, [int(d) - 1 for d in dims]]


def _axis_labels(obj, reduction: str, dims=(1, 2)) -> tuple[str, str]:
    """Axis titles from the reduction's key: ``PC_1``, ``umap_1``, ``tSNE_1``.

    DimPlot and FeaturePlot fetch ``paste0(Key(object[[reduction]]), dims)``, and
    ggplot titles each axis with that column name. Upper-casing the reduction's
    name gave ``PCA_1`` and ``TSNE_1``, which name no column in either tool.
    """
    key = getattr(obj.reductions[reduction], "key", None) or f"{reduction}_"
    return f"{key}{dims[0]}", f"{key}{dims[1]}"


def _rows_to_draw(obj, cells) -> np.ndarray:
    """The positions of ``cells`` in the object, in the order given; all of them for ``None``."""
    names = obj.cell_names()
    if cells is None:
        return np.arange(len(names))
    cells = list(dict.fromkeys(name_list(cells)))
    position = {name: i for i, name in enumerate(names)}
    unknown = [c for c in cells if c not in position]
    if unknown:
        raise KeyError(f"{len(unknown)} cell(s) not in the object: {unknown[:5]}")
    if not cells:
        raise ValueError("cells is empty; leave it out for every cell.")
    return np.array([position[c] for c in cells])


def _cells_to_draw(obj, cells, split_by: str | None, shape_by: str | None) -> tuple:
    """``(rows, split_labels, split_levels, shapes, shape_levels)`` for a plot of cells.

    ``rows`` are positions in the object; the labels and shapes are those of ``rows``, or
    ``None``. Cells with no value to split or shape by are left out, with a warning.
    """
    rows = _rows_to_draw(obj, cells)
    split_labels, levels = None, []
    if split_by is not None:
        names = None if cells is None else [obj.cell_names()[i] for i in rows]
        kept, split_labels, levels = _split_levels(obj, split_by, names)
        rows = rows[kept]
    if shape_by is None:
        return rows, split_labels, levels, None, []
    shapes, shape_levels = _shapes_of(obj, shape_by)
    held = shapes[rows] >= 0
    if not held.any():
        raise ValueError(f"shape_by column {shape_by!r} has no value in any cell to draw.")
    if not held.all():
        _warn_user(f"Removing {int((~held).sum())} cells with no {shape_by!r}, the shape_by column")
        rows = rows[held]
        if split_labels is not None:
            split_labels = split_labels[held]
            levels = [level for level in levels if level in set(split_labels)]
    return rows, split_labels, levels, shapes[rows], shape_levels


# ggplot's first six shapes as near as matplotlib has them filled, then six of its own.
_MARKERS = ["o", "^", "s", "P", "X", "*", "D", "v", "p", "<", ">", "h"]


def _shapes_of(obj, shape_by: str) -> tuple[np.ndarray, list[str]]:
    """``(each cell's marker, the levels)``; a cell with no value has marker -1."""
    if shape_by not in obj.meta_data.columns:
        raise KeyError(f"shape_by column {shape_by!r} not found in meta_data.")
    labels = named_values(obj.meta_data[shape_by])
    known = ~pd.isna(labels)
    levels = _group_levels(obj, shape_by, labels[known])
    if len(levels) > len(_MARKERS):
        raise ValueError(f"shape_by column {shape_by!r} has {len(levels)} values, and there are "
                         f"{len(_MARKERS)} shapes to tell apart.")
    number = {level: i for i, level in enumerate(levels)}
    return np.array([number[v] if k else -1 for v, k in zip(labels, known)]), levels


def _set_shapes(points, shapes) -> None:
    """Draw point ``i`` of one ``scatter`` with marker ``shapes[i]``, in the order it has."""
    from matplotlib.markers import MarkerStyle

    paths = [style.get_path().transformed(style.get_transform())
             for style in map(MarkerStyle, _MARKERS)]
    points.set_paths([paths[s] for s in shapes])


def _shape_handles(ax, levels: list[str], size: float) -> list:
    return [ax.scatter([], [], marker=_MARKERS[i], s=size, color="black", linewidths=0)
            for i in range(len(levels))]


def _label_groups(ax, emb: np.ndarray, groups: np.ndarray, levels: list[str],
                  size: float | None, repel: bool) -> None:
    """Each group's name at the median of its cells, as Seurat's ``LabelClusters`` puts it."""
    texts, anchors, members = [], [], []
    for g in levels:
        mask = groups == g
        if g == _MISSING or not mask.any():
            continue
        # The median, as LabelClusters takes it. A mean is pulled towards
        # a group's outlying cells, off the cells the label names.
        cx, cy = np.nanmedian(emb[mask], axis=0)
        texts.append(ax.text(
            cx, cy, g,
            fontsize=_fs("label") if size is None else size,
            fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white",
                      alpha=0.75, ec="none")))
        anchors.append((cx, cy))
        members.append(emb[mask])
    if repel and texts:
        # Imported here: it subclasses a matplotlib artist, and
        # matplotlib is optional for the package as a whole.
        from ._repel import attach
        attach(ax, texts, anchors, members)


def _highlighted(cells_highlight, names: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """``(each cell's group, the groups in the order given)`` of the cells to highlight.

    A list of names is one group, ``"Group_1"``; a mapping names its groups. A cell in two of
    them takes the later one, as in Seurat.
    """
    if isinstance(cells_highlight, Mapping):
        given = {str(name): name_list(cells) for name, cells in cells_highlight.items()}
    else:
        chosen = cells_highlight if isinstance(cells_highlight, str) else list(cells_highlight)
        lists = ([chosen] if isinstance(chosen, str) or not any(map(pd.api.types.is_list_like, chosen))
                 else chosen)
        given = {f"Group_{i}": name_list(cells) for i, cells in enumerate(lists, 1)}
    known = set(names)
    given = {name: own for name, cells in given.items() if (own := [c for c in cells if c in known])}
    if not given:
        raise KeyError("None of the cells to highlight is among the cells drawn.")
    place = pd.Series(_UNSELECTED, index=names, dtype=object)
    for name, cells in given.items():
        place[cells] = name
    return place.to_numpy(), list(given)


_UNSELECTED = "Unselected"


# The group of the cells with no label, and ggplot's colour for NA, grey50. Every
# grouped plot draws them, last, as Seurat's plots draw NA.
_MISSING = "nan"
_NA_COLOUR = "#7F7F7F"


def _group_text(column: pd.Series) -> np.ndarray:
    """A column's values as R names them; a missing one is the group ``"nan"``.

    ``astype(str)`` leaves it NaN on pandas 3, which equals no group, not even itself,
    so its cells were not drawn.
    """
    text = named_values(column)
    text[pd.isna(text)] = _MISSING
    return text


def _get_groups(obj, group_by: Optional[str]) -> np.ndarray:
    """Return per-cell group labels as an array of strings."""
    if group_by is None:
        return _group_text(pd.Series(obj.idents))
    if group_by in obj.meta_data.columns:
        return _group_text(obj.meta_data[group_by])
    raise KeyError(f"group_by column '{group_by}' not found in meta_data.")


def _group_levels(obj, group_by: str | None, groups: np.ndarray) -> list[str]:
    """The groups to draw, in the order to draw them.

    R draws a factor's levels in the order they are declared, so ``DotPlot`` and
    ``VlnPlot`` follow ``factor(x, levels = ...)``, and ``RenameIdents`` and
    ``ReorderIdent`` change the plots by changing the levels. A categorical's own order
    is followed here too, as :func:`group_order` says. Groups no cell belongs to are not
    drawn, as ggplot drops unused levels. Cells with no label come last, as R puts NA.
    """
    column = obj.idents if group_by is None else obj.meta_data[group_by]
    categories = None
    if isinstance(column, pd.Categorical):
        categories = column.categories
    elif isinstance(column.dtype, pd.CategoricalDtype):
        categories = column.cat.categories
    levels = group_order(groups, None if categories is None else ident_names(categories))
    return sorted(levels, key=lambda g: g == _MISSING)      # stable: only "nan" moves


def _group_colours(levels: list[str], palette=None) -> dict[str, str]:
    """``{group: colour}``: the palette in the groups' order, grey50 for no label.

    The cells with no label take none of the palette's colours, as in Seurat.
    """
    named = [g for g in levels if g != _MISSING]
    colours = dict(zip(named, _first_colours(palette, len(named))))
    return {g: colours.get(g, _NA_COLOUR) for g in levels}


def _strip_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _split_levels(obj, split_by: str, cells: list[str] | None = None) -> tuple:
    """Return ``(kept, labels, levels)`` for a ``split_by`` column.

    ``kept`` says which of ``cells``, by default the object's, have a value.
    The others are left out with Seurat's warning, as its ``FetchData`` leaves them
    out. ``labels`` are the values of the cells kept, and ``levels`` those values
    in the order :func:`_group_levels` gives groups.
    """
    if split_by not in obj.meta_data.columns:
        raise KeyError(
            f"split_by column {split_by!r} not found in meta_data. "
            f"Available: {list(obj.meta_data.columns)}"
        )
    column = obj.meta_data[split_by]
    labels = named_values(column if cells is None else column.reindex(cells))
    kept = ~pd.isna(labels)
    if not kept.any():
        raise ValueError(f"split_by column {split_by!r} has no value in any cell to draw.")
    if not kept.all():
        _warn_user(f"Removing {int((~kept).sum())} cells missing data for vars requested: "
                   f"they have no {split_by!r}, the split_by column")
    labels = labels[kept]
    return kept, labels, _group_levels(obj, split_by, labels)


def _shared_limits(emb: np.ndarray, pad: float = 0.04) -> tuple:
    """Axis limits covering the whole embedding, with ggplot-ish padding.

    `facet_wrap` defaults to `scales = "fixed"`, so every split panel gets the
    same range — which is the point of splitting: the panels are only comparable
    if a position means the same thing in each. Computing limits per panel would
    silently rescale each one.
    """
    xs, ys = emb[:, 0], emb[:, 1]
    dx = (xs.max() - xs.min()) or 1.0
    dy = (ys.max() - ys.min()) or 1.0
    return ((xs.min() - pad * dx, xs.max() + pad * dx),
            (ys.min() - pad * dy, ys.max() + pad * dy))


def _subplot_grid(n: int, ncol: Optional[int] = None):
    """Return (nrow, ncol) for n subplots."""
    if ncol is None:
        ncol = min(n, 4 if n > 4 else n)
    nrow = int(np.ceil(n / ncol))
    return nrow, ncol


def _bw_nrd0(x: np.ndarray) -> float:
    """R's ``bw.nrd0`` — the bandwidth ``stats::density`` uses, and so ggplot.

    Not the same as scipy's ``"scott"``, and the difference is large on exactly
    the data this package plots. Scott's rule scales the sample standard
    deviation; ``nrd0`` takes ``min(sd, IQR/1.349)``, and expression is
    zero-inflated, so the IQR term is much the smaller of the two. Measured
    against R on zero-inflated draws, scipy's bandwidth comes out 2.0-2.5x
    wider, which visibly over-smooths a violin — the low-expressing groups lose
    the spike at zero that is the whole shape of the distribution.
    """
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        raise ValueError("need at least 2 data points")
    hi = float(np.std(x, ddof=1))
    q75, q25 = np.percentile(x, [75, 25])
    # 1.34, which is `bw.nrd0`'s divisor. `bw.nrd` — a different rule R also
    # ships — uses 1.349, and taking that one instead is a 0.67% error in every
    # bandwidth where the IQR term wins, which on zero-inflated data is most.
    lo = min(hi, float(q75 - q25) / 1.34)
    # R's fallback chain when the spread is exactly zero, in its own order.
    if lo == 0:
        lo = hi or abs(float(x[0])) or 1.0
    return 0.9 * lo * x.size ** -0.2


# ggplot sizes a point by diameter in millimetres; matplotlib's `s` is area in
# points squared. 1 mm is 72.27/25.4 points, so a ggplot size of s becomes
# pi * (s * 2.845 / 2)**2 in matplotlib's units.
_GGPLOT_SIZE_TO_MPL_AREA = np.pi * (72.27 / 25.4 / 2) ** 2


def _auto_point_size(n_cells: int) -> float:
    """Seurat's ``AutoPointSize``, converted to matplotlib's area units.

    R: ``min(1583 / n, 1)``. The cap means small objects draw full-size points
    and large ones shrink, so a 100k-cell violin does not become a solid block.
    """
    return float(min(1583.0 / max(n_cells, 1), 1.0) ** 2 * _GGPLOT_SIZE_TO_MPL_AREA)


def _cells_of_idents(obj, held: np.ndarray, idents) -> np.ndarray:
    """The mask ``held``, without the cells whose active identity is not in ``idents``."""
    if idents is None:
        return held
    chosen = set(obj.which_cells(ident=idents))
    held = held & np.array([c in chosen for c in obj.cell_names()], dtype=bool)
    if not held.any():
        raise ValueError("No cell to draw has one of these idents.")
    return held


def _sorted_levels(levels: list[str], groups: np.ndarray, values: np.ndarray,
                   valued: np.ndarray, sort) -> list[str]:
    """``levels`` by their mean: the highest first, or the lowest with ``"increasing"``."""
    if isinstance(sort, str):
        if sort not in ("increasing", "decreasing"):
            raise ValueError(f"sort is True, 'increasing' or 'decreasing', not {sort!r}.")
    elif not sort:
        return levels
    mean = {g: values[(groups == g) & valued].mean() if ((groups == g) & valued).any() else np.nan
            for g in levels}
    named = [g for g in levels if g != _MISSING and np.isfinite(mean[g])]
    named.sort(key=lambda g: mean[g] if sort == "increasing" else -mean[g])
    return named + [g for g in levels if g not in named]


def _on_log_axis(feat: str, values: np.ndarray, valued: np.ndarray) -> tuple:
    """``(values + 1, valued)``, as Seurat's ``log = TRUE`` draws them on a log axis."""
    values = values + 1
    above = valued & (np.nan_to_num(values, nan=-1.0) > 0)
    if not above.any():
        raise ValueError(f"No cell to draw has a value of {feat!r} above -1, which log needs.")
    if (left_out := int(valued.sum() - above.sum())):
        _warn_user(f"{feat!r} is -1 or less in {left_out} of the cells to draw, which are left out "
                   "of a log axis.")
    return values, above


def _within(feat: str, values: np.ndarray, valued: np.ndarray, y_max: float) -> np.ndarray:
    """``valued``, without the cells above ``y_max``, which ggplot leaves out of the shape too."""
    inside = valued & (np.nan_to_num(values, nan=np.inf) <= y_max)
    if not inside.any():
        raise ValueError(f"Every cell to draw is above y_max={y_max!r} in {feat!r}.")
    if (left_out := int(valued.sum() - inside.sum())):
        _warn_user(f"{feat!r} is above y_max={y_max:g} in {left_out} of the cells, which are left "
                   "out, of the shape as well.")
    return inside


def _similarity_order(features: list[str], values: list[np.ndarray], groups: np.ndarray,
                      levels: list[str]) -> tuple[list[int], list[str]]:
    """``(features, groups)`` as ``VlnPlot(stack = TRUE, sort = TRUE)`` puts them.

    Both are clustered on the groups' means, and a feature then goes where the group it is
    highest in is, so that the high values run down the diagonal.
    """
    from ._r_hclust import hclust_complete

    def unit(rows: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            rows = rows / np.sqrt((rows ** 2).sum(axis=1, keepdims=True))
        return np.where(np.isfinite(rows), rows, 0)

    # By name, as R's split() and tapply() number them: that decides between equals.
    named = sorted(g for g in levels if g != _MISSING)
    by_name = sorted(range(len(features)), key=lambda i: features[i])
    if len(named) < 2:
        return list(range(len(values))), levels
    means = np.array([[values[i][groups == g].mean() for g in named] for i in by_name])
    _, by_group = hclust_complete(unit(means.T))
    means = unit(means[:, by_group])
    peak = means.argmax(axis=1)
    parts = [[i] for i in range(len(values))]
    for a, b in hclust_complete(means)[0]:
        first = peak[parts[a]].min() < peak[parts[b]].min()
        parts.append(parts[a] + parts[b] if first else parts[b] + parts[a])
    return [by_name[i] for i in parts[-1]], [named[i] for i in by_group] + [g for g in levels if g == _MISSING]


def _violin(ax, vals: np.ndarray, centre: float, body: float, colour, side: int = 0,
            across: bool = False, log: bool = False) -> None:
    """One violin around ``centre``, ``body`` wide.

    ``side`` -1 or 1 draws only its left or right half, ``across`` lays it along the x axis,
    and ``log`` takes the shape from the logarithms, for a log axis.
    """
    from scipy.stats import gaussian_kde

    def line(at, values, **style):
        ax.plot(*((values, at) if across else (at, values)), **style)

    if vals.size < 2:
        return
    if log:
        vals = np.log10(vals)
    left, right = 0 if side > 0 else 1, 0 if side < 0 else 1
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo < 1e-12:
        # Constant within the group: a density is undefined, but the
        # group still exists. Draw a flat marker at the value so it is
        # not silently missing from the panel.
        # 0.4375 of the body, which is exactly +/-0.35 at the default
        # width of 0.8 — the constant this used before it had to scale
        # with a dodge slot. Keeping it identical matters: a cluster with
        # no variance in a `counts` layer hits this branch, and the two
        # tutorial figures that draw one would otherwise shift by 0.002.
        level = 10 ** lo if log else lo
        line([centre - left * body * 0.4375, centre + right * body * 0.4375],
             [level, level], color=colour, linewidth=1.5, zorder=2)
        return

    # trim = TRUE: the support is the observed range, so the violin does
    # not tail off below zero where expression cannot go.
    grid = np.linspace(lo, hi, 512)
    bw = _bw_nrd0(vals)
    sd = float(np.std(vals, ddof=1))
    # scipy takes a factor multiplying the sample sd, not a bandwidth.
    dens = gaussian_kde(vals, bw_method=bw / sd if sd > 0 else None)(grid)

    # scale = "width": every violin reaches the same maximum width, so
    # groups are comparable in shape rather than in cell count.
    peak = dens.max()
    if peak <= 0:
        return
    half = dens / peak * (body / 2)
    med = float(np.median(vals))
    w_at_med = float(np.interp(med, grid, half))
    if log:
        grid, med = 10 ** grid, 10 ** med
    fill = ax.fill_between if across else ax.fill_betweenx
    fill(grid, centre - left * half, centre + right * half,
         facecolor=colour, alpha=0.8, linewidth=0,
         zorder=2)
    line([centre - left * w_at_med, centre + right * w_at_med], [med, med],
         color="black", linewidth=1.5, zorder=4)


def _split_halves(split_plot: bool, split_by, sub_levels: list) -> bool:
    """Whether to draw two conditions as the halves of one violin."""
    if not split_plot:
        return False
    if split_by is None:
        raise ValueError("split_plot draws the two conditions of split_by; name that column.")
    if len(sub_levels) > 2:
        _warn_user(f"split_plot draws two conditions, and {split_by!r} has {len(sub_levels)}: "
                   "drawing them side by side.")
        return False
    return True


def _stacked(obj, features: list[str], kind: str, group_by, assay, layer, idents, sort, log: bool,
             same_y_lims: bool, fill_by: str, palette, figsize, split_by=None,
             split_plot: bool = False, flip: bool = False, width: float = 0.8) -> Figure:
    """``VlnPlot`` and ``RidgePlot`` with ``stack = TRUE``: many features, one row of groups."""
    from matplotlib.ticker import MaxNLocator

    plt = _mpl()
    if len(features) < 2:
        raise ValueError("stack needs two features or more.")
    held = np.flatnonzero(_cells_of_idents(obj, _assay_cells(obj, assay), idents))
    sub_levels: list = [None]
    split_labels = None
    if split_by is not None:
        cells = obj.cell_names()
        kept, split_labels, sub_levels = _split_levels(obj, split_by, [cells[i] for i in held])
        held = held[kept]
    halves = _split_halves(split_plot, split_by, sub_levels)
    groups = _get_groups(obj, group_by)[held]
    levels = _group_levels(obj, group_by, groups)
    drawn = _values_to_draw(obj, features, assay, layer, held, violin=kind == "violin")
    order = list(range(len(features)))
    if isinstance(sort, str) or sort:
        if not all(valued.all() for _, valued in drawn):
            raise ValueError("sort needs a value of every feature in every cell drawn.")
        order, levels = _similarity_order(features, [v for v, _ in drawn], groups, levels)
        features, drawn = [features[i] for i in order], [drawn[i] for i in order]
        if flip:                                  # as Seurat: the diagonal runs the other way
            levels = [g for g in levels if g != _MISSING][::-1] + [g for g in levels if g == _MISSING]
    if log:
        drawn = [_on_log_axis(f, *d) for f, d in zip(features, drawn)]

    of_split = _first_colours(palette, len(sub_levels)) if split_by is not None else []
    of_feature = _first_colours(palette, len(features)) if fill_by == "feature" and not of_split else []
    of_group = _group_colours(levels, palette) if not of_feature and not of_split else {}

    n, m = len(features), len(levels)
    if figsize is None:
        figsize = (max(5, 0.6 * m + 2), max(3, 0.9 * n)) if flip else (max(5, 0.9 * n + 2),
                                                                       max(3, 0.5 * m + 1.5))
    fig, axes = plt.subplots(*((n, 1) if flip else (1, n)), figsize=figsize, squeeze=False,
                             sharex=flip or same_y_lims, sharey=not flip or same_y_lims)
    # First group at the top, as in ridge_plot; with flip, on the left.
    row_of = {g: i if flip else m - 1 - i for i, g in enumerate(levels)}
    if kind == "ridge":
        from ._r_random import RRandom

        # One draw over the features as they were given.
        noise = RRandom(42).normals(n * len(held)).reshape(n, -1)[order]
    for i, (ax, feat, (values, valued)) in enumerate(zip(axes.flat, features, drawn)):
        if kind == "ridge":
            order_up = levels[::-1]
            _draw_ridges(ax, _ridge_curves(
                values, [np.flatnonzero((groups == g) & valued) for g in order_up], noise[i], log),
                m, [of_feature[i] if of_feature else of_group[g] for g in order_up])
        else:
            slot = width / len(sub_levels)
            for g in levels:
                for k, level in enumerate(sub_levels):
                    own = (groups == g) & valued
                    if level is not None:
                        own = own & (split_labels == level)
                    colour = of_split[k] if of_split else of_feature[i] if of_feature else of_group[g]
                    if level is None or halves:
                        _violin(ax, values[own], row_of[g], width, colour, across=not flip, log=log,
                                # The first on the left, or above where the groups go down.
                                side=(2 * k - 1) * (1 if flip else -1) if halves else 0)
                    else:
                        shift = (k - (len(sub_levels) - 1) / 2) * slot
                        _violin(ax, values[own], row_of[g] + (shift if flip else -shift),
                                slot * 0.9, colour, across=not flip, log=log)
        value_axis, group_axis = (ax.yaxis, ax.xaxis) if flip else (ax.xaxis, ax.yaxis)
        if log:
            (ax.set_yscale if flip else ax.set_xscale)("log")
        else:                                     # none at the ends, where the panels meet
            value_axis.set_major_locator(MaxNLocator(3, prune="both"))
        group_axis.set_ticks([row_of[g] for g in levels])
        group_axis.set_ticklabels(levels, fontsize=_fs("label"))
        value_axis.set_tick_params(labelsize=_fs("tiny"))
        if flip:
            ax.set_xlim(-0.6, m - 0.4)
            ax.set_ylabel(feat, fontsize=_fs("label"), rotation=0, ha="left", va="center")
            ax.yaxis.set_label_position("right")
            if m > 6:
                ax.tick_params(axis="x", rotation=45)
        else:
            if kind == "violin":
                ax.set_ylim(-0.6, m - 0.4)
            ax.set_title(feat, fontsize=_fs("label"), rotation=90)
    if flip:
        fig.supylabel("Expression", fontsize=_fs("label"))
    else:
        fig.supxlabel("Expression", fontsize=_fs("label"))
    fig.tight_layout()
    fig.subplots_adjust(**({"hspace": 0} if flip else {"wspace": 0}))
    if of_split:
        from matplotlib.patches import Patch

        _legend_of(fig, [Patch(facecolor=c, alpha=0.8, linewidth=0) for c in of_split], sub_levels,
                   title=split_by, fontsize=_fs("small"), title_fontsize=_fs("small"),
                   loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    return fig


def _checked_stack(ncol, y_max, fill_by) -> str:
    """The ``fill_by`` of a stacked plot, warning of what it leaves out as Seurat does."""
    if ncol is not None:
        _warn_user("'ncol' is ignored when 'stack' is True")
    if y_max is not None:
        _warn_user("'y_max' is ignored when 'stack' is True")
    fill_by = "feature" if fill_by is None else fill_by
    if fill_by not in ("feature", "ident"):
        raise ValueError(f"fill_by is 'feature' or 'ident', not {fill_by!r}.")
    return fill_by


# ---------------------------------------------------------------------------
# 1. vln_plot — VlnPlot
# ---------------------------------------------------------------------------

@_closes_on_error
def vln_plot(
    obj,
    features: Union[str, list[str]],
    group_by: Optional[str] = None,
    assay: Optional[str] = None,
    layer: Optional[str] = None,
    pt_size: Optional[float] = None,
    ncol: Optional[int] = None,
    figsize: Optional[tuple] = None,
    palette: Optional[list] = None,
    violin_width: float = 0.8,
    jitter_seed: Optional[int] = 0,
    raster: Optional[bool] = None,
    split_by: Optional[str] = None,
    idents: str | float | list | None = None,
    sort: bool | str = False,
    log: bool = False,
    y_max: float | None = None,
    same_y_lims: bool = False,
    split_plot: bool = False,
    stack: bool = False,
    flip: bool = False,
    fill_by: str = "feature",
) -> "Figure":
    """Violin plot of feature expression per cluster/identity.

    Mirrors R's ``VlnPlot(pbmc, features = c("LYZ", "CD3D"))``, including the
    three things that make a Seurat violin the shape it is: the density is
    trimmed to the observed range, smoothed with R's ``nrd0`` bandwidth, and
    scaled so every group reaches the same maximum width.

    Parameters
    ----------
    obj      : Truecell object
    features : gene name(s) or metadata column(s)
    group_by : metadata column used for grouping (default: active idents). A categorical
               column is drawn in its category order, as R draws a factor's levels.
    pt_size  : marker area for the jittered points, in matplotlib's units.
               ``None`` (default) follows Seurat's ``AutoPointSize``, which
               shows points and shrinks them as the cell count grows; ``0``
               omits them.
    ncol     : number of columns in subplot grid
    figsize  : figure size in inches; auto-computed if None
    palette  : list of colours, one per group in the order drawn (per level with
               ``split_by``). Too few is an error, as in Seurat.
    violin_width : width of a full violin in x-axis units
    jitter_seed  : seed for the point jitter, so a figure redraws identically.
                   ``None`` draws fresh jitter each call.
    raster   : rasterise the jittered points. ``None`` follows the same
               100,000-point rule as the other plots.
    split_by : metadata column to split each group by. Matches Seurat's
               ``split.plot = FALSE`` default — the levels are *dodged*
               side-by-side within each group's x position and coloured by
               level, not drawn as one split violin and not faceted into
               separate panels. Cells with no value there are left out, with a
               warning, as in Seurat.
    idents   : draw only the cells with these active identities.
    sort     : order the groups of each panel by their mean, the highest first, or the
               lowest first with ``"increasing"``. (Seurat's violins take ``"increasing"``
               and ``"decreasing"`` the other way round.) With ``stack``, groups and
               features are put beside those they resemble.
    log      : draw the values plus 1 on a logarithmic axis, the shapes taken there.
    y_max    : the top of the axis. The cells above it are left out, of the shape as well,
               with a warning, as ggplot does.
    same_y_lims : the same top of the axis in every panel; with ``stack``, the same axis.
    split_plot  : draw the two values of ``split_by`` as the two halves of one violin.
    stack    : many features in one figure, a column each, the groups along the side, and
               no points. ``ncol`` and ``y_max`` are not used then.
    flip     : with ``stack``, a row for each feature and the groups along the bottom.
    fill_by  : with ``stack``, colour by ``"feature"`` (default) or by ``"ident"``.
    """
    plt = _mpl()
    if isinstance(features, str):
        features = [features]
    if stack:
        return _stacked(obj, features, "violin", group_by, assay, layer, idents, sort, log,
                        same_y_lims, _checked_stack(ncol, y_max, fill_by), palette, figsize,
                        split_by, split_plot, flip, violin_width)
    if flip:
        raise ValueError("flip is for stack=True.")

    # The assay's cells: after merge it may hold only some of the object's (#304).
    held = np.flatnonzero(_cells_of_idents(obj, _assay_cells(obj, assay), idents))

    # Seurat's `split.by` on a violin is a *dodge*, not a facet and not a split
    # violin: `VlnPlot` has `split.plot = FALSE` by default, and its own message
    # says "Separate violin plots are now plotted side-by-side". So each ident
    # keeps one x position and the levels sit shoulder to shoulder within it,
    # coloured by level rather than by ident.
    sub_levels: list = [None]
    split_labels = None
    if split_by is not None:
        names = obj.cell_names()
        kept, split_labels, sub_levels = _split_levels(obj, split_by, [names[i] for i in held])
        held = held[kept]
    halves = _split_halves(split_plot, split_by, sub_levels)

    groups = _get_groups(obj, group_by)[held]
    levels = _group_levels(obj, group_by, groups)
    unique = levels
    if split_by is None:
        colors = list(_group_colours(unique, palette).values())
    else:
        colors = _first_colours(palette, len(sub_levels))
    if pt_size is None:
        pt_size = _auto_point_size(len(groups))
    drawn = _values_to_draw(obj, features, assay, layer, held, violin=True)
    order_of = [_sorted_levels(levels, groups, *values, sort) for values in drawn]
    if log:
        drawn = [_on_log_axis(f, *values) for f, values in zip(features, drawn)]
    if y_max is not None:
        drawn = [(v, _within(f, v, valued, y_max)) for f, (v, valued) in zip(features, drawn)]
    elif same_y_lims:
        y_max = max(float(v[valued].max()) for v, valued in drawn)

    n_sub = len(sub_levels)
    slot = violin_width / n_sub  # ggplot dodges within one group's width

    nrow, nc = _subplot_grid(len(features), ncol)
    if figsize is None:
        figsize = (max(5, nc * 4 * max(1, n_sub / 2)), nrow * 3.5)

    fig, axes = plt.subplots(nrow, nc, figsize=figsize, squeeze=False)
    axes_flat = axes.flatten()

    rng = np.random.default_rng(jitter_seed)

    for i, (feat, (expr, valued)) in enumerate(zip(features, drawn)):
        ax = axes_flat[i]

        unique = order_of[i]
        if split_by is None and unique != levels:       # in the order drawn, as in Seurat
            colors = list(_group_colours(unique, palette).values())

        for j, g in enumerate(unique):
            for k, lv in enumerate(sub_levels):
                in_cell = (groups == g) & valued
                if lv is not None:
                    in_cell = in_cell & (split_labels == lv)
                # Centre of this violin's slot within the group's width.
                centre = j + (0 if lv is None or halves else (k - (n_sub - 1) / 2) * slot)
                body = violin_width if lv is None or halves else slot * 0.9
                _violin(ax, expr[in_cell], centre, body, colors[j if lv is None else k],
                        side=(2 * k - 1) if halves else 0, log=log)

        if pt_size > 0:
            jitter_span = 0.2 * (1 if n_sub == 1 else slot / violin_width)
            for j, g in enumerate(unique):
                for k, lv in enumerate(sub_levels):
                    in_cell = (groups == g) & valued
                    if lv is not None:
                        in_cell = in_cell & (split_labels == lv)
                    vals = expr[in_cell]
                    centre = j + (0 if lv is None
                                  else (k - (n_sub - 1) / 2) * slot)
                    jitter = rng.uniform(-jitter_span, jitter_span, size=vals.size)
                    ax.scatter(centre + jitter, vals, s=pt_size, alpha=0.4,
                               color=colors[j if lv is None else k], zorder=3,
                               rasterized=_should_raster(raster, len(expr)))

        ax.set_xticks(range(len(unique)))
        ax.set_xticklabels(unique, rotation=45 if len(unique) > 6 else 0,
                           ha="right" if len(unique) > 6 else "center", fontsize=_fs("label"))
        ax.set_ylabel("Expression")
        ax.set_title(feat, fontsize=_fs("title"), fontweight="bold")
        if log:
            ax.set_yscale("log")
        if y_max is not None:
            # ggplot's room of 5 % at each end, on the axis as it is drawn.
            low = float(expr[valued].min())
            if log:
                room = (y_max / low) ** 0.05
                ax.set_ylim(low / room, y_max * room)
            else:
                ax.set_ylim(low - 0.05 * (y_max - low), y_max + 0.05 * (y_max - low))
        _strip_axes(ax)

    for i in range(len(features), len(axes_flat)):
        axes_flat[i].set_visible(False)

    fig.tight_layout()
    if split_by is not None:
        # Every level, not the ones with a violin in the first group: a level no cell
        # of that group has was missing from the legend.
        from matplotlib.patches import Patch

        _legend_of(fig, [Patch(facecolor=c, alpha=0.8, linewidth=0) for c in colors], sub_levels,
                   title=split_by, fontsize=_fs("small"),
                   title_fontsize=_fs("small"), loc="center left",
                   bbox_to_anchor=(1.0, 0.5), frameon=False)
    return fig


# ---------------------------------------------------------------------------
# 2. feature_plot — FeaturePlot
# ---------------------------------------------------------------------------

def _set_quantile(cutoff, values: np.ndarray) -> float | None:
    """Seurat's ``SetQuantile``: a number is itself, ``"q05"`` is a percentile.

    Any ``q`` and one or two digits is a percentile, and it is taken over the cells
    that express the feature, the values above zero, not over every cell. Over every
    cell, a gene detected in under 5% of them has a 5th and a 95th percentile of 0,
    which leaves the colour scale no range.

    A feature with no value above zero has no percentile: R's is ``NA``, which
    clips nothing, and so is this ``None``.
    """
    if isinstance(cutoff, str):
        if not re.fullmatch(r"q[0-9]{1,2}", cutoff):
            raise ValueError(
                f"A cutoff is a number or a quantile such as 'q05' or 'q95', got {cutoff!r}."
            )
        expressed = values[values > 0]
        if expressed.size == 0:
            return None
        return float(np.percentile(expressed, int(cutoff[1:])))
    cutoff = float(cutoff)
    return None if np.isnan(cutoff) else cutoff          # R's NA cutoff clips nothing


def _clip_to_cutoffs(values, min_cutoff, max_cutoff) -> np.ndarray:
    """Values clipped to Seurat's ``min.cutoff`` / ``max.cutoff``, the lower one first.

    Quantiles are taken over ``values``. A value the cutoffs leave infinite
    becomes NaN, which has no place on the colour scale.
    """
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    lo = None if min_cutoff is None else _set_quantile(min_cutoff, finite)
    hi = None if max_cutoff is None else _set_quantile(max_cutoff, finite)
    if lo is not None:
        if hi is None and finite.size:
            # Seurat then clips to the maximum, so a lower cutoff above every
            # value leaves the maximum, not the cutoff.
            lo = min(lo, float(finite.max()))
        values = np.maximum(values, lo)
    if hi is not None:
        values = np.minimum(values, hi)
    return np.where(np.isfinite(values), values, np.nan)


def _colour_limits(lo: float, hi: float) -> tuple[float, float]:
    """The scale's limits, widened when they are equal so that the value is drawn in
    the middle colour, where ggplot draws a value on a scale with no range."""
    return (lo, hi) if hi > lo else (lo - 1.0, lo + 1.0)


def _cmap_with_na(cmap):
    """The colormap, with ggplot's ``na.value`` (grey50) for a NaN."""
    return _mpl().get_cmap(cmap).with_extremes(bad="#7F7F7F")


def _feature_scale(feat: str, expr: np.ndarray, min_cutoff, max_cutoff) -> tuple[float, float]:
    """The ends of one feature's colour scale, equal for a feature with one value."""
    # Seurat's FeaturePlot: a cutoff left as NA is the feature's minimum or
    # maximum (#209), not 0.
    # A NaN or an infinite value is left out of the scale, as ggplot leaves it,
    # and drawn in its na.value colour.
    values = expr[np.isfinite(expr)]
    lo, hi = (float(values.min()), float(values.max())) if values.size else (0.0, 0.0)
    q_lo = None if min_cutoff is None else _set_quantile(min_cutoff, values)
    q_hi = None if max_cutoff is None else _set_quantile(max_cutoff, values)
    vmin = lo if q_lo is None else q_lo
    vmax = hi if q_hi is None else q_hi
    # Seurat clips the values to the cutoffs and its scale spans what is
    # left, so a cutoff beyond the data does not stretch the scale.
    vmin, vmax = max(vmin, lo), min(vmax, hi)
    if hi == lo and values.size:
        _warn_user(f"All cells have the same value ({lo:.15g}) of \u201c{feat}\u201d")
        return lo, lo
    if not vmax > vmin and hi > lo:
        # The feature varies, so it is the cutoffs that left the scale no range:
        # one colour for every cell, and nothing to tell the plot is wrong.
        _warn_user(
            f"feature_plot: for {feat!r}, min_cutoff={min_cutoff!r} and "
            f"max_cutoff={max_cutoff!r} give {vmin:.3g} and {vmax:.3g}, which leaves "
            f"the colour scale no range. Drawing it over the feature's own range, "
            f"{lo:.3g} to {hi:.3g}, instead.")
        return lo, hi
    return vmin, vmax


def _blend_colours(threshold: float, cols) -> np.ndarray:
    """Seurat's ``BlendMatrix``: a 10 × 10 grid of RGB, first feature down, second across.

    ``cols`` are the colours of neither feature, of the first and of the second.
    """
    from matplotlib.colors import to_rgb

    if not 0 <= threshold <= 1:
        raise ValueError(f"blend_threshold is between 0 and 1, not {threshold!r}.")
    none, one, two = (np.round(np.array(to_rgb(_r_colour(c))) * 255) for c in cols)
    if np.array_equal(none, one) or np.array_equal(none, two):
        raise ValueError("cols needs a colour for neither feature that is not a feature's own.")

    def weight(share: float) -> float:
        low, high, own = (1 / (1 + np.exp(-5 * (at - threshold))) for at in (0.1, 1.0, share))
        return (own - low) / (high - low)

    # Seurat's own order of steps, since R's rgb() then cuts a colour's decimals off.
    long = [np.sqrt(((c - none) ** 2).sum()) for c in (one, two)]
    out = np.empty((10, 10, 3))
    for i in range(10):
        for j in range(10):
            mixed = ((one - none) / long[0] * weight((i + 1) / 10) * i * long[0] / 9
                     + (two - none) / long[1] * weight((j + 1) / 10) * j * long[1] / 9
                     + i * j * weight((i + j + 2) / 20) * none / 81 + none)
            out[i, j] = np.floor(np.clip(mixed, 0, 255)) / 255
    return out


def _blended(features: list[str], exprs: list, panels: list, emb, limits, threshold: float, cols,
             order: bool, pt_size: float, figsize, rast: bool, shapes, label_axes,
             finish) -> Figure:
    """``FeaturePlot(blend = TRUE)``: each feature, both in one, and the key to the colours."""
    plt = _mpl()
    grid = _blend_colours(threshold, cols)
    steps = []
    for feat, (expr, (vmin, vmax)) in zip(features, exprs):
        if not vmax > vmin:
            raise ValueError(f"{feat!r} has the same value in every cell, so there is nothing to "
                             "blend.")
        # Two steps, as Seurat's: above the middle of the range or not.
        steps.append(np.where(np.clip(expr, vmin, vmax) > vmin + (vmax - vmin) / 2, 9, 0))
    known = np.isfinite(exprs[0][0]) & np.isfinite(exprs[1][0])
    first, second = steps
    zero = np.zeros_like(first)
    drawings = [(features[0], first, first, zero), (features[1], second, zero, second),
                ("_".join(features), first + 10 * second, first, second)]
    fig, axes = plt.subplots(len(panels), 4, squeeze=False,
                             figsize=figsize or (16, 3.9 * len(panels)))
    for row, (level, in_panel) in zip(axes, panels):
        for ax, (title, value, i, j) in zip(row, drawings):
            now = np.flatnonzero(in_panel)
            if order:
                now = now[np.argsort(value[now], kind="stable")]
            colours = np.where(known[now, None], grid[i[now], j[now]], 127 / 255)
            drawn = ax.scatter(emb[now, 0], emb[now, 1], c=colours, s=pt_size, linewidths=0,
                               rasterized=rast)
            if shapes is not None:
                _set_shapes(drawn, shapes[now])
            ax.set_xlim(*limits[0])
            ax.set_ylim(*limits[1])
            label_axes(ax, title if level is None else f"{title} — {level}")
            finish(ax, in_panel)
        key = row[3]
        key.imshow(grid.transpose(1, 0, 2), origin="lower", extent=(0.5, 10.5, 0.5, 10.5),
                   aspect="equal")
        key.set_xticks(range(2, 11, 2))
        key.set_yticks(range(2, 11, 2))
        key.set_xlabel(features[0], fontsize=_fs("small"))
        key.set_ylabel(features[1], fontsize=_fs("small"))
        key.set_title(f"Colour threshold: {threshold:g}", fontsize=_fs("small"))
    fig.tight_layout()
    return fig


@_closes_on_error
def feature_plot(
    obj,
    features: Union[str, list[str]],
    reduction: str = "umap",
    assay: Optional[str] = None,
    layer: Optional[str] = None,
    ncol: Optional[int] = None,
    order: bool = True,
    min_cutoff: float | str | None = None,
    max_cutoff: float | str | None = None,
    colormap: str = "YlOrRd",
    pt_size: float = 3.0,
    figsize: Optional[tuple] = None,
    raster: Optional[bool] = None,
    split_by: Optional[str] = None,
    dims: tuple[int, int] = (1, 2),
    cells: list[str] | None = None,
    shape_by: str | None = None,
    keep_scale: str | None = "feature",
    blend: bool = False,
    blend_threshold: float = 0.5,
    cols: list[str] | None = None,
    label: bool = False,
    label_size: float | None = None,
    repel: bool = False,
) -> "Figure":
    """Visualise feature expression on a dimensionality reduction embedding.

    Mirrors R's ``FeaturePlot(pbmc, features = c("MS4A1", "LYZ"))``.

    Parameters
    ----------
    features    : gene name(s) or metadata column(s) to plot
    reduction   : which reduction to use ("umap", "pca", …)
    order       : plot cells with highest expression on top
    min_cutoff  : values at or below this are drawn grey, at the bottom of the
                  scale. A number, or a quantile such as ``"q05"``; default the
                  feature's minimum, as in Seurat, so the scale of a module score,
                  a residual or a PC starts at its lowest value and that of
                  ``nFeature_RNA`` at its fewest genes. For a gene in ``data``
                  that some cells do not express, that is 0 and the grey cells
                  are those cells; for one every cell expresses, the grey cell is
                  the one with the least.
    max_cutoff  : expression above this takes the top of the colour scale. A number,
                  or a quantile such as ``"q95"``; default the feature's maximum.
                  The scale spans the values once clipped to the two cutoffs, as
                  Seurat's does, so a cutoff beyond the data's range has no effect.
                  As in Seurat, a quantile is taken over the cells that express the
                  feature (values above zero), so ``"q05"``/``"q95"`` suit a gene
                  detected in a few percent of cells; with no value above zero
                  there is no quantile, and nothing is clipped. If the two cutoffs
                  leave the scale no range, a warning says so and the feature is
                  drawn over its own range instead. A feature with one value in
                  every cell gets Seurat's warning, and is drawn in the middle
                  colour of the scale, whatever the value, 0 included. Cells whose
                  value is NaN or infinite are drawn dark grey, as Seurat draws
                  them, and are left out of the scale.
    colormap    : matplotlib colormap name for expression
    pt_size     : scatter point size
    raster      : draw the cells as a raster layer instead of vector paths.
                  ``None`` (default) rasterises above 100,000 cells, the same
                  rule and threshold Seurat uses.
    split_by    : metadata column to facet on. Lays out one row per feature and
                  one column per level, as Seurat does. The colour scale and the
                  axis limits are computed once per feature over *all* cells and
                  shared down the row, so a colour means the same expression in
                  every panel — per-panel scales would make the levels look
                  alike however different they are. Cells with no value in this
                  column are left out, with a warning, as in Seurat.
    dims        : the two dimensions to draw, counted from 1.
    cells       : draw only these cells; the scales are then theirs.
    shape_by    : metadata column that gives each cell its marker, up to 12 values. Cells
                  with no value there are left out, with a warning.
    keep_scale  : which panels share a colour scale: ``"feature"`` those of one feature,
                  ``"all"`` every panel, and ``None`` gives each panel its own.
    blend       : draw two features in one panel, beside a panel of each and the key to the
                  colours. As in Seurat there are two steps to a feature: a cell takes its
                  colour when the value is above the middle of the feature's range, so the
                  key shows more shades than are drawn. ``max_cutoff`` lowers that middle.
    blend_threshold : from 0 to 1, how soon the colours of the key turn from the first to
                  the features' own.
    cols        : three colours for ``blend``: a cell with neither feature, the first and
                  the second. Default light grey, red and green. For one feature, set
                  ``colormap``.
    label       : write each active identity at the median of its cells.
    label_size  : font size of these labels (default: scales with the theme)
    repel       : move the labels apart, as in :func:`dim_plot`
    """
    plt = _mpl()
    if isinstance(features, str):
        features = [features]
    if keep_scale not in ("feature", "all", None):
        raise ValueError(f"keep_scale is 'feature', 'all' or None, not {keep_scale!r}.")
    if blend and len(features) != 2:
        raise ValueError(f"blend needs two features, not {len(features)}.")
    if cols is not None and (not blend or len(cols) != 3):
        raise ValueError("cols are the three colours of blend=True: neither feature, the first and "
                         "the second. For one feature, set colormap.")

    emb = _get_embedding(obj, reduction, "feature_plot", dims)
    ax1_label, ax2_label = _axis_labels(obj, reduction, dims)
    _warn_name_clash(obj, features, assay or obj.active_assay)
    rows, split_labels, levels, shapes, shape_levels = _cells_to_draw(obj, cells, split_by, shape_by)
    emb = emb[rows]
    exprs = [_get_expression(obj, feat, assay, layer)[rows] for feat in features]
    idents = _get_groups(obj, None)[rows]
    ident_levels = _group_levels(obj, None, idents)
    rast = _should_raster(raster, len(emb))

    def label_axes(ax, title: str) -> None:
        ax.set_xlabel(ax1_label, fontsize=_fs("small"))
        ax.set_ylabel(ax2_label, fontsize=_fs("small"))
        ax.set_title(title, fontsize=_fs("title"), fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    def finish(ax, in_panel) -> None:
        if label:
            _label_groups(ax, emb[in_panel], idents[in_panel], ident_levels, label_size, repel)

    panels: list = [(None, np.ones(len(emb), dtype=bool))] if split_by is None else [
        (lv, split_labels == lv) for lv in levels]
    # Cutoffs from every cell, not the panel's subset — that is what makes
    # the row comparable.
    scales = [_feature_scale(feat, expr, min_cutoff, max_cutoff)
              for feat, expr in zip(features, exprs)]
    if blend:
        fig = _blended(features, list(zip(exprs, scales)), panels, emb, _shared_limits(emb),
                       blend_threshold, ("lightgrey", "#ff0000", "#00ff00") if cols is None else cols,
                       order, pt_size, figsize, rast, shapes, label_axes, finish)
        if shapes is not None:
            _legend_of(fig, _shape_handles(fig.axes[0], shape_levels, 25), shape_levels, title=shape_by,
                       fontsize=_fs("small"), title_fontsize=_fs("small"), loc="center left",
                       bbox_to_anchor=(1.0, 0.5), frameon=False)
        return fig
    if keep_scale == "all":
        scales = [(min(lo for lo, _ in scales), max(hi for _, hi in scales))] * len(features)

    if split_by is None:
        nrow, nc = _subplot_grid(len(features), ncol)
        if figsize is None:
            figsize = (nc * 4.5, nrow * 4)
        fig, axes = plt.subplots(nrow, nc, figsize=figsize, squeeze=False)
        axes_flat = axes.flatten()
        xlim = ylim = None
    else:
        nrow, nc = len(features), len(levels)
        if figsize is None:
            figsize = (nc * 4.2, nrow * 3.9)
        fig, axes = plt.subplots(nrow, nc, figsize=figsize, squeeze=False)
        axes_flat = axes.flatten()
        xlim, ylim = _shared_limits(emb)

    for fi, (feat, expr) in enumerate(zip(features, exprs)):
        finite = np.isfinite(expr)
        for ci, (level, in_panel) in enumerate(panels):
            ax = axes_flat[fi * len(panels) + ci]
            vmin, vmax = scales[fi]
            if keep_scale is None:
                own = np.clip(expr[finite & in_panel], vmin, vmax)
                vmin, vmax = (float(own.min()), float(own.max())) if own.size else (0.0, 0.0)
            if vmax == vmin and not (keep_scale is None and vmin == 0):
                # Seurat draws every cell in the middle of its gradient, a 0 too (#306): it
                # first gives a 0 a one-colour scale, but keep.scale = "feature", the default,
                # replaces that with the whole gradient over limits (0, 0), and ggplot draws a
                # value on a scale with no range in its middle.
                vmin, vmax = _colour_limits(vmin, vmax)
            vmax = max(vmax, vmin + 1e-9)

            # Cells at or below the bottom of the scale (for a gene in data, the
            # ones not expressing it) in light grey, as Seurat's gradient starts;
            # the rest drawn on top, sorted by value.
            zero_mask = (expr <= vmin) & finite & in_panel
            nonzero_mask = (expr > vmin) & finite & in_panel
            low = ax.scatter(emb[zero_mask, 0], emb[zero_mask, 1],
                             c="#D3D3D3", s=pt_size, linewidths=0, rasterized=rast)

            expr_nz = expr[nonzero_mask]
            emb_nz = emb[nonzero_mask]
            shapes_nz = None if shapes is None else shapes[nonzero_mask]
            if order:
                sort_idx = np.argsort(expr_nz)
                expr_nz = expr_nz[sort_idx]
                emb_nz = emb_nz[sort_idx]
                shapes_nz = shapes_nz if shapes_nz is None else shapes_nz[sort_idx]

            sc = ax.scatter(emb_nz[:, 0], emb_nz[:, 1], c=expr_nz, s=pt_size,
                            cmap=colormap, vmin=vmin, vmax=vmax, linewidths=0,
                            rasterized=rast)
            # One colourbar per row when split: it applies to the whole row, and
            # repeating it per panel would say otherwise.
            if level is None or ci == len(panels) - 1 or keep_scale is None:
                plt.colorbar(sc, ax=ax, shrink=0.6, pad=0.01, aspect=25)
            if xlim is not None and ylim is not None:
                ax.set_xlim(*xlim)
                ax.set_ylim(*ylim)
            missing = ~finite & in_panel
            if missing.any():
                # Last, on top, where R's order() puts NA.
                grey = ax.scatter(emb[missing, 0], emb[missing, 1], c="#7F7F7F", s=pt_size,
                                  linewidths=0, rasterized=rast)
                if shapes is not None:
                    _set_shapes(grey, shapes[missing])
            if shapes is not None:
                _set_shapes(low, shapes[zero_mask])
                _set_shapes(sc, shapes_nz)
            label_axes(ax, feat if level is None else f"{feat} — {level}")
            finish(ax, in_panel)

    for i in range(len(features) * len(panels), len(axes_flat)):
        axes_flat[i].set_visible(False)

    fig.tight_layout()
    if shapes is not None:
        _legend_of(fig, _shape_handles(axes_flat[0], shape_levels, 25), shape_levels, title=shape_by,
                   fontsize=_fs("small"), title_fontsize=_fs("small"), loc="center left",
                   bbox_to_anchor=(1.0, 0.5), frameon=False)
    return fig


# ---------------------------------------------------------------------------
# 3. dim_plot — DimPlot
# ---------------------------------------------------------------------------

@_closes_on_error
def dim_plot(
    obj,
    reduction: str = "umap",
    group_by: Optional[str] = None,
    label: bool = True,
    label_size: Optional[float] = None,
    pt_size: float = 4.0,
    alpha: float = 0.7,
    figsize: tuple = (7, 6),
    palette: Optional[list] = None,
    title: Optional[str] = None,
    raster: Optional[bool] = None,
    split_by: Optional[str] = None,
    ncol: Optional[int] = None,
    repel: bool = False,
    dims: tuple[int, int] = (1, 2),
    cells: list[str] | None = None,
    shape_by: str | None = None,
    order: bool | str | list[str] | None = None,
    shuffle: bool = False,
    seed: int | None = 1,
    cells_highlight: list | dict[str, list[str]] | None = None,
    cols_highlight: str | list[str] = "#DE2D26",
    sizes_highlight: float | list[float] | None = None,
) -> "Figure":
    """Plot cells in a reduced-dimension embedding coloured by identity.

    Mirrors R's ``DimPlot(pbmc, reduction = "umap", label = TRUE)``.

    Parameters
    ----------
    reduction : which reduction to use ("umap", "pca", …)
    group_by  : metadata column for colouring (default: active idents). A categorical
                column is drawn in its category order, as R draws a factor's levels.
                Cells with no label are drawn grey, under the others, and come last
                in the legend.
    label     : label each group at the median of its cells' coordinates, in
                each panel, as Seurat's ``LabelClusters`` does; the cells with no
                label get none
    label_size: font size for the group labels (default: scales with the theme)
    repel     : move the labels so that none overlaps another, runs off the
                panel, or covers another group's median or more than half of
                any group's cells, keeping each as close to its median as that
                allows. A line joins a label to its group when it has moved
                away, going round the other labels where there is room.
                Seurat's ``repel`` does this with ggrepel, which starts from
                random jitter; this placement is deterministic. It is worked
                out again whenever the figure is drawn, so it still holds after
                the figure is resized or saved at another size.
    pt_size   : scatter point size
    alpha     : point transparency
    palette   : list of colours, one per group in the order of the legend. Too few is
                an error, as in Seurat.
    raster    : draw the cells as a raster layer instead of vector paths.
                ``None`` (default) rasterises above 100,000 cells, the same rule
                and threshold Seurat uses.
    split_by  : metadata column to facet on — one panel per level, holding only
                that level's cells. Colours and axis limits are shared across
                panels, matching ``facet_wrap``'s fixed scales: the panels are
                only comparable if a position and a colour mean the same thing
                in each. Cells with no value in this column are left out, with a
                warning, as in Seurat.
    ncol      : panels per row when ``split_by`` is set.
    dims      : the two dimensions to draw, counted from 1.
    cells     : draw only these cells.
    shape_by  : metadata column that gives each cell its marker, up to 12 values. Cells with
                no value there are left out, with a warning.
    order     : which groups lie on top. By default each group is drawn over the one before
                it. ``True`` does the same with the cells in Seurat's order. One name or
                several put those groups on top, the first uppermost; as in Seurat the legend
                then runs from the bottom group to the top one, and so do the colours.
    shuffle   : draw the cells in random order, so that no group hides another. With ``seed``
                they are in the order Seurat gives them; ``None`` is another each time.
    cells_highlight : cells to pick out, over the others in grey: a list of names, a list of
                such lists, or ``{"name of the group": cells}``. The colours of ``group_by``
                are not used then; a ``palette`` gives its first colour to the other cells.
    cols_highlight  : their colour, or one per group in the order given. (Seurat gives the
                colours to the groups sorted by name, the last one first.)
    sizes_highlight : their point size, or one per group; default Seurat's size 1, which is
                6.4 in the units of ``pt_size``.
    """
    plt = _mpl()
    emb = _get_embedding(obj, reduction, "dim_plot", dims)
    groups = _get_groups(obj, group_by)
    known_groups = set(groups)
    rows, split_labels, levels, shapes, shape_levels = _cells_to_draw(obj, cells, split_by, shape_by)
    if shuffle:
        from ._r_random import RRandom

        mixed = RRandom(seed).sample(len(rows), len(rows))
        rows = rows[mixed]
        split_labels = split_labels if split_labels is None else split_labels[mixed]
        shapes = shapes if shapes is None else shapes[mixed]
    emb, groups = emb[rows], groups[rows]
    unique = _group_levels(obj, group_by, groups)
    names, by_group = unique, groups                       # for the labels
    sizes = None
    # The drawing order, or None to draw one group after the other.
    drawing = np.arange(len(rows)) if shuffle or shapes is not None else None
    if cells_highlight is not None:
        groups, chosen = _highlighted(cells_highlight, np.array(obj.cell_names(), dtype=object)[rows])
        base = "#C3C3C3" if palette is None or len(palette) == 0 else name_list(palette)[0]
        colours = name_list(cols_highlight)
        wide = np.atleast_1d(np.asarray(
            _GGPLOT_SIZE_TO_MPL_AREA if sizes_highlight is None else sizes_highlight, dtype=float))
        colour_of = {_UNSELECTED: base, **{g: colours[i % len(colours)] for i, g in enumerate(chosen)}}
        size_of = {_UNSELECTED: pt_size, **{g: wide[i % len(wide)] for i, g in enumerate(chosen)}}
        sizes = np.array([size_of[g] for g in groups], dtype=float)
        unique = [g for g in [_UNSELECTED, *sorted(chosen, reverse=True)] if g in set(groups)]
        drawing = np.argsort([unique.index(g) for g in groups], kind="stable")
    elif order is None or isinstance(order, (bool, np.bool_)):
        colour_of = _group_colours(unique, palette)
        if order:
            place = {g: i if g != _MISSING else -1 for i, g in enumerate(unique)}
            drawing = np.argsort([place[g] for g in groups], kind="stable")
    else:
        first = ident_names(order)
        message = unknown_idents_message(first, known_groups)
        if message:
            raise KeyError(message)
        drawn_groups = set(groups)
        unique = [g for g in dict.fromkeys([*first, *groups])
                  if g in drawn_groups and g != _MISSING][::-1]
        place = {g: i for i, g in enumerate(unique)}
        if _MISSING in drawn_groups:                            # underneath, and last in the legend
            unique.append(_MISSING)
        colour_of = _group_colours(unique, palette)
        drawing = np.argsort([place.get(g, -1) for g in groups], kind="stable")
    # On the whole embedding, not the per-group slice: the decision is about the
    # figure's total path count, and a 200k-cell object split across 20 clusters
    # would otherwise never cross the threshold in any single call below.
    rast = _should_raster(raster, len(emb))

    ax1_label, ax2_label = _axis_labels(obj, reduction, dims)

    if split_by is None:
        panels: list = [(None, np.ones(len(emb), dtype=bool))]
        fig, axes = plt.subplots(figsize=figsize, squeeze=False)
        axes_flat = axes.flatten()
        xlim = ylim = None
    else:
        panels = [(lv, split_labels == lv) for lv in levels]
        nrow, nc = _subplot_grid(len(levels), ncol)
        if figsize == (7, 6):  # untouched default — size to the grid instead
            figsize = (nc * 4.6, nrow * 4.2)
        fig, axes = plt.subplots(nrow, nc, figsize=figsize, squeeze=False)
        axes_flat = axes.flatten()
        xlim, ylim = _shared_limits(emb)

    points: dict = {}
    for i, (level, in_panel) in enumerate(panels):
        ax = axes_flat[i]
        if drawing is not None:
            now = drawing[in_panel[drawing]]
            drawn = ax.scatter(emb[now, 0], emb[now, 1], c=[colour_of[g] for g in groups[now]],
                               s=pt_size if sizes is None else sizes[now], alpha=alpha,
                               linewidths=0, rasterized=rast)
            if shapes is not None:
                _set_shapes(drawn, shapes[now])
        for g in [] if drawing is not None else sorted(unique, key=lambda g: g != _MISSING):
            # No label: underneath.
            mask = (groups == g) & in_panel
            # Draw even when empty, so the legend carries every group in every
            # panel and the colours stay attached to the same labels.
            drawn = ax.scatter(emb[mask, 0], emb[mask, 1], s=pt_size, alpha=alpha,
                               color=colour_of[g], label=g if i == 0 else None,
                               linewidths=0, rasterized=rast)
            points.setdefault(g, drawn)

        if label:
            _label_groups(ax, emb[in_panel], by_group[in_panel], names, label_size, repel)

        if xlim is not None and ylim is not None:
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
        ax.set_xlabel(ax1_label)
        ax.set_ylabel(ax2_label)
        if level is None:
            shown = ("highlighted cells" if cells_highlight is not None
                     else f"coloured by {'ident' if group_by is None else group_by}")
            ax.set_title(title or f"{reduction.upper()} — {shown}", fontsize=_fs("large"))
        else:
            ax.set_title(str(level), fontsize=_fs("title"), fontweight="bold")
        _strip_axes(ax)

    for i in range(len(panels), len(axes_flat)):
        axes_flat[i].set_visible(False)

    # One legend for the figure. Anchoring it to the first panel would put it
    # inside the grid; on the figure it sits clear of every panel.
    if drawing is not None:
        points = {g: axes_flat[0].scatter([], [], s=pt_size, color=colour_of[g], linewidths=0)
                  for g in unique}
    handles = [points[g] for g in unique] + _shape_handles(axes_flat[0], shape_levels, pt_size)
    unique = [*unique, *shape_levels]
    if split_by is None:
        _legend_of(axes_flat[0], handles, unique, markerscale=2.5,
                   fontsize=_fs("small"), bbox_to_anchor=(1.01, 1),
                   loc="upper left", frameon=False)
        fig.tight_layout()
    else:
        if title:
            fig.suptitle(title, fontsize=_fs("suptitle"), fontweight="bold")
        fig.tight_layout()
        _legend_of(fig, handles, unique, markerscale=2.5, fontsize=_fs("small"),
                   loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    return fig


# ---------------------------------------------------------------------------
# 4. elbow_plot — ElbowPlot
# ---------------------------------------------------------------------------

@_closes_on_error
def elbow_plot(
    obj,
    reduction: str = "pca",
    ndims: int = 20,
    figsize: tuple = (7, 4),
) -> "Figure":
    """Rank principal components by standard deviation.

    Mirrors R's ``ElbowPlot(pbmc)``.

    Parameters
    ----------
    reduction : name of the PCA-like reduction
    ndims     : number of PCs to show
    """
    plt = _mpl()
    if reduction not in obj.reductions:
        raise KeyError(f"Reduction '{reduction}' not found.")

    stdev = obj.reductions[reduction].stdev
    if stdev is None or len(stdev) == 0:
        raise ValueError(f"No standard deviations are stored for reduction {reduction!r}; "
                         "elbow_plot needs one that has them, such as 'pca'.")
    n = min(ndims, len(stdev))
    pcs = np.arange(1, n + 1)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(pcs, stdev[:n], "o-", color="#F8766D", markersize=5, linewidth=1.8)
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Standard Deviation")
    ax.set_title("Elbow Plot", fontsize=_fs("large"))
    ax.set_xticks(pcs[::max(1, n // 10)])
    _strip_axes(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. feature_scatter — FeatureScatter
# ---------------------------------------------------------------------------

def _correlation(x: np.ndarray, y: np.ndarray) -> str:
    """``round(cor(x, y), 2)`` as R writes it. A missing value leaves none, as in R."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2 or not (np.isfinite(x).all() and np.isfinite(y).all()) \
            or np.ptp(x) == 0 or np.ptp(y) == 0:
        return "NA"
    return f"{round(float(np.corrcoef(x, y)[0, 1]), 2) + 0.0:.15g}"


@_closes_on_error
def feature_scatter(
    obj,
    feature1: str,
    feature2: str,
    group_by: Optional[str] = None,
    assay: Optional[str] = None,
    layer: Optional[str] = None,
    pt_size: float = 4.0,
    alpha: float = 0.6,
    figsize: tuple = (6, 5),
    palette: Optional[list] = None,
    raster: Optional[bool] = None,
    plot_cor: bool = True,
) -> "Figure":
    """Scatter plot of two features coloured by identity.

    Mirrors R's ``FeatureScatter(pbmc, feature1 = "nCount_RNA", feature2 = "percent.mt")``.
    The title is the Pearson correlation of the two over the cells drawn, as in Seurat.

    Parameters
    ----------
    feature1 / feature2 : gene names or metadata columns
    palette  : list of colours, one per group in the order of the legend. Too few is an
               error, as in Seurat.
    group_by : column for colouring; default: active idents. A categorical column is
               coloured in its category order, as R colours a factor's levels. Cells with
               no label are drawn grey, under the others, and come last in the legend.
    raster   : draw the cells as a raster layer instead of vector paths.
               ``None`` (default) rasterises above 100,000 cells.
    plot_cor : the correlation as the title, to two decimals, and ``NA`` when there is
               none, as for a gene without counts. ``False`` leaves the title out.
    """
    plt = _mpl()
    _warn_name_clash(obj, [feature1, feature2], assay or obj.active_assay)
    x = _get_expression(obj, feature1, assay, layer)
    y = _get_expression(obj, feature2, assay, layer)
    groups = _get_groups(obj, group_by)
    if group_by is None:
        # A cell the layer lacks (#304) has no value of either feature, and
        # Seurat's FetchData leaves it out, so its group is not in the legend
        # unless other cells have it. With a metadata column to colour by, the
        # cell has that value, and FetchData keeps it. A NaN in a metadata column
        # is the object's own: that cell is kept, as before, and not drawn.
        kept = (_feature_held(obj, feature1, assay, layer)
                | _feature_held(obj, feature2, assay, layer))
        x, y, groups = x[kept], y[kept], groups[kept]
    unique = _group_levels(obj, group_by, groups)
    colour_of = _group_colours(unique, palette)
    rast = _should_raster(raster, len(x))

    fig, ax = plt.subplots(figsize=figsize)
    points: dict = {}
    for g in sorted(unique, key=lambda g: g != _MISSING):          # no label: underneath
        mask = groups == g
        points[g] = ax.scatter(x[mask], y[mask], s=pt_size, alpha=alpha,
                               color=colour_of[g], label=g, linewidths=0, rasterized=rast)

    ax.set_xlabel(feature1)
    ax.set_ylabel(feature2)
    if plot_cor:
        ax.set_title(_correlation(x, y), fontsize=_fs("large"))
    _legend_of(ax, [points[g] for g in unique], unique, markerscale=2.5, fontsize=_fs("small"),
               bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    _strip_axes(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. variable_feature_plot — VariableFeaturePlot
# ---------------------------------------------------------------------------

@_closes_on_error
def variable_feature_plot(
    obj,
    assay: Optional[str] = None,
    log: bool | None = None,
    label: bool = True,
    n_label: int = 10,
    figsize: tuple = (9, 5),
    raster: Optional[bool] = None,
    repel: bool = False,
) -> "Figure":
    """Plot mean expression vs dispersion and highlight variable features.

    Mirrors R's ``VariableFeaturePlot(pbmc)``.

    Parameters
    ----------
    log     : draw the x axis (the average expression) on a log10 scale; the y
              axis stays linear, as in Seurat. ``None`` (default) takes Seurat's
              choice: log for vst and SCT statistics, linear for mvp and disp.
    label   : annotate the top *n_label* HVGs by name
    n_label : number of top HVGs to label
    raster  : draw the points as a raster layer instead of vector paths.
              ``None`` (default) rasterises above 100,000 points. The points
              here are genes, not cells, so the default rarely engages.
    repel   : move the names apart and off every named point, as Seurat's
              ``LabelPoints(repel = TRUE)`` does; a line joins a name that has
              moved away to its point. Without it each name sits just above and
              to the right of its point, and names in a dense region overlap.
    """
    import scipy.sparse as sp
    plt = _mpl()

    assay_obj = _get_assay_obj(obj, assay)
    feat_names = assay_obj.features()
    hvg_set = set(assay_obj.variable_features)
    top_labeled = assay_obj.variable_features[:n_label]
    is_hvg = np.array([f in hvg_set for f in feat_names])

    # Prefer the statistics find_variable_features (or sctransform) stored,
    # whichever method ran. `VariableFeaturePlot` picks its axes off the HVFInfo
    # columns the same way: `variance.standardized` for vst, the raw
    # `mvp.dispersion` (not the scaled one the cutoff tests) for mvp and disp,
    # `residual_variance` against `gmean` for SCT -- and the axis label is the
    # only thing on the figure that says which one you are looking at. Seurat
    # draws every value as it is, the most variable genes included (#211).
    md = getattr(assay_obj, "meta_data", None)
    if md is None:
        md = getattr(assay_obj, "meta_features", None)  # a v3 assay's
    stored = set(md.columns) if md is not None else set()
    use_sct = {"gmean", "residual_variance"} <= stored
    use_std_var = not use_sct and {"mean", "variance.standardized"} <= stored
    use_mvp = not (use_sct or use_std_var) and {"mvp.mean", "mvp.dispersion"} <= stored

    x_label = "Average Expression"
    if md is not None and use_sct:
        means = md["gmean"].values
        y_vals = md["residual_variance"].values
        x_label = "Geometric Mean of Expression"
        y_label = "Residual Variance"
    elif md is not None and use_std_var:
        means = md["mean"].values
        y_vals = md["variance.standardized"].values
        y_label = "Standardized Variance"
    elif md is not None and use_mvp:
        # Both columns are already logarithms (Seurat's ExpMean and
        # LogVMR), so Seurat's NULL leaves the axis linear.
        means = md["mvp.mean"].values
        y_vals = md["mvp.dispersion"].values
        y_label = "Dispersion"
    else:
        # Nothing stored: Seurat stops here. truecell draws the variance of the
        # data layer instead, with the log x axis it has always had by default.
        mat, held = _resolve_layer(assay_obj, None, assay or obj.active_assay)
        mat = in_order(mat, (held, []), features=feat_names)
        if sp.issparse(mat):
            means = np.array(mat.mean(axis=1)).flatten()
            sq_means = np.array(mat.power(2).mean(axis=1)).flatten()
        else:
            d = np.asarray(mat, dtype=float)
            means = d.mean(axis=1)
            sq_means = (d ** 2).mean(axis=1)
        y_vals = sq_means - means ** 2
        y_label = "Dispersion"
    if log is None:
        # Seurat: `log %||% any(c("variance.standardized", "residual_variance")
        # %in% colnames(hvf.info))`.
        log = not use_mvp

    rast = _should_raster(raster, len(feat_names))
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(means[~is_hvg], y_vals[~is_hvg], s=3, alpha=0.3,
               color="#AAAAAA", label="Other genes", linewidths=0,
               rasterized=rast)
    ax.scatter(means[is_hvg], y_vals[is_hvg], s=4, alpha=0.7,
               color="#F8766D", label="Variable features", linewidths=0,
               rasterized=rast)

    if label:
        named = []
        for gene in top_labeled:
            if gene in feat_names:
                i = feat_names.index(gene)
                named.append((gene, (means[i], y_vals[i])))
        if repel:
            # Each name starts on its point. Passing every named point as a
            # group of one keeps a name off its own point and off the others'.
            texts = [ax.text(x, y, gene, fontsize=_fs("tiny"), color="#333333",
                             ha="center", va="center")
                     for gene, (x, y) in named]
            from ._repel import attach
            attach(ax, texts, [xy for _, xy in named], [[xy] for _, xy in named])
        else:
            for gene, xy in named:
                ax.annotate(gene, xy, fontsize=_fs("tiny"), xytext=(3, 3),
                            textcoords="offset points", color="#333333")

    if log:
        # `scale_x_log10()`: the x axis only.
        ax.set_xscale("log")
    ax.set_xlabel(x_label)

    ax.set_ylabel(y_label)
    ax.set_title(f"Highly Variable Features  ({len(hvg_set):,} selected)",
                 fontsize=_fs("large"))
    ax.legend(markerscale=3, fontsize=_fs("label"))
    _strip_axes(ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 7. viz_dim_loadings — VizDimLoadings
# ---------------------------------------------------------------------------

def _pc_columns(dims, n_dims: int, function: str) -> list[int]:
    """The 0-based columns of the PC numbers ``dims``, which count from 1.

    The two plots that title their panels by PC take Seurat's numbers: 1 is
    the first PC. A 0 used to wrap round to the last PC, titled "PC 0".
    """
    numbers = list(dims)
    bad = [d for d in numbers if isinstance(d, (bool, np.bool_))
           or not isinstance(d, (int, np.integer)) or not 1 <= d <= n_dims]
    if bad:
        raise ValueError(
            f"{function} takes PC numbers from 1 to {n_dims}, as Seurat's dims "
            f"(1 is the first PC), not {bad[0]!r}."
        )
    return [int(d) - 1 for d in numbers]


@_closes_on_error
def viz_dim_loadings(
    obj,
    reduction: str = "pca",
    dims: Union[int, list[int], tuple[int, ...]] = (1, 2, 3, 4, 5),
    n_features: int = 30,
    ncol: Optional[int] = None,
    figsize: Optional[tuple] = None,
    balanced: bool = False,
    projected: bool = False,
) -> "Figure":
    """Horizontal bar charts of the top loading genes per PC.

    Mirrors R's ``VizDimLoadings(pbmc, dims = 1:2, reduction = "pca")``: each
    panel draws the genes ``TopFeatures(reduction, dim, nfeatures, projected,
    balanced)`` picks, in its order from the bottom of the y axis up. Bars are
    coloured by sign; Seurat draws one blue point per gene.

    Parameters
    ----------
    dims       : PC indices (1-based) to visualise; PCs 1 to 5 by default, as
                 Seurat's ``dims = 1:5``
    n_features : number of genes per PC, Seurat's ``nfeatures = 30``. Unbalanced,
                 the ``n_features`` largest by magnitude, whatever their sign,
                 most negative at the bottom. Balanced, ``round(n_features / 2)``
                 from each end: the most positive at the bottom, falling to the
                 smallest positive taken, then the most negative up to the least
                 negative taken, as Seurat lays them out.
    balanced   : take half the genes from each end of the loading, as Seurat's
                 ``balanced = TRUE``; ``n_features=30, balanced=True`` is the 15
                 most positive and 15 most negative genes, truecell's earlier
                 default choice, in Seurat's order.
    projected  : draw the projected loadings, as Seurat's ``projected = TRUE``.
    """
    from .object_helpers import top_features

    plt = _mpl()
    if isinstance(dims, int):
        dims = [dims]
    dr = obj.reductions[reduction]
    loadings = np.asarray(dr.loadings(projected=projected))
    names = dr.features(projected=projected)
    if loadings.size == 0 or not names:
        raise ValueError(f"The reduction {reduction!r} has no "
                         f"{'projected ' if projected else ''}loadings.")
    dims_0 = _pc_columns(dims, loadings.shape[1], "viz_dim_loadings")
    row_of = {name: i for i, name in enumerate(names)}

    picked = []
    for dim in dims:
        top = top_features(dr, dim=int(dim), nfeatures=n_features,
                           projected=projected, balanced=balanced)
        # VizDimLoadings unlists TopFeatures: balanced is positive then negative.
        picked.append(top["positive"] + top["negative"] if isinstance(top, dict) else top)
    n_rows = max(len(genes) for genes in picked)

    nrow, nc = _subplot_grid(len(dims), ncol)
    if figsize is None:
        figsize = (nc * 4.5, nrow * max(4, n_rows * 0.175))

    fig, axes = plt.subplots(nrow, nc, figsize=figsize, squeeze=False,
                             layout="constrained")
    axes_flat = axes.flatten()

    for plot_i, (dim, d0, genes) in enumerate(zip(dims, dims_0, picked)):
        ax = axes_flat[plot_i]
        # The first gene is ggplot's first factor level, at the bottom of the axis.
        vals = loadings[[row_of[g] for g in genes], d0]
        colors = ["#F8766D" if v > 0 else "#00BFC4" for v in vals]

        y_pos = np.arange(len(genes))
        ax.barh(y_pos, vals, color=colors, edgecolor="none", height=0.75)
        ax.set_yticks(y_pos)
        # Shrinks as rows are added so the labels stay legible, but the shrink
        # and its floor both scale with the theme rather than pinning to 9 and 6.
        ax.set_yticklabels(
            genes,
            fontsize=max(_fs("label") * 0.67, _fs("label") - len(genes) // 20),
        )
        ax.axvline(0, color="#333333", linewidth=0.8)
        ax.set_xlabel("Loading score")
        ax.set_title(f"{reduction.upper()} {dim}", fontsize=_fs("large"), fontweight="bold")
        _strip_axes(ax)

    for i in range(len(dims), len(axes_flat)):
        axes_flat[i].set_visible(False)

    # One legend under the panels. Inside each panel, at lower right, it sat on
    # the positive loadings' bars, and no corner stays clear at every size.
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#F8766D", label="Positive"),
                        Patch(color="#00BFC4", label="Negative")],
               fontsize=_fs("small"), frameon=False, loc="outside lower center", ncol=2)
    return fig


# ---------------------------------------------------------------------------
# 8. dim_heatmap — DimHeatmap
# ---------------------------------------------------------------------------

def _dim_heatmap_cells(scores: np.ndarray, cells: int, balanced: bool) -> np.ndarray:
    """The cells DimHeatmap shows, in its order: ``TopCells`` through ``Top``.

    Balanced takes ``round(cells / 2)`` cells from each end of the score, highest
    first, and drops the one cell both ends reach when they meet in the middle.
    Unbalanced takes the ``cells`` largest ``|score|``, in ascending score. R's
    ``round`` sends a half to its even neighbour, as Python's does, so asking for
    five cells balanced shows four. The selection is
    :func:`truecell.object_helpers._top_indices`, the one ``top_cells`` uses.
    """
    from .object_helpers import _top_indices

    scores = np.asarray(scores, dtype=float)
    with warnings.catch_warnings():
        # DimHeatmap caps the count quietly; Top's warning is for direct calls.
        warnings.simplefilter("ignore", UserWarning)
        first, negative = _top_indices(scores, int(cells), balanced)
    if negative is None:
        return first
    return np.concatenate([first, negative[::-1]])  # DimHeatmap reverses it back


@_closes_on_error
def dim_heatmap(
    obj,
    reduction: str = "pca",
    dims: Union[int, list[int]] = 1,
    cells: int | list | None = None,
    balanced: bool = True,
    ncol: Optional[int] = None,
    figsize: Optional[tuple] = None,
    nfeatures: int = 30,
    projected: bool = False,
) -> "Figure":
    """Heatmap of the top loading genes of each PC against its cells' scaled data.

    Mirrors R's ``DimHeatmap(pbmc, dims = 1:6)``. The genes are
    ``TopFeatures(reduction, dim, nfeatures, projected, balanced)``, the most
    negative loading at the top and the most positive at the bottom, as Seurat
    draws them. The cells are ``TopCells``': balanced, highest score on the left;
    unbalanced, lowest score on the left.

    Seurat 6.0.1 draws only two genes with ``balanced = FALSE``: DimHeatmap reads
    the unbalanced ``TopFeatures`` vector as the balanced pair, taking its
    ``[[2]]`` and ``[[1]]``, its first two genes. truecell draws all
    ``nfeatures`` genes, ordered as when balanced, most negative at the top.

    Parameters
    ----------
    dims      : PC index (1-based int) or list of indices
    cells     : the cells to show. A number picks that many per PC the way
                DimHeatmap picks them; ``None`` (the default) shows every cell, as
                Seurat does, and the PBMC 3k vignette passes 500. A list of cell
                names shows those cells, in that order, in every panel; a list of
                such lists, one per PC, as Seurat's ``cells`` list, shows each
                panel its own.
    balanced  : take as many genes, and cells, from each end of the loading and
                the score, ``round(n / 2)``; otherwise the largest by magnitude.
    nfeatures : how many genes per PC, Seurat's ``nfeatures = 30``. Balanced, the
                15 most positive and 15 most negative. Genes the active assay's
                ``scale.data`` does not hold are left out with a warning naming them,
                as in :func:`do_heatmap`; a PC with none left raises ``ValueError``.
                Seurat stops in both cases.
    projected : rank the genes by the projected loadings, as Seurat's
                ``projected = TRUE``; the heatmap still draws ``scale.data``.

    """
    import scipy.sparse as sp

    from .object_helpers import top_features
    plt = _mpl()

    if isinstance(dims, int):
        dims = [dims]
    dr = obj.reductions[reduction]
    emb = dr.cell_embeddings
    loadings = np.asarray(dr.loadings(projected=projected))
    feat_names = dr.features(projected=projected)
    if loadings.size == 0 or not feat_names:
        raise ValueError(f"The reduction {reduction!r} has no "
                         f"{'projected ' if projected else ''}loadings.")
    dims_0 = _pc_columns(dims, emb.shape[1], "dim_heatmap")

    assay_obj = _get_assay_obj(obj, None)
    mat, scaled_feats = _resolve_layer(assay_obj, "scale.data", obj.active_assay)
    scaled_row = {g: i for i, g in enumerate(scaled_feats)}

    # DimHeatmap's cells, found in the layer by name as Seurat's TopCells and
    # FetchData find them. A reduction need not hold the layer's cells in the
    # layer's order: one run on an assay that only some cells have holds fewer.
    column_of = {c: i for i, c in enumerate(_layer_cell_names(assay_obj, mat))}
    row_cells = dr.cells()
    by_number = False
    if cells is None or isinstance(cells, (int, float, np.integer, np.floating)):
        by_number = True
        n_cells = emb.shape[0] if cells is None else int(cells)
        named = [[row_cells[i] for i in _dim_heatmap_cells(emb[:, d0], n_cells, balanced)]
                 for d0 in dims_0]
    else:
        cells = name_list(cells)
        if cells and all(isinstance(c, str) for c in cells):
            named = [cells] * len(dims)
        elif len(cells) == len(dims) and all(
                not isinstance(c, str) and hasattr(c, "__iter__") for c in cells):
            named = [list(c) for c in cells]
        else:
            raise TypeError(f"cells takes a number, a list of cell names, or one list "
                            f"of names per PC ({len(dims)} here).")
    picked = []
    for names in named:
        lacking = [c for c in names if c not in column_of]
        if lacking:
            whose = f"reduction {reduction!r} ranks" if by_number else "named"
            raise ValueError(
                f"dim_heatmap: {len(lacking)} of the cells {whose} are not in the "
                f"default assay's 'scale.data' layer, e.g. {lacking[:3]}."
            )
        picked.append([column_of[c] for c in names])

    # TopFeatures' genes, top row first. DimHeatmap's factor levels are the
    # positive genes then the negative ones reversed, the first at the bottom,
    # so from the top: the negative genes, then the positive ones reversed.
    # Unbalanced, TopFeatures' ascending order reads the same way.
    shown, omitted = [], []
    for dim in dims:
        top = top_features(dr, dim=int(dim), nfeatures=nfeatures, projected=projected,
                           balanced=balanced)
        genes = top["negative"] + top["positive"][::-1] if isinstance(top, dict) else top
        shown.append([g for g in genes if g in scaled_row])
        omitted += [g for g in genes if g not in scaled_row]
        if not shown[-1]:
            raise ValueError(
                f"dim_heatmap: none of the genes of dimension {dim} of {reduction!r} is in the "
                f"scale.data layer of the active assay, {obj.active_assay!r}"
                + (f"; {reduction!r} was run on {dr.assay_used!r}."
                   if dr.assay_used and dr.assay_used != obj.active_assay else
                   ". Scale them with scale_data(features=...).")
            )
    if omitted:
        _warn_user("The following features were omitted as they were not found in the scale.data "
                   f"layer for the {obj.active_assay} assay: {', '.join(dict.fromkeys(omitted))}")

    nrow, nc = _subplot_grid(len(dims), ncol)
    if figsize is None:
        figsize = (nc * 5, nrow * max(5, nfeatures * 0.17))

    fig, axes = plt.subplots(nrow, nc, figsize=figsize, squeeze=False)
    axes_flat = axes.flatten()

    for plot_i, (dim, d0) in enumerate(zip(dims, dims_0)):
        ax = axes_flat[plot_i]
        scores = emb[:, d0]

        # `n_half` is where the high end meets the low end, for the separator below.
        sel_cells = picked[plot_i]
        n_half = round(min(n_cells, len(scores)) / 2) if by_number else 0

        # Build expression matrix: top genes × selected cells. A gene's row is its
        # place in scale.data's own feature list, which is narrower than the assay's.
        rows = []
        gene_labels = shown[plot_i]
        for gname in gene_labels:
            row = mat[scaled_row[gname], :]
            row = np.asarray(row.todense()).flatten() if sp.issparse(row) else np.asarray(row).flatten()
            rows.append(row[sel_cells])

        mat_sub = np.array(rows)
        mat_sub = np.clip(mat_sub, -2.5, 2.5)

        im = ax.imshow(mat_sub, aspect="auto", cmap="RdBu_r",
                       vmin=-2.5, vmax=2.5, interpolation="none")
        ax.set_yticks(range(len(gene_labels)))
        ax.set_yticklabels(gene_labels, fontsize=_fs("tiny"))
        ax.set_xticks([])
        if balanced and by_number:
            ax.axvline(n_half - 0.5, color="white", linewidth=1.5)
        ax.set_title(f"PC {dim}", fontsize=_fs("title"))
        plt.colorbar(im, ax=ax, shrink=0.6, label="Scaled expr.")

    for i in range(len(dims), len(axes_flat)):
        axes_flat[i].set_visible(False)

    fig.suptitle(f"DimHeatmap — {reduction.upper()}", fontsize=_fs("suptitle"),
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 8. do_heatmap — DoHeatmap
# ---------------------------------------------------------------------------

@_closes_on_error
def do_heatmap(
    obj,
    features: str | list[str],
    group_by: Optional[str] = None,
    assay: Optional[str] = None,
    layer: str = "scale.data",
    label: bool = True,
    cells: str | list[str] | None = None,
    figsize: Optional[tuple] = None,
    palette: Optional[list] = None,
    disp_min: float = -2.5,
    disp_max: float | None = None,
) -> "Figure":
    """Expression heatmap of selected genes across cells, sorted by cluster.

    Mirrors R's ``DoHeatmap(pbmc, features = top10$gene)``.

    Parameters
    ----------
    features : list of gene names to show as rows, top to bottom. A gene listed
               twice is drawn once. Genes the layer does not hold are left out with
               a warning naming them, as in Seurat: ``scale.data`` holds only the
               genes that were scaled, the variable ones by default. If none is
               left, it raises ``ValueError``.
    group_by : column used to sort and colour cells (default: active idents). A
               categorical column is ordered by its categories, as R orders a
               factor's levels, and coloured over all of them, drawn or not, as
               Seurat colours a factor; any other column is coloured over the
               values of the cells drawn. Only groups with cells drawn are
               labelled: Seurat also labels an empty level when more than 400
               cells are drawn, over the blank gap its separator leaves there,
               and not with fewer. Cells with no label are one more block, last
               and grey.
    layer    : which data layer to use (default: "scale.data")
    label    : annotate cluster boundaries with group names
    cells    : restrict to these cells. They are sorted by group, stably, as
               Seurat's ``DoHeatmap`` sorts them: each group is one block, and
               within it the cells keep the order given. :func:`mixscape_heatmap`
               passes them by knockout probability, so each class is ordered by
               probability inside its block. Every one must be in ``layer``. By
               default the assay's cells are drawn, as in R: after a merge, an
               assay may hold only some of the object's cells.
    disp_min, disp_max : the values are clipped to these, and the colour scale
               spans what is left, as in Seurat. ``disp_max`` defaults to 2.5 for
               ``scale.data`` and 6 for any other layer, Seurat's defaults. With
               ``disp_min`` above ``disp_max`` every value becomes ``disp_min``,
               as Seurat's ``MinMax`` leaves it. The colour bar reads
               "Expression" whatever the layer, as Seurat's does.
    """
    import scipy.sparse as sp
    plt = _mpl()

    assay_obj = _get_assay_obj(obj, assay)
    mat, all_feats = _resolve_layer(assay_obj, layer, assay or obj.active_assay)
    # Columns are found by name: the layer need not hold the object's cells, or
    # hold them in the object's order.
    column = {c: i for i, c in enumerate(_layer_cell_names(assay_obj, mat))}
    scaled = layer in ("scale.data", "scale_data")
    if disp_max is None:
        disp_max = 2.5 if scaled else 6.0

    # Seurat's DoHeatmap: each gene once, and the ones the layer lacks left out
    # with a warning (#210). They were drawn as rows of zeros, which reads as
    # "not expressed".
    row_of = {g: i for i, g in enumerate(all_feats)}
    features = list(dict.fromkeys(name_list(features)))
    missing = [g for g in features if g not in row_of]
    features = [g for g in features if g in row_of]
    assay_name = assay or obj.active_assay
    if not features:
        raise ValueError(
            f"No requested features found in the {layer} layer for the {assay_name} assay."
        )
    if missing:
        # Named last to first, as Seurat names them (it reverses the features
        # before looking them up).
        _warn_user(
            f"The following features were omitted as they were not found in the "
            f"{layer} layer for the {assay_name} assay: "
            f"{', '.join(map(str, reversed(missing)))}")

    groups = _get_groups(obj, group_by)
    at = {c: i for i, c in enumerate(obj.cell_names())}

    if cells is None:
        shown = list(assay_obj.cells())
        strangers = [c for c in shown if c not in at]
        if strangers:
            raise ValueError(
                f"Assay {assay_name!r} has cells the object does not: "
                f"{strangers[:5]}. Create the assay with the object's cell_names."
            )
    else:
        shown = name_list(cells)
        missing = [c for c in shown if c not in at]
        if missing:
            raise KeyError(f"Cells not in object: {missing[:5]}")
    # The groups and their colours, as DoHeatmap makes `group.use` a factor of the
    # drawn cells' values: a factor keeps every level, drawn or not, and the
    # colours run over all of them; any other column has the values drawn (#293).
    drawn = groups[np.array([at[c] for c in shown], dtype=int)]
    values = obj.idents if group_by is None else obj.meta_data[group_by]
    if isinstance(values, pd.Categorical):
        declared = values.categories
    elif isinstance(values.dtype, pd.CategoricalDtype):
        declared = values.cat.categories
    else:
        declared = None
    if declared is not None:
        everything = np.array(sorted(set(ident_names(declared)) | set(drawn)))
        unique = _group_levels(obj, group_by, everything)
    else:
        unique = _group_levels(obj, group_by, drawn)
    # One colour a group, grey for the cells with no label. A longer palette gives its
    # first ones, and a shorter one is filled up from ggplot's, as DoHeatmap does with
    # group.colors.
    n_named = len(unique) - (_MISSING in unique)
    colors = [] if palette is None else name_list(palette)[:n_named]
    colors += _palette(n_named)[len(colors):]
    colors = list(_group_colours(unique, colors).values())

    # DoHeatmap orders the cells by `names(sort(group.use))`, and R's sort of a
    # factor is stable: each group is one block, and within it the cells keep
    # their order, the assay's or the one given in `cells` (#292). It is the same
    # order every call; nothing is drawn at random.
    order = np.argsort([unique.index(groups[at[c]]) for c in shown], kind="stable")
    shown = [shown[i] for i in order]
    absent = [c for c in shown if c not in column]
    if absent:
        # R stops here too, with "subscript out of bounds".
        raise ValueError(
            f"{len(absent)} of the cells to draw are not in layer {layer!r} of assay "
            f"{assay_name!r}, which holds {len(column)} of the object's "
            f"{len(at)} cells: {absent[:5]}. Draw only the assay's cells."
        )
    cell_order = np.array([column[c] for c in shown], dtype=int)
    sorted_groups = groups[np.array([at[c] for c in shown], dtype=int)]

    def _extract(gene):
        row = mat[row_of[gene], :]
        return np.asarray(row.todense()).flatten() if sp.issparse(row) else np.asarray(row).flatten()

    rows = [_extract(g)[cell_order] for g in features]
    # Clipped by layer, and the colour scale spans what is left, as Seurat's
    # SingleRasterMap does; the data layer was clipped at 2.5 as well.
    # Upper bound first, then lower, as MinMax does: with disp_min above disp_max
    # every value ends at disp_min, where np.clip would give disp_max.
    matrix = np.maximum(np.minimum(np.array(rows, dtype=float), disp_max), disp_min)
    vmin, vmax = float(np.nanmin(matrix)), float(np.nanmax(matrix))

    if figsize is None:
        # Wide enough for the cells drawn, not the object's (#293).
        figsize = (max(10, len(shown) / 200), min(14, max(4, len(features) * 0.28)))

    # The colour scale has a column of its own, so that the group bar stays as wide as the
    # cells it names and nothing overlaps when the margins are changed.
    fig = plt.figure(figsize=figsize)
    main, _, side = fig.add_gridspec(1, 3, width_ratios=[0.84, 0.01, 0.15], wspace=0)
    axes = main.subgridspec(2, 1, height_ratios=[0.05, 1], hspace=0.02).subplots()
    scale = fig.add_subplot(side.subgridspec(3, 1, height_ratios=[0.3, 0.4, 0.3], hspace=0)[1])
    scale.set_box_aspect(20)
    scale.set_anchor("W")

    # Top colour bar showing cluster membership
    colour_row = np.array([unique.index(g) for g in sorted_groups])[np.newaxis, :]
    axes[0].imshow(colour_row, aspect="auto",
                   cmap=plt.matplotlib.colors.ListedColormap(colors),
                   vmin=0, vmax=len(unique) - 1, interpolation="none")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    for spine in axes[0].spines.values():
        spine.set_visible(False)

    # Main heatmap
    im = axes[1].imshow(matrix, aspect="auto", cmap="RdBu_r",
                        vmin=vmin, vmax=vmax, interpolation="none")
    axes[1].set_yticks(range(len(features)))
    axes[1].set_yticklabels(
        features,
        fontsize=max(_fs("label") * 0.56, _fs("label") - len(features) // 20),
    )
    axes[1].set_xticks([])

    # Cluster boundary lines + labels inside the colour bar row; the cells are
    # sorted by group, so each group is one run.
    if label:
        boundaries = [0] + [
            i for i in range(1, len(sorted_groups))
            if sorted_groups[i] != sorted_groups[i - 1]
        ] + [len(sorted_groups)]
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            # Separator lines in both the colour bar and the heatmap
            axes[0].axvline(start - 0.5, color="white", linewidth=1.2)
            axes[1].axvline(start - 0.5, color="white", linewidth=0.8)
            # Labels sit inside axes[0] (the colour bar). imshow puts cell i at x = i
            # and its one row at y = 0, so that is the middle of the block.
            axes[0].text((start + end - 1) / 2, 0, sorted_groups[start],
                         ha="center", va="center",
                         fontsize=_fs("tiny"), color="white", fontweight="bold")

    plt.colorbar(im, cax=scale, label="Expression")
    axes[1].set_xlabel("Cells (sorted by cluster)")
    fig.suptitle("Expression Heatmap", fontsize=_fs("suptitle"), fontweight="bold", y=1.0)
    return fig


# ---------------------------------------------------------------------------
# 9. ridge_plot — RidgePlot
# ---------------------------------------------------------------------------

# Rows the tallest curve reaches up, RidgePlot's geom_density_ridges(scale = 4).
_RIDGE_SCALE = 4


def _ridge_curves(values: np.ndarray, members: list[np.ndarray], noise: np.ndarray,
                  log: bool = False) -> dict:
    """``{group: (places, density)}``, the curves Seurat's ``RidgePlot`` draws of one feature.

    ``members`` gives the positions in ``values`` of each group's cells. A group of fewer
    than three cells has no curve, though one of two still counts for the shared bandwidth.
    ``noise`` is a draw of ``rnorm`` for each value. With ``log`` the curves are those of the
    values' logarithms, at places along the values.
    """
    from ._r_random import density_curve

    drawn = np.concatenate(members)
    if np.ptp(values[drawn]) > 0:
        # The noise Seurat adds, from the same draws. It is too small to see, but it is
        # what gives a group with mostly one value a bandwidth of almost nothing.
        values = values + noise / (200 if log else 1e5)
    if log:
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.log10(values)
        members = [own[np.isfinite(values[own])] for own in members]
        drawn = np.concatenate(members)
    widths = [_bw_nrd0(values[own]) for own in members if own.size > 1]
    if not widths:
        return {}
    width = float(np.mean(widths))
    start, stop = values[drawn].min() - 3 * width, values[drawn].max() + 3 * width
    curves = {j: density_curve(values[own], width, start, stop)
              for j, own in enumerate(members) if own.size >= 3}
    return {j: (10 ** xs, ys) for j, (xs, ys) in curves.items()} if log else curves


def _draw_ridges(ax, curves: dict, n: int, colours: list) -> None:
    """Draw ``curves`` on their rows of ``n``, the lower ones in front."""
    # Seurat scales by the mean distance between the rows that have a curve.
    step = np.ptp(list(curves)) / (len(curves) - 1) if len(curves) > 1 else 1.0
    height = _RIDGE_SCALE * step / max((ys.max() for _, ys in curves.values()), default=1.0)
    for j, (xs, ys) in curves.items():
        ys = j + height * ys
        depth = 2 + (n - j) / n                         # over the rows above it
        ax.fill_between(xs, ys, j, color=colours[j], linewidth=0, zorder=depth)
        ax.plot(xs, ys, color="black", linewidth=0.5, zorder=depth)
        ax.set_xlim(xs[0], xs[-1])


@_closes_on_error
def ridge_plot(
    obj,
    features: Union[str, list[str]],
    group_by: Optional[str] = None,
    assay: Optional[str] = None,
    layer: Optional[str] = None,
    ncol: Optional[int] = None,
    figsize: Optional[tuple] = None,
    palette: Optional[list] = None,
    idents: str | float | list | None = None,
    sort: bool | str = False,
    log: bool = False,
    y_max: float | None = None,
    same_y_lims: bool = False,
    stack: bool = False,
    fill_by: str | None = None,
) -> "Figure":
    """Ridgeline (joy) plots of feature expression per group.

    Mirrors R's ``RidgePlot(pbmc, features = c("LYZ", "CD3D"))``.

    The curves are Seurat's. All groups of a panel share one smoothing width, the mean of
    their ``bw.nrd0``, every curve runs out to zero on both sides, and all have one height
    scale, on which the tallest reaches four rows up and lies over the groups above it. A
    group with a sharp peak is therefore the tallest. The width is taken after adding
    Seurat's noise, about 1e-5, so a group in which more than three quarters of the cells
    are 0 brings the shared width down, and a gene that sparse in every group is drawn as
    thin peaks.

    Group labels sit outside the axes, so a panel needs more width than its axes
    alone. The default ``figsize`` allows for that. Passing one that is too small
    makes matplotlib draw the panels over each other instead of erroring, so an
    explicit ``figsize`` is checked and warns if the panels end up colliding.

    A group whose cells all have one value is a narrow peak at that value, and one of
    fewer than three cells has no curve, as in Seurat. ``palette`` gives one colour per
    group, the first to the top one; too few is an error.

    ``idents``, ``sort``, ``log``, ``y_max``, ``same_y_lims``, ``stack`` and ``fill_by`` are
    those of :func:`vln_plot`, on the axis of the values, which here is the x axis. ``sort``
    puts the highest mean at the top, and ``same_y_lims`` gives every panel the same axis.
    """
    plt = _mpl()

    if isinstance(features, str):
        features = [features]

    if stack:
        return _stacked(obj, features, "ridge", group_by, assay, layer, idents, sort, log,
                        same_y_lims, _checked_stack(ncol, y_max, fill_by), palette, figsize)
    # The assay's cells: after merge it may hold only some of the object's (#304).
    held = _cells_of_idents(obj, _assay_cells(obj, assay), idents)
    groups = _get_groups(obj, group_by)[held]
    unique = _group_levels(obj, group_by, groups)
    drawn = _values_to_draw(obj, features, assay, layer, held)
    order_of = [_sorted_levels(unique, groups, *values, sort) for values in drawn]
    if log:
        drawn = [_on_log_axis(f, *values) for f, values in zip(features, drawn)]
    if y_max is not None:
        drawn = [(v, _within(f, v, valued, y_max)) for f, (v, valued) in zip(features, drawn)]
    from ._r_random import RRandom

    noise = RRandom(42).normals(int(held.sum()))        # each panel starts from this seed

    nrow, nc = _subplot_grid(len(features), ncol)
    user_figsize = figsize
    default_figsize = (nc * 5, nrow * max(3, len(unique) * 0.5))
    if figsize is None:
        figsize = default_figsize

    fig, axes = plt.subplots(nrow, nc, figsize=figsize, squeeze=False)
    axes_flat = axes.flatten()

    for i, (feat, (expr, valued)) in enumerate(zip(features, drawn)):
        ax = axes_flat[i]
        colour_of = _group_colours(order_of[i], palette)
        unique = order_of[i][::-1]
        curves = _ridge_curves(expr, [np.flatnonzero((groups == g) & valued) for g in unique],
                               noise, log)
        _draw_ridges(ax, curves, len(unique), [colour_of[g] for g in unique])
        if log:
            ax.set_xscale("log")
        if same_y_lims:
            ax.set_xlim(min(v[kept].min() for v, kept in drawn),
                        max(v[kept].max() for v, kept in drawn) if y_max is None else y_max)
        elif y_max is not None:
            ax.set_xlim(right=y_max)

        ax.set_yticks(range(len(unique)))
        # Row j holds the density for unique[j] (see loop above), so the tick
        # labels must be `unique`, not its reverse.
        ax.set_yticklabels(unique, fontsize=_fs("label"))
        ax.set_xlabel("Expression")
        ax.set_title(feat, fontsize=_fs("title"), fontweight="bold")
        _strip_axes(ax)

    for i in range(len(features), len(axes_flat)):
        axes_flat[i].set_visible(False)

    fig.tight_layout()
    if user_figsize is not None:
        _warn_if_panels_collide(fig, "ridge_plot", default_figsize)
    return fig


def _warn_if_panels_collide(fig, func: str, default_figsize: tuple) -> None:
    """Warn when panels overlap because the requested figure is too small.

    Group labels sit outside the axes, so a ridgeline panel is wider than its
    axes by however long the longest label is. The computed default leaves room
    for that, and a sweep of 162 shapes — up to 12 groups, labels as long as
    "Haematopoietic stem cell", every ncol — finds no collision at it. An
    explicit `figsize` can still be too small for the content, and matplotlib's
    response is to draw the panels on top of each other rather than to complain,
    which is how a figure ends up with one panel's labels printed across its
    neighbour.

    No layout engine fixes this — `constrained_layout` overlaps by slightly more
    here and reports "axes sizes collapsed to zero" — because the space does not
    exist. So say so, with the size that would work, instead of returning a
    figure that silently looks wrong.

    Only called when the caller passed `figsize`; the default path never needs it
    and this costs a draw.
    """
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
    except Exception:  # pragma: no cover - headless backends without a renderer
        return

    inv = fig.transFigure.inverted()
    boxes = [ax.get_tightbbox(renderer).transformed(inv)
             for ax in fig.axes if ax.get_visible()]

    worst = 0.0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 0 and oy > 0:
                worst = max(worst, min(ox, oy))

    # A hair of overlap is just antialiased edges touching; 0.5% of the figure
    # is the point where a label is visibly sitting on the neighbouring panel.
    if worst <= 0.005:
        return

    w, h = (float(v) for v in fig.get_size_inches())
    dw, dh = (round(float(v), 1) for v in default_figsize)
    # Recommend the computed default rather than scaling the caller's size by
    # some function of the overlap. The overlap fraction does not map linearly
    # onto the inches needed, so a scaled guess can still collide — and the
    # default is the one size measured collision-free across the whole sweep.
    _warn_user(
        f"{func}: panels overlap at figsize=({w:.1f}, {h:.1f}) — the group "
        f"labels need more room than this canvas has. Use figsize=({dw}, {dh}), "
        f"omit figsize to get that automatically, or raise ncol.")


# ---------------------------------------------------------------------------
# dot_plot — DotPlot
# ---------------------------------------------------------------------------

def _dot_plot_data(obj, features, group_by, assay, layer, scale, col_min, col_max,
                   idents=None, split_by=None, cluster_idents=False):
    """The numbers ``DotPlot`` draws (#208), per feature (rows) and group (columns).

    As Seurat 6.0.1's ``DotPlot`` computes them from the ``data`` layer: the
    average is ``mean(expm1(x))`` over the group's cells, the values being
    log-normalised, and the colour is ``log1p`` of that average, z-scored
    across the groups (``scale``, R's ``scale``: the SD with ``n - 1``) and
    clipped to ``col_min`` / ``col_max``. A group whose average is NaN stays NaN and
    is left out of the mean and the SD, as R's ``scale`` leaves it. A feature whose
    average is the same in every group has no z-score: R's is NaN, and so is this. The
    fraction
    expressing is the share of cells above 0. With one group there is nothing
    to scale across, and Seurat leaves the values unscaled with a warning; so
    does this. Seurat's ``DotPlot`` reads only ``data``; any other layer
    (``counts``, ``scale.data``) is not log-normalised, so its values are
    averaged as they are and the colour is that average.

    With ``split_by`` a group is one identity in one condition, ``"identity_condition"``.

    Returns the group levels, the averages, the fractions, the colour values,
    whether they were scaled and, for each group, its condition (or ``None``). A colour value can be infinite or NaN, as in
    R: ``expm1`` of a metadata column such as ``nFeature_RNA`` overflows.
    """
    # The assay's cells: after merge it may hold only some of the object's, and
    # a group with none of them is not drawn, as in Seurat (#304).
    held = _cells_of_idents(obj, _assay_cells(obj, assay), idents)
    split_of: list = []
    if split_by is not None:
        cells = np.array(obj.cell_names(), dtype=object)
        kept, conditions, split_of = _split_levels(obj, split_by, list(cells[held]))
        held[np.flatnonzero(held)[~kept]] = False
    groups = _get_groups(obj, group_by)[held]
    unique = _group_levels(obj, group_by, groups)
    if split_by is not None:
        both = [(f"{g}_{c}", c) for g in unique for c in split_of]
        groups = np.array([f"{g}_{c}" for g, c in zip(groups, conditions)], dtype=object)
        present = set(groups)
        unique = [name for name, _ in both if name in present]
        split_of = [c for name, c in both if name in present]

    # Seurat undoes a log1p whichever layer it falls back to.
    logged = layer in (None, "data")
    _warn_name_clash(obj, features, assay or obj.active_assay)
    layers = _layers_to_draw(obj, features, assay, layer)

    # A v5 layer may hold fewer cells than its assay. A cell it lacks has no value
    # of any of its features, and when no feature has a value there (a metadata
    # column has one in every cell), Seurat's FetchData leaves the cell out and
    # its DotPlot stops ("replacement has 10 rows, data has 6"). So does this.
    valued = np.zeros(int(held.sum()), dtype=bool)
    for feat in features:
        valued |= _feature_held(obj, feat, assay, layers[feat])[held]
    if not valued.all():
        name = assay or obj.active_assay
        layer = layers[features[0]]
        raise ValueError(
            f"dot_plot: layer {layer or 'data'!r} of assay {name!r} holds "
            f"{int(valued.sum())} of the assay's {len(valued)} cells, and the others "
            f"have no value of any feature asked for; Seurat's DotPlot stops there "
            f"too. Plot the layer's cells: "
            f"obj.subset(cells=obj.assays[{name!r}].cells({layer or 'data'!r}))."
        )

    avg = np.zeros((len(features), len(unique)))
    pct = np.zeros((len(features), len(unique)))
    with np.errstate(over="ignore", invalid="ignore"):
        for fi, feat in enumerate(features):
            # A cell the layer lacks is NaN here, as it is NA in R.
            expr = _get_expression(obj, feat, assay, layers[feat])[held]
            for gi, g in enumerate(unique):
                cell_vals = expr[groups == g]
                if cell_vals.size == 0:
                    continue
                avg[fi, gi] = (np.expm1(cell_vals) if logged else cell_vals).mean()
                pct[fi, gi] = float((cell_vals > 0).mean())

    if cluster_idents and len(unique) > 1:
        from ._r_hclust import hclust_complete

        with np.errstate(divide="ignore", invalid="ignore"):
            known = avg.T - avg.T.mean(axis=0)
            order = hclust_complete(known / np.sqrt((known ** 2).sum(axis=0)
                                                    / (len(unique) - 1)))[1]
        unique, avg, pct = [unique[i] for i in order], avg[:, order], pct[:, order]
        split_of = [split_of[i] for i in order] if split_of else []
    if len(unique) == 1:
        _warn_user("Only one identity present, the expression values will be not scaled")
        scale = False
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        color_vals = np.log1p(avg) if logged else avg.copy()
        if scale:
            for row in color_vals:
                known = row[~np.isnan(row)]
                if known.size < 2 or np.ptp(known) == 0:
                    # Every group the same: R's scale divides by an SD of 0 and gives NaN.
                    # Compared exactly, as the mean of equal numbers need not be exact.
                    row[:] = np.nan
                else:
                    row[:] = np.clip((row - known.mean()) / known.std(ddof=1), col_min, col_max)
    return unique, avg, pct, color_vals, scale, split_of


def _split_dot_colours(values: np.ndarray, split_of: list, cols) -> np.ndarray:
    """Each dot's colour with ``split_by``: from grey to its condition's in 20 steps (Seurat)."""
    from matplotlib.colors import to_hex, to_rgb

    conditions = list(dict.fromkeys(split_of))
    of = dict(zip(sorted(conditions, key=split_of.index), cols))
    finite = values[np.isfinite(values)]
    out = np.full(values.shape, _NA_COLOUR, dtype=object)
    if not finite.size:
        return out
    # R's cut(breaks = 20): bins of one width, closed on the right.
    lo, hi = float(finite.min()), float(finite.max())
    inner = np.linspace(lo, hi, 21)[1:-1]
    grey = np.array(to_rgb("#BEBEBE"))
    for gi, condition in enumerate(split_of):
        full = np.array(to_rgb(_r_colour(of[condition])))
        for fi in range(values.shape[0]):
            if np.isfinite(values[fi, gi]):
                step = int(np.searchsorted(inner, values[fi, gi], side="left"))
                mixed = np.round(255 * grey) + (np.round(255 * full) - np.round(255 * grey)) * step / 19
                out[fi, gi] = to_hex(tuple(np.floor(mixed + 0.5) / 255))
    return out


@_closes_on_error
def dot_plot(
    obj,
    features: Union[str, list[str]],
    group_by: Optional[str] = None,
    assay: Optional[str] = None,
    layer: str | None = None,
    cols: tuple = ("lightgrey", "blue"),
    col_min: float = -2.5,
    col_max: float = 2.5,
    dot_min: float = 0.0,
    dot_scale: float = 6.0,
    scale: bool = True,
    figsize: Optional[tuple] = None,
    idents: str | float | list | None = None,
    split_by: str | None = None,
    cluster_idents: bool = False,
    scale_min: float | None = 0,
    scale_max: float | None = 100,
) -> "Figure":
    """Dot plot of feature expression across groups.

    Mirrors R's ``DotPlot(pbmc, features = c("LYZ", "CD3D"))``. For each
    (feature, group) the **dot size** encodes the fraction of cells in the group
    expressing the feature (value > 0) and the **colour** encodes the average
    expression, computed as Seurat computes it: the mean of ``expm1`` of the
    log-normalised values, then ``log1p`` of that mean, z-scored across the
    groups when ``scale=True``. The colour bar spans every value computed (the
    dots ``dot_min`` hides included), as ggplot's does in Seurat's plot, and a
    value that is not finite, such as ``expm1`` of ``nFeature_RNA``, or a
    feature equal in every group when scaled, is drawn grey, as there. Seurat
    reads only the ``data`` layer; with another layer the values are averaged as
    they are, since they are not log-normalised.

    Parameters
    ----------
    features : gene name(s) to plot (x-axis).
    group_by : metadata column for grouping (default: active idents, y-axis). A
               categorical column is drawn in its category order, as R draws a factor's levels.
    scale    : z-score each feature's average expression across groups. With one
               group nothing is scaled, and Seurat's warning says so either way.
    col_min/col_max : limits the scaled values are clipped to.
    dot_min  : minimum fraction-expressing to draw a dot.
    dot_scale: scaling factor for dot area.
    idents   : draw only the cells with these active identities; the colours are then
               scaled over these.
    split_by : metadata column: a row for each identity in each of its values, coloured from
               grey to that value's colour in ``cols``, which needs one for each, in their order. Cells
               with no value there are left out, with a warning.
    cluster_idents : put the groups beside those they resemble, by hierarchical clustering
               of their averages.
    scale_min/scale_max : the percentages drawn as no dot and as the largest; one beyond is
               drawn as the end. By default 0 and 100, so that a size means the same in every
               plot. ``None`` takes the smallest or largest in the plot, Seurat's default.
    """
    plt = _mpl()
    import matplotlib as mpl

    if isinstance(features, str):
        features = [features]

    unique, _avg, pct, color_vals, scale, split_of = _dot_plot_data(
        obj, features, group_by, assay, layer, scale, col_min, col_max, idents, split_by,
        cluster_idents)
    if split_by is not None and len(cols) < len(set(split_of)):
        raise ValueError(f"cols needs a colour for each of the {len(set(split_of))} values of "
                         f"{split_by!r}, and has {len(cols)}.")
    of_split = _split_dot_colours(color_vals, split_of, cols) if split_by is not None else None
    shown = np.where(pct < dot_min, np.nan, pct)
    if not np.isfinite(shown).any():
        shown = pct
    smallest = float(np.nanmin(shown)) if scale_min is None else scale_min / 100
    largest = float(np.nanmax(shown)) if scale_max is None else scale_max / 100
    if largest < smallest:
        raise ValueError(f"scale_max ({scale_max!r}) is below scale_min ({scale_min!r}).")

    def area(frac: float) -> float:
        """The size of a dot, its radius rising evenly from none at ``smallest``."""
        share = (min(max(frac, smallest), largest) - smallest) / (largest - smallest) \
            if largest > smallest else 0.5
        return (share * dot_scale) ** 2 * np.pi
    # ggplot's colour scale spans every finite value computed, the dots that
    # dot_min hides and the 0 % ones included; a value that is not finite is
    # drawn grey50, its na.value. With no range at all, ggplot puts the value
    # at the middle of the ramp.
    finite = np.isfinite(color_vals)
    if finite.any():
        vmin, vmax = float(color_vals[finite].min()), float(color_vals[finite].max())
    else:
        vmin = vmax = 0.0
    if vmax == vmin:
        vmin, vmax = vmin - 1.0, vmax + 1.0

    cmap = mpl.colors.LinearSegmentedColormap.from_list("dotplot", list(cols))
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

    if figsize is None:
        figsize = (max(5, 0.7 * len(features) + 2), max(3, 0.5 * len(unique) + 1.5))
    fig, ax = plt.subplots(figsize=figsize)

    for fi in range(len(features)):
        for gi in range(len(unique)):
            frac = pct[fi, gi]
            if frac < dot_min or frac == 0:
                continue
            value = color_vals[fi, gi]
            ax.scatter(
                fi, gi, s=area(frac),
                c=[of_split[fi, gi] if of_split is not None
                   else cmap(norm(value)) if np.isfinite(value) else "#7F7F7F"],
                edgecolors="black", linewidths=0.3, zorder=3,
            )

    ax.set_xticks(range(len(features)))
    ax.set_xticklabels(features, rotation=90, fontsize=_fs("label"))
    ax.set_yticks(range(len(unique)))
    ax.set_yticklabels(unique, fontsize=_fs("label"))
    ax.set_xlim(-0.5, len(features) - 0.5)
    ax.set_ylim(-0.5, len(unique) - 0.5)
    ax.set_axisbelow(True)
    ax.grid(True, color="0.9", linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # Colour bar (average expression) and a size legend (% expressed).
    if of_split is None:                    # split, each value of split_by has a ramp of its own
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, shrink=0.4, pad=0.02, aspect=12)
        cbar.set_label("Average expression" + (" (scaled)" if scale else ""), fontsize=_fs("small"))

    keys = (0.25, 0.5, 0.75, 1.0) if (smallest, largest) == (0, 1) else tuple(
        np.linspace(smallest, largest, 5)[1:]) if largest > smallest else (largest,)
    for frac in keys:
        ax.scatter([], [], s=area(frac), c="grey",
                   edgecolors="black", linewidths=0.3, label=f"{int(frac * 100)}%")
    ax.legend(title="% expressed", bbox_to_anchor=(1.22, 0.0), loc="lower left",
              labelspacing=1.2, frameon=False, fontsize=_fs("small"), title_fontsize=_fs("small"))

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Spatial plots — ImageDimPlot / ImageFeaturePlot
# ---------------------------------------------------------------------------

@_closes_on_error
def image_dim_plot(
    obj,
    group_by: Optional[str] = None,
    image: Optional[Union[str, list]] = None,
    size: float = 1.0,
    cols: Optional[dict] = None,
    ncol: Optional[int] = None,
    flip_y: bool = True,
    figsize: Optional[tuple] = None,
    raster: Optional[bool] = None,
) -> "Figure":
    """Plot cell centroids in physical space, coloured by a grouping variable.

    Matplotlib equivalent of Seurat's ``ImageDimPlot`` — drawn directly from
    centroids (``obj.get_tissue_coordinates``), so it is immune to the
    ggplot2-4.x blank-render issue. One panel per image.

    Parameters
    ----------
    group_by : metadata column (default: active idents) for point colour. Cells with no
               label are drawn grey and come last in the legend.
    image    : image name(s) to draw (default: all).
    cols     : optional ``{group: colour}`` mapping.
    flip_y   : invert the y-axis so images match Seurat's orientation.
    raster   : draw the points as a raster layer instead of vector paths.
               ``None`` (default) rasterises above 100,000 points.
    """
    plt = _mpl()
    coords = obj.get_tissue_coordinates(image)
    if coords.empty:
        raise ValueError("Object has no spatial coordinates to plot.")

    labels = _get_groups(obj, group_by)
    lab_by_cell = dict(zip(obj.cell_names(), labels))
    coords = coords.assign(group=coords["cell"].map(lab_by_cell))
    coords = coords[coords["group"].notna()]               # cells the object lacks

    images = list(dict.fromkeys(coords["image"]))
    uniq = _group_levels(obj, group_by, coords["group"].unique())
    if cols is None:
        cols = _group_colours(uniq)

    nrow, ncol = _subplot_grid(len(images), ncol)
    if figsize is None:
        figsize = (5 * ncol, 4.5 * nrow)
    # Constrained, so the legend beside the panels gets the width it needs.
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False,
                             layout="constrained")
    axes_flat = axes.ravel()

    for ax, img in zip(axes_flat, images):
        d = coords[coords["image"] == img]
        for g, dd in d.groupby("group"):
            ax.scatter(dd["x"], dd["y"], s=size, c=[cols.get(g, "grey")],
                       rasterized=_should_raster(raster, len(coords)),
                       label=g, linewidths=0)
        ax.set_title(str(img), fontsize=_fs("label"), fontweight="bold")
        ax.set_aspect("equal")
        ax.axis("off")
        if flip_y:
            ax.invert_yaxis()
    for ax in axes_flat[len(images):]:
        ax.axis("off")

    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=6,
                          markerfacecolor=cols.get(g, "grey"), markeredgewidth=0)
               for g in uniq]
    # Outside the panels, where ggplot2 puts Seurat's legend. The fixed 12% strip
    # this had was narrower than a legend of cell-type names, which then lay
    # over the tissue: 4,151 cells in the Xenium tutorial's figure.
    _legend_of(fig, handles, uniq, title=group_by or "ident", loc="outside right center",
               fontsize=_fs("small"), title_fontsize=_fs("small"), frameon=False)
    return fig


@_closes_on_error
def image_feature_plot(
    obj,
    feature: str,
    image: Optional[Union[str, list]] = None,
    size: float = 1.0,
    cmap: str = "viridis",
    assay: Optional[str] = None,
    layer: Optional[str] = None,
    ncol: Optional[int] = None,
    flip_y: bool = True,
    figsize: Optional[tuple] = None,
    raster: Optional[bool] = None,
    min_cutoff: float | str | None = None,
    max_cutoff: float | str | None = None,
) -> "Figure":
    """Plot cell centroids in physical space, coloured by a feature's expression.

    Matplotlib equivalent of Seurat's ``ImageFeaturePlot``. One panel per image,
    each with its own colour scale, as in Seurat (``scale = "feature"``): it spans
    the values of that image's cells once clipped to the cutoffs, so the same
    colour can mean different values in two panels.

    A cell whose value is NaN is left out, with Seurat's warning. An image whose
    cells all have one value, once clipped, gets Seurat's "All cells have the same
    value" warning; as in Seurat it is drawn in the bottom colour when that value
    is 0 and in the middle one otherwise. An infinite value no cutoff clips is
    drawn dark grey and left out of the scale.

    Parameters
    ----------
    raster     : draw the points as a raster layer instead of vector paths.
                 ``None`` (default) rasterises above 100,000 points.
    min_cutoff : values below this are drawn in the bottom colour. A number, or a
                 quantile such as ``"q05"``, taken over every cell of the object
                 that expresses the feature (values above zero). Default: the
                 feature's minimum, not 0.
    max_cutoff : values above this are drawn in the top colour; a number or a
                 quantile. Default: the feature's maximum.
    """
    plt = _mpl()
    coords = obj.get_tissue_coordinates(image)
    if coords.empty:
        raise ValueError("Object has no spatial coordinates to plot.")

    _warn_name_clash(obj, [feature], assay or obj.active_assay)
    layer = _layers_to_draw(obj, [feature], assay, layer)[feature]
    expr = _get_expression(obj, feature, assay, layer)
    # Seurat's ImageFeaturePlot (#278): the cutoffs come from every cell of the
    # object, the limits of the scale from the clipped values of each image.
    expr = np.asarray(expr, dtype=float)
    missing = np.isnan(expr)
    if missing.all():
        raise ValueError(f"No cells left to plot: {feature!r} is missing in every cell.")
    if missing.any():
        _warn_user(f"Removing {int(missing.sum())} cells missing data for vars requested")
    clipped = _clip_to_cutoffs(expr, min_cutoff, max_cutoff)
    drawn = {c: v for c, v, m in zip(obj.cell_names(), clipped, missing) if not m}

    images = list(dict.fromkeys(coords["image"]))
    coords = coords[coords["cell"].isin(drawn)]
    coords = coords.assign(val=coords["cell"].map(drawn).astype(float))
    nrow, ncol = _subplot_grid(len(images), ncol)
    if figsize is None:
        figsize = (5 * ncol, 4.5 * nrow)
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False)
    axes_flat = axes.ravel()
    colours = _cmap_with_na(cmap)

    for ax, img in zip(axes_flat, images):
        d = coords[coords["image"] == img]
        values = d["val"].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 0.0)
        vmin, vmax = _colour_limits(lo, hi)
        if finite.size and lo == hi:
            _warn_user(f"All cells have the same value ({lo:.15g}) of \u201c{feature}\u201d")
            if lo == 0:
                # Seurat gives a constant 0 a scale of its first colour alone, and
                # here, unlike in FeaturePlot, nothing replaces it. (Where another
                # cell of the image is missing, Seurat counts the NA as a second
                # value: no warning, and the middle colour. That is not copied.)
                vmin, vmax = 0.0, 1.0
        sc = ax.scatter(d["x"], d["y"], s=size, c=values, cmap=colours,
                        vmin=vmin, vmax=vmax, linewidths=0, plotnonfinite=True,
                        rasterized=_should_raster(raster, len(coords)))
        ax.set_title(str(img), fontsize=_fs("label"), fontweight="bold")
        ax.set_aspect("equal")
        ax.axis("off")
        if flip_y:
            ax.invert_yaxis()
        if finite.size:
            fig.colorbar(sc, ax=[ax], shrink=0.5, label=feature)
    for ax in axes_flat[len(images):]:
        ax.axis("off")
    return fig


# ---------------------------------------------------------------------------
# Visium tissue-image plots — SpatialDimPlot / SpatialFeaturePlot
# ---------------------------------------------------------------------------

def _resolve_fovs(obj, image: Optional[Union[str, list]] = None) -> dict:
    """The requested image slots, in order, as a ``{name: fov}`` dict."""
    images = getattr(obj, "images", None) or {}
    if not images:
        raise ValueError("Object has no spatial images to plot.")
    if image is None:
        names = list(images)
    elif isinstance(image, str):
        names = [image]
    else:
        names = list(image)
    missing = [n for n in names if n not in images]
    if missing:
        raise KeyError(
            f"No such image(s): {missing}. Available: {list(images)}."
        )
    return {n: images[n] for n in names}


def _boundary_radius(fov) -> Optional[float]:
    """The spot radius a FOV draws at: its own, else its centroids'."""
    from .spatial.centroids import Centroids

    r = fov.radius()
    if r is not None:
        return r
    boundaries = getattr(fov, "boundaries", None) or {}
    default = boundaries.get(fov.default_boundary()) if boundaries else None
    return next((b.radius() for b in (default, *boundaries.values())
                 if isinstance(b, Centroids)), None)


def _spatial_panel(obj, name: str, fov, resolution: Optional[str]):
    """Draw-space coordinates, spot radius and background image for one FOV.

    A ``VisiumV2`` carrying a tissue photo reports its coordinates in
    full-resolution pixels, so they are scaled into the image's own pixel space
    here. Any other FOV has no image; its coordinates are used as they stand. So are
    those of a photo with no scale factor (no ``scalefactors_json.json``, or one that
    lacks this resolution's): where the spots lie on it is not known, and drawn at
    full-resolution coordinates they fell outside it.

    One point a cell, its centroid, even when the default boundary is a segmentation:
    every corner of every cell was drawn as a spot.

    The radius comes from the FOV's *centroids*, not from the FOV — which
    is where R keeps it too: ``Radius()`` on a v5 ``FOV`` is ``NULL`` and it is
    the ``Centroids`` underneath that carries the number. Reading it off the FOV
    always returned ``None``, so every non-Visium slide silently drew fixed-size
    dots instead of true-to-scale spots.
    """
    from .spatial.analysis import _centroid_coordinates

    img = fov.get_image()
    if img is not None and resolution is not None and resolution != fov.image_resolution:
        # An image slot holds one photo. Scaled for the other one, the spots landed
        # elsewhere on this one.
        raise ValueError(
            f"Image {name!r} holds the {fov.image_resolution!r} photo, not {resolution!r}. "
            f"Leave resolution out, or load that photo with "
            f"load_visium(path, image_resolution={resolution!r})."
        )
    coords = _centroid_coordinates(obj, name)
    factor = np.nan if img is None or fov.scale_factors is None else fov.scale_factor()
    if not np.isfinite(factor):
        return coords, _boundary_radius(fov), None
    coords = coords.assign(x=coords["x"].astype(float) * factor,
                           y=coords["y"].astype(float) * factor)
    return coords, fov.spot_radius(), img


def _spot_collection(ax, coords, radius: Optional[float], pt_size_factor: float):
    """Spots as true-to-scale circles, or None when the spot size is unknown."""
    if radius is None or not np.isfinite(radius) or radius <= 0:
        return None
    from matplotlib.collections import EllipseCollection

    d = 2.0 * float(radius) * pt_size_factor
    offsets = np.column_stack([
        coords["x"].to_numpy(dtype=float),
        coords["y"].to_numpy(dtype=float),
    ])
    return EllipseCollection(
        widths=d, heights=d, angles=0.0, units="xy",
        offsets=offsets, offset_transform=ax.transData, linewidths=0.0,
    )


def _spatial_limits(ax, coords, radius: Optional[float], img, crop: bool) -> None:
    """Frame the panel, always with y increasing downward (image convention)."""
    if img is not None and not crop:
        h, w = img.shape[:2]
        ax.set_xlim(-0.5, w - 0.5)
        ax.set_ylim(h - 0.5, -0.5)
        return
    x = coords["x"].to_numpy(dtype=float)
    y = coords["y"].to_numpy(dtype=float)
    pad = (radius or 0.0) + 0.02 * max(float(np.ptp(x)), float(np.ptp(y)), 1.0)
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.set_ylim(y.max() + pad, y.min() - pad)


@_closes_on_error
def spatial_dim_plot(
    obj,
    group_by: Optional[str] = None,
    image: Optional[Union[str, list]] = None,
    cols: Optional[dict] = None,
    pt_size_factor: float = 1.6,
    size: float = 12.0,
    alpha: float = 1.0,
    image_alpha: float = 1.0,
    resolution: Optional[str] = None,
    crop: bool = True,
    ncol: Optional[int] = None,
    figsize: Optional[tuple] = None,
    raster: Optional[bool] = None,
) -> "Figure":
    """Plot spots on the tissue image, coloured by a grouping variable.

    Matplotlib equivalent of Seurat's ``SpatialDimPlot``. Each panel draws the
    H&E photo held by a :class:`~truecell.spatial.visium.VisiumV2` image and
    overlays the spots at their true diameter. An image slot with no photo (a
    plain ``FOV``, or a Visium bundle loaded with ``image=False``), or whose photo has
    no scale factor to place the spots on it, degrades to a bare scatter of the same
    spots — the plot still works, it just has no tissue underneath.

    Parameters
    ----------
    group_by : metadata column (default: active idents) for spot colour. Spots with no
               label are drawn grey and come last in the legend.
    image    : image name(s) to draw (default: all).
    cols     : optional ``{group: colour}`` mapping.
    pt_size_factor : scales the spots relative to their real diameter, as in
        Seurat. ``size`` (a plain scatter point size) applies instead when the image's
        spots have no radius.
    image_alpha : opacity of the tissue photo — drop it to make spots pop.
    resolution : ``"hires"`` / ``"lowres"``, the photo expected. An image holds only the
        one it was loaded with, ``load_visium(image_resolution=)``, so the other raises
        ``ValueError``.
    crop     : zoom to the spots rather than showing the whole slide.
    raster   : draw the points as a raster layer instead of vector paths.
               ``None`` (default) rasterises above 100,000 points.
    """
    plt = _mpl()
    fovs = _resolve_fovs(obj, image)

    labels = _get_groups(obj, group_by)
    lab_by_cell = dict(zip(obj.cell_names(), [str(v) for v in labels]))

    panels = {}
    for name, fov in fovs.items():
        coords, radius, img = _spatial_panel(obj, name, fov, resolution)
        coords = coords.assign(group=[lab_by_cell.get(c) for c in coords.index])
        coords = coords[coords["group"].notna()]
        if not coords.empty:
            panels[name] = (coords, radius, img)
    if not panels:
        raise ValueError("No spots left to plot: the images share no cells with the object.")

    uniq = _group_levels(obj, group_by, np.concatenate(
        [coords["group"].unique() for coords, _, _ in panels.values()]))
    if cols is None:
        cols = _group_colours(uniq)

    nrow, ncol = _subplot_grid(len(panels), ncol)
    if figsize is None:
        figsize = (5 * ncol, 4.5 * nrow)
    # Constrained, so the legend beside the panels gets the width it needs.
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False,
                             layout="constrained")
    axes_flat = axes.ravel()

    for ax, (name, (coords, radius, img)) in zip(axes_flat, panels.items()):
        if img is not None:
            ax.imshow(img, alpha=image_alpha)
        face = [cols.get(g, "grey") for g in coords["group"]]
        coll = _spot_collection(ax, coords, radius, pt_size_factor)
        if coll is None:
            ax.scatter(coords["x"], coords["y"], s=size, c=face,
                       rasterized=_should_raster(raster, len(coords)),
                       alpha=alpha, linewidths=0)
        else:
            coll.set_facecolor(face)
            coll.set_alpha(alpha)
            ax.add_collection(coll)
        _spatial_limits(ax, coords, radius, img, crop)
        ax.set_title(str(name), fontsize=_fs("label"), fontweight="bold")
        ax.set_aspect("equal")
        ax.axis("off")
    for ax in axes_flat[len(panels):]:
        ax.axis("off")

    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=6,
                          markerfacecolor=cols.get(g, "grey"), markeredgewidth=0)
               for g in uniq]
    # Outside the panels, where ggplot2 puts Seurat's legend. The fixed 12% strip
    # this had was narrower than a legend of long group names, which then lay
    # over the spots.
    _legend_of(fig, handles, uniq, title=group_by or "ident", loc="outside right center",
               fontsize=_fs("small"), title_fontsize=_fs("small"), frameon=False)
    return fig


@_closes_on_error
def spatial_feature_plot(
    obj,
    feature: str,
    image: Optional[Union[str, list]] = None,
    cmap: str = "viridis",
    pt_size_factor: float = 1.6,
    size: float = 12.0,
    alpha: float = 1.0,
    image_alpha: float = 1.0,
    assay: Optional[str] = None,
    layer: Optional[str] = None,
    resolution: Optional[str] = None,
    crop: bool = True,
    ncol: Optional[int] = None,
    figsize: Optional[tuple] = None,
    raster: Optional[bool] = None,
    min_cutoff: float | str | None = None,
    max_cutoff: float | str | None = None,
) -> "Figure":
    """Plot spots on the tissue image, coloured by a feature's expression.

    Matplotlib equivalent of Seurat's ``SpatialFeaturePlot``. Behaves exactly
    like :func:`spatial_dim_plot` — same tissue background, same true-to-scale
    spots, same fallback when no image is stored — but colours the spots by a
    continuous value.

    As in Seurat (``keep.scale = "feature"``), the values are clipped to the
    cutoffs, and each panel's colour scale runs from the lowest value of its own
    spots to the highest value of all the spots drawn.

    A panel whose spots all have the highest value, such as one of a feature with a
    single value, 0 included, is drawn in the middle colour, as in Seurat. A spot
    whose value is NaN, or infinite with no cutoff to clip it, is drawn dark grey
    and left out of the scale.

    Parameters
    ----------
    raster     : draw the points as a raster layer instead of vector paths.
                 ``None`` (default) rasterises above 100,000 points.
    min_cutoff : values below this are drawn in the bottom colour. A number, or a
                 quantile such as ``"q05"``, taken over the spots drawn that express
                 the feature (values above zero). Default: the feature's minimum,
                 not 0.
    max_cutoff : values above this are drawn in the top colour; a number or a
                 quantile. Default: the feature's maximum.
    """
    plt = _mpl()
    fovs = _resolve_fovs(obj, image)

    _warn_name_clash(obj, [feature], assay or obj.active_assay)
    expr = _get_expression(obj, feature, assay, layer)
    expr_by_cell = dict(zip(obj.cell_names(), np.asarray(expr, dtype=float)))

    panels = {}
    for name, fov in fovs.items():
        coords, radius, img = _spatial_panel(obj, name, fov, resolution)
        coords = coords[coords.index.isin(expr_by_cell)]
        if not coords.empty:
            panels[name] = (coords, radius, img)
    if not panels:
        raise ValueError("No spots left to plot: the images share no cells with the object.")

    # Seurat's SpatialPlot (#278): cutoffs, and the top of the scale, from every spot
    # drawn; the bottom of the scale from each panel.
    spots = list(dict.fromkeys(c for coords, _, _ in panels.values() for c in coords.index))
    values = np.array([expr_by_cell[c] for c in spots])
    clipped = _clip_to_cutoffs(values, min_cutoff, max_cutoff)
    clipped_by_cell = dict(zip(spots, clipped))
    finite = clipped[np.isfinite(clipped)]
    top = float(finite.max()) if finite.size else 0.0
    before = values[np.isfinite(values)]
    if finite.size and finite.min() == top and before.size and before.min() < before.max():
        # Seurat says nothing here, but one colour for a feature that varies should
        # not go unexplained.
        _warn_user(
            f"spatial_feature_plot: min_cutoff={min_cutoff!r} and max_cutoff={max_cutoff!r} "
            f"clip every value of {feature!r} to {top:.3g}, so all spots have one colour.")
    colours = _cmap_with_na(cmap)

    nrow, ncol = _subplot_grid(len(panels), ncol)
    if figsize is None:
        figsize = (5 * ncol, 4.5 * nrow)
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False)
    axes_flat = axes.ravel()

    for ax, (name, (coords, radius, img)) in zip(axes_flat, panels.items()):
        if img is not None:
            ax.imshow(img, alpha=image_alpha)
        v = np.array([clipped_by_cell[c] for c in coords.index])
        in_scale = v[np.isfinite(v)]
        vmin, vmax = _colour_limits(float(in_scale.min()) if in_scale.size else top, top)
        coll = _spot_collection(ax, coords, radius, pt_size_factor)
        if coll is None:
            mappable = ax.scatter(coords["x"], coords["y"], s=size, c=v, cmap=colours,
                                  rasterized=_should_raster(raster, len(coords)),
                                  vmin=vmin, vmax=vmax, alpha=alpha, linewidths=0,
                                  plotnonfinite=True)
        else:
            coll.set_array(v)
            coll.set_cmap(colours)
            coll.set_clim(vmin, vmax)
            coll.set_alpha(alpha)
            ax.add_collection(coll)
            mappable = coll
        _spatial_limits(ax, coords, radius, img, crop)
        ax.set_title(str(name), fontsize=_fs("label"), fontweight="bold")
        ax.set_aspect("equal")
        ax.axis("off")
        if in_scale.size:
            fig.colorbar(mappable, ax=[ax], shrink=0.5, label=feature)
    for ax in axes_flat[len(panels):]:
        ax.axis("off")

    return fig


# ---------------------------------------------------------------------------
# Mixscape — PlotPerturbScore / MixscapeHeatmap
# ---------------------------------------------------------------------------

def _density_between(values: np.ndarray, start: float, stop: float) -> tuple:
    """R's ``density(values)``, bandwidth ``bw.nrd0``, at 512 places from ``start`` to ``stop``."""
    from ._r_random import density_curve

    return density_curve(values, _bw_nrd0(values), start, stop)


def _mixscape_scores(obj, target_gene_ident: str, assay: str) -> pd.DataFrame:
    """The stored perturbation-score frame for one target gene.

    R reads this from ``Tool(object, slot = "RunMixscape")``; :func:`run_mixscape`
    keeps the same frame under ``obj.misc["mixscape"][assay]["genes"][gene]``.
    """
    store = obj.misc.get("mixscape", {}).get(assay)
    if store is None:
        raise KeyError(
            f"No mixscape results for assay {assay!r}. Run run_mixscape(obj, "
            f"assay={assay!r}) first."
        )
    genes = store["genes"]
    if target_gene_ident not in genes:
        raise KeyError(
            f"{target_gene_ident!r} is not a target gene in this screen. "
            f"Available: {sorted(genes)}"
        )
    scores = genes[target_gene_ident].get("scores")
    if scores is None:
        raise ValueError(
            f"No perturbation score stored for {target_gene_ident!r} — its cells "
            "were called NP without a mixture fit (too few cells, or too few DE "
            "genes), so there is no score axis to plot."
        )
    return scores


@_closes_on_error
def plot_perturb_score(
    obj,
    target_gene_ident: str,
    target_gene_class: str = "gene",
    mixscape_class: str = "mixscape_class",
    col: str = "orange2",
    split_by: Optional[str] = None,
    before_mixscape: bool = False,
    prtb_type: str = "KO",
    assay: str = "PRTB",
    seed: int = 0,
    figsize: Optional[tuple] = None,
) -> "Figure":
    """Density of one target gene's perturbation scores (Seurat's ``PlotPerturbScore``).

    Mirrors ``PlotPerturbScore(object, target.gene.ident = "IFNGR2",
    target.gene.class = "gene", mixscape.class = "mixscape_class")``. This is the
    diagnostic that shows *why* mixscape split a guide the way it did: the score
    is each cell's projection onto the gene's perturbation axis, and the plot
    overlays the NT control density against the guide's own. A guide with a real
    effect is bimodal — one lobe sitting on the NT curve (the escapers) and one
    shifted away from it (the knockouts) — which is exactly the structure the
    mixture model is asked to find.

    Two views, per R's ``before.mixscape``:

    * ``before_mixscape=False`` (default) — colour by ``mixscape_class``, i.e.
      *after* the call: NT, ``"<gene> NP"``, and ``"<gene> KO"`` get their own
      curves, so you see where mixscape actually drew the line.
    * ``before_mixscape=True`` — colour by the raw guide label only, the view you
      would have had without mixscape: NT against the whole guide population.

    Cells are also drawn as a jittered strip — controls above the axis, the target
    gene below — so single-cell density is visible where the curves overlap.

    Parameters
    ----------
    target_gene_ident : the target gene to plot (must be one mixscape tested).
    target_gene_class : metadata column of per-cell guide class (default ``"gene"``).
    mixscape_class    : metadata column of mixscape classifications.
    col               : colour for the target gene / knockout class. Controls and
                        non-perturbed cells are fixed greys, as in R.
    split_by          : metadata column to facet on, for screens spanning more
                        than one cell type. Cells with no value there are left out,
                        with a warning.
    before_mixscape   : colour by raw guide label instead of the mixscape call.
    prtb_type         : perturbation label used by :func:`run_mixscape` (``"KO"``).
    assay             : perturbation-signature assay the scores were stored under.
    seed              : random state for the jitter strip (determinism).

    Returns
    -------
    matplotlib Figure
    """
    plt = _mpl()

    target_gene_ident = ident_name(target_gene_ident)
    scores = _mixscape_scores(obj, target_gene_ident, assay)
    pvec = scores["pvec"].to_numpy(dtype=float)
    cells = list(scores.index)
    # R indexes this column *by name* — `prtb_score[, target.gene.class]`, whose
    # default "gene" is `RunMixscape`'s default `labels`. Fall back to position
    # when the name is absent, because `run_mixscape(labels=...)` names the
    # column after whatever was passed and R would simply fail there; the frame
    # is always `["pvec", <labels>]`, so column 1 is the guide either way.
    if target_gene_class in scores.columns:
        guide_col = target_gene_class
    elif len(scores.columns) > 1:
        guide_col = scores.columns[1]
    else:
        raise KeyError(
            f"No guide-label column in the stored perturbation scores: wanted "
            f"{target_gene_class!r}, found {list(scores.columns)}. Pass "
            f"target_gene_class= the `labels` column run_mixscape was given."
        )
    guide = scores[guide_col].astype(str).to_numpy()

    nt_labels = sorted(set(guide) - {target_gene_ident})
    nt_name = nt_labels[0] if nt_labels else "NT"

    col = _r_colour(col)
    if before_mixscape:
        classes = [nt_name, target_gene_ident]
        colours = {nt_name: _r_colour("grey49"), target_gene_ident: col}
        group = guide
    else:
        if mixscape_class not in obj.meta_data.columns:
            raise KeyError(
                f"Column {mixscape_class!r} not in meta_data — run run_mixscape "
                "first, or pass before_mixscape=True."
            )
        group = obj.meta_data[mixscape_class].reindex(cells).astype(str).to_numpy()
        ko_name = f"{target_gene_ident} {prtb_type}"
        np_name = f"{target_gene_ident} NP"
        classes = [nt_name, np_name, ko_name]
        colours = {
            nt_name: _r_colour("grey49"),
            np_name: _r_colour("grey79"),
            ko_name: col,
        }

    if split_by is None:
        facets = [(None, np.arange(len(cells)))]
    else:
        kept, split_vals, levels = _split_levels(obj, split_by, cells)
        drawn = np.flatnonzero(kept)
        facets = [(lvl, drawn[split_vals == lvl]) for lvl in levels]

    nrow, ncol = _subplot_grid(len(facets))
    if figsize is None:
        figsize = (5.5 * ncol, 4.0 * nrow)
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False, sharex=True, sharey=True)
    axes_flat = axes.ravel()
    rng = np.random.default_rng(seed)

    everyone = np.concatenate([idx for _, idx in facets])
    ends = float(pvec[everyone].min()), float(pvec[everyone].max())

    def curves_of(idx) -> list:
        """R's ``density`` of each class of two cells or more, over the range of all cells."""
        out = []
        for cls in classes:
            vals = pvec[idx][group[idx] == cls]
            if vals.size >= 2:
                out.append((cls, *_density_between(vals, *ends)))
        return out

    # The peak of the curves without split_by sets the band the jitter strip occupies,
    # mirroring R's read of the built panel's y-range, with ggplot's 5 % of room.
    top = max((float(dens.max()) for *_, dens in curves_of(np.arange(len(cells)))), default=0.0) or 1.0
    band = 1.05 * top / 10.0

    for ax, (level, idx) in zip(axes_flat, facets):
        sub_p, sub_g = pvec[idx], group[idx]
        for cls, grid, dens in curves_of(idx):
            ax.plot(grid, dens, color=colours[cls], linewidth=1.5, label=cls)
        for cls in classes:
            vals = sub_p[sub_g == cls]
            if vals.size == 0:
                continue
            # Controls sit above the axis, the target gene's cells below.
            if cls == nt_name:
                y = rng.uniform(0.001, band, size=vals.size)
            else:
                y = rng.uniform(-band, 0.0, size=vals.size)
            ax.scatter(vals, y, color=colours[cls], s=1.0, linewidths=0)

        ax.axhline(0.0, color="black", linewidth=0.5)
        ax.set_xlabel("perturbation score")
        ax.set_ylabel("Cell density")
        if level is not None:
            ax.set_title(str(level), fontsize=_fs("title"))
        _strip_axes(ax)
        ax.legend(frameon=False, fontsize=_fs("label"))

    for ax in axes_flat[len(facets):]:
        ax.axis("off")

    fig.suptitle(f"Perturbation score — {target_gene_ident}",
                 fontsize=_fs("suptitle"), fontweight="bold")
    fig.tight_layout()
    return fig


@_closes_on_error
def mixscape_heatmap(
    obj,
    ident_1: str | float | list,
    ident_2: str | float | list | None = None,
    balanced: bool = True,
    logfc_threshold: float = 0.25,
    assay: str = "RNA",
    max_genes: int = 100,
    test_use: str = "wilcox",
    max_cells_group: Optional[int] = None,
    order_by_prob: bool = True,
    mixscape_class: str = "mixscape_class",
    prtb_type: str = "KO",
    fc_name: str = "avg_log2FC",
    pval_cutoff: float = 0.05,
    seed: int = 0,
    **kwargs,
) -> "Figure":
    """DE heatmap with cells ordered by knockout probability (``MixscapeHeatmap``).

    Mirrors ``MixscapeHeatmap(object, ident.1 = "NT", ident.2 = "IFNGR2 KO",
    balanced = TRUE, max.genes = 20)``. Where :func:`plot_perturb_score` shows the
    one-dimensional score mixscape split on, this shows the genes underneath it:
    the DE genes between the two classes, each class one block, as
    :func:`do_heatmap` sorts the cells by group, and its cells ordered
    left-to-right by their knockout posterior within it. A clean screen shows the
    expression block turning on in step with the probability, the escapers at the
    low-probability end of a class still looking like control.

    ``ident_1`` / ``ident_2`` are ``mixscape_class`` levels (e.g. ``"NT"``,
    ``"IFNGR2 KO"``, ``"IFNGR2 NP"``), which :func:`run_mixscape` also leaves as
    the active identity.

    Parameters
    ----------
    ident_1, ident_2 : the two classes to contrast (``ident_2=None`` → all others),
                       by name; a number stands for its name, as in
                       :func:`find_markers`.
    balanced         : take up to ``max_genes`` genes from *each* direction of the
                       fold change; otherwise only up-regulated ones.
    max_genes        : cap on DE genes per direction.
    max_cells_group  : downsample each class to this many cells.
    order_by_prob    : order each class's cells by ``<mixscape_class>_p_<type>``,
                       highest first. If False, they are shuffled within each
                       class (as R does).
    mixscape_class   : metadata column of mixscape classifications; also names the
                       posterior column read for the ordering.
    prtb_type        : perturbation label used by :func:`run_mixscape` (``"KO"``).
    fc_name          : fold-change column in the DE table (``"avg_log2FC"``).
    seed             : random state for downsampling / shuffling (determinism).
    **kwargs         : forwarded to :func:`do_heatmap`.

    Returns
    -------
    matplotlib Figure
    """
    from .markers import find_markers
    from .preprocessing import scale_data

    if mixscape_class not in obj.meta_data.columns:
        raise KeyError(
            f"Column {mixscape_class!r} not in meta_data — run run_mixscape first."
        )

    # find_markers resolves ident_1/ident_2 against the active identity, so drive
    # the DE off the mixscape classes — restored afterwards.
    names_1 = ident_names(ident_1)
    names_2 = None if ident_2 is None else ident_names(ident_2)
    saved_ident = obj.idents
    obj.idents = obj.meta_data[mixscape_class]
    try:
        markers = find_markers(
            obj,
            ident_1=names_1,
            ident_2=names_2,
            assay=assay,
            test_use=test_use,
            only_pos=False,
            logfc_threshold=logfc_threshold,
        )
    finally:
        obj.idents = saved_ident

    if markers.empty or fc_name not in markers.columns:
        raise ValueError(
            f"No DE genes between {ident_1!r} and {ident_2 or 'the rest'!r}; "
            "nothing to plot."
        )

    sig = markers[markers["p_val"] < pval_cutoff]
    pos = list(sig.index[sig[fc_name] > logfc_threshold])[:max_genes]
    neg = list(sig.index[sig[fc_name] < -logfc_threshold])[:max_genes] if balanced else []
    marker_list = pos + neg
    if not marker_list:
        raise ValueError(
            f"No DE genes passed p_val < {pval_cutoff} and "
            f"|{fc_name}| > {logfc_threshold}; nothing to plot."
        )

    idents = names_1 + (names_2 or [])
    klass = pd.Series(ident_labels(obj.meta_data[mixscape_class]), index=obj.meta_data.index)
    in_1 = klass.isin(names_1)
    if names_2 is None:
        keep = list(obj.meta_data.index[in_1])
        keep += list(obj.meta_data.index[~in_1])
    else:
        keep = list(obj.meta_data.index[klass.isin(idents)])
    if not keep:
        raise ValueError(f"No cells in classes {idents}.")

    sub = obj.subset(cells=keep)
    rng = np.random.default_rng(seed)

    if max_cells_group is not None:
        sub_klass = _group_text(sub.meta_data[mixscape_class])
        picked: list[str] = []
        for lvl in sorted(set(sub_klass)):
            lvl_cells = list(sub.meta_data.index[sub_klass == lvl])
            if len(lvl_cells) > max_cells_group:
                lvl_cells = list(rng.choice(lvl_cells, max_cells_group, replace=False))
            picked += lvl_cells
        sub = sub.subset(cells=picked)

    # The classes are the identities in R, and its subset drops the ones left without
    # a cell, so they take no colour.
    klass_column = sub.meta_data[mixscape_class]
    if isinstance(klass_column.dtype, pd.CategoricalDtype):
        sub.meta_data[mixscape_class] = klass_column.cat.remove_unused_categories()

    scale_data(sub, features=marker_list, assay=assay)

    if order_by_prob:
        p_col = f"{mixscape_class}_p_{prtb_type.lower()}"
        if p_col not in sub.meta_data.columns:
            raise KeyError(
                f"Posterior column {p_col!r} not in meta_data — run run_mixscape "
                f"with prtb_type={prtb_type!r}, or pass order_by_prob=False."
            )
        # NT cells carry no posterior; R initialises the column to 0, so they sort
        # to the low-probability end rather than dropping out.
        probs = sub.meta_data[p_col].to_numpy(dtype=float)
        probs = np.nan_to_num(probs, nan=0.0)
        order = np.argsort(-probs, kind="stable")
    else:
        order = rng.permutation(len(sub.cell_names()))
    ordered_cells = [sub.cell_names()[i] for i in order]

    return do_heatmap(
        sub,
        features=marker_list,
        group_by=mixscape_class,
        assay=assay,
        cells=ordered_cells,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    "vln_plot",
    "feature_plot",
    "dim_plot",
    "elbow_plot",
    "feature_scatter",
    "variable_feature_plot",
    "viz_dim_loadings",
    "dim_heatmap",
    "do_heatmap",
    "ridge_plot",
    "dot_plot",
    "image_dim_plot",
    "image_feature_plot",
    "spatial_dim_plot",
    "spatial_feature_plot",
    "plot_perturb_score",
    "mixscape_heatmap",
]
