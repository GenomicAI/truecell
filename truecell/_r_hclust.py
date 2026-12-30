"""The order R's ``hclust`` puts rows in, for the plots that sort by similarity."""
from __future__ import annotations

import numpy as np


def r_dist(rows: np.ndarray) -> np.ndarray:
    """``dist(rows)``: Euclidean, in condensed form. A pair of rows is compared over the
    columns both have, scaled up for those left out, as R treats ``NA``."""
    rows = np.asarray(rows, dtype=float)
    out = []
    for i in range(len(rows) - 1):
        gap = (rows[i + 1:] - rows[i]) ** 2
        held = np.isfinite(gap)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = held.sum(axis=1) / gap.shape[1]
            out.append(np.sqrt(np.where(held, gap, 0).sum(axis=1) / share))
    return np.concatenate(out) if out else np.empty(0)


def hclust_complete(rows: np.ndarray) -> tuple[list[tuple[int, int]], list[int]]:
    """``(merges, order)`` of ``hclust(dist(rows))``, complete linkage.

    A merge joins two parts, each a row number, or ``n + k`` for what merge ``k`` made. As in
    R, a row comes before a cluster, and of two alike the earlier one comes first.
    """
    from scipy.cluster.hierarchy import linkage

    distances = r_dist(rows)
    if not np.isfinite(distances).all():
        raise ValueError("The groups cannot be sorted by similarity: two have no value in common.")
    n = len(rows)
    if n < 2:
        return [], list(range(n))
    merges = [tuple(sorted((int(a), int(b)))) for a, b, *_ in linkage(distances, "complete")]
    parts = [[i] for i in range(n)]
    for a, b in merges:                          # rows are numbered below clusters
        parts.append(parts[a] + parts[b])
    return merges, parts[-1]                     # type: ignore[return-value]
