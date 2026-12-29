"""The awkward object of tests/data/make_core_calls_r_reference.R, and tables compared with R's."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

import truecell as tc
from truecell.io import read_10x

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "core_calls_r_reference.json").read_text())


def awkward():
    """One empty cell, one gene no cell has, one that is 2 in every other cell, a type of 3
    cells, and a batch column whose second level has a fifth of the cells."""
    counts, genes, cells = read_10x(DATA / "transfer")
    meta = pd.read_csv(DATA / "transfer" / "metadata.csv", index_col=0)
    counts = pd.DataFrame(np.asarray(counts.todense()), index=genes, columns=cells)[list(meta.index)]
    given = R["input"]
    counts.loc[given["constant_gene"]] = 2
    counts[given["empty_cell"]] = 0
    counts.loc[given["absent_gene"]] = 0
    meta.loc[given["rare_cells"], "type"] = "rare"
    meta["batch"] = np.where(np.arange(1, len(meta) + 1) % 5 == 0, "b2", "b1")
    obj = tc.create_truecell_object(sp.csc_matrix(counts.to_numpy(float)), feature_names=list(counts.index),
                                    cell_names=list(counts.columns), meta_data=meta[["type", "batch"]])
    obj.idents = obj.meta_data["type"]
    tc.normalize_data(obj)
    return obj


def without_labels(obj):
    """A copy in which some cells have no type."""
    out = obj.subset(cells=obj.cell_names())
    kind = out.meta_data["type"].astype(object)
    kind[R["input"]["no_label"]] = np.nan
    out.meta_data["type"] = kind
    out.idents = kind
    return out


def table(stored) -> pd.DataFrame:
    """A table R wrote. jsonlite writes R's NA as null, and Inf as text."""
    return pd.DataFrame(stored["values"], index=stored["rows"], columns=stored["columns"]).astype(float)


def log10_p(p):
    return np.log10(np.clip(np.asarray(p, float), 1e-308, None))


def same_markers(ours, stored, gap=1e-9, order=True):
    """A marker table against Seurat's, the p-values on a log10 scale."""
    want = table(stored)
    if order:
        assert list(ours.index) == list(want.index)
    assert set(ours.index) == set(want.index) and list(ours.columns) == list(want.columns)
    ours = ours.loc[want.index]
    for column in want.columns:
        if "p_val" in column or column == "max_pval":
            np.testing.assert_allclose(log10_p(ours[column]), log10_p(want[column]), atol=gap, err_msg=column)
        else:
            np.testing.assert_allclose(ours[column].astype(float), want[column], rtol=1e-9, atol=1e-10,
                                       err_msg=column)
