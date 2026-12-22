"""Every Python example on the API pages runs as printed (#259).

`docs/api/generics.md` showed `g.layer_data(pbmc, "counts")`, which raised
NotImplementedError. The blocks of a page run in order and share their names, as a
reader would run them, on a small object called ``pbmc``.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import truecell as tc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from run_docs_snippet import python_blocks

PAGES = {page.name: python_blocks(page.read_text(encoding="utf-8"))
         for page in sorted((ROOT / "docs" / "api").glob("*.md"))}


@pytest.fixture
def pbmc():
    rng = np.random.default_rng(0)
    genes = ["MS4A1", "LYZ", *(f"g{i}" for i in range(58))]
    obj = tc.create_truecell_object(sp.csc_matrix(rng.poisson(1.5, (60, 80)).astype(float)),
                                    feature_names=genes, cell_names=[f"c{i}" for i in range(80)])
    tc.normalize_data(obj)
    tc.find_variable_features(obj, nfeatures=40)
    tc.scale_data(obj)
    tc.run_pca(obj, n_pcs=5)
    obj.reductions["umap"] = tc.DimReduc(obj.embeddings("pca", [0, 1]), obj.cell_names(),
                                         assay_used="RNA", key="umap_")
    return obj


def test_the_pages_with_examples_are_found():
    assert {name for name, blocks in PAGES.items() if blocks} >= {"generics.md", "plotting.md"}


@pytest.mark.parametrize("name", [name for name, blocks in PAGES.items() if blocks])
def test_the_examples_run(name, pbmc, tmp_path, monkeypatch):
    if name == "plotting.md":
        pytest.importorskip("matplotlib").use("Agg")
    monkeypatch.chdir(tmp_path)                        # an example may save a figure
    names = {"pbmc": pbmc}
    try:
        for first_line, code in PAGES[name]:
            # an error names the page and its line
            page = str(ROOT / "docs" / "api" / name)
            exec(compile("\n" * (first_line - 1) + code, page, "exec"), names)  # noqa: S102 - running the page is the point
    finally:
        if name == "plotting.md":
            tc.reset_theme()
            sys.modules["matplotlib.pyplot"].close("all")
