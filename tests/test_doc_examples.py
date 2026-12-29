"""Every Python example in the README, the docs and the skills runs, or binds (#216).

The examples are what people and agents copy. A skill renamed the identities with
`...`, a page used `truecell` without importing it, and nothing failed, because no
test ran them.

A page's blocks run in order and share their names, as a reader would run them, on
small made-up data; `PAGES` holds what each page expects to find already there. The
pages of `docs/api` have their own test, `test_api_page_examples.py`.

Not run, and why:

- a statement that uses a package truecell does not depend on (`ABSENT`). The
  truecell calls in it still have their arguments bound to the real signatures;
- the guided tour's code cells and the vignettes' blocks, which are about real
  datasets. Their calls are bound here; `test_tutorial_smoke.py` runs the tour and
  the vignettes' scripts on the datasets;
- `reference/api-map.md`, which holds signatures, not examples:
  `test_api_map_signatures.py` compares those with the code.
"""
import ast
import builtins
import copy
import gzip
import importlib
import inspect
import json
import os
import re
import shutil
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.io as sio
import scipy.sparse as sp
from test_api_page_examples import ROOT, python_blocks

import truecell
from truecell import generics

BUNDLES = ROOT / "tests" / "data" / "loaders"
TOUR = ROOT / "tutorials" / "truecell_guided_tour.ipynb"
API_MAP = "skills/truecell/reference/api-map.md"
OBJECT_MODEL = "skills/truecell/reference/object-model.md"

#: Packages the recipes hand an object to. truecell neither needs nor installs them.
ABSENT = {"scanpy", "spatialdata", "geopandas", "shapely"}

# `run_docs_snippet.python_blocks` sees blocks that start at the margin and say
# ```python and no more. The quickstart's are indented, inside its Python / R tabs, and
# a fence may also be written ```py, ~~~python, ```python title="x.py" or ```{.python}.
_FENCE = r"(?:`{3,}|~{3,}) *\{? *\.?(?:python3?|py)(?!\w)"
_BLOCK = re.compile(rf"^(?P<indent> *)(?=(?P<fence>`+|~+)){_FENCE}[^\n]*\n"
                    r"(?P<code>.*?)^(?P=indent)(?P=fence)[ \t]*$", re.MULTILINE | re.DOTALL)


def blocks_of(text: str) -> list[tuple[int, str]]:
    """Each python block of a page, dedented, with the line its code starts on."""
    return [(text.count("\n", 0, m.start("code")) + 1, textwrap.dedent(m["code"]))
            for m in _BLOCK.finditer(text)]


# ---------------------------------------------------------------------------
# The data the examples run on
# ---------------------------------------------------------------------------

MARKERS = {"T": ["CD3D", "IL7R", "CCR7", "CD8A"],
           "Mono": ["LYZ", "S100A8", "FCN1", "CD14"],
           "B": ["MS4A1", "CD79A", "Slc17a7"],
           "Astrocyte": ["NKG7", "GNLY", "Hpca", "PPBP"]}
SHARED = ["IFNGR2", "STAT1", "MT-ND1", "MT-CO1", "RPS3", "RPL5"]
PROTEINS = ["CD3", "CD4", "CD8", "CD19", *(f"CD{i}" for i in range(100, 121))]
HASHTAGS = ["HTO-A", "HTO-B", "HTO-C"]


def matrix(n_cells=240, seed=0):
    """Counts with four planted cell types: (counts, genes, cells, the types)."""
    rng = np.random.default_rng(seed)
    genes = [g for names in MARKERS.values() for g in names] + SHARED
    genes += [f"GENE{i}" for i in range(360 - len(genes))]
    types_ = np.array(list(MARKERS))[np.arange(n_cells) % len(MARKERS)]
    rate = np.tile(rng.uniform(0.8, 3.0, len(genes))[:, None], n_cells)
    for t, (name, named) in enumerate(MARKERS.items()):
        up = [genes.index(g) for g in named] + list(range(40 + 25 * t, 65 + 25 * t))
        rate[np.ix_(up, np.flatnonzero(types_ == name))] *= 5
    rate[[genes.index("MT-ND1"), genes.index("MT-CO1")]] = 4.0
    counts = sp.csc_matrix(rng.poisson(rate * rng.uniform(0.8, 1.25, n_cells)).astype(float))
    cells = ["".join("ACGT"[(i * 7919 + 13 * seed) // 4 ** k % 4] for k in range(12)) + "-1"
             for i in range(n_cells)]
    assert len(set(cells)) == n_cells
    return counts, genes, cells, types_


def study(n_cells=240, seed=0, assay="RNA", analysed=True):
    """An object with the metadata the examples name, taken through the workflow."""
    counts, genes, cells, types_ = matrix(n_cells, seed)
    obj = truecell.create_truecell_object(counts, assay=assay, feature_names=genes, cell_names=cells)
    i = np.arange(n_cells)
    obj.meta_data["cell_type"] = obj.meta_data["celltype"] = types_
    donor = i // 4 % 8
    obj.meta_data["donor"] = [f"d{d}" for d in donor]
    obj.meta_data["condition"] = np.where(donor < 4, "ctrl", "stim")
    obj.meta_data["batch"] = np.where(donor % 2, "b1", "b2")
    obj.meta_data["replicate"] = np.where(donor % 2, "r1", "r2")
    truecell.percentage_feature_set(obj, pattern=r"^MT-", col_name="percent.mt")
    if analysed:
        truecell.normalize_data(obj)
        truecell.find_variable_features(obj)
        truecell.scale_data(obj, features=obj.feature_names())
        truecell.run_pca(obj, n_pcs=50)
        truecell.find_neighbors(obj)
        truecell.find_clusters(obj)
        truecell.run_umap(obj, dims=range(10))
    return obj


def add_proteins(obj):
    """An ADT assay with a PCA, `apca`."""
    obj.assays["ADT"] = truecell.create_assay5_object(
        counts=protein_counts(obj), feature_names=PROTEINS, cell_names=obj.cell_names(), key="adt_")
    truecell.normalize_data(obj, assay="ADT", normalization_method="CLR", margin=2)
    return obj


def protein_counts(obj):
    rng = np.random.default_rng(1)
    kind = pd.Categorical(obj.meta_data["cell_type"]).codes
    rate = np.where(np.arange(len(PROTEINS))[:, None] % 4 == kind, 60.0, 4.0)
    return sp.csc_matrix(rng.poisson(rate).astype(float))


def hashtag_counts(obj):
    rng = np.random.default_rng(2)
    tag = np.arange(len(obj)) % len(HASHTAGS)
    rate = np.where(np.arange(len(HASHTAGS))[:, None] == tag, 200.0, 5.0)
    rate[(tag[:8] + 1) % len(HASHTAGS), np.arange(8)] = 200.0            # a few doublets
    return sp.csc_matrix(rng.poisson(rate).astype(float))


def add_guides(obj):
    """A `gene` column of guides, two of which change twenty genes in most of their cells."""
    rng = np.random.default_rng(3)
    guide = np.array(["NT", "IFNGR2", "STAT1"])[np.arange(len(obj)) // 4 % 3]
    obj.meta_data["gene"] = guide
    rna = obj.assays["RNA"]
    counts = rna.layers["counts"].toarray()
    for g, name in enumerate(["IFNGR2", "STAT1"]):
        hit = np.flatnonzero((guide == name) & (rng.random(len(obj)) < 0.8))
        rows = np.arange(200 + 30 * g, 220 + 30 * g)
        counts[np.ix_(rows, hit)] = rng.poisson(12, (20, len(hit)))
    rna.set_layer_data("counts", sp.csc_matrix(counts))
    truecell.normalize_data(obj)
    truecell.scale_data(obj, features=obj.feature_names())
    return obj


def add_space(obj, image="fov"):
    rng = np.random.default_rng(4)
    xy = pd.DataFrame(rng.uniform(0, 400, (len(obj), 2)), columns=["x", "y"])
    xy["cell"] = obj.cell_names()
    obj.images[image] = truecell.create_fov(xy, radius=5.0, assay=obj.active_assay)
    return obj


def on_a_slide(obj):
    """The object's cells as the spots of one Visium slide, `slice1`."""
    from truecell.spatial.visium import ScaleFactors, VisiumV2
    fov = add_space(copy.deepcopy(obj)).images["fov"]
    obj.images["slice1"] = VisiumV2(
        boundaries=fov.boundaries, assay=obj.active_assay, key="slice1_",
        image=np.random.default_rng(5).random((100, 100, 3)),
        scale_factors=ScaleFactors(spot=20.0, fiducial=30.0, hires=0.5, lowres=0.25))
    return obj


def write_10x(folder, counts, genes, cells, gz=False):
    folder.mkdir(parents=True)
    sio.mmwrite(folder / "matrix.mtx", sp.coo_matrix(counts.astype(int)))
    third = "\tGene Expression" if gz else ""
    name = "features.tsv" if gz else "genes.tsv"
    (folder / name).write_text("".join(f"ENSG{i}\t{g}{third}\n" for i, g in enumerate(genes)))
    (folder / "barcodes.tsv").write_text("".join(f"{c}\n" for c in cells))
    if gz:
        for file in list(folder.iterdir()):
            (folder / (file.name + ".gz")).write_bytes(gzip.compress(file.read_bytes()))
            file.unlink()


def write_section(folder):
    """One folder all four spatial loaders can read, each finding its own platform's files."""
    for bundle in ("xenium_csv", "cosmx", "merscope"):
        shutil.copytree(BUNDLES / bundle, folder, dirs_exist_ok=True)
    counts, genes, cells, _ = matrix(48)
    write_10x(folder / "filtered_feature_bc_matrix", counts, genes, cells, gz=True)
    spatial = folder / "spatial"
    spatial.mkdir()
    pd.DataFrame({"barcode": cells, "in_tissue": 1, "row": range(48), "col": range(48),
                  "y": np.linspace(10, 380, 48), "x": np.linspace(380, 10, 48)}
                 ).to_csv(spatial / "tissue_positions_list.csv", header=False, index=False)
    (spatial / "scalefactors_json.json").write_text(json.dumps({
        "spot_diameter_fullres": 20.0, "tissue_hires_scalef": 0.5,
        "fiducial_diameter_fullres": 30.0, "tissue_lowres_scalef": 0.25}))
    sys.modules["matplotlib.pyplot"].imsave(spatial / "tissue_lowres_image.png",
                                            np.random.default_rng(6).random((100, 100, 3)))
    return folder


# ---------------------------------------------------------------------------
# What each page expects to find
# ---------------------------------------------------------------------------

Names = dict


@dataclass
class Page:
    #: the names a reader would have when the first block starts
    start: Callable[[], Names] = dict
    #: text of a statement -> what a reader would do first (the page says so in words)
    before: dict[str, Callable[[Names], None]] = field(default_factory=dict)
    #: text of a block that is an alternative, so it runs on copies
    aside: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()


def _set(**makers):
    def hook(names):
        names.update({name: make() for name, make in makers.items()})
    return hook


def _skill(make=dict):
    """The task skills follow the `truecell` one, whose blocks import the package."""
    return lambda: {"truecell": truecell, **make()}


def _pbmc():
    return {"pbmc": study()}


def _obj():
    return {"obj": study()}


def _two_sct_samples(names):
    for i, name in enumerate(("ctrl", "stim")):
        sample = study(80, seed=i + 1)
        truecell.sctransform(sample)
        sample.idents = np.where(sample.meta_data["cell_type"] == "T", "0", "1")
        names[name] = sample


def _readme():
    counts, genes, cells, _ = matrix()
    return {"counts": counts, "genes": genes, "cells": cells,
            "top_marker_genes": ["LYZ", "MS4A1", "CD3D"]}


def _study_columns(names):
    columns = study(analysed=False).meta_data
    for column in ("cell_type", "donor", "condition"):
        names["pbmc"].meta_data[column] = columns[column]


def _reference_and_query():
    names = {"ref": study(seed=1), "query": study(seed=2)}
    names["ref"].meta_data["celltype"] = names["ref"].meta_data["cell_type"]
    return names


def _multimodal():
    obj = study()
    return {"obj": obj, "adt_counts": protein_counts(obj), "proteins": PROTEINS,
            "hto_counts": hashtag_counts(obj), "hashtags": HASHTAGS}


def _plotting():
    obj = add_guides(add_proteins(study()))
    truecell.calc_perturb_sig(obj)
    truecell.run_mixscape(obj)
    obj.idents = obj.meta_data["seurat_clusters"]
    add_space(obj)
    genes = ["LYZ", "MS4A1", "CD3D"]
    return {"obj": obj, "canonical_markers": genes, "genes": genes,
            "markers": truecell.find_all_markers(obj)}


def _cluster_the_sketch(names):
    sketch = names["sketch"]
    truecell.scale_data(sketch)
    truecell.run_pca(sketch, n_pcs=10)
    truecell.find_neighbors(sketch)
    truecell.find_clusters(sketch)


def _saving():
    obj = study()
    truecell.sctransform(obj)
    truecell.run_pca(obj, n_pcs=10)
    return {"obj": obj}


def _spatial_study(names):
    names["obj"] = on_a_slide(add_space(study(assay="Xenium")))
    names["coords_df"] = names["obj"].images["fov"].get_tissue_coordinates().assign(
        fov_column=lambda d: np.where(d["x"] < 200, "left", "right"))
    square = np.array([[0, 0], [0, 4], [4, 4], [4, 0]])
    names["polygon_df"] = pd.concat(
        [pd.DataFrame(square + 10 * i, columns=["x", "y"]).assign(cell=f"c{i}") for i in range(3)])


def _with_antibodies(names):
    """The page's next bundle holds genes and antibodies, one of them named like a gene."""
    bundle = Path("section_with_antibodies")
    shutil.copytree(names["path"], bundle)
    table = bundle / "filtered_feature_bc_matrix" / "features.tsv.gz"
    rows = gzip.decompress(table.read_bytes()).decode().splitlines()
    rows[-3:] = [f"{name}\t{name}\tAntibody Capture" for name in ("CD8A", "CD4", "CD19")]
    table.write_bytes(gzip.compress(("\n".join(rows) + "\n").encode()))
    names["path"] = bundle


def _polygons(names):
    coords = names["obj"].images["fov"].get_tissue_coordinates().reset_index(drop=True)
    names["obj"].images["fov"].boundaries["segmentation"] = truecell.create_segmentation(
        pd.concat([coords.assign(x=coords["x"] + dx, y=coords["y"] + dy)
                   for dx, dy in ((0, 0), (0, 4), (4, 4), (4, 0))]))


def _only_image(image):
    """The page's next plots are of one platform, and its object has that image alone."""
    def hook(names):
        obj = names["obj"]
        (on_a_slide if image == "slice1" else add_space)(obj)
        obj.images = {image: obj.images[image]}
    return hook


def _tour():
    """`obj` can be any of the tour's datasets: it has what each of them has."""
    names = _reference_and_query()
    obj = add_guides(add_proteins(study(400)))
    obj.assays["HTO"] = truecell.create_assay5_object(
        counts=hashtag_counts(obj), feature_names=HASHTAGS, cell_names=obj.cell_names(), key="hto_")
    truecell.scale_data(obj, assay="ADT", features=PROTEINS)
    truecell.run_pca(obj, assay="ADT", reduction_name="apca", reduction_key="apca_", n_pcs=18,
                     features=PROTEINS)
    return {**names, "obj": obj, "counts": matrix()[0]}


def _a_whole_section(names):
    """The bundle on disk has a handful of cells, too few for niches."""
    names["obj"] = add_space(study(assay="Xenium"))


PAGES = {
    "README.md": Page(_readme, before={
        "pbmc = create_truecell_object(": lambda names: names.update(counts=matrix()[0]),
        "conserved = find_conserved_markers(": _study_columns,
        "merged = ctrl.merge(stim": _two_sct_samples,
    }, needs=("matplotlib", "pydeseq2")),
    "docs/index.md": Page(),
    "docs/quickstart.md": Page(),
    "docs/saving.md": Page(_saving, aside=('as_anndata(obj).write_h5ad("pbmc.h5ad")',), needs=("anndata",)),
    "docs/troubleshooting.md": Page(),
    "docs/interop.md": Page(lambda: {"obj": add_space(study()), "path": Path("section")}, before={
        "truecell.normalize_data(obj)": _set(obj=lambda: truecell.load_visium("section")),
        "radius = next(iter(obj.images": _set(obj=lambda: add_space(study())),
        'segmentation = obj.images["fov"]': _polygons,
        'slide = obj.images["slice1"]': _set(obj=lambda: on_a_slide(study())),
    }, needs=("anndata", "matplotlib")),
    "skills/truecell/SKILL.md": Page(_skill(_pbmc)),
    OBJECT_MODEL: Page(_skill(_obj), before={
        'sub = obj.subset(cells=list_of_barcodes)': lambda names: names.update(
            list_of_barcodes=names["obj"].cell_names()[:50], gene_list=["LYZ", "MS4A1"]),
    }, needs=("anndata",)),
    "skills/truecell-workflow/SKILL.md": Page(before={
        "merged = ctrl.merge(stim": _two_sct_samples,
        "fig = truecell.dot_plot(obj, canonical_markers)":
            _set(canonical_markers=lambda: ["LYZ", "MS4A1"]),
    }, aside=('truecell.sctransform(obj, vst_flavor="v2")',
              'truecell.sctransform(obj, sample_col="orig.ident")',
              'truecell.sctransform(obj, keep_zeros=True)',
              'truecell.sctransform(obj, vars_to_regress=["percent.mt"])')),
    "skills/truecell-differential-expression/SKILL.md": Page(_skill(_obj), before={
        "merged = a.merge(b": lambda names: (
            _two_sct_samples(names), names.update(a=names["ctrl"], b=names["stim"])),
        'truecell.find_markers(obj, "stim", "ctrl", group_by="condition", subset_ident="1")':
            lambda names: setattr(names["obj"], "idents", names["obj"].meta_data["seurat_clusters"]),
        'truecell.find_markers(obj, ident_1="1", min_pct':
            lambda names: setattr(names["obj"], "idents", names["obj"].meta_data["seurat_clusters"]),
        'truecell.find_markers(obj, ident_1="stim"':
            lambda names: setattr(names["obj"], "idents", names["obj"].meta_data["condition"]),
        'conserved = truecell.find_conserved_markers(obj, ident_1="1", grouping_var="condition")':
            lambda names: setattr(names["obj"], "idents", names["obj"].meta_data["seurat_clusters"]),
    }, needs=("pydeseq2",)),
    "skills/truecell-integration/SKILL.md": Page(_reference_and_query, before={
        "reduction=\"cca\", dims=30": lambda names: names.update(
            {f"obj_{ab}": names["obj"].subset(
                cells=[c for c in names["obj"].cell_names() if c.startswith(batch)])
             for ab, batch in (("a", "ref"), ("b", "query"))}),
        "anchors = truecell.find_transfer_anchors(": lambda names: names.update(qry=names["query"]),
    }, needs=("harmonypy",)),
    "skills/truecell-multimodal/SKILL.md": Page(_multimodal, before={
        "truecell.calc_perturb_sig(obj, assay=": _set(obj=lambda: add_guides(study())),
    }),
    "skills/truecell-spatial/SKILL.md": Page(lambda: {"path": Path("section")}, before={
        "obj = truecell.load_visium(path, separate_assays=True)": _with_antibodies,
        "obj.image_names()": _spatial_study,
        "d = truecell.nearest_neighbor_distance(": _only_image("fov"),
        "fig = truecell.spatial_dim_plot(": _only_image("slice1"),
    }, needs=("anndata",)),
    "skills/truecell-at-scale/SKILL.md": Page(
        lambda: {**_obj(), "hvg": [f"GENE{i}" for i in range(200)]},
        before={'truecell.project_data(obj, sketch, refdata={"celltype"': _cluster_the_sketch}),
    "skills/truecell-plotting/SKILL.md": Page(_plotting, before={
        "fig = truecell.spatial_dim_plot(": _only_image("slice1"),
    }),
    "skills/truecell-from-seurat/SKILL.md": Page(
        _skill(lambda: {"dir": "filtered_gene_bc_matrices/hg19/", **_pbmc(), **_multimodal(),
                        "adt": protein_counts(study(analysed=False))})),
    "tutorials/truecell_guided_tour.ipynb": Page(_tour, before={
        "build_niche_assay(obj, group_by=": _a_whole_section,
        "sctransform(obj, vst_flavor=": _set(obj=study),
        "sketch = sketch_data(obj": _set(obj=study),
        "project_data(obj, sketch, refdata=": lambda names: (
            _cluster_the_sketch(names), truecell.run_umap(names["sketch"], dims=range(10))),
    }, needs=("harmonypy", "matplotlib")),
}


def source_of(page: str) -> list[tuple[int, str]]:
    if page.endswith(".ipynb"):                    # the Markdown cells; the code cells are below
        cells = json.loads(TOUR.read_text(encoding="utf-8"))["cells"]
        return [block for cell in cells if cell["cell_type"] == "markdown"
                for block in blocks_of("".join(cell["source"]))]
    return blocks_of((ROOT / page).read_text(encoding="utf-8"))


def is_signatures(code: str) -> bool:
    """The object model's lists of ``obj.method(...) -> type``, which are not statements."""
    return bool(re.search(r"^\w+\.\w+\(.*\) *->", code, re.MULTILINE))


def pages_with_blocks(*folders: str) -> list[str]:
    """The Markdown files in these folders and theirs that have a python block.

    Links are not followed: docs/tutorials, docs/CHANGELOG.md and docs/ROADMAP.md point
    out of docs/."""
    files = [Path(folder) / name for top in folders for folder, _, names in os.walk(ROOT / top)
             for name in sorted(names) if name.endswith(".md")]
    return [file.relative_to(ROOT).as_posix() for file in files
            if not file.is_symlink() and blocks_of(file.read_text(encoding="utf-8"))]


def test_every_page_with_examples_is_here():
    written = {"README.md", *pages_with_blocks("docs", "skills")}
    api = {page for page in written if page.startswith("docs/api/")}
    assert written - api - {API_MAP} == set(PAGES) - {"tutorials/truecell_guided_tour.ipynb"}
    assert all(source_of(page) for page in PAGES)
    # test_api_page_examples.py runs those, and sees only the plainest fence.
    for page in api:
        text = (ROOT / page).read_text(encoding="utf-8")
        assert blocks_of(text) == python_blocks(text), page


def test_no_block_is_overlooked():
    """An unclosed fence, or one in a quotation, is no block to `blocks_of`."""
    for page in ("README.md", *pages_with_blocks("docs", "skills", "tutorials")):
        text = (ROOT / page).read_text(encoding="utf-8")
        assert len(re.findall(rf"^[ >\t]*{_FENCE}", text, re.MULTILINE)) == len(blocks_of(text)), page


@pytest.mark.parametrize("fence", ["```python", "```py", '```python title="a.py"', "~~~python",
                                   "```{.python .annotate}", "````python", "```python3"])
def test_each_way_to_write_a_fence_is_read(fence):
    closing = re.match("`+|~+", fence)[0]
    page = f"text\n\n    {fence}\n    x = 1\n    {closing}\n\n```pycon\n>>> 1\n```\n"
    assert blocks_of(page) == [(4, "x = 1\n")]


# ---------------------------------------------------------------------------
# Running them
# ---------------------------------------------------------------------------

@pytest.fixture
def workplace(tmp_path, monkeypatch):
    """A folder with the files the examples read, and `truecell.datasets` answering from it."""
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    counts, genes, cells, _ = matrix()
    write_10x(tmp_path / "filtered_gene_bc_matrices" / "hg19", counts, genes, cells)
    section = tmp_path / "section"
    section.mkdir()
    write_section(section)
    (tmp_path / "path" / "to").mkdir(parents=True)
    shutil.copytree(BUNDLES / "xenium_csv", tmp_path / "path" / "to" / "xenium")

    from truecell import datasets
    monkeypatch.setattr(datasets, "pbmc3k", lambda: (counts, genes, cells))
    monkeypatch.setattr(datasets, "xenium_mouse_brain", lambda: section)
    monkeypatch.setattr(datasets, "visium_mouse_brain", lambda: section)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NUMBA_THREADING_LAYER", os.environ.get("NUMBA_THREADING_LAYER", "default"))
    yield tmp_path
    truecell.reset_theme()
    plt.close("all")


def _names_in(node) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _assigned(node) -> set[str]:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {(a.asname or a.name).split(".")[0] for a in node.names}
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def _needs_absent_package(node, missing: set[str]) -> bool:
    if isinstance(node, ast.Import):
        return any(a.name.split(".")[0] in ABSENT for a in node.names)
    if isinstance(node, ast.ImportFrom):
        return (node.module or "").split(".")[0] in ABSENT
    return bool(_names_in(node) & missing)


def _copied(names: Names) -> Names:
    return {k: copy.deepcopy(v) if isinstance(v, truecell.Truecell) else v
            for k, v in names.items()}


def run_page(page: str, spec: Page, not_run: list | None = None) -> None:
    names, missing, used = spec.start(), set(), set()
    for first_line, code in source_of(page):
        if page == OBJECT_MODEL and is_signatures(code):
            continue
        tree = ast.increment_lineno(ast.parse(code), first_line - 1)
        lines = code.splitlines()
        shared = names
        here = names
        for text in spec.aside:
            if text in code:
                used.add(text)
                here = _copied(names)
        for node in tree.body:
            text = ast.get_source_segment("\n" * (first_line - 1) + code, node)
            for marker, hook in spec.before.items():
                if marker in text:
                    used.add(marker)
                    old = {k: id(v) for k, v in here.items()}
                    hook(here)
                    missing -= {k for k, v in here.items() if old.get(k) != id(v)}
            if _needs_absent_package(node, missing):
                missing |= _assigned(node)
                if not_run is not None:
                    not_run.append(text)
                bind_the_calls(node, {**dict.fromkeys(missing), **here})
                continue
            missing -= _assigned(node)
            statement = compile(ast.Module([node], []), f"<{page}>", "exec")
            said = lines[node.end_lineno - first_line].partition("#")[2]
            if "AttributeError" in said:
                with pytest.raises(AttributeError):
                    exec(statement, here)  # noqa: S102 - running the page is the point
            elif "WRONG" in said:                  # the example of what not to do
                target, = _assigned(node)
                scratch = _copied(here)
                exec(statement, scratch)  # noqa: S102
                assert scratch[target] is None, text
            else:
                exec(statement, here)  # noqa: S102
        names = {**here, **shared} if here is not shared else shared      # an aside's imports stay
    assert used == {*spec.before, *spec.aside}, "a marker no longer matches the page"


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.filterwarnings("ignore")
def test_the_examples_run(page, workplace):
    for package in PAGES[page].needs:
        pytest.importorskip(package)
    not_run: list[str] = []
    run_page(page, PAGES[page], not_run)
    assert bool(not_run) == (page == "docs/interop.md"), not_run


# ---------------------------------------------------------------------------
# Binding the ones that cannot run
# ---------------------------------------------------------------------------

_OBJECTS = (truecell.Truecell, truecell.Assay5)
#: What an unrun call gives back, as far as the methods called on it are concerned.
_GIVE_AN_OBJECT = {"create_truecell_object", "load_xenium", "load_visium", "sketch_data", "build",
                   "load_ifnb_sketch_object", "subset", "merge"}
_GIVE_AN_ASSAY = {"get_assay", "split_layers", "join_layers"}


def _made_by(function, names: Names):
    """A stand-in for what a call returns, or None: ``names["obj"]``, or its assay."""
    name, owner = getattr(function, "__name__", ""), getattr(function, "__self__", None)
    if name in _GIVE_AN_ASSAY and owner is not None:
        return names["obj"].get_assay()
    return names["obj"] if name in _GIVE_AN_OBJECT else None


def _resolve(func: ast.expr, names: Names):
    """The truecell callable a call names, or None when it is something else."""
    if isinstance(func, ast.Name):
        found = names.get(func.id)
    elif isinstance(func, ast.Attribute):
        owner = _resolve(func.value, names)
        if owner is None:
            return None
        found = getattr(owner, func.attr, None)
        if not hasattr(owner, func.attr):
            raise AssertionError(f"{ast.unparse(func)} does not exist")
        if isinstance(owner, _OBJECTS):
            return found if callable(found) else None
    elif isinstance(func, ast.Call):                       # obj.get_assay("RNA").layer_data(...)
        return _made_by(_resolve(func.func, names), names)
    elif isinstance(func, ast.Subscript) and isinstance(func.value, ast.Attribute):
        owner = _resolve(func.value.value, names)          # obj.assays["RNA"].layer_data(...)
        return owner.get_assay() if func.value.attr == "assays" and owner is not None else None
    else:
        return None
    module = getattr(found, "__module__", None) or getattr(found, "__name__", "")
    return found if str(module).startswith(("truecell", "tutorials")) else None


def bind_the_calls(node, names: Names) -> int:
    """Bind the arguments of every truecell call in ``node``; how many there were.

    ``names`` holds every name a reader has by then, None for a value not known here."""
    bound = 0
    for call in (n for n in ast.walk(node) if isinstance(n, ast.Call)):
        if isinstance(call.func, ast.Name) and call.func.id not in names \
                and not hasattr(builtins, call.func.id):
            raise AssertionError(f"line {call.lineno}: {call.func.id} is not defined")
        target = _resolve(call.func, names)
        if not callable(target) or any(isinstance(a, ast.Starred) for a in call.args):
            continue
        try:
            inspect.signature(target).bind(*call.args, **{k.arg: k.value for k in call.keywords
                                                          if k.arg is not None})
        except TypeError as error:
            raise AssertionError(f"line {call.lineno}: {ast.unparse(call)}: {error}") from None
        bound += 1
    return bound


def _tour_cells() -> list[ast.Module]:
    cells = json.loads(TOUR.read_text(encoding="utf-8"))["cells"]
    return [ast.parse("\n".join(line for line in "".join(cell["source"]).splitlines()
                                if not line.startswith("%")))
            for cell in cells if cell["cell_type"] == "code"]


def read_names(tree: ast.Module, names: Names, obj) -> None:
    """Add what a block defines to ``names``: imports from truecell and the tutorials as
    they are, a variable that holds an object as ``obj``, and anything else as None."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names[node.name] = None
        elif isinstance(node, ast.arg):
            names.setdefault(node.arg, None)
        elif isinstance(node, ast.Import):
            for a in node.names:
                ours = a.name.split(".")[0] == "truecell"
                names[(a.asname or a.name).split(".")[0]] = truecell if ours else None
        elif isinstance(node, ast.ImportFrom):
            ours = (node.module or "").split(".")[0] in ("truecell", "tutorials")
            module = importlib.import_module(node.module) if ours else None
            for a in node.names:
                names[a.asname or a.name] = getattr(module, a.name) if ours else None
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            made = _made_by(_resolve(node.value.func, names), {"obj": obj})
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names[target.id] = made
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.setdefault(node.id, None)


@pytest.fixture(scope="module")
def small():
    counts, genes, cells, _ = matrix(60)
    return truecell.create_truecell_object(counts, feature_names=genes, cell_names=cells)


def test_the_guided_tour_s_calls_match_the_signatures(small):
    names: Names = {}
    bound = 0
    for tree in _tour_cells():
        read_names(tree, names, small)
        bound += bind_the_calls(tree, names)
    assert bound > 35


VIGNETTES = pages_with_blocks("tutorials")

#: Functions a vignette uses from its own script, without importing them.
FROM_ITS_SCRIPT = {
    "tutorials/de_vignette.md": ("pbmc3k_de_tutorial", ["build", "shared_groups"]),
    "tutorials/objects_vignette.md": ("pbmc3k_objects_tutorial", ["batch_labels", "ident_anchor"]),
}


def bind_vignette(text: str, names: Names, obj) -> int:
    """A vignette's blocks go on from each other, and do not repeat each import: a public
    truecell name counts as known."""
    names = {**{name: getattr(truecell, name) for name in truecell.__all__},
             "truecell": truecell, "G": generics,
             **dict.fromkeys(["obj", "pbmc", "reference", "query"], obj), **names}
    bound = 0
    for first_line, code in blocks_of(text):
        tree = ast.increment_lineno(ast.parse(code), first_line - 1)
        read_names(tree, names, obj)
        bound += bind_the_calls(tree, names)
    return bound


@pytest.mark.parametrize("page", VIGNETTES)
def test_a_vignette_s_calls_match_the_signatures(page, small):
    pytest.importorskip("matplotlib").use("Agg")
    script, helpers = FROM_ITS_SCRIPT.get(page, ("", []))
    names = {name: getattr(importlib.import_module(f"tutorials.{script}"), name) for name in helpers}
    assert bind_vignette((ROOT / page).read_text(encoding="utf-8"), names, small) > 0


def test_the_vignettes_are_found():
    assert len(VIGNETTES) >= 15


@pytest.mark.parametrize("code,said", [
    ("normalise_data(obj)", "normalise_data is not defined"),
    ("truecell.run_pcaa(obj)", "truecell.run_pcaa does not exist"),
    ("obj.subsett(cells=[])", "obj.subsett does not exist"),
    ("sub = obj.subset(cells=[])\nsub.stash('x')", "sub.stash does not exist"),
    ("obj.get_assay('RNA').layer_dat('data')", "layer_dat does not exist"),
    ("obj.assays['RNA'].layer_dat('data')", "layer_dat does not exist"),
    ("obj = truecell.load_xenium('folder')\nobj.imagenames()", "obj.imagenames does not exist"),
    ("run_pca(obj, npcs=10)", "unexpected keyword argument 'npcs'"),
    ("a = obj.get_assay()\nfig = plot(a)", "plot is not defined"),
])
def test_a_mistake_in_a_bound_block_is_caught(code, said, small):
    with pytest.raises(AssertionError, match=re.escape(said)):
        bind_vignette(f"```python\n{code}\n```\n", {}, small)


def test_a_misspelt_name_is_caught_where_a_statement_is_not_run(small):
    call = ast.parse("obj = from_anndatax(sc.pp.neighbors(adata))")
    with pytest.raises(AssertionError, match="from_anndatax is not defined"):
        bind_the_calls(call, {"sc": None, "adata": None, "obj": small})


def test_the_notebook_is_what_its_script_builds():
    """The notebook is generated; a fix made in only one of the two is lost, or never shown."""
    script = ast.parse((TOUR.parent / "build_guided_tour.py").read_text(encoding="utf-8"))
    built = [(call.func.id, ast.literal_eval(call.args[0]).strip("\n"))
             for call in (n.value for n in script.body if isinstance(n, ast.Expr))
             if isinstance(call, ast.Call) and call.func.id in ("md", "code")]
    cells = json.loads(TOUR.read_text(encoding="utf-8"))["cells"]
    assert built == [("md" if c["cell_type"] == "markdown" else "code", "".join(c["source"]))
                     for c in cells]


# ---------------------------------------------------------------------------
# The object model's method lists
# ---------------------------------------------------------------------------

METHODS = [(owner, *m.groups())
           for _, code in source_of(OBJECT_MODEL) if is_signatures(code)
           for m in re.finditer(r"^(\w+)\.(\w+)\((.*?)\) *->", code, re.MULTILINE)
           for owner in [{"obj": truecell.Truecell, "a": truecell.Assay5}[m[1]]]]


@pytest.mark.parametrize("owner,_receiver,name,written", METHODS,
                         ids=[f"{m[1]}.{m[2]}" for m in METHODS])
def test_each_method_in_the_object_model_has_the_code_s_parameters(owner, _receiver, name, written):
    real = [p for p in inspect.signature(getattr(owner, name)).parameters.values()
            if p.name != "self"]
    args = ast.parse(f"def _({written}): pass").body[0].args
    assert [a.arg for a in args.args] == [p.name for p in real]
    defaults = [ast.unparse(d) for d in args.defaults]
    assert len(defaults) == sum(p.default is not inspect.Parameter.empty for p in real)
    for written_default, p in zip(reversed(defaults), reversed(real)):
        assert written_default == getattr(p.default, "__name__", None) and "np." in written_default \
            or eval(written_default, {"np": np}) == p.default


def test_the_skills_name_every_function_that_returns_a_new_object():
    """`split_layers`, `join_layers`, `rename_cells` and `diet_truecell` were left out, so an
    agent that followed the rule called them and dropped what they returned."""
    obj = study(60, analysed=False)
    rna = obj.assays["RNA"]
    new = {"subset": obj.subset(cells=obj.cell_names()[:30]),
           "merge": obj.merge(study(60, seed=1, analysed=False)),
           "rename_cells": obj.rename_cells(add_cell_id="s1"),
           "diet_truecell": truecell.diet_truecell(obj)}
    assert all(result is not obj for result in new.values())
    split = rna.split_layers(list(obj.meta_data["batch"]))
    assert split is not rna and split.join_layers() is not split
    same = [obj.rename_idents({obj.idents.categories[0]: "b"}), obj.stash_ident("kept"),
            generics.add_meta_data(obj, list(range(60)), "i")]
    assert all(result is obj for result in same)

    names = [*new, "split_layers", "join_layers", "sketch_data", "integrate_data", "split_object"]
    for page in ("truecell", "truecell-from-seurat"):
        text = (ROOT / "skills" / page / "SKILL.md").read_text(encoding="utf-8")
        rule, = re.findall(r"(?si)^rebind \**only\**.*?(?=\n\n)", text, re.MULTILINE)
        assert {n for n in names if f"`{n}`" not in rule} == set(), page
