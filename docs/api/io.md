# Loading data

## From count-matrix files

Seurat's `Read10X` family, each on `truecell.io`. Every reader returns
`(matrix, feature_names, cell_names)`, features as rows, or a `dict` of those where
Seurat returns a list. All six are checked against Seurat 6.0.1 on planted cases
(duplicate names, a feature named `NA`, several runs, several feature types and
genomes); see `tests/test_readers_vs_seurat.py`.

::: truecell.io.read_10x

::: truecell.io.read_10x_h5

::: truecell.io.read_mtx

::: truecell.io.read_starsolo

::: truecell.io.read_parse_bio

::: truecell.io.read_10x_probe_metadata

## Bundled datasets

`truecell.datasets` stands in for R's `SeuratData`. Each loader downloads on first
call into `~/.truecell_data/` and returns a ready `Truecell` object; the whole set is
roughly 770 MB cached. These are the datasets the [tutorials](../tutorials/README.md)
run on, which is what makes each tutorial reproducible from a clean machine.

::: truecell.datasets.pbmc3k

::: truecell.datasets.pbmc8k

::: truecell.datasets.cbmc_citeseq

::: truecell.datasets.pbmc_hashing

::: truecell.datasets.ifnb

::: truecell.datasets.panc8

::: truecell.datasets.thp1_eccite

::: truecell.datasets.xenium_mouse_brain

::: truecell.datasets.visium_mouse_brain

## AnnData interoperability

Both functions live on `truecell.compat.anndata`, not on the top-level package.
[AnnData, Scanpy and SpatialData](../interop.md) covers what carries across, spatial
data included, and how to build a SpatialData object from the result.

::: truecell.compat.anndata.as_anndata

::: truecell.compat.anndata.from_anndata
