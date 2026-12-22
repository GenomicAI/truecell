# Dimensional reduction

Linear first, then the embeddings you look at. Every one of these writes a
[`DimReduc`](objects.md#truecell.dimreduc.DimReduc) into `obj.reductions` under a
key, and records the features it actually used — not the features it was asked
for, which are not always the same set.

A linear reduction covers the cells of the layer it ran on. After a `merge`, an
assay only some cells have, such as a protein assay one object had, gives a
reduction over those cells, as Seurat's `RunPCA` does. `subset`, `fetch_data`,
`as_anndata` and `dim_heatmap` read it by cell name, and so do neighbours, UMAP,
t-SNE, Harmony, WNN and the embedding plots, whatever order its cells are in.
`find_neighbors`, `run_umap` and `run_harmony` run on its cells alone, as
Seurat's `FindNeighbors`, `RunUMAP` and Harmony's `RunHarmony` do; `find_clusters`
on that graph leaves the other cells without a cluster, as Seurat leaves them NA.
t-SNE, WNN and the embedding plots stop on it, as Seurat's `RunTSNE` does, and ask
for the object cut down to its cells: `obj.subset(cells=obj.reductions["apca"].cells())`.

`jack_straw` is the permutation test for how many PCs to keep. It is worth
reading its docstring before trusting the number: R's `JackRandom` seeds each
replicate from its loop index and is therefore deterministic, while this one
seeds from its `seed` argument and moves. R's fixed answer is still one draw:
with its seeds offset 60 ways on PBMC 3k, R keeps 10–16 PCs with mode 15, and
truecell over 60 seeds has the same spread and mode. How far one run may sit
from R's reference is asserted as a band, not described in prose — see
[Fidelity](../fidelity.md#bands).

## Linear

::: truecell.reduction.run_pca

::: truecell.reduction.run_spca

::: truecell.reduction.run_ica

::: truecell.glmpca.glm_pca

## Non-linear embeddings

::: truecell.umap.run_umap

::: truecell.reduction.run_tsne

## How many components to keep

::: truecell.jackstraw.jack_straw

::: truecell.jackstraw.score_jackstraw
