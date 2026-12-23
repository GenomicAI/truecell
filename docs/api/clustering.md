# Graphs and clustering

`find_neighbors` builds both graphs Seurat builds — the directed KNN graph and
the shared-nearest-neighbour graph on top of it — and `find_clusters` runs
community detection over the SNN.

For Louvain, Louvain with multilevel refinement and smart local moving,
`find_clusters` runs Seurat's own modularity optimiser: a translation of the C++
behind `FindClusters`, with the same restarts and the same random-number stream.
Given the same graph it returns Seurat's partition, label for label. Leiden runs
through leidenalg, on the graph Seurat builds for it.

Leiden makes one run, as in Seurat, and another `random_seed` gives other clusters.
`n_start=10` keeps the best of ten runs by modularity, which depends less on the seed. The
mean ARI between two runs, over 50 seeds on Seurat's 30 PCs:

| | resolution 0.8, one run | best of ten | resolution 2, one run | best of ten |
|---|---|---|---|---|
| PBMC 8k | 0.950 | 0.999 | 0.943 | 0.968 |
| panc8 | 0.959 | 0.984 | 0.969 | 0.979 |
| ifnb | 0.958 | 0.990 | 0.859 | 0.892 |

It takes ten times as long (one run is 6 to 13 seconds on these), and the clusters are no
closer to the published cell types of panc8 and ifnb. What improves is how repeatable
they are. Seeds less than `n_start` apart share runs.

Four details here were wrong before the integration tutorial went looking, and
each mattered downstream: the KNN graph is stored directed rather than
symmetrized, the SNN keeps its diagonal and is computed in float64, `run_umap`
zeroes the diagonal when handed a graph, and singletons are folded into their
nearest community the way `GroupSingletons` does. They are noted in the
docstrings because each one changes cluster assignments, not just internals.

## Neighbour graphs

::: truecell.neighbors.find_neighbors

::: truecell.multimodal.find_multi_modal_neighbors

## Community detection

::: truecell.clustering.find_clusters
