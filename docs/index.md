---
hide:
  - navigation
---

# truecell

**Seurat's single-cell pipeline, in Python, checked against R Seurat number by
number.**

`truecell` ports Seurat v5 — the object model, preprocessing, dimensional
reduction, clustering, differential expression, integration, spatial and the
rest — to pure Python on NumPy, SciPy and pandas. It is not a reimplementation
that borrows the ideas. It follows the same code paths, keeps the same defaults
(a test compares every shared default with Seurat's), and where the two
disagree, the disagreement is measured and written down.

```python
import truecell
from truecell.datasets import pbmc3k

counts, genes, cells = pbmc3k()
pbmc = truecell.create_truecell_object(
    counts=counts, feature_names=genes, cell_names=cells,
    project="pbmc3k", min_cells=3, min_features=200,
)

truecell.normalize_data(pbmc)
truecell.find_variable_features(pbmc, selection_method="vst", nfeatures=2000)
truecell.scale_data(pbmc)
truecell.run_pca(pbmc, n_pcs=50)
truecell.find_neighbors(pbmc, dims=range(10), k_param=20)
truecell.find_clusters(pbmc, resolution=0.5)
truecell.run_umap(pbmc, dims=range(10), seed=42)

markers = truecell.find_all_markers(pbmc, only_pos=True, min_pct=0.25)
```

[Install it](installation.md){ .md-button .md-button--primary }
[Run the first tutorial](tutorials/pbmc3k_tutorial.md){ .md-button }

## What "checked against R" means here

Eighteen tutorials, each with a matching R script that runs the same analysis
under real Seurat (references taken on 5.5.1, re-run on 6.0.1) on the same data, and a comparison that names specific
numbers rather than declaring success. A few of them:

| Comparison | Result |
|---|---|
| Object model — `Cells`, `Layers`, `FetchData`, `Idents`, `Command` | 91 of 91 anchors match, 82 of them compared with no tolerance |
| Differential expression, all nine tests | all eight p-value tests reproduce Seurat's top 50 exactly; `avg_log2FC` to 1.8e-15 (exact against Seurat 6.0.1) |
| Anchors, RPCA | 654 of 654 of Seurat's v4 anchors; 30 of 30 v5 embedding PCs (86e0df8, 25 Jul 2026, Seurat 5.5.1; not re-measured on 21 Dec) |
| Moran's I on Xenium, 2,000-cell subset both tools can run | 1.6e-14; truecell also runs the full 36,602-cell slide, which R cannot hold in memory |
| Cell hashing, `HTODemux` against Seurat on 39,842 raw barcodes | 99.81 % call-concordant (77 cells differ) |
| Label transfer, celseq2 → smartseq2 | with exact neighbours for the anchors, 2,654 anchors on each side; 2,393 of 2,394 labels the same |

The tutorials are not a demo. **They are how the defects were found** — dozens of
them in this package, and one in Seurat. Each vignette says which bugs its
comparison caught and what the number was before and after. See
[Fidelity](fidelity.md) for how the checking works and where the two tools
genuinely differ.

## Where to start

<div class="grid cards" markdown>

-   **[Installation](installation.md)**

    Python 3.12+. `pip install truecell`, plus which extra you need for what.

-   **[Quickstart](quickstart.md)**

    PBMC 3k from counts to labelled clusters, and the same thing in R.

-   **[Tutorials](tutorials/README.md)**

    Eighteen workflows, each side by side with its R original.

-   **[API reference](api/index.md)**

    Every public function, with the Seurat call it mirrors.

-   **[Fidelity](fidelity.md)**

    How the port is verified, and the differences that are real.

-   **[Changelog](CHANGELOG.md)**

    What has shipped, and what is only on `main`.

</div>

!!! info "These docs follow `main`"
    The site is built from `main`, so it can describe work no release has yet.
    [PyPI](https://pypi.org/project/truecell/) has the latest release, and
    [the changelog](CHANGELOG.md) says what shipped in each one: anything under
    **Unreleased** is on `main` only.
