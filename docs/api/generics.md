# Generics

R's Seurat is built on S4 generics — `Cells(x)`, `Idents(x)`, `LayerData(x, ...)`
— that dispatch on whatever object you hand them. `truecell.generics` is the
same surface as free functions, so code ported from R reads the way it did in R.

Most of these also exist as a method or property on the object they read. Use
whichever fits; they are the same code path. On a `Truecell`, `layer_data` and
`get_assay_data` read the default assay unless you pass `assay`, and
`embeddings`, `loadings` and `stdev` read `"pca"` unless you pass `reduction`, as
in Seurat.

```python
from truecell import generics as g

g.cells(pbmc)            # Cells(pbmc)
g.idents(pbmc)           # Idents(pbmc)
g.layer_data(pbmc, "counts")   # LayerData(pbmc, layer = "counts")
g.loadings(pbmc, "pca")  # Loadings(pbmc, reduction = "pca")
```

::: truecell.generics
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members_order: alphabetical
      show_source: false
      heading_level: 2
