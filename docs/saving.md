# Saving and loading an object

There are two ways to keep a `Truecell` object: a pickle, which does what `saveRDS` does
in R, and an `.h5ad` file, which other tools can read.

| | Pickle | `.h5ad` |
|---|---|---|
| Keeps | everything | one assay, and what [AnnData can hold](interop.md#what-goes-where) |
| Read by | truecell | truecell, Scanpy and other AnnData tools |
| Use it for | picking up your own work | sharing, archiving, moving to Scanpy |

## Pickle: the whole object

```python
import pickle

with open("pbmc.pkl", "wb") as f:
    pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

with open("pbmc.pkl", "rb") as f:
    obj = pickle.load(f)
```

Every assay, layer, reduction, graph and image comes back, with the command log.

- **Load only files you trust.** Loading a pickle can run any code its author put in it.
- **Keep the versions.** A pickle depends on the truecell, NumPy, SciPy and pandas that
  wrote it, and a later one may not read it. For a file to keep for years, write an
  `.h5ad` too.
- **Size.** PBMC 3k after the standard workflow, UMAP included, takes 127 MB, half of it
  `scale.data`. Without that layer it is 62 MB:

    ```python
    slim = truecell.diet_truecell(obj, layers=["counts", "data"],
                                  dimreducs=list(obj.reductions), graphs=list(obj.graphs))
    ```

- **Matrices on disk.** A `LazyMatrix` layer goes into the pickle whole, and is in memory
  when loaded.

## `.h5ad`: for other tools

```python
import anndata
from truecell.compat.anndata import as_anndata, from_anndata

as_anndata(obj).write_h5ad("pbmc.h5ad")            # needs truecell[anndata]
obj = from_anndata(anndata.read_h5ad("pbmc.h5ad"))
```

Counts, normalised data, metadata, identities and their level order, variable features in
order, embeddings, loadings, SDs, graphs and the command log come back. `scale.data` over
only the variable features does not, because an AnnData layer has a row for every gene;
run `scale_data` again. The [AnnData page](interop.md#what-goes-where) lists the rest.
