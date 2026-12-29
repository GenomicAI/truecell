# Saving and loading an object

There are two ways to keep a `Truecell` object: a pickle, which does what `saveRDS` does
in R, and an `.h5ad` file, which other tools can read. An object with
[matrices on disk](#matrices-on-disk) has a third, which leaves them there.

| | Pickle | `.h5ad` |
|---|---|---|
| Keeps | everything | one assay, and what [AnnData can hold](interop.md#what-goes-where) |
| Read by | truecell | truecell, Scanpy and other AnnData tools |
| Use it for | picking up your own work | sharing, archiving, moving to Scanpy |

## Pickle: the whole object

```python
import pickle

import truecell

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
  when loaded. To leave it on disk, use `save_truecell`, below.

## Matrices on disk { #matrices-on-disk }

`save_truecell` and `load_truecell` do what `SaveSeuratRds` and `LoadSeuratRds` do in R. The
file has the whole object, but only a reference to the folder of each `LazyMatrix`:

```python
counts = truecell.write_lazy_matrix(obj.get_assay().layers["counts"], "counts.mat")
obj.get_assay().set_layer_data("counts", counts)

truecell.save_truecell(obj, "pbmc.truecell")
obj = truecell.load_truecell("pbmc.truecell")       # the counts are still on disk
```

Keep the folder: the counts are nowhere else.

- **To send it, or move it to another computer,** save with `on_disk="copy"`. That puts a
  copy of each folder next to the file. Send the file and the folders, and keep them side by
  side. `on_disk="move"` moves the folders there instead. Neither overwrites anything.
- **If a folder has moved,** say where it is: `load_truecell("pbmc.truecell", folder="new/place")`.
  That can be the folder of the matrix, or the one that holds several. They are recognised
  by their content, so new names don't matter.
- **If a folder is missing or holds another matrix,** both functions stop and name it. To
  recognise a matrix, its size, the number of values in each cell and a sample of the values
  are compared, so a change to a few single values in a large matrix can go unnoticed.
- The file is a pickle, so the first two points above hold for it too. `load_truecell` also
  reads an ordinary pickle.

## `.h5ad`: for other tools

```python
import anndata
from truecell.compat.anndata import as_anndata, from_anndata

as_anndata(obj).write_h5ad("pbmc.h5ad")            # needs truecell[anndata]
obj = from_anndata(anndata.read_h5ad("pbmc.h5ad"))
```

Counts, normalised data, metadata, identities and their level order, variable features in
order, embeddings, loadings, SDs, graphs, the command log and an SCT assay's models come
back. `scale.data` over only the variable features does not, because an AnnData layer has
a row for every gene; run `scale_data` again. The
[AnnData page](interop.md#what-goes-where) lists the rest.

Some things come back in another form:

- A v3 `Assay` becomes an `Assay5`, with the same layers.
- The file sorts reductions, graphs and `misc` by name, so they come back in that order.
- An object with images gains a `fov` column in `meta_data`, naming each cell's image.
- `X` gets its layer's name back if it is still the same: its sum, its number of nonzeros
  and a sample of 2,000 entries are compared. It is not read whole, so after genes or cells
  were taken out, a change to a single gene can go unnoticed. An `X` with no sampled entry
  left, as after cutting it to a few genes, comes back as `X`, with a warning. Keep a copy
  in `adata.layers["counts"]` before changing it.
- An assay's own `misc` keeps arrays, tables, numbers, text, and dicts and lists of
  them. Anything else in it, such as a fitted model object, is left out, and `as_anndata`
  warns and names it.

An SCT assay's models come back, but not the raw counts they were fitted on, which are in
another assay. `prep_sct_find_markers` needs them when the object is a merge, and says so.
Run it before saving, or save the `RNA` assay to a file of its own and put it back:

```python
as_anndata(obj, assay="SCT").write_h5ad("sct.h5ad")
as_anndata(obj, assay="RNA").write_h5ad("rna.h5ad")

obj = from_anndata(anndata.read_h5ad("sct.h5ad"))
obj.assays["RNA"] = from_anndata(anndata.read_h5ad("rna.h5ad")).assays["RNA"]
```
