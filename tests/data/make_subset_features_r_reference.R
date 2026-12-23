# What Seurat's subset(features = ) keeps of a second assay and of the reductions,
# and what a merge afterwards gives the second assay's cells (#452).
#
#   Rscript tests/data/make_subset_features_r_reference.R
#
# Written with Seurat 6.0.1. The second assay has more features than any request:
# Seurat's subset() returns an assay whole when it is asked for as many features and
# cells as the assay has, whatever their names.
suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
options(Seurat.object.assay.version = "v5", warn = -1)

genes <- paste0("g", 1:8)
proteins <- paste0("p", 1:5)

make <- function(tag, protein, version) {
  cells <- paste0(tag, 1:6)
  counts <- as(matrix(1:48 %% 7, 8, 6, dimnames = list(genes, cells)), "dgCMatrix")
  adt <- as(matrix(protein, 5, 6, dimnames = list(proteins, cells)), "dgCMatrix")
  o <- CreateSeuratObject(counts)
  o[["ADT"]] <- if (version == "v5") CreateAssay5Object(adt) else CreateAssayObject(adt)
  reduction <- function(key, assay, features = NULL, projected = NULL) {
    dims <- paste0(key, 1:2)
    loads <- function(f) matrix(seq_along(c(f, f)) + 0, length(f), 2, dimnames = list(f, dims))
    args <- list(embeddings = matrix(1:12 + 0, 6, 2, dimnames = list(cells, dims)),
                 key = key, assay = assay, stdev = c(2, 1))
    if (!is.null(features)) args$loadings <- loads(features)
    if (!is.null(projected)) args$projected <- loads(projected)
    do.call(CreateDimReducObject, args)
  }
  o[["pca"]] <- reduction("PC_", "RNA", genes[c(6, 1, 2, 7)], genes)
  o[["late"]] <- reduction("LATE_", "RNA", genes[5:8])
  o[["apca"]] <- reduction("APC_", "ADT", proteins)
  o[["umap"]] <- reduction("UMAP_", "ADT")
  o[["harmony"]] <- reduction("harmony_", "RNA", projected = genes[5:7])
  o
}

requests <- list(genes = c("g2", "g1", "g3"), both = c("g6", "p4", "p2"), late = c("g8", "g3"))
out <- list(versions = r_versions(), requests = requests)
for (version in c("v5", "v3")) {
  x <- make("x", 5, version)
  y <- make("y", 7, version)
  out[[version]] <- lapply(requests, function(features) {
    s <- subset(x, features = features)
    m <- merge(s, y)
    adt <- m[["ADT"]]
    if (version == "v5") adt <- JoinLayers(adt)
    list(assays = lapply(setNames(nm = Assays(s)), function(a) I(rownames(s[[a]]))),
         loadings = lapply(setNames(nm = Reductions(s)), function(r) I(as.character(rownames(Loadings(s[[r]]))))),
         projected = I(as.character(rownames(Loadings(s[[if ("pca" %in% Reductions(s)) "pca" else "umap"]], projected = TRUE)))),
         pca = if ("pca" %in% Reductions(s)) unname(Loadings(s[["pca"]])) else NULL,
         merged_cells = colnames(adt),
         merged_features = rownames(adt),
         merged = unname(as.matrix(LayerData(adt, "counts"))))
  })
}
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
write_json(out, file.path(here, "subset_features_r_reference.json"), digits = NA, auto_unbox = TRUE)
