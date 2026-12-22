# What Seurat's ProjectData returns on tests/data/transfer, recorded for
# tests/test_project_data_vs_seurat.py.
#
#   python tests/data/make_transfer_bundle.py
#   Rscript tests/data/make_project_data_r_reference.R
#
# All 510 cells of the bundle are the full object, and every third cell is the
# sketch (a fixed choice, so that Python can draw the same one). The sketch is
# scaled on the bundle's variable features, with a 20-component PCA and a UMAP
# model; ProjectData then projects every cell, transfers two labels and places
# every cell in the sketch's UMAP. The labels: `type`, which the PCA separates,
# and `object` (reference or query), which it barely does, so that the vote's
# scores spread.
#
# Seurat's defaults throughout, except the neighbour search: TransferSketchLabels
# calls NNHelper with annoy, which is approximate, and truecell's search is
# exact, so NNHelper is made to use rann (exact, Euclidean, as annoy's default
# metric) here.
#
# The runs:
#   default      dims = 1:20, k.weight = 50: the UMAP model (30 neighbours)
#                places each cell from the nearest 30 of its 50 sketch neighbours
#   fewer        dims = 1:10, k.weight = 20: pca.full has 10 columns, and the
#                model places each cell from 20 neighbours (RunUMAP warns)
#   clip         dims = 1:20, k.weight = 50, on another sketch: every third
#                cell, less those that share the three rarest variable genes
#                with an earlier sketch cell, so each of those genes is on in one
#                sketch cell and the full data's other cells that express it
#                scale past 10, where ProjectCellEmbeddings clips
#
# `split` is the default run with the full object's and the sketch's data split
# into a layer per `object`: how far it is from the default run.

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))

nn_helper <- get("NNHelper", envir = asNamespace("Seurat"))
exact <- function(data, query = data, k, method, ...) {
  nn_helper(data = data, query = query, k = k, method = "rann")
}
assignInNamespace("NNHelper", exact, ns = "Seurat")

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
d <- file.path(here, "transfer")

counts <- Read10X(d)
meta <- read.csv(file.path(d, "metadata.csv"), row.names = 1, stringsAsFactors = FALSE)
vf <- readLines(file.path(d, "variable_features.txt"))

base <- CreateSeuratObject(counts, meta.data = meta)
base <- NormalizeData(base, verbose = FALSE)

sketched <- function(cells) {
  o <- base
  o[["sketch"]] <- suppressWarnings(subset(o[["RNA"]], cells = cells))
  DefaultAssay(o) <- "sketch"
  VariableFeatures(o) <- vf
  o <- ScaleData(o, verbose = FALSE)
  o <- RunPCA(o, npcs = 20, verbose = FALSE)
  RunUMAP(o, dims = 1:20, return.model = TRUE, verbose = FALSE)
}

column <- function(m, j) I(signif(unname(m[, j]), 12))

sketch_cells <- colnames(base)[seq(1, ncol(base), by = 3)]

# The clip run's sketch: of the three variable genes on in the fewest cells
# (ties by name) that some sketch cell expresses, each stays on in its first
# sketch cell only.
on <- GetAssayData(base, assay = "RNA", layer = "counts")[vf, ] > 0
in_sketch <- vf[Matrix::rowSums(on[, sketch_cells]) > 0]
rare <- in_sketch[order(Matrix::rowSums(on)[in_sketch], in_sketch)][1:3]
drop <- unlist(lapply(rare, function(g) sketch_cells[on[g, sketch_cells]][-1]))
clip_cells <- setdiff(sketch_cells, drop)

one <- function(full, dims, k.weight) {
  o <- suppressWarnings(ProjectData(
    full, assay = "RNA", sketched.assay = "sketch", sketched.reduction = "pca",
    full.reduction = "pca.full", dims = dims,
    refdata = list(type.full = "type", object.full = "object"),
    umap.model = "umap", k.weight = k.weight, verbose = FALSE))
  pca_full <- Embeddings(o[["pca.full"]])[colnames(full), ]
  nn <- slot(o, "tools")$TransferSketchLabels$full_sketch.nn
  rows <- match(colnames(full), Cells(nn))
  idx <- Indices(nn)[rows, , drop = FALSE]
  dist <- Distances(nn)[rows, , drop = FALSE]
  list(
    params = list(dims = I(as.integer(dims) - 1L), k_weight = k.weight),
    pca_full = lapply(seq_len(ncol(pca_full)), function(j) column(pca_full, j)),
    # Each cell's sketch neighbours, as positions among the sketch cells
    # (0-based), and their distances.
    neighbours = lapply(seq_len(nrow(idx)), function(i) I(idx[i, ] - 1L)),
    distances = lapply(seq_len(nrow(dist)), function(i) I(signif(dist[i, ], 12))),
    labels = list(
      type.full = I(as.character(o$type.full)),
      type.full.score = I(unname(o$type.full.score)),
      object.full = I(as.character(o$object.full)),
      object.full.score = I(unname(o$object.full.score))
    )
  )
}

# Scaled with a sketch's means and SDs (ScaleData's SD, n - 1), how many of the
# full data's values on the variable features pass 10.
past_10 <- function(cells) {
  x <- as.matrix(GetAssayData(base, assay = "RNA", layer = "data")[vf, ])
  z <- (x - rowMeans(x[, cells])) / apply(x[, cells], 1, sd)
  sum(z[is.finite(z)] > 10)
}

full <- sketched(sketch_cells)
default <- one(full, 1:20, 50)
split_up <- full
split_up[["RNA"]] <- split(split_up[["RNA"]], f = split_up$object)
split_up[["sketch"]] <- split(split_up[["sketch"]], f = split_up$object[sketch_cells])
in_layers <- one(split_up, 1:20, 50)
clip <- sketched(clip_cells)
clip_run <- one(clip, 1:20, 50)
clip_run$sketch_cells <- I(clip_cells)
clip_run$sketch_pca <- lapply(1:20, function(j) column(Embeddings(clip[["pca"]])[clip_cells, ], j))
clip_run$rare_genes <- I(rare)
clip_run$values_past_10 <- past_10(clip_cells)

out <- list(
  versions = r_versions("uwot"),
  call = paste("ProjectData(full, sketched.assay = 'sketch', sketched.reduction = 'pca',",
               "full.reduction = 'pca.full', refdata = list(type.full = 'type',",
               "object.full = 'object'), umap.model = 'umap', ...) with NNHelper on rann"),
  cells = I(colnames(full)),
  sketch_cells = I(sketch_cells),
  # The sketch's own PCA, to check that its cells land on it.
  sketch_pca = lapply(1:20, function(j) column(Embeddings(full[["pca"]])[sketch_cells, ], j)),
  umap_n_neighbors = 30L,
  values_past_10 = past_10(sketch_cells),
  split = list(
    layers = I(Layers(split_up[["RNA"]], search = "data")),
    sketch_layers = I(Layers(split_up[["sketch"]], search = "data")),
    largest_move = max(abs(unlist(in_layers$pca_full) - unlist(default$pca_full))),
    same_labels = identical(in_layers$labels[c(1, 3)], default$labels[c(1, 3)]),
    largest_score_move = max(abs(unlist(in_layers$labels[c(2, 4)]) -
                                   unlist(default$labels[c(2, 4)])))
  ),
  runs = list(default = default, fewer = one(full, 1:10, 20), clip = clip_run)
)
write_json(out, file.path(here, "project_data_r_reference.json"), digits = I(12),
           auto_unbox = TRUE, null = "null", pretty = FALSE)
cat("wrote", file.path(here, "project_data_r_reference.json"), "\n")
