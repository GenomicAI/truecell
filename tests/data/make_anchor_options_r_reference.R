# Seurat's answers with anchor options that are not its defaults, for
# tests/test_anchor_options_vs_seurat.py, on the datasets of tests/data/transfer and
# tests/data/integration (batches a and b).
#
#   Rscript tests/data/make_anchor_options_r_reference.R
#
# Exact methods where Seurat's are approximate, as in make_integration_r_reference.R and
# make_transfer_r_reference.R: every neighbour search is "rann", and irlba an exact SVD.
suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(script))
source(file.path(here, "..", "..", "tutorials", "r_versions.R"))

nn_helper <- Seurat:::NNHelper
assignInNamespace("NNHelper", function(..., method) nn_helper(..., method = "rann"), "Seurat")
seurat_imports <- parent.env(asNamespace("Seurat"))
exact_svd <- function(A, nv, ...) {
  s <- svd(A, nu = nv, nv = nv)
  list(d = s$d[seq_len(nv)], u = s$u, v = s$v)
}
unlockBinding("irlba", seurat_imports)
assign("irlba", exact_svd, envir = seurat_imports)
lockBinding("irlba", seurat_imports)

rows_of <- function(set, first = NULL) {
  a <- as.data.frame(slot(set, "anchors"))
  if (!is.null(first)) a <- a[a$dataset1 == first, ]
  list(cell1 = I(a$cell1 - 1L), cell2 = I(a$cell2 - 1L), score = I(a$score))
}

# Transfer: the reference and its full query
d <- file.path(here, "transfer")
counts <- Read10X(d)
meta <- read.csv(file.path(d, "metadata.csv"), row.names = 1, stringsAsFactors = FALSE)
make <- function(cells) NormalizeData(CreateSeuratObject(counts[, cells], meta.data = meta[cells, ]),
                                      verbose = FALSE)
reference <- make(rownames(meta)[meta$object == "reference"])
VariableFeatures(reference) <- readLines(file.path(d, "variable_features.txt"))
query_cells <- rownames(meta)[meta$object == "query" & meta$in_full]
query <- make(query_cells)
transfer_set <- function(...) FindTransferAnchors(reference, query, dims = 1:10, verbose = FALSE, ...)
default <- transfer_set()
# Labels spread over every type: with the types themselves each score is 0 or 1, however
# the anchors are weighted.
labels <- function(...) {
  p <- TransferData(default, refdata = rep_len(c("x", "y", "z"), ncol(reference)), k.weight = 20,
                    verbose = FALSE, ...)
  p <- p[, grep("^prediction\\.score\\.(?!max)", colnames(p), perl = TRUE)]
  lapply(as.list(p), I)
}
transfer <- list(cells = I(query_cells), default = rows_of(default),
                 k_anchor = rows_of(transfer_set(k.anchor = 3)),
                 k_score = rows_of(transfer_set(k.score = 12)),
                 labels = list(default = labels(), sd_weight = labels(sd.weight = 3)))

# Integration: batches a and b, batch a the reference
counts <- Read10X(file.path(here, "integration"), gene.column = 1)
meta <- read.csv(file.path(here, "integration", "metadata.csv"), row.names = 1)
objects <- lapply(c("a", "b"), function(b) {
  o <- CreateSeuratObject(counts[, rownames(meta)[meta$batch == b]])
  o <- FindVariableFeatures(NormalizeData(o, verbose = FALSE), nfeatures = 100, verbose = FALSE)
  ScaleData(o, verbose = FALSE)
})
features <- SelectIntegrationFeatures(objects, nfeatures = 60, verbose = FALSE)
integration_set <- function(...) suppressWarnings(FindIntegrationAnchors(
  objects, anchor.features = features, reference = 1, dims = 1:10, k.filter = NA,
  verbose = FALSE, ...))
default <- integration_set()
cells <- unlist(lapply(objects, colnames))
some <- slot(default, "anchor.features")[1:3]
integrated <- function(...) {
  o <- suppressWarnings(IntegrateData(default, dims = 1:10, k.weight = 30, verbose = FALSE, ...))
  unname(as.matrix(LayerData(o, "data", assay = "integrated"))[some, cells])
}
set.seed(3)
n <- length(cells)
space <- round(matrix(rnorm(n * 4), n, 4, dimnames = list(cells, NULL)), 4)
space[, 1] <- space[, 1] + rep(c(0, 2), sapply(objects, ncol))
space[, 3] <- space[, 3] - rep(c(0, 1), sapply(objects, ncol))
loadings <- matrix(1, 2, 4, dimnames = list(some[1:2], NULL))
reduction <- suppressWarnings(CreateDimReducObject(space, loadings = loadings, key = "PC_",
                                                   assay = "RNA"))
corrected <- function(dims = 1:4, ...) {
  o <- suppressWarnings(IntegrateEmbeddings(default, reductions = reduction, dims.to.integrate = dims,
                                            k.weight = 30, verbose = FALSE, ...))
  unname(Embeddings(o[["integrated_dr"]])[cells, ])
}
integration <- list(
  variable_features = lapply(objects, function(o) I(VariableFeatures(o))), features = I(features),
  default = rows_of(default, 1), k_anchor = rows_of(integration_set(k.anchor = 3), 1),
  k_score = rows_of(integration_set(k.score = 12), 1),
  some = I(some), integrated = list(default = integrated(), sd_weight = integrated(sd.weight = 3)),
  space = unname(space),
  corrected = list(default = corrected(), sd_weight = corrected(sd.weight = 3),
                   dims = corrected(c(1, 3))))

write_json(list(versions = r_versions("RANN"), transfer = transfer, integration = integration),
           file.path(here, "anchor_options_r_reference.json"), digits = 12, auto_unbox = TRUE)
cat("wrote anchor_options_r_reference.json\n")
