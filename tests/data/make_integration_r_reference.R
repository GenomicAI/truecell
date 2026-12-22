# What Seurat's FindIntegrationAnchors returns on tests/data/integration, recorded
# for tests/test_integration_anchors_vs_seurat.py.
#
#   python tests/data/make_integration_bundle.py
#   Rscript tests/data/make_integration_r_reference.R
#
# Each batch goes through the usual per-object steps: NormalizeData,
# FindVariableFeatures (vst, 100 features) and ScaleData on its own variable
# features. Then FindIntegrationAnchors on the three, with batch a as the
# reference (Seurat's default, reference = NULL, is in make_guide_tree_r_reference.R).
# Everything else is Seurat's default, including scale = TRUE, except the neighbour search
# (nn.method = "rann": Seurat's default, annoy, is approximate, and truecell's
# is exact) and RunCCA's truncated SVD, swapped for an exact one: irlba is
# iterative, and moves the canonical vectors in the last digits.
#
# The runs:
#   default             anchor.features = 150, dims = 1:20, k.filter = 200
#   nofilter            anchor.features = 150, dims = 1:10, k.filter = NA
#   unscaled            as default, with scale = FALSE
#   unscaled_nofilter   as nofilter, with scale = FALSE
#
# `reference_last` has batch c as the reference and k.filter = 60, so the query is
# the first object of each pair: Seurat then finds the pairs from its side and
# filters in its direction. The rows are kept in Seurat's order, which decides the
# anchors a cell's k.weight = 30 keeps in IntegrateData(); the integrated values of
# five features are recorded.

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))

seurat_imports <- parent.env(asNamespace("Seurat"))
exact_svd <- function(A, nv, ...) {
  s <- svd(A, nu = nv, nv = nv)
  list(d = s$d[seq_len(nv)], u = s$u, v = s$v)
}
unlockBinding("irlba", seurat_imports)
assign("irlba", exact_svd, envir = seurat_imports)
lockBinding("irlba", seurat_imports)

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
counts <- Read10X(file.path(here, "integration"), gene.column = 1)
meta <- read.csv(file.path(here, "integration", "metadata.csv"), row.names = 1)

batches <- c("a", "b", "c")
objects <- lapply(batches, function(b) {
  cells <- rownames(meta)[meta$batch == b]
  o <- CreateSeuratObject(counts[, cells], meta.data = meta[cells, ])
  o <- NormalizeData(o, verbose = FALSE)
  o <- FindVariableFeatures(o, nfeatures = 100, verbose = FALSE)
  ScaleData(o, verbose = FALSE)
})
names(objects) <- batches

anchors_of <- function(anchorset) {
  a <- as.data.frame(slot(anchorset, "anchors"))
  a <- a[a$dataset1 == 1, ]                      # reference-to-query rows
  cells <- lapply(objects, colnames)
  a <- a[order(a$dataset2, a$cell1, a$cell2), ]
  list(
    dataset2 = I(batches[a$dataset2]),
    cell1 = I(cells[[1]][a$cell1]),
    cell2 = I(mapply(function(d, j) cells[[d]][j], a$dataset2, a$cell2, USE.NAMES = FALSE)),
    score = I(signif(a$score, 12))
  )
}

run_one <- function(dims, k.filter, scale = TRUE) {
  # With scale = FALSE and the anchor filter on, Seurat's Top() warns that it
  # is asked for more features than a pair has; those warnings are muffled.
  set <- suppressWarnings(FindIntegrationAnchors(
    unname(objects), anchor.features = 150, reference = 1, dims = dims,
    k.filter = k.filter, scale = scale, nn.method = "rann", verbose = FALSE))
  c(list(params = list(dims = I(dims - 1L), k_filter = if (is.na(k.filter)) NULL else k.filter,
                       scale = scale),
         anchor_features = I(slot(set, "anchor.features"))),
    anchors_of(set))
}

runs <- list(
  default = run_one(1:20, 200),
  nofilter = run_one(1:10, NA),
  # scale = FALSE: each pair on the anchor features both of its batches have in
  # scale.data (RunCCA's CheckFeatures).
  unscaled = run_one(1:20, 200, scale = FALSE),
  unscaled_nofilter = run_one(1:10, NA, scale = FALSE)
)
last <- suppressWarnings(FindIntegrationAnchors(
  unname(objects), anchor.features = 150, reference = 3, dims = 1:20, k.filter = 60,
  nn.method = "rann", verbose = FALSE))
rows <- as.data.frame(slot(last, "anchors"))
rows <- rows[rows$dataset1 == 3, ]
# IntegrateData's weights are searched with annoy, which it has no argument for.
nn_helper <- Seurat:::NNHelper
assignInNamespace("NNHelper", function(..., method) nn_helper(..., method = "rann"), "Seurat")
integrated <- suppressWarnings(IntegrateData(last, dims = 1:20, k.weight = 30, verbose = FALSE))
some <- slot(last, "anchor.features")[1:5]
values <- as.matrix(GetAssayData(integrated, assay = "integrated", layer = "data"))[
  some, unlist(lapply(objects, colnames))]

out <- list(
  versions = r_versions(),
  call = paste("NormalizeData, FindVariableFeatures(nfeatures = 100) and ScaleData per batch;",
               "FindIntegrationAnchors(anchor.features = 150, reference = 1, nn.method = 'rann')",
               "with an exact SVD in RunCCA"),
  variable_features = lapply(objects, function(o) I(VariableFeatures(o))),
  integration_features = I(SelectIntegrationFeatures(unname(objects), nfeatures = 150,
                                                     verbose = FALSE)),
  runs = runs,
  reference_last = list(
    dims = 20, k_filter = 60, k_weight = 30, dataset2 = I(rows$dataset2 - 1L),
    cell1 = I(rows$cell1 - 1L), cell2 = I(rows$cell2 - 1L), score = I(signif(rows$score, 12)),
    features = I(some), integrated = unname(signif(values, 10)))
)
write_json(out, file.path(here, "integration_r_reference.json"), digits = NA,
           auto_unbox = TRUE, null = "null", pretty = FALSE)
cat("wrote", file.path(here, "integration_r_reference.json"), "\n")
