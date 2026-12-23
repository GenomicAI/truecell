# FindMultiModalNeighbors with options other than its defaults, for
# tests/test_wnn_options_vs_seurat.py (#458).
#
#   Rscript tests/data/make_wnn_options_r_reference.R
#
# Seurat finds the neighbours with Annoy, which is approximate, and takes no other method
# here. NNHelper is replaced for this script by the exact search it also has (rann), so
# that both sides start from the same neighbours. `smooth = TRUE` is not here: Seurat 6.0.1
# stops on it with two modalities ("'x' must be an array of at least two dimensions"). 120 cells in three groups; the first
# modality separates the first group, the second the last. No two distances are equal.
suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(jsonlite)
})
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(script))
source(file.path(here, "..", "..", "tutorials", "r_versions.R"))

helper <- Seurat:::NNHelper
exact <- function(data, query = data, k, method, ...) helper(data = data, query = query, k = k,
                                                             method = "rann")
assignInNamespace("NNHelper", exact, "Seurat")

set.seed(7)
n <- 120
group <- rep(1:3, each = n / 3)
cells <- sprintf("c%03d", seq_len(n))
one <- matrix(rnorm(n * 4), n, 4)
one[, 1] <- one[, 1] + 4 * (group == 1)
two <- matrix(rnorm(n * 3), n, 3)
two[, 2] <- two[, 2] + 4 * (group == 3)
one <- round(one, 4)
two <- round(two, 4)
dimnames(one) <- list(cells, paste0("PC_", 1:4))
dimnames(two) <- list(cells, paste0("APC_", 1:3))

counts <- as(matrix(1, 2, n, dimnames = list(c("g1", "g2"), cells)), "dgCMatrix")
object <- CreateSeuratObject(counts)
object[["ADT"]] <- CreateAssay5Object(counts)
object[["pca"]] <- CreateDimReducObject(one, key = "PC_", assay = "RNA")
object[["apca"]] <- CreateDimReducObject(two, key = "APC_", assay = "ADT")

options <- list(
  defaults = list(),
  sd_scale = list(sd.scale = 1.7),
  narrow = list(sd.scale = 0.1),      # scores above 200, where Seurat cuts them
  no_l2_norm = list(l2.norm = FALSE),
  cross_constant = list(cross.contant.list = list(0.05, 0.05)),
  knn_range = list(knn.range = 12),
  prune_snn = list(prune.SNN = 0.2))
results <- lapply(options, function(more) {
  o <- suppressWarnings(do.call(FindMultiModalNeighbors, c(list(
    object, reduction.list = list("pca", "apca"), dims.list = list(1:4, 1:3), k.nn = 10,
    verbose = FALSE), modifyList(list(knn.range = 50), more))))
  snn <- as(o[["wsnn"]], "dgCMatrix")
  list(rna = unname(o$RNA.weight), adt = unname(o$ADT.weight),
       knn_edges = length(o[["wknn"]]@x), snn_edges = length(snn@x), snn_sum = sum(snn@x),
       snn_row = unname(snn[1, ]))
})
write_json(list(versions = r_versions("RANN"), one = unname(one), two = unname(two), k_nn = 10,
                results = results),
           file.path(here, "wnn_options_r_reference.json"), digits = NA, auto_unbox = TRUE)
cat("wrote wnn_options_r_reference.json\n")
