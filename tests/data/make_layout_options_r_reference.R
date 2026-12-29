# Seurat's layouts from other input than a PCA, and with options away from their defaults, for
# tests/test_layout_options_vs_seurat.py.
#
#   Rscript tests/data/make_layout_options_r_reference.R
#
# The input is that of make_embeddings_r_reference.R: three batches of 720 cells in all. The
# layouts are random, so three seeds of each are kept, rounded to 3 decimals, for the test to
# compare which cells lie next to each other. The curve uwot fits to spread is not random.
suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(script))
source(file.path(here, "..", "..", "tutorials", "r_versions.R"))
quiet <- function(x) suppressWarnings(suppressMessages(x))
said <- function(f) tryCatch({ quiet(f()); "nothing" }, error = conditionMessage)
n_seeds <- as.integer(Sys.getenv("SEEDS", "3"))
out_file <- Sys.getenv("OUT", file.path(here, "layout_options_r_reference.json"))

d <- file.path(here, "integration")
counts <- Read10X(d, gene.column = 1)
meta <- read.csv(file.path(d, "metadata.csv"), row.names = 1)
o <- CreateSeuratObject(counts[, rownames(meta)], meta.data = meta)
o <- FindVariableFeatures(NormalizeData(o, verbose = FALSE), nfeatures = 100, verbose = FALSE)
genes <- VariableFeatures(o)[1:40]
o <- RunPCA(ScaleData(o, verbose = FALSE), npcs = 10, approx = FALSE, verbose = FALSE)
cells <- colnames(o)[o$batch != "a"]
distances <- dist(Embeddings(o[["pca"]])[cells, 1:5], method = "manhattan")
layout <- function(f) lapply(seq_len(n_seeds), function(s) {
  x <- Embeddings(quiet(f(s)))
  lapply(1:2, function(j) I(round(unname(x[, j]), 3)))
})
layouts <- list(
  umap_features = layout(function(s) RunUMAP(o, features = genes, seed.use = s, verbose = FALSE)[["umap"]]),
  tsne_features = layout(function(s) RunTSNE(o, dims = NULL, features = genes, seed.use = s)[["tsne"]]),
  tsne_cells = layout(function(s) RunTSNE(o, dims = 1:10, cells = cells, seed.use = s)[["tsne"]]),
  tsne_distances = layout(function(s) RunTSNE(distances, seed.use = s, assay = "RNA")))
split_up <- o
split_up[["RNA"]] <- split(o[["RNA"]], f = factor(o$batch))
harmony <- function(...) lapply(seq_len(n_seeds), function(s) {
  set.seed(s)
  x <- quiet(IntegrateLayers(split_up, method = HarmonyIntegration, orig.reduction = "pca",
                             new.reduction = "h", verbose = FALSE, ...))
  x <- Embeddings(x[["h"]])[colnames(o), ]
  lapply(seq_len(ncol(x)), function(j) I(round(unname(x[, j]), 3)))
})
layouts$harmony_tau <- harmony(tau = 200)
curves <- do.call(rbind, lapply(c(0.7, 2, 5), function(spread) {
  model <- Misc(quiet(RunUMAP(o, dims = 1:10, min.dist = 0.3, spread = spread, n.epochs = 1,
                              return.model = TRUE, verbose = FALSE))[["umap"]], "model")
  data.frame(spread = spread, a = model$a, b = model$b)
}))
model <- Misc(quiet(RunUMAP(o, dims = 1:10, a = 1.2, b = 0.9, n.epochs = 1, return.model = TRUE,
                            verbose = FALSE))[["umap"]], "model")
refused <- list(
  two_inputs = said(function() RunUMAP(o, dims = 1:10, features = genes)),
  few_features = said(function() RunUMAP(o, features = genes[1])))
write_json(list(versions = r_versions(c("uwot", "Rtsne", "harmony")), variable = I(VariableFeatures(o)),
                genes = I(genes), cells = I(cells), layouts = layouts, curves = curves,
                given_curve = list(a = model$a, b = model$b), refused = refused,
                distances = I(signif(as.numeric(distances)[1:5], 10))),
           out_file, digits = NA, auto_unbox = TRUE)
print(curves)
print(unlist(refused))
print(unlist(list(model$a, model$b)))
