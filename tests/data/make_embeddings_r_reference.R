# UMAP, t-SNE and Harmony as Seurat runs them, with several seeds, for
# tests/test_embeddings_vs_seurat.py.
#
#   Rscript tests/data/make_embeddings_r_reference.R
#
# The three depend on random numbers, so no value can be compared. What the seeds of one tool
# have in common is each cell's neighbourhood, and the test asks the same of the two tools.
# The input is tests/data/integration, three batches of 720 cells in all, in the first 10 PCs
# of 100 variable genes. The layouts are rounded to 3 decimals, enough for their neighbours.
suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(script))
source(file.path(here, "..", "..", "tutorials", "r_versions.R"))
quiet <- function(x) suppressWarnings(suppressMessages(x))
n_seeds <- as.integer(Sys.getenv("SEEDS", "5"))      # more for a sweep
out_file <- Sys.getenv("OUT", file.path(here, "embeddings_r_reference.json"))

d <- file.path(here, "integration")
counts <- Read10X(d, gene.column = 1)
meta <- read.csv(file.path(d, "metadata.csv"), row.names = 1)
o <- CreateSeuratObject(counts[, rownames(meta)], meta.data = meta)
o <- FindVariableFeatures(NormalizeData(o, verbose = FALSE), nfeatures = 100, verbose = FALSE)
features <- VariableFeatures(o)
o <- RunPCA(ScaleData(o, verbose = FALSE), npcs = 10, approx = FALSE, verbose = FALSE)
flat <- function(x, digits) lapply(seq_len(ncol(x)), function(j) I(round(unname(x[, j]), digits)))
layout <- function(f) lapply(seq_len(n_seeds), function(s) flat(Embeddings(quiet(f(s))), 3))
umap <- layout(function(s) RunUMAP(o, dims = 1:10, seed.use = s, verbose = FALSE)[["umap"]])
tsne <- layout(function(s) RunTSNE(o, dims = 1:10, seed.use = s)[["tsne"]])
o[["RNA"]] <- split(o[["RNA"]], f = factor(o$batch))
harmony <- lapply(seq_len(n_seeds), function(s) {
  set.seed(s)
  x <- quiet(IntegrateLayers(o, method = HarmonyIntegration, orig.reduction = "pca",
                             new.reduction = "harmony", verbose = FALSE))
  flat(Embeddings(x[["harmony"]])[colnames(o), ], 3)
})
# The curve uwot fits to min.dist and spread. RunUMAP keeps it in the model it returns.
curves <- do.call(rbind, lapply(c(0.001, 0.1, 0.3, 0.5, 0.99), function(m) {
  model <- Misc(quiet(RunUMAP(o, dims = 1:10, min.dist = m, n.epochs = 1, return.model = TRUE,
                              verbose = FALSE))[["umap"]], "model")
  data.frame(min_dist = m, a = model$a, b = model$b)
}))
settings <- formals(HarmonyIntegration)[c("max.iter.cluster", "epsilon.cluster", "max.iter.harmony",
                                          "epsilon.harmony", "sigma", "tau", "block.size")]
library_settings <- unclass(harmony::harmony_options())
write_json(list(versions = r_versions(c("uwot", "Rtsne", "harmony")), features = I(features),
                pca = flat(abs(Embeddings(o[["pca"]])), 6), umap = umap, tsne = tsne, harmony = harmony,
                curves = curves, harmony_settings = lapply(settings, eval),
                harmony_library_settings = library_settings),
           out_file, digits = NA, auto_unbox = TRUE)
print(curves)
