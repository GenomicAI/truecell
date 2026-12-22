# How Seurat combines three or more batches without a reference, recorded for
# tests/test_guide_tree_vs_seurat.py (#350).
#
#   python tests/data/make_integration_bundle.py
#   Rscript tests/data/make_guide_tree_r_reference.R
#
#   trees    BuildSampleTree on anchor counts and batch sizes drawn at random, many of
#            them equal: hclust's choice between equally close pairs
#   layers   IntegrateLayers on batches of tests/data/integration merged in the order
#            given, dims = 1:15, k.weight = 30: the first two dimensions it returns.
#            Without six genes (G151 to G156) that batch a does not express once d is
#            taken out: whether RunCCA keeps one hangs on the last digits of its value.
#   data     FindIntegrationAnchors and IntegrateData, dims = 1:15, k.filter = 60 (cca),
#            k.weight = 30: three integrated features
#
# Batch d is the first 110 cells of a, taken out of it, so four batches can be combined
# two and two. Each run is Seurat's default tree or the sample.tree given, with
# preserve.order as given. SVDs and neighbour searches are exact, as in
# make_rpca_r_reference.R.

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
options(future.globals.maxSize = 2 * 1024^3)

seurat_imports <- parent.env(asNamespace("Seurat"))
exact_svd <- function(A, nv, ...) {
  s <- svd(as.matrix(A), nu = nv, nv = nv)
  list(d = s$d[seq_len(nv)], u = s$u, v = s$v)
}
unlockBinding("irlba", seurat_imports)
assign("irlba", exact_svd, envir = seurat_imports)
lockBinding("irlba", seurat_imports)
nn_helper <- Seurat:::NNHelper
assignInNamespace("NNHelper", function(..., method) nn_helper(..., method = "rann"), "Seurat")

# ---- trees -------------------------------------------------------------------
set.seed(350)
trees <- lapply(1:60, function(k) {
  n <- 3 + k %% 5
  sizes <- sample(c(100, 200, 300), n, replace = TRUE)
  counts <- matrix(0, n, n)
  similar <- matrix(0, n, n)
  similar[upper.tri(similar, diag = TRUE)] <- NA
  for (j in seq_len(n - 1)) for (i in (j + 1):n) {
    counts[i, j] <- 100 * sample(1:4, 1)
    similar[i, j] <- 2 * counts[i, j] / min(sizes[i], sizes[j])   # CountAnchors
  }
  list(sizes = I(sizes), counts = counts, merge = Seurat:::BuildSampleTree(similar))
})

# ---- batches -----------------------------------------------------------------
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
counts <- Read10X(file.path(here, "integration"), gene.column = 1)
meta <- read.csv(file.path(here, "integration", "metadata.csv"), row.names = 1)
features <- unlist(fromJSON(file.path(here, "rpca_r_reference.json"))$integration_features)
expressed <- setdiff(features, paste0("G", 151:156))
make <- function(batches) {
  if ("d" %in% batches) meta$batch[which(meta$batch == "a")[1:110]] <- "d"
  lapply(batches, function(b) {
    cells <- rownames(meta)[meta$batch == b]
    o <- CreateSeuratObject(counts[, cells], meta.data = meta[cells, ])
    VariableFeatures(o) <- features
    NormalizeData(o, verbose = FALSE)
  })
}
common <- JoinLayers(merge(make("a")[[1]], unlist(lapply(c("b", "c"), make))))
VariableFeatures(common) <- features
common <- RunPCA(ScaleData(common, verbose = FALSE), npcs = 20, verbose = FALSE)

two_and_two <- rbind(c(-1, -2), c(-3, -4), c(1, 2))
last_first <- rbind(c(-2, -3), c(-1, 1))
cases <- list(
  list(batches = c("c", "b", "a")),
  list(batches = c("a", "b", "c", "d")),
  list(batches = c("c", "b", "a"), sample_tree = last_first),
  list(batches = c("c", "b", "a"), sample_tree = last_first, preserve_order = TRUE),
  list(batches = c("d", "c", "b", "a"), sample_tree = two_and_two))
filled <- function(case, method) list(
  method = method, batches = I(case$batches), sample_tree = case$sample_tree,
  preserve_order = isTRUE(case$preserve_order))

layers_of <- function(case, method) {
  objects <- make(case$batches)
  o <- JoinLayers(merge(objects[[1]], objects[-1]))
  features <- expressed
  VariableFeatures(o) <- features
  o <- ScaleData(o, verbose = FALSE)
  o[["pca"]] <- CreateDimReducObject(Embeddings(common, "pca")[colnames(o), ],
                                     loadings = Loadings(common, "pca"), key = "PC_")
  o[["RNA"]] <- split(o[["RNA"]], f = factor(o$batch, levels = case$batches))
  o <- suppressWarnings(IntegrateLayers(
    o, method = if (method == "cca") CCAIntegration else RPCAIntegration,
    orig.reduction = "pca", new.reduction = "new", features = features, dims = 1:15,
    k.weight = 30, sample.tree = case$sample_tree,
    preserve.order = isTRUE(case$preserve_order), verbose = FALSE))
  c(filled(case, method),
    list(abs_embedding = unname(signif(abs(Embeddings(o, "new")[colnames(common), 1:2]), 10))))
}
data_of <- function(case, method) {
  objects <- lapply(make(case$batches), function(o) {
    RunPCA(ScaleData(o, verbose = FALSE), npcs = 15, verbose = FALSE)
  })
  set <- suppressWarnings(FindIntegrationAnchors(
    objects, anchor.features = features, reduction = method, dims = 1:15, k.filter = 60,
    nn.method = "rann", verbose = FALSE))
  o <- suppressWarnings(IntegrateData(
    set, dims = 1:15, k.weight = 30, sample.tree = case$sample_tree,
    preserve.order = isTRUE(case$preserve_order), verbose = FALSE))
  values <- as.matrix(GetAssayData(o, assay = "integrated", layer = "data"))
  a <- as.data.frame(slot(set, "anchors"))
  c(filled(case, method),
    list(n_anchors = nrow(a) / 2, cells = I(colnames(o)[c(1, ncol(o))]),
         features = I(features[1:3]),
         integrated = unname(signif(t(values[features[1:3], colnames(common)]), 10))))
}
each <- function(run) unlist(lapply(c("cca", "rpca"), function(m) lapply(cases, run, m)),
                             recursive = FALSE)

out <- list(versions = r_versions(), trees = trees,
            cells = I(colnames(common)), layers = each(layers_of), data = each(data_of))
write_json(out, file.path(here, "guide_tree_r_reference.json"), digits = NA,
           auto_unbox = TRUE, null = "null", pretty = FALSE)
cat("wrote", file.path(here, "guide_tree_r_reference.json"), "\n")
