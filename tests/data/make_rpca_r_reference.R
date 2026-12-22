# What Seurat's reciprocal PCA anchors are on tests/data/integration, recorded for
# tests/test_rpca_anchors_vs_seurat.py (#230).
#
#   python tests/data/make_integration_bundle.py
#   Rscript tests/data/make_rpca_r_reference.R
#
# Three batches, each normalised, scaled on its own 100 variable features and given
# its own PCA, then FindIntegrationAnchors(reduction = "rpca") with batch a as the
# reference and exact neighbours (nn.method = "rann"). RunPCA's truncated SVD is
# swapped for an exact one, as in make_integration_r_reference.R.
#
#   own            each PCA on that batch's variable features, 20 PCs, dims 1:20
#   own_unscaled   as own, with scale = FALSE: each batch's scale.data as it is
#   more_pcs       as own, 40 PCs in the PCA and dims 1:10
#   anchor_pca     each PCA on the 150 anchor features, 20 PCs, dims 1:20
#   split          one PCA of the merged batches, which each batch keeps its part of
#
# `layers` are runs of IntegrateLayers(RPCAIntegration) on batches merged in the order
# given: the anchors it finds and the reduction it returns.
#
#   larger_first   a (250 cells) then b (240): b is corrected onto a
#   smaller_first  b then a: b again, now the first object of the pair
#   three          c, b, a with reference = 3: the two smaller ones onto a
#   three_tree     the same without a reference: Seurat's default, a guide tree over
#                  every pair (reduction only)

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

# IntegrateEmbeddings has no nn.method to pass on: its weights are searched with annoy.
nn_helper <- Seurat:::NNHelper
assignInNamespace("NNHelper", function(..., method) nn_helper(..., method = "rann"), "Seurat")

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
features <- SelectIntegrationFeatures(unname(objects), nfeatures = 150, verbose = FALSE)

# Reference-to-query rows, cells as 0-based positions in their own batch.
table_of <- function(anchorset, reference = 1) {
  a <- as.data.frame(slot(anchorset, "anchors"))
  a <- a[a$dataset1 == reference, ]
  a <- a[order(a$dataset2, a$cell1, a$cell2), ]
  list(dataset2 = I(a$dataset2 - 1L), cell1 = I(a$cell1 - 1L), cell2 = I(a$cell2 - 1L),
       score = I(signif(a$score, 12)))
}
run_one <- function(objects, dims, scale = TRUE) {
  set <- suppressWarnings(FindIntegrationAnchors(
    unname(objects), anchor.features = features, reference = 1, reduction = "rpca",
    dims = seq_len(dims), scale = scale, nn.method = "rann", verbose = FALSE))
  c(list(dims = dims, scale = scale), table_of(set))
}
pca <- function(npcs, features = NULL) lapply(objects, function(o) {
  RunPCA(o, features = features, npcs = npcs, verbose = FALSE)
})

own <- pca(20)
on_anchors <- lapply(objects, function(o) {
  RunPCA(ScaleData(o, features = features, verbose = FALSE), features = features,
         npcs = 20, verbose = FALSE)
})
whole <- JoinLayers(merge(objects[[1]], objects[-1]))
VariableFeatures(whole) <- features
whole <- RunPCA(ScaleData(whole, verbose = FALSE), npcs = 20, verbose = FALSE)
parts <- lapply(batches, function(b) subset(whole, cells = colnames(objects[[b]])))

# IntegrateLayers, with the anchor set it builds taken on the way.
seen <- new.env()
trace(Seurat:::IntegrateEmbeddings.IntegrationAnchorSet, print = FALSE,
      where = asNamespace("Seurat"),
      tracer = quote(assign("set", anchorset, envir = get("seen", envir = globalenv()))))
layers_of <- function(order, reference = NULL, anchored_to = reference) {
  cells <- unlist(lapply(objects[order], colnames), use.names = FALSE)
  o <- JoinLayers(merge(objects[[order[1]]], unname(objects[order[-1]])))
  VariableFeatures(o) <- features
  o <- ScaleData(o, verbose = FALSE)               # IntegrateLayers uses scaled features only
  o[["pca"]] <- CreateDimReducObject(Embeddings(whole, "pca")[cells, ],
                                     loadings = Loadings(whole, "pca"), key = "PC_")
  o[["RNA"]] <- split(o[["RNA"]], f = factor(o$batch, levels = order))
  stopifnot(identical(colnames(o), cells),
            identical(Layers(o, search = "data"), paste0("data.", order)))
  o <- suppressWarnings(IntegrateLayers(
    o, method = RPCAIntegration, orig.reduction = "pca", new.reduction = "rpca",
    features = features, dims = 1:15, k.weight = 30, nn.method = "rann",
    reference = reference, verbose = FALSE))
  c(list(batches = I(order), dims = 15, k_weight = 30),
    if (!is.null(anchored_to)) table_of(seen$set, anchored_to),
    list(abs_embedding = unname(signif(abs(Embeddings(o, "rpca")[cells, ]), 10))))
}

out <- list(
  versions = r_versions(),
  variable_features = lapply(objects, function(o) I(VariableFeatures(o))),
  integration_features = I(features),
  runs = list(
    own = run_one(own, 20),
    own_unscaled = run_one(own, 20, scale = FALSE),
    more_pcs = run_one(pca(40), 10),
    anchor_pca = run_one(on_anchors, 20),
    split = run_one(parts, 20)),
  layers = list(
    larger_first = layers_of(c("a", "b"), anchored_to = 1),
    smaller_first = layers_of(c("b", "a"), anchored_to = 2),
    three = layers_of(c("c", "b", "a"), reference = 3),
    three_tree = layers_of(c("c", "b", "a"))))
write_json(out, file.path(here, "rpca_r_reference.json"), digits = NA,
           auto_unbox = TRUE, null = "null", pretty = FALSE)
print(sapply(out$runs, function(r) length(r$score))); print(sapply(out$layers, function(r) length(r$score)))
