# Seurat's integration of SCTransformed samples, for tests/test_sct_integration_vs_seurat.py
# (#486, #487, #488).
#
#   Rscript tests/data/make_sct_integration_reference.R
#
# The counts are tests/data/integration, 60 cells of each batch. truecell fits its own models
# here, from the same counts. "different" takes some variable genes out of batch b.
# Exact methods where Seurat's are approximate, as in make_integration_r_reference.R: every
# neighbour search is "rann", and irlba an exact SVD.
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
unlockBinding("irlba", seurat_imports)
assign("irlba", function(A, nv, ...) {
  s <- svd(A, nu = nv, nv = nv)
  list(d = s$d[seq_len(nv)], u = s$u, v = s$v)
}, envir = seurat_imports)
lockBinding("irlba", seurat_imports)

quiet <- function(e) {
  capture.output(value <- suppressMessages(suppressWarnings(e)))    # IntegrateData prints
  value
}
x <- Read10X(file.path(here, "integration"), gene.column = 1)
meta <- read.csv(file.path(here, "integration", "metadata.csv"), row.names = 1)
sizes <- c(a = 90, b = 70, c = 60)
cells <- lapply(names(sizes), function(b) {
  own <- rownames(meta)[meta$batch == b]
  own[round(seq(1, length(own), length.out = sizes[[b]]))]
})
make <- function(i, without = character()) {
  o <- CreateSeuratObject(x[setdiff(rownames(x), without), cells[[i]]])
  o$batch <- names(sizes)[i]
  o
}
fit <- function(o, n = 60) quiet(SCTransform(o, variable.features.n = n, verbose = FALSE))
rows_of <- function(set) {
  a <- as.data.frame(slot(set, "anchors"))
  a <- a[a$dataset1 < a$dataset2, ]
  list(dataset1 = I(a$dataset1 - 1L), cell1 = I(a$cell1 - 1L), dataset2 = I(a$dataset2 - 1L),
       cell2 = I(a$cell2 - 1L), score = I(a$score))
}
all_cells <- unlist(cells)

# PrepSCTIntegration -> FindIntegrationAnchors -> IntegrateData
objects <- lapply(1:3, function(i) fit(make(i)))
genes <- quiet(SelectIntegrationFeatures(objects, nfeatures = 50, verbose = FALSE))
ready <- quiet(PrepSCTIntegration(objects, anchor.features = genes, verbose = FALSE))
clipped <- quiet(PrepSCTIntegration(objects, anchor.features = genes, sct.clip.range = c(-1, 2),
                                    verbose = FALSE))
residuals <- function(l) lapply(l, function(o) unname(LayerData(o, "scale.data")[genes, ]))
ready <- lapply(ready, function(o) quiet(RunPCA(o, npcs = 10, features = genes, verbose = FALSE)))
anchors <- function(...) quiet(FindIntegrationAnchors(
  ready, anchor.features = genes, normalization.method = "SCT", dims = 1:10, verbose = FALSE, ...))
integrated <- function(set, ...) {
  o <- quiet(IntegrateData(set, normalization.method = "SCT", dims = 1:10, k.weight = 20,
                           verbose = FALSE, ...))
  a <- o[["integrated"]]
  some <- genes[1:6]
  list(some = I(some), data = unname(as.matrix(LayerData(a, "data"))[some, all_cells]),
       scale.data = unname(as.matrix(LayerData(a, "scale.data"))[some, all_cells]),
       variable = I(VariableFeatures(a)), models = I(levels(a)),
       model_cells = I(rownames(a@SCTModel.list[[1]]@cell.attributes)))
}
sets <- list(cca = anchors(k.filter = 30), unfiltered = anchors(k.filter = NA),
             reference = anchors(k.filter = 30, reference = 1),
             rpca = anchors(reduction = "rpca"))
listed <- list(
  variable = lapply(objects, function(o) I(VariableFeatures(o))), genes = I(genes),
  residuals = residuals(ready), clipped = residuals(clipped[2]),
  anchors = lapply(sets, rows_of), integrated = lapply(sets[c("cca", "reference", "rpca")], integrated))
# features.to.integrate with variable genes that are not anchor genes: their residuals are computed
more <- head(setdiff(unique(unlist(lapply(objects, VariableFeatures))), genes), 5)
more <- more[vapply(more, function(g) all(vapply(objects, function(o) g %in% rownames(o[["SCT"]]), NA)), NA)]
wide <- quiet(IntegrateData(sets$cca, normalization.method = "SCT", dims = 1:10, k.weight = 20,
                            verbose = FALSE, features.to.integrate = c(genes, more)))[["integrated"]]
listed$wider <- list(more = I(more), genes = I(rownames(wide)),
                     data = unname(as.matrix(LayerData(wide, "data"))[more, all_cells]))

# IntegrateLayers on an SCT assay with one model for each batch: from split counts, and merged
layers_of <- function(o, features = NULL) {
  o <- quiet(RunPCA(o, npcs = 10, verbose = FALSE))
  run <- function(method, ...) {
    v <- quiet(IntegrateLayers(o, method = method, orig.reduction = "pca", new.reduction = "new",
                               normalization.method = "SCT", dims = 1:10, k.weight = 20,
                               verbose = FALSE, ...))
    unname(Embeddings(v[["new"]])[all_cells, ])
  }
  list(pca = unname(Embeddings(o[["pca"]])[all_cells, ]), cca = run(CCAIntegration),
       rpca = run(RPCAIntegration))
}
split_fit <- function(without = character()) {
  parts <- lapply(1:3, function(i) make(i, if (i == 2) without else character()))
  fit(quiet(merge(parts[[1]], parts[-1])))
}
merged_fit <- function(without = character()) {
  parts <- lapply(1:3, function(i) fit(make(i, if (i == 2) without else character())))
  o <- quiet(merge(parts[[1]], parts[-1]))
  VariableFeatures(o) <- quiet(SelectSCTIntegrationFeatures(o, nfeatures = 60, verbose = FALSE))
  o
}
assay_of <- function(o) {
  a <- o[["SCT"]]
  s <- LayerData(a, "scale.data")
  c(list(variable = I(VariableFeatures(a)), genes = I(rownames(a)), scaled = I(rownames(s)),
         models = lapply(unname(a@SCTModel.list), function(m) I(rownames(m@feature.attributes)))),
    list(scaled_values = I(some <- rownames(s)[seq(1, nrow(s), 5)]),
         residuals = unname(s[some, all_cells]),
         counts = I(Matrix::colSums(LayerData(a, "counts")[, all_cells]))))
}
split <- split_fit()
merged <- merged_fit()
without <- genes[c(2, 5, 9)]
out <- list(
  versions = r_versions("RANN"), cells = lapply(cells, I), listed = listed,
  layers = list(split = layers_of(split), merged = layers_of(merged)),
  different = list(without = I(without), split = assay_of(split_fit(without)),
                   merged = assay_of(merged_fit(without))))
write_json(out, file.path(here, "sct_integration_r_reference.json"), digits = 7, auto_unbox = TRUE)
cat("wrote sct_integration_r_reference.json\n")
