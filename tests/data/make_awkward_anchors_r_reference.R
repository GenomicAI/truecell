# Seurat's answers for label transfer and integration on awkward input, for
# tests/test_awkward_anchors_vs_seurat.py.
#
#   Rscript tests/data/make_awkward_anchors_r_reference.R
#
# The input is tests/data/transfer and tests/data/integration, changed in one way per run:
# a cell without counts, genes a dataset lacks or has no counts for, reference cells without
# a label, a label of 3 cells, a matrix instead of labels, batches of very different sizes,
# batches without a cell type in common. `changes` in the JSON names the cells and genes, so
# that the tests make the same objects. Every neighbour search is exact (rann) and RunCCA has
# an exact SVD, as in make_transfer_r_reference.R.
suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(jsonlite)
})
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(script))
source(file.path(here, "..", "..", "tutorials", "r_versions.R"))
quiet <- function(x) suppressWarnings(suppressMessages(x))

imports <- parent.env(asNamespace("Seurat"))
unlockBinding("irlba", imports)
assign("irlba", function(A, nv, ...) {
  s <- svd(as.matrix(A), nu = nv, nv = nv)
  list(d = s$d[seq_len(nv)], u = s$u, v = s$v)
}, envir = imports)
lockBinding("irlba", imports)
nn_helper <- Seurat:::NNHelper
assignInNamespace("NNHelper", function(..., method) nn_helper(..., method = "rann"), "Seurat")

short <- function(x) I(signif(unname(x), 10))
said <- function(f) tryCatch({ f(); "nothing" }, error = conditionMessage)

# ---- label transfer ----------------------------------------------------------------------
d <- file.path(here, "transfer")
counts <- as.matrix(Read10X(d))
meta <- read.csv(file.path(d, "metadata.csv"), row.names = 1, stringsAsFactors = FALSE)
variable <- readLines(file.path(d, "variable_features.txt"))
ref_cells <- rownames(meta)[meta$object == "reference"]
query_cells <- rownames(meta)[meta$object == "query" & meta$in_full]
changes <- list(empty_cells = c(ref_cells[5], query_cells[5]), genes = variable[1:15],
                rare_cells = ref_cells[1:3], small_query = query_cells[c(1:3, 100:102, 200:201)])
make <- function(m, features = NULL) {
  o <- quiet(NormalizeData(CreateSeuratObject(as(m, "dgCMatrix")), verbose = FALSE))
  if (!is.null(features)) VariableFeatures(o) <- features
  o
}
# Three labels spread over every type: with the types themselves nearly every score is 0 or 1.
spread <- function(labels) rep_len(labels, length(ref_cells))
transfer <- function(refdata = spread(c("x", "y", "z")), ref = counts[, ref_cells],
                     query = counts[, query_cells], ...) {
  anchors <- quiet(FindTransferAnchors(make(ref, variable), make(query), dims = 1:10, verbose = FALSE))
  p <- quiet(TransferData(anchors, refdata = refdata, verbose = FALSE, ...))
  a <- as.data.frame(slot(anchors, "anchors"))
  out <- list(cell1 = I(a$cell1 - 1L), cell2 = I(a$cell2 - 1L), score = short(a$score))
  if (is.data.frame(p)) {
    scores <- grep("^prediction\\.score\\.(?!max)", colnames(p), perl = TRUE)
    c(out, list(columns = I(colnames(p)), predicted = I(as.character(p$predicted.id)),
                scores = lapply(unname(as.list(p[, scores])), short)))
  } else {
    p <- as.matrix(GetAssayData(p, layer = "data"))
    c(out, list(genes = I(rownames(p)), imputed = lapply(seq_len(nrow(p)), function(i) short(p[i, ]))))
  }
}
emptied <- counts
emptied[, changes$empty_cells] <- 0
silent <- counts[, query_cells]
silent[changes$genes, ] <- 0
some_missing <- spread(c("x", "y", "z"))
some_missing[seq(1, length(ref_cells), 7)] <- NA
rare <- meta[ref_cells, "type"]
rare[1:3] <- "rare"
mapping <- list(
  labels_missing = transfer(some_missing),
  empty_cells = transfer(ref = emptied[, ref_cells], query = emptied[, query_cells]),
  genes_absent = transfer(query = counts[!rownames(counts) %in% changes$genes, query_cells]),
  genes_silent = transfer(query = silent),
  rare_label = transfer(rare),
  odd_labels = transfer(spread(c("T cell_1", "B-cell", "CD4+ T"))),
  matrix = transfer(as.matrix(GetAssayData(make(counts[, ref_cells]), layer = "data"))[1:6, ])
)
refused <- list(
  small_query = said(function() transfer(query = counts[, changes$small_query])),
  k_weight = said(function() transfer(k.weight = 400)),
  number_labels = said(function() transfer(spread(c(10, 2, 1)))))

# MapQuery with all of it at once: cells without counts, labels missing, a label of 3 cells,
# genes the query has no counts for.
map_query <- local({
  silent[, changes$empty_cells[2]] <- 0
  reference <- make(emptied[, ref_cells], variable)
  reference <- quiet(RunPCA(ScaleData(reference, verbose = FALSE), npcs = 20, verbose = FALSE))
  reference <- quiet(RunUMAP(reference, dims = 1:20, return.model = TRUE, verbose = FALSE))
  labels <- rare
  labels[seq(6, length(labels), 7)] <- NA
  anchors <- quiet(FindTransferAnchors(reference, make(silent), reference.reduction = "pca",
                                       dims = 1:10, verbose = FALSE))
  q <- quiet(MapQuery(anchors, query = make(silent), reference = reference, refdata = labels,
                      reference.reduction = "pca", reduction.model = "umap",
                      projectumap.args = list(l2.norm = TRUE), verbose = FALSE))
  some <- c(1:12, seq(20, length(query_cells), 10))
  near <- Indices(q[["query_ref.nn"]])
  list(anchors = nrow(slot(anchors, "anchors")), predicted = I(as.character(q$predicted.id)),
       score = short(q$predicted.id.score), some = I(some - 1L),
       ref_pca = lapply(some, function(i) short(Embeddings(q[["ref.pca"]])[i, ])),
       neighbours = lapply(some, function(i) I(sort(near[i, ]) - 1L)))
})

# ---- integration -------------------------------------------------------------------------
d <- file.path(here, "integration")
counts <- as.matrix(Read10X(d, gene.column = 1))
meta <- read.csv(file.path(d, "metadata.csv"), row.names = 1)
batch <- function(b, keep = TRUE) counts[, rownames(meta)[meta$batch == b & keep]]
one <- function(m) {
  o <- quiet(CreateSeuratObject(as(m, "dgCMatrix")))
  o <- quiet(FindVariableFeatures(NormalizeData(o, verbose = FALSE), nfeatures = 100, verbose = FALSE))
  quiet(ScaleData(o, verbose = FALSE))
}
a <- batch("a")
b <- batch("b")
features <- quiet(SelectIntegrationFeatures(list(one(a), one(b)), nfeatures = 60, verbose = FALSE))
changes$features <- I(features)
changes$empty_b <- colnames(b)[7]
changes$silent_b <- I(features[1:10])
changes$few_b <- I(colnames(b)[c(1:11, 81:91, 171:181)])
no_counts <- b
no_counts[, changes$empty_b] <- 0
silent_b <- b
silent_b[changes$silent_b, ] <- 0
anchors_of <- function(set) {
  x <- as.data.frame(slot(set, "anchors"))
  x <- x[x$dataset1 < x$dataset2, ]
  x <- x[order(x$dataset1, x$dataset2, x$cell1, x$cell2), ]
  list(dataset1 = I(x$dataset1 - 1L), cell1 = I(x$cell1 - 1L), dataset2 = I(x$dataset2 - 1L),
       cell2 = I(x$cell2 - 1L), score = short(x$score))
}
find <- function(ms, use = features, ...) quiet(FindIntegrationAnchors(
  lapply(ms, one), anchor.features = use, dims = 1:10, verbose = FALSE, ...))
expression_of <- function(set, ms) {
  o <- quiet(IntegrateData(set, dims = 1:10, k.weight = 30, verbose = FALSE))
  as.matrix(LayerData(o, "data", assay = "integrated"))[, unlist(lapply(ms, colnames))]
}
integrate <- function(ms, ..., genes = features[c(1:2, 11:13)]) {
  set <- find(ms, ...)
  x <- expression_of(set, ms)
  c(anchors_of(set), list(n_genes = nrow(x), genes = I(genes),
                          integrated = lapply(genes, function(g) short(x[g, ]))))
}
lacking_b <- b[!rownames(b) %in% changes$silent_b, ]
shared <- setdiff(features, changes$silent_b)
type <- function(b) meta$type[meta$batch == b]
expression <- list(
  sizes_differ = integrate(list(a, b[, changes$few_b])),
  type_missing = integrate(list(a, b[, type("b") != "Bc"])),
  nothing_shared = integrate(list(a[, type("a") == "Bc"], b[, type("b") != "Bc"])),
  # The filter compares a cell without counts with every other at the same distance, so that
  # rounding decides which anchors of it stay. The run goes without the filter.
  empty_cell = integrate(list(a, no_counts, batch("c")), k.filter = NA),
  genes_silent = integrate(list(a, silent_b)),
  genes_absent = integrate(list(a, lacking_b), use = shared, genes = features[11:13]))
# The same with the genes batch b lacks among the anchor genes. Seurat keeps them, with values
# for the cells of b, and the correction of every other gene changes too.
kept <- expression_of(find(list(a, lacking_b)), list(a, lacking_b))
without <- expression_of(find(list(a, lacking_b), use = shared), list(a, lacking_b))
genes_kept <- list(n_genes = nrow(kept), mean_in_b = mean(kept[changes$silent_b, colnames(b)]),
                   others_move = max(abs(kept[shared, ] - without[shared, ])))
refused$batch_of_30 <- said(function() find(list(a, b[, changes$few_b[c(1:10, 12:21, 23:32)]])))
refused$batch_of_31 <- said(function() find(list(a, b[, changes$few_b[1:31]])))

# IntegrateLayers: the same batches in one object, on its own PCA.
layered <- function(ms, method) {
  o <- quiet(CreateSeuratObject(as(do.call(cbind, ms), "dgCMatrix")))
  o$batch <- rep(letters[seq_along(ms)], sapply(ms, ncol))
  o <- quiet(NormalizeData(o, verbose = FALSE))
  VariableFeatures(o) <- features
  o <- quiet(RunPCA(ScaleData(o, verbose = FALSE), npcs = 10, verbose = FALSE))
  o[["RNA"]] <- split(o[["RNA"]], f = factor(o$batch))
  o <- quiet(IntegrateLayers(o, method = method, orig.reduction = "pca", new.reduction = "new",
                             features = features, dims = 1:10, k.weight = 30, verbose = FALSE))
  x <- Embeddings(o[["new"]])[unlist(lapply(ms, colnames)), ]
  some <- sort(unique(c(seq(1, nrow(x), 6), (ncol(ms[[1]]) + 1):(ncol(ms[[1]]) + 12))))
  list(some = I(some - 1L), embedding = lapply(some, function(i) short(x[i, ])))
}
layers <- list()
for (m in c("cca", "rpca")) {
  method <- list(cca = CCAIntegration, rpca = RPCAIntegration)[[m]]
  layers[[m]] <- list(
    sizes_differ = layered(list(a, b[, changes$few_b]), method),
    type_missing = layered(list(a, b[, type("b") != "Bc"]), method),
    empty_cell = layered(list(a, no_counts, batch("c")), method))
}

out <- list(versions = r_versions("RANN"), changes = changes, mapping = mapping, map_query = map_query,
            integration = expression, genes_kept = genes_kept, layers = layers, refused = refused)
write_json(out, file.path(here, "awkward_anchors_r_reference.json"), digits = NA, auto_unbox = TRUE,
           na = "null", null = "null")
print(unlist(refused))
print(unlist(genes_kept))
print(c(sapply(mapping, function(x) length(x$score)), map_query = map_query$anchors,
        sapply(expression, function(x) length(x$score))))
