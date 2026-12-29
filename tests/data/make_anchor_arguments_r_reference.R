# Seurat's answers for the arguments of label transfer and integration that choose what goes in,
# for tests/test_anchor_arguments_vs_seurat.py.
#
#   Rscript tests/data/make_anchor_arguments_r_reference.R
#
# Several references, chosen dimensions, assays, genes to integrate and another space for the
# anchor weights; the query's PCA in place of the reference's, and several sets of labels in one
# call. The input is tests/data/transfer and tests/data/integration. Every neighbour search is
# exact (rann) and RunCCA and RunPCA have an exact SVD, as in make_transfer_r_reference.R.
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
said <- function(f) tryCatch({ quiet(f()); "nothing" }, error = conditionMessage)
# Of a table of anchors: how many, the sums, and every tenth in a fixed order.
anchors_of <- function(set) {
  x <- as.data.frame(slot(set, "anchors"))
  if (!"dataset1" %in% colnames(x)) x[, c("dataset1", "dataset2")] <- rep(1:2, each = nrow(x))
  x <- x[x$dataset1 < x$dataset2, ]
  x <- x[order(x$dataset1, x$dataset2, x$cell1, x$cell2), ]
  some <- x[seq(1, nrow(x), 10), ]
  list(n = nrow(x), sums = I(c(sum(x$cell1 - 1), sum(x$cell2 - 1))), score = sum(x$score),
       some = list(dataset1 = I(some$dataset1 - 1L), dataset2 = I(some$dataset2 - 1L),
                   cell1 = I(some$cell1 - 1L), cell2 = I(some$cell2 - 1L), score = short(some$score)))
}

# ---- integration -------------------------------------------------------------------------
d <- file.path(here, "integration")
counts <- as.matrix(Read10X(d, gene.column = 1))
meta <- read.csv(file.path(d, "metadata.csv"), row.names = 1)
in_batch <- split(rownames(meta), meta$batch)
# A fourth batch: every second cell of c. And another assay: the same counts, but halved in
# every third gene, so that its anchors are others.
in_batch$d <- in_batch$c[c(FALSE, TRUE)]
in_batch$c <- setdiff(in_batch$c, in_batch$d)
halved <- counts
halved[seq(1, nrow(counts), 3), ] <- floor(halved[seq(1, nrow(counts), 3), ] / 2)
one <- function(cells) {
  o <- quiet(CreateSeuratObject(as(counts[, cells], "dgCMatrix")))
  o[["ALT"]] <- quiet(CreateAssay5Object(as(halved[, cells], "dgCMatrix")))
  quiet(NormalizeData(NormalizeData(o, verbose = FALSE), assay = "ALT", verbose = FALSE))
}
objects <- lapply(in_batch[c("a", "b", "c", "d")], one)
features <- quiet(SelectIntegrationFeatures(
  lapply(objects, FindVariableFeatures, nfeatures = 100, verbose = FALSE), nfeatures = 60, verbose = FALSE))
three <- lapply(split(rownames(meta), meta$batch), one)
genes <- c(features[c(1, 25, 50)], setdiff(rownames(counts), features)[1:2])
# The PCA of all cells together, a space every batch has a place in.
whole <- quiet(NormalizeData(CreateSeuratObject(as(counts[, rownames(meta)], "dgCMatrix")), verbose = FALSE))
whole$batch <- meta$batch
VariableFeatures(whole) <- features
whole <- quiet(RunPCA(ScaleData(whole, verbose = FALSE), npcs = 12, verbose = FALSE))
pca <- whole[["pca"]]
own <- lapply(three, function(o) CreateDimReducObject(Embeddings(pca)[colnames(o), 1:8], key = "PC_", assay = "RNA"))
some <- seq(1, nrow(meta), 9)
find <- function(objs = three, ...) {
  args <- modifyList(list(object.list = objs, anchor.features = features, dims = 1:10, k.filter = NA,
                          verbose = FALSE), list(...))
  if (identical(args$reduction, "rpca")) args$object.list <- lapply(objs, function(o)
    quiet(RunPCA(ScaleData(o, features = features, verbose = FALSE), features = features, npcs = 10, verbose = FALSE)))
  quiet(do.call(FindIntegrationAnchors, args))
}
integrated <- function(set, rows = genes[1:3], ...) {
  o <- quiet(IntegrateData(set, k.weight = 30, verbose = FALSE, ...))
  x <- as.matrix(LayerData(o, "data", assay = "integrated"))
  list(n_genes = nrow(x), values = lapply(rows, function(g) short(x[g, rownames(meta)[some]])))
}
moved <- function(set, ...) {
  o <- quiet(IntegrateEmbeddings(set, reductions = pca, new.reduction.name = "new", k.weight = 30, verbose = FALSE, ...))
  x <- Embeddings(o[["new"]])[rownames(meta)[some], ]
  lapply(seq_len(ncol(x)), function(j) short(x[, j]))
}
skip <- c(1:3, 5:10)
sets <- list(
  all_pairs = find(),
  one = find(reference = 1),
  two = find(reference = c(3, 1)),
  two_of_four = find(objects, reference = c(2, 4)),
  three_of_four = find(objects, reference = c(1, 2, 4)),
  two_rpca = find(reference = c(1, 3), reduction = "rpca"),
  dims = find(dims = skip),
  dims_rpca = find(dims = skip, reduction = "rpca"),
  no_l2 = find(l2.norm = FALSE),
  no_l2_rpca = find(l2.norm = FALSE, reduction = "rpca"),
  max_features = find(max.features = 25, k.filter = 100),
  assay = find(assay = rep("ALT", 3)))
corrected <- list(
  two = integrated(sets$two, dims = 1:10),
  two_of_four = integrated(sets$two_of_four, dims = 1:10),
  three_of_four = integrated(sets$three_of_four, dims = 1:10),
  two_rpca = integrated(sets$two_rpca, dims = 1:10),
  dims = integrated(sets$all_pairs, dims = c(1, 3:6)),
  assay = integrated(sets$assay, dims = 1:10),
  genes = integrated(sets$all_pairs, dims = 1:10, rows = genes, features.to.integrate = c(features, genes[4:5])),
  genes_onto_one = integrated(sets$one, dims = 1:10, rows = genes, features.to.integrate = c(features, genes[4:5])),
  weights = integrated(sets$all_pairs, weight.reduction = list(pca, pca, pca)),
  weights_two = integrated(sets$two, weight.reduction = list(pca, pca, pca)))
# Only some of the anchor genes: the genes of the last call, without the others.
few <- c(features[1:20])
full <- quiet(IntegrateData(sets$all_pairs, dims = 1:10, k.weight = 30, verbose = FALSE))
part <- quiet(IntegrateData(sets$all_pairs, dims = 1:10, k.weight = 30, features.to.integrate = few, verbose = FALSE))
gap <- abs(as.matrix(LayerData(part, "data", assay = "integrated")) -
             as.matrix(LayerData(full, "data", assay = "integrated"))[few, colnames(part)])
embeddings <- list(two = moved(sets$two))
pair <- find(three[1:2])
pair_embedding <- function(...) {
  cells <- unlist(lapply(three[1:2], colnames))
  x <- quiet(IntegrateEmbeddings(pair, reductions = subset(pca, cells = cells), new.reduction.name = "new",
                                 k.weight = 30, verbose = FALSE, ...))
  x <- Embeddings(x[["new"]])[cells[seq(1, length(cells), 9)], ]
  lapply(seq_len(ncol(x)), function(j) short(x[, j]))
}
embeddings$pair <- pair_embedding()
embeddings$pair_weights <- pair_embedding(weight.reduction = list(own[[1]], own[[2]]))

layered <- function(method, ...) {
  o <- whole
  o[["RNA"]] <- split(o[["RNA"]], f = factor(o$batch))
  o <- quiet(IntegrateLayers(o, method = method, orig.reduction = "pca", new.reduction = "new",
                             features = features, k.weight = 30, verbose = FALSE, ...))
  x <- Embeddings(o[["new"]])[rownames(meta)[some], ]
  lapply(seq_len(ncol(x)), function(j) short(x[, j]))
}
layers <- list(
  cca_two = layered(CCAIntegration, dims = 1:10, reference = c(1, 3)),
  rpca_two = layered(RPCAIntegration, dims = 1:10, reference = c(1, 3)),
  cca_dims = layered(CCAIntegration, dims = skip),
  rpca_dims = layered(RPCAIntegration, dims = skip))

# ---- label transfer ----------------------------------------------------------------------
d <- file.path(here, "transfer")
counts <- as.matrix(Read10X(d))
info <- read.csv(file.path(d, "metadata.csv"), row.names = 1, stringsAsFactors = FALSE)
variable <- readLines(file.path(d, "variable_features.txt"))
ref_cells <- rownames(info)[info$object == "reference"]
query_cells <- rownames(info)[info$object == "query" & info$in_full]
halved <- counts
halved[seq(1, nrow(counts), 3), ] <- floor(halved[seq(1, nrow(counts), 3), ] / 2)
make <- function(cells, npcs = 20) {
  o <- quiet(CreateSeuratObject(as(counts[, cells], "dgCMatrix")))
  o[["ALT"]] <- quiet(CreateAssay5Object(as(halved[, cells], "dgCMatrix")))
  o <- quiet(NormalizeData(NormalizeData(o, verbose = FALSE), assay = "ALT", verbose = FALSE))
  VariableFeatures(o) <- variable
  quiet(RunPCA(ScaleData(o, verbose = FALSE), npcs = npcs, verbose = FALSE))
}
reference <- make(ref_cells)
reference$type <- info[ref_cells, "type"]
# Labels spread over every type: with the types themselves nearly every score is 0 or 1.
reference$spread <- rep_len(c("x", "y", "z"), length(ref_cells))
reference <- quiet(RunUMAP(reference, dims = 1:15, return.model = TRUE, verbose = FALSE))
query <- make(query_cells)
# Other variable genes in the query, so that it matters whose are used.
VariableFeatures(query) <- variable[11:length(variable)]
anchor <- function(...) quiet(FindTransferAnchors(reference, query, dims = 1:10, verbose = FALSE, ...))
scores <- function(set, ...) {
  p <- quiet(TransferData(set, refdata = reference$spread, verbose = FALSE, ...))
  c(list(predicted = I(as.character(p$predicted.id))),
    lapply(c(x = "x", y = "y", z = "z"), function(l) short(p[[paste0("prediction.score.", l)]])))
}
found <- list(
  plain = anchor(), npcs = anchor(npcs = 12),
  project_query = anchor(project.query = TRUE),
  project_query_stored = anchor(project.query = TRUE, reference.reduction = "pca", features = variable),
  assays = anchor(reference.assay = "ALT", query.assay = "ALT", features = variable),
  query_assay = anchor(query.assay = "ALT"),
  cca = anchor(reduction = "cca"))
labels <- list(
  project_query = scores(found$project_query),
  assays = scores(found$assays),
  dims = scores(found$plain, dims = c(1, 3:6)),
  dims_l2 = scores(found$plain, dims = c(1, 3:6), l2.norm = TRUE),
  harmony = scores(found$plain, weight.reduction = query[["pca"]], dims = c(1:2, 4:9)))
# "pca" needs the query, and then the scores come back in an assay of it.
o <- quiet(TransferData(found$plain, refdata = list(own = "spread"), reference = reference, query = query,
                        weight.reduction = "pca", dims = 1:8, verbose = FALSE))
x <- as.matrix(GetAssayData(o, assay = "prediction.score.own", layer = "data"))
labels$own_pca <- c(list(predicted = I(as.character(o$predicted.own))),
                    lapply(c(x = "x", y = "y", z = "z"), function(l) short(x[l, ])))

# MapQuery with two sets of labels and an assay, and a UMAP from the first 6 dimensions. The
# exact search is Euclidean, so l2.norm makes it MapQuery's cosine distance.
stored <- anchor(reference.reduction = "pca")
map <- function(...) quiet(MapQuery(stored, query = query, reference = reference,
  refdata = list(cell_type = "type", spread = "spread", imputed = "ALT"), reference.reduction = "pca",
  reduction.model = "umap", projectumap.args = list(l2.norm = TRUE), verbose = FALSE, ...))
some_cells <- seq(1, length(query_cells), 10)
near_of <- function(o) lapply(some_cells, function(i) I(sort(Indices(o[["query_ref.nn"]])[i, ]) - 1L))
o <- map(reference.dims = 1:6)
wrote <- setdiff(colnames(o[[]]), colnames(query[[]]))
imputed <- as.matrix(GetAssayData(o, assay = "imputed", layer = "data"))
score_table <- as.matrix(GetAssayData(o, assay = "prediction.score.spread", layer = "data"))
map_query <- list(
  columns = I(sort(wrote)), assays = I(setdiff(Assays(o), Assays(query))),
  cell_type = I(as.character(o$predicted.cell_type)), cell_type_score = short(o$predicted.cell_type.score),
  spread = I(as.character(o$predicted.spread)), spread_score = short(o$predicted.spread.score),
  score_labels = I(rownames(score_table)), scores = lapply(1:3, function(i) short(score_table[i, some_cells])),
  imputed_genes = I(variable[1:3]), imputed = lapply(variable[1:3], function(g) short(imputed[g, some_cells])),
  all_dims = near_of(map()), six_dims = near_of(o),
  three_to_eight = near_of(map(reference.dims = 3:8, query.dims = 3:8)))

# ---- what Seurat refuses -----------------------------------------------------------------
refused <- list(
  weight_reduction_cells = said(function() IntegrateData(pair, weight.reduction = list(own[[1]], own[[1]]), k.weight = 30)),
  weight_reduction_single = said(function() IntegrateData(sets$all_pairs, weight.reduction = pca, k.weight = 30)),
  reference_number = said(function() FindIntegrationAnchors(three, anchor.features = features, reference = c(1, 5), dims = 1:10)),
  project_query_cca = said(function() anchor(project.query = TRUE, reduction = "cca")),
  weight_dims = said(function() TransferData(found$plain, refdata = reference$spread, dims = 1:12)),
  weight_reduction_dims = said(function() TransferData(found$plain, refdata = reference$spread, weight.reduction = query[["pca"]])),
  weight_reduction_name = said(function() TransferData(found$plain, refdata = reference$spread, weight.reduction = "cca")))

out <- list(versions = r_versions("RANN"), features = I(features), genes = I(genes), some = I(some - 1L),
            batch_d = I(in_batch$d), sets = lapply(sets, anchors_of), corrected = corrected,
            few_genes = list(n = length(few), largest_gap = max(gap)), embeddings = embeddings, layers = layers,
            pca = lapply(seq_len(12), function(j) short(Embeddings(pca)[, j])),
            query_cells = I(query_cells), some_cells = I(some_cells - 1L),
            transfer = lapply(found, anchors_of), labels = labels, map_query = map_query, refused = refused)
write_json(out, file.path(here, "anchor_arguments_r_reference.json"), digits = NA, auto_unbox = TRUE, null = "null")
print(unlist(refused))
print(sapply(c(sets, found), function(s) nrow(slot(s, "anchors"))))
print(max(gap))
print(wrote)
