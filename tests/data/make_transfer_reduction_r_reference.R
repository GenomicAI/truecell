# What Seurat's FindTransferAnchors, TransferData and MapQuery return on
# tests/data/transfer with reference.reduction and normalization.method = "SCT",
# recorded for tests/test_transfer_reduction_vs_seurat.py.
#
#   Rscript tests/data/make_transfer_reduction_r_reference.R
#
# The neighbour searches are exact (rann) for the same reason as in
# make_transfer_r_reference.R. MapQuery runs without a UMAP model: what it adds is
# tested there. For the SCT runs the reference's model parameters are recorded, so
# truecell maps with the same model and the fit itself is not part of the comparison.
#
# The runs, all with reference.reduction = "pca" unless they say otherwise:
#   lacks        the query has none of the first 8 PCA genes
#   filtered     features = 40 of the 70 PCA genes, dims = 1:10, k.filter = 40 over
#                the top 30 genes (TopDimFeatures) of the whole stored PCA
#   unscaled     dims = c(1:5, 9, 12), scale = FALSE, l2.norm = FALSE
#   sct          an SCT reference, a query with counts only
#   sct_lacks    the same, the query without 8 of the PCA genes
#   sct_own_pca  no reference.reduction, and a scale.data that lacks 15 of the
#                anchor features, which GetResidual computes
#   sct_query    an SCT query with recompute.residuals = FALSE, and
#                normalization.method left at its default: Seurat switches to SCT
#   sct_models   a reference merged from two SCTransform fits (80 and 160 cells)

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))

fw <- get("FindWeights", envir = asNamespace("Seurat"))
formals(fw)$nn.method <- "rann"
assignInNamespace("FindWeights", fw, ns = "Seurat")

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
d <- file.path(here, "transfer")
counts <- Read10X(d)
meta <- read.csv(file.path(d, "metadata.csv"), row.names = 1, stringsAsFactors = FALSE)
vf <- readLines(file.path(d, "variable_features.txt"))
ref_cells <- rownames(meta)[meta$object == "reference"]
q_cells <- rownames(meta)[meta$object == "query" & meta$in_full]
make <- function(cells, genes = rownames(counts)) {
  NormalizeData(CreateSeuratObject(counts[genes, cells], meta.data = meta[cells, ]),
                verbose = FALSE)
}
sct <- function(obj) {
  suppressMessages(suppressWarnings(SCTransform(obj, vst.flavor = "v2", verbose = FALSE)))
}
model_of <- function(m) {
  fa <- slot(m, "feature.attributes")
  stopifnot(identical(slot(m, "arguments")$min_variance_original, "umi_median"))
  list(cells = I(rownames(slot(m, "cell.attributes"))), genes = I(rownames(fa)),
       theta = I(fa$theta), intercept = I(fa[["(Intercept)"]]), slope = I(fa$log_umi),
       residual_mean = I(fa$residual_mean),
       clip = I(slot(m, "arguments")$sct.clip.range),
       min_variance = slot(m, "arguments")$min_variance)
}
models_of <- function(obj) lapply(unname(slot(obj[["SCT"]], "SCTModel.list")), model_of)

record <- function(reference, query, ..., normalize = "LogNormalize", dims = 1:30,
                   map = TRUE) {
  # FindTransferAnchors edits its arguments through the calling frames, and an SCT
  # run given `query` as an unevaluated call projects other values than the same
  # run given an object (281 anchors against 244 for sct_lacks).
  force(reference)
  force(query)
  anchors <- suppressWarnings(FindTransferAnchors(
    reference, query, normalization.method = normalize, dims = dims,
    nn.method = "rann", verbose = FALSE, ...))
  pred <- TransferData(anchors, refdata = reference$type, verbose = FALSE)
  a <- as.data.frame(slot(anchors, "anchors"))
  emb <- Embeddings(slot(anchors, "object.list")[[1]][["pcaproject"]])
  score_cols <- grep("^prediction\\.score\\.", colnames(pred), value = TRUE)
  out <- list(
    genes_query = nrow(query), dims = I(as.integer(dims) - 1L),
    features = I(slot(anchors, "anchor.features")),
    anchors = list(cell1 = I(as.integer(a$cell1) - 1L),
                   cell2 = I(as.integer(a$cell2) - 1L),
                   score = I(a$score)),
    projection = lapply(1:5, function(j) {
      I(signif(unname(emb[grep("_query$", rownames(emb)), j]), 10))
    }),
    predicted_id = I(as.character(pred$predicted.id)),
    scores = lapply(setNames(score_cols, score_cols), function(col) I(pred[[col]]))
  )
  if (map) {
    mapped <- suppressWarnings(MapQuery(
      anchors, query = query, reference = reference, refdata = reference$type,
      reference.reduction = "pca", verbose = FALSE))
    stopifnot(identical(unname(mapped$predicted.id), unname(pred$predicted.id)))
    e <- Embeddings(mapped[["ref.pca"]])
    out$ref_pca <- lapply(seq_len(ncol(e)), function(j) I(signif(unname(e[, j]), 10)))
  }
  out
}

# ---- LogNormalize ------------------------------------------------------------
reference <- make(ref_cells)
VariableFeatures(reference) <- vf
reference <- ScaleData(reference, features = vf, verbose = FALSE)
reference <- RunPCA(reference, features = vf, npcs = 30, verbose = FALSE)
query <- make(q_cells)
runs <- list(
  lacks = record(reference, make(q_cells, setdiff(rownames(counts), vf[1:8])),
                 reference.reduction = "pca"),
  filtered = record(reference, query, reference.reduction = "pca", features = vf[1:40],
                    dims = 1:10, k.filter = 40, max.features = 30),
  unscaled = record(reference, query, reference.reduction = "pca", dims = c(1:5, 9, 12),
                    scale = FALSE, l2.norm = FALSE, map = FALSE)
)

# ---- SCT ---------------------------------------------------------------------
sct_ref <- sct(make(ref_cells))
sct_vf <- VariableFeatures(sct_ref)[1:60]
with_pca <- function(obj) {
  VariableFeatures(obj) <- sct_vf
  RunPCA(obj, features = sct_vf, npcs = 30, verbose = FALSE)
}
sct_ref <- with_pca(sct_ref)
runs$sct <- record(sct_ref, query, normalize = "SCT", reference.reduction = "pca",
                   dims = 1:20)
runs$sct_lacks <- record(sct_ref, make(q_cells, setdiff(rownames(counts), sct_vf[1:8])),
                         normalize = "SCT", reference.reduction = "pca", dims = 1:20)
short <- sct_ref
kept <- slot(short[["SCT"]], "scale.data")
slot(short[["SCT"]], "scale.data") <- kept[rownames(kept) %in% sct_vf[1:45], ]
runs$sct_own_pca <- record(short, query, normalize = "SCT", dims = 1:20, map = FALSE)
sct_query <- sct(query)
runs$sct_query <- record(sct_ref, sct_query, reference.reduction = "pca", dims = 1:20,
                         recompute.residuals = FALSE)
part <- rep(c("a", "b", "b"), length.out = length(ref_cells))
merged <- with_pca(merge(sct(make(ref_cells[part == "a"])), sct(make(ref_cells[part == "b"]))))
runs$sct_models <- record(merged, query, normalize = "SCT",
                          reference.reduction = "pca", dims = 1:20)

out <- list(
  versions = r_versions(),
  variable_features = I(vf), sct_features = I(sct_vf),
  query_cells = I(q_cells), merged_cells = I(colnames(merged)),
  models = list(reference = models_of(sct_ref), query = models_of(sct_query),
                merged = models_of(merged)),
  runs = runs
)
write_json(out, file.path(here, "transfer_reduction_r_reference.json"), digits = NA,
           auto_unbox = TRUE)
