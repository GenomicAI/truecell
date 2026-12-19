# What Seurat's FindTransferAnchors and TransferData return on tests/data/transfer,
# recorded for tests/test_transfer_vs_seurat.py.
#
#   python tests/data/make_transfer_bundle.py
#   Rscript tests/data/make_transfer_r_reference.R
#
# Every run uses Seurat's defaults except where its entry in `plan` says
# otherwise, and except the neighbour search: Seurat's default, annoy, is
# approximate, and truecell's is exact. FindTransferAnchors takes
# nn.method = "rann"; TransferData has no such argument and calls FindWeights,
# whose default is annoy, so FindWeights' default is switched to "rann" here.
# For the cca runs, RunCCA's truncated SVD (irlba, iterative) is swapped for an
# exact one too: in the cca run below, irlba moves the canonical vectors by up
# to 3e-5, which changes 4 of the 968 anchor scores by one shared neighbour and
# flips one near-tied label (0.414 against 0.415), with the same anchor pairs.
# The pcaproject runs keep RunPCA's irlba: on 70 features it agrees with an
# exact PCA to about 1e-11.
# The query is normalised and nothing else: FindTransferAnchors never reads a
# query's scale.data.
#
# The runs:
#   full, skewed, single  the three query make-ups, all defaults (k.filter = NA)
#   full_filtered         the anchor filter on, k.filter = 40
#   filter_subset         dims = 1:10, k.filter = 40, max.features = 30: the
#                         filter's genes (TopDimFeatures) are a strict subset
#   cca                   reduction = "cca" with dims = 3:12, weighted on the
#                         raw canonical vectors (weight.reduction = "cca"). The
#                         dimensions skipped are the ones that separate the cell
#                         types, so most labels are wrong on both sides; the run
#                         checks that dims are taken before L2 normalisation.
#   cca_raw               the same with scale = FALSE and l2.norm = FALSE
#   cca_filtered          cca, dims = c(2, 5, 9, 14), k.filter = 40 over the top
#                         genes of those dims (max.features = 20, so a strict
#                         subset), weighted on the normalised vectors
#                         (weight.reduction = "cca.l2")
#   unscaled              pcaproject with scale = FALSE and l2.norm = FALSE

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})

fw <- get("FindWeights", envir = asNamespace("Seurat"))
formals(fw)$nn.method <- "rann"
assignInNamespace("FindWeights", fw, ns = "Seurat")

# Seurat calls irlba through its imports environment; swap it there, for one run.
seurat_imports <- parent.env(asNamespace("Seurat"))
irlba_default <- get("irlba", envir = seurat_imports)
exact_svd <- function(A, nv, ...) {
  s <- svd(A, nu = nv, nv = nv)
  list(d = s$d[seq_len(nv)], u = s$u, v = s$v)
}
set_irlba <- function(f) {
  unlockBinding("irlba", seurat_imports)
  assign("irlba", f, envir = seurat_imports)
  lockBinding("irlba", seurat_imports)
}

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
d <- file.path(here, "transfer")

counts <- Read10X(d)
meta <- read.csv(file.path(d, "metadata.csv"), row.names = 1, stringsAsFactors = FALSE)
vf <- readLines(file.path(d, "variable_features.txt"))

ref_cells <- rownames(meta)[meta$object == "reference"]
reference <- CreateSeuratObject(counts[, ref_cells], meta.data = meta[ref_cells, ])
reference <- NormalizeData(reference, verbose = FALSE)
VariableFeatures(reference) <- vf

run_plan <- function(set, reduction = "pcaproject", dims = 1:30, k.filter = NA,
                     max.features = 200, scale = TRUE, l2.norm = TRUE,
                     weight.reduction = if (reduction == "cca") "cca" else "pcaproject") {
  list(set = set, reduction = reduction, dims = dims, k.filter = k.filter,
       max.features = max.features, scale = scale, l2.norm = l2.norm,
       weight.reduction = weight.reduction)
}
plan <- list(
  full = run_plan("full"),
  skewed = run_plan("skewed"),
  single = run_plan("single"),
  full_filtered = run_plan("full", k.filter = 40),
  filter_subset = run_plan("full", dims = 1:10, k.filter = 40, max.features = 30),
  cca = run_plan("full", reduction = "cca", dims = 3:12),
  cca_raw = run_plan("full", reduction = "cca", dims = 3:12, scale = FALSE,
                     l2.norm = FALSE),
  cca_filtered = run_plan("full", reduction = "cca", dims = c(2, 5, 9, 14),
                          k.filter = 40, max.features = 20,
                          weight.reduction = "cca.l2"),
  unscaled = run_plan("full", scale = FALSE, l2.norm = FALSE)
)

runs <- list()
for (name in names(plan)) {
  p <- plan[[name]]
  q_cells <- rownames(meta)[meta$object == "query" & meta[[paste0("in_", p$set)]]]
  query <- CreateSeuratObject(counts[, q_cells], meta.data = meta[q_cells, ])
  query <- NormalizeData(query, verbose = FALSE)

  if (p$reduction == "cca") set_irlba(exact_svd)
  anchors <- FindTransferAnchors(reference, query, reduction = p$reduction,
                                 dims = p$dims, k.filter = p$k.filter,
                                 max.features = p$max.features, scale = p$scale,
                                 l2.norm = p$l2.norm, nn.method = "rann",
                                 verbose = FALSE)
  pred <- TransferData(anchors, refdata = reference$type,
                       weight.reduction = p$weight.reduction, verbose = FALSE)
  set_irlba(irlba_default)

  a <- as.data.frame(slot(anchors, "anchors"))
  score_cols <- grep("^prediction\\.score\\.", colnames(pred), value = TRUE)
  run <- list(
    cells = I(q_cells),
    # The arguments for truecell: dims 0-based, k_filter null for NA.
    params = list(reduction = p$reduction, dims = I(as.integer(p$dims) - 1L),
                  k_filter = if (is.na(p$k.filter)) NULL else p$k.filter,
                  max_features = p$max.features, scale = p$scale,
                  l2_norm = p$l2.norm,
                  weight_l2 = endsWith(p$weight.reduction, ".l2")),
    features = I(slot(anchors, "anchor.features")),
    anchors = list(cell1 = I(as.integer(a$cell1)), cell2 = I(as.integer(a$cell2)),
                   score = I(a$score)),
    predicted_id = I(as.character(pred$predicted.id)),
    score_columns = I(score_cols),
    scores = lapply(setNames(score_cols, score_cols), function(col) I(pred[[col]]))
  )
  if (name == "full") {
    # The query's projection into the reference PCA, before L2 normalisation:
    # the first ten dimensions, cells in query order.
    emb <- Embeddings(slot(anchors, "object.list")[[1]][["pcaproject"]])
    query_rows <- grep("_query$", rownames(emb))
    run$projection <- lapply(1:10, function(j) I(signif(unname(emb[query_rows, j]), 12)))
  }
  runs[[name]] <- run
}

out <- list(
  seurat_version = as.character(packageVersion("Seurat")),
  call = paste("FindTransferAnchors(reference, query, nn.method = 'rann', ...);",
               "TransferData(anchors, refdata = reference$type) with FindWeights",
               "on exact neighbours; RunCCA on an exact SVD in the cca run"),
  runs = runs
)
write_json(out, file.path(here, "transfer_r_reference.json"), digits = NA, auto_unbox = TRUE,
           null = "null", pretty = FALSE)
cat("wrote", file.path(here, "transfer_r_reference.json"), "\n")
