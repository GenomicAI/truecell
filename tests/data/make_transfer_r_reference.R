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
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))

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

# MapQuery on the full query, as the reference-mapping tutorial runs it: the
# reference carries its own PCA (reference.reduction = "pca") and a UMAP model.
# ref.pca (IntegrateEmbeddings) is recorded whole, and so are the reference
# cells ProjectUMAP hands the UMAP model for each query cell (query_ref.nn).
# For ref.umap itself only the cell type around each query cell is recorded
# (the majority type of its 15 nearest reference cells in the reference UMAP):
# uwot and umap-learn lay out even the reference differently, so coordinates
# cannot be compared. ProjectUMAP's neighbour search is exact here as well:
# rann on L2-normalised embeddings ranks neighbours as annoy's cosine metric
# does. It hands uwot their distances as sqrt(2 (1 - cos)) where annoy's path
# hands it 1 - cos (as truecell does), so R's ref.umap here is not quite
# Seurat's default placement; the neighbour sets are the same.
# MapQuery calls ProjectUMAP with k.param = the UMAP model's n_neighbors.
ref_mq <- ScaleData(reference, features = vf, verbose = FALSE)
ref_mq <- RunPCA(ref_mq, features = vf, npcs = 30, verbose = FALSE)
umap_ref <- function(n.neighbors) {
  RunUMAP(ref_mq, dims = 1:30, reduction = "pca", return.model = TRUE,
          n.neighbors = n.neighbors, verbose = FALSE)
}
q_cells <- rownames(meta)[meta$object == "query" & meta$in_full]
map_one <- function(dims, k.weight, n.neighbors = 30, reduction = "pcaproject") {
  ref_mq <- umap_ref(n.neighbors)
  query <- NormalizeData(CreateSeuratObject(counts[, q_cells], meta.data = meta[q_cells, ]),
                         verbose = FALSE)
  if (reduction == "cca") {
    set_irlba(exact_svd)
    anchors <- FindTransferAnchors(ref_mq, query, reduction = "cca", dims = dims,
                                   nn.method = "rann", verbose = FALSE)
    set_irlba(irlba_default)
  } else {
    anchors <- FindTransferAnchors(ref_mq, query, reference.reduction = "pca",
                                   dims = dims, nn.method = "rann", verbose = FALSE)
  }
  query <- MapQuery(anchors, query = query, reference = ref_mq, refdata = ref_mq$type,
                    reference.reduction = "pca", reduction.model = "umap",
                    new.reduction.name = if (reduction == "cca") "mine" else NULL,
                    transferdata.args = list(k.weight = k.weight),
                    projectumap.args = list(nn.method = "rann", l2.norm = TRUE),
                    verbose = FALSE)
  ref_umap <- Embeddings(ref_mq[["umap"]])
  query_umap <- Embeddings(query[["ref.umap"]])
  near <- RANN::nn2(ref_umap, query_umap, k = 15)$nn.idx
  around <- apply(near, 1, function(i) names(which.max(table(factor(ref_mq$type[i],
                                                                    levels = unique(ref_mq$type))))))
  # ref.pca, or for cca anchors the query's canonical vectors, stored as "cca".
  stored <- if (reduction == "cca") "cca" else "ref.pca"
  ref_pca <- Embeddings(query[[stored]])[q_cells, ]
  nn <- Indices(query[["query_ref.nn"]])          # reference cells, 1-based
  # Euclidean on L2-normalised vectors (rann with l2.norm), sqrt(2 (1 - cos)).
  nn_dist <- Distances(query[["query_ref.nn"]])
  a <- as.data.frame(slot(anchors, "anchors"))
  list(
    params = list(dims = I(dims - 1L), k_weight = k.weight,
                  umap_n_neighbors = n.neighbors, reduction = reduction),
    cells = I(q_cells),
    anchors = nrow(a),
    reductions = I(Reductions(query)),
    predicted_id = I(as.character(query$predicted.id)),
    ref_pca = lapply(seq_len(ncol(ref_pca)), function(j) I(signif(unname(ref_pca[, j]), 12))),
    query_ref_nn = lapply(seq_len(nrow(nn)), function(i) I(nn[i, ] - 1L)),
    query_ref_dist = lapply(seq_len(nrow(nn_dist)),
                            function(i) I(signif(nn_dist[i, ], 12))),
    umap_neighbourhood = I(unname(around))
  )
}
map_query <- list(
  default = map_one(1:30, 50),
  # Dimensions that skip some, and another k.weight: ref.pca then has 13
  # columns, and ProjectUMAP searches the reference's neighbours over those
  # 13 PCs, not over the 30 its UMAP model was trained on.
  dims_subset = map_one(c(1:10, 12, 15, 20), 30),
  # A UMAP model trained on 15 neighbours: each query cell is placed from 15.
  umap15 = map_one(1:30, 50, n.neighbors = 15),
  # cca anchors over dims that skip the first two: no IntegrateEmbeddings, the
  # query's canonical vectors are stored as "cca" whatever new.reduction.name
  # says, and ProjectUMAP searches the reference's over the anchors' dimensions.
  # TransferData weighs on "cca", MapQuery's default for these anchors.
  cca = map_one(3:12, 50, reduction = "cca")
)

out <- list(
  versions = r_versions("uwot"),
  call = paste("FindTransferAnchors(reference, query, nn.method = 'rann', ...);",
               "TransferData(anchors, refdata = reference$type) with FindWeights",
               "on exact neighbours; RunCCA on an exact SVD in the cca run"),
  runs = runs,
  map_query = map_query
)
write_json(out, file.path(here, "transfer_r_reference.json"), digits = NA, auto_unbox = TRUE,
           null = "null", pretty = FALSE)
cat("wrote", file.path(here, "transfer_r_reference.json"), "\n")
