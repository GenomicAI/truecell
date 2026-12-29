# Seurat's answers for the most used functions on awkward input, for
# tests/test_core_calls_vs_seurat.py and tests/test_marker_calls_vs_seurat.py.
#
#   Rscript tests/data/make_core_calls_r_reference.R
#
# The input is tests/data/transfer (510 cells, 90 genes) with one cell emptied, one gene no
# cell has, one gene that is 2 in every other cell, a type of 3 cells, and a batch column
# whose second level has a fifth of the cells. `input` in the JSON says which, so that the
# tests make the same object. Neighbours are searched exactly (nn.method = "rann").
# FindConservedMarkers needs the package metap.
suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(jsonlite)
})
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(script))
source(file.path(here, "..", "..", "tutorials", "r_versions.R"))
quiet <- function(x) suppressWarnings(suppressMessages(x))

d <- file.path(here, "transfer")
counts <- as.matrix(Read10X(d))
meta <- read.csv(file.path(d, "metadata.csv"), row.names = 1, stringsAsFactors = FALSE)
counts <- counts[, rownames(meta)]
input <- list(empty_cell = colnames(counts)[5], absent_gene = rownames(counts)[7],
              constant_gene = rownames(counts)[8], rare_cells = colnames(counts)[11:13],
              every_fifth_cell_is = "b2", no_label = colnames(counts)[1:20])
counts[input$constant_gene, ] <- 2
counts[, input$empty_cell] <- 0
counts[input$absent_gene, ] <- 0
meta[input$rare_cells, "type"] <- "rare"
meta$batch <- ifelse(seq_len(nrow(meta)) %% 5 == 0, "b2", "b1")
genes <- rownames(counts)
cells <- colnames(counts)
object <- CreateSeuratObject(as(counts, "dgCMatrix"), meta.data = meta[, c("type", "batch")])
Idents(object) <- "type"

# A table as its row names, its column names and its rows. Large ones are cut to some cells.
table_of <- function(x) {
  x <- as.matrix(x)
  if (is.null(rownames(x)) && nrow(x) == length(cells)) rownames(x) <- cells
  if (is.null(colnames(x))) colnames(x) <- seq_len(ncol(x))
  list(rows = I(rownames(x)), columns = I(colnames(x)), values = unname(x))
}
some <- cells[c(1:16, seq(40, 510, 47))]
layer_of <- function(o, layer, g = genes[1:24]) table_of(as.matrix(LayerData(o, layer))[g, some])
norm <- function(...) quiet(NormalizeData(object, verbose = FALSE, ...))

core <- list()
core$log_normalize <- layer_of(norm(), "data")
core$clr_1 <- layer_of(norm(normalization.method = "CLR", margin = 1), "data")
core$clr_2 <- layer_of(norm(normalization.method = "CLR", margin = 2), "data")
core$percentage <- table_of(quiet(PercentageFeatureSet(object, pattern = "1$")))
object <- norm()
for (m in c("vst", "mvp", "disp"))
  core[[paste0("variable_", m)]] <-
    I(VariableFeatures(quiet(FindVariableFeatures(object, selection.method = m, nfeatures = 50, verbose = FALSE))))
object <- quiet(FindVariableFeatures(object, nfeatures = 60, verbose = FALSE))
scaled <- function(...) layer_of(quiet(ScaleData(object, features = genes, verbose = FALSE, ...)), "scale.data")
core$scale <- scaled()
core$scale_centre_only <- scaled(do.scale = FALSE)
core$scale_no_centre <- scaled(do.center = FALSE)
core$scale_max <- scaled(scale.max = 1.5)      # no value here reaches the default of 10
object <- quiet(ScaleData(object, verbose = FALSE))
object <- quiet(RunPCA(object, npcs = 12, verbose = FALSE))
core$pca <- list(embeddings = table_of(Embeddings(object, "pca")[some, ]),
                 loadings = table_of(Loadings(object, "pca")), stdev = Stdev(object, "pca"))
few <- c(VariableFeatures(object)[1:15], "not_a_gene")
part <- quiet(RunPCA(object, features = few, npcs = 5, verbose = FALSE))
core$pca_features <- list(features = I(few), embeddings = table_of(Embeddings(part, "pca")[some, ]),
                          stdev = Stdev(part, "pca"))
object <- quiet(FindNeighbors(object, dims = c(1, 3, 5), k.param = 15, nn.method = "rann", verbose = FALSE))
graph <- as(object@graphs$RNA_snn, "dgCMatrix")
core$neighbors <- list(edges = length(graph@x), sum = sum(graph@x),
                       part = table_of(as.matrix(graph[some, some])))
object <- quiet(FindClusters(object, resolution = c(0.4, 1.2), verbose = FALSE))
core$clusters <- list("0.4" = I(as.character(object$RNA_snn_res.0.4)),
                      "1.2" = I(as.character(object$RNA_snn_res.1.2)))
Idents(object) <- "type"
small <- quiet(subset(object, cells = cells[1:16]))
small <- quiet(FindNeighbors(small, dims = 1:5, nn.method = "rann", verbose = FALSE))
core$neighbors_of_16_cells <- table_of(as.matrix(small@graphs$RNA_snn))

unlabelled <- object
unlabelled$type[input$no_label] <- NA
Idents(unlabelled) <- "type"
average <- function(o, by, layer = "data")
  table_of(quiet(AverageExpression(o, layer = layer, group.by = by, verbose = FALSE))$RNA)
for (l in c("data", "counts", "scale.data"))
  core[[paste0("average_", l)]] <- average(object, c("type", "batch"), l)
core$average_missing_labels <- average(unlabelled, "type")
core$aggregate <- table_of(quiet(AggregateExpression(object, group.by = "type", verbose = FALSE))$RNA)
core$aggregate_normalized <- table_of(LayerData(quiet(AggregateExpression(
  object, group.by = "type", return.seurat = TRUE, verbose = FALSE)), "data"))
core$module_score <- table_of(quiet(AddModuleScore(object, list(genes[20:30]), ctrl = 5, nbin = 10))[["Cluster1"]])
cycle <- quiet(CellCycleScoring(object, s.features = genes[20:32], g2m.features = genes[40:55],
                                ctrl = 5, nbin = 10))
core$cell_cycle <- table_of(cycle[[c("S.Score", "G2M.Score")]])
core$phase <- I(unname(as.character(cycle$Phase)))
asked <- c("nCount_RNA", genes[1:3])
core$fetch <- table_of(FetchData(object, asked))
core$subset_idents <- table_of(FetchData(subset(object, idents = c("Mono", "rare")), asked))
rest <- subset(object, subset = type != "Tc" & nCount_RNA > 60)
core$subset_expression <- table_of(FetchData(rest, asked))
core$subset_variable <- I(VariableFeatures(quiet(FindVariableFeatures(rest, nfeatures = 30, verbose = FALSE))))

# ---- markers. `t` keeps Seurat's row order.
test_of <- function(...) table_of(quiet(FindMarkers(object, verbose = FALSE, ...)))
markers <- list()
for (test in c("wilcox", "t", "bimod", "LR", "roc", "negbinom", "poisson", "MAST")) {
  markers[[paste0(test, "_pair")]] <- test_of(ident.1 = "Mono", ident.2 = "Tc", test.use = test)
  markers[[paste0(test, "_rare")]] <- test_of(ident.1 = "rare", test.use = test)
}
markers$max_cells <- test_of(ident.1 = "Mono", ident.2 = "Tc", max.cells.per.ident = 40)
markers$features <- test_of(ident.1 = "Mono", features = genes[5:40])
markers$filters <- test_of(ident.1 = "Mono", min.pct = 0.3, logfc.threshold = 1, only.pos = TRUE)
markers$counts <- test_of(ident.1 = "Mono", slot = "counts")
markers$missing_labels <- table_of(quiet(FindMarkers(unlabelled, ident.1 = "Mono", verbose = FALSE)))
every <- quiet(FindAllMarkers(object, verbose = FALSE))
rownames(every) <- paste(every$cluster, every$gene)
markers$all <- table_of(every[, c("p_val", "avg_log2FC", "pct.1", "pct.2", "p_val_adj")])
markers$conserved <- table_of(quiet(FindConservedMarkers(
  object, ident.1 = "Mono", ident.2 = "Tc", grouping.var = "batch", verbose = FALSE)))

# The LR test with the deviance written out. glm's own deviance takes a fitted probability
# from a linear predictor limited to 30 in size, so a cell beyond that counts too much or too
# little. `furthest` is the largest linear predictor of the gene's fit.
data <- LayerData(object, "data")
exact <- function(first, second) {
  used <- if (is.null(second)) rep(TRUE, length(cells)) else object$type %in% c(first, second)
  y <- as.integer(object$type[used] == first)
  found <- markers[[if (first == "rare") "LR_rare" else "LR_pair"]]$rows
  out <- t(sapply(found, function(g) {
    b <- quiet(coef(glm(y ~ data[g, used], family = binomial)))
    eta <- b[1] + b[2] * data[g, used]
    deviance <- 2 * sum(ifelse(y == 1, log1p(exp(-eta)), log1p(exp(eta))))
    null <- quiet(glm(y ~ 1, family = binomial))$deviance
    c(pchisq(null - deviance, 1, lower.tail = FALSE), max(abs(eta)))
  }))
  colnames(out) <- c("p_val", "furthest")
  table_of(out)
}
markers$LR_pair_exact <- exact("Mono", "Tc")
markers$LR_rare_exact <- exact("rare", NULL)

write_json(list(versions = r_versions("metap"), input = input, core = core, markers = markers),
           file.path(here, "core_calls_r_reference.json"), auto_unbox = TRUE, digits = NA, na = "null")
