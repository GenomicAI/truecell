# The options of the core functions and the marker functions, alone and combined, on the
# awkward object of make_core_calls_r_reference.R, for tests/test_core_options_vs_seurat.py
# (#499, #500, #501, #502). That script goes first: the object is described in its output.
#
#   Rscript tests/data/make_core_options_r_reference.R
suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
source(file.path(here, "..", "..", "tutorials", "r_versions.R"))
quiet <- function(x) suppressWarnings(suppressMessages(x))

d <- file.path(here, "transfer")
input <- fromJSON(file.path(here, "core_calls_r_reference.json"))$input
counts <- as.matrix(quiet(Read10X(d)))
meta <- read.csv(file.path(d, "metadata.csv"), row.names = 1, stringsAsFactors = FALSE)
counts <- counts[, rownames(meta)]
counts[input$constant_gene, ] <- 2
counts[, input$empty_cell] <- 0
counts[input$absent_gene, ] <- 0
meta[input$rare_cells, "type"] <- "rare"
cells <- colnames(counts)
genes <- rownames(counts)
meta$batch <- ifelse(seq_along(cells) %% 5 == 0, "b2", "b1")
meta$some <- replace(meta$batch, seq_len(20), NA)          # the first 20 cells have no value
meta$third <- seq_along(cells) %% 3                         # numbers
meta$solo <- replace(rep("rest", length(cells)), 7, "one")  # a group of one cell
meta$depth <- log1p(colSums(counts))
object <- CreateSeuratObject(as(counts, "dgCMatrix"),
                             meta.data = meta[, c("type", "batch", "some", "third", "solo", "depth")])
Idents(object) <- "type"
object <- quiet(NormalizeData(object, verbose = FALSE))

table_of <- function(x) {
  x <- as.matrix(x)
  if (is.null(colnames(x))) colnames(x) <- seq_len(ncol(x))
  list(rows = I(rownames(x)), columns = I(colnames(x)), values = unname(x))
}
shown <- cells[c(1:16, seq(40, 510, 47))]

# ---- find_markers
one <- function(...) table_of(quiet(FindMarkers(object, verbose = FALSE, ...)))
markers <- list(
  group_by = one(ident.1 = "b2", ident.2 = "b1", group.by = "batch"),
  group_by_missing = one(ident.1 = "b2", group.by = "some", logfc.threshold = 0),
  group_by_numbers = one(ident.1 = 1, group.by = "third"),
  subset_ident = one(ident.1 = "b2", ident.2 = "b1", group.by = "batch", subset.ident = "Mono"),
  subset_two_idents = one(ident.1 = "b2", group.by = "batch", subset.ident = c("Mono", "Tc"),
                          test.use = "t"),
  subset_latent = one(ident.1 = "b2", ident.2 = "b1", group.by = "batch", subset.ident = "Tc",
                      test.use = "negbinom", latent.vars = "depth"),
  min_diff_pct = one(ident.1 = "Mono", ident.2 = "Tc", min.diff.pct = 0.2),
  min_diff_pct_rare = one(ident.1 = "rare", min.diff.pct = 0.5, test.use = "t"),
  min_diff_pct_roc = one(ident.1 = "Mono", ident.2 = "Tc", min.diff.pct = 0.1, test.use = "roc"),
  min_cells_feature = one(ident.1 = "b2", ident.2 = "b1", group.by = "batch", subset.ident = "Mono",
                          test.use = "poisson", min.cells.feature = 25, logfc.threshold = 0),
  min_cells_feature_default = one(ident.1 = "rare", test.use = "negbinom", logfc.threshold = 0),
  all_together = one(ident.1 = "b2", ident.2 = "b1", group.by = "batch",
                     subset.ident = c("Mono", "Bc"), min.diff.pct = 0.05, test.use = "poisson",
                     min.cells.feature = 25, latent.vars = "depth", logfc.threshold = 0))

# ---- find_all_markers. Rows are named by cluster and gene.
every <- function(...) {
  out <- quiet(FindAllMarkers(object, verbose = FALSE, ...))
  rownames(out) <- paste(out$cluster, out$gene)
  table_of(out[, setdiff(colnames(out), c("cluster", "gene"))])
}
all <- list(
  group_by = every(group.by = "batch", return.thresh = 0.5),
  features = every(features = genes[5:30]),
  features_reversed = every(features = rev(genes[5:30]), test.use = "t"),
  latent_vars = every(test.use = "negbinom", latent.vars = "depth"),
  latent_vars_batch = every(test.use = "poisson", latent.vars = "batch", group.by = "third",
                            return.thresh = 0.5),
  min_diff_pct = every(min.diff.pct = 0.3),
  min_cells_feature = every(test.use = "poisson", min.cells.feature = 60, return.thresh = 1.1,
                            logfc.threshold = 0))

# ---- find_conserved_markers
kept <- function(...) table_of(quiet(FindConservedMarkers(
  object, ident.1 = "Mono", ident.2 = "Tc", grouping.var = "batch", verbose = FALSE, ...)))
conserved <- list(
  latent_vars = kept(test.use = "negbinom", latent.vars = "depth"),
  max_cells = kept(max.cells.per.ident = 25, random.seed = 7),
  min_diff_pct = kept(min.diff.pct = 0.1),
  min_cells_feature = kept(test.use = "poisson", min.cells.feature = 30, logfc.threshold = 0))

# ---- scale_data
values <- function(o, ...) as.matrix(LayerData(quiet(
  ScaleData(o, features = genes, verbose = FALSE, ...)), "scale.data"))
part <- function(x) table_of(x[c(1:24, 60:70), shown])
# Each group in an object of its own. With split.by and vars.to.regress together, ScaleData
# binds the regressed groups one after another and then names the columns as if the cells had
# not moved, so its values belong to other cells unless the groups already stand in order.
by_itself <- function(by, ...) {
  out <- matrix(0, length(genes), length(cells), dimnames = list(genes, cells))
  for (group in unique(by)) {
    own <- cells[by == group]
    out[, own] <- values(quiet(subset(object, cells = own)), ...)
  }
  out
}
in_order <- cells[order(object$type, method = "radix")]
sorted <- quiet(CreateSeuratObject(as(counts[, in_order], "dgCMatrix"), meta.data = object[[]][in_order, ]))
sorted <- quiet(NormalizeData(sorted, verbose = FALSE))
alone <- by_itself(object$type, vars.to.regress = "depth")
stopifnot(
  identical(values(object, split.by = "type"), by_itself(object$type)),
  # its own call, on cells that already stand in the groups' order, gives each its value ...
  max(abs(values(sorted, split.by = "type", vars.to.regress = "depth")[, cells] - alone)) < 1e-10,
  # ... and on mixed cells it does not
  max(abs(values(object, split.by = "type", vars.to.regress = "depth") - alone)) > 1)
scale <- list(
  split = part(values(object, split.by = "type")),
  split_numbers = part(values(object, split.by = "third", do.scale = FALSE)),
  split_missing = part(values(object, split.by = "some")),
  split_solo = part(values(object, split.by = "solo")),
  split_solo_no_scale = part(values(object, split.by = "solo", do.scale = FALSE, do.center = FALSE)),
  split_no_centre = part(values(object, split.by = "batch", do.center = FALSE)),
  split_regress = part(alone),
  poisson = part(values(object, model.use = "poisson", vars.to.regress = "depth")),
  negbinom = part(values(object, model.use = "negbinom", vars.to.regress = c("depth", "batch"))),
  poisson_split = part(by_itself(object$batch, model.use = "poisson", vars.to.regress = "depth")),
  poisson_no_variables = part(values(object, model.use = "poisson")))

# Genes glm.nb stops on: one with a single value, one with a single extreme cell.
set.seed(1)
depth <- round(sample(seq(2, 6, length.out = 60)), 3)
few <- rbind(constant = rep(3, 60), extreme = replace(rep(1:3, 20), which.max(depth), 1e4),
             usual = rpois(60, exp(depth / 3)), other = rnbinom(60, mu = 4, size = 2))
colnames(few) <- paste0("c", 1:60)
tiny <- quiet(NormalizeData(CreateSeuratObject(as(few, "dgCMatrix")), verbose = FALSE))
tiny$depth <- depth
fitted <- function(model) table_of(as.matrix(LayerData(quiet(ScaleData(
  tiny, features = rownames(few), vars.to.regress = "depth", model.use = model, verbose = FALSE)),
  "scale.data")))
scale$unfitted <- list(counts = table_of(few), depth = depth, negbinom = fitted("negbinom"),
                       poisson = fitted("poisson"))

# ---- the smaller options
percentage <- quiet(PercentageFeatureSet(object, features = c(genes[1:4], "not_a_gene")))
named <- function(x, n) table_of(matrix(x, dimnames = list(names(x), n)))
# On its v5 assay Seurat 6.0.1 accepts loess.span and clip.max and does nothing with them.
older <- CreateSeuratObject(CreateAssayObject(as(counts, "dgCMatrix")))
vst <- function(o, ...) quiet(FindVariableFeatures(o, nfeatures = 30, verbose = FALSE, ...))
stopifnot(identical(HVFInfo(vst(object)), HVFInfo(vst(object, loess.span = 0.6, clip.max = 2))))
info <- function(...) {
  o <- vst(older, ...)
  list(chosen = I(VariableFeatures(o)),
       statistics = table_of(older_info(o)))
}
older_info <- function(o) o[["RNA"]][[c("vst.mean", "vst.variance", "vst.variance.expected",
                                        "vst.variance.standardized")]]
object <- quiet(ScaleData(FindVariableFeatures(object, nfeatures = 60, verbose = FALSE), verbose = FALSE))
pca <- quiet(RunPCA(object, npcs = 12, verbose = FALSE))
flat <- quiet(RunPCA(object, npcs = 12, weight.by.var = FALSE, verbose = FALSE))
near <- quiet(FindNeighbors(pca, dims = 1:6, k.param = 15, nn.method = "rann", l2.norm = TRUE,
                            verbose = FALSE))
graph <- as(near@graphs$RNA_snn, "dgCMatrix")
small <- list(
  percentage = named(percentage[shown], "percent_feature"),
  loess_span = info(loess.span = 0.6), clip_max = info(clip.max = 2),
  both = info(loess.span = 0.8, clip.max = 3),
  pca = list(embeddings = table_of(Embeddings(flat, "pca")[shown, ]), stdev = Stdev(flat, "pca")),
  l2_norm = list(edges = length(graph@x), sum = sum(graph@x),
                 part = table_of(as.matrix(graph[shown, shown]))))

write_json(list(versions = r_versions(c("presto", "metap")), markers = markers, all = all,
                conserved = conserved, scale = scale, small = small),
           file.path(here, "core_options_r_reference.json"), auto_unbox = TRUE, digits = NA, na = "null")
