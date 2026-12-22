# Writes the FeaturePlot colour-scale reference (#209): the limits of the colour
# scale Seurat's FeaturePlot draws, for features whose values go below zero or
# stay far above it, with and without cutoffs.
#
#   Rscript make_feature_plot_reference.R <out.json>
#
# 30 genes over 200 cells, with a two-column reduction "emb" and three metadata
# columns: "score", centred on zero like a module score; "big", 1,000 to 2,500
# like nFeature_RNA; and "nFeature_RNA" itself. Each case is a feature and the
# min.cutoff / max.cutoff given (NA, Seurat's default, is stored as null).
# "constant" (#306) is where on the gradient, from 0 (first colour) to 1
# (last), FeaturePlot draws the cells of a feature with one value in every
# cell, for the values 0, 5 and -2; "split_constant" is the same for a
# feature that is 0 in one split.by panel and 3 in the other.
suppressPackageStartupMessages({ library(Seurat); library(jsonlite); library(ggplot2) })
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript make_feature_plot_reference.R <out.json>")

set.seed(209)
n <- 200
genes <- sprintf("g%d", 0:29)
counts <- matrix(rpois(length(genes) * n, 1.5), nrow = length(genes),
                 dimnames = list(genes, sprintf("c%03d", seq_len(n))))
obj <- CreateSeuratObject(counts = as(counts, "dgCMatrix"))
obj <- NormalizeData(obj, verbose = FALSE)
emb <- cbind(emb_1 = sin(seq_len(n)), emb_2 = cos(seq_len(n) / 3))
rownames(emb) <- colnames(obj)
obj[["emb"]] <- CreateDimReducObject(embeddings = emb, key = "emb_", assay = "RNA")
obj$score <- round(qnorm(ppoints(n))[order(sin(seq_len(n) * 7))], 6)
obj$big <- round(1000 + 1500 * ppoints(n)[order(cos(seq_len(n) * 5))], 6)

cases <- list(
  list(feature = "score", min = NA, max = NA),
  list(feature = "big", min = NA, max = NA),
  list(feature = "nFeature_RNA", min = NA, max = NA),
  list(feature = "g0", min = NA, max = NA),
  list(feature = "score", min = -1, max = 1.5),
  list(feature = "score", min = -10, max = 10),
  list(feature = "score", min = "q10", max = "q90"),
  list(feature = "big", min = 1200, max = NA),
  list(feature = "g0", min = "q05", max = "q95")
)
limits <- function(case) {
  p <- FeaturePlot(obj, case$feature, reduction = "emb", combine = FALSE,
                   min.cutoff = case$min, max.cutoff = case$max)[[1]]
  ggplot_build(p)$plot$scales$get_scales("colour")$get_limits()
}
# The position on the gradient of each colour a plot draws: the mean of the
# grid points whose colour it is, since neighbouring points round to one hex,
# to two decimals.
cols <- c("lightgrey", "blue")
positions <- function(p) {
  drawn <- unique(ggplot_build(p)$data[[1]]$colour)
  grid <- seq(0, 1, by = 0.001)
  ramp <- scales::gradient_n_pal(cols)(grid)
  I(sapply(drawn, function(colour) round(mean(grid[ramp == colour]), 2), USE.NAMES = FALSE))
}
constant <- lapply(c(0, 5, -2), function(value) {
  obj$flat <- value
  p <- suppressWarnings(FeaturePlot(obj, "flat", reduction = "emb", cols = cols,
                                    combine = FALSE)[[1]])
  list(value = value, positions = positions(p))
})
obj$grp <- rep(c("a", "b"), length.out = n)
obj$half <- ifelse(obj$grp == "a", 0, 3)
split_constant <- lapply(suppressWarnings(FeaturePlot(obj, "half", reduction = "emb",
  split.by = "grp", cols = cols, combine = FALSE)), positions)

out <- list(
  versions = r_versions("ggplot2"),
  genes = genes, cells = colnames(obj), counts = unname(counts),
  emb = unname(emb), score = unname(obj$score), big = unname(obj$big),
  cases = lapply(cases, function(case) list(feature = case$feature,
    min_cutoff = if (is.na(case$min)) NULL else case$min,
    max_cutoff = if (is.na(case$max)) NULL else case$max,
    limits = limits(case))),
  constant = constant, split_constant = split_constant
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = 22, null = "null"), args[1])
cat(sprintf("wrote %s: Seurat %s, ggplot2 %s\n", args[1], out$versions$Seurat, out$versions$ggplot2))
