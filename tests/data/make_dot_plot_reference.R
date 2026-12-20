# Writes the DotPlot reference (#208): Seurat's DotPlot()$data on a small
# counts matrix, which the reference stores with the results.
#
#   Rscript make_dot_plot_reference.R <out.json>
#
# 12 genes over 90 cells in six groups of unequal size, whose factor levels are
# not in alphabetical order. Gene g3 is zero in group "b"; g7 is high in group
# "f". DotPlot is called four ways: the defaults; scale = FALSE; clipping
# limits the z-scores reach (col.min = -1, col.max = 1.5); and on one group,
# where Seurat leaves the values unscaled with a warning.
suppressPackageStartupMessages({ library(Seurat); library(jsonlite) })
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript make_dot_plot_reference.R <out.json>")

set.seed(208)
levels_ <- c("d", "b", "f", "a", "e", "c")
sizes <- c(d = 10, b = 20, f = 12, a = 18, e = 15, c = 15)
group <- factor(rep(names(sizes), sizes), levels = levels_)
genes <- sprintf("g%d", 0:11)
rate <- outer(seq_along(genes), seq_along(group), function(g, c) 0.3 + 0.25 * g * (as.integer(group[c]) %% 3 + 1) / 3)
counts <- matrix(rpois(length(rate), rate), nrow = length(genes), dimnames = list(genes, sprintf("c%02d", seq_along(group))))
counts["g3", group == "b"] <- 0
counts["g7", group == "f"] <- counts["g7", group == "f"] + 25

obj <- CreateSeuratObject(counts = as(counts, "dgCMatrix"))
obj <- NormalizeData(obj, verbose = FALSE)
Idents(obj) <- group

dp <- function(o, ...) {
  d <- DotPlot(o, features = genes, ...)$data
  list(features = as.character(d$features.plot), id = as.character(d$id),
       avg_exp = d$avg.exp, pct_exp = d$pct.exp, avg_exp_scaled = d$avg.exp.scaled)
}
one <- subset(obj, idents = "f")
one_warning <- ""
one_res <- withCallingHandlers(dp(one), warning = function(w) {
  one_warning <<- conditionMessage(w); invokeRestart("muffleWarning")
})
out <- list(
  seurat_version = as.character(packageVersion("Seurat")),
  genes = genes, cells = colnames(counts), group = as.character(group), levels = levels_,
  counts = unname(counts),
  default = dp(obj),
  unscaled = dp(obj, scale = FALSE),
  clipped = dp(obj, col.min = -1, col.max = 1.5),
  one_group = one_res, one_group_warning = one_warning
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = 22), args[1])
cat(sprintf("wrote %s: Seurat %s\n", args[1], out$seurat_version))
