# Writes the DotPlot reference (#208): Seurat's DotPlot()$data on a small
# counts matrix, which the reference stores with the results.
#
#   Rscript make_dot_plot_reference.R <out.json>
#
# 12 genes over 90 cells in six groups of unequal size, whose factor levels are
# not in alphabetical order, and a 13th, gz, that is zero everywhere (its
# z-score is NaN). Gene g3 is zero in group "b"; g7 is high in group "f".
# DotPlot is called with the defaults; scale = FALSE; clipping limits the
# z-scores reach (col.min = -1, col.max = 1.5); dot.min = 0.3; the genes and a
# metadata column "big", 505 to 950 like a count total, whose expm1 overflows to
# Inf in the groups past 709.78, scaled and not; and on one group, scaled and not,
# where Seurat leaves the values unscaled with a warning. Each call stores
# DotPlot()$data and the limits of ggplot's colour scale; non-finite numbers
# are written as the strings "Inf", "-Inf", "NaN" and "NA".
suppressPackageStartupMessages({ library(Seurat); library(jsonlite); library(ggplot2) })
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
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
counts <- rbind(counts, gz = 0)
genes <- rownames(counts)

obj <- CreateSeuratObject(counts = as(counts, "dgCMatrix"))
obj <- NormalizeData(obj, verbose = FALSE)
Idents(obj) <- group
obj$big <- 500 + 5 * seq_len(ncol(obj))

dp <- function(o, features = genes, ...) {
  warning_text <- ""
  p <- withCallingHandlers(DotPlot(o, features = features, ...), warning = function(w) {
    warning_text <<- conditionMessage(w); invokeRestart("muffleWarning")
  })
  d <- p$data
  list(features = as.character(d$features.plot), id = as.character(d$id),
       avg_exp = d$avg.exp, pct_exp = d$pct.exp, avg_exp_scaled = d$avg.exp.scaled,
       limits = ggplot_build(p)$plot$scales$get_scales("colour")$get_limits(),
       warning = warning_text)
}
one <- subset(obj, idents = "f")
out <- list(
  versions = r_versions(),
  genes = genes, cells = colnames(counts), group = as.character(group), levels = levels_,
  counts = unname(counts),
  default = dp(obj),
  unscaled = dp(obj, scale = FALSE),
  clipped = dp(obj, col.min = -1, col.max = 1.5),
  dot_min = dp(obj, dot.min = 0.3),
  with_meta = dp(obj, features = c(genes, "big")),
  with_meta_unscaled = dp(obj, features = c(genes, "big"), scale = FALSE),
  one_group = dp(one),
  one_group_unscaled = dp(one, scale = FALSE)
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = 22, na = "string"), args[1])
cat(sprintf("wrote %s: Seurat %s\n", args[1], out$versions$Seurat))
