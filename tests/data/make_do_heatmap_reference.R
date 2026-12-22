# Writes the DoHeatmap reference (#210): what Seurat's DoHeatmap draws, on a
# small counts matrix the reference stores with the results.
#
#   Rscript make_do_heatmap_reference.R <out.json>
#
# 41 genes over 60 cells in three groups whose cells are interleaved, so the
# heatmap's column order is the groups' order and, within a group, the cells'.
# 11 genes are scaled, among them g40, counted in one cell only, whose z-score
# there (about 7.6) shows the clip at 2.5. Each case records the features drawn
# (top to bottom), the cells (left to right), the clipped values, the colour
# scale's limits and label, and any warning or error: features of which some are
# not in scale.data, the clip at 2.5, the data layer (clipped at 6), other display
# limits, disp.min above disp.max, a feature listed twice, and features none of
# which is in the layer.
suppressPackageStartupMessages({ library(Seurat); library(jsonlite); library(ggplot2) })
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript make_do_heatmap_reference.R <out.json>")

set.seed(210)
genes <- sprintf("g%02d", 0:39)
n <- 60
group <- factor(rep(c("b", "c", "a"), length.out = n), levels = c("b", "c", "a"))
rate <- outer(seq_along(genes), seq_len(n), function(g, c) 0.5 + (g %% 7) * (as.integer(group[c]) == (g %% 3 + 1)))
counts <- matrix(rpois(length(rate), rate), nrow = length(genes),
                 dimnames = list(genes, sprintf("c%02d", seq_len(n))))
counts["g05", ] <- counts["g05", ] + 40      # above 6 in data, so the clip at 6 shows
sparse <- matrix(0, 1, n, dimnames = list("g40", colnames(counts)))
sparse[1, 7] <- 3                             # one cell: z of about 7.6, clipped at 2.5
counts <- rbind(counts, sparse)
genes <- rownames(counts)
obj <- CreateSeuratObject(counts = as(counts, "dgCMatrix"))
obj <- NormalizeData(obj, verbose = FALSE)
scaled <- c(genes[1:10], "g40")
obj <- ScaleData(obj, features = scaled, verbose = FALSE)
Idents(obj) <- group

run <- function(features, ...) {
  warning_text <- ""
  p <- tryCatch(withCallingHandlers(DoHeatmap(obj, features = features, ...),
    warning = function(w) { warning_text <<- conditionMessage(w); invokeRestart("muffleWarning") }),
    error = function(e) e)
  if (inherits(p, "error")) return(list(error = conditionMessage(p)))
  d <- p$data
  d <- d[d$Cell %in% colnames(obj), ]                   # not the group-separator columns
  feats <- rev(levels(d$Feature))                       # top to bottom
  cells <- intersect(levels(d$Cell), colnames(obj))     # left to right
  m <- matrix(NA_real_, length(feats), length(cells), dimnames = list(feats, cells))
  m[cbind(as.character(d$Feature), as.character(d$Cell))] <- d$Expression
  built <- ggplot_build(p)$plot
  list(features = feats, cells = cells, values = unname(m),
       limits = built$scales$get_scales("fill")$get_limits(),
       label = built$scales$get_scales("fill")$make_title(built$labels$fill %||% p$labels$fill),
       warning = warning_text)
}
out <- list(
  versions = r_versions(),
  genes = genes, cells = colnames(obj), group = as.character(group), levels = levels(group),
  scaled = scaled, counts = unname(counts),
  missing = run(c("g01", "g20", "g03", "g30")),
  clipped = run(c("g40", "g01")),
  crossed = run(c("g01", "g02"), disp.min = 1, disp.max = 0.5),
  data_layer = run(c("g05", "g01", "g20"), slot = "data"),
  display = run(c("g01", "g02", "g03"), disp.min = -1, disp.max = 1.5),
  repeated = run(c("g02", "g01", "g02")),
  none = run(c("g20", "g30"))
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = 22), args[1])
cat(sprintf("wrote %s: Seurat %s\n", args[1], out$versions$Seurat))
