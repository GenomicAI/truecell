# Writes the mark variogram reference (#282): the r.metric value and rank Seurat's
# FindSpatiallyVariableFeatures gives each gene when selection.method is left out,
# which is the mark variogram.
#
#   Rscript make_markvariogram_reference.R <out.json>
#
# Two images: "random", 300 cells scattered over 200 x 140, and "lattice", a
# 17 x 17 grid 8 apart, where many pairs are exactly the same distance apart
# and some exactly at the largest distance used. Genes: a gradient, a blob, a
# checkerboard and noise. Cases: the default call (r.metric = 5, the first image),
# each image at three distances, one of them beyond the largest distance the
# curve is estimated at ("curve_max"): Seurat then reads it there.
suppressPackageStartupMessages({ library(Seurat); library(jsonlite) })
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript make_markvariogram_reference.R <out.json>")

set.seed(282)
n <- 300
lattice <- expand.grid(x = 8 * (0:16), y = 8 * (0:16))
x <- c(round(runif(n, 0, 200), 3), lattice$x)
y <- c(round(runif(n, 0, 140), 3), lattice$y)
cells <- paste0("c", seq_along(x))
means <- rbind(
  gradient = 1 + x / 15,
  blob = 1 + 12 * exp(-((x - 60)^2 + (y - 60)^2) / 800),
  checker = ifelse((x %/% 8 + y %/% 8) %% 2 == 1, 12, 2),
  matrix(5, nrow = 7, ncol = length(x), dimnames = list(paste0("noise", 0:6), NULL)))
counts <- matrix(rpois(length(means), means), nrow = nrow(means), dimnames = list(rownames(means), cells))
obj <- CreateSeuratObject(counts = as(counts, "dgCMatrix"))
obj <- NormalizeData(obj, verbose = FALSE)
obj <- ScaleData(obj, features = rownames(obj), verbose = FALSE)
coords <- data.frame(x = x, y = y, cell = cells)
on <- list(random = seq_len(n), lattice = n + seq_len(nrow(lattice)))
for (image in names(on)) {
  obj[[image]] <- CreateFOV(coords[on[[image]], ], type = "centroids", assay = "RNA", key = paste0(image, "_"))
}

run <- function(image, ...) {
  res <- FindSpatiallyVariableFeatures(obj, image = image, verbose = FALSE, ...)
  info <- SVFInfo(res, method = "markvariogram", status = TRUE)
  curve <- Misc(res[["RNA"]], slot = "markvariogram")[[1]]
  list(gene = rownames(info), gamma = info[, 1], rank = info$rank[, 1], curve_max = max(curve$r))
}
cases <- list(list(image = NULL, r_metric = NULL))
for (image in names(on)) for (r in c(5, 16, 500)) {
  cases <- c(cases, list(list(image = image, r_metric = r)))
}
out <- list(
  versions = r_versions("spatstat.explore"),
  genes = rownames(counts), cells = cells, counts = unname(counts), x = x, y = y, n_random = n,
  cases = lapply(cases, function(case) c(case, if (is.null(case$r_metric)) {
    run(case$image)
  } else {
    run(case$image, r.metric = case$r_metric)
  }))
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = 22, null = "null"), args[1])
cat(sprintf("wrote %s: Seurat %s, spatstat.explore %s\n", args[1], out$versions$Seurat, out$versions$spatstat.explore))
