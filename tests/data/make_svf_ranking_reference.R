# Writes the FindSpatiallyVariableFeatures ranking reference (#206): Moran's I,
# its permutation p-value and the rank Seurat gives each gene, on an object with
# two images, for the default call and for each image by name.
#
#   Rscript make_svf_ranking_reference.R <out.json>
#
# Two 15 x 15 sections of 225 cells, the second shifted by half a cell, which
# is where pooling them does most harm. "checker" alternates between
# neighbouring cells (a strong negative I); "gradient" is high on the right of
# section one and on the left half of section two only by a little; "stripes"
# and "weak_checker" are weaker versions; the rest is noise.
# The p-values are Rfast2::moranI's, from random permutations, so those above
# the smallest one it can give ("p_floor") differ from run to run. The genes at
# the floor are ranked by the magnitude of I.
suppressPackageStartupMessages({ library(Seurat); library(jsonlite) })
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript make_svf_ranking_reference.R <out.json>")
stopifnot(requireNamespace("Rfast2", quietly = TRUE))

set.seed(206)
xy <- expand.grid(x = 0:14, y = 0:14)
n <- nrow(xy)
odd <- (xy$x + xy$y) %% 2 == 1
section <- function(right) rbind(
  checker = ifelse(odd, 14, 2), weak_checker = ifelse(odd, 9, 5),
  gradient = if (right) ifelse(xy$x > 7, 12, 2) else ifelse(xy$x < 7, 7, 5),
  stripes = ifelse(xy$y %/% 3 %% 2 == 1, 9, 4),
  matrix(6, nrow = 8, ncol = n, dimnames = list(paste0("noise", 0:7), NULL)))
means <- cbind(section(TRUE), section(FALSE))
cells <- paste0("c", seq_len(2 * n))
counts <- matrix(rpois(length(means), means), nrow = nrow(means), dimnames = list(rownames(means), cells))
obj <- CreateSeuratObject(counts = as(counts, "dgCMatrix"))
obj <- NormalizeData(obj, verbose = FALSE)
obj <- ScaleData(obj, features = rownames(obj), verbose = FALSE)
coords <- data.frame(x = c(xy$x, xy$x + 0.5), y = c(xy$y, xy$y), cell = cells)
obj[["one"]] <- CreateFOV(coords[seq_len(n), ], type = "centroids", assay = "RNA", key = "one_")
obj[["two"]] <- CreateFOV(coords[n + seq_len(n), ], type = "centroids", assay = "RNA", key = "two_")

run <- function(image) {
  res <- FindSpatiallyVariableFeatures(obj, selection.method = "moransi", image = image, verbose = FALSE)
  info <- SVFInfo(res, method = "moransi", status = TRUE)
  list(gene = rownames(info), moransi = info$MoransI_observed, pval = info$MoransI_p.value,
       rank = info$rank[, 1])
}
out <- list(
  versions = r_versions("Rfast2"),
  genes = rownames(counts), cells = cells, counts = unname(counts),
  x = coords$x, y = coords$y, n_one = n,
  default = run(NULL), one = run("one"), two = run("two")
)
out$p_floor <- min(out$one$pval, out$two$pval)
writeLines(toJSON(out, auto_unbox = TRUE, digits = 22), args[1])
cat(sprintf("wrote %s: Seurat %s, Rfast2 %s\n", args[1], out$versions$Seurat, out$versions$Rfast2))
