# Writes the BuildNicheAssay reference (#207): the niche assay's counts and
# scale.data, the metadata it adds, and the k-means result.
#
#   Rscript make_niche_reference.R <out.json>
#
# 400 cells in four bands of tissue, each band with its own mix of cell types, so
# that k-means has one clear best solution and every seed finds it. The niches are
# compared as a partition, not by number. scale.data is kept for three cases. Cases: text labels with an underscore,
# a factor whose levels are not in alphabetical order (one of them unused), numbers,
# labels with missing values, an image of 300 of the cells in another order, and a
# neighbourhood larger than the image.
suppressPackageStartupMessages({ library(Seurat); library(jsonlite) })
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript make_niche_reference.R <out.json>")

set.seed(207)
n <- 400
x <- round(runif(n, 0, 400), 3)
y <- round(runif(n, 0, 100), 3)
types <- c("T cell", "b_cell", "Mast", "epi")
band <- x %/% 100 + 1
type <- ifelse(runif(n) < 0.9, types[band], sample(types, n, replace = TRUE))
cells <- paste0("c", seq_len(n))
counts <- matrix(rpois(5 * n, 3), nrow = 5, dimnames = list(paste0("g", 1:5), cells))
obj <- CreateSeuratObject(counts = as(counts, "dgCMatrix"))
obj$text <- type
obj$factor <- factor(type, levels = c("epi", "unused", "T cell", "Mast", "b_cell"))
obj$number <- c(10, 2, 1, 33)[match(type, types)]
missing <- sort(sample(n, 60))
obj$gaps <- replace(type, missing, NA)
part <- sample(n, 300)
coords <- data.frame(x = x, y = y, cell = cells)
obj[["all"]] <- CreateFOV(coords, type = "centroids", assay = "RNA", key = "all_")
obj[["part"]] <- suppressWarnings(CreateFOV(coords[part, ], type = "centroids", assay = "RNA", key = "part_"))

run <- function(group, fov = "all", k = 20, niches = 4) {
  set.seed(1)
  res <- suppressWarnings(BuildNicheAssay(obj, fov = fov, group.by = group, neighbors.k = k, niches.k = niches))
  niche <- res[["niche"]]
  list(group = group, fov = fov, k = k, niches_k = niches, features = rownames(niche), cells = colnames(niche),
       counts = unname(as.matrix(niche@counts)), data_is_counts = identical(niche@data, niche@counts),
       scale_data = if (group == "gaps" || fov == "part") unname(niche@scale.data), default_assay = DefaultAssay(res), key = Key(niche),
       added = setdiff(colnames(res[[]]), colnames(obj[[]])),
       nCount = unname(res$nCount_niche), nFeature = unname(res$nFeature_niche),
       niches = unname(res$niches), niches_class = class(res$niches))
}
cases <- list(run("text"), run("factor"), run("number"), run("gaps"), run("text", fov = "part"),
              run("text", k = 1), run("text", fov = "part", k = 301, niches = 2))
out <- list(
  versions = r_versions(),
  x = x, y = y, type = type, missing = missing, part = part,
  factor_levels = levels(obj$factor), number = unname(obj$number), cases = cases
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = 15, na = "null", null = "null"), args[1])
cat(sprintf("wrote %s: Seurat %s\n", args[1], out$versions$Seurat))
