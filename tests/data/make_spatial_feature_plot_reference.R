# Writes the spatial colour-scale reference (#278): the limits and colours of the
# scales Seurat's ImageFeaturePlot and SpatialFeaturePlot draw, with and without
# cutoffs, on an object with two images.
#
#   Rscript make_spatial_feature_plot_reference.R <out.json>
#
# 30 genes over 200 cells; cells 1 to 120 are on image "s1", the rest on "s2".
# Metadata: "score", centred on zero like a module score and higher on s2; "big",
# 1,000 to 2,500 like nFeature_Spatial; "half", 0 on s1 and 3 on s2; and
# "score_nan" / "score_inf", the score with one cell of s1 (the 8th) NaN / Inf.
#
# "cases": per feature and min.cutoff / max.cutoff (NA is stored as null), the
# colour limits of each image's panel in both functions. An infinite value is
# only measured with cutoffs, which clip it: without them Seurat stops, as the
# colour bar cannot reach it.
# "positions": per feature, where on the gradient, from 0 (first colour) to 1
# (last), each panel draws its distinct colours, and Seurat's own warnings.
# "crossed" is the score with min.cutoff = 1 and max.cutoff = -1.
# "nan": how many cells of s1 are drawn, the colour of the NaN one (null when it
# is not drawn) and the warnings, for "score_nan".
suppressPackageStartupMessages({ library(Seurat); library(jsonlite); library(ggplot2) })
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript make_spatial_feature_plot_reference.R <out.json>")

set.seed(278)
n <- 200
genes <- sprintf("g%d", 0:29)
cells <- sprintf("c%03d", seq_len(n))
counts <- matrix(rpois(length(genes) * n, 1.5), nrow = length(genes), dimnames = list(genes, cells))
coords <- data.frame(x = round(50 + 40 * sin(seq_len(n)), 3), y = round(50 + 40 * cos(seq_len(n) / 3), 3),
                     cell = cells)
on <- list(s1 = 1:120, s2 = 121:200)

obj <- CreateSeuratObject(counts = as(counts, "dgCMatrix"), assay = "Spatial")
obj <- NormalizeData(obj, verbose = FALSE)
obj$score <- round(qnorm(ppoints(n))[order(sin(seq_len(n) * 7))] + rep(c(0, 1), c(120, 80)), 6)
obj$big <- round(1000 + 1500 * ppoints(n)[order(cos(seq_len(n) * 5))], 6)
obj$half <- rep(c(0, 3), c(120, 80))
obj$score_nan <- replace(obj$score, 8, NaN)
obj$score_inf <- replace(obj$score, 8, Inf)
obj$flat0 <- 0; obj$flat5 <- 5; obj$flatneg <- -2

fovs <- visium <- obj
for (s in names(on)) {
  xy <- coords[on[[s]], ]
  fovs[[s]] <- CreateFOV(xy, type = "centroids", assay = "Spatial", key = paste0(s, "_"))
  visium[[s]] <- new("VisiumV2",
    boundaries = list(centroids = CreateCentroids(xy, nsides = Inf, radius = 1)),
    molecules = list(), assay = "Spatial", key = paste0(s, "_"),
    image = array(0.5, c(100, 100, 3)), coords_x_orientation = "horizontal",
    scale.factors = scalefactors(spot = 2, fiducial = 3, hires = 1, lowres = 1))
}

draw <- list(
  image = function(feature, min = NA, max = NA) ImageFeaturePlot(fovs, feature, fov = names(on),
    min.cutoff = min, max.cutoff = max, combine = FALSE),
  spatial = function(feature, min = NA, max = NA) SpatialFeaturePlot(visium, feature,
    min.cutoff = min, max.cutoff = max, combine = FALSE)
)
gradient <- list(image = c("lightgrey", "firebrick1"), spatial = Seurat:::SpatialColors(n = 100))
limits <- function(plots) {
  lapply(plots, function(p) ggplot_build(p)$plot$scales$get_scales("fill")$get_limits())
}
hex <- function(colours) rgb(t(col2rgb(colours)), maxColorValue = 255)
# The mean of the grid points a colour is drawn at, since neighbouring points
# round to one hex, to two decimals.
positions <- function(plots, cols) {
  grid <- seq(0, 1, by = 0.001)
  ramp <- hex(scales::gradient_n_pal(cols)(grid))
  lapply(plots, function(p) {
    drawn <- unique(hex(ggplot_build(p)$data[[1]]$fill))
    I(sapply(drawn, function(colour) round(mean(grid[ramp == colour]), 2), USE.NAMES = FALSE))
  })
}
heard <- function(expr) {
  seen <- character()
  value <- withCallingHandlers(expr, warning = function(w) {
    seen <<- c(seen, conditionMessage(w)); invokeRestart("muffleWarning")
  })
  list(value = value, warnings = I(seen))
}

cases <- list(
  list("score", NA, NA), list("big", NA, NA), list("nFeature_Spatial", NA, NA), list("g0", NA, NA),
  list("score", -1, 1.5), list("score", -10, 10), list("score", "q10", "q90"),
  list("big", 1200, NA), list("big", NA, 2000), list("g0", "q05", "q95"), list("score", 1, -1),
  list("half", NA, NA), list("score_nan", NA, NA),
  list("score_nan", -1, 1.5), list("score_inf", -1, 1.5)
)
out <- list(
  versions = r_versions("ggplot2"),
  genes = genes, cells = cells, counts = unname(counts), x = coords$x, y = coords$y,
  n_s1 = length(on$s1), score = unname(obj$score), big = unname(obj$big),
  cases = lapply(cases, function(case) {
    res <- lapply(draw, function(f) limits(suppressWarnings(f(case[[1]], case[[2]], case[[3]]))))
    c(list(feature = case[[1]], min_cutoff = if (is.na(case[[2]])) NULL else case[[2]],
           max_cutoff = if (is.na(case[[3]])) NULL else case[[3]]), res)
  }),
  positions = lapply(c("flat0", "flat5", "flatneg", "half", "crossed"), function(feature) {
    res <- lapply(names(draw), function(f) {
      got <- heard(if (feature == "crossed") draw[[f]]("score", 1, -1) else draw[[f]](feature))
      list(positions = positions(got$value, gradient[[f]]), warnings = got$warnings)
    })
    c(list(feature = feature), setNames(res, names(draw)))
  }),
  nan = lapply(draw, function(f) {
    got <- heard(f("score_nan"))
    built <- ggplot_build(got$value[[1]])$data[[1]]
    built <- built[!is.na(built$x), ]
    cell <- abs(built$x - coords$x[8]) + abs(abs(built$y) - coords$y[8]) < 1e-6
    list(drawn = nrow(built), colour = if (any(cell)) hex(built$fill[cell]) else NULL,
         warnings = got$warnings)
  })
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = 22, null = "null"), args[1])
cat(sprintf("wrote %s: Seurat %s, ggplot2 %s\n", args[1], out$versions$Seurat, out$versions$ggplot2))
