# What Seurat gives for the options of WhichCells, subset, Crop and the plots, for
# tests/test_plot_options_vs_seurat.py. The plots' numbers are read with ggplot_build; no
# picture is compared. The object is the one of make_plots_r_reference.R, read back from its file.
#
#   Rscript tests/data/make_plot_options_r_reference.R
suppressPackageStartupMessages({ library(Seurat); library(Matrix); library(ggplot2); library(jsonlite) })
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(here, "..", "..", "tutorials", "r_versions.R"))
options(warn = -1)
quiet <- function(x) suppressWarnings(suppressMessages(x))
drawn <- function(p, layer = 1, panel = NULL) {
  d <- quiet(ggplot_build(p)$data[[layer]]); if (is.null(panel)) d else d[d$PANEL == panel, ] }
range_of <- function(p, axis) quiet(ggplot_build(p)$layout$panel_params[[1]][[paste0(axis, ".range")]])
short <- function(x) signif(as.numeric(x), 9)

old <- read_json(file.path(here, "plots_r_reference.json"), simplifyVector = TRUE)
n <- length(old$group); genes <- sprintf("g%02d", seq_len(nrow(old$counts))); cells <- sprintf("c%02d", 1:n)
X <- matrix(as.numeric(old$counts), length(genes), n, dimnames = list(genes, cells))
o <- quiet(CreateSeuratObject(as(X, "dgCMatrix")))
levels <- c("B cell", "10", "rare", "2")
o$group <- factor(old$group, levels); o$labelled <- factor(old$labelled, levels)
o$score <- old$score; o$peak <- old$peak
o$gap <- ifelse(1:n %% 5 == 0, NA, old$score); o$flag <- old$score > 0
half <- ifelse(1:n %% 4 < 2, "ctrl", "treated"); o$half <- half
third <- c("x", "y", "z")[1 + (1:n %/% 2) %% 3]; o$third <- third
o <- quiet(NormalizeData(o, verbose = FALSE)); Idents(o) <- "group"
pca <- matrix(old$pca, n, 3, dimnames = list(cells, paste0("PC_", 1:3)))
o[["pca"]] <- quiet(CreateDimReducObject(pca, key = "PC_", assay = "RNA"))

# --- cells -----------------------------------------------------------------------------------
some <- cells[c(41, 3, 17, 8, 60, 22, 5, 30, 12, 50)]
which <- list(
  gene = WhichCells(o, expression = g20 > 2 & score < 0.5), or = WhichCells(o, expression = g01 > 0 | group == "10"),
  among = WhichCells(o, expression = group %in% c("2", "rare")), negated = WhichCells(o, expression = !(flag) & peak > 0),
  gap = WhichCells(o, expression = gap > 0), gap_not = WhichCells(o, expression = !(gap > 0)), gap_or = WhichCells(o, expression = gap > 0 | peak > 0),
  gap_inverted = WhichCells(o, expression = gap > 0, invert = TRUE), sum = WhichCells(o, expression = g20 - 2 * g14 > -1),
  pc = WhichCells(o, expression = PC_1 > 0), idents = WhichCells(o, idents = "10", expression = score > 0),
  cells = WhichCells(o, cells = some, expression = score > 0), counts = WhichCells(o, expression = g20 >= 9, slot = "counts"),
  inverted = WhichCells(o, cells = some, invert = TRUE), down = WhichCells(o, downsample = 7),
  down_seed = WhichCells(o, downsample = 3, seed = 42), down_cells = WhichCells(o, cells = some, downsample = 2),
  down_inverted = WhichCells(o, idents = "2", invert = TRUE, downsample = 5),
  down_where = WhichCells(o, expression = score > 0, downsample = 4), down_large = WhichCells(o, downsample = 1000),
  subset = colnames(subset(o, subset = nFeature_RNA > 15 & g20 > 1)), subset_down = colnames(subset(o, downsample = 7)),
  subset_inverted = colnames(subset(o, idents = "10", invert = TRUE)), subset_both = colnames(subset(o, idents = c("2", "10"), subset = score > 0, downsample = 4)))
lost <- o; Idents(lost)[] <- lost$labelled
which$down_missing <- WhichCells(lost, downsample = 5)

# --- crop: outlines of 5 corners, some smaller than the box, some around it --------------------
set.seed(4)
rings <- do.call(rbind, lapply(1:80, function(i) {
  at <- sort(runif(5, 0, 2 * pi)); size <- if (i <= 8) runif(1, 5, 9) else runif(1, .4, 2.5)
  data.frame(x = round(runif(1, 0, 10) + size * cos(at), 4), y = round(runif(1, 0, 10) + size * sin(at), 4), cell = sprintf("r%02d", i)) }))
fov <- CreateFOV(CreateSegmentation(rings), type = "segmentation", assay = "RNA", key = "f_")
boxes <- list(c(3, 6, 4, 7), c(4.9, 5.1, 4.9, 5.1), c(0, 2, 8, 10), c(2, 8, 4.95, 5.05))
crop <- list(x = rings$x, y = rings$y, boxes = boxes, kept = lapply(boxes, function(b) sort(Cells(quiet(Crop(fov, x = b[1:2], y = b[3:4], coords = "tissue"))))))

# --- dim_plot --------------------------------------------------------------------------------
one <- function(f, ...) quiet(f(o, ..., combine = FALSE)[[1]])
name_of <- function(d, a = 1, b = 2) cells[match(paste(d$x, d$y), paste(pca[, a], pca[, b]))]
dim <- function(..., a = 1, b = 2, extra = character()) { d <- drawn(p <- one(DimPlot, reduction = "pca", ...))
  c(list(cells = name_of(d, a, b), colour = d$colour), setNames(lapply(extra, function(k) d[[k]]), extra)) }
picked <- list(b = cells[c(1, 5, 9)], a = cells[c(5, 20, 33, 44)])
dims <- list(
  dims = dim(dims = c(3, 1), a = 3, b = 1), some = dim(cells = some), shapes = dim(shape.by = "third", extra = "shape"),
  shapes_missing = dim(shape.by = "labelled", extra = "shape"), shuffle = dim(shuffle = TRUE), shuffle_seed = dim(shuffle = TRUE, seed = 7),
  order = dim(order = TRUE), order_missing = dim(group.by = "labelled", order = TRUE), order_names = dim(order = c("2", "B cell")),
  order_one = dim(order = "10"), highlight = dim(cells.highlight = some, extra = "size"), highlight_two = dim(cells.highlight = picked, extra = "size"),
  highlight_sizes = dim(cells.highlight = picked, cols.highlight = c("red", "blue"), sizes.highlight = c(3, 5), extra = "size"))

# --- feature_plot -------------------------------------------------------------------------------
blend <- quiet(FeaturePlot(o, c("g20", "g14"), reduction = "pca", blend = TRUE, combine = FALSE))
panel <- function(p) { d <- drawn(p); at <- match(cells, name_of(d)); d$colour[at] }
matrix_at <- function(threshold, colours) t(col2rgb(Seurat:::BlendMatrix(two.colors = colours[2:3], col.threshold = threshold, negative.color = colours[1])))
scales_of <- function(keep) lapply(1:4, function(i) {      # "all" is only applied to combined plots
  s <- quiet(ggplot_build(FeaturePlot(o, c("g20", "g14"), reduction = "pca", split.by = "half", keep.scale = keep)[[i]]))$plot$scales$get_scales("colour"); short(if (is.null(s$limits)) s$range$range else s$limits) })
lab <- { p <- one(FeaturePlot, "g20", reduction = "pca", label = TRUE); d <- drawn(p, 2); list(label = as.character(d$label), x = d$x, y = d$y) }
features <- list(blend = lapply(blend[1:3], function(p) substr(panel(p), 1, 7)), blend_titles = vapply(blend, function(p) p$labels$title %||% "", ""),
  matrix = list(half = matrix_at(.5, c("lightgrey", "#ff0000", "#00ff00")), low = matrix_at(.1, c("white", "blue", "orange"))),
  scale_all = scales_of("all"), scale_own = scales_of(NULL), label = lab)
title <- function(a, b, ...) as.character(quiet(FeatureScatter(o, a, b, ...))$labels$title %||% "")
cor <- list(plain = title("g20", "score"), counts = title("nCount_RNA", "nFeature_RNA"), none = title("g01", "g20"),
  gap = title("gap", "g20"), off = title("g20", "score", plot.cor = FALSE))

# --- vln_plot and ridge_plot ----------------------------------------------------------------------
violin <- function(p, flip = FALSE) { d <- drawn(p); lapply(split(d, list(d$PANEL, d$group), drop = TRUE), function(q) {
    q <- q[order(q$y), ]; at <- seq(min(q$y), max(q$y), length.out = 24)
    list(panel = as.integer(q$PANEL[1]), x = as.numeric(q$x[1]), from = min(q$y), to = max(q$y), fill = q$fill[1],
         width = if (max(q$y) > min(q$y)) signif(approx(q$y, q$violinwidth, at, ties = mean)$y, 7) else NULL) }) }
vln <- function(f, ...) one(VlnPlot, f, pt.size = 0, ...)
order_in <- function(p) { x <- levels(droplevels(p$data$ident)); x }
sorts <- function(f, g) list(plain = order_in(f(g)), yes = order_in(f(g, sort = TRUE)), up = order_in(f(g, sort = "increasing")), down = order_in(f(g, sort = "decreasing")))
rdg <- function(f, ...) one(RidgePlot, f, ...)
ridge <- function(p) { d <- drawn(p); lapply(split(d, list(d$PANEL, d$group), drop = TRUE), function(q) {
    pick <- round(seq(1, 512, length.out = 32))
    list(panel = as.integer(q$PANEL[1]), y = as.numeric(q$ymin[1]), fill = q$fill[1], x = short(q$x[pick]), height = signif(q$density[pick], 7)) }) }
g4 <- c("g20", "g14", "g08", "g19")
stacked <- function(f, ...) { p <- quiet(f(o, g4, stack = TRUE, ...)); list(features = levels(p$data$feature), idents = levels(droplevels(factor(p$data$ident)))) }
violins <- list(
  sort = sorts(vln, "g20"), sort_peak = sorts(vln, "peak"), sort_fill = unique(drawn(vln("g20", sort = TRUE))$fill),
  idents = violin(vln("g20", idents = c("2", "10"))), log = violin(vln("g20", log = TRUE)), y_max = violin(vln("g20", y.max = 6.5)), y_max_range = range_of(vln("g20", y.max = 6.5), "y"),
  same = lapply(quiet(VlnPlot(o, c("g20", "g08"), same.y.lims = TRUE, pt.size = 0, combine = FALSE)), range_of, "y"),
  halves = violin(vln("g20", split.by = "half", split.plot = TRUE, idents = c("2", "10"))),
  stack = violin(quiet(VlnPlot(o, g4, stack = TRUE, flip = TRUE))), stack_ident = violin(quiet(VlnPlot(o, g4, stack = TRUE, flip = TRUE, fill.by = "ident"))),
  stack_sort = stacked(VlnPlot, sort = TRUE), stack_sort_flip = stacked(VlnPlot, sort = TRUE, flip = TRUE))
ridges <- list(sort = sorts(rdg, "g20"), log = ridge(rdg("g20", log = TRUE)), idents = ridge(rdg("g20", idents = c("2", "10"))),
  same = lapply(quiet(RidgePlot(o, c("g20", "g08"), same.y.lims = TRUE, combine = FALSE)), function(p) range(o[["RNA"]]$data[c("g20", "g08"), ])),
  stack = ridge(quiet(RidgePlot(o, g4, stack = TRUE))), stack_log = ridge(quiet(RidgePlot(o, g4[1:2], stack = TRUE, log = TRUE))))

# --- dot_plot ---------------------------------------------------------------------------------------
dot <- function(...) { p <- quiet(DotPlot(o, features = g4, ...)); d <- drawn(p)
  list(ids = levels(p$data$id), of = paste(p$data$id, p$data$features.plot), pct = short(p$data$pct.exp), scaled = short(p$data$avg.exp.scaled),
       colour = d$colour[match(paste(as.integer(p$data$features.plot), as.integer(droplevels(p$data$id))), paste(d$x, d$y))], size = short(d$size[match(paste(as.integer(p$data$features.plot), as.integer(droplevels(p$data$id))), paste(d$x, d$y))])) }
dots <- list(plain = dot(), split = dot(split.by = "half", cols = c("red", "blue")), idents = dot(idents = c("2", "10", "B cell")), cluster = dot(cluster.idents = TRUE),
  range = dot(scale.min = 20, scale.max = 80))
set.seed(11); tree <- matrix(round(rnorm(12 * 3), 1), 12)       # rounded, so that distances tie
trees <- lapply(3:12, function(k) { h <- hclust(dist(tree[1:k, , drop = FALSE])); list(order = h$order - 1, height = short(h$height)) })

out <- list(versions = r_versions(c("ggplot2", "ggridges")), half = half, third = third, some = some, which = which, crop = crop, picked = picked,
  dims = dims, features = features, cor = cor, violins = violins, ridges = ridges, dots = dots, tree = tree, trees = trees)
path <- file.path(here, "plot_options_r_reference.json")
writeLines(toJSON(out, auto_unbox = TRUE, digits = 10, na = "null"), path)
cat(sprintf("wrote %s (%.0f KB): Seurat %s\n", basename(path), file.size(path) / 1024, out$versions$Seurat))
str(out[c("which", "cor", "trees")], vec.len = 6, max.level = 2, give.attr = FALSE)
str(violins[c("sort", "sort_peak", "sort_fill", "y_max_range", "same", "stack_sort", "stack_sort_flip")], vec.len = 5, give.attr = FALSE)
str(features[c("blend_titles", "scale_all", "scale_own", "label")], vec.len = 5, give.attr = FALSE); str(crop$kept, vec.len = 9); str(dots, max.level = 2, vec.len = 4)
