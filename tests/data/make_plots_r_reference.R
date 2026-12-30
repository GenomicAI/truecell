# What Seurat's plots draw, for tests/test_plots_vs_seurat.py: the places, groups, colours and
# values in each plot's own data, as ggplot_build gives them. No picture is compared.
#
#   Rscript tests/data/make_plots_r_reference.R
#
# Written with Seurat 6.0.1. The object has identities in an order of their own, a group of one cell, cells without a label and a gene without counts.
suppressPackageStartupMessages({ library(Seurat); library(Matrix); library(ggplot2); library(jsonlite) })
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
source(file.path(here, "..", "..", "tutorials", "r_versions.R"))
options(warn = -1)
quiet <- function(x) suppressWarnings(suppressMessages(x))
drawn <- function(p, layer = 1) quiet(ggplot_build(p)$data[[layer]])
places <- function(d, ...) c(list(x = d$x, y = as.numeric(d$y)), lapply(list(...), function(k) d[[k]]))

set.seed(8)
n <- 60; g <- 24
genes <- sprintf("g%02d", 1:g); cells <- sprintf("c%02d", 1:n)
X <- matrix(rpois(n * g, rep(c(.2, 1, 3, 8), each = 6)), g, n, dimnames = list(genes, cells))
X[1, ] <- 0
X[19:21, 1:20] <- X[19:21, 1:20] + rpois(60, 9)
group <- rep(c("10", "2", "B cell"), length.out = n); group[n] <- "rare"
labelled <- ifelse(1:n %% 7 == 0, NA, group)
score <- round(sin(1:n), 6)
# "peak" is 0 in every cell of group 2 and in nine tenths of group 10.
peak <- ifelse(group == "2", 0, ifelse(group == "10" & 1:n %% 10 != 1, 0, round(1 + (1:n %% 13) / 5, 6)))
o <- quiet(CreateSeuratObject(as(X, "dgCMatrix")))
order <- c("B cell", "10", "rare", "2")            # a factor, so the plots follow this order
o$group <- factor(group, order); o$labelled <- factor(labelled, order); o$score <- score; o$peak <- peak
o <- quiet(NormalizeData(o, verbose = FALSE))
o <- quiet(FindVariableFeatures(o, nfeatures = 8, verbose = FALSE))
o <- quiet(ScaleData(o, features = genes, verbose = FALSE))
Idents(o) <- "group"
pca <- matrix(round(rnorm(n * 3), 6), n, 3, dimnames = list(cells, paste0("PC_", 1:3)))
load <- matrix(round(rnorm((g - 1) * 3), 6), g - 1, 3, dimnames = list(genes[-1], paste0("PC_", 1:3)))
o[["pca"]] <- quiet(CreateDimReducObject(pca, loadings = load, stdev = c(3, 2, 1), key = "PC_", assay = "RNA"))

one <- function(f, ...) quiet(f(o, ..., combine = FALSE)[[1]])
by <- c("group", "labelled")
each <- function(f) setNames(lapply(by, f), by)
fetched <- FetchData(o, c("g20", "g01"))
dims <- each(function(b) {
  p <- one(DimPlot, reduction = "pca", group.by = b, label = TRUE)
  l <- drawn(p, 2)
  c(places(drawn(p), colour = "colour"), list(labels = l$label, label_x = l$x, label_y = l$y))
})
shown <- function(...) { d <- one(FeaturePlot, reduction = "pca", ...)$data; list(x = d[[1]], y = d[[2]], value = d[[4]]) }
feature <- list(plain = shown("g20"), cut = shown("g20", min.cutoff = "q10", max.cutoff = "q90"), none = shown("g01"))
# geom_violin adds rows for the quartiles, so the shape is read off at places of its own.
violin <- function(f, b) {
  p <- one(VlnPlot, f, group.by = b, pt.size = 0); d <- drawn(p)
  lapply(split(d, d$group), function(q) {
    q <- q[order(q$y), ]; at <- seq(min(q$y), max(q$y), length.out = 40)
    list(from = min(q$y), to = max(q$y), width = if (max(q$y) > min(q$y)) signif(approx(q$y, q$violinwidth, at, ties = mean)$y, 8) else NULL, fill = q$fill[1],
         group = levels(droplevels(p$data$ident))[as.integer(q$x[1])])
  })
}
ridge <- function(f, b) {
  p <- one(RidgePlot, f, group.by = b); d <- drawn(p)
  lapply(split(d, d$group), function(q) {
    pick <- round(seq(1, 512, length.out = 64))
    list(from = min(q$x), to = max(q$x), density = signif(q$density[pick], 8),
         top = max(q$ymax - q$y), most = max(q$density), fill = q$fill[1], group = levels(droplevels(p$data$ident))[as.integer(q$y[1])])
  })
}
values <- c("g20", "g01", "score", "peak")
violins <- lapply(setNames(values, values)[c("g20", "score", "peak")], function(f) each(function(b) violin(f, b)))
ridges <- lapply(setNames(values, values), function(f) each(function(b) ridge(f, b)))
scatter <- function(a, b, by) places(drawn(FeatureScatter(o, a, b, group.by = by)), colour = "colour")
variable <- { p <- quiet(VariableFeaturePlot(o)); d <- p$data; b <- drawn(p)
  list(gene = rownames(d), mean = d[[1]], value = d[[2]], variable = b$colour == "red", x = p$labels$x, y = p$labels$y,
       colours = sort(unique(b$colour))) }
loadings <- function(...) { p <- one(VizDimLoadings, dims = 2, nfeatures = 10, ...); d <- drawn(p)
  list(x = d$x, gene = levels(p$data$feature)[as.integer(d$y)], order = levels(p$data$feature)) }
heat <- function(...) { q <- one(DimHeatmap, fast = FALSE, ...)$data
  m <- xtabs(Expression ~ Feature + Cell, q)
  list(cells = levels(q$Cell), genes = levels(q$Feature), values = unname(unclass(m)[levels(q$Feature), levels(q$Cell)])) }

xy <- data.frame(x = round(runif(n) * 100, 4), y = round(runif(n) * 60, 4), cell = cells)
o[["im"]] <- quiet(CreateFOV(xy, type = "centroids", assay = "RNA"))
image <- function(p) { d <- drawn(p); list(x = d$x, y = d$y, colour = if (is.null(d$fill)) d$colour else d$fill) }

# ---- a Visium slide ------------------------------------------------------------------------
v <- quiet(Load10X_Spatial(file.path(here, "visium_h5")))
kind <- rep(c("10", "2", NA), length.out = ncol(v)); kind[2] <- "rare"
v$kind <- factor(kind, c("rare", "2", "10"))
v$amount <- seq_len(ncol(v)) / 7
slide <- function(p) { d <- drawn(p[[1]]); list(x = d$x, y = d$y, fill = d$fill) }
spatial <- list(cells = colnames(v), kind = unname(v$kind), amount = unname(v$amount),
                dim = slide(quiet(SpatialDimPlot(v, group.by = "kind"))),
                feature = slide(quiet(SpatialFeaturePlot(v, "amount"))))

# ---- Mixscape ------------------------------------------------------------------------------
set.seed(9)
m <- 160; target <- rep(c("NT", "T1"), each = m / 2)
M <- matrix(rnbinom(60 * m, mu = rep(c(2, 6, 12), each = 20), size = 4), 60, m,
            dimnames = list(sprintf("m%02d", 1:60), sprintf("p%03d", 1:m)))
hit <- target == "T1" & runif(m) < .6
M[1:12, hit] <- rnbinom(12 * sum(hit), mu = 9, size = 4); M[31:38, hit] <- rnbinom(8 * sum(hit), mu = 1, size = 4)
s <- quiet(CreateSeuratObject(as(M, "dgCMatrix"))); s$gene <- target; s$half <- rep(c("a", "b"), m / 2)
s <- quiet(NormalizeData(s, verbose = FALSE)); VariableFeatures(s) <- rownames(s)
s <- quiet(RunPCA(ScaleData(s, verbose = FALSE), npcs = 10, verbose = FALSE))
s <- quiet(CalcPerturbSig(s, assay = "RNA", gd.class = "gene", nt.cell.class = "NT", ndims = 8, num.neighbors = 10,
                          new.assay.name = "PRTB", verbose = FALSE))
s <- quiet(ScaleData(s, assay = "PRTB", do.scale = FALSE, do.center = TRUE, features = rownames(s), verbose = FALSE))
invisible(capture.output(s <- quiet(RunMixscape(s, assay = "PRTB", slot = "scale.data", labels = "gene",
  nt.class.name = "NT", de.assay = "RNA", min.de.genes = 3, verbose = FALSE))))
Idents(s) <- "mixscape_class"
scores <- Tool(s, slot = "RunMixscape")[["T1"]]; scores <- do.call(rbind, unname(scores))
curves <- function(...) { d <- drawn(PlotPerturbScore(s, target.gene.ident = "T1", ...))
  lapply(split(d, list(d$PANEL, d$group), drop = TRUE), function(q) {
    pick <- round(seq(1, nrow(q), length.out = 32))
    list(panel = as.integer(q$PANEL[1]), colour = q$colour[1], x = q$x[pick], y = signif(q$density[pick], 8))
  }) }
heatmap <- function(...) { q <- quiet(MixscapeHeatmap(s, ident.1 = "NT", ident.2 = "T1 KO", assay = "RNA", ...))$data
  q <- q[!is.na(q$Feature), ]
  k <- xtabs(Expression ~ Feature + Cell, q)
  shown <- levels(q$Cell)[levels(q$Cell) %in% colnames(s)]
  list(cells = shown, genes = rev(levels(q$Feature)), values = signif(unname(unclass(k)[rev(levels(q$Feature)), shown]), 8)) }
mixscape <- list(
  counts = unname(M), target = target, half = unname(s$half), class = unname(s$mixscape_class), p_ko = sprintf("%.17g", s$mixscape_class_p_ko),
  score_cells = rownames(scores), pvec = scores$pvec, guide = as.character(scores$gene),
  after = curves(), before = curves(before.mixscape = TRUE), split = curves(split.by = "half"),
  heatmap = heatmap(max.genes = 6), up = heatmap(max.genes = 6, balanced = FALSE)[c("cells", "genes")])

out <- list(
  versions = r_versions(c("ggplot2", "ggridges", "patchwork")),
  counts = unname(X), group = group, labelled = labelled, score = score, peak = peak, pca = unname(pca), load = unname(load),
  variable_genes = VariableFeatures(o), g20 = fetched$g20, dims = dims, feature = feature, violins = violins, ridges = ridges,
  scatter = list(group = scatter("g20", "score", "group"), labelled = scatter("g20", "score", "labelled"), none = scatter("g01", "g20", "group")),
  elbow = places(drawn(ElbowPlot(o, ndims = 3))), variable = variable,
  loadings = list(plain = loadings(), balanced = loadings(balanced = TRUE)),
  heat = list(some = heat(dims = 2, nfeatures = 10, cells = 20), all = heat(dims = 1, nfeatures = 6)),
  xy = xy, image = each(function(b) image(one(ImageDimPlot, group.by = b))), image_feature = { d <- one(ImageFeaturePlot, "g20")$data; list(cell = sub("^centroids_", "", d$cell), value = d[[grep("g20", names(d))]]) },
  spatial = spatial, mixscape = mixscape)
path <- file.path(here, "plots_r_reference.json")
writeLines(toJSON(out, auto_unbox = TRUE, digits = 12, na = "null"), path)
cat(sprintf("wrote %s (%.0f KB): Seurat %s\n", basename(path), file.size(path) / 1024, out$versions$Seurat))
print(table(s$mixscape_class)); str(out[c("variable", "loadings", "spatial", "elbow")], vec.len = 4)
str(mixscape[-1], max.level = 2, vec.len = 4); str(ridges$peak, vec.len = 3)
