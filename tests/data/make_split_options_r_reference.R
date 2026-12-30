# Seurat's answers for sketching split layers, RunMixscape's split.by and fine.mode, three
# options of SCTransform and the grid of FindSpatiallyVariableFeatures, for
# tests/test_split_options_vs_seurat.py.
#
#   Rscript tests/data/make_split_options_r_reference.R
#
# One made-up panel of 200 genes and 420 cells, in two samples of 260 and 160 cells that are
# mixed together. The samples differ in their variable genes. Genes g001 and g002 have no counts
# in the second. Target gene A works in the first sample only, and B in both. Of A's three guides
# one does nothing, and each of the others changes genes of its own. C raises genes that are high
# in every cell of the second sample, so its effect shows within the first only. The counts are in the JSON,
# so that the tests start from the same numbers.
suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(jsonlite)
})
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(script))
source(file.path(here, "..", "..", "tutorials", "r_versions.R"))
options(warn = -1)
quiet <- function(x) suppressWarnings(suppressMessages(x))
short <- function(x) I(signif(unname(x), 10))
dense <- function(x) unname(as.matrix(x))

# ---- the panel ---------------------------------------------------------------------------
set.seed(11)
G <- 200
n <- 420
genes <- sprintf("g%03d", 1:G)
cells <- sprintf("c%03d", 1:n)
sample <- base::sample(rep(c("s1", "s2"), c(260, 160)))
type <- base::sample(1:3, n, TRUE, c(.6, .3, .1))
mu <- matrix(rgamma(G, .9, .5) + .1, G, n)
for (t in 1:3) mu[10 * t + 1:10, type == t] <- mu[10 * t + 1:10, type == t] * 4 + 1
high <- sample == "s1" & runif(n) < .3
mu[41:55, high] <- mu[41:55, high] * 5 + 1
high <- sample == "s2" & runif(n) < .3
mu[56:70, high] <- mu[56:70, high] * 5 + 1
mu <- sweep(mu, 2, runif(n, .4, 1.6), "*")
X <- matrix(rnbinom(G * n, mu = mu, size = 3), G, n, dimnames = list(genes, cells))
X[1:2, sample == "s2"] <- 0
target <- base::sample(c("NT", "A", "B", "C"), n, TRUE, c(.36, .28, .18, .18))
guide <- ifelse(target == "NT", "NT", paste0(target, base::sample(1:3, n, TRUE)))
changed <- function(rows, at, size) X[rows, at] <<- rnbinom(length(rows) * sum(at), mu = size, size = 4)
changed(101:112, guide == "A1" & sample == "s1" & runif(n) < .7, 6)
changed(113:124, guide == "A2" & sample == "s1" & runif(n) < .7, 6)
changed(125:145, target == "B" & runif(n) < .6, 5)
changed(146:165, sample == "s2" | (target == "C" & runif(n) < .6), 6)
xy <- cbind(x = round(runif(n) * 100), y = round(runif(n) * 60))
storage.mode(X) <- "integer"

make <- function(assay = "RNA", divided = FALSE) {
  o <- quiet(CreateSeuratObject(as(X, "dgCMatrix"), assay = assay))
  o$sample <- sample
  o$target <- target
  o$guide <- guide
  if (divided) o[[assay]] <- split(o[[assay]], f = o$sample)
  quiet(NormalizeData(o, verbose = FALSE))
}

# ---- sketching ---------------------------------------------------------------------------
divided <- make(divided = TRUE)
found <- quiet(FindVariableFeatures(divided, nfeatures = 60, verbose = FALSE))
own <- lapply(c(s1 = "counts.s1", s2 = "counts.s2"), function(l) VariableFeatures(found, layer = l))
scores <- function(o, ...) quiet(LeverageScore(o, verbose = FALSE, ...))$leverage.score
drawn <- function(o, ncells, ...) {
  s <- quiet(SketchData(o, ncells = ncells, verbose = FALSE, ...))
  I(sort(colnames(s[["sketch"]])))
}
# nsketch = 70 is below both samples / 1.5, so Seurat sketches: its scores are then exact.
sketch <- list(
  own_variable = own, variable = VariableFeatures(found),
  svd = short(scores(found)), sketched = short(scores(found, nsketch = 70)),
  one_wide = short(scores(found, nsketch = 120)),
  genes_given = short(scores(found, features = genes[11:70], nsketch = 70)),
  drawn_60 = drawn(found, 60), drawn_50_90 = drawn(found, c(50, 90)),
  drawn_by_name = drawn(found, c(data.s2 = 30, data.s1 = 300)),
  drawn_sketched = drawn(found, c(40, 25), nsketch = 70))

# ---- Mixscape ----------------------------------------------------------------------------
o <- make()
VariableFeatures(o) <- genes[1:70]
o <- quiet(RunPCA(ScaleData(o, features = genes, verbose = FALSE), npcs = 15,
                  features = genes[1:70], verbose = FALSE))
sign <- function(split.by = NULL, features = genes) {
  quiet(CalcPerturbSig(o, assay = "RNA", features = features, gd.class = "target",
                       nt.cell.class = "NT", reduction = "pca", ndims = 10, num.neighbors = 15,
                       split.by = split.by, new.assay.name = "PRTB", verbose = FALSE))
}
whole <- sign()
apart <- sign("sample")
mix <- function(signed, ...) {
  invisible(capture.output(b <- quiet(RunMixscape(
    signed, assay = "PRTB", slot = "scale.data", labels = "target", nt.class.name = "NT",
    de.assay = "RNA", verbose = FALSE, fine.mode.labels = "guide", ...))))
  gv <- Tool(b, slot = "RunMixscape")
  list(class = unname(b$mixscape_class), global = unname(b$mixscape_class.global),
       p = short(b$mixscape_class_p_ko),
       scores = lapply(gv, function(g) lapply(g, function(d) {
         list(cells = I(rownames(d)), pvec = short(d$pvec))
       })))
}
no_controls <- target
no_controls[sample == "s2" & target == "NT"] <- "B"
lacking <- whole
lacking$target <- no_controls
mixscape <- list(
  default = mix(whole), split = mix(apart, split.by = "sample"), fine = mix(whole, fine.mode = TRUE),
  both = mix(apart, split.by = "sample", fine.mode = TRUE),
  few_genes = mix(sign("sample", genes[1:110]), split.by = "sample"),
  no_controls = mix(lacking, split.by = "sample"), no_controls_target = no_controls)

# ---- SCTransform -------------------------------------------------------------------------
sct <- function(o, ...) {
  s <- quiet(SCTransform(o, verbose = FALSE, ...))
  r <- LayerData(s, "scale.data", assay = "SCT")
  at <- seq(1, nrow(r), by = max(1, nrow(r) %/% 12))
  list(variable = I(VariableFeatures(s)), genes = I(rownames(r)), shown = I(rownames(r)[at]),
       residuals = short(dense(r[at, seq(1, n, by = 7)])),
       counts_are_raw = isTRUE(all.equal(sum(LayerData(s, "counts")), sum(X))))
}
one <- make()
named <- c("g120", "g003", "g050", "g001", "g150")
sctransform <- list(
  all_genes = sct(one, return.only.var.genes = FALSE, variable.features.n = 25),
  all_genes_split = sct(divided, return.only.var.genes = FALSE, variable.features.n = 25),
  named = sct(one, residual.features = named), named_split = sct(divided, residual.features = named),
  named_two = sct(one, residual.features = named, variable.features.n = 2),
  named_cutoff = sct(one, residual.features = named, variable.features.n = NULL),
  scaled = sct(one, do.scale = TRUE, variable.features.n = 25),
  scaled_split = sct(divided, do.scale = TRUE, variable.features.n = 25),
  scaled_uncentred = sct(one, do.scale = TRUE, do.center = FALSE, variable.features.n = 25),
  scaled_regressed = sct(divided, do.scale = TRUE, vars.to.regress = "nCount_RNA",
                         variable.features.n = 25))
# Weakly expressed genes named with strongly expressed ones: Seurat's variance floor follows
# the company.
top <- names(sort(rowMeans(X), decreasing = TRUE))[c(1:12, 196:198)]
company <- quiet(SCTransform(one, residual.features = top, verbose = FALSE))
alone <- quiet(SCTransform(one, return.only.var.genes = FALSE, verbose = FALSE))
sctransform$company <- max(abs(LayerData(company, "scale.data")[top, ] -
                                 LayerData(alone, "scale.data")[top, ]))

# ---- the grid ----------------------------------------------------------------------------
s <- make("Spatial")
s <- quiet(ScaleData(s, features = genes, verbose = FALSE))
s[["im"]] <- quiet(CreateFOV(data.frame(x = xy[, 1], y = xy[, 2], cell = cells),
                             type = "centroids", assay = "Spatial"))
numbers <- function(x) I(ifelse(is.finite(x), signif(x, 10), NA))
grid <- function(method, x, y, ...) {
  a <- quiet(FindSpatiallyVariableFeatures(s, assay = "Spatial", features = genes, x.cuts = x,
                                           y.cuts = y, selection.method = method,
                                           verbose = FALSE, ...))
  a <- a[["Spatial"]][[]]
  numbers(if (method == "moransi") a$MoransI_observed else a[[grep("^r.metric", names(a))[1]]])
}
spatial <- list(x = xy[, 1], y = xy[, 2], same_place = sum(duplicated(xy)),
                moransi = grid("moransi", 10, 10), moransi_uneven = grid("moransi", 12, 5),
                markvariogram = grid("markvariogram", 12, 7),
                markvariogram_far = grid("markvariogram", 12, 7, r.metric = 20))

write_json(list(
  versions = r_versions(c("mixtools", "irlba", "Rfast2", "presto")), counts = unname(X),
  sample = sample, target = target, guide = guide, sketch = sketch, mixscape = mixscape,
  sctransform = sctransform, spatial = spatial),
  file.path(here, "split_options_r_reference.json"), auto_unbox = TRUE, digits = I(10),
  na = "null", null = "null")
