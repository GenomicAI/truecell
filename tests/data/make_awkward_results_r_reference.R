# Seurat's answers for hashing, Mixscape, SCTransform, JackStraw, ICA, leverage scores and the
# spatial statistics on awkward input, for tests/test_awkward_results_vs_seurat.py.
#
#   Rscript tests/data/make_awkward_results_r_reference.R
#
# One made-up panel of 200 genes and 360 cells serves all of them. Its four cell types have 200,
# 120, 36 and 4 cells, the depth differs sevenfold, g199 has no counts and g200 has counts in one
# cell. Of its guides, C is in 4 cells and D in 2. Of its hashtags, T5 is in no cell and T6 in 3,
# and cell c007 has none. Two pairs of cells are in the same place. The counts are in the JSON, so
# that the tests start from the same numbers. Matrices too large to store are stored in part, with
# the md5 of all the corrected counts.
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
said <- function(f) tryCatch({ quiet(f()); "nothing" }, error = conditionMessage)
dense <- function(x) unname(as.matrix(x))

# ---- the panel ---------------------------------------------------------------------------
set.seed(5)
G <- 200
n <- 360
type <- rep(1:4, c(200, 120, 36, 4))
genes <- sprintf("g%03d", 1:G)
cells <- sprintf("c%03d", 1:n)
mu <- matrix(rgamma(G, .8, .5) + .05, G, n)
for (t in 1:4) {
  own <- (1:15) + 15 * (t - 1)
  mu[own, type == t] <- mu[own, type == t] * 4 + 1
}
mu <- sweep(mu, 2, runif(n, .3, 2), "*")
X <- matrix(rnbinom(G * n, mu = mu, size = 3), G, n, dimnames = list(genes, cells))
X[199, ] <- 0
X[200, ] <- 0
X[200, 5] <- 3
guide <- sample(c("NT", "A", "B", "C"), n, TRUE, c(.4, .3, .27, .03))
guide[1:2] <- "D"
guide[guide == "C"][-(1:4)] <- "NT"
batch <- ifelse(seq_len(n) %% 3 == 0, "r2", "r1")
for (g in c("A", "B")) {
  hit <- guide == g & runif(n) < .6
  X[61:85 + 25 * (g == "B"), hit] <- rnbinom(25 * sum(hit), mu = 8, size = 4)
}
tag <- sample(0:4, n, TRUE)
H <- matrix(rnbinom(6 * n, mu = 3, size = 1.2), 6, n, dimnames = list(paste0("T", 1:6), cells))
for (k in 1:4) H[k, tag == k] <- H[k, tag == k] + rnbinom(sum(tag == k), mu = 70, size = 2)
H[5, ] <- 0
H[, 7] <- 0
H[6, ] <- 0
H[6, 1:3] <- c(50, 60, 1)
xy <- cbind(x = round(runif(n) * 100, 1), y = round(runif(n) * 100, 1))
xy[2, ] <- xy[1, ]
xy[10, ] <- xy[11, ]
type <- paste0("t", type)

make <- function(m = X, assay = "RNA") {
  o <- quiet(CreateSeuratObject(as(m, "dgCMatrix"), assay = assay))
  at <- match(colnames(m), cells)
  o$guide <- guide[at]
  o$batch <- batch[at]
  o$type <- type[at]
  quiet(NormalizeData(o, verbose = FALSE))
}
o <- make()
VariableFeatures(o) <- genes[1:150]
o <- quiet(ScaleData(o, features = genes, verbose = FALSE))
o <- quiet(RunPCA(o, npcs = 20, features = genes[1:150], verbose = FALSE))

# ---- hashtags ----------------------------------------------------------------------------
tagged <- function(m) {
  a <- quiet(CreateSeuratObject(as(m, "dgCMatrix"), assay = "HTO"))
  quiet(NormalizeData(a, assay = "HTO", normalization.method = "CLR", verbose = FALSE))
}
hto <- function(m, kfunc) {
  a <- quiet(HTODemux(tagged(m), assay = "HTO", kfunc = kfunc, verbose = FALSE))
  list(classification = unname(a$HTO_classification),
       global = as.character(unname(a$HTO_classification.global)),
       id = as.character(unname(a$hash.ID)), margin = short(a$HTO_margin))
}
multi <- function(m, auto) {
  a <- quiet(MULTIseqDemux(tagged(m), assay = "HTO", autoThresh = auto, verbose = FALSE))
  list(id = as.character(unname(a$MULTI_ID)),
       classification = as.character(unname(a$MULTI_classification)))
}
panels <- list(clean = H[1:4, -7], empty_cell = H[1:4, ], two_tags = H[1:2, -7],
               few_cells = H[1:4, 20:45], rare_tag = H[c(1:4, 6), -7], unused_tag = H[1:5, -7],
               one_tag = H[1, -7, drop = FALSE])
hashing <- lapply(panels, function(m) {
  a <- list(tags = I(rownames(m)), cells = I(colnames(m)))
  for (kfunc in c("clara", "kmeans")) {
    a[[kfunc]] <- tryCatch(hto(m, kfunc), error = function(e) list(error = conditionMessage(e)))
  }
  for (auto in c(FALSE, TRUE)) {
    a[[if (auto) "autothresh" else "multiseq"]] <-
      tryCatch(multi(m, auto), error = function(e) list(error = conditionMessage(e)))
  }
  a
})

# ---- Mixscape ----------------------------------------------------------------------------
some_genes <- seq(1, G, by = 8)
some_cells <- seq(1, n, by = 6)
sign <- function(split.by = NULL) {
  quiet(CalcPerturbSig(o, assay = "RNA", features = genes, gd.class = "guide", nt.cell.class = "NT",
                       reduction = "pca", ndims = 10, num.neighbors = 20, split.by = split.by,
                       new.assay.name = "PRTB", verbose = FALSE))
}
signature <- function(a) short(dense(LayerData(a, "data", assay = "PRTB"))[some_genes, some_cells])
signed <- sign()
mix <- function(...) {
  invisible(capture.output(b <- quiet(RunMixscape(
    signed, assay = "PRTB", slot = "data", labels = "guide", nt.class.name = "NT",
    de.assay = "RNA", verbose = FALSE, ...))))
  list(class = unname(b$mixscape_class), global = unname(b$mixscape_class.global),
       p = short(b$mixscape_class_p_ko))
}
lda <- quiet(MixscapeLDA(signed, assay = "RNA", pc.assay = "PRTB", labels = "guide",
                         nt.label = "NT", npcs = 5, verbose = FALSE))
mixscape <- list(signature = signature(signed), signature_by_batch = signature(sign("batch")),
                 signature_by_type = said(function() sign("type")), default = mix(),
                 low_bar = mix(min.de.genes = 1, min.cells = 2),
                 lda = short(dense(Embeddings(lda, "lda"))[some_cells, ]))

# ---- SCTransform -------------------------------------------------------------------------
md5 <- function(m) {
  f <- tempfile()
  on.exit(unlink(f))
  writeLines(paste(as.integer(m), collapse = ","), f, sep = "")
  unname(tools::md5sum(f))
}
corrected <- function(a, assay = "SCT") {
  m <- dense(LayerData(a, "counts", assay = assay))
  list(genes = rownames(a[[assay]]), cells = colnames(a), md5 = md5(m), by_gene = rowSums(m),
       by_cell = colSums(m))
}
sct <- function(m = X, ...) {
  s <- quiet(SCTransform(make(m), verbose = FALSE, ...))
  r <- LayerData(s, "scale.data", assay = "SCT")
  r <- r[seq(1, nrow(r), by = 8), seq(1, ncol(r), by = 6)]
  c(corrected(s), list(variable = VariableFeatures(s), residual_genes = rownames(r),
                       residual_cells = colnames(r), residuals = short(dense(r))))
}
emptied <- X
emptied[, 9] <- 0
halves <- lapply(c("r1", "r2"), function(b) {
  quiet(SCTransform(make(X[, batch == b]), verbose = FALSE))
})
prepared <- quiet(PrepSCTFindMarkers(quiet(merge(halves[[1]], halves[[2]])), verbose = FALSE))
sctransform <- list(
  v2 = sct(), v1 = sct(vst.flavor = "v1"), some_cells = sct(ncells = 150),
  regressed = sct(vars.to.regress = c("nCount_RNA", "batch")),
  forty_cells = sct(X[, seq(1, n, by = 9)]), prepared = corrected(prepared),
  empty_cell = said(function() SCTransform(make(emptied), verbose = FALSE)))

# ---- JackStraw, ICA, leverage scores -----------------------------------------------------
jackstraw <- lapply(c(default = .01, tenth = .1, thousandth = .001), function(p) {
  j <- quiet(JackStraw(o, dims = 5, num.replicate = 20, prop.freq = p, verbose = FALSE))
  j <- quiet(ScoreJackStraw(j, dims = 1:5))
  list(prop_freq = p, empirical = short(unname(JS(j[["pca"]], "empirical"))),
       score = short(unname(JS(j[["pca"]], "overall")[, "Score"])))
})
ica <- quiet(RunICA(o, nics = 6, features = genes[1:100], verbose = FALSE))
# Seurat's scores come from irlba, whose start is random: LeverageScore's seed is not used when
# there are fewer than 1.5 nsketch cells. `exact` is the same sum from a full SVD.
data <- as.matrix(LayerData(o, "data"))
leverage <- lapply(c(many_genes = 150, few_genes = 30), function(k) {
  one <- function(i) {
    quiet(LeverageScore(o, features = genes[seq_len(k)], verbose = FALSE))$leverage.score
  }
  exact <- rowSums(svd(data[seq_len(k), ], nu = 0, nv = min(50, k - 1))$v^2)
  runs <- lapply(1:5, one)
  list(genes = k, exact = short(exact), seurat = short(runs[[1]]),
       largest_error = I(vapply(runs, function(r) max(abs(r - exact)), 0)))
})

# ---- spatial statistics ------------------------------------------------------------------
place <- function(keep = seq_len(n)) {
  s <- make(X[, keep], assay = "Spatial")
  s <- quiet(ScaleData(s, features = genes, verbose = FALSE))
  at <- data.frame(x = xy[keep, 1], y = xy[keep, 2], cell = cells[keep])
  s[["im"]] <- quiet(CreateFOV(at, type = "centroids", assay = "Spatial"))
  s
}
ranked <- function(s, method) {
  s <- quiet(FindSpatiallyVariableFeatures(s, assay = "Spatial", features = genes,
                                           selection.method = method, verbose = FALSE))
  s[["Spatial"]][[]]
}
numbers <- function(x) I(ifelse(is.finite(x), signif(x, 10), NA))
shared <- place()
moran <- ranked(shared, "moransi")
mark <- ranked(shared, "markvariogram")
apart <- ranked(place(setdiff(seq_len(n), c(2, 10))), "moransi")
niches <- quiet(BuildNicheAssay(shared, fov = "im", group.by = "type", neighbors.k = 10,
                                niches.k = 3))
spatial <- list(
  x = xy[, 1], y = xy[, 2],
  markvariogram = list(value = numbers(mark$r.metric.5),
                       rank = I(mark$markvariogram.spatially.variable.rank)),
  moransi = list(observed = numbers(moran$MoransI_observed),
                 rank = I(moran$moransi.spatially.variable.rank)),
  moransi_apart = list(observed = numbers(apart$MoransI_observed)),
  niche = list(groups = rownames(niches[["niche"]]),
               counts = dense(LayerData(niches, "counts", assay = "niche")),
               niches = as.character(unname(niches$niches))))

out <- list(
  versions = r_versions(c("mixtools", "ica", "irlba", "Rfast2", "presto")),
  counts = unname(X), tags = unname(H), guide = guide, batch = batch, type = type,
  some_genes = some_genes - 1L, some_cells = some_cells - 1L,
  hashing = hashing, mixscape = mixscape, sctransform = sctransform, jackstraw = jackstraw,
  ica = short(dense(Embeddings(ica, "ica"))[some_cells, ]), leverage = leverage, spatial = spatial)
write_json(out, file.path(here, "awkward_results_r_reference.json"), auto_unbox = TRUE,
           digits = I(10), na = "null", null = "null")
