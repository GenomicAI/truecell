# Seurat's answers with options that are not its defaults, for tests/test_options_vs_seurat.py.
#
#   Rscript tests/data/make_options_r_reference.R
#
# One made-up panel of 80 genes and 160 cells in four types, stored with the answers. Each
# entry of `results` changes one option that no test varied before. Neighbours are searched
# exactly (nn.method = "rann"). mean.var.plot runs on a v3 assay: for a v5 assay Seurat
# 6.0.1 accepts num.bin and binning.method and does not use them. The scaled dispersions are
# those of CalcDispersion, the v5 code: the v3 code has its own copy, which leaves the gene
# of the lowest mean out of every bin with binning.method = "equal_frequency".
suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(jsonlite)
})
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(script))
source(file.path(here, "..", "..", "tutorials", "r_versions.R"))
quiet <- function(x) suppressWarnings(suppressMessages(x))

set.seed(11)
n <- 160
G <- 80
type <- rep(1:4, each = n / 4)
genes <- sprintf("g%02d", seq_len(G))
cells <- sprintf("c%03d", seq_len(n))
base <- rgamma(G, 1.2, 0.6) + 0.05
mu <- matrix(base, G, n)
for (t in 1:4) mu[(1:8) + 8 * (t - 1), type == t] <- mu[(1:8) + 8 * (t - 1), type == t] * 2.5 + 0.6
mu <- sweep(mu, 2, runif(n, 0.6, 1.6), "*")
counts <- matrix(rnbinom(G * n, mu = mu, size = 4), G, n, dimnames = list(genes, cells))
space <- round(matrix(rnorm(n * 4), n, 4) + 1.5 * cbind(type == 1, type == 2, type == 3, 0), 4)
dimnames(space) <- list(cells, NULL)

# Hashtags: 5 tags over a background, some doublets and some cells without one.
tag <- sample(0:5, n, TRUE)
second <- ifelse(runif(n) < 0.15, sample(1:5, n, TRUE), 0)
tags <- matrix(rnbinom(5 * n, mu = 4, size = 1.5), 5, n)
for (k in 1:5) tags[k, tag == k | second == k] <-
  tags[k, tag == k | second == k] + rnbinom(sum(tag == k | second == k), mu = 90, size = 2.5)
dimnames(tags) <- list(paste0("Tag", LETTERS[1:5]), cells)

object <- CreateSeuratObject(as(counts, "dgCMatrix"))
object$type <- paste0("t", type)
Idents(object) <- "type"
object <- NormalizeData(object, verbose = FALSE)
v3 <- NormalizeData(CreateSeuratObject(CreateAssayObject(as(counts, "dgCMatrix"))), verbose = FALSE)

results <- list()

# ScaleData
scaled <- ScaleData(object, features = genes, scale.max = 1.2, verbose = FALSE)
results$scale_max <- unname(LayerData(scaled, "scale.data")[1:4, ])

# FindVariableFeatures: the bins the dispersion is scaled in
bins <- function(...) {
  o <- quiet(FindVariableFeatures(v3, selection.method = "mean.var.plot",
                                  dispersion.cutoff = c(0.4, Inf), verbose = FALSE, ...))
  scaled <- Seurat:::CalcDispersion(LayerData(object, "data"), verbose = FALSE, ...)
  list(scaled = scaled$mvp.dispersion.scaled, chosen = VariableFeatures(o))
}
results$bins <- list(default = bins(), num_bin = bins(num.bin = 7),
                     equal_frequency = bins(num.bin = 9, binning.method = "equal_frequency"))

# FindNeighbors
snn <- FindNeighbors(space, k.param = 10, prune.SNN = 0.3, nn.method = "rann", verbose = FALSE)$snn
snn <- as(snn, "dgCMatrix")
results$prune_snn <- list(edges = length(snn@x), sum = sum(snn@x), row = unname(snn[1, ]))

# FindMarkers and FindAllMarkers
columns <- function(m) list(gene = I(if (is.null(m$gene)) rownames(m) else m$gene),
                            cluster = I(as.character(m$cluster)), p_val = I(m$p_val),
                            avg_log2FC = I(m$avg_log2FC))
all_markers <- function(...) columns(quiet(FindAllMarkers(object, return.thresh = 1.1, verbose = FALSE,
                                                        ...)))
results$all_markers <- list(
  min_pct = all_markers(min.pct = 0.9, logfc.threshold = 0),
  logfc_threshold = all_markers(logfc.threshold = 1),
  max_cells = all_markers(max.cells.per.ident = 15),
  random_seed = all_markers(max.cells.per.ident = 15, random.seed = 7))
results$markers_random_seed <- columns(quiet(FindMarkers(
  object, ident.1 = "t1", ident.2 = "t2", max.cells.per.ident = 15, random.seed = 7,
  verbose = FALSE)))

# HTODemux and MULTIseqDemux. HTODemux draws its clara samples with cluster's own generator.
object[["HTO"]] <- CreateAssay5Object(as(tags, "dgCMatrix"))
object <- NormalizeData(object, assay = "HTO", normalization.method = "CLR", verbose = FALSE)
hto <- function(...) {
  o <- quiet(HTODemux(object, assay = "HTO", verbose = FALSE, ...))
  unname(o$HTO_classification)
}
results$hto <- list(default = hto(), positive_quantile = hto(positive.quantile = 0.8),
                    init = hto(init = 3), nsamples = hto(nsamples = 1))
# MULTI_ID, the call, and not MULTI_classification: after a round that removes cells Seurat
# pairs the doublets' names with other cells.
multi <- function(...) as.character(quiet(MULTIseqDemux(object, assay = "HTO", verbose = FALSE,
                                                        ...))$MULTI_ID)
results$multiseq <- list(default = multi(), quantile = multi(quantile = 0.4),
                         maxiter = multi(autoThresh = TRUE, maxiter = 1),
                         five_rounds = multi(autoThresh = TRUE))

# ScoreJackStraw on given empirical p-values
p <- round(cbind(runif(60)^6, runif(60)^2, runif(60)), 4)
dimnames(p) <- list(genes[1:60], paste0("PC", 1:3))
jack <- quiet(CreateDimReducObject(space[, 1:3], key = "PC_", assay = "RNA"))
jack@jackstraw <- new("JackStrawData", empirical.p.values = p)
score <- function(...) unname(quiet(ScoreJackStraw(jack, dims = 1:3, ...))@jackstraw@overall.p.values[, "Score"])
results$jackstraw <- list(p = unname(p), default = score(), score_thresh = score(score.thresh = 0.05))

# LeverageScore above 1.5 * nsketch cells, where the scores come from random projections
leverage <- function(...) unname(quiet(LeverageScore(object, nsketch = 100, features = genes[1:40],
                                                     verbose = FALSE, ...))$leverage.score)
results$leverage <- list(default = leverage(), eps = leverage(eps = 0.9),
                         ndims = leverage(ndims = 120), seed = leverage(seed = 5))

# SCTransform
sct <- function(...) {
  o <- quiet(SCTransform(object, verbose = FALSE, min_cells = 0, return.only.var.genes = FALSE, ...))
  f <- SCTResults(o[["SCT"]], slot = "feature.attributes")[genes, ]
  list(theta = f$theta, intercept = f[["(Intercept)"]])
}
results$sct <- list(default = sct(), n_cells = sct(ncells = 90),
                    seed = sct(ncells = 90, seed.use = 5), n_genes = sct(n_genes = 45),
                    bw_adjust = sct(bw_adjust = 1.2))

# CellCycleScoring: the control genes are drawn at random
cycle <- function(...) {
  o <- quiet(CellCycleScoring(object, s.features = genes[1:8], g2m.features = genes[9:16], ctrl = 5,
                              nbin = 6, ...))
  list(s = unname(o$S.Score), g2m = unname(o$G2M.Score), phase = unname(o$Phase),
       ident = as.character(Idents(o)))
}
results$cycle <- list(default = cycle(), seed = cycle(seed = 5), set_ident = cycle(set.ident = TRUE))

# SelectIntegrationFeatures: how many genes it finds for an object that has none
half <- list(object[, 1:80], object[, 81:160])
results$fvf_nfeatures <- lapply(list(default = 2000, fewer = 25), function(k) quiet(
  SelectIntegrationFeatures(half, nfeatures = 30, fvf.nfeatures = k, verbose = FALSE)))

write_json(list(versions = r_versions(c("sctransform", "cluster", "RANN")), counts = unname(counts),
                space = unname(space), tags = unname(tags), results = results),
           file.path(here, "options_r_reference.json"), digits = NA, auto_unbox = TRUE)
cat("wrote options_r_reference.json\n")
