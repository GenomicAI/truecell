# Seurat's CalcPerturbSig, RunMixscape and MixscapeLDA with options that are not their
# defaults, for tests/test_mixscape_options_vs_seurat.py.
#
#   Rscript tests/data/make_mixscape_options_r_reference.R
#
# A made-up screen: 60 control cells ("ctrl") and three guides of 40 cells, about half of
# each guide's cells escaping. The assay, the guide column and the control label all have
# other names than Seurat's defaults. The PCA is given, and CalcPerturbSig searches its
# neighbours exactly already.
suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(jsonlite)
})
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(script))
source(file.path(here, "..", "..", "tutorials", "r_versions.R"))
quiet <- function(x) suppressWarnings(suppressMessages(x))

set.seed(21)
guide <- rep(c("ctrl", "A1", "B2", "C3"), c(60, 40, 40, 40))
n <- length(guide)
G <- 70
genes <- sprintf("g%02d", seq_len(G))
cells <- sprintf("c%03d", seq_len(n))
mu <- matrix(rgamma(G, 2, 0.5) + 1, G, n)
hit <- runif(n) < 0.55
up <- list(A1 = 1:14, B2 = 15:28, C3 = 29:42)
for (g in names(up)) {
  size <- seq(1.5, 4.5, length.out = 14)            # some small changes, some large
  mu[up[[g]], guide == g & hit] <- mu[up[[g]], guide == g & hit] * size
}
counts <- matrix(rnbinom(G * n, mu = mu, size = 8), G, n, dimnames = list(genes, cells))
space <- round(matrix(rnorm(n * 5), n, 5, dimnames = list(cells, NULL)), 4)
object <- CreateSeuratObject(as(counts, "dgCMatrix"), assay = "Gene")
object <- NormalizeData(object, verbose = FALSE)
object$target <- guide
object[["pca"]] <- quiet(CreateDimReducObject(space, key = "PC_", assay = "Gene"))
object <- quiet(CalcPerturbSig(object, assay = "Gene", features = genes, gd.class = "target",
                               nt.cell.class = "ctrl", reduction = "pca", ndims = 5,
                               num.neighbors = 10, new.assay.name = "SIG", verbose = FALSE))
run <- function(...) {
  o <- quiet(RunMixscape(object, assay = "SIG", slot = "scale.data", labels = "target",
                         nt.class.name = "ctrl", de.assay = "Gene", verbose = FALSE, ...))
  list(class = unname(o$mixscape_class), global = unname(o$mixscape_class.global),
       p = unname(o$mixscape_class_p_ko))
}
# MixscapeLDA in its two steps: it takes logfc.threshold and does not hand it to PrepLDA.
lda <- function(...) {
  steps <- quiet(PrepLDA(object, de.assay = "Gene", pc.assay = "SIG", labels = "target",
                         nt.label = "ctrl", npcs = 4, verbose = FALSE, ...))
  fit <- quiet(RunLDA(steps, labels = guide, assay = "Gene", verbose = FALSE))
  list(assigned = as.character(Misc(fit, "assignments")),
       posterior = lapply(as.list(as.data.frame(Misc(fit, "posterior"))), I))
}
write_json(list(versions = r_versions("mixtools"), counts = unname(counts), guide = I(guide),
                space = unname(space),
                signature = unname(as.matrix(LayerData(object, "data", assay = "SIG"))[1:4, ]),
                mixscape = list(default = run(), logfc_threshold = run(logfc.threshold = 0.8),
                                iter_num = run(iter.num = 1)),
                lda = list(default = lda(), logfc_threshold = lda(logfc.threshold = 0.8))),
           file.path(here, "mixscape_options_r_reference.json"), digits = NA, auto_unbox = TRUE)
cat("wrote mixscape_options_r_reference.json\n")
