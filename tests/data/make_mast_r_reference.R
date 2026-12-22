# What FindMarkers(test.use = "MAST") gives on made-up log-normalised values, recorded
# for tests/test_mast_de.py (#374).
#
#   Rscript tests/data/make_mast_r_reference.R
#
# 40 genes in 20 + 20 cells. THREE is #374's example, a gene in three cells; the other
# named genes are in so few cells, or in one group only, that one part of the hurdle model
# has nothing to test. MAST estimates one variance prior from all the genes it is given, so
# each run below has its own:
#
#   all       every gene, no filter
#   defaults  FindMarkers' own min.pct and logfc.threshold
#   latent    every gene, with two covariates
#   pair      two genes alone. FindMarkers stops when only one is left to test.

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
set.seed(1)

n <- 20
group <- rep(c("a", "b"), each = n)
at <- function(cells, values) { x <- rep(0, 2 * n); x[cells] <- values; x }
named <- rbind(
  THREE = at(c(19, 20, 40), c(1.691, 1.694, 1.339)),
  NONE = at(1, 0),
  ONE = at(7, 2.1),
  TWO = at(c(7, 31), c(1.8, 2.1)),
  FOUR = at(c(5, 6, 31, 32), c(1.7, 2, 1.2, 1.4)),
  ONEGROUP = at(1:12, round(rnorm(12, 2, .3), 3)),
  EVERYCELL = round(rnorm(2 * n, rep(c(3.3, 3), each = n), .2), 3))
random <- t(sapply(seq_len(33), function(i) {
  detected <- runif(2 * n) < plogis(rnorm(1) + rnorm(1) * (group == "a"))
  values <- rnorm(2 * n, 2 + rnorm(1, 0, .4) * (group == "a"), exp(rnorm(1, -1, .4)))
  round(ifelse(detected, pmax(values, .1), 0), 3)
}))
rownames(random) <- paste0("G", seq_len(33))
data <- rbind(named, random)
colnames(data) <- paste0("c", seq_len(2 * n))
latent <- data.frame(depth = round(rnorm(2 * n, 2000, 500)), batch = rep(0:1, n))

object <- CreateSeuratObject(as(data, "dgCMatrix"), min.cells = 0, min.features = 0)
object <- SetAssayData(object, layer = "data", new.data = as(data, "dgCMatrix"))
Idents(object) <- group
object$depth <- latent$depth
object$batch <- latent$batch
run <- function(...) {
  r <- suppressMessages(FindMarkers(object, "a", "b", test.use = "MAST", verbose = FALSE, ...))
  list(gene = I(rownames(r)), p_val = I(r$p_val))
}

out <- list(
  versions = r_versions("MAST"),
  genes = rownames(data), cells = colnames(data), group = group, latent = latent,
  data = unname(data),
  runs = list(
    all = run(min.pct = 0, logfc.threshold = 0),
    defaults = run(),
    latent = run(min.pct = 0, logfc.threshold = 0, latent.vars = c("depth", "batch")),
    pair = run(min.pct = 0, logfc.threshold = 0, features = c("G1", "G2"))))
write_json(out, file.path(here, "mast_r_reference.json"), digits = NA, auto_unbox = TRUE,
           dataframe = "columns")
print(sapply(out$runs, function(r) length(r$gene)))
