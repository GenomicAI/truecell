# What Seurat's MULTIseqDemux calls on two simulated barcode panels, recorded with
# the counts for tests/test_multiseq.py.
#
#   Rscript tests/data/make_multiseq_r_reference.R
#
# Needs Seurat and jsonlite. "distinct" has 8 barcodes over 300 cells and no cell
# whose second-highest value is shared. "ties" has 5 barcodes over 120 cells, some
# of them with such a tie, which is where Seurat's doublet names slip.

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))

# Background and signal strength differ by barcode; about 12 % of cells get a
# second barcode, and one group of cells gets none.
panel <- function(seed) {
  set.seed(seed)
  H <- sample(3:8, 1)
  n <- sample(c(120, 300, 1000, 3000), 1)
  bg <- runif(H, 0.5, 8)
  fg <- runif(H, 20, 200)
  size <- runif(1, 1, 10)
  first <- sample(0:H, n, TRUE)
  second <- ifelse(runif(n) < 0.12, sample(1:H, n, TRUE), 0)
  m <- matrix(rnbinom(H * n, mu = bg, size = 2), H)
  for (j in 1:n) for (k in unique(c(first[j], second[j]))) if (k > 0)
    m[k, j] <- m[k, j] + rnbinom(1, mu = fg[k], size = size)
  dimnames(m) <- list(paste0("Tag", LETTERS[1:H]), paste0("c", 1:n))
  m
}

calls <- function(m) {
  obj <- CreateSeuratObject(as.sparse(m), assay = "HTO")
  obj <- NormalizeData(obj, assay = "HTO", normalization.method = "CLR",
                       margin = 1, verbose = FALSE)
  one <- MULTIseqDemux(obj, assay = "HTO", verbose = FALSE)
  auto <- MULTIseqDemux(obj, assay = "HTO", autoThresh = TRUE, verbose = FALSE)
  list(tags = rownames(m), counts = unname(m),
       multi_id = as.character(one$MULTI_ID),
       multi_classification = as.character(one$MULTI_classification),
       auto_multi_id = as.character(auto$MULTI_ID))
}

out <- list(versions = r_versions(),
            panels = list(distinct = calls(panel(54)), ties = calls(panel(58))))
write_json(out, file.path(here, "multiseq_r_reference.json"), auto_unbox = TRUE)
