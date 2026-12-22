# R reference for the total variance RunPCA() keeps (#195).
#
#   Rscript tests/data/make_pca_total_variance_reference.R
#
# writes pca_total_variance_r_reference.json beside this script: a small scaled
# matrix, and the SDs and misc of the reduction Seurat's RunPCA makes of it.
# Seurat 6.0.1, SeuratObject 5.4.0.
suppressPackageStartupMessages({library(Seurat); library(jsonlite)})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))))

set.seed(1)
x <- matrix(round(rnorm(12 * 30, sd = rep(1:12, 30) / 4), 4), 12,
            dimnames = list(paste0("g", 1:12), paste0("c", 1:30)))
x["g5", ] <- 0.5  # no variance: RunPCA leaves it out
obj <- suppressWarnings(CreateSeuratObject(as(abs(round(x)) + 1, "CsparseMatrix")))
LayerData(obj, "scale.data") <- x
pca <- suppressWarnings(RunPCA(obj, features = rownames(x), npcs = 4, verbose = FALSE))[["pca"]]
write_json(list(versions = r_versions(),
                x = unname(x), stdev = Stdev(pca), misc = Misc(pca)),
           file.path(here, "pca_total_variance_r_reference.json"),
           auto_unbox = TRUE, digits = NA)
