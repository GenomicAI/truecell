# Which genes and cells CreateSeuratObject keeps under min.cells and
# min.features, recorded for tests/test_create_filter_order.py (#186).
#
#   Rscript tests/data/make_create_filter_reference.R
#
# Seurat filters cells by min.features first, then genes by min.cells over the
# cells that are left. The thresholds are ones where the order matters on
# these bundles: genes differ on transfer, cells differ on object_helpers.

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))

runs <- list(
  list(bundle = "transfer", min_cells = 4, min_features = 79),
  list(bundle = "transfer", min_cells = 1, min_features = 83),
  list(bundle = "object_helpers", min_cells = 13, min_features = 85),
  list(bundle = "object_helpers", min_cells = 4, min_features = 89)
)
out <- list(versions = r_versions(), runs = list())
for (r in runs) {
  x <- Read10X(file.path(here, r$bundle))
  for (version in c("v5", "v3")) {
    options(Seurat.object.assay.version = version)
    o <- suppressWarnings(CreateSeuratObject(x, min.cells = r$min_cells, min.features = r$min_features))
    out$runs[[length(out$runs) + 1]] <- c(r, list(assay = version, genes = I(rownames(o)), cells = I(colnames(o))))
  }
}
write_json(out, file.path(here, "create_filter_r_reference.json"), auto_unbox = TRUE, digits = NA)
cat("wrote create_filter_r_reference.json\n")
