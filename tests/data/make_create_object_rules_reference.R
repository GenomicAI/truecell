# What CreateSeuratObject and CreateAssayObject do with `data`, with filters
# that leave nothing, and with metadata whose names do not match the cells,
# recorded for tests/test_create_object_rules.py (#252).
#
#   Rscript tests/data/make_create_object_rules_reference.R
#
# Seurat 6.0.1, SeuratObject 5.4.0, R 4.6.1. Each run records its error or its
# result, and its warnings. Counting entries > 0, and the v5 assay for counts on
# disk, are in make_create_stored_zeros_reference.R.

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))

m <- as(matrix(c(1, 0, 0, 2,  0, 1, 0, 1,  3, 1, 0, 1,  0, 0, 1, 1), 4, 4,
               dimnames = list(paste0("g", 1:4), paste0("c", 1:4))), "dgCMatrix")

run <- function(expr) {
  w <- character(0)
  r <- tryCatch(
    withCallingHandlers(expr, warning = function(x) {
      w <<- c(w, conditionMessage(x))
      invokeRestart("muffleWarning")
    }, message = function(x) invokeRestart("muffleMessage")),
    error = function(e) structure(list(conditionMessage(e)), class = "failed"))
  out <- list(warnings = I(unique(w)))
  if (inherits(r, "failed")) return(c(list(error = r[[1]]), out))
  out <- c(list(error = NA, genes = I(as.character(rownames(r))),
                cells = I(as.character(colnames(r)))), out)
  if (inherits(r, "Seurat")) out$meta <- lapply(as.list(r[[]]), function(v) I(as.character(v)))
  out
}

# (min.cells, min.features): c(4, 0) leaves one gene and c(0, 3) one cell, which
# Seurat's `[` without drop = FALSE turns into a vector and then fails on.
thresholds <- list(c(0, 0), c(2, 2), c(9, 0), c(0, 9), c(9, 9), c(4, 0), c(0, 3))
filter_runs <- list()
for (version in c("v5", "v3")) {
  options(Seurat.object.assay.version = version)
  assay <- if (version == "v5") CreateAssay5Object else CreateAssayObject
  for (t in thresholds) {
    base <- list(version = version, min_cells = t[1], min_features = t[2])
    filter_runs <- c(filter_runs, list(
      c(base, list(what = "object"),
        run(CreateSeuratObject(m, min.cells = t[1], min.features = t[2]))),
      c(base, list(what = "assay_counts"),
        run(assay(counts = m, min.cells = t[1], min.features = t[2]))),
      c(base, list(what = "assay_data"),
        run(assay(data = m, min.cells = t[1], min.features = t[2])))))
  }
}
options(Seurat.object.assay.version = "v5")

cells <- paste0("c", 1:4)
other <- paste0("x", 1:4)
meta <- list(
  full = data.frame(a = 1:4, b = letters[1:4], row.names = cells),
  reordered = data.frame(a = 4:1, b = letters[4:1], row.names = rev(cells)),
  partial = data.frame(a = c(1, 3), b = c("p", "q"), row.names = c("c1", "c3")),
  extra_rows = data.frame(a = 1:6, row.names = paste0("c", 1:6)),
  partial_over_existing = data.frame(orig.ident = c("p", "q"), nCount_RNA = c(70, 90),
                                     row.names = c("c1", "c3")),
  none_one_column = data.frame(a = 1:4, row.names = other),
  none_orig_ident = data.frame(orig.ident = letters[1:4], row.names = other),
  none_two_columns_other_length = data.frame(a = 1:3, b = letters[1:3], row.names = other[1:3]),
  none_two_columns_same_length = data.frame(a = 1:4, b = letters[1:4], row.names = other),
  no_columns = data.frame(row.names = other))
meta_runs <- lapply(meta, function(md) c(
  list(input = list(index = I(rownames(md)),
                    columns = lapply(as.list(md), function(v) I(as.character(v))))),
  run(CreateSeuratObject(m, meta.data = md))))
# Names that match only a cell min.features drops: c3 is the cell with 3 genes.
m2 <- cbind(m, c5 = c(1, 1, 1, 1))
meta_runs$only_a_filtered_cell <- c(
  list(input = list(index = I("c1"), columns = list(a = I("1")))),
  run(CreateSeuratObject(m2, min.features = 3, meta.data = data.frame(a = 1, row.names = "c1"))))

write_json(list(versions = r_versions(),
                filters = filter_runs, meta_data = meta_runs),
           file.path(here, "create_object_rules_r_reference.json"),
           auto_unbox = TRUE, digits = NA, pretty = TRUE)
cat("wrote create_object_rules_r_reference.json\n")
