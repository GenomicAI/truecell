# What Seurat's count-matrix readers return for the synthetic bundles in
# tests/data/readers, recorded for tests/test_readers_vs_seurat.py.
#
#   python tests/data/make_reader_bundles.py
#   Rscript tests/data/make_reader_r_reference.R
#
# Needs Seurat, jsonlite and hdf5r. Read10X reads its side files with
# data.table::fread when both data.table and R.utils are installed and with
# read.delim otherwise; the reference records which ran (`read10x_reader`). Both
# were run on these bundles and gave the same result.

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
stopifnot(requireNamespace("hdf5r", quietly = TRUE))
# Read10X orders feature types with factor(), whose order follows the collation
# locale. Pinned to C (code-point order), which is what truecell does.
invisible(Sys.setlocale("LC_COLLATE", "C"))

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
b <- function(...) file.path(here, "readers", ...)

describe <- function(x) {
  if (is.null(x)) return(NULL)
  if (is.data.frame(x)) {
    return(list(kind = "data.frame", columns = I(colnames(x)),
                values = lapply(x, function(col) I(as.character(col)))))
  }
  if (is.list(x)) {
    return(list(kind = "list", names = I(names(x)), items = unname(lapply(x, describe))))
  }
  if (is.null(dim(x))) {
    # Seurat 5.5.1's Read10X_h5 dropped a one-feature type to a bare vector
    # (fixed by drop = FALSE in 6.0.0); recorded as such rather than failing.
    return(list(kind = "vector", names = if (is.null(names(x))) NULL else I(names(x)),
                values = I(unname(as.numeric(x)))))
  }
  list(kind = "matrix",
       class = class(x)[1],
       rownames = if (is.null(rownames(x))) NULL else I(rownames(x)),
       colnames = if (is.null(colnames(x))) NULL else I(colnames(x)),
       dim = I(dim(x)),
       values = unname(as.matrix(x)))
}

quietly <- function(expr) suppressMessages(suppressWarnings(expr))

cases <- list(
  read10x_v3 = quietly(Read10X(b("mex_v3"))),
  read10x_v3_strip = quietly(Read10X(b("mex_v3"), strip.suffix = TRUE)),
  read10x_v3_ids = quietly(Read10X(b("mex_v3"), gene.column = 1)),
  read10x_v3_not_unique = quietly(Read10X(b("mex_v3"), unique.features = FALSE)),
  read10x_two_named = quietly(Read10X(c(first = b("mex_v3"), second = b("mex_v3_run2")))),
  read10x_two_unnamed = quietly(Read10X(c(b("mex_v3"), b("mex_v3_run2")))),
  read10x_v2 = quietly(Read10X(b("mex_v2"))),
  read10x_cell_column_1 = quietly(Read10X(b("mex_v2_cell_column"))),
  read10x_cell_column_2 = quietly(Read10X(b("mex_v2_cell_column"), cell.column = 2)),
  readmtx_csv = quietly(ReadMtx(
    mtx = b("mtx_csv", "counts.mtx.gz"), cells = b("mtx_csv", "cells.csv"),
    features = b("mtx_csv", "genes.csv"), cell.column = 2, feature.column = 2,
    cell.sep = ",", feature.sep = ",", skip.cell = 1, skip.feature = 1)),
  readstarsolo = quietly(ReadSTARsolo(b("starsolo"))),
  readstarsolo_ids = quietly(ReadSTARsolo(b("starsolo"), feature.column = 1)),
  readparsebio = quietly(ReadParseBio(b("parse"))),
  read10x_h5_v3 = quietly(Read10X_h5(b("v3_gene_only.h5"))),
  read10x_h5_v3_ids = quietly(Read10X_h5(b("v3_gene_only.h5"), use.names = FALSE)),
  read10x_h5_protein = quietly(Read10X_h5(b("v3_protein.h5"))),
  read10x_h5_interleaved = quietly(Read10X_h5(b("v3_interleaved.h5"))),
  read10x_h5_v2 = quietly(Read10X_h5(b("v2_two_genomes.h5"))),
  probe_metadata = quietly(Read10X_probe_metadata(b("probe"))),
  probe_metadata_absent = quietly(Read10X_probe_metadata(b("probe"), filename = "no_region.h5"))
)

out <- list(
  versions = r_versions("hdf5r"),
  read10x_reader = if (requireNamespace("data.table", quietly = TRUE) &&
                       requireNamespace("R.utils", quietly = TRUE)) "fread" else "read.delim",
  cases = lapply(cases, describe)
)
# NULL entries (probe_metadata_absent) would be dropped by toJSON's list
# handling, so they are written explicitly.
out$null_cases <- I(names(cases)[vapply(cases, is.null, logical(1))])
path <- Sys.getenv("READER_REFERENCE_OUT", file.path(here, "reader_r_reference.json"))
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null", pretty = TRUE), path)
cat("wrote", path, "\n")
