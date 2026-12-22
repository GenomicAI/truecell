# Seurat reference for tests/test_sct_corrected_counts.py (#363): the corrected counts
# of SCTransform with vst.flavor "v2", and those of PrepSCTFindMarkers.
#
# The counts are the test's `_counts()`. From the repository root, write them outside
# the repository and pass the file and the output to this script:
#   python -c "import os, scipy.io, scipy.sparse as sp, sys; sys.path.insert(0, 'tests'); \
#     from test_sct_corrected_counts import _counts; \
#     scipy.io.mmwrite(os.path.join(os.environ['TMPDIR'], 'ref_counts.mtx'), \
#                      sp.csc_matrix(_counts()))"
#   Rscript tests/data/make_sct_corrected_reference.R "$TMPDIR/ref_counts.mtx" \
#     tests/data/sct_corrected_r_reference.json
# glmGamPoi was not installed.
suppressPackageStartupMessages({library(Seurat); library(Matrix); library(jsonlite)})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = TRUE)
m <- as(readMM(args[1]), "CsparseMatrix")
dimnames(m) <- list(paste0("g", seq_len(nrow(m)) - 1L), paste0("c", seq_len(ncol(m)) - 1L))
fit <- function(m) suppressWarnings(SCTransform(CreateSeuratObject(m), vst.flavor = "v2",
                                                min_cells = 0, verbose = FALSE))
corrected <- function(o) unname(as.matrix(LayerData(o, assay = "SCT", layer = "counts")))
half <- ncol(m) / 2
merged <- merge(fit(m[, 1:half]), fit(m[, (half + 1):ncol(m)]))
merged <- suppressWarnings(PrepSCTFindMarkers(merged, verbose = FALSE))
stopifnot(identical(colnames(merged), colnames(m)), identical(rownames(merged[["SCT"]]), rownames(m)))
write_json(list(versions = r_versions(),
                corrected = corrected(fit(m)), prep = corrected(merged)),
           args[2], auto_unbox = TRUE, digits = NA)
