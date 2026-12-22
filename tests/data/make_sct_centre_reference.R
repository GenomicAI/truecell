# Seurat reference for test_pca_on_default_sct_has_no_extra_component
# (tests/test_sctransform_r_fidelity.py, #184).
#
# The counts are the test's `_planted_counts()`. From the repository root,
# write them outside the repository and pass the file to this script:
#   python -c "import os, scipy.io, scipy.sparse as sp, sys; sys.path.insert(0, 'tests'); \
#     from test_sctransform_r_fidelity import _planted_counts; \
#     scipy.io.mmwrite(os.path.join(os.environ['TMPDIR'], 'ref_counts.mtx'), \
#                      sp.csc_matrix(_planted_counts()))"
#   Rscript tests/data/make_sct_centre_reference.R "$TMPDIR/ref_counts.mtx"
# and copy the printed stdev into the test's R_STDEV.
# Seurat 6.0.1, SeuratObject 5.4.0, R 4.6.1; glmGamPoi not installed.
suppressPackageStartupMessages({library(Seurat); library(Matrix); library(jsonlite)})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = TRUE)
m <- as(readMM(if (length(args)) args[1] else "ref_counts.mtx"), "CsparseMatrix")
dimnames(m) <- list(paste0("g", seq_len(nrow(m)) - 1L), paste0("c", seq_len(ncol(m)) - 1L))
o <- CreateSeuratObject(m, min.cells = 0, min.features = 0)
o <- SCTransform(o, vst.flavor = "v2", verbose = FALSE)   # no vars.to.regress
sd <- LayerData(o, assay = "SCT", layer = "scale.data")
o <- RunPCA(o, npcs = 10, verbose = FALSE, seed.use = 42)
cat(toJSON(list(versions = r_versions(),
                max_abs_row_mean = max(abs(rowMeans(sd))),
                stdev = Stdev(o, "pca")[1:6]), auto_unbox = TRUE, digits = NA), "\n")
