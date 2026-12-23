# Seurat reference for test_v1_model_matches_sctransform in
# tests/test_sctransform_r_fidelity.py: SCTransform(vst.flavor = "v1").
#
# The counts are the test's `_v1_counts()`. From the repository root, write them outside
# the repository and pass the file and the output to this script:
#   python -c "import os, scipy.io, scipy.sparse as sp, sys; sys.path.insert(0, 'tests'); \
#     from test_sctransform_r_fidelity import _v1_counts; \
#     scipy.io.mmwrite(os.path.join(os.environ['TMPDIR'], 'v1.mtx'), \
#                      sp.csc_matrix(_v1_counts()))"
#   Rscript tests/data/make_sct_v1_reference.R "$TMPDIR/v1.mtx" \
#     tests/data/sct_v1_r_reference.json
# glmGamPoi was not installed.
suppressPackageStartupMessages({library(Seurat); library(Matrix); library(jsonlite)})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = TRUE)
m <- as(readMM(args[1]), "CsparseMatrix")
dimnames(m) <- list(paste0("g", seq_len(nrow(m)) - 1L), paste0("c", seq_len(ncol(m)) - 1L))
o <- suppressWarnings(SCTransform(CreateSeuratObject(m), vst.flavor = "v1", min_cells = 0,
                                  verbose = FALSE))
f <- SCTResults(o[["SCT"]], slot = "feature.attributes")
stopifnot(identical(rownames(f), rownames(m)), all(f$genes_log_gmean_step1))
keep <- c("step1_theta", "theta", "(Intercept)", "log_umi", "residual_variance")
write_json(c(list(versions = r_versions()), as.list(f[, keep]),
             list(variable_features = VariableFeatures(o))),
           args[2], auto_unbox = TRUE, digits = NA)
