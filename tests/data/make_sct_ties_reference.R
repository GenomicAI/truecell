# Seurat reference for test_genes_whose_variance_equals_their_mean in
# tests/test_sctransform_r_fidelity.py (#263): the variance and theta SCTransform gives
# genes whose variance equals their mean, which only rounding tells apart.
#
# The counts are the test's `_tied_counts()`. From the repository root, write them outside
# the repository and pass the file and the output to this script:
#   python -c "import os, scipy.io, scipy.sparse as sp, sys; sys.path.insert(0, 'tests'); \
#     from test_sctransform_r_fidelity import _tied_counts; \
#     scipy.io.mmwrite(os.path.join(os.environ['TMPDIR'], 'ties.mtx'), \
#                      sp.csc_matrix(_tied_counts()))"
#   Rscript tests/data/make_sct_ties_reference.R "$TMPDIR/ties.mtx" \
#     tests/data/sct_ties_r_reference.json
# Run on an ARM Mac, whose processor adds the zeros' part with one rounding; an x86 one
# may differ. glmGamPoi was not installed.
suppressPackageStartupMessages({library(Seurat); library(Matrix); library(jsonlite)})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = TRUE)
m <- as(readMM(args[1]), "CsparseMatrix")
dimnames(m) <- list(paste0("g", seq_len(nrow(m)) - 1L), paste0("c", seq_len(ncol(m)) - 1L))
o <- suppressWarnings(SCTransform(CreateSeuratObject(m), vst.flavor = "v2", min_cells = 0,
                                  verbose = FALSE))
f <- SCTResults(o[["SCT"]], slot = "feature.attributes")
stopifnot(identical(rownames(f), rownames(m)))
# As text: the variance to the last bit, and theta because it can be Inf.
write_json(list(versions = r_versions(), variance = sprintf("%a", f$variance),
                theta = sprintf("%.17g", f$theta)),
           args[2], auto_unbox = TRUE)
