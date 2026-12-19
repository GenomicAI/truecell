# Seurat reference for tests/test_run_ica_loadings.py (#199): RunICA's
# loadings on the test's scaled matrix.
#
# From the repository root, write the matrix outside the repository and pass
# it to this script, run from tests/data:
#   python -c "import os, sys; sys.path.insert(0, 'tests'); \
#     from test_run_ica_loadings import _scaled; \
#     _scaled().to_csv(os.path.join(os.environ['TMPDIR'], 'ica_scaled.csv'))"
#   cd tests/data && Rscript make_ica_r_reference.R "$TMPDIR/ica_scaled.csv"
# Seurat 6.0.1, SeuratObject 5.4.0, ica 1.0-3, R 4.6.1.
suppressPackageStartupMessages({library(Seurat); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
x <- as.matrix(read.csv(args[1], row.names = 1, check.names = FALSE))
set.seed(42)
ica <- Seurat:::RunICA.default(x, nics = 5, verbose = FALSE, seed.use = 42)
L <- Loadings(ica)
write_json(list(seurat = as.character(packageVersion("Seurat")),
                ica = as.character(packageVersion("ica")),
                features = rownames(L), loadings = unname(split(L, col(L)))),
           "ica_r_reference.json", digits = NA, auto_unbox = TRUE)
