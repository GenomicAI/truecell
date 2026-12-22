# Seurat reference for tests/test_run_ica_loadings.py (#199): RunICA's
# loadings on the test's scaled matrix, and for tests/test_run_ica_icafast.py
# (#270): its embeddings, and those of rev.ica = TRUE with nics = 4.
#
# From the repository root, write the matrix outside the repository and pass
# it to this script, run from tests/data:
#   OUT=$(mktemp -d)
#   python -c "import sys; sys.path.insert(0, 'tests'); \
#     from test_run_ica_loadings import _scaled; _scaled().to_csv(sys.argv[1])" \
#     "$OUT/ica_scaled.csv"
#   cd tests/data && Rscript make_ica_r_reference.R "$OUT/ica_scaled.csv"
# Seurat 6.0.1, SeuratObject 5.4.0, ica 1.0-3, R 4.6.1.
suppressPackageStartupMessages({library(Seurat); library(jsonlite)})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = TRUE)
x <- as.matrix(read.csv(args[1], row.names = 1, check.names = FALSE))
set.seed(42)
ica <- Seurat:::RunICA.default(x, nics = 5, verbose = FALSE, seed.use = 42)
L <- Loadings(ica)
E <- Embeddings(ica)
rev <- Embeddings(Seurat:::RunICA.default(x, nics = 4, rev.ica = TRUE,
                                          verbose = FALSE, seed.use = 42))
write_json(list(versions = r_versions("ica"),
                features = rownames(L), loadings = unname(split(L, col(L))),
                cells = rownames(E), embeddings = unname(split(E, col(E))),
                rev_embeddings = unname(split(rev, col(rev)))),
           "ica_r_reference.json", digits = NA, auto_unbox = TRUE)
