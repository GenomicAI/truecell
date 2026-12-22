# Seurat reference for tests/test_spca_vs_seurat.py (#311): RunSPCA on the
# test's scaled matrix with a directed KNN graph, a weighted directed graph and
# a symmetric SNN graph, each used as given.
#
# From the repository root, write the inputs outside the repository and pass
# the directory to this script, run from tests/data:
#   OUT=$(mktemp -d)
#   python -c "import sys; sys.path.insert(0, 'tests'); \
#     from test_spca_vs_seurat import write_inputs; write_inputs(sys.argv[1])" "$OUT"
#   cd tests/data && Rscript make_spca_r_reference.R "$OUT"
# Seurat 6.0.1, SeuratObject 5.4.0, irlba 2.3.7, R 4.6.1.
suppressPackageStartupMessages({library(Seurat); library(Matrix); library(jsonlite)})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
dir <- commandArgs(trailingOnly = TRUE)[1]
x <- as.matrix(read.csv(file.path(dir, "spca_scaled.csv"), row.names = 1,
                        check.names = FALSE))
obj <- CreateSeuratObject(counts = as(abs(x), "dgCMatrix"))
obj <- SetAssayData(obj, layer = "scale.data", new.data = x)
out <- list()
for (name in c("RNA_nn", "weighted", "RNA_snn")) {
  g <- as(readMM(file.path(dir, paste0(name, ".mtx"))), "CsparseMatrix")
  dimnames(g) <- list(colnames(x), colnames(x))
  obj[[name]] <- as.Graph(g)
  obj <- RunSPCA(obj, graph = name, features = rownames(x), npcs = 10,
                 verbose = FALSE)
  L <- Loadings(obj[["spca"]])
  E <- Embeddings(obj[["spca"]])
  out[[name]] <- list(features = rownames(L),
                      loadings = unname(split(L, col(L))),
                      embeddings = unname(split(E, col(E))),
                      stdev = Stdev(obj[["spca"]]))
}
write_json(list(versions = r_versions("irlba"),
                features = rownames(x), graphs = out),
           "spca_r_reference.json", digits = NA, auto_unbox = TRUE)
