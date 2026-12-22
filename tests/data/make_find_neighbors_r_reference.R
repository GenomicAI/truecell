# What FindNeighbors(return.neighbor = TRUE) returns for the embedding in
# tests/data/find_neighbors_r_reference.json, for
# tests/test_find_neighbors_return_neighbor.py.
#
#   Rscript tests/data/make_find_neighbors_r_reference.R
#
# The embedding, the cells and the rows to check are read from the file and written
# back. They are 435 cells of Seurat's PCA of pbmc3k: every neighbour of 25 seed cells
# on the full 2,700, so that the seeds' neighbours here are the ones they have there.
# nn.method = "rann" is exact; Seurat's default, annoy, is approximate.
suppressPackageStartupMessages({ library(Seurat); library(jsonlite) })
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
path <- file.path(here, "find_neighbors_r_reference.json")
ref <- fromJSON(path)

emb <- ref$pca
dimnames(emb) <- list(ref$cells, paste0("PC_", seq_len(ncol(emb))))
nn <- FindNeighbors(emb, k.param = 20, nn.method = "rann", return.neighbor = TRUE, verbose = FALSE)
rows <- ref$check_rows + 1  # 0-based in the file, as in truecell

out <- list(versions = r_versions("RANN"), cells = ref$cells, pca = ref$pca,
            check_rows = ref$check_rows, expected_idx = Indices(nn)[rows, ] - 1,
            expected_dist = Distances(nn)[rows, ])
writeLines(toJSON(out, digits = 22, auto_unbox = TRUE), path)
cat("wrote", path, "\n")
