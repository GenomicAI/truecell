# What CreateSeuratObject keeps, and the nFeature it records, for a counts
# matrix that stores zeros and one negative entry, held in memory and on disk,
# recorded for tests/test_create_stored_zeros.py (#305).
#
#   Rscript tests/data/make_create_stored_zeros_reference.R
#
# Seurat 6.0.1 has two rules for the detection count behind min.features,
# min.cells and nFeature:
#
# * in memory (dgCMatrix): entries > 0 -- csum/fsum(counts > 0) in
#   SeuratObject:::.CreateStdAssay.list for v5, colSums/rowSums(counts > 0) in
#   CreateAssayObject for v3, colSums(object > 0) in .CalcN;
# * on disk (a BPCells IterableMatrix): stored entries -- the same constructor
#   takes BPCells::matrix_stats(counts, col_stats/row_stats = "nonzero"), which
#   counts every stored entry, a stored zero or a negative value included, and
#   Seurat:::.CalcN.IterableMatrix takes the same statistic for nFeature.
#
# The dgCMatrix is built with new() so the zeros stay stored; write_matrix_dir
# keeps them in the BPCells store (matrix_stats is printed to show it). The
# output is printed; the test carries the values.

suppressPackageStartupMessages({
  library(Seurat)
  library(BPCells)
})

m <- new("dgCMatrix", Dim = c(3L, 4L),
         Dimnames = list(c("a", "b", "c"), c("w", "x", "y", "z")),
         i = c(0L, 1L, 2L, 0L, 1L, 2L, 0L, 1L, 0L, 1L, 2L),
         p = c(0L, 3L, 6L, 8L, 11L),
         x = c(1, 0, 0, 1, 1, 0, 2, -1, 3, 2, 5))
stopifnot(length(m@x) == 11L)

store <- tempfile("stored_zeros_bp")
on.exit(unlink(store, recursive = TRUE))
bp <- suppressWarnings(write_matrix_dir(m, store))
print(matrix_stats(bp, row_stats = "nonzero", col_stats = "nonzero"))

# (min.cells, min.features). The three added on disk are where stored entries
# and entries > 0 part most. In memory they would leave a single gene or a
# single cell, which Seurat 6.0.1's v5 constructor stops on, so they are run on
# disk only.
thresholds <- list(c(0, 0), c(0, 2), c(2, 0), c(2, 2), c(1, 2))
thresholds_disk <- c(thresholds, list(c(3, 0), c(0, 3), c(3, 3)))
show <- function(label, o, args) {
  cat(sprintf("%s min.cells=%d min.features=%d genes=%s cells=%s nFeature=%s nCount=%s\n",
              label, args[1], args[2],
              paste(rownames(o), collapse = ","), paste(colnames(o), collapse = ","),
              paste(o$nFeature_RNA, collapse = ","), paste(o$nCount_RNA, collapse = ",")))
}

for (version in c("v5", "v3")) {
  options(Seurat.object.assay.version = version)
  for (args in thresholds) {
    show(paste(version, "memory"),
         CreateSeuratObject(m, min.cells = args[1], min.features = args[2]), args)
  }
}
options(Seurat.object.assay.version = "v5")
for (args in thresholds_disk) {
  show("v5 disk", CreateSeuratObject(bp, min.cells = args[1], min.features = args[2]), args)
}
# With assay version "v3", CreateSeuratObject.default still builds a v5 assay
# for a BPCells matrix (anything but a matrix or a dgCMatrix), with the message
# "Counts matrix provided is not sparse; vreating v5 assay in Seurat object",
# so the values equal the v5 ones on disk.
options(Seurat.object.assay.version = "v3")
for (args in thresholds_disk) {
  o <- CreateSeuratObject(bp, min.cells = args[1], min.features = args[2])
  show(paste("v3 disk", class(o[["RNA"]])), o, args)
}
