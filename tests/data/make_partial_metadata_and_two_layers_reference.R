# R reference for tests/test_partial_metadata_and_two_layers.py (#195).
#
# AddMetaData() with values for some of the cells, and CreateAssayObject() /
# CreateAssay5Object() given both counts and data.
#
#   Rscript tests/data/make_partial_metadata_and_two_layers_reference.R
#
# writes partial_metadata_and_two_layers_r_reference.json beside this script.
# Seurat 6.0.1, SeuratObject 5.4.0. No data, no random numbers.
suppressPackageStartupMessages({library(Seurat); library(jsonlite); library(Matrix)})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))))

counts <- as(matrix(c(1, 0, 3,  0, 0, 2,  4, 1, 0,  0, 0, 5), nrow = 3,
                    dimnames = list(c("a", "b", "c"), paste0("c", 1:4))), "CsparseMatrix")
try_msg <- function(expr) tryCatch({ expr; "" }, error = function(e) conditionMessage(e))

## ---- AddMetaData over some of the cells ----
make <- function() {
  obj <- suppressWarnings(CreateSeuratObject(counts))
  obj$num <- c(10, 20, 30, 40)
  obj$int <- 1:4
  obj$chr <- c("w", "x", "y", "z")
  obj$fac <- factor(c("u", "v", "u", "v"), levels = c("v", "u"))
  obj
}
show <- function(obj, col) {
  v <- obj[[col, drop = TRUE]]
  list(class = class(v)[1], values = as.character(unname(v)),
       levels = if (is.factor(v)) levels(v) else NULL)
}
some <- c("c3", "c1")
add <- function(value, col) {
  obj <- make()
  msg <- try_msg(obj <- suppressWarnings(AddMetaData(obj, value, col.name = col)))
  c(show(obj, col), list(error = msg))
}
frame <- data.frame(num = c(-3, -1), chr = c("C", "A"), new = c(7, 8), row.names = some)
both <- suppressWarnings(AddMetaData(make(), frame))
one <- suppressWarnings(AddMetaData(make(), frame["num"]))
meta <- list(
  num_into_num = add(setNames(c(-3, -1), some), "num"),
  chr_into_chr = add(setNames(c("C", "A"), some), "chr"),
  chr_into_num = add(setNames(c("C", "A"), some), "num"),
  na_into_num = add(setNames(c(NA, -1), some), "num"),
  chr_into_fac = add(setNames(c("u", "new"), some), "fac"),
  fac_into_fac = add(setNames(factor(c("v", "v"), levels = c("v", "u")), some), "fac"),
  fac_into_chr = add(setNames(factor(c("C", "A")), some), "chr"),
  int_into_int = add(c(c1 = 7L), "int"),
  int_into_num = add(c(c1 = 7L), "num"),
  num_into_int = add(c(c1 = 7.5), "int"),
  int_into_chr = add(c(c1 = 7L), "chr"),
  num_into_chr = add(c(c1 = 7), "chr"),
  lgl_into_int = add(c(c1 = TRUE), "int"),
  lgl_into_chr = add(c(c1 = TRUE), "chr"),
  num_new = {
    obj <- suppressWarnings(AddMetaData(make(), setNames(c(-3, -1), some), col.name = "fresh"))
    show(obj, "fresh")
  },
  frame_one = show(one, "num"),
  frame_num = show(both, "num"), frame_chr = show(both, "chr"), frame_new = show(both, "new")
)

## ---- Both counts and data ----
logged <- log1p(counts)
layers <- function(assay) {
  held <- list()
  for (l in Layers(assay)) {
    m <- LayerData(assay, layer = l)
    held[[l]] <- list(features = I(rownames(m)), cells = I(colnames(m)),
                      values = unname(as.matrix(m)))
  }
  list(features = I(rownames(assay)), cells = I(colnames(assay)), layers = held,
       order = I(Layers(assay)), default = I(DefaultLayer(assay)))
}
v5 <- function(...) {
  out <- NULL
  msg <- try_msg(out <- suppressWarnings(CreateAssay5Object(...)))
  if (nzchar(msg)) list(error = msg) else c(layers(out), list(error = ""))
}
# data in which gene b is detected in every cell: each layer is filtered by its own values.
other <- logged; other["b", ] <- 1
two <- list(
  v3_both = try_msg(CreateAssayObject(counts = counts, data = logged)),
  v5_both = v5(counts = counts, data = logged),
  v5_min_cells = v5(counts = counts, data = logged, min.cells = 2),
  v5_min_cells_differ = v5(counts = counts, data = other, min.cells = 2),
  v5_min_features = v5(counts = counts, data = logged, min.features = 2),
  v5_min_features_differ = v5(counts = counts, data = other, min.features = 2),
  v5_cells_reordered = v5(counts = counts, data = logged[, 4:1]),
  v5_other_cells = v5(counts = counts, data = logged[, 1:3]),
  v5_genes_reordered = v5(counts = counts, data = logged[3:1, ]),
  v5_fewer_genes = v5(counts = counts, data = logged[c("a", "c"), ]),
  v5_other_genes = v5(counts = counts[c("a", "b"), ], data = logged[c("c", "a"), ])
)
write_json(list(versions = r_versions(),
                counts = unname(as.matrix(counts)), other = unname(as.matrix(other)),
                meta = meta, two = two),
           file.path(here, "partial_metadata_and_two_layers_r_reference.json"),
           auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null", na = "string")
