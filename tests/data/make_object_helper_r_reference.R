# What Seurat's object helpers return on tests/data/object_helpers, recorded for
# tests/test_object_helpers_vs_seurat.py.
#
#   python tests/data/make_object_helper_bundle.py
#   Rscript tests/data/make_object_helper_r_reference.R
#
# Needs Seurat and jsonlite. glmGamPoi must NOT be installed: SCTransform takes a
# different path with it, and the SCT case would record that path instead.

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
stopifnot(!requireNamespace("glmGamPoi", quietly = TRUE))
# RegroupIdents breaks ties through table(), which sorts by the collation locale.
invisible(Sys.setlocale("LC_COLLATE", "C"))

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
d <- file.path(here, "object_helpers")

counts <- Read10X(d)
meta <- read.csv(file.path(d, "metadata.csv"), row.names = 1, na.strings = "NA",
                 stringsAsFactors = FALSE)
obj <- CreateSeuratObject(counts, meta.data = meta)
obj$tier <- factor(obj$tier, levels = c("low", "mid", "high"))
Idents(obj) <- factor(obj$ident, levels = c("Tc", "Bc", "Mono"))

read_mat <- function(name) as.matrix(read.csv(file.path(d, name), row.names = 1))
red <- CreateDimReducObject(embeddings = read_mat("embeddings.csv"),
                            loadings = read_mat("loadings.csv"),
                            projected = read_mat("loadings_projected.csv"),
                            key = "PC_", assay = "RNA")
nn_idx <- as.matrix(read.csv(file.path(d, "nn_idx.csv"), header = FALSE))
dimnames(nn_idx) <- NULL
nn <- new("Neighbor", nn.idx = nn_idx, nn.dist = matrix(0, nrow(nn_idx), ncol(nn_idx)),
          cell.names = colnames(obj))

pieces <- function(lst) lapply(lst, function(o) list(
  cells = I(colnames(o)), levels = I(levels(Idents(o))), idents = I(as.character(Idents(o)))))
idents_of <- function(o) list(levels = I(levels(Idents(o))), idents = I(as.character(Idents(o))))
error_of <- function(expr) tryCatch({ expr; NULL }, error = function(e) conditionMessage(e))
q <- function(expr) suppressWarnings(suppressMessages(expr))
# A list of character vectors, keeping empty ones as [] rather than dropping them.
named_cells <- function(lst) lapply(lst, function(x) I(as.character(x)))
top <- function(x) if (is.list(x)) lapply(x, function(v) I(v)) else I(x)

out <- list(versions = r_versions())

out$split_object <- list(
  ident = pieces(SplitObject(obj)),
  sample = pieces(q(SplitObject(obj, split.by = "sample"))),
  batch = pieces(SplitObject(obj, split.by = "batch"))
)
out$split_object_order <- list(ident = I(names(SplitObject(obj))),
                               sample = I(names(q(SplitObject(obj, split.by = "sample")))),
                               batch = I(names(SplitObject(obj, split.by = "batch"))))

out$cells_by_identities <- list(
  all = named_cells(CellsByIdentities(obj)),
  some_idents = named_cells(CellsByIdentities(obj, idents = c("Mono", "Tc", "nope"))),
  some_cells = named_cells(CellsByIdentities(obj, cells = c("C010", "C002", "C001", "zz"))),
  some_cells_order = I(names(CellsByIdentities(obj, cells = c("C010", "C002", "C001")))),
  no_cells_null = is.null(CellsByIdentities(obj, cells = "zz", return.null = TRUE)),
  no_cells_error = error_of(CellsByIdentities(obj, cells = "zz")),
  no_idents_error = error_of(CellsByIdentities(obj, idents = "nope"))
)

out$regroup_idents <- list(
  condition = idents_of(RegroupIdents(obj, metadata = "condition")),
  batch = idents_of(RegroupIdents(obj, metadata = "batch")),
  tier = idents_of(RegroupIdents(obj, metadata = "tier"))
)
all_na <- obj
all_na$gone <- ifelse(as.character(Idents(obj)) == "Mono", NA, "x")
out$regroup_idents$all_na_error <- error_of(RegroupIdents(all_na, metadata = "gone"))

out$top_features <- list(
  d1 = top(TopFeatures(red, dim = 1)),
  d2_n7 = top(TopFeatures(red, dim = 2, nfeatures = 7)),
  d1_balanced = top(TopFeatures(red, dim = 1, balanced = TRUE)),
  d3_balanced_5 = top(TopFeatures(red, dim = 3, nfeatures = 5, balanced = TRUE)),
  d1_balanced_1 = top(TopFeatures(red, dim = 1, nfeatures = 1, balanced = TRUE)),
  d2_balanced_all = top(q(TopFeatures(red, dim = 2, nfeatures = 500, balanced = TRUE))),
  d4_all = top(q(TopFeatures(red, dim = 4, nfeatures = 500))),
  d1_projected = top(TopFeatures(red, dim = 1, projected = TRUE)),
  d2_projected_balanced = top(TopFeatures(red, dim = 2, nfeatures = 10, projected = TRUE,
                                          balanced = TRUE))
)
out$top_cells <- list(
  d1 = top(TopCells(red, dim = 1)),
  d2_balanced = top(TopCells(red, dim = 2, ncells = 12, balanced = TRUE)),
  d1_balanced_all = top(q(TopCells(red, dim = 1, ncells = 500, balanced = TRUE))),
  d3_n1 = top(TopCells(red, dim = 3, ncells = 1)),
  d4_balanced_1 = top(TopCells(red, dim = 4, ncells = 1, balanced = TRUE))
)
out$top_neighbors <- list(
  by_name = I(TopNeighbors(nn, cell = "C007", n = 4)),
  by_index = I(TopNeighbors(nn, cell = 7, n = 4)),
  default = I(TopNeighbors(nn, cell = "C091")),
  too_many_error = error_of(TopNeighbors(nn, cell = "C007", n = 9))
)

hvf <- function(df) list(features = I(rownames(df)), columns = I(colnames(df)),
                         values = lapply(df, function(col) I(if (is.logical(col)) col else as.numeric(col))))
norm <- NormalizeData(obj, verbose = FALSE)
vst <- FindVariableFeatures(norm, nfeatures = 25, verbose = FALSE)
mvp <- FindVariableFeatures(norm, selection.method = "mvp", verbose = FALSE)
disp <- FindVariableFeatures(norm, selection.method = "disp", nfeatures = 25, verbose = FALSE)
sct <- q(SCTransform(obj, variable.features.n = 25, verbose = FALSE, seed.use = 1448145))
out$hvf_info <- list(
  vst = hvf(HVFInfo(vst)),
  vst_status = hvf(HVFInfo(vst, status = TRUE)),
  vst_variable = I(VariableFeatures(vst)),
  mvp_status = hvf(HVFInfo(mvp, status = TRUE)),
  mvp_variable = I(VariableFeatures(mvp)),
  disp_status = hvf(HVFInfo(disp, status = TRUE)),
  disp_variable = I(VariableFeatures(disp)),
  sct_status = hvf(HVFInfo(sct, status = TRUE)),
  sct_variable = I(VariableFeatures(sct)),
  # What sctransform's `variance` column is: the row variance of the counts it
  # was given, over every cell. Recorded so the test can tell.
  sct_variance_is_row_var = isTRUE(all.equal(
    HVFInfo(sct)$variance,
    unname(apply(as.matrix(LayerData(obj, layer = "counts"))[rownames(HVFInfo(sct)), ], 1, var))))
)

path <- Sys.getenv("OBJECT_HELPER_REFERENCE_OUT", file.path(here, "object_helper_r_reference.json"))
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, null = "null", pretty = TRUE), path)
cat("wrote", path, "\n")
