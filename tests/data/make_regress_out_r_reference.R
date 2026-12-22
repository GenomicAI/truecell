# ScaleData(vars.to.regress = ...) on numeric, text, logical and factor
# covariates, Seurat 6.0.1, for tests/test_regress_out_vs_seurat.py (#183).
#
# The planted transfer bundle (tests/data/transfer, 510 cells, 90 genes):
# NormalizeData, then ScaleData on the first 20 variable features with each
# set of covariates below. `type` (3 levels) and `object` (2) are text columns,
# `in_full` is logical, `nCount_RNA` numeric. `type_unused` is `type` as a factor
# with a fourth level no cell has. `score_na` is a numeric column with one
# missing value: Seurat stops there, and the message is recorded.
#
# Then the rules of R's QR and of ScaleData's lookup: `near` is nCount_RNA plus
# 1e-9 of its SD times sin(1..n), which R's QR (tol 1e-7) drops as a copy;
# `tiny` is nCount_RNA * 1e-18, which it keeps whatever its scale; `stamp` is a
# POSIXct, 1.7e9 + 10 * nCount_RNA seconds, which lm fits as a number; and a
# gene among the scaled features, which ScaleData fits on that gene's data.
# The messages R stops with on an infinite value, on a text column with one
# value, and in SCTransform on a name not in the meta data are recorded too.
#
#   Rscript tests/data/make_regress_out_r_reference.R

suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))

here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
d <- file.path(here, "transfer")
meta <- read.csv(file.path(d, "metadata.csv"), row.names = 1)
obj <- CreateSeuratObject(Read10X(d), meta.data = meta)
obj <- NormalizeData(obj, verbose = FALSE)
features <- readLines(file.path(d, "variable_features.txt"))[1:20]
obj$type_unused <- factor(obj$type, levels = c(sort(unique(obj$type)), "unused"))
set.seed(1)
obj$score_na <- rnorm(ncol(obj))
obj$score_na[7] <- NA
obj$near <- obj$nCount_RNA + 1e-9 * sd(obj$nCount_RNA) * sin(seq_len(ncol(obj)))
obj$tiny <- obj$nCount_RNA * 1e-18
obj$stamp <- as.POSIXct(1.7e9 + 10 * obj$nCount_RNA, origin = "1970-01-01", tz = "UTC")
obj$score_inf <- obj$nCount_RNA
obj$score_inf[7] <- Inf
obj$one <- "a"

runs <- list(
  numeric = "nCount_RNA",
  text = "type",
  text_and_numeric = c("type", "nCount_RNA"),
  two_texts = c("object", "type"),
  logical = "in_full",
  unused_level = "type_unused",
  near_copy = c("nCount_RNA", "near"),
  tiny_scale = "tiny",
  posixct = "stamp",
  gene = features[3],
  gene_and_numeric = c("nCount_RNA", features[3])
)

out <- list()
for (name in names(runs)) {
  x <- ScaleData(obj, features = features, vars.to.regress = runs[[name]], verbose = FALSE)
  m <- LayerData(x, "scale.data")[features, ]
  out[[name]] <- list(vars = runs[[name]], scale_data = unname(lapply(seq_len(nrow(m)), function(i) m[i, ])))
}
plain <- LayerData(ScaleData(obj, features = features, verbose = FALSE), "scale.data")[features, ]

stops <- function(expr) tryCatch({ expr; "no error" }, error = function(e) conditionMessage(e))
missing <- stops(ScaleData(obj, features = features, vars.to.regress = "score_na", verbose = FALSE))
infinite <- stops(ScaleData(obj, features = features, vars.to.regress = "score_inf", verbose = FALSE))
one_value <- stops(ScaleData(obj, features = features, vars.to.regress = "one", verbose = FALSE))
sct_absent <- stops(SCTransform(obj, vars.to.regress = c("nCount_RNA", "no_such"), verbose = FALSE))

write_json(
  list(versions = r_versions(),
       features = features, cells = colnames(obj),
       score_na = unname(obj$score_na), runs = out,
       unregressed = unname(lapply(seq_len(nrow(plain)), function(i) plain[i, ])),
       missing_value_error = missing, infinite_value_error = infinite,
       one_value_error = one_value, sct_absent_error = sct_absent),
  file.path(here, "regress_out_r_reference.json"), digits = I(12), auto_unbox = TRUE, na = "null"
)
cat("wrote", file.path(here, "regress_out_r_reference.json"), "\n")
