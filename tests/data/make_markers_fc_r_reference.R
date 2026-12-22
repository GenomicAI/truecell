# What Seurat's FindMarkers returns for the fold change and percentages when the
# tested layer is not `data`, or the data is not log-normalised; recorded for
# tests/test_markers_fold_change_vs_seurat.py (#176).
#
#   python tests/data/make_transfer_bundle.py
#   Rscript tests/data/make_markers_fc_r_reference.R
#
# The transfer bundle's 510 cells, Tc against Mono, Seurat's defaults
# (logfc.threshold = 0.1, min.pct = 0.01, wilcox) except where a run says.
# FindMarkers takes avg_log2FC, pct.1 and pct.2 from `fc.slot` ("data" by
# default), whichever layer it tests, and averages them as the recorded
# NormalizeData method says: log1p-normalised data through expm1, anything
# else (CLR, RC) as it is.
#
# The runs:
#   lognormalize   NormalizeData (LogNormalize), the default call
#   counts         slot = "counts": tested on counts, fold change from data
#   scale_data     slot = "scale.data", features = the variable features (the
#                  only ones scaled; Seurat stops on any other)
#   fc_scale_data  fc.slot = "scale.data", features = the variable features:
#                  avg_diff, the difference of the scaled means
#   fc_counts      fc.slot = "counts"
#   negbinom_scale slot = "scale.data", test.use = "negbinom": the test runs on
#                  counts whatever slot says (DEmethods_counts), and p_val_adj
#                  multiplies by the number of genes in counts
#   clr            NormalizeData(normalization.method = "CLR", margin = 2)
#   rc             NormalizeData(normalization.method = "RC")
#   all_clr        FindAllMarkers on the CLR object
#   deseq2_pos     test.use = "DESeq2", only.pos = TRUE: the fold-change filter
#                  keeps fc >= 0 before DESeq2 fits, which moves its size
#                  factors and dispersions
#   all_scale      FindAllMarkers(slot = "scale.data", logfc.threshold = 1):
#                  presto's fast path tests only the genes scale.data holds
#                  and runs no fold-change filter on scale.data
#
# The `roc` tables, test.use = "roc" (#180), are kept apart because they have no
# p-value: avg_diff is the difference of the groups' ExpMean, log(mean(expm1(x)) + 1),
# of the layer tested, whatever that layer is.
#   data           the default call
#   scale_data     slot = "scale.data", features = the variable features
#   clr            the CLR object

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
d <- file.path(here, "transfer")
counts <- Read10X(d)
meta <- read.csv(file.path(d, "metadata.csv"), row.names = 1, stringsAsFactors = FALSE)
vf <- readLines(file.path(d, "variable_features.txt"))

prepared <- function(method, ...) {
  o <- CreateSeuratObject(counts, meta.data = meta)
  o <- NormalizeData(o, normalization.method = method, verbose = FALSE, ...)
  o <- ScaleData(o, features = vf, verbose = FALSE)
  Idents(o) <- "type"
  o
}

table_of <- function(r, fc) {
  list(
    genes = I(rownames(r)),
    fc_name = fc,
    p_val = I(signif(r$p_val, 12)),
    fc = I(signif(r[[fc]], 12)),
    pct.1 = I(r$pct.1),
    pct.2 = I(r$pct.2),
    p_val_adj = I(signif(r$p_val_adj, 12))
  )
}

one <- function(o, ..., fc = "avg_log2FC") {
  args <- list(...)
  r <- FindMarkers(o, ident.1 = "Tc", ident.2 = "Mono", verbose = FALSE, ...)
  out <- table_of(r, fc)
  out$params <- lapply(args, function(a) if (length(a) > 1) I(a) else a)
  out
}

lognorm <- prepared("LogNormalize")
clr <- prepared("CLR", margin = 2)
rc <- prepared("RC")

all_clr <- FindAllMarkers(clr, verbose = FALSE)
all_scale <- FindAllMarkers(lognorm, slot = "scale.data", logfc.threshold = 1, verbose = FALSE)
stopifnot(requireNamespace("presto", quietly = TRUE), requireNamespace("DESeq2", quietly = TRUE))
runs <- list(
  lognormalize = one(lognorm),
  counts = one(lognorm, slot = "counts"),
  scale_data = one(lognorm, slot = "scale.data", features = vf),
  fc_scale_data = one(lognorm, fc.slot = "scale.data", features = vf, fc = "avg_diff"),
  fc_counts = one(lognorm, fc.slot = "counts"),
  negbinom_scale = one(lognorm, slot = "scale.data", features = vf, test.use = "negbinom"),
  clr = one(clr),
  rc = one(rc),
  deseq2_pos = one(lognorm, test.use = "DESeq2", only.pos = TRUE),
  all_scale = c(table_of(all_scale, "avg_log2FC"),
                list(cluster = I(as.character(all_scale$cluster)),
                     gene = I(all_scale$gene),
                     params = list(slot = "scale.data", logfc.threshold = 1))),
  all_clr = c(table_of(all_clr, "avg_log2FC"),
              list(cluster = I(as.character(all_clr$cluster)),
                   gene = I(all_clr$gene), params = list()))
)

roc_of <- function(o, ...) {
  r <- FindMarkers(o, ident.1 = "Tc", ident.2 = "Mono", test.use = "roc", verbose = FALSE, ...)
  list(genes = I(rownames(r)), myAUC = I(r$myAUC), avg_diff = I(signif(r$avg_diff, 12)),
       avg_log2FC = I(signif(r$avg_log2FC, 12)))
}
roc <- list(
  data = roc_of(lognorm),
  scale_data = roc_of(lognorm, slot = "scale.data", features = vf),
  clr = roc_of(clr)
)

out <- list(
  versions = r_versions(),
  normalization = lapply(list(lognormalize = lognorm, clr = clr, rc = rc), function(o)
    Command(o, "NormalizeData.RNA", "normalization.method")),
  variable_features = I(vf),
  runs = runs,
  roc = roc
)
write_json(out, file.path(here, "markers_fc_r_reference.json"), digits = NA,
           auto_unbox = TRUE, null = "null", pretty = FALSE)
cat("wrote", file.path(here, "markers_fc_r_reference.json"), "\n")
