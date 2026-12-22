# Seurat's merge of SCTransform assays that scaled different genes, recorded for
# tests/test_sct_merge_residuals.py (#248).
#
#   Rscript tests/data/make_sct_merge_r_reference.R
#
# Objects cut from tests/data/transfer, each fitted by SCTransform with 20 variable
# features. The test gives truecell the models fitted here (coefficients, depths, clip,
# variance floor and stored residuals), so it checks the merge and not the fit.
# "s3" lacks two genes the others scale; "v1" uses vst.flavor = "v1"; "clip" its own clip range;
# "cut" is s1 after a subset that moves its median count, which the floor ignores.
# The objects hold their genes in two different orders, neither alphabetical, since
# the merged scale.data follows the merged assay's.

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
x <- Read10X(file.path(here, "transfer"))
set.seed(1)
g <- sample(rownames(x)); h <- sample(rownames(x))   # two gene orders, neither by name
fit <- function(genes, cells, project, ...) suppressMessages(suppressWarnings(
  SCTransform(CreateSeuratObject(x[genes, cells], project = project), variable.features.n = 20,
              min_cells = 1, verbose = FALSE, ...)))
residuals <- function(o) {
  v <- as.matrix(GetAssayData(o[["SCT"]], layer = "scale.data"))
  list(features = I(rownames(v)), values = unname(v))
}
s1 <- fit(g, 1:40, "S1"); s2 <- fit(h, 261:295, "S2"); s3 <- fit(setdiff(g, c("G069", "G070")), 151:180, "S3")
v1 <- fit(g, 1:40, "V1", vst.flavor = "v1"); w1 <- fit(h, 261:295, "W1", vst.flavor = "v1")
clip <- fit(g, 1:40, "C", clip.range = c(-0.5, 1))
depth <- s1$nCount_RNA
cut <- subset(s1, cells = names(sort(depth, decreasing = TRUE))[1:12])
stopifnot(median(LayerData(cut[["RNA"]], "counts")@x) != median(LayerData(s1[["RNA"]], "counts")@x))

describe <- function(o) {
  m <- o[["SCT"]]@SCTModel.list[[1]]
  f <- m@feature.attributes
  list(genes = I(rownames(o[["RNA"]])), cells = I(colnames(o)), fitted = I(rownames(f)),
       # as text: a gene fitted as Poisson has theta = Inf
       theta = I(format(f$theta, digits = 17)), intercept = f[["(Intercept)"]], log_umi = f$log_umi,
       umi = m@cell.attributes$umi, cell_log_umi = m@cell.attributes$log_umi, median_umi = m@median_umi,
       clip = m@clips$sct, min_variance = format(m@arguments$min_variance, digits = 17),
       scale.data = residuals(o))
}
merged <- function(..., values = TRUE) {
  o <- suppressWarnings(merge(...)); a <- o[["SCT"]]
  c(residuals(o)[c("features", if (values) "values")], list(cells = I(colnames(o)), variable = I(as.character(VariableFeatures(a))),
                       models = I(names(a@SCTModel.list)),
                       model_cells = lapply(unname(a@SCTModel.list), function(m) I(rownames(m@cell.attributes)))))
}
two <- suppressWarnings(merge(s1, s2))
twin <- RenameCells(s2, new.names = colnames(s1)[1:35])
prepped <- suppressMessages(PrepSCTFindMarkers(two, verbose = FALSE))
Idents(prepped) <- rep(c("a", "b"), c(40, 35))
de <- FindMarkers(prepped, ident.1 = "a", ident.2 = "b", assay = "SCT", test.use = "t",
                  logfc.threshold = 0, min.pct = 0, verbose = FALSE)
pca <- suppressWarnings(RunPCA(two, assay = "SCT", features = residuals(two)$features, npcs = 5,
                               approx = FALSE, verbose = FALSE))
out <- list(
  versions = r_versions(),
  objects = lapply(list(s1 = s1, s2 = s2, s3 = s3, v1 = v1, w1 = w1, clip = clip, cut = cut), describe),
  two = merged(s1, s2), three = merged(s1, list(s2, s3)), before = merged(two, s3, values = FALSE),
  last = merged(s3, two, values = FALSE), repeated = merged(s1, twin, values = FALSE), v1 = merged(v1, w1),
  clip = merged(clip, s2), cut = merged(cut, s2),
  markers = list(genes = I(rownames(de)), p_val = de$p_val, avg_log2FC = de$avg_log2FC),
  stdev = Stdev(pca[["pca"]])[1:5])
write_json(out, file.path(here, "sct_merge_r_reference.json"), digits = 10, auto_unbox = TRUE)
cat("wrote sct_merge_r_reference.json\n")
