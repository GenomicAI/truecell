# Seurat's SCTransform on counts split by sample, and what is read from the models after it,
# for tests/test_sct_layers_vs_seurat.py (#482, #483, #484, #485).
#
#   Rscript tests/data/make_sct_layers_reference.R
#
# The counts are tests/data/transfer, cut into samples of unequal size. truecell fits its own
# models here, from the same counts. "genes" gives the samples different genes: each layer
# lacks some that the others have.
# FetchResiduals(reference.SCT.model =) stops in Seurat 6.0.1 ("cannot get a slot"), so its
# numbers come from the function under it, FetchResidualSCTModel. GetResidual and
# PrepSCTFindMarkers stop on split counts whose samples have different genes ("subscript
# out of bounds"), so they get them joined.

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
x <- Read10X(file.path(here, "transfer"))
quiet <- function(e) suppressMessages(suppressWarnings(e))
matrix_of <- function(m) list(features = I(rownames(m)), values = unname(as.matrix(m)))

cells <- list(a = 1:80, b = 261:310, c = 401:460)
drop <- list(a = c("G003", "G070"), b = c("G011"), c = character())
split_object <- function(samples, different = FALSE) {
  parts <- lapply(samples, function(s) {
    keep <- if (different) setdiff(rownames(x), drop[[s]]) else rownames(x)
    CreateSeuratObject(x[keep, cells[[s]]], project = s)
  })
  o <- quiet(merge(parts[[1]], parts[-1]))
  o$depth <- log10(o$nCount_RNA) + rep(c(0, 0.1, 0.3), length.out = ncol(o))
  o
}
fit <- function(o, ...) quiet(SCTransform(o, min_cells = 5, verbose = FALSE, ...))
describe <- function(o) {
  a <- o[["SCT"]]
  list(genes = I(rownames(a)), cells = I(colnames(a)),
       counts = unname(as.matrix(LayerData(a, "counts"))),
       scale.data = matrix_of(LayerData(a, "scale.data")),
       variable = I(VariableFeatures(a)),
       models = lapply(unname(a@SCTModel.list), function(m) {
         f <- m@feature.attributes
         list(genes = I(rownames(f)), theta = I(format(f$theta, digits = 17)),
              intercept = f[["(Intercept)"]], residual_variance = f$residual_variance,
              residual_mean = f$residual_mean, cells = I(rownames(m@cell.attributes)),
              median_umi = m@median_umi, clip = m@clips$sct,
              min_variance = m@arguments$min_variance)
       }))
}
shared <- function(o, n) I(SelectSCTIntegrationFeatures(o, nfeatures = n, verbose = FALSE))
prepped <- function(o) unname(as.matrix(LayerData(
  quiet(PrepSCTFindMarkers(o, verbose = FALSE))[["SCT"]], "counts")))

two <- fit(split_object(c("a", "b")), variable.features.n = 20)
three <- fit(split_object(c("a", "b", "c")), variable.features.n = 20)
genes <- fit(split_object(c("a", "b", "c"), TRUE), variable.features.n = 20)
regressed <- fit(split_object(c("a", "b")), variable.features.n = 20, vars.to.regress = "depth")
v1 <- fit(split_object(c("a", "b")), variable.features.n = 20, vst.flavor = "v1")
cut_one <- fit(CreateSeuratObject(x[, cells$a]), variable.features.n = NULL)
cut_three <- fit(split_object(c("a", "b", "c"), TRUE), variable.features.n = NULL,
                 variable.features.rv.th = 1.1)

joined <- genes
joined[["RNA"]] <- JoinLayers(joined[["RNA"]])
models <- lapply(genes[["SCT"]]@SCTModel.list, function(m) rownames(m@feature.attributes))
everywhere <- Reduce(intersect, models)
some <- setdiff(Reduce(union, models), everywhere)
stored <- rownames(LayerData(genes[["SCT"]], "scale.data"))
asked <- c(setdiff(everywhere, stored)[1:4], stored[c(5, 2)], some[1:2])
one_asked <- c(setdiff(rownames(cut_one[["SCT"]]), VariableFeatures(cut_one))[1:4],
               VariableFeatures(cut_one)[2:1])
fetch <- function(o, features, ...) matrix_of(quiet(
  FetchResiduals(o, features = features, verbose = FALSE, ...)))
added <- function(o, features, ...) matrix_of(LayerData(quiet(
  GetResidual(o, features = features, verbose = FALSE, ...))[["SCT"]], "scale.data"))
reference <- Seurat:::FetchResidualSCTModel(
  cut_one[["SCT"]], umi.object = cut_one[["RNA"]], SCTModel = "model1",
  reference.SCT.model = two[["SCT"]]@SCTModel.list[[2]], new_features = one_asked)
attr(reference, "has_missing_residuals") <- NULL

merged <- function(..., n = 20) {
  parts <- lapply(list(...), function(s) fit(CreateSeuratObject(
    x[setdiff(rownames(x), drop[[s]]), cells[[s]]]), variable.features.n = n))
  quiet(merge(parts[[1]], parts[-1]))
}
write_json(list(
  versions = r_versions(),
  cells = lapply(cells, function(i) I(colnames(x)[i])), drop = lapply(drop, I),
  two = c(describe(two), list(prep = prepped(two))), three = describe(three),
  genes = c(describe(genes), list(prep = prepped(joined))),
  regressed = describe(regressed), v1 = describe(v1),
  cut_one = describe(cut_one)[c("variable", "scale.data")],
  cut_three = describe(cut_three)[c("variable", "scale.data")],
  asked = I(asked), one_asked = I(one_asked),
  fetch = list(
    one = fetch(cut_one, one_asked), several = fetch(genes, asked),
    several_na = fetch(genes, asked, na.rm = FALSE),
    clip = fetch(genes, asked, clip.range = c(-0.4, 0.9)),
    replaced = fetch(genes, asked, clip.range = c(-0.4, 0.9), replace.value = TRUE),
    reference = matrix_of(reference)),
  added = list(one = added(cut_one, one_asked), several = added(joined, asked),
               several_na = added(joined, asked, na.rm = FALSE),
               replaced = added(joined, asked, clip.range = c(-0.4, 0.9), replace.value = TRUE)),
  shared = list(two_10 = shared(two, 10), two_25 = shared(two, 25), three_7 = shared(three, 7),
                three_25 = shared(three, 25), genes_25 = shared(genes, 25),
                genes_200 = shared(genes, 200), merged_12 = shared(merged("a", "b", "c"), 12))),
  file.path(here, "sct_layers_r_reference.json"), digits = 8, auto_unbox = TRUE, na = "null")
cat("wrote sct_layers_r_reference.json\n")
