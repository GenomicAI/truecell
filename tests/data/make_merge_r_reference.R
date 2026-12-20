# What Seurat's merge keeps, recorded for tests/test_merge_union_vs_seurat.py (#189).
#
#   Rscript tests/data/make_merge_r_reference.R
#
# Two objects cut from tests/data/transfer with genes that overlap in part, the
# first with a protein assay and both with an image called "fov"; a third with
# an image called "slice". merge, then JoinLayers on RNA, which is the layout
# truecell keeps (one layer each, not counts.1 and counts.2). The variable
# features each object scales are recorded and given to truecell, so the test
# checks the merge and not variable-feature selection.
#
# Also recorded: repeated cell names, add.cell.ids, a feature-metadata column
# two objects both have, images of two objects with the same project, and an
# SCTransform assay that one or both objects have.

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
x <- Read10X(file.path(here, "transfer"))

with_fov <- function(o, name) {
  coords <- data.frame(x = seq_len(ncol(o)), y = 2 * seq_len(ncol(o)), cell = colnames(o))
  o[[name]] <- suppressWarnings(CreateFOV(CreateCentroids(coords), type = "centroids", assay = "RNA"))
  o
}
make <- function(genes, cells, project, image) {
  o <- CreateSeuratObject(x[genes, cells], project = project)
  o <- NormalizeData(o, verbose = FALSE)
  o <- FindVariableFeatures(o, nfeatures = 15, verbose = FALSE)
  o <- ScaleData(o, verbose = FALSE)
  with_fov(o, image)
}
a <- make(1:60, 1:30, "A", "fov")
protein <- matrix((outer(1:3, 1:30) %% 7) * 1.0, 3, 30,
                  dimnames = list(c("P1", "P2", "P3"), colnames(a)))
a[["ADT"]] <- CreateAssay5Object(counts = as(protein, "dgCMatrix"))
b <- make(31:90, 31:55, "B", "fov")
c3 <- make(1:90, 56:65, "C", "slice")

m <- suppressWarnings(merge(a, list(b, c3)))
j <- JoinLayers(m[["RNA"]])
layer <- function(l) {
  v <- as.matrix(LayerData(j, layer = l))
  list(features = I(rownames(v)), cells = I(colnames(v)), values = unname(signif(v, 12)))
}
meta <- m[[]]
out <- list(
  seurat = as.character(packageVersion("Seurat")),
  seurat_object = as.character(packageVersion("SeuratObject")),
  objects = list(
    a = list(genes = I(rownames(a)), cells = I(colnames(a)), variable = I(VariableFeatures(a))),
    b = list(genes = I(rownames(b)), cells = I(colnames(b)), variable = I(VariableFeatures(b))),
    c = list(genes = I(rownames(c3)), cells = I(colnames(c3)), variable = I(VariableFeatures(c3)))),
  protein = protein,
  assays = I(Assays(m)),
  default_assay = DefaultAssay(m),
  features = I(rownames(m[["RNA"]])),
  merged_layers = I(Layers(m[["RNA"]])),
  default_layer = I(DefaultLayer(m[["RNA"]])),
  variable = I(VariableFeatures(m)),
  joined = list(counts = layer("counts"), data = layer("data"), scale.data = layer("scale.data")),
  adt = list(cells = I(colnames(m[["ADT"]])), features = I(rownames(m[["ADT"]])),
             layers = I(Layers(m[["ADT"]]))),
  cells = I(colnames(m)),
  meta_columns = I(colnames(meta)),
  ncount_adt_missing = I(colnames(m)[is.na(meta$nCount_ADT)]),
  images = lapply(setNames(Images(m), Images(m)), function(i) I(Cells(m[[i]])))
)

# Cell names that repeat across the objects are renamed "<cell>_<i>" with a warning.
warned <- character()
twin <- suppressWarnings(RenameCells(b[, 1:5], new.names = colnames(a)[1:5]))
dup <- withCallingHandlers(merge(a, twin), warning = function(w) {
  warned <<- c(warned, conditionMessage(w)); invokeRestart("muffleWarning")
})
out$repeated <- list(
  warnings = I(unique(grep("duplicated", warned, value = TRUE))),
  cells = I(colnames(dup)),
  images = lapply(setNames(Images(dup), Images(dup)), function(i) I(Cells(dup[[i]]))))
out$prefixed <- I(colnames(merge(a, b, add.cell.ids = c("x", "y"))))

# A feature-metadata column is the last object's that has it, NA where that
# object lacks the gene; one only the first has keeps its values.
fa <- CreateSeuratObject(x[1:6, 1:4]); fb <- CreateSeuratObject(x[4:9, 5:8])
fa[["RNA"]][["foo"]] <- setNames(c(1, 2, 3, 4, 5, 6), rownames(fa))
fb[["RNA"]][["foo"]] <- setNames(c(14, 15, 16, 17, 18, 19), rownames(fb))
fa[["RNA"]][["onlya"]] <- setNames(c(7, 8, 9, 10, 11, 12), rownames(fa))
fm <- merge(fa, fb)[["RNA"]][[]]
out$feature_meta <- list(features = I(rownames(fm)), foo = fm$foo, onlya = fm$onlya)
# Two objects with the same project: images are numbered by object.
out$same_project_images <- I(Images(suppressWarnings(merge(with_fov(fa, "fov"), with_fov(fb, "fov")))))

# An SCT assay one object has is kept as it is, whichever object that is; only a
# merge of two SCT assays loses the variable features.
sct <- function(cells, project) {
  suppressWarnings(SCTransform(CreateSeuratObject(x[, cells], project = project),
                               variable.features.n = 20, min_cells = 1, verbose = FALSE))
}
s1 <- sct(1:150, "S1"); s2 <- sct(261:400, "S2")
plain <- CreateSeuratObject(x[, 151:200], project = "P")
assay <- function(o) {
  a <- o[["SCT"]]
  list(variable = I(VariableFeatures(a)), cells = I(colnames(a)),
       scaled = I(rownames(GetAssayData(a, layer = "scale.data"))),
       models = I(names(slot(a, "SCTModel.list"))), default_layer = DefaultLayer(a))
}
out$sct <- list(
  alone = assay(s1), other = assay(s2),
  first = assay(suppressWarnings(merge(s1, plain))),
  second = assay(suppressWarnings(merge(plain, s1))),
  both = assay(suppressWarnings(merge(s1, s2))))

write_json(out, file.path(here, "merge_r_reference.json"), digits = NA, auto_unbox = TRUE)
cat("wrote merge_r_reference.json\n")
