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
# two objects both have, images of two objects with the same project, an
# SCTransform assay that one or both objects have, and FindMarkers, DoHeatmap,
# CalcPerturbSig, RunPCA and RunICA on a protein assay only the second object has,
# and the functions of #304 that read that assay: AggregateExpression,
# AverageExpression, the expression plots, AddModuleScore and FetchData.

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))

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
  versions = r_versions(),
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

# FindMarkers compares the cells the assay has, wherever they are in the merge,
# and stops for a group with none of them.
mk <- CreateSeuratObject(x[, 1:25], project = "M1")
pr <- CreateSeuratObject(x[, 26:105], project = "M2")
raised <- matrix(outer(1:6, 1:80, function(i, j) (i * j * j + 7 * i + 3 * j) %% 11) * 1.0, 6, 80,
                 dimnames = list(paste0("P", 1:6), colnames(pr)))
raised[1, 1:30] <- raised[1, 1:30] + 12
# One untied top value each: presto leaves the ties at the top value out of its
# tie correction, where base R's wilcox.test and truecell count them.
raised[cbind(1:6, 1:6)] <- 60
pr[["ADT"]] <- CreateAssay5Object(counts = as(raised, "dgCMatrix"))
pr <- NormalizeData(pr, assay = "ADT", verbose = FALSE)
both <- suppressWarnings(merge(mk, pr))
Idents(both) <- c(rep("p", 25), rep("x", 30), rep("y", 30), rep("z", 20))
markers <- function(i, j, test) {
  r <- FindMarkers(both, ident.1 = i, ident.2 = j, assay = "ADT", test.use = test,
                   logfc.threshold = 0, min.pct = 0, verbose = FALSE)
  list(genes = I(rownames(r)), p_val = r$p_val, avg_log2FC = r$avg_log2FC,
       pct.1 = r$pct.1, pct.2 = r$pct.2, p_val_adj = r$p_val_adj)
}
stopped <- function(i, j) tryCatch({ markers(i, j, "wilcox"); "" }, error = conditionMessage)
all.warned <- character()
every <- withCallingHandlers(
  FindAllMarkers(both, assay = "ADT", logfc.threshold = 0, min.pct = 0, return.thresh = 1.1,
                 verbose = FALSE),
  warning = function(w) { all.warned <<- c(all.warned, conditionMessage(w)); invokeRestart("muffleWarning") })
out$markers <- list(
  counts = unname(raised), cells_without = I(colnames(mk)), cells_with = I(colnames(pr)),
  idents = I(as.character(Idents(both))),
  x_y = list(wilcox = markers("x", "y", "wilcox"), t = markers("x", "y", "t")),
  x_rest = list(wilcox = markers("x", NULL, "wilcox"), t = markers("x", NULL, "t")),
  x_py = list(wilcox = markers("x", c("p", "y"), "wilcox")),
  stopped = list(p_x = stopped("p", "x"), x_p = stopped("x", "p"), p_rest = stopped("p", NULL)),
  all_clusters = I(unique(as.character(every$cluster))), all_warnings = I(all.warned))

# DoHeatmap draws the assay's cells and stops for a cell the assay lacks.
# CalcPerturbSig stops when the assay lacks one of the object's cells, and runs
# once the object is cut down to the assay's cells. The embedding and the guide
# labels follow each cell's number in the merge.
proteins <- rownames(raised)
drawn <- suppressWarnings(DoHeatmap(both, features = proteins, assay = "ADT", slot = "data"))$data
drawn <- drawn[!is.na(drawn$Expression), ]
# The cells in the order drawn, and each protein's value in them; drawn$Cell also
# holds the blank columns between groups, which have no value.
shown <- levels(drawn$Cell)[levels(drawn$Cell) %in% as.character(drawn$Cell)]
value <- tapply(drawn$Expression, list(as.character(drawn$Feature), as.character(drawn$Cell)), sum)
k <- seq_len(ncol(both))
emb <- cbind(emb_1 = (k * 37) %% 101 / 10, emb_2 = (k * k * 13) %% 97 / 10 + k / 1000)
rownames(emb) <- colnames(both)
both[["emb"]] <- CreateDimReducObject(embeddings = emb, key = "emb_", assay = "RNA")
both$guide <- ifelse(k %% 2 == 1, "NT", "KO")
perturb <- function(o) CalcPerturbSig(o, assay = "ADT", features = proteins, gd.class = "guide",
                                      nt.cell.class = "NT", reduction = "emb", ndims = 2,
                                      num.neighbors = 5, verbose = FALSE)
prtb <- perturb(subset(both, cells = colnames(pr)))[["PRTB"]]
out$plots <- list(
  heatmap_cells = I(shown), heatmap_values = unname(value[proteins, shown]),
  heatmap_levels = I(levels(drawn$Identity)),
  heatmap_stopped = tryCatch({
    DoHeatmap(both, features = proteins, assay = "ADT", slot = "data", cells = colnames(both)[c(1, 30)])
    "" }, error = conditionMessage),
  perturb_stopped = tryCatch({ perturb(both); "" }, error = conditionMessage),
  prtb_cells = I(colnames(prtb)), prtb_features = I(rownames(prtb)),
  prtb = unname(as.matrix(GetAssayData(prtb, layer = "data"))))

# RunPCA and RunICA on the protein assay name their rows with the 80 cells that
# have it. subset keeps such a reduction over the cells it has, and drops it when
# it has none of them; FetchData gives NA to a cell the reduction lacks.
scaled <- ScaleData(both, assay = "ADT", features = proteins, verbose = FALSE)
pcs <- suppressWarnings(RunPCA(scaled, assay = "ADT", features = proteins, npcs = 3,
                               verbose = FALSE))
icas <- suppressWarnings(RunICA(scaled, assay = "ADT", features = proteins, nics = 3,
                                verbose = FALSE))
cut <- subset(pcs, cells = colnames(pcs)[c(1:10, 26:40)])
none <- suppressWarnings(subset(pcs, cells = colnames(pcs)[1:10]))
fetched <- suppressWarnings(FetchData(pcs, vars = c("PC_1", "nCount_RNA")))
out$reductions <- list(
  scaled = unname(as.matrix(LayerData(scaled[["ADT"]], layer = "scale.data"))),
  pca_cells = I(Cells(pcs[["pca"]])), pca_features = I(rownames(Loadings(pcs[["pca"]]))),
  pca_embeddings = unname(Embeddings(pcs[["pca"]])), pca_loadings = unname(Loadings(pcs[["pca"]])),
  pca_stdev = Stdev(pcs[["pca"]]),
  ica_cells = I(Cells(icas[["ica"]])),
  subset_pca_cells = I(Cells(cut[["pca"]])),
  subset_without_reductions = I(Reductions(none)),
  fetched_na = I(rownames(fetched)[is.na(fetched$PC_1)]))

# AggregateExpression, AverageExpression, DotPlot, VlnPlot, RidgePlot,
# AddModuleScore and FetchData on the protein assay take the cells it has, by
# name (#304): a group with none of them is left out, and a cell without it gets
# NA. VlnPlot, RidgePlot and AverageExpression(return.seurat = TRUE) stop on
# RNA's split layers, so they read a copy with RNA joined and normalised.
# CellCycleScoring stops on the NA scores, and FetchData stops when none of the
# cells asked for has the active assay.
joined <- both
joined[["RNA"]] <- JoinLayers(joined[["RNA"]])
joined <- NormalizeData(joined, verbose = FALSE)
summed <- AggregateExpression(both, assays = "ADT", verbose = FALSE)$ADT
two <- AggregateExpression(both, assays = c("RNA", "ADT"), verbose = FALSE)
active <- both
DefaultAssay(active) <- "ADT"
pseudo <- AggregateExpression(active, assays = c("RNA", "ADT"), return.seurat = TRUE,
                              verbose = FALSE)
averaged <- AverageExpression(both, assays = "ADT", verbose = FALSE)$ADT
averaged_counts <- AverageExpression(both, assays = "ADT", layer = "counts", verbose = FALSE)$ADT
average_object <- AverageExpression(joined, assays = c("RNA", "ADT"), return.seurat = TRUE,
                                    verbose = FALSE)
dots <- suppressWarnings(DotPlot(both, features = proteins, assay = "ADT"))$data
violin <- VlnPlot(joined, features = "P1", assay = "ADT")
ridge <- suppressMessages(ggplot2::ggplot_build(RidgePlot(joined, features = "P1", assay = "ADT")))
scored <- AddModuleScore(both, features = list(proteins[1:3]), assay = "ADT", nbin = 3,
                         ctrl = 2, name = "M")
fetched_one <- suppressWarnings(FetchData(active, vars = "P1"))
fetched_two <- FetchData(active, vars = c("P1", "nCount_RNA"))
out$readers <- list(
  aggregate_groups = I(colnames(summed)), aggregate = unname(as.matrix(summed)),
  aggregate_rna_groups = I(colnames(two$RNA)), aggregate_adt_groups = I(colnames(two$ADT)),
  pseudobulk_cells = I(colnames(pseudo)), pseudobulk_adt_cells = I(colnames(pseudo[["ADT"]])),
  pseudobulk_adt_data = unname(as.matrix(LayerData(pseudo, assay = "ADT", layer = "data"))),
  average_groups = I(colnames(averaged)), average = unname(as.matrix(averaged)),
  average_counts = unname(as.matrix(averaged_counts)),
  average_object_adt_cells = I(colnames(average_object[["ADT"]])),
  average_object_adt_data = unname(as.matrix(LayerData(average_object, assay = "ADT",
                                                        layer = "data"))),
  dot_groups = I(as.character(dots$id)), dot_features = I(as.character(dots$features.plot)),
  dot_avg = dots$avg.exp, dot_pct = dots$pct.exp, dot_scaled = dots$avg.exp.scaled,
  violin_cells = I(rownames(violin$data)), violin_groups = I(levels(droplevels(violin$data$ident))),
  ridge_groups = I(ridge$layout$panel_params[[1]]$y$get_labels()),
  module_na = I(colnames(scored)[is.na(scored$M1)]),
  cell_cycle_stopped = tryCatch({
    CellCycleScoring(both, s.features = proteins[1:3], g2m.features = proteins[4:6],
                     assay = "ADT", nbin = 3, ctrl = 2)
    "" }, error = conditionMessage),
  fetched_one_cells = I(rownames(fetched_one)), fetched_one = fetched_one$P1,
  fetched_two_na = I(rownames(fetched_two)[is.na(fetched_two$P1)]),
  fetched_none_stopped = tryCatch({
    suppressWarnings(FetchData(active, vars = "P1", cells = colnames(mk)[1:3]))
    "" }, error = conditionMessage))

write_json(out, file.path(here, "merge_r_reference.json"), digits = NA, auto_unbox = TRUE)
cat("wrote merge_r_reference.json\n")
