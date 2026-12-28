#!/usr/bin/env Rscript
# R Seurat reference for the SCT-integrated reference tutorial (sct_reference_vignette.md).
#
# Runs the route of panc8_sct_reference_tutorial.py from the same raw counts: SCTransform on
# each of three technologies, PrepSCTIntegration, FindIntegrationAnchors, IntegrateData, PCA,
# then FindTransferAnchors and TransferData for the technology held out. Nothing is handed over
# from Python: each tool chooses its own genes.
#
# Every neighbour search is exact ("rann"), as truecell's are; Seurat's default, annoy, is
# approximate.
#
# It also records how Seurat computes the residuals of an SCTransform query: the least variance
# it lets a gene have (section 4).
#
#   Rscript tutorials/export_seuratdata.R panc8             # one-time counts export
#   Rscript tutorials/panc8_sct_reference_verify.R
#
# Override the data folder with the PANC8_DATA environment variable.
# Needs: Seurat, ggplot2, RANN.
suppressPackageStartupMessages({
  library(Seurat); library(ggplot2)
})
set.seed(42)
options(future.globals.maxSize = 8 * 1024^3)
nn_helper <- Seurat:::NNHelper
assignInNamespace("NNHelper", function(..., method) nn_helper(..., method = "rann"), "Seurat")

.args <- commandArgs(trailingOnly = FALSE)
.script <- sub("^--file=", "", .args[grep("^--file=", .args)])
HERE <- if (length(.script)) dirname(normalizePath(.script)) else getwd()
FIG  <- file.path(HERE, "figures_sct_reference")
DATA <- Sys.getenv("PANC8_DATA", path.expand("~/.truecell_data/panc8"))
dir.create(FIG, recursive = TRUE, showWarnings = FALSE)
source(file.path(HERE, "r_versions.R"))
begin_r_outputs(FIG)

REFERENCE_TECHS <- c("celseq", "celseq2", "fluidigmc1")
QUERY_TECH <- "smartseq2"
DIMS <- 1:30
if (!file.exists(file.path(DATA, "matrix.mtx.gz")))
  stop("panc8 counts not found at ", DATA,
       "\nRun `Rscript tutorials/export_seuratdata.R panc8` first.")
write_full <- function(x, name) {                     # every digit, for the comparison
  num <- vapply(x, is.double, logical(1))
  x[num] <- lapply(x[num], function(v) sprintf("%.17g", v))
  write.csv(x, file.path(FIG, name), row.names = FALSE, quote = FALSE)
}
by_cell <- function(m) data.frame(cell = rownames(m), m, check.names = FALSE)

# ---- 1. Raw counts, one object for each technology -----------------------------
counts <- Read10X(DATA)
meta <- read.csv(file.path(DATA, "metadata.csv"), row.names = 1, check.names = FALSE)
full <- CreateSeuratObject(counts, min.cells = 3,
                           meta.data = meta[colnames(counts), c("tech", "celltype")])
one <- function(t) subset(full, cells = colnames(full)[full$tech == t])

# ---- 2. The reference ----------------------------------------------------------
cat("SCTransform ...\n")
objects <- lapply(REFERENCE_TECHS, function(t) SCTransform(one(t), verbose = FALSE))
genes <- SelectIntegrationFeatures(objects, nfeatures = 3000, verbose = FALSE)
objects <- PrepSCTIntegration(objects, anchor.features = genes, verbose = FALSE)
cat("Integration ...\n")
anchors <- FindIntegrationAnchors(objects, anchor.features = genes, dims = DIMS,
                                  normalization.method = "SCT", verbose = FALSE)
reference <- IntegrateData(anchors, normalization.method = "SCT", dims = DIMS, verbose = FALSE)
reference <- RunPCA(reference, npcs = 30, verbose = FALSE)

# ---- 3. Mapping the technology held out ----------------------------------------
cat("Mapping ...\n")
query <- one(QUERY_TECH)
mapping <- FindTransferAnchors(reference, query, normalization.method = "SCT",
                               reference.reduction = "pca", dims = DIMS, nn.method = "rann",
                               verbose = FALSE)
predictions <- TransferData(mapping, refdata = reference$celltype, dims = DIMS, verbose = FALSE)

writeLines(genes, file.path(FIG, "r_genes.txt"))
write_full(by_cell(Embeddings(reference[["pca"]])), "r_reference_pca.csv")
projected <- Embeddings(slot(mapping, "object.list")[[1]][["pcaproject"]])
projected <- projected[grep("_query$", rownames(projected)), ]
rownames(projected) <- sub("_query$", "", rownames(projected))
write_full(by_cell(projected), "r_query_pca.csv")
write_full(data.frame(cell = rownames(predictions), predicted = predictions$predicted.id,
                      score = predictions$prediction.score.max), "r_calls.csv")
table_of <- function(set) as.data.frame(slot(set, "anchors"))
pairs <- table_of(anchors)

# ---- 4. The least variance of a gene in the query's residuals ------------------
# SCTransform divides by a gene's expected standard deviation, and keeps the variance above a
# floor. For the data it fits, vst.flavor = "v2" takes (median non-zero count / 5)^2, stored as
# min_variance. For a query, Seurat takes the median as 1 whatever it is, so the floor is 0.04.
model <- slot(reference[["integrated"]], "SCTModel.list")[[1]]
residuals_with <- function(floor) {
  m <- model
  slot(m, "arguments")$min_variance_original <- floor
  Seurat:::FetchResiduals_reference(
    object = LayerData(query, "counts"), reference.SCT.model = m,
    features = rownames(Loadings(reference[["pca"]])), nCount_UMI = query$nCount_RNA)
}
seurats <- residuals_with(slot(model, "arguments")$min_variance_original)
stopifnot(identical(seurats, residuals_with(0.04)))
write_full(data.frame(
  number = c("integration_anchors", "transfer_anchors", "model_floor", "query_floor",
             "residuals_changed_by_the_model_floor"),
  value = c(nrow(pairs) / 2, nrow(table_of(mapping)), slot(model, "arguments")$min_variance,
            0.04, mean(abs(seurats - residuals_with(slot(model, "arguments")$min_variance)) > 1e-6))
), "r_numbers.csv")
truth <- query$celltype
cat(sprintf("  %d integration anchors, %d transfer anchors, accuracy %.4f\n", nrow(pairs) / 2,
            nrow(table_of(mapping)), mean(predictions$predicted.id == truth)))

# ---- 5. Figures ----------------------------------------------------------------
try({
  reference <- RunUMAP(reference, dims = DIMS, return.model = TRUE, verbose = FALSE)
  query$predicted <- predictions[colnames(query), "predicted.id"]
  query <- MapQuery(mapping, query = query, reference = reference, refdata = NULL,
                    reference.reduction = "pca", reduction.model = "umap", verbose = FALSE)
  draw <- function(o, name, reduction, by, title, label = TRUE) ggsave(
    file.path(FIG, name), width = 7, height = 5, dpi = 150,
    DimPlot(o, reduction = reduction, group.by = by, label = label) + ggtitle(title))
  draw(reference, "r_01_reference_by_tech.png", "umap", "tech", "Reference, by technology", FALSE)
  draw(reference, "r_02_reference_by_celltype.png", "umap", "celltype", "Reference, by cell type")
  draw(query, "r_03_query_by_prediction.png", "ref.umap", "predicted", "Query, by predicted type")
})

write_r_versions(FIG, c("RANN", "irlba", "uwot"))
cat("\nDONE: wrote the r_* files to", FIG, "\n")
