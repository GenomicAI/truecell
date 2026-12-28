#!/usr/bin/env Rscript
# R Seurat reference for the multi-sample SCTransform tutorial (sct_integration_vignette.md).
#
# Runs the route of ifnb_sct_integration_tutorial.py from the same raw counts: SCTransform with
# the counts split by sample, PCA, IntegrateLayers (CCA) with normalization.method = "SCT",
# clusters, PrepSCTFindMarkers and the markers.
#
# Nothing is handed over up to the clusters: each tool chooses its own variable genes and
# clusters. The marker step uses truecell's clusters (figures_sct_integration/clusters.csv) in
# both tools, so that a cell clustered differently is not counted as a difference in the test.
#
# Every neighbour search is exact ("rann"), as truecell's are; Seurat's default, annoy, is
# approximate.
#
#   Rscript tutorials/export_seuratdata.R ifnb              # one-time counts export
#   python  tutorials/ifnb_sct_integration_tutorial.py      # writes the clusters
#   Rscript tutorials/ifnb_sct_integration_verify.R
#
# Override the data folder with the IFNB_DATA environment variable.
# Needs: Seurat, ggplot2, RANN. presto makes the marker step faster and does not change it.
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
FIG  <- file.path(HERE, "figures_sct_integration")
DATA <- Sys.getenv("IFNB_DATA", path.expand("~/.truecell_data/ifnb"))
source(file.path(HERE, "r_versions.R"))
begin_r_outputs(FIG)

DIMS <- 1:30
RESOLUTION <- 0.5
if (!file.exists(file.path(DATA, "matrix.mtx.gz")))
  stop("ifnb counts not found at ", DATA,
       "\nRun `Rscript tutorials/export_seuratdata.R ifnb` first.")
if (!file.exists(file.path(FIG, "clusters.csv")))
  stop("clusters.csv not found in ", FIG,
       "\nRun `python tutorials/ifnb_sct_integration_tutorial.py` first (it writes it).")
write_full <- function(x, name) {                     # every digit, for the comparison
  num <- vapply(x, is.double, logical(1))
  x[num] <- lapply(x[num], function(v) sprintf("%.17g", v))
  write.csv(x, file.path(FIG, name), row.names = FALSE, quote = FALSE)
}
by_cell <- function(m) data.frame(cell = rownames(m), m, check.names = FALSE)

# ---- 1. Raw counts, one layer for each sample ---------------------------------
counts <- Read10X(DATA)
meta <- read.csv(file.path(DATA, "metadata.csv"), row.names = 1, check.names = FALSE)
obj <- CreateSeuratObject(counts, min.cells = 3,
                          meta.data = meta[colnames(counts), c("stim", "seurat_annotations")])
obj[["RNA"]] <- split(obj[["RNA"]], f = obj$stim)

# ---- 2. SCTransform by sample, PCA, integration, clusters ----------------------
cat("SCTransform ...\n")
obj <- SCTransform(obj, verbose = FALSE)
obj <- RunPCA(obj, npcs = 30, verbose = FALSE)
cat("IntegrateLayers (CCA) ...\n")
obj <- IntegrateLayers(obj, method = CCAIntegration, orig.reduction = "pca",
                       new.reduction = "cca", normalization.method = "SCT", dims = DIMS,
                       verbose = FALSE)
for (r in c("pca", "cca")) {
  obj <- FindNeighbors(obj, reduction = r, dims = DIMS, verbose = FALSE)
  obj <- FindClusters(obj, resolution = RESOLUTION, verbose = FALSE)
  obj[[paste0("R_", r)]] <- as.integer(as.character(obj$seurat_clusters))
}

# ---- 3. What the Python side compares itself with ------------------------------
writeLines(VariableFeatures(obj), file.path(FIG, "r_variable_genes.txt"))
write_full(by_cell(Embeddings(obj[["pca"]])), "r_pca.csv")
write_full(by_cell(Embeddings(obj[["cca"]])), "r_cca.csv")
scaled <- LayerData(obj[["SCT"]], "scale.data")
genes <- sort(rownames(scaled))[seq(1, nrow(scaled), by = 60)]
cells <- sort(colnames(scaled))[seq(1, ncol(scaled), by = 28)]
write_full(data.frame(gene = genes, scaled[genes, cells], check.names = FALSE), "r_residuals.csv")

# ---- 4. Markers, on truecell's clusters ----------------------------------------
handoff <- read.csv(file.path(FIG, "clusters.csv"), row.names = 1)
obj$cluster <- handoff[colnames(obj), "cluster"]
Idents(obj) <- "cluster"
cat("PrepSCTFindMarkers and markers ...\n")
obj <- PrepSCTFindMarkers(obj, verbose = FALSE)
corrected <- LayerData(obj[["SCT"]], "counts")
calls <- data.frame(cell = colnames(obj), cluster_used = obj$cluster, R_pca = obj$R_pca,
                    R_cca = obj$R_cca, corrected_total = Matrix::colSums(corrected))
write_full(calls, "r_calls.csv")
markers <- FindAllMarkers(obj, assay = "SCT", only.pos = TRUE, verbose = FALSE)
write_full(markers[c("cluster", "gene", "p_val", "avg_log2FC", "pct.1", "pct.2", "p_val_adj")],
           "r_markers.csv")

# The response to interferon inside the cluster of most CD14 monocytes
mono <- names(which.max(table(obj$cluster[obj$seurat_annotations == "CD14 Mono"])))
obj$response <- ifelse(obj$cluster == mono, obj$stim, "other")
Idents(obj) <- "response"
response <- FindMarkers(obj, assay = "SCT", ident.1 = "STIM", ident.2 = "CTRL", verbose = FALSE)
write_full(data.frame(gene = rownames(response), response, check.names = FALSE), "r_response.csv")

# ---- 5. Figures ----------------------------------------------------------------
try({
  obj <- RunUMAP(obj, dims = DIMS, reduction = "pca", reduction.name = "umap.pca", verbose = FALSE)
  obj <- RunUMAP(obj, dims = DIMS, reduction = "cca", reduction.name = "umap.cca", verbose = FALSE)
  draw <- function(name, reduction, by, title, label = FALSE) ggsave(
    file.path(FIG, name), width = 7, height = 5, dpi = 150,
    DimPlot(obj, reduction = reduction, group.by = by, label = label) + ggtitle(title))
  draw("r_01_before_by_sample.png", "umap.pca", "stim", "Before integration, by sample")
  draw("r_02_after_by_sample.png", "umap.cca", "stim", "After integration, by sample")
  draw("r_03_after_by_celltype.png", "umap.cca", "seurat_annotations",
       "After integration, by published cell type", TRUE)
})

write_r_versions(FIG, c("RANN", "irlba", "uwot", "presto"))
cat("\nDONE: wrote the r_* files to", FIG, "\n")
