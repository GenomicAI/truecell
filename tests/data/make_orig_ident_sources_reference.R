# orig.ident, the identities and the project from the other ways of making a
# Seurat object: a data frame as counts, the spatial loaders, and
# AverageExpression / AggregateExpression(return.seurat = TRUE), recorded for
# tests/test_orig_ident_sources.py (#268).
#
#   Rscript tests/data/make_orig_ident_sources_reference.R
#
# Seurat 6.0.1, SeuratObject 5.4.0, R 4.6.1. The loaders read the synthetic
# bundles in tests/data/loaders and tests/data/visium_h5; they need arrow and
# hdf5r. (Seurat has no reader for AnnData, so from_anndata is not here.)

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
stopifnot(requireNamespace("arrow", quietly = TRUE),
          requireNamespace("hdf5r", quietly = TRUE))

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
quiet <- function(expr) suppressWarnings(suppressMessages(expr))

describe <- function(o, columns = character(0)) {
  c(list(cells = I(colnames(o)), genes = I(rownames(o)),
         orig = I(as.character(o$orig.ident)), idents = I(as.character(Idents(o))),
         levels = I(levels(Idents(o))), project = Project(o)),
    lapply(as.list(o[[]][columns]), function(v) I(as.character(v))))
}

counts <- matrix(c(1, 0, 2,  3, 0, 1,  0, 2, 2,  1, 1, 0), 3, 4,
                 dimnames = list(c("g1", "g2", "g3"), c("S1_a", "S1_b", "S2_a", "S2_b")))
named <- as.data.frame(counts)
barcodes <- setNames(named, c("AAAC", "AAAG", "AAAT", "AACC"))
data_frames <- list(
  named = describe(quiet(CreateSeuratObject(named))),
  barcodes = describe(quiet(CreateSeuratObject(barcodes, project = "p"))),
  filtered = describe(quiet(CreateSeuratObject(named, min.cells = 3, min.features = 2))))

bundles <- file.path(here, "loaders")
xenium <- function(name) LoadXenium(file.path(bundles, name), fov = "fov",
                                    molecule.coordinates = FALSE)
loaders <- list(
  cosmx = describe(quiet(LoadNanostring(file.path(bundles, "cosmx"), fov = "fov"))),
  merscope = describe(quiet(LoadVizgen(file.path(bundles, "merscope"), fov = "fov"))),
  xenium_csv = describe(quiet(xenium("xenium_csv"))),
  xenium_parquet = describe(quiet(xenium("xenium_parquet"))),
  visium = describe(quiet(Load10X_Spatial(file.path(here, "visium_h5")))))

m <- matrix(as.numeric((seq_len(40) * 7) %% 11), 5, 8,
            dimnames = list(paste0("g", 1:5), paste0("c", 1:8)))
o <- quiet(CreateSeuratObject(as(m, "dgCMatrix"), project = "src"))
o$celltype <- rep(c("T", "B"), 4)
o$donor <- rep(c("d1", "d1", "d2", "d2"), 2)
Idents(o) <- factor(rep(c("x", "y"), each = 4))
normalized <- NormalizeData(o, verbose = FALSE)
groups <- list(c("celltype", "donor"), c("donor", "ident"), "celltype", "ident")
pseudobulk <- list()
for (g in groups) {
  for (f in c("AverageExpression", "AggregateExpression")) {
    r <- quiet(get(f)(normalized, group.by = g, return.seurat = TRUE, verbose = FALSE))
    pseudobulk[[length(pseudobulk) + 1]] <-
      c(list(fn = f, group_by = I(g)), describe(r, setdiff(g, "ident")))
  }
}
# With no `data` layer Seurat averages nothing, and both the genes' and the
# groups' names are lost: Cell_1, Cell_2, ... in the groups' place.
no_data <- describe(quiet(AverageExpression(o, group.by = c("celltype", "donor"),
                                            return.seurat = TRUE, verbose = FALSE)),
                    c("celltype", "donor"))

write_json(list(versions = r_versions(),
                data_frames = data_frames, loaders = loaders, pseudobulk = pseudobulk,
                average_without_data = no_data),
           file.path(here, "orig_ident_sources_r_reference.json"),
           auto_unbox = TRUE, digits = NA, pretty = TRUE)
cat("wrote orig_ident_sources_r_reference.json\n")
