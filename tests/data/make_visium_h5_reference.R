# Writes the Load10X_Spatial reference (#215): what Seurat reads from the tiny
# Visium bundle in visium_h5/ (made by make_visium_h5_bundle.py), whose matrix
# is there both as filtered_feature_bc_matrix.h5, the file Load10X_Spatial reads
# by default, and as the filtered_feature_bc_matrix/ folder.
#
#   Rscript make_visium_h5_reference.R <out.json>
#
# Stores the counts, features, spots and spot coordinates of
# Load10X_Spatial(bundle), of Load10X_Spatial(bundle, filter.matrix = FALSE),
# and of both read from raw_feature_bc_matrix.h5, which has the 6 spots outside
# the tissue too, and whether Read10X on the folder gives the same matrix as
# Read10X_h5.
suppressPackageStartupMessages({ library(Seurat); library(jsonlite) })
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript make_visium_h5_reference.R <out.json>")
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
bundle <- file.path(here, "visium_h5")

read <- function(...) {
  obj <- Load10X_Spatial(bundle, ...)
  counts <- as.matrix(LayerData(obj, assay = "Spatial", layer = "counts"))
  xy <- GetTissueCoordinates(obj[["slice1"]], scale = NULL)
  list(features = rownames(counts), cells = colnames(counts), counts = unname(counts),
       coord_cells = rownames(xy), x = xy$x, y = xy$y)
}
h5 <- Read10X_h5(file.path(bundle, "filtered_feature_bc_matrix.h5"))
folder <- Read10X(file.path(bundle, "filtered_feature_bc_matrix"))
out <- list(
  versions = r_versions("hdf5r"),
  default = read(),
  unfiltered = read(filter.matrix = FALSE),
  raw_default = read(filename = "raw_feature_bc_matrix.h5"),
  raw_unfiltered = read(filename = "raw_feature_bc_matrix.h5", filter.matrix = FALSE),
  folder_equals_h5 = identical(dimnames(h5), dimnames(folder)) && all(h5 == folder)
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = 22), args[1])
cat(sprintf("wrote %s: Seurat %s\n", args[1], out$versions$Seurat))
