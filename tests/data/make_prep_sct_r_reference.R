# What PrepSCTFindMarkers makes of the counts and the models in
# tests/data/prep_sct_r_reference.json, for tests/test_prep_sct.py.
#
#   Rscript tests/data/make_prep_sct_r_reference.R
#
# The counts and the two models are read from the file and written back. They come from
# pbmc3k split in two, batch B thinned to about 35% of its counts, and SCTransform on
# each half (Seurat 5.5.1); 40 genes and 24 cells of it are kept, and each model's whole
# table of 700 cells, whose median UMI sets the depth. The cells without counts here get
# zeros: the correction works on one cell at a time, and reads the depth from the model.
suppressPackageStartupMessages({ library(Seurat); library(jsonlite) })
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
path <- file.path(here, "prep_sct_r_reference.json")
ref <- fromJSON(path)

model <- function(m) {
  umi <- data.frame(umi = m$umi, log_umi = m$log_umi, row.names = m$cell_index)
  genes <- data.frame(m$features, row.names = ref$genes, check.names = FALSE)
  new("SCTModel", feature.attributes = genes, cell.attributes = umi, clips = list(),
      umi.assay = "RNA", model = "y ~ log_umi", median_umi = median(m$umi),
      arguments = list(latent_var = "log_umi", bin_size = 500))
}
cells <- c(ref$model1$cell_index, ref$model2$cell_index)
counts <- matrix(0, length(ref$genes), length(cells), dimnames = list(ref$genes, cells))
counts[, ref$cells] <- ref$raw_counts
counts <- as(counts, "dgCMatrix")
obj <- suppressWarnings(CreateSeuratObject(counts))
obj[["SCT"]] <- CreateSCTAssayObject(counts = counts, SCTModel.list = list(model1 = model(ref$model1),
                                                                           model2 = model(ref$model2)))
obj <- PrepSCTFindMarkers(obj, verbose = FALSE)
corrected <- as.matrix(GetAssayData(obj, assay = "SCT", layer = "counts"))[ref$genes, ref$cells]

ref$expected_counts <- unname(corrected)
ref$min_median_umi <- unique(unlist(SCTResults(obj[["SCT"]], slot = "median_umi")))
writeLines(toJSON(c(list(versions = r_versions()), ref[setdiff(names(ref), "versions")]),
                  digits = 22, auto_unbox = TRUE), path)
cat("wrote", path, "\n")
