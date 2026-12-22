#!/usr/bin/env Rscript
# Seurat's two bundled cell-cycle gene lists, for tests/test_cc_genes.py (#202).
#
#   Rscript tests/data/make_seurat_cc_genes.R tests/data/seurat_cc_genes.json
#
# `cc.genes` is the Tirosh et al. (2016) list as Seurat first shipped it;
# `cc.genes.updated.2019` renames three symbols HGNC has since changed and puts
# three other genes in place of MCM2, RPA2 and BRIP1. Both are data
# in the installed Seurat package, so this reads nothing from the network.
suppressPackageStartupMessages({library(Seurat); library(jsonlite)})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
out <- commandArgs(trailingOnly = TRUE)[1]
lists <- list(
  versions = r_versions(),
  cc.genes = Seurat::cc.genes,
  cc.genes.updated.2019 = Seurat::cc.genes.updated.2019
)
writeLines(toJSON(lists, auto_unbox = TRUE, pretty = TRUE), out)
