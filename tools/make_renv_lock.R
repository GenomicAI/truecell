#!/usr/bin/env Rscript
# Write renv.lock: the R packages every R reference in this repository was made with.
#
#   Rscript tools/make_renv_lock.R        # from the repository root
#
# It reads the versions out of the installed packages, so run it in the R library the
# references are regenerated in, whenever that library changes, together with the
# references: tests/test_reference_versions.py compares the two. renv itself is not
# needed. The file has renv's lock file format, so `renv::restore()` should rebuild the
# library from it; that has not been tried.
library(jsonlite)

# What tests/data/make_*.R, tutorials/*.R and tools/*.R load, and the optional packages
# that change what Seurat computes when they are installed (presto, Rfast2).
ROOTS <- c("Seurat", "SeuratObject", "sctransform",
           "BPCells", "DESeq2", "FNN", "MASS", "MAST", "Matrix", "RANN", "RcppAnnoy", "Rfast2",
           "Rtsne", "SeuratData", "arrow", "data.table", "digest", "ggplot2", "harmony", "hdf5r",
           "ica", "irlba", "jsonlite", "locfit", "metap", "mixtools", "patchwork", "presto", "scales",
           "sp", "spatstat.explore", "uwot")

fields <- c("Repository", "RemoteType", "RemoteHost", "RemoteUsername", "RemoteRepo",
            "RemoteRef", "RemoteSha", "RemoteSubdir")
installed <- installed.packages(fields = fields)
installed <- installed[!duplicated(rownames(installed)), ]   # the first library on the path wins
absent <- setdiff(ROOTS, rownames(installed))
if (length(absent)) stop("not installed: ", paste(absent, collapse = ", "))

needed <- union(ROOTS, unlist(tools::package_dependencies(
  ROOTS, db = installed, which = c("Depends", "Imports", "LinkingTo"), recursive = TRUE)))
base <- rownames(installed)[installed[, "Priority"] %in% "base"]
needed <- sort(setdiff(needed, c("R", base)), method = "radix")

entry <- function(p) {
  d <- installed[p, ]
  out <- list(Package = p, Version = d[["Version"]])
  if (d[["RemoteType"]] %in% "github")
    return(c(out, Source = "GitHub", as.list(d[intersect(fields[-1], names(d)[!is.na(d)])])))
  # r-universe serves the Bioconductor release's own packages, built elsewhere
  if (grepl("bioc", d[["Repository"]], ignore.case = TRUE))
    return(c(out, Source = "Bioconductor"))
  if (!d[["Repository"]] %in% "CRAN") stop(p, ": installed from an unknown place")
  c(out, Source = "Repository", Repository = "CRAN")
}

release <- sub(".* ", "", grep("^Bioconductor [0-9.]+$", installed[, "Repository"], value = TRUE)[1])
lock <- list(
  R = list(Version = paste(R.version$major, R.version$minor, sep = "."),
           Repositories = list(list(Name = "CRAN", URL = "https://cloud.r-project.org"))),
  Bioconductor = list(Version = release),
  Packages = sapply(needed, entry, simplify = FALSE))
writeLines(toJSON(lock, auto_unbox = TRUE, pretty = TRUE), "renv.lock")
cat("Wrote renv.lock:", length(needed), "packages, Seurat", lock$Packages$Seurat$Version, "\n")
