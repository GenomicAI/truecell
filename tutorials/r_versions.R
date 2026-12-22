# The versions a reference was made with, for every R script that writes one.
#
# tests/data/make_*.R put r_versions() into their JSON as `versions`. The tutorials'
# *_verify.R write files truecell's side compares itself with, most of them CSV, so
# they put the versions beside them, in r_versions.json:
#
#   begin_r_outputs(FIG)                # first: drops the record of the last run
#   ...                                 # write the r_* files
#   write_r_versions(FIG, "ica")        # last: versions, and the md5 of each file
#
# tutorials/r_versions.py reads that record and stops --report when a file is not in
# it, was changed after it, or came from a Seurat the tutorials were not checked on. A
# run that stops half-way leaves no record, so its files are not mistaken for a full set.

# The versions of R, Seurat, SeuratObject, sctransform and the other `packages` a
# reference depends on, spelled as in renv.lock ("1.5-9.12").
r_versions <- function(packages = character()) {
  packages <- unique(c("Seurat", "SeuratObject", "sctransform", packages))
  # An optional package Seurat does without (presto, Rfast2) changes the code it runs,
  # so its absence is written down too.
  version <- function(p) {
    v <- suppressWarnings(utils::packageDescription(p, fields = "Version"))
    if (is.na(v)) "not installed" else v
  }
  c(list(R = paste(R.version$major, R.version$minor, sep = ".")),
    sapply(packages, version, simplify = FALSE))
}

.r_outputs <- new.env()

begin_r_outputs <- function(dir) {
  unlink(file.path(dir, "r_versions.json"))
  .r_outputs$started <- Sys.time()
}

write_r_versions <- function(dir, packages = character()) {
  files <- setdiff(list.files(dir, pattern = "^r_.*\\.(csv|json|txt)$"), "r_versions.json")
  # only what this run wrote: an older file is some other run's
  files <- files[file.mtime(file.path(dir, files)) >= .r_outputs$started]
  md5 <- as.list(unname(tools::md5sum(file.path(dir, files))))
  record <- list(versions = r_versions(packages), files = stats::setNames(md5, files))
  writeLines(jsonlite::toJSON(record, auto_unbox = TRUE, pretty = TRUE),
             file.path(dir, "r_versions.json"))
  cat("Wrote r_versions.json: Seurat", record$versions$Seurat, "and", length(files), "files\n")
}
