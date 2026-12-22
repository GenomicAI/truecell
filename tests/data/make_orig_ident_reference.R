# Seurat reference for tests/test_orig_ident_from_names.py (#187, #253):
# orig.ident and the identities CreateSeuratObject takes from the cell names.
# Run from tests/data:  Rscript make_orig_ident_reference.R
# Seurat 6.0.1, SeuratObject 5.4.0, R 4.6.1.
suppressPackageStartupMessages({library(Seurat); library(jsonlite)})
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
# factor() sorts levels by the collation locale; a UTF-8 session puts "a" before
# "A". truecell sorts by code point, which is R's C locale.
invisible(Sys.setlocale("LC_COLLATE", "C"))
mk <- function(names, ...) {
  m <- matrix(1, 3, length(names), dimnames = list(paste0("g", 1:3), names))
  w <- character(0)
  o <- withCallingHandlers(suppressMessages(CreateSeuratObject(m, ...)),
         warning = function(x) { w <<- c(w, conditionMessage(x)); invokeRestart("muffleWarning") })
  list(orig = as.character(o$orig.ident), levels = levels(o$orig.ident),
       idents = as.character(Idents(o)), id_levels = levels(Idents(o)),
       warned = any(grepl("NA values for initial cell identities", w)))
}
cases <- list(
  none = list(names = c("AAAC", "AAAG", "AAAT", "AACC")),
  one = list(names = c("S1_AAAC", "S1_AAAG", "S2_AAAC", "S2_AAAG")),
  two = list(names = c("S1_x_AAAC", "S1_y_AAAG", "S2_x_AAAC", "S2_y_AAAG")),
  field2 = list(names = c("S1_x_AAAC", "S1_y_AAAG", "S2_x_AAAC", "S2_y_AAAG"), names.field = 2),
  field12 = list(names = c("S1_x_AAAC", "S1_y_AAAG", "S2_x_AAAC", "S2_x_AAAG"), names.field = "1,2"),
  field13_na = list(names = c("S1_x", "S1_y", "S1_y_AAAG", "S2_x", "S2_z"), names.field = "1,3"),
  field3_missing = list(names = c("S1_x_AAAC", "S1_y_AAAG", "S2_AAAC", "S2_x_AAAG"), names.field = 3),
  trailing = list(names = c("S1_", "S1_a", "S2_", "S2_b"), names.field = 2),
  leading = list(names = c("_a", "_b", "S2_a", "S2_b")),
  dash = list(names = c("S1-AAAC-1", "S1-AAAG-1", "S2-AAAC-1", "S2-AAAG-1"), names.delim = "-"),
  dot_regex = list(names = c("S1.AAAC", "S1.AAAG", "S2.AAAC", "S2.AAAG"), names.delim = "."),
  dot_escaped = list(names = c("S1.AAAC", "S1.AAAG", "S2.AAAC", "S2.AAAG"), names.delim = "\\."),
  case_order = list(names = c("b_1", "B_2", "a_3", "A_4", "b_5", "a_6")),
  numeric_levels = list(names = c("10_a", "9_b", "10_c", "9_d", "2_e", "2_f")),
  project = list(names = c("S1_AAAC", "S1_AAAG", "S2_AAAC", "S2_AAAG"), project = "pbmc"),
  fixture = list(names = paste0("cell_", 0:19), project = "TestProject"),
  many = list(names = c(paste0("S", 1:101, "_a"), paste0("S", 1:101, "_b"))),
  hundred = list(names = c(paste0("S", 1:100, "_a"), paste0("S", 1:100, "_b"))))
out <- lapply(cases, function(cs) c(list(args = cs), do.call(mk, cs)))
out$versions <- lapply(r_versions(), unbox)
write_json(out, "orig_ident_r_reference.json", auto_unbox = FALSE, digits = NA, pretty = FALSE)
