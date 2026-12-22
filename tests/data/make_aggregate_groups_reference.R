# Writes the AggregateExpression / AverageExpression grouping reference (#212):
# which groups Seurat forms, what it names them, which assays it reads and what
# it says, on a small object with two assays.
#
#   Rscript make_aggregate_groups_reference.R <out.json>
#
# 8 genes (RNA) and 3 proteins (ADT) over 12 cells. The metadata has a donor
# column with one missing value and values that start with a number or hold an
# "_", a number column, a factor with an unused level, a column with one value,
# a column of names that start with "-", ".5" or ".a" (Seurat's "g" rule),
# and identities whose levels are not in alphabetical order. Each call stores
# the column names and values of every assay returned, and every message and
# warning, in order. Text levels are sorted in the C locale, as Python sorts
# them; the messages Seurat gives once every 8 hours are always shown.
suppressPackageStartupMessages({ library(Seurat); library(jsonlite) })
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript make_aggregate_groups_reference.R <out.json>")
invisible(Sys.setlocale("LC_COLLATE", "C"))
options(rlib_message_verbosity = "verbose")

set.seed(212)
cells <- sprintf("c%02d", 1:12)
rna <- matrix(rpois(8 * 12, 4), 8, dimnames = list(sprintf("g%d", 1:8), cells))
adt <- matrix(rpois(3 * 12, 9), 3, dimnames = list(sprintf("p%d", 1:3), cells))
obj <- CreateSeuratObject(counts = as(rna, "dgCMatrix"))
obj[["ADT"]] <- CreateAssay5Object(counts = as(adt, "dgCMatrix"))
obj <- NormalizeData(obj, verbose = FALSE)
obj <- NormalizeData(obj, assay = "ADT", verbose = FALSE)
donor <- rep(c("1", "2", "d_3"), 4)
donor[1] <- NA
obj$donor <- donor
obj$type <- rep(c("B", "A"), each = 6)
obj$num <- rep(c(10, 2, 1, 2), 3)
obj$fac <- factor(rep(c("x", "z", "y"), each = 4), levels = c("z", "y", "x", "w"))
obj$one <- "same"
obj$odd <- rep(c("-1", ".5", ".a", "x"), 3)
idents <- rep(c("t2", "t1", "t3"), 4)
Idents(obj) <- factor(idents, levels = c("t3", "t1", "t2"))

run <- function(f, ...) {
  said <- character(0)
  out <- withCallingHandlers(f(obj, ...),
    message = function(m) {
      said <<- c(said, sub("\n.*", "", trimws(conditionMessage(m))))
      invokeRestart("muffleMessage")
    },
    warning = function(w) {
      said <<- c(said, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  list(said = said,
       assays = lapply(out, function(m) {
         m <- as.matrix(m)
         list(features = rownames(m), groups = colnames(m), values = unname(m))
       }))
}

out <- list(
  versions = r_versions(),
  cells = cells, rna = unname(rna), adt = unname(adt),
  donor = donor, type = obj$type, num = obj$num, odd = obj$odd,
  fac = as.character(obj$fac), fac_levels = levels(obj$fac),
  idents = idents, ident_levels = levels(Idents(obj)),
  cases = list(
    default = run(AggregateExpression),
    donor = run(AggregateExpression, group.by = "donor"),
    type_donor = run(AggregateExpression, group.by = c("type", "donor")),
    ident_one = run(AggregateExpression, group.by = c("ident", "one")),
    num = run(AggregateExpression, group.by = "num"),
    fac = run(AggregateExpression, group.by = "fac"),
    assays_missing = run(AggregateExpression, assays = c("ADT", "nope")),
    features = run(AggregateExpression, features = c("g3", "g1", "p2", "nope")),
    only_one = run(AggregateExpression, group.by = "one"),
    odd = run(AggregateExpression, group.by = "odd"),
    average_donor = run(AverageExpression, group.by = "donor")
  )
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = 22, na = "null"), args[1])
cat(sprintf("wrote %s: Seurat %s\n", args[1], out$versions$Seurat))
