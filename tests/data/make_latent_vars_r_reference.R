# What Seurat's FindMarkers(latent.vars = ) gives for each kind of covariate, in the four
# tests that take one, recorded for tests/test_latent_vars_vs_seurat.py (#382).
#
#   Rscript tests/data/make_latent_vars_r_reference.R
#
# Made-up counts of 20 genes in three groups of 25 cells; "a" and "b" are compared, "c" is
# only there to hold levels of its own. `batch` moves the counts, so a covariate that is
# coded wrongly moves the p-values. A run that Seurat stops has its message instead.

suppressPackageStartupMessages({
  library(Seurat)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "..", "..", "tutorials", "r_versions.R"))
invisible(Sys.setlocale("LC_COLLATE", "C"))    # how truecell sorts text
set.seed(1)

n <- 75
group <- rep(c("a", "b", "c"), each = n / 3)
batch <- sample(c("x", "y", "z"), n, TRUE)
effect <- c(x = 1, y = 1.8, z = 0.7)[batch]
counts <- matrix(rnbinom(20 * n, mu = rep(rexp(20, 0.3) + 0.5, n) * rep(effect, each = 20),
                         size = 2), 20,
                 dimnames = list(paste0("G", 1:20), paste0("c", 1:n)))
spell <- function(x, y, z) unname(c(x = x, y = y, z = z)[batch])
only_c <- ifelse(group == "c", "0", batch)      # a level that no tested cell has
number <- spell(1, 2, 3)
# Five labels on which statsmodels went wrong for all 20 genes when a covariate gives another.
tech <- as.integer(strsplit(paste0("1115331444535353532425355355324255524215411134144545511521",
                                   "33124412244521131"), "")[[1]])
meta <- list(
  number = number, logical = batch == "x", text = batch,
  digits = spell("2", "10", "1"),               # "1", "10", "2" as text
  capitals = spell("b", "B", "a"),              # "B" before "a" in the C locale
  tech = paste0("t", tech),
  respelled = paste0("s", 9 - tech),            # `tech` again, by other names
  dataset = paste0("d", tech, ifelse(tech < 3, seq_len(n) %% 2, 0)),    # gives `tech` too
  text_only_c = only_c, one_value = ifelse(group == "c", "p", "q"),
  same_as_group = group,
  donor = ifelse(group == "a", "d1", ifelse(batch == "x", "d2", "d3")),
  number_missing = replace(number, 3, NA), text_missing = replace(batch, 3, NA))
factors <- list(                                # the levels of each
  factor = c("z", "x", "y"), ordered = c("z", "x", "y"), unused_first = c("w", "x", "y", "z"),
  ordered_unused = c("w", "x", "y", "z"), only_c = c("0", "z", "x", "y"))

object <- NormalizeData(CreateSeuratObject(as(counts, "dgCMatrix")), verbose = FALSE)
Idents(object) <- group
for (name in names(meta)) object[[name]] <- meta[[name]]
for (name in names(factors)) {
  object[[name]] <- factor(if (name == "only_c") only_c else batch, levels = factors[[name]],
                           ordered = startsWith(name, "ordered"))
}
object$date <- as.Date("2024-01-01") + number
object$time <- as.POSIXct("2024-01-01", tz = "UTC") + 86400 * number
object$minutes <- as.POSIXct("2024-01-01", tz = "UTC") + 60 * number

covariates <- c(list("G5", c("text", "number"), c("factor", "G5"), c("tech", "respelled"),
                     c("tech", "dataset"), c("dataset", "tech"), c("number", "text_missing")),
                as.list(c(names(meta), names(factors), "date", "time", "minutes")))
runs <- list()
for (test in c("LR", "negbinom", "poisson", "MAST")) for (latent in covariates) {
  runs[[length(runs) + 1]] <- c(
    list(test = test, latent = I(latent)),
    tryCatch({
      r <- suppressWarnings(suppressMessages(FindMarkers(
        object, "a", "b", test.use = test, latent.vars = latent, min.pct = 0,
        logfc.threshold = 0, verbose = FALSE)))
      list(gene = rownames(r), p_val = r$p_val)
    }, error = function(e) list(error = conditionMessage(e))))
}

write_json(list(versions = r_versions("MAST"), genes = rownames(counts), group = group,
                counts = unname(counts), meta = meta, factors = factors, runs = runs),
           file.path(here, "latent_vars_r_reference.json"), digits = NA, auto_unbox = TRUE,
           na = "null")
for (r in runs) cat(sprintf("%-9s %-15s %s\n", r$test, paste(r$latent, collapse = "+"),
                            if (is.null(r$error)) signif(r$p_val[1], 5) else r$error))
