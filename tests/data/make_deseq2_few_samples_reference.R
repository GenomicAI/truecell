# Writes a DESeq2 reference for designs with three or fewer residual degrees of
# freedom, where DESeq2 estimates the variance of its dispersion prior in another way.
#
#   Rscript make_deseq2_few_samples_reference.R <out.json>
#
# Each design is one synthetic negative-binomial count matrix, 60 of its 700 genes
# changed, whose dispersions scatter about their trend with a log variance of 1. The
# steps are those of Seurat's DESeq2DETest.
suppressPackageStartupMessages({ library(DESeq2); library(jsonlite) })
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
out_path <- commandArgs(trailingOnly = TRUE)[1]
if (is.na(out_path)) stop("usage: Rscript make_deseq2_few_samples_reference.R <out.json>")

one <- function(groups, seed) {
  set.seed(seed)
  n <- 700
  base <- exp(runif(n, log(10), log(3000)))
  disp <- (0.02 + 1 / base) * exp(rnorm(n))
  lfc <- c(rep(c(1.5, -1.5), 30), rep(0, n - 60))
  sf <- exp(rnorm(length(groups), 0, 0.2))
  x <- sapply(seq_along(groups), function(j)
    rnbinom(n, mu = base * sf[j] * 2^(lfc * (groups[j] == "A")), size = 1 / disp))
  dimnames(x) <- list(sprintf("gene-%03d", seq_len(n)), sprintf("s%d", seq_along(groups)))
  storage.mode(x) <- "integer"
  info <- data.frame(group = factor(groups, levels = c("B", "A")), row.names = colnames(x))
  dds <- DESeqDataSetFromMatrix(x, info, ~group)
  dds <- estimateSizeFactors(dds)
  dds <- estimateDispersions(dds, fitType = "local", quiet = TRUE)
  dds <- nbinomWaldTest(dds, quiet = TRUE)
  res <- results(dds, contrast = c("group", "A", "B"), alpha = 0.05)
  prior <- attr(dispersionFunction(dds), "dispPriorVar")
  cat(sprintf("%s: prior variance %.4f, %d genes at FDR 5 %%\n", paste(groups, collapse = ""),
              prior, sum(p.adjust(res$pvalue, "BH") < 0.05, na.rm = TRUE)))
  list(groups = I(groups), counts = unname(x), disp_prior_var = prior,
       dispersion = dispersions(dds), pvalue = res$pvalue)
}
ref <- list(versions = r_versions("DESeq2"),
            two_two = one(c("A", "A", "B", "B"), 22), two_three = one(c("A", "A", "B", "B", "B"), 23))
writeLines(toJSON(ref, auto_unbox = TRUE, digits = 12, na = "null"), out_path)
