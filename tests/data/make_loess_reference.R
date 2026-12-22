# Writes the loess reference: stats::loess(y ~ x, degree = 2) fitted values on
# small 1-D inputs, for truecell's port of R's interpolating loess surface
# (truecell.preprocessing._loess_interpolate, which vst's variance.expected uses).
#
#   Rscript make_loess_reference.R <out.json>
#
# Each case is generated here, in R, and stored with its inputs, so Python reads
# exactly the numbers R fitted. Every double is written as a C99 hex float
# (sprintf("%a")): neither R nor Python round-trips a decimal double by default.
#
# The cases are chosen for the kd-tree, which is where a port can go wrong
# without the fit looking wrong:
#   ties          rounded x, so most cells are cut inside a tied run
#   ties_nudged   the same x with each value moved by 1e-15: no tie survives, the
#                 cuts move, and R's own fit moves by ~3e-3. A port that matches
#                 R must move with it
#   tied_median   60 % of x is one value, so the median cut has to search both
#                 directions for a gap, and some cells cannot be cut at all
#   log_counts    log10(count / 2700), the shape vst actually fits
#   small         n = 123: fc = floor(n * span * cell) = 7
#   span_075      loess's own default span
#   memory_cap    cell = 0.02 makes fc = 1, so the tree stops at R's
#                 ncmax = nvmax = max(200, n) limit rather than at fc
#   memory_cap_small  the same with n = 150, where the limit is the 200
#   span_12       span > 1: the neighbourhood radius is stretched by the span
#   narrow_x      x spread over 1e-3 around 1000: the columns of the local
#                 design differ in scale by ~1e6, which R equilibrates away
#   rank_deficient  two tied runs of 100 at x = 0 and 1, so the neighbourhood
#                 of the lowest vertices holds only those two values: a
#                 quadratic is not identified, R drops the singular value
#                 below 100 * eps * sigma_1 ("pseudoinverse used") and takes
#                 the minimum-norm solution in equilibrated coordinates
suppressPackageStartupMessages(library(jsonlite))
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))),
                 "..", "..", "tutorials", "r_versions.R"))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript make_loess_reference.R <out.json>")

hex <- function(v) sprintf("%a", v)
fit_case <- function(name, x, y, span = 0.3, cell = 0.2) {
  fit <- suppressWarnings(loess(y ~ x, span = span, degree = 2L,
                                control = loess.control(cell = cell)))
  list(name = name, span = span, cell = cell, x = hex(x), y = hex(y),
       fitted = hex(fit$fitted), nv = unname(fit$kd$parameter[["nv"]]))
}

set.seed(20261219)
x <- round(rnorm(400), 2)
y <- 0.7 * x + sin(3 * x) + rnorm(400, 0, 0.15)
nudged <- x * (1 + sample(c(-1, 1), 400, replace = TRUE) * 1e-15)

x_med <- c(rep(0.25, 240), round(runif(160, -2, 2), 3))
y_med <- x_med^2 + rnorm(400, 0, 0.1)

counts <- rpois(2000, rexp(2000, 0.02)) + 1
x_log <- log10(counts / 2700)
y_log <- x_log + 0.3 * x_log^2 + rnorm(2000, 0, 0.2)

x_small <- round(rnorm(123), 1)
y_small <- cos(x_small) + rnorm(123, 0, 0.1)

x_cap <- round(rnorm(300), 2)
y_cap <- x_cap^3 / 3 + rnorm(300, 0, 0.1)

x_cs <- round(rnorm(150), 3)
y_cs <- tanh(x_cs) + rnorm(150, 0, 0.1)

x_narrow <- 1000 + round(rnorm(400, 0, 1e-3), 7)
y_narrow <- 1e3 * (x_narrow - 1000) + rnorm(400, 0, 0.1)

x_sing <- c(rep(0, 100), rep(1, 100), round(runif(200, 2, 4), 3))
y_sing <- sqrt(x_sing) + rnorm(400, 0, 0.1)

cases <- list(
  fit_case("ties", x, y),
  fit_case("ties_nudged", nudged, y),
  fit_case("tied_median", x_med, y_med),
  fit_case("log_counts", x_log, y_log),
  fit_case("small", x_small, y_small),
  fit_case("span_075", x, y, span = 0.75),
  fit_case("memory_cap", x_cap, y_cap, cell = 0.02),
  fit_case("memory_cap_small", x_cs, y_cs, cell = 0.02),
  fit_case("span_12", x, y, span = 1.2),
  fit_case("narrow_x", x_narrow, y_narrow),
  fit_case("rank_deficient", x_sing, y_sing)
)
out <- list(versions = r_versions(), cases = cases)
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA, pretty = FALSE), args[1])
