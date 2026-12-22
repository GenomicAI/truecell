"""MAST's hurdle model with its default priors: one likelihood-ratio test per gene.

MAST is GPL. This is written from the published methods, MAST's help pages and the
numbers MAST 1.38.0 returns, not from its source:

* Finak et al. (2015), *Genome Biology* 16:278: a logistic model of detection and a normal
  model of the detected values, fitted apart, whose likelihood-ratio statistics and degrees
  of freedom add up; and a gamma prior on each gene's precision, estimated from all genes.
* Smyth (2004), *Stat. Appl. Genet. Mol. Biol.* 3:3: the same prior read as ``d0`` more
  observations with variance ``s0**2``, towards which each gene's variance is shrunk.
* Gelman et al. (2008), *Ann. Appl. Stat.* 2:1360: weak priors around 0 for logistic
  coefficients, on inputs that are centred and scaled first.

What the papers and help pages leave open was read off MAST's output, on PBMC 3k and on
made-up genes, and is marked "from output" below.

The prior comes from the genes tested, so a gene's p-value depends on which others are
tested with it, as in Seurat. Three things still differ (sizes in docs/fidelity.md). MAST's optimiser stops a little
short of the maximum, which moves the prior by about 5e-6 of itself. If the genes' variances
are no more spread than chance makes them, ``d0`` has no finite maximum: MAST returns
the large number it stopped at, and this another. A gene whose detected values are all
equal is left out of the prior here; MAST leaves it out only when the variance it computes
is exactly 0, which depends on rounding; on SCT data that is a quarter of the genes.
"""
from __future__ import annotations

import numpy as np

#: Gelman et al. (2008): the prior scale of the intercept and of the other
#: coefficients. The paper's priors are Cauchy; MAST's coefficients are those of normal
#: priors with these standard deviations (from output, to 1e-6).
_INTERCEPT_SCALE = 10.0
_COEFFICIENT_SCALE = 2.5

#: The values worked on at once, genes times cells: 40 MB of doubles.
_CHUNK = 5_000_000


def _sum_of_squares(y: np.ndarray) -> float:
    """Around the mean. Equal values give 0, not the rounding of their computed mean."""
    return 0.0 if len(y) == 0 or np.ptp(y) == 0 else float(np.sum((y - y.mean()) ** 2))


def variance_prior(ss: np.ndarray, df: np.ndarray) -> tuple[float, float]:
    """The prior variance ``s0**2`` and its weight in observations, ``d0``.

    ``ss`` are the genes' sums of squares on ``df`` degrees of freedom. With a precision
    drawn from Gamma(shape ``d0/2``, rate ``d0 s0**2 / 2``) and ``ss`` times the precision
    chi-squared, integrating the precision out leaves a density of ``ss`` in ``d0`` and
    ``s0**2`` alone (Finak et al. 2015; Smyth 2004). Its product over the genes is
    maximised. A gene without spread has no finite precision and takes no part (``?ebayes``).
    ``(0, 0)`` when no gene is left.
    """
    from scipy.optimize import minimize
    from scipy.special import digamma, gammaln

    use = (df >= 1) & (ss > 0)
    ss, half = ss[use], df[use] / 2
    if len(ss) == 0:
        return 0.0, 0.0

    def loss(theta):
        shape = np.exp(theta[1]) / 2
        rate = shape * np.exp(theta[0])
        after = shape + half
        ratio = ss / 2 / rate
        value = np.sum(gammaln(shape) - gammaln(after) + after * np.log1p(ratio)
                       + half * np.log(rate))
        by_rate = np.sum(half - after * ratio / (1 + ratio))        # d / d log(rate)
        by_shape = shape * np.sum(digamma(shape) - digamma(after) + np.log1p(ratio))
        return value, np.array([by_rate, by_rate + by_shape])

    start = [np.log(np.median(ss / half / 2)), np.log(5.0)]
    best = minimize(loss, start, jac=True, method="L-BFGS-B",
                    bounds=[(None, None), (-10.0, 18.0)],
                    options={"ftol": 1e-15, "gtol": 1e-9 * len(ss), "maxiter": 1000})
    variance, weight = np.exp(best.x)
    return float(variance), float(weight)


def _scaled(column: np.ndarray) -> np.ndarray:
    """Centred, with a range of 1 for two values and an SD of 0.5 for more (Gelman 2008)."""
    spread = np.ptp(column) if len(np.unique(column)) == 2 else 2 * np.std(column, ddof=1)
    return (column - column.mean()) / spread


def _inputs(group: np.ndarray, latent: np.ndarray | None) -> np.ndarray:
    """The scaled inputs, the group first. One that adds nothing to those before is dropped."""
    covariates = np.empty((len(group), 0)) if latent is None else latent.reshape(len(group), -1)
    if not np.isfinite(covariates).all():
        raise ValueError("latent_vars has a missing or infinite value in a cell tested.")
    kept = [_scaled(group)]
    for column in covariates.T:
        if np.ptp(column) == 0:
            continue
        kept.append(_scaled(column))
        if np.linalg.matrix_rank(np.column_stack(kept), tol=1e-7 * np.sqrt(len(group))) < len(kept):
            kept.pop()
    return np.column_stack(kept)


def _deviance(detected: np.ndarray, cells: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Each gene's deviance from a logistic fit under the priors of Gelman et al. (2008).

    ``detected`` is genes by distinct rows of ``design``, how many of the ``cells`` with that
    row have the gene. The posterior mode is found by Newton's method; the deviance is of the
    data alone, without the prior (from output).
    """
    precision = np.full(design.shape[1], _COEFFICIENT_SCALE ** -2)
    precision[0] = _INTERCEPT_SCALE ** -2
    outer = (design[:, :, None] * design[:, None, :]).reshape(len(design), -1)
    share = (detected.sum(axis=1) + 0.5) / (cells.sum() + 1)
    coef = np.zeros((len(detected), design.shape[1]))
    coef[:, 0] = np.log(share / (1 - share))

    def minus_loglik(coef, rows):
        eta = coef @ design.T
        return eta, (np.logaddexp(0, eta) @ cells - np.sum(detected[rows] * eta, axis=1))

    todo = np.arange(len(detected))
    eta, fit = minus_loglik(coef, todo)
    for _ in range(100):
        prob = 1 / (1 + np.exp(-eta[todo]))
        slope = (detected[todo] - cells * prob) @ design - precision * coef[todo]
        curve = ((cells * prob * (1 - prob)) @ outer).reshape(len(todo), *2 * precision.shape)
        step = np.linalg.solve(curve + np.diag(precision), slope[:, :, None])[:, :, 0]
        before = fit[todo] + (coef[todo] ** 2 @ precision) / 2
        size = np.ones(len(todo))
        for _ in range(40):                                 # shorter while it overshoots
            new = coef[todo] + size[:, None] * step
            new_eta, new_fit = minus_loglik(new, todo)
            worse = new_fit + (new ** 2 @ precision) / 2 > before + 1e-9 * (1 + before)
            if not worse.any():
                break
            size[worse] /= 2
        coef[todo], eta[todo], fit[todo] = new, new_eta, new_fit
        todo = todo[np.abs(step).max(axis=1) > 1e-9]
        if len(todo) == 0:
            break
    return 2 * fit


def _detection_statistics(detect: np.ndarray, inputs: np.ndarray) -> np.ndarray:
    """The likelihood-ratio statistic of the group for detection, each model at its mode."""
    rows, which, cells = np.unique(inputs, axis=0, return_inverse=True, return_counts=True)
    design = np.column_stack([np.ones(len(rows)), rows])
    order = np.argsort(which.ravel(), kind="stable")
    starts = np.r_[0, np.cumsum(cells)[:-1]]
    counts = np.add.reduceat(detect[:, order], starts, axis=1, dtype=float)
    return (_deviance(counts, cells, np.delete(design, 1, axis=1))
            - _deviance(counts, cells, design))


def _residuals(y: np.ndarray, inputs: np.ndarray) -> tuple[float, int]:
    """Least squares of ``y`` on an intercept and ``inputs``: sum of squares and rank."""
    design = np.column_stack([np.ones(len(y)), inputs])
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=1e-7)
    return float(np.sum((y - design @ coef) ** 2)), int(rank)


def hurdle_pvalues(first: np.ndarray, second: np.ndarray,
                   latent: np.ndarray | None = None) -> np.ndarray:
    """MAST's hurdle p-value of the difference between two groups, for every gene (row).

    ``first`` and ``second`` are the groups' values, genes by cells; ``latent`` holds
    covariates, the first group's cells and then the second's by columns, that both models
    of both parts include. The statistics and the degrees of freedom of the two parts add up
    (Finak et al. 2015). Which part counts is from output:

    * detection, 1 degree of freedom: any gene in one cell or more;
    * the detected values, 1 degree of freedom: with at least 2 residual degrees of freedom,
      and where the group can be told from the intercept and the covariates.
    """
    from scipy.stats import chi2

    group = np.repeat([1.0, 0.0], [first.shape[1], second.shape[1]])
    inputs = _inputs(group, latent)
    genes = len(first)
    n = np.zeros(genes, dtype=int)
    statistic = np.zeros(genes)
    # Three sums of squares of the detected values: around their mean, which the prior
    # is fitted to (`model = "H0"`, from output), and without and with the group.
    around_mean, without, with_group = np.zeros(genes), np.zeros(genes), np.zeros(genes)
    values_count = np.zeros(genes, dtype=bool)

    # A few genes at a time: the groups together, and what is made of them, would need
    # several times the memory of the two matrices.
    chunk = max(1, _CHUNK // len(group))
    for start in range(0, genes, chunk):
        part = slice(start, start + chunk)
        expr = np.hstack([first[part], second[part]])
        detect = expr > 0
        n[part] = detect.sum(axis=1)
        statistic[part] = _detection_statistics(detect, inputs)
        for i in np.flatnonzero(n[part]) + start:
            cells = detect[i - start]
            y = np.asarray(expr[i - start, cells], dtype=float)
            around_mean[i] = _sum_of_squares(y)
            if n[i] < 4:                            # at most 1 residual degree of freedom
                continue
            if inputs.shape[1] == 1:                # the group alone: its two means
                one = group[cells] == 1
                without[i] = around_mean[i]
                with_group[i] = _sum_of_squares(y[one]) + _sum_of_squares(y[~one])
                values_count[i] = 0 < one.sum() < n[i]
            else:
                without[i], rank = _residuals(y, inputs[cells, 1:])
                with_group[i], full = _residuals(y, inputs[cells])
                values_count[i] = full > rank and n[i] - full >= 2
    statistic[n == 0] = 0

    variance, weight = variance_prior(around_mean, n - 1)
    pseudo = variance * weight
    if pseudo == 0:                                 # no gene has any spread
        values_count[:] = False
    # The shrunken variance is (sum of squares + d0 s0^2) / (n + d0) (Smyth 2004, with n for
    # the residual degrees of freedom: from output). The statistic is n times the log ratio
    # of the two models' (from output; the usual one when d0 = 0).
    v = values_count
    statistic[v] += n[v] * np.log((without[v] + pseudo) / (with_group[v] + pseudo))
    statistic = np.maximum(statistic, 0)
    # Chi-squared on 2 degrees of freedom has a closed tail, which reaches as far down as
    # R's; scipy's stops at 1e-308.
    p = np.where(v, np.exp(-statistic / 2), chi2.sf(statistic, 1))
    return np.where(n > 0, p, 1.0)
