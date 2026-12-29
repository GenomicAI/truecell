"""Differential expression / marker gene detection.

Mirrors Seurat's FindMarkers() and FindAllMarkers().
"""
from __future__ import annotations

import copy
import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import mannwhitneyu

from ._r_random import RRandom
from ._utils import (
    group_order,
    ident_labels,
    ident_name,
    ident_names,
    name_list,
    named_values,
    unknown_idents_message,
)
from .lazy import is_lazy

# Seurat's `pseudocount.use`, added to each group's *summed* un-logged expression
# before dividing by the group size. See the fold-change block in `find_markers`.
PSEUDOCOUNT = 1.0


def _row_pct_positive(m) -> np.ndarray:
    """Fraction of columns in which each row is positive."""
    if sp.issparse(m):
        return np.asarray((m > 0).sum(axis=1)).ravel() / m.shape[1]
    return (m > 0).mean(axis=1)


def expm1_keeping_sparsity(m):
    """``expm1(m)``, without densifying a sparse ``m``.

    ``expm1(0) == 0``, so the transform leaves the sparsity pattern untouched
    and applies to the stored values alone. That is what lets the fold-change
    pre-filter run on the sparse matrix instead of a dense copy of it.

    Shared with :func:`truecell.aggregate.average_expression`, which un-does the
    same log1p normalization before averaging. The two must agree — Seurat's
    fold change and its ``AverageExpression`` are the same back-transform — and a
    second copy of these three lines is exactly the kind of divergence nothing
    downstream could detect.
    """
    if sp.issparse(m):
        transformed = m.copy()
        transformed.data = np.expm1(transformed.data, dtype=float)
        return transformed
    return np.expm1(m, dtype=float)


def _row_expm1_sum(m) -> np.ndarray:
    """Row sums of ``expm1(m)``, without densifying a sparse ``m``."""
    return _row_sum(expm1_keeping_sparsity(m))


def _row_sum(m) -> np.ndarray:
    """Row sums in double precision, without densifying a sparse ``m``.

    ``m.sum(axis=1)`` adds up a float32 layer in float32, which loses whole counts
    once a gene's sum passes 2^24 (16.8 million).
    """
    if sp.issparse(m):
        return np.asarray(m @ np.ones(m.shape[1])).ravel()
    return np.asarray(m).sum(axis=1, dtype=float)


# Seurat's DEmethods_counts(): these tests run on the counts layer, whatever
# layer is asked for.
_COUNT_TESTS = ("negbinom", "poisson", "deseq2")


def _is_scale_layer(layer: str | None) -> bool:
    return layer in ("scale.data", "scale_data")


def _normalization_method(seurat, assay_name: str) -> str | None:
    """The normalisation recorded for ``assay_name``: FindMarkers' ``norm.method``.

    Seurat reads it from the ``NormalizeData.<assay>`` command, the latest run
    of it. (It also falls back to a ``FindIntegrationAnchors`` or
    ``FindTransferAnchors`` command's method, which truecell does not record.)
    """
    key = f"NormalizeData.{assay_name}"
    for command in reversed(getattr(seurat, "commands", None) or []):
        if getattr(command, "key", None) == key:
            return (getattr(command, "params", None) or {}).get("normalization_method")
    return None


def _fold_change_mean(fc_layer: str, norm_method: str | None) -> str:
    """Which mean ``FoldChange.Assay`` takes of each group, as its rule picks it.

    ``"log1p"``: ``log2((sum(expm1(x)) + 1) / n)``, for log-normalised data;
    ``"plain"``: ``log2((sum(x) + 1) / n)``, for counts and any data not
    log-normalised (CLR, RC); ``"mean"``: the plain mean, for ``scale.data``.
    """
    if norm_method is not None and norm_method != "LogNormalize":
        return "plain"
    if fc_layer == "data":
        return "log1p"
    if _is_scale_layer(fc_layer):
        return "mean"
    if norm_method is None and fc_layer != "counts":
        return "log1p"                       # Seurat's switch() default
    return "plain"


def _group_means(m, how: str) -> np.ndarray:
    """One group's per-gene value under :func:`_fold_change_mean`'s rule.

    The pseudocount goes on the **sum**, not on the mean: it is one count added
    to the whole group, worth 1/n on the mean scale, not 1. Adding it to the mean
    instead (Seurat 4's ``rowMeans(expm1(x)) + pseudocount``) floors every fold
    change near zero: a gene seen in 0 % of one group and 24 % of the other
    reads -1.26 that way against Seurat 5's -9.92. On pbmc3k that moved 98.9 %
    of genes, and because ``logfc_threshold`` filters on this value it also
    changed *which* genes came back -- 2,298 against Seurat's 11,931 at 0.25.
    The mean is taken after ``expm1``, not before: ``expm1(mean(x))`` is a
    geometric-style mean and compresses fold changes.
    """
    n = m.shape[1]
    if how == "log1p":
        return np.log2((_row_expm1_sum(m) + PSEUDOCOUNT) / n)
    total = _row_sum(m)
    if how == "plain":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log2((total + PSEUDOCOUNT) / n)
    return total / n


def _has_layer(assay_obj, layer: str) -> bool:
    from ._sparse import is_matrix_empty
    from .assay5 import Assay5, one_part

    if isinstance(assay_obj, Assay5):
        return (any(name in assay_obj.layers for name in _layer_aliases(layer))
                or one_part(assay_obj, layer) is not None)
    if layer == "counts":
        return not is_matrix_empty(assay_obj.counts)
    if _is_scale_layer(layer):
        return not is_matrix_empty(assay_obj.scale_data)
    if layer == "data":
        return not is_matrix_empty(assay_obj.data)
    return False


def _check_fc_layer(seurat, assay: str | None, fc_layer: str, test_use: str) -> None:
    """Refuse an ``fc_layer`` the assay lacks, and ``roc`` with ``avg_diff``.

    Called up front by :func:`find_all_markers` and
    :func:`find_conserved_markers` too, so a bad argument raises once rather
    than failing, and being skipped, cluster by cluster.
    """
    assay_name = assay or seurat.active_assay
    if fc_layer != "data" and not _has_layer(seurat.assays[assay_name], fc_layer):
        raise ValueError(f"fc_layer={fc_layer!r} is not a layer of assay {assay_name!r}.")
    if test_use == "roc" and _is_scale_layer(fc_layer):
        # Seurat returns the frame with two `avg_diff` columns.
        raise ValueError(
            "test_use='roc' with fc_layer='scale.data' would give two 'avg_diff' "
            "columns (the ROC test's own and the fold change)."
        )


def _columns(m, idx: list[int]):
    """The given columns of ``m``: sparse (and lazy) stays sparse, dense is float."""
    if sp.issparse(m) or is_lazy(m):
        return m[:, idx]
    return np.asarray(m)[:, idx].astype(float)


def _dense_rows(m, rows: np.ndarray) -> np.ndarray:
    """The given rows of ``m`` as a dense float array.

    The per-gene tests below need dense vectors, and this is the only place they
    get one. It runs *after* both pre-filters, so the array is (tested genes ×
    cells) rather than (all genes × cells) — on PBMC 3k that is ~1.6k rows of
    13.7k, and the difference is most of what `find_markers` used to cost.
    """
    if sp.issparse(m):
        return m.tocsr()[rows, :].toarray().astype(float, copy=False)
    return np.asarray(m)[rows, :].astype(float, copy=False)


def _presto_wilcox_pvalue(x1: np.ndarray, x2: np.ndarray) -> float:
    """Two-sided Wilcoxon rank-sum p-value as presto computes it.

    Seurat 6.0.1's default test runs through ``presto::wilcoxauc`` when presto
    is installed (otherwise limma, then base R's ``wilcox.test``). presto uses
    the normal approximation with a continuity correction and a tie correction,
    as ``wilcox.test(exact = FALSE)`` does, with two differences (#236):

    * it ranks the values as C++ ``float``, so two doubles that round to the
      same single-precision value tie;
    * its tie list leaves out the group of tied values at the top of the
      ranking, so those ties do not shrink the variance. Ranks are still
      averaged over that group.

    Checked against presto 1.0.0 on the transfer bundle: log-normalised, RC,
    CLR, count and scale.data layers agree to 5e-12 (``wilcox.test`` is up to
    0.36 % away on log-normalised data, 5e-5 on counts).
    """
    from scipy.stats import rankdata

    from ._tails import normal_two_sided

    n1, n2 = len(x1), len(x2)
    # Back to double before ranking: scipy >= 1.18 returns the ranks in the values'
    # own precision, and a single-precision rank sum is off from 2^24 on.
    values = np.concatenate([x1, x2]).astype(np.float32).astype(float)
    ranks = rankdata(values)
    ustat = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    ties = np.unique(values, return_counts=True)[1][:-1].astype(float)
    n = n1 + n2
    n1n2 = n1 * n2
    # The textbook normal approximation: the variance of U with ties is
    # n1*n2/12 * ((N + 1) - sum(t^3 - t) / (N*(N - 1))). It is factored this way
    # so that it rounds as presto's result does.
    z = ustat - 0.5 * n1n2
    z = z - np.sign(z) * 0.5
    rhs = (n ** 3 - n - np.sum(ties ** 3 - ties)) * (1 / (12 * (n ** 2 - n)))
    sigma = np.sqrt(n1n2 * rhs)
    if not sigma > 0:
        return 1.0
    p = normal_two_sided(z / sigma)
    return float(p) if np.isfinite(p) else 1.0


def _roc_auc(x1: np.ndarray, x2: np.ndarray) -> tuple[float, float]:
    """Return (AUC, power) for classifying group 1 vs group 2 by expression.

    AUC is the Mann-Whitney U statistic normalised to [0, 1]; power = |2·AUC−1|
    (Seurat's classification power), 0 = random, 1 = perfect separation.
    """
    n1, n2 = len(x1), len(x2)
    if n1 == 0 or n2 == 0:
        return 0.5, 0.0
    try:
        u, _ = mannwhitneyu(x1, x2, alternative="two-sided", method="asymptotic")
        auc = u / (n1 * n2)
    except ValueError:
        auc = 0.5
    return float(auc), float(abs(2.0 * auc - 1.0))


def _exp_mean(m: np.ndarray) -> np.ndarray:
    """Seurat's ``ExpMean`` of each row: ``log(mean(exp(x) - 1) + 1)``."""
    return np.log1p(np.expm1(m).mean(axis=1))


def _lr_pvalue(expr: np.ndarray, group: np.ndarray, latent: Optional[np.ndarray]) -> float:
    """Logistic-regression likelihood-ratio test (Seurat's 'LR').

    Fits group ~ expr (+ latent) vs the reduced group ~ (latent); the LRT on the
    dropped expression term is χ²(df=1).
    """
    import statsmodels.api as sm

    from ._tails import chi2_upper

    n = len(group)
    full_cols = [np.ones(n), expr]
    red_cols = [np.ones(n)]
    if latent is not None and latent.size:
        full_cols.append(latent)
        red_cols.append(latent)
    X_full = np.column_stack(full_cols)
    X_red = np.column_stack(red_cols)
    try:
        with warnings.catch_warnings():
            # Marker genes often (near-)perfectly separate the groups; that is
            # the signal, not an error — silence statsmodels' separation noise.
            warnings.simplefilter("ignore")
            full = sm.GLM(group, X_full, family=sm.families.Binomial()).fit()
            red = sm.GLM(group, X_red, family=sm.families.Binomial()).fit()
        stat = red.deviance - full.deviance
        return float(chi2_upper(max(stat, 0.0), df=1))
    except Exception:
        return 1.0


#: ``glm`` drops a column with less than this share of its size outside the ones before it
#: (R's ``glm.control``: ``epsilon / 1000``).
_GLM_TOL = 1e-11

#: Seurat's ``DEmethods_latent()``.
_LATENT_TESTS = ("LR", "negbinom", "poisson", "mast")


def _latent_columns(
    seurat, latent_vars, cells_1: list[str], cells_2: list[str], test_use: str,
) -> tuple[Optional[np.ndarray], np.ndarray]:
    """The covariates of ``find_markers`` as numbers, and which cells the fit uses.

    One row per cell used, ``cells_1`` first, with the columns R's model formula makes
    of each variable (:func:`truecell.preprocessing._covariate_columns`); ``None`` if
    none is left. The rest follows what Seurat 6.0.1 returns
    (tests/data/make_latent_vars_r_reference.R):

    * a cell with a missing value is left out of an ``LR`` fit. MAST stops, and the count
      models stop with one covariate and leave the cell out with more: all an error here;
    * a covariate that is the groups again is dropped by the count models and by MAST;
    * MAST drops one that hardly varies for its size;
    * covariates that tell the groups apart leave ``LR`` with p = 1 for every gene, and
      the other tests with a p-value that depends on which level comes first. Both are
      an error here.
    """
    from .preprocessing import _column_space, _covariate_columns

    names = list(dict.fromkeys(name_list(latent_vars)))
    cells = cells_1 + cells_2
    table = {}
    for name in names:
        if name in seurat.meta_data.columns:
            table[name] = seurat.meta_data.loc[cells, name]
        else:                                       # a gene or a component, as FetchData's
            found = seurat.fetch_data([name], cells=cells)
            if found.shape[1] != 1:
                raise KeyError(f"latent_vars: {name!r} is several columns "
                               f"({', '.join(found.columns)}); name the ones to use.")
            table[name] = found.iloc[:, 0]          # named by its key, from another assay

    used = np.ones(len(cells), dtype=bool)
    if test_use == "LR":
        for col in table.values():
            used &= col.notna().to_numpy()
        if not used.all():
            warnings.warn(
                f"{int((~used).sum())} of the {len(cells)} cells have a missing value in "
                f"latent_vars ({', '.join(n for n in names if table[n].isna().any())}) and "
                "are left out of the LR fits, as in Seurat. Fold changes and percentages "
                "use every cell.",
                UserWarning, stacklevel=3,
            )
    group = np.repeat([1.0, 0.0], [len(cells_1), len(cells_2)])[used]
    if len(np.unique(group)) < 2:
        raise ValueError(f"latent_vars ({', '.join(map(str, names))}) has a missing value in "
                         f"every cell{' of one group' if len(group) else ''}, so there is "
                         "nothing to compare.")
    one = np.ones((len(group), 1))

    def tells_groups(columns) -> tuple[bool, int]:
        """Whether the groups are a combination of ``columns``, and how many of those count."""
        basis = _column_space(np.column_stack([one, *columns]), _GLM_TOL)
        rest = group - basis @ (basis.T @ group)
        return bool(np.linalg.norm(rest) < 1e-7 * np.linalg.norm(group)), basis.shape[1] - 1

    kept: list[np.ndarray] = []
    for name in names:
        columns = _covariate_columns(name, table[name][used], argument="latent_vars",
                                     declared=test_use == "mast")
        if test_use != "LR" and tells_groups(columns) == (True, 1):
            warnings.warn(
                f"latent_vars column {name!r} splits the cells exactly as the two groups do. "
                "It is left out, as Seurat leaves it out, so the p-values are not adjusted "
                "for it.", UserWarning, stacklevel=3,
            )
            continue
        if (test_use == "mast" and len(columns) == 1 and np.ptp(columns[0]) > 0
                and _column_space(np.column_stack([one, *columns])).shape[1] == 1):
            warnings.warn(
                f"latent_vars column {name!r} varies by less than 1e-7 of its size, as times "
                "minutes apart do in seconds since 1970. MAST drops it, and so does truecell, "
                "so the p-values are not adjusted for it. Subtract its smallest value first.",
                UserWarning, stacklevel=3,
            )
            continue
        kept += columns
    if not kept:
        return None, used
    latent = np.column_stack(kept)
    if test_use == "LR":
        # statsmodels fits wrongly, and says nothing, when a column depends on the others or
        # is nearly constant (a date in seconds): give it R's columns, orthonormal.
        latent = _column_space(np.column_stack([one, latent]), _GLM_TOL)[:, 1:]
    if tells_groups(kept)[0] or (test_use == "LR" and _separates(latent, group)):
        raise ValueError(
            f"latent_vars ({', '.join(map(str, names))}) tells the two groups apart, so the "
            "difference between them cannot be separated from the covariates: "
            + ("Seurat gives p = 1 for every gene here."
               if test_use == "LR" else
               "Seurat's p-values here depend on which level comes first.")
            + " This is what happens when each batch is in one group only."
        )
    return latent, used


def _separates(latent: np.ndarray, group: np.ndarray) -> bool:
    """Whether a logistic model on ``latent`` alone predicts every cell's group."""
    import statsmodels.api as sm

    X = np.column_stack([np.ones(len(group)), latent])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        deviance = sm.GLM(group, X, family=sm.families.Binomial()).fit().deviance
    return bool(deviance < 1e-6)


#: ``GLMDETest``'s ``min.cells``, which ``FindMarkers`` passes as ``min.cells.feature``.
_GLM_MIN_CELLS = 3


def _glm_skips(counts: np.ndarray, group: np.ndarray, min_cells: int = _GLM_MIN_CELLS) -> bool:
    """The genes Seurat's ``GLMDETest`` skips before fitting: detected in fewer
    than ``min_cells`` cells in both groups, or with no variance. Seurat drops them from its
    output; here they get p = 1 (see the divergence note in `find_markers`)."""
    in_1 = group == 1
    if (np.count_nonzero(counts[in_1] > 0) < min_cells
            and np.count_nonzero(counts[~in_1] > 0) < min_cells):
        return True
    return bool(np.all(counts == counts[0]))


def _glm_design(group: np.ndarray, latent: Optional[np.ndarray]) -> np.ndarray:
    """Intercept, group, covariates, in ``GLMDETest``'s order. Its group factor puts the
    1 on the *second* group, so this does: the other coding gives the same p-value up to
    rounding, and rounding is what is left between truecell and R here."""
    cols = [np.ones(len(group)), 1 - group]
    if latent is not None and latent.size:
        cols.append(latent)
    return np.column_stack(cols)


def _negbinom_pvalue(counts: np.ndarray, group: np.ndarray, latent: Optional[np.ndarray],
                     min_cells: int = _GLM_MIN_CELLS) -> float:
    """Negative-binomial GLM Wald test on counts (Seurat's 'negbinom').

    Seurat's ``GLMDETest`` fits ``MASS::glm.nb`` and reads the **Wald** p-value
    off the group coefficient (``summary(...)$coef[2, 4]``), whatever state the
    fit stopped in. :mod:`truecell._glm_nb` fits the same model from the same
    starting values and under the same stopping rules, because on rare genes the
    fit stops far from the likelihood's maximum and Seurat's p-value is the one
    from where it stopped (#235). A fit that R abandons with an error (Seurat then drops the
    gene) gives p = 1 here.
    """
    from ._glm_nb import FitFailed, wald_pvalue

    y = counts.astype(float)
    if _glm_skips(y, group, min_cells):
        return 1.0
    try:
        p = wald_pvalue(y, _glm_design(group, latent))
    except (FitFailed, np.linalg.LinAlgError):
        return 1.0
    return 1.0 if not np.isfinite(p) else p


def _poisson_pvalue(counts: np.ndarray, group: np.ndarray, latent: Optional[np.ndarray],
                    min_cells: int = _GLM_MIN_CELLS) -> float:
    """Poisson GLM Wald test on counts (Seurat's 'poisson').

    The other half of Seurat's ``GLMDETest``: where ``negbinom`` fits
    ``MASS::glm.nb``, this fits ``glm(family = "poisson")`` and reads the same
    **Wald** p-value off the group coefficient (``summary(...)$coef[2, 4]``).
    Both run on the **counts** layer, not the normalized one. The fit
    (:func:`truecell._glm_nb.glm_fit`) starts and stops as ``glm``'s does; ``statsmodels``' ``GLM``, used before
    #235, starts and stops IRLS by other rules, and was up to 15 % away from
    R's on PBMC 3k.

    The p-value is normal-based rather than t-based: a Poisson GLM holds its
    dispersion fixed at 1, so R's ``summary.glm`` reports a z value.

    **This test is anti-conservative on scRNA-seq, by construction.** Fixing the
    dispersion at 1 asserts ``Var = mean``, and UMI counts are overdispersed, so
    the standard errors come out too small and the p-values too extreme —
    routinely by tens of orders of magnitude against ``negbinom`` on the same
    gene. That is a property of the model Seurat exposes, not of this port;
    ``negbinom`` estimates the dispersion instead and is the better-calibrated
    of the two. It is offered because Seurat offers it, and it is fast.
    """
    from ._glm_nb import FitFailed, poisson_wald_pvalue

    y = counts.astype(float)
    if _glm_skips(y, group, min_cells):
        return 1.0
    try:
        p = poisson_wald_pvalue(y, _glm_design(group, latent))
    except (FitFailed, np.linalg.LinAlgError):
        return 1.0
    return 1.0 if not np.isfinite(p) else p


def _bimod_likelihood(x: np.ndarray, xmin: float = 0.0) -> float:
    """Log-likelihood of ``x`` under the McDavid 2013 bimodal model.

    A point mass at/below ``xmin`` (the un-detected fraction, ``1 - α``) plus a
    Gaussian on the detected values. Mirrors Seurat's ``bimodLikData``.
    """
    from scipy.stats import norm

    n = len(x)
    if n == 0:
        return 0.0
    x_pos = x[x > xmin]
    n_pos = len(x_pos)
    n_zero = n - n_pos
    alpha = min(max(n_pos / n, 1e-5), 1 - 1e-5)  # detection rate, clamped
    lik_a = n_zero * np.log(1 - alpha)
    if n_pos == 0:
        return float(lik_a)
    # Equal detected values, one or more, have no spread to fit: SD 1. Compared as values,
    # since np.std of equal numbers can be 1e-16. (Seurat guards one value only.)
    sd = 1.0 if np.ptp(x_pos) == 0 else np.std(x_pos, ddof=1)
    lik_b = n_pos * np.log(alpha) + float(np.sum(norm.logpdf(x_pos, loc=x_pos.mean(), scale=sd)))
    return float(lik_a + lik_b)


def _welch_df(x1: np.ndarray, x2: np.ndarray) -> float:
    """The degrees of freedom of Welch's t-test (Welch-Satterthwaite)."""
    v1, v2 = (float(np.var(x, ddof=1)) / len(x) for x in (x1, x2))
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.divide((v1 + v2) ** 2, v1 ** 2 / (len(x1) - 1) + v2 ** 2 / (len(x2) - 1)))


def _bimod_pvalue(x1: np.ndarray, x2: np.ndarray, xmin: float = 0.0) -> float:
    """McDavid 2013 bimodal likelihood-ratio test (Seurat's 'bimod').

    ``2·(logLik(x1) + logLik(x2) − logLik(x1∪x2))`` under the bimodal model is
    χ² with 3 df (the (α, μ, σ) triple that the pooled model constrains).
    """
    from ._tails import chi2_upper

    lrt = 2.0 * (
        _bimod_likelihood(x1, xmin)
        + _bimod_likelihood(x2, xmin)
        - _bimod_likelihood(np.concatenate([x1, x2]), xmin)
    )
    return float(chi2_upper(max(lrt, 0.0), df=3))


def _round_like_r(x, digits: int = 3) -> np.ndarray:
    """R's ``round(x, digits)`` for non-negative ``x``, reproduced exactly.

    Seurat rounds ``pct.1``/``pct.2`` to three decimals in ``FoldChange``, and
    ``min.pct`` filters on the rounded values, so both the fractions a table
    reports and which genes pass that filter depend on R's rounding. That is
    neither numpy's (round half to even on ``x * 10**digits``) nor Python's
    (correct rounding of the exact binary value): R 4's ``fround`` takes the floor
    and the ceiling of ``x * 10**digits``, keeps whichever is nearer ``x`` in
    double arithmetic, and breaks an exact tie towards the even neighbour.
    Checked against R on all 11,624 fractions ``k/n`` for 16 group sizes up to
    2,638: numpy's ``round`` differs on 260 of them, Python's on 234, this on none.
    """
    x = np.asarray(x, dtype=float)
    scale = 10.0 ** digits
    floor = np.floor(scale * x)
    down, up = floor / scale, np.ceil(scale * x) / scale
    d_up, d_down = up - x, x - down
    return np.where((d_up < d_down) | ((d_up == d_down) & (np.fmod(floor, 2.0) == 1)), up, down)


def _order_like_seurat(results: pd.DataFrame) -> pd.DataFrame:
    """Seurat's row order for a p-value table: ``order(p_val, -abs(pct.1 - pct.2))``.

    Both ``FindMarkers.default`` and ``FindAllMarkers`` sort this way in Seurat
    5.5.1. The tie-break decides "the top N markers", because the strongest
    markers are exactly the ones that tie: a clean separation underflows every
    p-value to 0. Rows still tied on both keys keep their incoming feature order,
    as R's ``order`` does, and a NaN p-value sorts last.
    """
    gap = np.abs(results["pct.1"].to_numpy(float) - results["pct.2"].to_numpy(float))
    return results.iloc[np.lexsort((-gap, results["p_val"].to_numpy(float)))]


_TESTS = ("wilcox", "t", "bimod", "LR", "negbinom", "poisson", "mast", "deseq2", "roc")


class TooFewCellsError(ValueError):
    """A group compared has fewer cells than ``min_cells_group``."""


def _check_group_sizes(cells_1: list, cells_2: list, min_cells_group: int) -> None:
    """Seurat's ``ValidateCellGroups``: stop on a group too small to test."""
    for number, group in ((1, cells_1), (2, cells_2)):
        if len(group) < min_cells_group:
            raise TooFewCellsError(
                f"Cell group {number} has fewer than {min_cells_group} cells ({len(group)}). "
                "Pass a smaller min_cells_group to test it all the same."
            )


def _check_groups_apart(names_1: list[str], names_2: list[str] | None) -> None:
    """Stop when an identity is in both groups: its cells would be compared with
    themselves. Seurat stops too, with "duplicate 'row.names' are not allowed"."""
    shared = [n for n in dict.fromkeys(names_1) if n in (names_2 or [])]
    if shared:
        raise ValueError(
            f"ident_1 and ident_2 both hold {', '.join(map(repr, shared))}. The groups "
            "compared must not share cells: leave it out of one of them."
        )


def _check_test_use(test_use: str) -> None:
    """Stop on a test truecell does not have, before any work is done (#182)."""
    if test_use not in _TESTS:
        raise ValueError(
            f"Unsupported test_use: {test_use!r}. Use 'wilcox', 't', 'bimod', "
            "'LR', 'negbinom', 'poisson', 'mast', 'deseq2', or 'roc'."
        )


def _regrouped(seurat, group_by: str | None, subset_ident, function: str):
    """The object ``function`` compares cells of, for its ``group_by`` and ``subset_ident``.

    As Seurat's ``FindMarkers``: the cells of ``subset_ident`` first, then the identities
    from the column. The caller's object keeps its own; this one shares its assays.
    """
    if group_by is None or group_by == "ident":
        if subset_ident is not None:
            raise ValueError(
                f"{function}: subset_ident is only used together with group_by. Seurat ignores "
                "it without, and compares all cells. To compare identities within some of "
                "the cells, use obj.subset(...) first.")
        return seurat
    if group_by not in seurat.meta_data.columns:
        raise KeyError(f"group_by {group_by!r} not found in meta_data "
                       f"(columns: {list(seurat.meta_data.columns)}).")
    view = copy.copy(seurat) if subset_ident is None else seurat.subset(idents=subset_ident)
    view.idents = view.meta_data[group_by]
    return view


def _warn_unused(test_use: str, latent_vars, min_cells_feature: int) -> None:
    """Say so when a test does not use an option it was given."""
    if latent_vars and test_use not in _LATENT_TESTS:       # Seurat's PerformDE warns too
        warnings.warn(
            f"latent_vars is only used by the tests {', '.join(map(repr, _LATENT_TESTS))}. "
            f"{test_use!r} ignores it: these results are not adjusted for it.",
            UserWarning, stacklevel=3,
        )
    if min_cells_feature != _GLM_MIN_CELLS and test_use not in ("negbinom", "poisson"):
        warnings.warn(
            f"min_cells_feature is only used by the tests 'negbinom' and 'poisson', as in "
            f"Seurat. {test_use!r} ignores it; min_pct leaves out rare genes for every test.",
            UserWarning, stacklevel=3,
        )


def find_markers(
    seurat,
    ident_1: str | float | list[Any],
    ident_2: str | float | list[Any] | None = None,
    assay: Optional[str] = None,
    layer: Optional[str] = None,
    test_use: str = "wilcox",
    only_pos: bool = False,
    min_pct: float = 0.01,
    logfc_threshold: float = 0.1,
    features: str | list[str] | None = None,
    latent_vars: str | list[str] | None = None,
    sample_col: Optional[str] = None,
    max_cells_per_ident: Optional[int] = None,
    random_seed: int = 1,
    fc_layer: str = "data",
    recorrect_umi: bool = True,
    min_cells_group: int = 3,
    group_by: str | None = None,
    subset_ident: str | float | list[Any] | None = None,
    min_diff_pct: float = -float("inf"),
    min_cells_feature: int = 3,
) -> pd.DataFrame:
    """Find differentially expressed marker genes.

    Mirrors R's FindMarkers(pbmc, ident.1 = 2).

    Parameters
    ----------
    ident_1         : cluster label(s) for group 1, alone or in a list. A number
                      stands for the cluster of that name, as in Seurat:
                      ``1`` and ``"1"`` are the same cluster
    ident_2         : cluster label(s) for group 2 (None = all others). A label
                      in either that no cell has is an error, and so is one in both
    assay           : the assay to test (default: the active one). If it holds
                      only some of the object's cells, as after a merge where
                      only one object had it, only those are compared, as in
                      Seurat; a group with none of them raises ``ValueError``.
    layer           : the layer the test runs on (default: ``data``). The
                      'negbinom', 'poisson' and 'deseq2' tests run on
                      ``counts`` whatever it says, as in Seurat.
    fc_layer        : the layer ``avg_log2FC``, ``pct.1`` and ``pct.2`` come
                      from, whichever layer is tested (Seurat's ``fc.slot``,
                      ``data`` by default). How each group is averaged follows
                      the normalisation recorded by :func:`normalize_data`, as
                      Seurat's ``FoldChange`` does: log-normalised ``data`` is
                      un-logged first, ``log2((sum(expm1(x)) + 1) / n)``; CLR
                      or RC ``data``, and ``counts``, are not,
                      ``log2((sum(x) + 1) / n)``; and from ``scale.data`` the
                      column is ``avg_diff``, the difference of the two groups'
                      means (for log-normalised data; with CLR or RC recorded,
                      Seurat applies the ``log2((sum(x) + 1) / n)`` rule to
                      ``scale.data`` too, and so does truecell). An object with
                      no recorded normalisation, such as one read from AnnData,
                      is treated as log-normalised, as Seurat treats an object
                      without the command.
    recorrect_umi   : for an SCT assay with several models, whether to stop unless
                      ``prep_sct_find_markers`` has put their counts on one depth
                      (default). ``False`` tests the counts as they are; Seurat
                      advises it for a subset of an object already prepared, whose
                      medians have moved. It corrects nothing itself.
    test_use        : statistical test — 'wilcox' (default), 't', 'bimod'
                      (McDavid 2013 bimodal LRT), 'LR' (logistic-regression LRT),
                      'negbinom' (negative-binomial GLM Wald test on counts),
                      'poisson' (Poisson GLM Wald test on counts — fast, but
                      anti-conservative on overdispersed UMI data; prefer
                      'negbinom'), 'mast' (MAST two-part hurdle LRT on
                      log-normalized data, with MAST's default priors; the one
                      on the variances is estimated from all genes that pass
                      the filters, so those move every p-value. On an SCT
                      assay it is not comparable gene by gene with Seurat's,
                      see Notes), 'deseq2' (DESeq2 as Seurat runs it: size
                      factors, local dispersion trend and Wald test on
                      counts, every cell a replicate unless ``sample_col``
                      aggregates them; needs ``pip install truecell[deseq2]``),
                      or 'roc' (AUC classifier power).
    only_pos        : only return positive markers. As in Seurat, the other genes
                      are dropped before the test. 'deseq2' with ``sample_col``
                      drops them after it: DESeq2 needs them to scale the samples.
    min_pct         : minimum fraction of cells expressing the gene in either
                      group, compared after rounding to three decimals as
                      Seurat does. Seurat 5's default, 0.01.
    logfc_threshold : minimum absolute fold change (``avg_log2FC``, or
                      ``avg_diff`` from ``scale.data``); with ``only_pos``, the
                      minimum fold change. Seurat 5's default, 0.1.
    features        : restrict to these genes, one or a list (default: all).
                      Genes that ``fc_layer`` does not hold are left out, and
                      ``ValueError`` is raised when that is all of them; Seurat
                      stops for either. 'deseq2' with ``sample_col`` tests every gene all the
                      same and returns these: DESeq2 needs the others to scale the
                      samples and to fit its dispersion trend.
    latent_vars     : covariates for the 'LR', 'negbinom', 'poisson' and 'mast'
                      models — the same four Seurat's ``DEmethods_latent()``
                      names for its ``latent.vars``, and like Seurat the other
                      tests ignore it with a warning. Metadata columns, or genes
                      and components (``"PC_1"``), as Seurat's ``FetchData``
                      finds them. Text and categorical columns are fitted as in
                      R, one effect per level. Numbers, logicals and dates are
                      fitted as numbers: make a batch coded 1, 2, 3
                      categorical, or it gets a straight line through its codes.
                      'mast' has a prior on each effect, so its p-values depend
                      on the first level, the one the others are compared with
                      (by 1 % or less for most genes, by several times for a
                      few: docs/fidelity.md). It is the first category, or for
                      text the first in the C locale (capitals before small
                      letters, "10" before "2"). R in a UTF-8 locale can sort
                      text otherwise; set the categories to choose. A cell with
                      a missing value is left out of the 'LR' fits, with a
                      warning, as in Seurat, and is an error in the other tests.
                      (Seurat's 'negbinom' and 'poisson' stop on one covariate,
                      but with two or more leave the cell out.)
                      Note that Seurat's ``MASTDETest`` fits ``~ condition``
                      alone — it adds **no** cellular detection rate term unless
                      you pass one — so leaving this empty is what matches
                      Seurat's default. Passing CDR is the MAST paper's advice,
                      and a deliberate departure from Seurat.
    sample_col      : for ``test_use='deseq2'``, a metadata column naming each
                      cell's replicate (donor / sample); counts are summed per
                      replicate before the test. ``None`` (default) tests every
                      cell as a replicate, as Seurat's ``DESeq2DETest`` does.
                      The other tests ignore it, with a warning. The table then
                      also has ``p_val_adj_bh`` (see Returns). To compare
                      conditions, subset to one cell type first: over all cells, a
                      change in cell proportions looks like one in expression.
                      A cell with no value here is in no sample: it is left out of
                      the whole table, with a warning, as ``aggregate_expression``
                      leaves it out. Counts need not be whole (ambient-corrected
                      ones are not): each sample's sums are rounded.
    max_cells_per_ident : test on at most this many cells of each group, drawn at
                      random with ``random_seed`` (Seurat's
                      ``max.cells.per.ident``, and the cells it draws). Only the
                      p-values, and for 'roc' ``myAUC``, ``avg_diff`` and
                      ``power``, come from the cells drawn. The fold change, the
                      percentages and the ``min_pct`` and ``logfc_threshold``
                      filters use every cell.
    min_cells_group : the fewest cells either group may have (Seurat's
                      ``min.cells.group``), counted before
                      ``max_cells_per_ident`` draws from them. A smaller group
                      raises ``ValueError``.
    group_by        : take the groups from this metadata column instead of the
                      identities, which stay as they are (Seurat's ``group.by``):
                      ``find_markers(obj, "STIM", "CTRL", group_by="stim")``.
                      As with identities, cells without a value are among "all others".
    subset_ident    : with ``group_by``, compare only the cells of these identities
                      (Seurat's ``subset.ident``), such as the two conditions
                      within one cell type. Seurat ignores it without ``group_by``;
                      here that raises ``ValueError``.
    min_diff_pct    : test only genes whose ``pct.1`` and ``pct.2`` differ by at least
                      this much, whichever is larger (Seurat's ``min.diff.pct``). Not
                      used by 'deseq2', as in Seurat.
    min_cells_feature : for 'negbinom' and 'poisson', fit only genes detected in at
                      least this many cells of one group or the other (Seurat's
                      ``min.cells.feature``). The others get ``p_val = 1`` (see
                      Notes); the other tests ignore it, with a warning if it is not 3.

    Returns
    -------
    For 'wilcox' / 't' / 'bimod' / 'LR' / 'negbinom' / 'poisson' / 'mast' / 'deseq2':
    DataFrame with columns p_val, avg_log2FC (avg_diff with
    ``fc_layer="scale.data"``), pct.1, pct.2, p_val_adj, in
    Seurat's order: by p_val, ties to the larger |pct.1 - pct.2|.
    ``p_val_adj`` is Seurat's Bonferroni correction over every gene in the layer.
    With ``sample_col``, 'deseq2' adds ``p_val_adj_bh``, the Benjamini-Hochberg
    correction over the genes tested, which limits the share of false genes among
    those called and finds more of the real changes. It is computed as DESeq2's
    ``padj`` with ``independentFiltering = FALSE``; a gene DESeq2 gives no p-value
    has 1. ``min_pct`` changes it, since it changes what is tested, and with ``features``
    it is the correction over those genes alone, which ``p_val`` does not depend on.
    ``only_pos`` does not: the falling genes are tested too, and the limit holds for
    the calls in both directions together. When most real changes are falling, far more
    of the rising calls are false.
    For 'roc': columns myAUC, avg_diff, power, avg_log2FC, pct.1, pct.2, by
    power and then myAUC, both descending, with no p-value — matching Seurat.
    ``avg_diff`` is Seurat's: the difference between the groups' natural
    ``log(mean(expm1(x)) + 1)`` in the layer tested, whichever it is.

    Raises
    ------
    ValueError
        As Seurat stops, when the layer tested or ``fc_layer`` is missing or still
        split. An object that was never normalised has no ``data`` layer: run
        ``normalize_data`` first, or pass ``layer="counts", fc_layer="counts"``.
        (An ``Assay`` made from counts is tested on them, since Seurat's
        ``CreateAssayObject`` copies counts to data.) Also when an SCT assay holds
        several models with unequal median depths, as after a merge: run
        ``prep_sct_find_markers`` first, or see ``recorrect_umi``. When an identity is
        in both groups. For 'deseq2' without ``sample_col``, when the counts are not
        whole numbers. And when ``latent_vars`` has a text or categorical column with
        one value in the cells tested, an infinite value, or columns that tell the two
        groups apart (each batch in one group only), where Seurat's p-values mean nothing.

    Notes
    -----
    **Divergence, 'negbinom' and 'poisson'.** Seurat's ``GLMDETest`` *drops* a
    gene from its output when the gene is detected in fewer than
    ``min_cells_feature`` cells in **both** groups, or has zero variance across them, or when
    ``glm.nb`` stops with an error; it flags those with a sentinel p-value of 2
    and deletes the rows. Here they are
    returned with ``p_val = 1.0`` instead — no evidence rather than no row —
    which keeps the frame's gene set identical across every ``test_use`` and
    keeps ``p_val`` a p-value. The ``min_pct`` pre-filter already removes most
    such genes before either rule could fire.

    **Divergence, 'mast' on an SCT assay.** A quarter of the genes tested there have one
    repeated value, log(2), in every cell that has them. MAST lets rounding decide whether
    such a gene shapes the variance prior that all genes share; here it never does. A gene
    with hardly any spread can then have a far smaller p-value in Seurat (up to 58
    decades on PBMC 3k), and a few genes change significance. Log-normalised data is not
    affected.

    **'mast' on scale.data.** MAST's model splits a gene into undetected (0) and detected
    values, and scaled data has neither. truecell warns: the p-values mean little, and are
    not Seurat's.

    **Divergence, 't' on a gene with one value per group.** With one value in every cell of
    group 1 and another in every cell of group 2, the t statistic is infinite. Seurat stops
    ("data are essentially constant"); truecell gives p = 0 and a warning naming the genes.

    **Divergence, a tested layer without every gene.** ``scale.data`` usually
    holds only the variable features. Genes that pass the filters (computed
    from ``fc_layer``) but are not in the tested layer are left out with a
    warning; Seurat stops with "subscript out of bounds" unless ``features``
    names only genes the layer holds.
    """
    _check_test_use(test_use)
    _warn_unused(test_use, latent_vars, min_cells_feature)
    _warn_sample_col_ignored(test_use, sample_col)
    if test_use == "mast" and _is_scale_layer(layer):
        warnings.warn(
            "test_use='mast' models a gene as either undetected (0) or detected, and scaled "
            "values are neither, so its p-values on 'scale.data' mean little and are not "
            "Seurat's (up to 28 decades apart in a check). Use layer='data'.",
            UserWarning, stacklevel=2,
        )
    seurat = _regrouped(seurat, group_by, subset_ident, "find_markers")
    assay_name = assay or seurat.active_assay
    assay_obj = seurat.assays[assay_name]
    cells = seurat.cell_names()
    idents = ident_labels(seurat.idents)

    # Identities are compared by name, so 1 finds cluster "1". One the object does
    # not have is an error, as Seurat's WhichCells(idents = ) stops.
    names_1 = ident_names(ident_1) if ident_1 is not None else []
    if not names_1:
        raise ValueError("At least 1 ident must be specified in ident_1")
    names_2 = ident_names(ident_2) if ident_2 is not None else None
    message = unknown_idents_message(names_1 + (names_2 or []), set(idents) - {None})
    if message:
        raise ValueError(message)
    _check_groups_apart(names_1, names_2)
    in_1 = set(names_1)
    in_2 = set(idents) - in_1 if names_2 is None else set(names_2)
    cells_1 = [c for c, i in zip(cells, idents) if i in in_1]
    cells_2 = [c for c, i in zip(cells, idents) if i in in_2]

    # The donor-level test, which Seurat does not have: a cell with no donor is in
    # no sample, so it is left out of everything below, as if it had been subset.
    by_sample = test_use == "deseq2" and sample_col is not None
    if by_sample:
        if sample_col not in seurat.meta_data.columns:
            raise KeyError(f"sample_col {sample_col!r} not found in meta_data.")
        no_sample = set(seurat.meta_data.index[seurat.meta_data[sample_col].isna()])
        lost = no_sample.intersection(cells_1 + cells_2)
        if lost:
            warnings.warn(
                "Removing cells with NA for 1 or more grouping variables: "
                f"{len(lost)} of the {len(cells_1) + len(cells_2)} cells have no "
                f"{sample_col!r}.", UserWarning, stacklevel=2,
            )
            kept_1, kept_2 = ([c for c in group if c not in lost]
                              for group in (cells_1, cells_2))
            if not kept_1 or (cells_2 and not kept_2):
                raise ValueError(
                    f"sample_col {sample_col!r} has no value in any cell of group "
                    f"{2 if kept_1 else 1}, so there is no sample to compare."
                )
            cells_1, cells_2 = kept_1, kept_2

    if not cells_2:
        # `ident_2=None` means "every other ident", so name what was searched
        # rather than a parameter the caller never passed.
        raise ValueError(
            f"No cells found with ident {ident_2}." if ident_2 is not None
            else f"No cells left outside ident {ident_1} to compare against."
        )

    # An assay may hold only some of the object's cells: merge keeps one that
    # only one object has. As in Seurat, only the assay's cells are compared,
    # and a group with none of them is an error.
    held = _cells_held(seurat, assay_name)
    cells_1 = [c for c in cells_1 if c in held]
    cells_2 = [c for c in cells_2 if c in held]
    if not cells_1 or not cells_2:
        absent = (f"with ident {ident_1}" if not cells_1
                  else f"with ident {ident_2}" if ident_2 is not None
                  else f"outside ident {ident_1}")
        raise ValueError(
            f"No cells {absent} are in assay {assay_name!r}, which holds "
            f"{len(held)} of the object's {len(cells)} cells."
        )
    _check_group_sizes(cells_1, cells_2, min_cells_group)

    # Seurat's FindMarkers.StdAssay tests `layer` (counts for the count-based
    # tests, DEmethods_counts) and takes the fold change and the percentages
    # from `fc.slot`, "data" by default, whichever layer is tested. Both used to
    # come from the tested layer, always un-logged with expm1: wrong for CLR
    # protein data, for counts, and NaN for scale.data.
    _check_fc_layer(seurat, assay_name, fc_layer, test_use)
    _check_sct_depths(assay_obj, recorrect_umi)
    _check_layers_present(assay_obj, assay_name, test_use, layer, fc_layer)
    fc_scaled = _is_scale_layer(fc_layer)
    fc_col = "avg_diff" if fc_scaled else "avg_log2FC"
    test_layer = "counts" if test_use in _COUNT_TESTS else layer
    data, feature_names, data_cells = _get_expression_layer(assay_obj, test_layer, "find_markers")
    fc_data, fc_features, fc_cells = _get_expression_layer(assay_obj, fc_layer, "find_markers")
    # Each layer finds the groups' cells by name: the two need not hold the same
    # cells, or hold them in the same order.
    tested = "counts layer" if test_layer == "counts" else "layer tested"
    idx_1 = _columns_of(cells_1, data_cells, tested)
    idx_2 = _columns_of(cells_2, data_cells, tested)
    fc_from = f"{fc_layer!r} layer the fold change comes from"
    fc_idx_1 = _columns_of(cells_1, fc_cells, fc_from)
    fc_idx_2 = _columns_of(cells_2, fc_cells, fc_from)

    # Column-slice each group and leave it sparse. A lazy layer indexes like a
    # sparse one and hands back a scipy CSC, so it takes the same branch -- the
    # dense fallback would materialise the whole store twice, once per group.
    #
    # Nothing here is densified. Both pre-filters below (`min_pct` and
    # `logfc_threshold`) are computable on the sparse matrices, and they are
    # what decides the handful of genes that a dense array is finally built for.
    fc1, fc2 = _columns(fc_data, fc_idx_1), _columns(fc_data, fc_idx_2)

    # Restrict features
    if features is not None:
        feat_set = set(name_list(features))        # one gene may be given as a string
        if feat_set and feat_set.isdisjoint(fc_features):
            asked = sorted(map(str, feat_set))
            raise ValueError(
                f"find_markers: none of the {len(asked)} features is in the data: "
                f"{', '.join(asked[:5])}{', ...' if len(asked) > 5 else ''}.")
        feat_mask = np.array([f in feat_set for f in fc_features], dtype=bool)
    else:
        feat_mask = np.ones(len(fc_features), dtype=bool)

    # Fraction of cells expressing (> 0), rounded as Seurat's `FoldChange` rounds
    # it. `min_pct` below filters on the rounded values, so a gene at 19 of 2,000
    # cells (0.0095, which R rounds to 0.010) passes a 0.01 cutoff in both tools.
    pct1 = _round_like_r(_row_pct_positive(fc1))
    pct2 = _round_like_r(_row_pct_positive(fc2))

    # Pre-filter: gene must be expressed in at least min_pct of either group
    pct_mask = (pct1 >= min_pct) | (pct2 >= min_pct)
    if test_use != "deseq2":                        # Seurat's DEmethods_noprefilter()
        pct_mask &= np.maximum(pct1, pct2) - np.minimum(pct1, pct2) >= min_diff_pct
    # DESeq2 scales the samples, and fits its dispersion trend, on the genes it is
    # given, so the donor-level test gets every gene and `features` picks from the
    # result. (Per cell, as in Seurat, it gets `features` alone.)
    combined_mask = pct_mask if by_sample else feat_mask & pct_mask

    # The fold change, as Seurat's FoldChange.Assay picks its mean function.
    how = _fold_change_mean(
        "scale.data" if fc_scaled else fc_layer, _normalization_method(seurat, assay_name)
    )
    avg_fc = _group_means(fc1, how) - _group_means(fc2, how)

    # Pre-filter by logfc_threshold, as FindMarkers.default does: on |fc|, or on
    # fc itself with only_pos, and dropping a NaN fold change even at 0. Seurat
    # runs it at 0 for DESeq2 (`DEmethods_noprefilter()`) and keeps min.pct.
    # The donor-level test, which Seurat does not have, drops the falling genes
    # after the test instead: DESeq2 scales the samples on the genes it is given,
    # and on rising genes alone it takes part of the rise for depth (#430).
    threshold = 0.0 if test_use == "deseq2" else logfc_threshold
    with np.errstate(invalid="ignore"):
        fc_mask_arr = ((avg_fc >= threshold) if only_pos and not by_sample
                       else (np.abs(avg_fc) >= threshold))
    combined_mask = combined_mask & fc_mask_arr

    # The genes that passed, in the tested layer's rows.
    passed = np.where(combined_mask)[0]
    test_row = {f: i for i, f in enumerate(feature_names)}
    asked = passed[feat_mask[passed]]
    untested = [fc_features[i] for i in asked if fc_features[i] not in test_row]
    if untested:
        shown = ", ".join(untested[:5]) + (", ..." if len(untested) > 5 else "")
        warnings.warn(
            f"{len(untested)} of the {len(asked)} genes that pass the filters are not "
            f"in the {test_layer or 'data'!r} layer tested and are left out "
            f"({shown}). Seurat stops here; pass features= to test only genes the "
            "layer holds.",
            UserWarning, stacklevel=2,
        )
    fc_rows = np.array([i for i in passed if fc_features[i] in test_row], dtype=int)
    test_indices = np.array([test_row[fc_features[i]] for i in fc_rows], dtype=int)
    tested_names = [fc_features[i] for i in fc_rows]
    avg_fc, pct1, pct2 = avg_fc[fc_rows], pct1[fc_rows], pct2[fc_rows]

    # Seurat draws `max.cells.per.ident` cells here, for the test alone: the fold
    # change, the percentages and the filters above are the whole groups' (#177).
    sampled = False
    if max_cells_per_ident is not None:
        rng = RRandom(random_seed)      # Seurat's draw, so the same cells
        if len(cells_1) > max_cells_per_ident:
            drawn = rng.sample(len(cells_1), max_cells_per_ident)
            cells_1, idx_1 = [cells_1[i] for i in drawn], [idx_1[i] for i in drawn]
            sampled = True
        if len(cells_2) > max_cells_per_ident:
            drawn = rng.sample(len(cells_2), max_cells_per_ident)
            cells_2, idx_2 = [cells_2[i] for i in drawn], [idx_2[i] for i in drawn]
            sampled = True
    n1, n2 = len(cells_1), len(cells_2)

    # The pre-filters are done, so this is where the dense arrays the per-gene
    # tests need get built — for the surviving genes only. `deseq2` is excluded
    # because it never looks at them; it aggregates the counts layer itself.
    if test_use != "deseq2" and len(test_indices) > 0:
        # The default call tests the layer the fold change came from: reuse its
        # slices rather than cut the matrix (a lazy store, maybe) twice.
        same = data is fc_data and not sampled
        mat1 = _dense_rows(fc1 if same else _columns(data, idx_1), test_indices)
        mat2 = _dense_rows(fc2 if same else _columns(data, idx_2), test_indices)
    del fc1, fc2

    # Per-cell covariates for the regression-based tests. Mirrors Seurat's
    # `DEmethods_latent()` — negbinom, poisson, MAST, LR.
    latent = None
    fitted = np.ones(n1 + n2, dtype=bool)           # the cells in the fit
    if latent_vars and test_use in _LATENT_TESTS and len(test_indices) > 0:
        latent, fitted = _latent_columns(seurat, latent_vars, cells_1, cells_2, test_use)

    # ---- ROC test: returns AUC / power, no p-value (matches Seurat) ----------
    if test_use == "roc":
        if len(test_indices) == 0:
            return pd.DataFrame(
                columns=["myAUC", "avg_diff", "power", fc_col, "pct.1", "pct.2"]
            )
        aucs = np.empty(len(test_indices))
        powers = np.empty(len(test_indices))
        for i in range(len(test_indices)):
            auc, power = _roc_auc(mat1[i, :], mat2[i, :])
            aucs[i] = auc
            powers[i] = power
        # Counts past 709 overflow expm1, and Inf - Inf is NaN, as in R.
        with np.errstate(over="ignore", invalid="ignore"):
            avg_diff = _exp_mean(mat1) - _exp_mean(mat2)
        roc_res = pd.DataFrame(
            {
                "myAUC": aucs,
                "avg_diff": avg_diff,
                "power": powers,
                fc_col: avg_fc,
                "pct.1": pct1,
                "pct.2": pct2,
            },
            index=tested_names,
        )
        if only_pos:
            roc_res = roc_res[roc_res[fc_col] > 0]
        # Seurat: `order(-power, -myAUC)`.
        order = np.lexsort((-roc_res["myAUC"].to_numpy(float), -roc_res["power"].to_numpy(float)))
        return roc_res.iloc[order]

    if not feat_mask[fc_rows].any():
        return pd.DataFrame(
            columns=["p_val", fc_col, "pct.1", "pct.2", "p_val_adj"]
            + (["p_val_adj_bh"] if by_sample else [])
        )

    # ---- p-value-based tests -------------------------------------------------
    p_vals = np.ones(len(test_indices))

    if test_use == "wilcox":
        for i in range(len(test_indices)):
            x1 = mat1[i, :]
            x2 = mat2[i, :]
            if x1.sum() == 0 and x2.sum() == 0:
                p_vals[i] = 1.0
            else:
                p_vals[i] = _presto_wilcox_pvalue(x1, x2)
    elif test_use == "t":
        from scipy.stats import ttest_ind

        from ._tails import t_two_sided
        constant = []
        for i in range(len(test_indices)):
            x1 = mat1[i, :]
            x2 = mat2[i, :]
            if np.ptp(x1) == 0 and np.ptp(x2) == 0:
                if x1[0] != x2[0]:
                    p_vals[i] = 0.0         # t is infinite
                    constant.append(tested_names[i])
                continue
            test = ttest_ind(x1, x2, equal_var=False)
            p = float(test.pvalue)
            if p < 1e-300:
                p = t_two_sided(float(test.statistic), _welch_df(x1, x2))
            p_vals[i] = p if not np.isnan(p) else 1.0
        if constant:
            shown = ", ".join(constant[:5]) + (", ..." if len(constant) > 5 else "")
            warnings.warn(
                f"The t test gives p = 0 to {len(constant)} of the {len(test_indices)} genes "
                f"tested ({shown}): one value in every cell of group 1 and another in every "
                "cell of group 2, so there is no spread to judge the difference by. Seurat "
                "stops with 'data are essentially constant'. test_use='wilcox' takes the "
                "group sizes into account.",
                UserWarning, stacklevel=2,
            )
    elif test_use == "bimod":
        for i in range(len(test_indices)):
            p_vals[i] = _bimod_pvalue(mat1[i, :], mat2[i, :])
    elif test_use == "LR":
        group = np.concatenate([np.ones(n1), np.zeros(n2)])[fitted]
        for i in range(len(test_indices)):
            expr = np.concatenate([mat1[i, :], mat2[i, :]])[fitted]
            p_vals[i] = _lr_pvalue(expr, group, latent)
    elif test_use == "mast":
        # Every gene that passed the filters at once: they share a variance prior.
        from ._mast import hurdle_pvalues

        p_vals = hurdle_pvalues(mat1, mat2, latent)
    elif test_use in ("negbinom", "poisson"):
        # Seurat's two GLMDETest families. Both run on counts, which is the
        # tested layer for them (`_COUNT_TESTS`), so `mat1`/`mat2` are counts.
        group = np.concatenate([np.ones(n1), np.zeros(n2)])
        glm_test = _negbinom_pvalue if test_use == "negbinom" else _poisson_pvalue
        for i in range(len(test_indices)):
            cnts = np.concatenate([mat1[i, :], mat2[i, :]])
            p_vals[i] = glm_test(cnts, group, latent, min_cells_feature)
    elif test_use == "deseq2":
        # `data` is the counts layer (`_COUNT_TESTS`), its columns already
        # found by name.
        raw_p = _deseq2_pvalues(
            seurat, data, idx_1 + idx_2, cells_1, cells_2, sample_col,
            feature_names, test_indices,
        )
        p_vals = np.where(np.isnan(raw_p), 1.0, raw_p)
    else:
        raise ValueError(
            f"Unsupported test_use: {test_use!r}. Use 'wilcox', 't', 'bimod', "
            "'LR', 'negbinom', 'poisson', 'mast', 'deseq2', or 'roc'."
        )

    # Bonferroni correction, as Seurat's: over the tested layer's genes.
    n_total = len(feature_names)
    p_val_adj = np.minimum(p_vals * n_total, 1.0)

    results = pd.DataFrame(
        {
            "p_val": p_vals,
            fc_col: avg_fc,
            "pct.1": pct1,
            "pct.2": pct2,
            "p_val_adj": p_val_adj,
        },
        index=tested_names,
    )
    if by_sample:
        wanted = feat_mask[fc_rows]
        results = results[wanted].assign(p_val_adj_bh=_benjamini_hochberg(raw_p[wanted]))

    if only_pos:
        results = results[results[fc_col] > 0]

    return _order_like_seurat(results)


def find_all_markers(
    seurat,
    assay: Optional[str] = None,
    layer: Optional[str] = None,
    test_use: str = "wilcox",
    only_pos: bool = False,
    min_pct: float = 0.01,
    logfc_threshold: float = 0.1,
    sample_col: Optional[str] = None,
    max_cells_per_ident: Optional[int] = None,
    random_seed: int = 1,
    return_thresh: float = 1e-2,
    fc_layer: str = "data",
    recorrect_umi: bool = True,
    min_cells_group: int = 3,
    group_by: str | None = None,
    features: str | list[str] | None = None,
    latent_vars: str | list[str] | None = None,
    min_diff_pct: float = -float("inf"),
    min_cells_feature: int = 3,
) -> pd.DataFrame:
    """Find marker genes for each cluster vs all others.

    Mirrors R's FindAllMarkers(pbmc, only.pos = TRUE).

    Returns a single DataFrame with an extra 'cluster' column, the clusters in the
    order of the identity levels, as in the plots. ``layer`` and
    ``fc_layer`` are passed to :func:`find_markers`: the fold change and the
    percentages come from ``fc_layer`` (``data``), whichever layer is tested.
    On a layer that holds only some genes (``layer="scale.data"``), only those
    genes are tested, and for ``wilcox`` no fold-change filter runs, as in
    Seurat 6.0.1's FindAllMarkers with presto. One difference is left: with CLR
    or RC data and ``fc_layer="scale.data"``, FindAllMarkers' fast path takes
    plain means where truecell, like FindMarkers, follows the normalisation.

    ``return_thresh`` is Seurat's ``return.thresh``: only genes with
    ``p_val < return_thresh`` are returned (for ``test_use="roc"``, which has no
    p-value, only genes with ``myAUC > return_thresh`` or
    ``myAUC < 1 - return_thresh``). Pass ``None`` for the unfiltered
    table. Without it truecell returned every gene that survived the pct and
    logfc pre-filters, including plainly non-significant ones: on PBMC 3k that
    was 3,036 rows against Seurat's 3,446 spread over one fewer cluster, and on
    the two clusters whose membership matched Seurat exactly the filtered table
    reproduces Seurat's gene set exactly (151 and 242 genes).

    When the layer or the SCT models stop :func:`find_markers` (a missing ``data``
    layer, a merge without ``prep_sct_find_markers``), no cluster is tested: the
    table is empty and the warnings give the reason, as in Seurat.
    ``recorrect_umi`` is as in :func:`find_markers`. So is ``sample_col``: with
    'deseq2' the table also has ``p_val_adj_bh``, corrected within each cluster.

    ``group_by`` finds the markers of each group of a metadata column instead of each
    identity; the identities stay as they are. ``features``, ``latent_vars``,
    ``min_diff_pct`` and ``min_cells_feature`` are as in :func:`find_markers`, for every
    cluster. With ``latent_vars`` a cluster whose cells the covariates pick out by
    themselves, such as one found in a single batch that has no other, is not tested.

    Cells without an identity are among the others of every cluster, as they are for
    Seurat's ``FindMarkers``. Seurat's ``FindAllMarkers`` leaves them out of the
    ``wilcox`` test but not of the fold changes, and stops with the other tests.

    A ``test_use`` truecell does not have stops before any cluster is tested.
    A cluster with fewer than ``min_cells_group`` cells, or with fewer than that
    outside it, is not tested either. A cluster whose test fails (a ``ValueError`` from :func:`find_markers`) is
    left out with a ``RuntimeWarning`` naming it and the reason, as Seurat
    warns "When testing A versus all"; other errors are raised. An empty table
    warns "No DE genes identified", as Seurat's does.

    Within each cluster, rows follow Seurat 5.5.1's
    ``order(p_val, -abs(pct.1 - pct.2))``, which is how :func:`find_markers`
    returns them. The tie-break matters: Wilcoxon p-values tie at 0 for the
    strongest markers, so without it "the top 10 markers" depends on incoming row
    order. It used to be descending ``avg_log2FC`` here, older Seurat's
    ``-gde[, 2]``; on a full tie Seurat 5 keeps feature order instead.

    With ``test_use="roc"``, Seurat swaps the default ``return.thresh`` of 0.01,
    which means nothing for an AUC, for 0.7 before filtering, so only genes with
    ``myAUC`` above 0.7 or below 0.3 come back. It tests the value, not whether
    it was passed, so an explicit 0.01 is swapped too; truecell does the same.
    """
    _check_test_use(test_use)
    _check_fc_layer(seurat, assay, fc_layer, test_use)
    seurat = _regrouped(seurat, group_by, None, "find_all_markers")
    # Seurat's sort(unique(Idents(object))): the order of the levels.
    clusters = group_order(set(ident_labels(seurat.idents)) - {None},
                           ident_names(seurat.idents.categories))
    _cells_held(seurat, assay or seurat.active_assay)
    not_tested: list[tuple[str, str]] = []
    all_results = []
    _warn_sample_col_ignored(test_use, sample_col)
    _warn_unused(test_use, latent_vars, min_cells_feature)
    if test_use != "deseq2":
        sample_col = None                   # warned once here, not once per cluster
    if test_use not in _LATENT_TESTS:
        latent_vars = None
    if test_use not in ("negbinom", "poisson"):
        min_cells_feature = _GLM_MIN_CELLS

    # FindAllMarkers on a layer that holds only some genes (scale.data, as a
    # rule): Seurat 6.0.1's presto path, which the default `wilcox` takes, tests
    # only the genes that layer holds and runs no fold-change filter on
    # scale.data. Restricting `features` here matches that without a warning per
    # cluster. (Seurat's other tests go through FindMarkers and stop with
    # "subscript out of bounds"; truecell tests the layer's genes for them too.)
    assay_obj = seurat.assays[assay or seurat.active_assay]
    test_layer = "counts" if test_use in _COUNT_TESTS else layer or "data"
    held = None
    if _has_layer(assay_obj, test_layer):          # else find_markers says it is missing
        tested = _get_expression_matrix(assay_obj, test_layer, "find_all_markers")[1]
        held = None if len(tested) == len(assay_obj.features()) else list(tested)
    if features is not None:
        asked = name_list(features)
        in_layer = set(asked if held is None else held)
        held = [f for f in asked if f in in_layer] or asked     # none: find_markers says so
        if len(held) < len(asked):                  # once here, not once per cluster
            absent = [f for f in asked if f not in in_layer]
            warnings.warn(
                f"{len(absent)} of the {len(asked)} features are not in the {test_layer!r} layer "
                f"tested and are left out: {', '.join(absent[:5])}"
                f"{', ...' if len(absent) > 5 else ''}.", UserWarning, stacklevel=2)
    threshold = (0.0 if test_use == "wilcox" and _is_scale_layer(layer)
                 else logfc_threshold)

    for cluster in clusters:
        try:
            df = find_markers(
                seurat,
                ident_1=cluster,
                ident_2=None,
                assay=assay,
                layer=layer,
                test_use=test_use,
                only_pos=only_pos,
                min_pct=min_pct,
                logfc_threshold=threshold,
                features=held,
                sample_col=sample_col,
                max_cells_per_ident=max_cells_per_ident,
                random_seed=random_seed,
                fc_layer=fc_layer,
                recorrect_umi=recorrect_umi,
                min_cells_group=min_cells_group,
                latent_vars=latent_vars,
                min_diff_pct=min_diff_pct,
                min_cells_feature=min_cells_feature,
            )
            if len(df) > 0:
                df = df.copy()
                df["cluster"] = cluster
                df["gene"] = df.index
                all_results.append(df)
        except ValueError as e:
            # Seurat's FindAllMarkers catches each cluster's error and reports
            # it once the loop is done; a print could not be caught or tested.
            not_tested.append((cluster, str(e)))

    fc_col = "avg_diff" if _is_scale_layer(fc_layer) else "avg_log2FC"
    adjusted = ["p_val_adj"]
    if test_use == "deseq2" and sample_col is not None:
        adjusted.append("p_val_adj_bh")
    if not all_results:
        _warn_not_tested(not_tested, empty=True)
        return pd.DataFrame(
            columns=["p_val", fc_col, "pct.1", "pct.2", *adjusted, "cluster", "gene"]
        )

    # Clusters in the order visited, each already in Seurat's row order from
    # find_markers: what FindAllMarkers' rbind produces. Sorting again here used
    # to replace that order with a different tie-break.
    combined = pd.concat(all_results, axis=0)
    if return_thresh is not None:
        if test_use == "roc":
            # ROC has no p-value, so Seurat filters on myAUC, swapping its default
            # threshold of 0.01 for 0.7 first.
            thresh = 0.7 if return_thresh == 0.01 else return_thresh
            auc = combined["myAUC"]
            combined = combined[(auc > thresh) | (auc < 1 - thresh)]
        else:
            combined = combined[combined["p_val"] < return_thresh]
    _warn_not_tested(not_tested, empty=combined.empty)
    if test_use == "roc":
        cols = ["cluster", "gene", "myAUC", "avg_diff", "power", "avg_log2FC",
                "pct.1", "pct.2"]
        return combined[[c for c in cols if c in combined.columns]]
    return combined[["cluster", "gene", "p_val", fc_col, "pct.1", "pct.2", *adjusted]]


def _warn_sample_col_ignored(test_use: str, sample_col: str | None) -> None:
    """Say so when ``sample_col`` is given to a test that does not use it (#430)."""
    if sample_col is not None and test_use != "deseq2":
        warnings.warn(
            f"sample_col is only used by the test 'deseq2'. {test_use!r} ignores it: "
            "every cell counts as a replicate in these results, not every sample.",
            UserWarning, stacklevel=3,
        )


def _warn_not_tested(not_tested: list[tuple[str, str]], empty: bool) -> None:
    """Seurat's ``.FindAllMarkersBuildTable`` warnings, in its order: "No DE
    genes identified" for an empty table, then one per cluster not tested.
    (Seurat skips both when ``only.pos = TRUE`` leaves rows; truecell does not.)"""
    if empty:
        warnings.warn("No DE genes identified", RuntimeWarning, stacklevel=3)
    for cluster, message in not_tested:
        warnings.warn(
            f"The test was not performed when testing {cluster} versus all: "
            f"{message}", RuntimeWarning, stacklevel=3)


def _minimump(p: np.ndarray) -> np.ndarray:
    """Tippett's minimum p of each row, ``metap::minimump``: 1 - (1 - min)^k over
    the row's k p-values, written so that a tiny minimum is not rounded away."""
    k = (~np.isnan(p)).sum(axis=1)
    smallest = np.where(np.isnan(p), np.inf, p).min(axis=1, initial=1.0)
    with np.errstate(divide="ignore"):          # log1p(-1), where the answer is 1
        return -np.expm1(k * np.log1p(-smallest))


def _sumlog(p: np.ndarray) -> np.ndarray:
    """Fisher's method on each row, ``metap::sumlog``: -2 * sum(log(p)) against a
    chi-squared with 2k degrees of freedom. metap leaves zeros out, which would
    rank a gene last for being too significant; here they give 0."""
    from scipy.stats import chi2

    k = (~np.isnan(p)).sum(axis=1)
    with np.errstate(divide="ignore"):          # log(0), where the answer is 0
        return chi2.sf(-2.0 * np.nansum(np.log(p), axis=1), 2 * k)


# How find_conserved_markers combines the levels' p-values, by metap's names, which
# Seurat puts in the column name.
_META_METHODS = {"minimump": _minimump, "sumlog": _sumlog}


def _combine_pvalues(p: np.ndarray, method: str) -> np.ndarray:
    """Combine each row of ``p`` (genes × levels). As in Seurat and metap, a NaN is
    left out, and a gene with fewer than two p-values gets NaN."""
    enough = (~np.isnan(p)).sum(axis=1) >= 2
    out = np.full(len(p), np.nan)
    out[enough] = _META_METHODS[method](p[enough])
    return out


def find_conserved_markers(
    seurat,
    ident_1: str | float | list[Any],
    grouping_var: str,
    ident_2: str | float | list[Any] | None = None,
    assay: Optional[str] = None,
    layer: Optional[str] = None,
    test_use: str = "wilcox",
    only_pos: bool = False,
    min_pct: float = 0.01,
    logfc_threshold: float = 0.1,
    features: str | list[str] | None = None,
    fc_layer: str = "data",
    meta_method: str = "minimump",
    recorrect_umi: bool = True,
    min_cells_group: int = 3,
    latent_vars: str | list[str] | None = None,
    max_cells_per_ident: int | None = None,
    random_seed: int = 1,
    min_diff_pct: float = -float("inf"),
    min_cells_feature: int = 3,
) -> pd.DataFrame:
    """Find markers conserved across the levels of a grouping variable.

    Mirrors R's ``FindConservedMarkers(obj, ident.1, grouping.var = "stim")``:
    runs :func:`find_markers` for ``ident_1`` vs ``ident_2`` independently within
    each level of ``grouping_var``, keeps only genes detected as markers in
    *every* level tested, and combines their per-level p-values with
    ``meta_method``.

    Every argument not listed below is forwarded verbatim to
    :func:`find_markers`, except that the layers and the SCT models
    (``recorrect_umi``) are checked once, on the whole assay, as in Seurat.

    Parameters
    ----------
    ident_1      : cluster label(s) for group 1, as text or numbers.
    grouping_var : metadata column whose levels define the independent
                   comparisons (e.g. condition, batch, donor).
    ident_2      : cluster label(s) for group 2 (None = all other cells).
    meta_method  : how the per-level p-values are combined, by the name of the
                   function in R's metap package (Seurat's ``meta.method``).
                   ``"minimump"``, Seurat's default, is Tippett's method:
                   ``1 - (1 - p)**k`` for the smallest ``p`` of ``k`` levels. It is
                   small when *any* level is significant, so read ``max_pval`` too.
                   ``"sumlog"`` is Fisher's method. Not used by
                   ``test_use="roc"``, which has no p-values.

    Returns
    -------
    DataFrame indexed by gene with, for each level ``g``, the columns
    ``{g}_p_val, {g}_avg_log2FC, {g}_pct.1, {g}_pct.2, {g}_p_val_adj`` (with
    ``{g}_avg_diff`` for ``fc_layer="scale.data"``) plus
    ``max_pval`` (worst per-level p-value) and the combined p-value,
    ``minimump_p_val`` or ``sumlog_p_val`` after ``meta_method``, by which the
    rows are sorted. ``test_use="roc"`` has ``min_power``, the lowest per-level
    power, instead of the last two, and is sorted by it, largest first. That is
    truecell's addition: Seurat warns, and returns the per-level columns unsorted.

    Only genes that are markers in all levels tested are returned. When no gene
    passes the filters in one of them, nothing is conserved: the table has no
    rows, and a warning names the level. A level that cannot be tested, such as one
    without one of the clusters in ``ident_1`` or ``ident_2``, or with fewer than
    ``min_cells_group`` cells on either side, is skipped with a
    warning (Seurat stops when it is the second side that is too small); a cluster that no cell of the object has is an error. When that leaves a single
    level, its markers come back as :func:`find_markers` gives them, with a
    warning and without the summary columns, as in Seurat. Cells with no value in
    ``grouping_var`` are left out, with a warning.

    As in Seurat, the levels are tested smallest first (fewest cells; ties in
    the values' sorted order, or category order for a categorical), and their
    columns come in that order. Genes with equal combined p-values keep their
    order in the first level's markers.

    The two methods are written from their definitions; ``minimump`` is checked against
    metap's own, through Seurat 6.0.1's ``FindConservedMarkers``, and ``sumlog`` against
    the same formula passed as ``meta.method``.
    A p-value of exactly 0 gives a ``sumlog_p_val`` of 0; metap's own ``sumlog``
    leaves zeros out.
    """
    _check_test_use(test_use)
    if meta_method not in _META_METHODS:
        raise ValueError(
            f"Unsupported meta_method: {meta_method!r}. Use 'minimump' (Tippett's "
            "minimum p, Seurat's default) or 'sumlog' (Fisher's method)."
        )
    _check_fc_layer(seurat, assay, fc_layer, test_use)
    _warn_unused(test_use, latent_vars, min_cells_feature)      # once, not once per level
    if test_use not in _LATENT_TESTS:
        latent_vars = None
    if test_use not in ("negbinom", "poisson"):
        min_cells_feature = _GLM_MIN_CELLS
    if grouping_var not in seurat.meta_data.columns:
        raise KeyError(
            f"grouping_var {grouping_var!r} not found in meta_data "
            f"(columns: {list(seurat.meta_data.columns)})."
        )

    _cells_held(seurat, assay or seurat.active_assay)
    cells = seurat.cell_names()
    raw_group = seurat.meta_data.loc[cells, grouping_var]
    # A cell with no value is in no level. Seurat drops these cells too, but then
    # pairs the values left with the wrong cells' identities.
    has_value = raw_group.notna().to_numpy()
    if not has_value.all():
        warnings.warn(
            f"Leaving out {int((~has_value).sum())} cells with no {grouping_var!r} value",
            RuntimeWarning, stacklevel=2,
        )
        cells = [c for c, keep in zip(cells, has_value) if keep]
        raw_group = raw_group[has_value]
    group_of = pd.Series(named_values(raw_group), index=raw_group.index)
    # Seurat's levels.split is names(sort(table(var))): the smallest level first,
    # ties in the table's own order (factor levels, else sorted). R's sort is
    # stable, and so is Python's.
    present = set(group_of)
    if isinstance(raw_group.dtype, pd.CategoricalDtype):
        base = list(dict.fromkeys(
            c for c in ident_names(raw_group.cat.categories) if c in present))
    else:
        # R's table() sorts the column's own values, so numbers go in number order.
        values = list(dict.fromkeys(raw_group))
        try:
            values = sorted(values)
        except TypeError:                       # mixed types have no order of their own
            values = sorted(values, key=str)
        base = list(dict.fromkeys(ident_name(v) for v in values))
    size = group_of.value_counts()
    levels = sorted(base, key=lambda lv: int(size[lv]))

    # Checked once, on the whole assay as Seurat does: a level's cells alone may
    # hold a single SCT model, or other medians.
    assay_obj = seurat.assays[assay or seurat.active_assay]
    _check_sct_depths(assay_obj, recorrect_umi)
    _check_layers_present(assay_obj, assay or seurat.active_assay, test_use, layer, fc_layer)

    names_1 = ident_names(ident_1)
    names_2 = ident_names(ident_2) if ident_2 is not None else []
    names = names_1 + names_2
    ident_of = dict(zip(seurat.cell_names(), ident_labels(seurat.idents)))
    message = unknown_idents_message(names, set(ident_of.values()))
    if message:
        raise ValueError(message)
    _check_groups_apart(names_1, names_2)

    view = copy.copy(seurat)
    view.active_assay = assay or seurat.active_assay
    held = set(assay_obj.cells())
    per_level: dict[str, pd.DataFrame] = {}
    for level in levels:
        level_cells = [c for c, g in zip(cells, group_of) if g == level]
        here = {ident_of[c] for c in level_cells}
        absent = [n for n in dict.fromkeys(names) if n not in here]
        if absent:
            warnings.warn(
                f"Skipping {grouping_var}={level!r}: it has no cells with ident "
                f"{', '.join(absent)}", RuntimeWarning, stacklevel=2
            )
            continue
        if held.isdisjoint(level_cells):
            warnings.warn(
                f"Skipping {grouping_var}={level!r}: No cells with ident {names[0]} in "
                f"assay {view.active_assay!r}", RuntimeWarning, stacklevel=2
            )
            continue
        sub = view.subset(cells=level_cells)
        try:
            df = find_markers(
                sub,
                ident_1=ident_1,
                ident_2=ident_2,
                assay=assay,
                layer=layer,
                test_use=test_use,
                only_pos=only_pos,
                min_pct=min_pct,
                logfc_threshold=logfc_threshold,
                features=features,
                fc_layer=fc_layer,
                recorrect_umi=False,
                min_cells_group=min_cells_group,
                latent_vars=latent_vars,
                max_cells_per_ident=max_cells_per_ident,
                random_seed=random_seed,
                min_diff_pct=min_diff_pct,
                min_cells_feature=min_cells_feature,
            )
        except ValueError as e:
            warnings.warn(
                f"Skipping {grouping_var}={level!r}: {e}", RuntimeWarning, stacklevel=2
            )
            continue
        per_level[level] = df

    if not per_level:
        raise ValueError(
            f"No level of {grouping_var!r} could be tested for the requested comparison."
        )
    empty = [level for level, df in per_level.items() if df.empty]
    if empty:
        warnings.warn(
            f"No genes pass the filters in {grouping_var}="
            f"{', '.join(repr(level) for level in empty)}, so no marker is conserved "
            "in every level; returning an empty table",
            RuntimeWarning, stacklevel=2,
        )

    # Genes must be markers in every level tested. As Seurat's
    # Reduce(intersect, ...), they keep the first level's order (its markers'
    # order), so the stable sorts below leave tied genes in that order.
    used = list(per_level)
    common = set.intersection(*(set(df.index) for df in per_level.values()))
    genes = [g for g in per_level[used[0]].index if g in common]

    cols: dict[str, pd.Series] = {}
    for level in used:
        df = per_level[level].loc[genes]
        for c in df.columns:
            cols[f"{level}_{c}"] = df[c]
    result = pd.DataFrame(cols, index=genes)

    if len(used) == 1:
        # Nothing to combine: Seurat warns and returns the level's own table.
        warnings.warn(
            f"Only a single level of {grouping_var!r} was tested ({used[0]!r})",
            RuntimeWarning, stacklevel=2,
        )
        return result

    if test_use == "roc":
        # ROC has no p-value; conservation is summarised by the min power.
        power_cols = [f"{level}_power" for level in used]
        result["min_power"] = result[power_cols].min(axis=1)
        return result.sort_values("min_power", ascending=False, kind="stable")

    # R's max() gives NA when a level's p-value is NA.
    pvals = result[[f"{level}_p_val" for level in used]].to_numpy(dtype=float)
    combined = f"{meta_method}_p_val"
    result["max_pval"] = pvals.max(axis=1)
    result[combined] = _combine_pvalues(pvals, meta_method)
    return result.sort_values(combined, kind="stable")


def _deseq2_pvalues(
    seurat,
    counts_mat,
    columns: list[int],
    cells_1: list[str],
    cells_2: list[str],
    sample_col: Optional[str],
    feature_names: list[str],
    test_indices: np.ndarray,
) -> np.ndarray:
    """p-values from Seurat's DESeq2 test (``test.use = "DESeq2"``).

    With ``sample_col=None`` every cell is a replicate, which is what Seurat's
    ``DESeq2DETest`` does with the columns it is given. With ``sample_col``, the
    counts are first summed per (group, sample), and those profiles are tested the
    same way. Either way the test is :func:`truecell._deseq2.wald_pvalues`: DESeq2's
    size factors, local dispersion trend and Wald test, with no outlier refit. A
    gene R would give an NA p-value, a Cook's outlier or a gene with no counts,
    is NaN here. :func:`find_markers` reports it as 1, as it does every gene it
    cannot test.

    ``counts_mat`` is the counts layer :func:`find_markers` tests, and
    ``columns`` its columns for ``cells_1`` then ``cells_2``, found by name there.
    """
    try:
        import pydeseq2  # noqa: F401
    except ImportError as e:  # pragma: no cover - exercised only without the dep
        raise ImportError(
            "test_use='deseq2' requires pydeseq2. Install with "
            "`pip install truecell[deseq2]`."
        ) from e
    from . import _deseq2

    cells = list(cells_1) + list(cells_2)
    if sp.issparse(counts_mat) or is_lazy(counts_mat):
        sub = _dense_rows(counts_mat[:, columns], test_indices)
    else:
        sub = np.asarray(counts_mat)[np.ix_(test_indices, np.asarray(columns))]
    genes = [feature_names[i] for i in test_indices]     # the rows of `sub`
    in_group1 = np.arange(len(cells)) < len(cells_1)

    if sample_col is None:
        fractional = (sub != np.rint(sub)).any(axis=1)
        if fractional.any():
            raise ValueError(
                f"DESeq2 needs whole counts, and {int(fractional.sum())} of the {len(genes)} "
                f"genes tested have other values in the counts layer, {genes[fractional.argmax()]!r} "
                "for one. (DESeq2 stops too: \"some values in assay are not integers\".) Round "
                "them, or pass sample_col, which sums each sample's counts before rounding."
            )
        counts = pd.DataFrame(sub.T.astype(np.int64), index=cells, columns=genes)
        group1 = in_group1
    else:
        samples = seurat.meta_data[sample_col].astype(str)
        keys = [("group1" if g1 else "group2", samples[c]) for c, g1 in zip(cells, in_group1)]
        profiles = list(dict.fromkeys(keys))
        row_of = {key: i for i, key in enumerate(profiles)}
        summed = np.zeros((len(profiles), len(genes)))
        for col, key in enumerate(keys):
            summed[row_of[key]] += sub[:, col]
        # Rounded once summed: rounding each cell first turns a corrected count of
        # 0.45 into 0, and a donor's total with it.
        summed = np.rint(summed).astype(np.int64)
        group1 = np.array([key[0] == "group1" for key in profiles])
        n1, n2 = int(group1.sum()), int((~group1).sum())
        if n1 < 2 or n2 < 2:
            warnings.warn(
                f"DESeq2 pseudobulk has {n1} vs {n2} replicate(s) in {sample_col!r}; "
                "dispersion estimates are unreliable without ≥2 replicates per group.",
                RuntimeWarning,
                stacklevel=3,
            )
        counts = pd.DataFrame(summed, index=[f"{g}::{s}" for g, s in profiles], columns=genes)

    return _deseq2.wald_pvalues(counts, group1).to_numpy(dtype=float)


def _benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """R's ``p.adjust(p, "BH")``: a NaN is not counted as a test. It comes back as 1,
    as :func:`find_markers` reports its p-value."""
    from scipy.stats import false_discovery_control

    out = np.ones(len(p))
    tested = ~np.isnan(p)
    if tested.any():
        out[tested] = false_discovery_control(p[tested], method="bh")
    return out


# ------------------------------------------------------------------
# Helper
# ------------------------------------------------------------------

def _check_layers_present(assay_obj, assay_name: str, test_use: str, layer: str | None,
                          fc_layer: str) -> None:
    """Stop when the layer tested, or the fold change's, is missing or split.

    Raw counts are not to be tested as if they were log values. Seurat finds the
    layer empty and stops.
    """
    from .assay5 import Assay5

    tested = "counts" if test_use in _COUNT_TESTS else layer or "data"
    for asked in dict.fromkeys((tested, fc_layer)):
        name = "scale.data" if _is_scale_layer(asked) else asked
        if _has_layer(assay_obj, name):
            continue
        if isinstance(assay_obj, Assay5):
            if any(assay_obj._stem_of(key) == name for key in assay_obj.layers):
                raise ValueError(
                    f"{name} layers are not joined. Join them first: obj.assays[{assay_name!r}] "
                    f"= obj.assays[{assay_name!r}].join_layers()."
                )
        elif name == "data" and _has_layer(assay_obj, "counts"):
            continue              # CreateAssayObject starts `data` as a copy of counts
        remedy = {
            "data": f" Run normalize_data(obj, assay={assay_name!r}) first. To compare the raw counts instead, "
                    "pass layer='counts' and fc_layer='counts'. If the counts layer "
                    "already holds log-normalised values, as an AnnData's X often does, "
                    "store them as the data layer with set_layer_data('data', ...).",
            "scale.data": f" Run scale_data(obj, assay={assay_name!r}) first.",
        }.get(name, "")
        raise ValueError(f"Layer {name!r} is empty in assay {assay_name!r}.{remedy}")


def _check_sct_depths(assay_obj, recorrect_umi: bool) -> None:
    """Seurat's ``ValidateSCTFindMarkers``: an assay with several SCT models must
    have every one's counts corrected to the lowest median depth among them."""
    from .assay5 import DROPPED_SCT_MODELS

    models = (getattr(assay_obj, "misc", None) or {}).get("SCTModel.list") or {}
    dropped = (getattr(assay_obj, "misc", None) or {}).get(DROPPED_SCT_MODELS) or {}
    if not recorrect_umi or len(models) + len(dropped) <= 1:
        return
    if dropped:
        raise ValueError(
            f"The assay had {len(models) + len(dropped)} SCT models and lost "
            f"{', '.join(map(repr, dropped))} when it was read from a file, so whether its "
            "counts are on one scale is not known. Run sctransform() again from the raw "
            "counts, or pass `recorrect_umi=False` to use the counts as they are."
        )
    stored = [model.get("median_umi") for model in models.values()]
    if any(depth is None for depth in stored):
        raise ValueError(
            "SCT assay does not contain median UMI information. Run "
            "`prep_sct_find_markers()` before running `find_markers()` or invoke "
            "`find_markers(recorrect_umi=False)`."
        )
    lowest = min(float(np.median(model["cell_attributes"]["umi"])) for model in models.values())
    if any(float(depth) != lowest for depth in stored):
        raise ValueError(
            "Object contains multiple models with unequal library sizes. Run "
            "`prep_sct_find_markers()` before running `find_markers()`. (For a subset of "
            "an object that was prepared, `recorrect_umi=False` keeps its counts.)"
        )


def _layer_aliases(layer: Optional[str]) -> tuple[str, ...]:
    """The spellings a layer name can arrive as.

    Seurat's layer is ``scale.data`` and the Python API argument is
    ``scale_data``; both reach here, and the Assay5 layer dict is keyed with the
    dotted form. Matching only one spelling means the other misses the dict, and
    a layer that is there is reported missing.
    """
    if layer is None:
        return ()
    if layer in ("scale_data", "scale.data"):
        return ("scale.data", "scale_data")
    return (layer,)


def _cells_held(seurat, assay_name: str) -> set[str]:
    """The object's cells that an assay holds; none at all is an error.

    An assay made without ``cell_names`` names its cells ``cell_0``, ..., and a
    metadata table put back without its index names the object's 0, 1, .... The
    two cannot be told apart from an assay of other cells, so neither is read by
    position.
    """
    names, object_names = seurat.assays[assay_name].cells(), seurat.cell_names()
    held = set(names) & set(object_names)
    if not held and names and object_names:
        # .item(): a name from a NumPy array would print as np.str_('cell_0').
        first, other = (n.item() if isinstance(n, np.generic) else n
                        for n in (names[0], object_names[0]))
        raise ValueError(
            f"No cell of assay {assay_name!r} is in the object: the assay names its "
            f"cells {first!r}, ... and the object {other!r}, .... Create "
            "the assay with the object's cell names (cell_names=), and keep them as "
            "the metadata's index."
        )
    return held


def _columns_of(cells: list[str], layer_cells: list[str], what: str) -> list[int]:
    """Where ``cells`` are among a layer's columns, which ``layer_cells`` name.

    A layer may hold fewer cells than its assay. Testing the ones it has would
    give a result for other groups than those asked for, so this raises, as
    Seurat stops with "subscript out of bounds".
    """
    at = {c: i for i, c in enumerate(layer_cells)}
    absent = [c for c in cells if c not in at]
    if absent:
        raise ValueError(
            f"{len(absent)} of the {len(cells)} cells compared are not in the {what} "
            f"({', '.join(map(str, absent[:3]))}{', ...' if len(absent) > 3 else ''}), "
            f"which covers {len(at)} cells of the assay."
        )
    return [at[c] for c in cells]


def _get_expression_matrix(assay_obj, layer: Optional[str], needed_by: str = "This call",
                           assay: str | None = None):
    """Return (matrix features×cells, feature_names) of one layer.

    The names returned are the **layer's own**, not the assay's. Only
    ``scale.data`` holds a subset — ``scale_data()`` defaults to the variable
    features, as R's ``ScaleData`` does — so handing back the full assay feature
    list alongside a matrix a fraction of its height mislabels every row. That is
    the defect fixed in ``reduction.py`` under #66; this function had the same
    one, reachable through ``find_markers(layer=...)`` and the two aggregation
    functions.
    """
    mat, feature_names, _ = _get_expression_layer(assay_obj, layer, needed_by, assay)
    return mat, feature_names


def _get_expression_layer(assay_obj, layer: str | None, needed_by: str = "This call",
                          assay: str | None = None):
    """:func:`_get_expression_matrix`, plus the layer's own cell names.

    For callers that find columns by cell. An object's ``cell_names()`` name its
    metadata rows, which is not the same list as a layer's columns once the two
    have drifted apart, and a column found by position in one then reads another
    cell in the other.

    A missing layer raises, naming ``needed_by``: this used to read ``data``, then
    ``counts``, in its place (#289).
    """
    from ._layers import layer_names
    from .assay5 import read_layer

    name, mat = read_layer(assay_obj, layer, needed_by, assay)
    features, cells = layer_names(assay_obj, name)
    return mat, features, cells
