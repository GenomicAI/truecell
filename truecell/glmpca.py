"""GLM-PCA — dimensionality reduction on raw counts.

Mirrors R's ``RunGLMPCA`` (SeuratWrappers → the `glmpca` package), following
Townes et al. (2019), *Feature selection and dimension reduction for single-cell
RNA-seq based on a multinomial model*.

The usual pipeline log-normalises counts and then runs PCA, which quietly assumes
the transformed data is Gaussian with constant variance. Counts are not: a gene
averaging 0.1 UMIs and one averaging 100 have wildly different noise, the log
transform does not fix that, and the pseudocount you add to survive ``log(0)``
distorts exactly the low-expression genes where most of the zeros live. GLM-PCA
drops the transformation entirely and fits a low-rank model on the count scale::

    Y[g,c] ~ Poisson(μ[g,c])
    log μ[g,c] = a[g] + o[c] + Σ_l U[g,l]·V[c,l]

``a`` is a per-gene intercept, ``o`` a fixed per-cell offset (log library size, so
sequencing depth is a known quantity rather than a factor to be discovered), and
``U``/``V`` are the rank-L loadings and factors — the counterparts of PCA's
loadings and embeddings. There is no closed form, so the model is fitted by
Fisher scoring.

Two noise models are available. ``family="poisson"`` assumes the variance equals
the mean; real UMI counts are usually noisier than that (the same gene in two
copies of the same cell state still varies more than Poisson predicts), and a
handful of over-dispersed genes will otherwise dominate the fit. ``family="nb"``
swaps in a negative binomial::

    Y[g,c] ~ NB(μ[g,c], θ)      Var = μ + μ²/θ

with a single shared dispersion ``θ``: as ``θ → ∞`` the extra ``μ²/θ`` term
vanishes and NB collapses back onto Poisson. ``θ`` can be pinned or estimated from the data by
maximum likelihood alongside the factors (see ``glm_pca``'s ``theta`` /
``optimize_theta``).
"""
from __future__ import annotations

import warnings
from functools import partial
from typing import Optional

import numpy as np
import scipy.sparse as sp

from .dimreduc import DimReduc, store_reduction

FAMILIES = ("poisson", "nb")

_THETA_MIN, _THETA_MAX = 1e-2, 1e6      # keep the dispersion positive and finite

_ETA_CLIP = 30.0        # exp(30) ≈ 1e13; keeps a bad step from overflowing to inf
_EPS = 1e-10


def glm_pca(
    seurat,
    n_components: int = 10,
    features: str | list[str] | None = None,
    assay: Optional[str] = None,
    reduction_name: str = "glmpca",
    reduction_key: str = "GLMPC_",
    family: str = "poisson",
    layer: str = "counts",
    max_iter: int = 100,
    tol: float = 1e-4,
    penalty: float = 1.0,
    learning_rate: float = 0.1,
    theta: float = 100.0,
    optimize_theta: bool = True,
    seed: int = 42,
) -> None:
    """Fit a Poisson GLM-PCA and store it as a DimReduc.

    Mirrors R's ``RunGLMPCA(obj, L = 10)``. Takes **raw counts**, not normalised
    or scaled data — the whole point is to model the counts as counts. Stores
    factors as ``cell_embeddings`` and loadings as ``feature_loadings``, so
    ``find_neighbors(obj, reduction="glmpca")`` and ``run_umap`` work downstream
    exactly as they do off PCA.

    Parameters
    ----------
    n_components  : rank of the fit (L) — the number of factors
    features      : genes to use (defaults to variable features)
    assay         : assay name (defaults to active assay)
    family        : noise model — ``"poisson"`` or ``"nb"`` (negative binomial)
    layer         : layer to read counts from; one the assay lacks is an error
    max_iter      : maximum Fisher scoring iterations
    tol           : stop when a step lowers the deviance plus the ridge by less than
                    this fraction of it. A smaller ``learning_rate`` lowers it by
                    less, so it needs a smaller ``tol`` too
    penalty       : L2 ridge on U and V. U and V can trade scale freely
                    (``U·Vᵀ = (cU)·(V/c)ᵀ``); the ridge is what pins that down.
    learning_rate : initial Fisher step size. Halved on any step that fails to
                    lower the deviance plus the ridge, so this is an opening bid,
                    not a commitment.
    theta         : negative-binomial dispersion (``Var = μ + μ²/θ``). Ignored for
                    Poisson. With ``optimize_theta`` it is only the starting value;
                    otherwise it is held fixed at this number for the whole fit.
    optimize_theta: re-estimate ``θ`` by maximum likelihood between factor updates
                    (NB only). Turn off to fit at a dispersion you already trust.
                    The deviances of two rounds can only be compared then, since a
                    moving ``θ`` re-scales them.
    seed          : only used if the counts have no structure at all — the fit is
                    started deterministically from the data (see `_init_factors`)

    Notes
    -----
    What the fit lowers is the deviance plus the ridge, ``penalty`` times the sum of
    the squares of U and V. A step that raises it (or overflows) is rejected outright
    and retried at half the step size, so it falls monotonically. The deviance alone is
    kept in ``reduction.misc["deviance"]``; with a strong ridge it can rise.
    ``misc["converged"]`` says whether the fit stopped because it was done, which is when
    a step gains less than ``tol`` or none can gain anything, or because it ran out of
    iterations, which a ``RuntimeWarning`` says too: on a few thousand cells the default
    100 rounds are often not enough for ``tol``.

    With ``family="nb"`` a gene that makes up most of a cell's counts, or one in a cell
    far deeper than the others, can be given a mean far above any count, since this
    likelihood hardly minds. A ``RuntimeWarning`` names the worst one when it is more than
    10 times the largest count.

    Fitting is dense in genes × cells. Pass a few thousand variable features
    rather than the whole transcriptome, as you would to `run_pca`.
    """
    if family not in FAMILIES:
        raise NotImplementedError(
            f"family={family!r} is not implemented; use one of {list(FAMILIES)}.")

    from .markers import _get_expression_layer
    from .reduction import _default_features

    assay_name = assay or seurat.active_assay
    assay_obj = seurat.assays[assay_name]

    features = _default_features(assay_obj, features)
    Y, cells = _counts_for(assay_obj, features, layer,
                           partial(_get_expression_layer, needed_by="glm_pca", assay=assay_name))

    n_genes, n_cells = Y.shape
    n_components = min(n_components, min(n_genes, n_cells) - 1)
    if n_components < 1:
        raise ValueError(
            f"Need at least 2 genes and 2 cells to fit GLM-PCA; got "
            f"{n_genes} × {n_cells}.")

    # Library size as a fixed offset: depth is known, not something to rediscover.
    totals = Y.sum(axis=0)
    if np.any(totals <= 0):
        raise ValueError(
            "Some cells have zero total counts, so they have no library size to "
            "offset by. Filter them out first.")
    offsets = np.log(totals / totals.mean())

    if family == "poisson":
        intercept, U, V, deviance, converged = _fit_poisson(
            Y, n_components, offsets,
            max_iter=max_iter, tol=tol, penalty=penalty,
            learning_rate=learning_rate, seed=seed,
        )
        fitted_theta = np.inf
    else:                                                   # family == "nb"
        intercept, U, V, deviance, converged, fitted_theta = _fit_nb(
            Y, n_components, offsets,
            max_iter=max_iter, tol=tol, penalty=penalty,
            learning_rate=learning_rate, theta=theta,
            optimize_theta=optimize_theta, seed=seed,
        )
    if not converged:
        warnings.warn(
            f"glm_pca: the fit was still improving by more than tol after {max_iter} rounds "
            "(max_iter), so the factors can change with more. Raise max_iter.",
            RuntimeWarning, stacklevel=2)
    log_mean = intercept[:, None] + offsets[None, :] + U @ V.T
    gene, cell = np.unravel_index(np.argmax(log_mean), log_mean.shape)
    if log_mean[gene, cell] > np.log(10 * Y.max()):
        advice = ' family="poisson" is held closer to the counts.' if family == "nb" else ""
        warnings.warn(
            f"glm_pca: the fit expects {np.exp(min(log_mean[gene, cell], 700)):.2g} counts of "
            f"{features[gene]} in cell {cells[cell]}, where the largest count of any of its genes "
            f"is {Y.max():.6g}, so the factors of such cells are not to be trusted.{advice}",
            RuntimeWarning, stacklevel=2)
    loadings, factors = _orthogonalize(U, V)

    store_reduction(seurat, reduction_name, DimReduc(
        cell_embeddings=factors,
        feature_loadings=loadings,
        assay_used=assay_name,
        stdev=np.sqrt(np.var(factors, axis=0, ddof=1)),
        key=reduction_key,
        cell_names=cells,
        feature_names=list(features),
        misc={
            "glmpca_family": family,
            "deviance": deviance,
            "converged": converged,
            "intercept": intercept,
            "theta": fitted_theta,
        },
    ))


def _counts_for(assay_obj, features, layer, getter) -> tuple[np.ndarray, list[str]]:
    """The raw counts for ``features``, dense, genes × cells, and those cells.

    The cells are the layer's own, which after a merge may be only some of the
    object's.
    """
    mat, all_features, cells = getter(assay_obj, layer)
    index = {f: i for i, f in enumerate(all_features)}
    missing = [f for f in features if f not in index]
    if missing:
        raise ValueError(
            f"{len(missing)} requested feature(s) are not in the assay, "
            f"e.g. {missing[:3]}.")

    rows = [index[f] for f in features]
    Y = mat[rows, :]
    Y = Y.toarray() if sp.issparse(Y) else np.asarray(Y)
    Y = Y.astype(float)

    if not np.isfinite(Y).all():
        raise ValueError("Counts contain NaN or infinite values.")
    if Y.min() < 0:
        raise ValueError(
            f"GLM-PCA models counts with a Poisson likelihood, but layer "
            f"{layer!r} holds negative values (min {Y.min():.3g}) — this looks "
            f"like normalised or scaled data. Pass layer='counts'.")
    return Y, list(cells)


def _init_factors(Y, intercept, offsets, L, seed, target_spread: float = 0.5):
    """Start the factors from the SVD of the null model's residuals.

    ``U = V = 0`` is an exact saddle of the log-likelihood — the score for each
    block is a product with the *other* block, so at zero both vanish. Start the
    two near zero and the fit inches away from the saddle, the deviance barely
    moves on the first step, and any relative-improvement stopping rule declares
    victory on a model that has not fitted anything. (It still looks plausible:
    one step is enough to orient the factors, so cluster structure shows up in a
    plot while the deviance sits at its null value.)

    So do what Townes does instead: fit the intercept-only model, and let the
    leading singular vectors of what it *fails* to explain say where the
    structure is. Deterministic — ``seed`` is only reached if the residuals have
    no structure at all.
    """
    mu0 = np.exp(np.clip(intercept[:, None] + offsets[None, :],
                         -_ETA_CLIP, _ETA_CLIP))
    residual = (Y - mu0) / np.sqrt(mu0 + _EPS)          # Pearson scale
    residual = np.nan_to_num(residual, nan=0.0, posinf=0.0, neginf=0.0)

    k = min(L, min(residual.shape) - 1)
    exact = k >= min(residual.shape) // 2
    if not exact:
        from scipy.sparse.linalg import ArpackError, svds
        try:
            # The start svds draws itself from random_state=seed. Drawn here because
            # scipy 1.17 hands the seed on in a way numpy 2.0 refuses (#478).
            v0 = np.random.RandomState(seed).standard_normal(min(residual.shape))
            P, S, Qt = svds(residual, k=k, v0=v0)
            order = np.argsort(S)[::-1]                 # svds returns ascending
            P, S, Qt = P[:, order], S[order], Qt[order]
        except ArpackError:                             # singular values that are equal, from
            exact = True                                # cells whose only gene no other has,
                                                        # or residuals that are all 0
    if exact:
        P, S, Qt = np.linalg.svd(residual, full_matrices=False)

    root = np.sqrt(S[:L])
    U = P[:, :L] * root
    V = Qt[:L].T * root

    # Pearson residuals are z-scores. A rank-L slab of them is a wildly
    # overconfident opening bid for a log-fold-change, so damp it to something a
    # log link can survive and let Fisher scoring take it from there.
    spread = float(np.std(U @ V.T))
    if spread > 1e-8:                                   # below it, rounding error
        U *= np.sqrt(target_spread / spread)
        V *= np.sqrt(target_spread / spread)
    else:                                               # no structure to find
        rng = np.random.default_rng(seed)
        U = rng.normal(scale=1e-2, size=U.shape)
        V = rng.normal(scale=1e-2, size=V.shape)
    return U, V


def _start(Y, intercept, offsets, L, seed):
    """:func:`_init_factors`, halved until they explain the counts better than none do.

    The damping there sets the slab's spread and not its extremes. One cell with a few
    counts of a gene hardly any other cell has gets a residual hundreds of times the
    spread, and the log link raises e to it. On PBMC 3k the Poisson fit started
    350,000,000 times worse than with no factors and never came back in 100 rounds, and
    the negative-binomial one ended expecting more than 1e60 counts of a gene in a cell.

    Judged by the Poisson deviance for both families: the negative-binomial one grows
    only with the logarithm of a mean, so it hardly minds one that no count allows.
    """
    U, V = _init_factors(Y, intercept, offsets, L, seed)
    alone = intercept[:, None] + offsets[None, :]
    limit = _poisson_deviance(Y, np.exp(np.clip(alone, -_ETA_CLIP, _ETA_CLIP)))
    for _ in range(40):
        eta = np.clip(alone + U @ V.T, -_ETA_CLIP, _ETA_CLIP)
        if _poisson_deviance(Y, np.exp(eta)) <= limit:
            break
        U, V = U * np.sqrt(0.5), V * np.sqrt(0.5)
    return U, V


def _poisson_deviance(Y: np.ndarray, mu: np.ndarray) -> float:
    """2·Σ[y·log(y/μ) − (y − μ)] — the Poisson goodness-of-fit being minimised."""
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(Y > 0, Y * np.log(Y / mu), 0.0)
    return float(2.0 * np.sum(term - (Y - mu)))


def _ridge(U: np.ndarray, V: np.ndarray, penalty: float) -> float:
    """What the ridge adds to the deviance; their sum is what the fit lowers."""
    return penalty * (float(np.sum(U**2)) + float(np.sum(V**2)))


def _fit_poisson(
    Y: np.ndarray,
    L: int,
    offsets: np.ndarray,
    max_iter: int,
    tol: float,
    penalty: float,
    learning_rate: float,
    seed: int,
):
    """Fisher scoring for the Poisson log-bilinear model, with backtracking.

    Each block (intercept, loadings, factors) gets a diagonal Newton step: the
    score divided by the Fisher information. Under a log link and Poisson noise
    both are one matrix product each — the score is driven by the raw residual
    ``Y − μ``, and the information by ``μ`` itself.
    """
    # Intercept-only fit: exp(a_g + o_c) reproduces each gene's mean rate. A gene
    # detected in no cell floors at exp(-30) instead of log(0) = -inf.
    rate = Y.sum(axis=1) / np.exp(offsets).sum()
    intercept = np.log(np.maximum(rate, _EPS))

    U, V = _start(Y, intercept, offsets, L, seed)

    def mean_of(intercept, U, V):
        eta = intercept[:, None] + offsets[None, :] + U @ V.T
        return np.exp(np.clip(eta, -_ETA_CLIP, _ETA_CLIP))

    mu = mean_of(intercept, U, V)
    deviance = [_poisson_deviance(Y, mu)]
    lowest = deviance[0] + _ridge(U, V, penalty)
    lr = learning_rate
    converged = False

    for _ in range(max_iter):
        keep = (intercept.copy(), U.copy(), V.copy(), mu)

        # Gene intercepts: score Σ_c(y − μ), information Σ_c μ.
        intercept = intercept + lr * (Y - mu).sum(axis=1) / np.maximum(
            mu.sum(axis=1), _EPS)
        mu = mean_of(intercept, U, V)

        # Loadings. The ridge enters both score and information, so a gene with
        # no signal left (μ ≈ 0, hence no information) is pulled toward zero
        # rather than left wherever it was initialised.
        R = Y - mu
        U = U + lr * (R @ V - penalty * U) / (mu @ V**2 + penalty)
        mu = mean_of(intercept, U, V)

        # Factors.
        R = Y - mu
        V = V + lr * (R.T @ U - penalty * V) / (mu.T @ U**2 + penalty)
        mu = mean_of(intercept, U, V)

        current = _poisson_deviance(Y, mu)
        total = current + _ridge(U, V, penalty)
        if not np.isfinite(total) or total > lowest:
            intercept, U, V, mu = keep      # the step overshot — take it back
            lr *= 0.5
            if lr < 1e-6:
                converged = True            # no step gains anything; this is the fit
                break
            continue

        improvement = (lowest - total) / (abs(lowest) + 0.1)
        deviance.append(current)
        lowest = total
        if improvement < tol:
            converged = True
            break

    return intercept, U, V, np.array(deviance), converged


def _nb_deviance(Y: np.ndarray, mu: np.ndarray, theta: float) -> float:
    """2·Σ[y·log(y/μ) − (y+θ)·log((y+θ)/(μ+θ))] — the NB goodness-of-fit.

    The second term is the negative-binomial correction to the Poisson deviance;
    as ``θ → ∞`` it tends to ``y − μ`` and this reduces to `_poisson_deviance`. For
    ``y = 0`` the first term is 0 (as in Poisson) and the second stays finite, so a
    gene detected in no cell does not blow it up.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(Y > 0, Y * np.log(Y / mu), 0.0)
    correction = (Y + theta) * np.log((Y + theta) / (mu + theta))
    return float(2.0 * np.sum(term - correction))


def _estimate_theta(Y: np.ndarray, mu: np.ndarray) -> float:
    """ML estimate of the shared NB dispersion given the current means.

    One number, so it is searched for over its whole range. Newton's method, which MASS's
    ``theta.ml`` uses, needs a start near the optimum, and the method of moments does not
    give one when a few counts are far from their means: on PBMC 3k it said 5.5, where
    the likelihood is highest at 1.65, and the curvature there stopped Newton at once.
    """
    from scipy.optimize import minimize_scalar
    from scipy.special import gammaln

    values, times = np.unique(Y[Y > 0], return_counts=True)

    def loss(log_theta):                    # -log L, without the terms free of theta
        th = np.exp(log_theta)
        counts = times @ (gammaln(values + th) - gammaln(th) - values * log_theta)
        return float(np.sum((Y + th) * np.log1p(mu / th)) - counts)

    found = minimize_scalar(loss, bounds=(np.log(_THETA_MIN), np.log(_THETA_MAX)),
                            method="bounded", options={"xatol": 1e-3})
    return float(np.exp(found.x))


def _fit_nb(
    Y: np.ndarray,
    L: int,
    offsets: np.ndarray,
    max_iter: int,
    tol: float,
    penalty: float,
    learning_rate: float,
    theta: float,
    optimize_theta: bool,
    seed: int,
):
    """Fisher scoring for the negative-binomial log-bilinear model.

    Mirrors `_fit_poisson` step for step; the only change is the noise model. A
    log link and NB(μ, θ) noise give an IRLS working weight ``w = μ / (1 + μ/θ)``
    and an effective residual ``(y − μ) / (1 + μ/θ)`` — the raw residual and ``μ``
    of the Poisson updates, each divided by the same ``1 + μ/θ``. As ``θ → ∞`` the
    divisor is 1 and every line below becomes its Poisson twin.

    When ``optimize_theta`` is on, ``θ`` is re-estimated by ML after each accepted
    factor step and the running deviance is re-based to that new ``θ`` (the accept
    test only ever compares two deviances measured at the *same* ``θ``). So from round
    to round the deviance plus the ridge is only promised to fall when ``θ`` is held
    fixed; when it moves, ``-2 log L`` plus the ridge does.
    """
    rate = Y.sum(axis=1) / np.exp(offsets).sum()
    intercept = np.log(np.maximum(rate, _EPS))

    th = float(np.clip(theta, _THETA_MIN, _THETA_MAX))
    U, V = _start(Y, intercept, offsets, L, seed)

    def mean_of(intercept, U, V):
        eta = intercept[:, None] + offsets[None, :] + U @ V.T
        return np.exp(np.clip(eta, -_ETA_CLIP, _ETA_CLIP))

    mu = mean_of(intercept, U, V)
    deviance = [_nb_deviance(Y, mu, th)]
    lowest = deviance[0] + _ridge(U, V, penalty)
    lr = learning_rate
    converged = False

    for _ in range(max_iter):
        keep = (intercept.copy(), U.copy(), V.copy(), mu)

        denom = 1.0 + mu / th                           # the NB down-weighting
        R = (Y - mu) / denom                            # effective residual
        W = mu / denom                                  # working weight

        intercept = intercept + lr * R.sum(axis=1) / np.maximum(
            W.sum(axis=1), _EPS)
        mu = mean_of(intercept, U, V)

        denom = 1.0 + mu / th
        R = (Y - mu) / denom
        W = mu / denom
        U = U + lr * (R @ V - penalty * U) / (W @ V**2 + penalty)
        mu = mean_of(intercept, U, V)

        denom = 1.0 + mu / th
        R = (Y - mu) / denom
        W = mu / denom
        V = V + lr * (R.T @ U - penalty * V) / (W.T @ U**2 + penalty)
        mu = mean_of(intercept, U, V)

        current = _nb_deviance(Y, mu, th)
        total = current + _ridge(U, V, penalty)
        if not np.isfinite(total) or total > lowest:
            intercept, U, V, mu = keep      # the step overshot — take it back
            lr *= 0.5
            if lr < 1e-6:
                converged = True
                break
            continue

        improvement = (lowest - total) / (abs(lowest) + 0.1)
        deviance.append(current)
        lowest = total

        if optimize_theta:
            th = _estimate_theta(Y, mu)
            # Re-base the baseline to the new θ so the next accept test is fair.
            deviance[-1] = _nb_deviance(Y, mu, th)
            lowest = deviance[-1] + _ridge(U, V, penalty)

        if improvement < tol:
            converged = True
            break

    return intercept, U, V, np.array(deviance), converged, th


def _orthogonalize(U: np.ndarray, V: np.ndarray):
    """Rotate the fitted factors into PCA-like order, changing nothing that matters.

    The fit only ever sees ``U·Vᵀ``, and that product is untouched by
    ``U → U·A``, ``V → V·A⁻ᵀ``. So the raw U and V that fall out of Fisher
    scoring are one arbitrary member of a whole family, with no reason for
    component 1 to be the biggest or for the components to be uncorrelated. Pick
    the rotation that makes the loadings orthonormal and sorts the factors by the
    share of the linear predictor they carry — so "component 1" means what a
    reader coming from PCA expects it to mean.
    """
    Qu, Ru = np.linalg.qr(U)
    Qv, Rv = np.linalg.qr(V)
    W, S, Zt = np.linalg.svd(Ru @ Rv.T)     # S descending

    loadings = Qu @ W                       # orthonormal columns
    factors = (Qv @ Zt.T) * S               # ordered; these carry the scale

    # Sign is arbitrary too. Pin it, flipping both sides so U·Vᵀ is preserved.
    peak = np.argmax(np.abs(loadings), axis=0)
    signs = np.sign(loadings[peak, np.arange(loadings.shape[1])])
    signs[signs == 0] = 1.0
    return loadings * signs, factors * signs
