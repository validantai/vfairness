"""Poisson regression with a random intercept per cluster (speaker).

The model of Liu, Veliche and Peng (ICASSP 2022) for word errors: the error
count of an utterance is Poisson with log mean

    log(reference words) + intercept + group effect + speaker effect,

where the speaker effect is normal with mean 0 and a standard deviation the
model estimates. The marginal likelihood integrates each speaker's effect out
by adaptive Gauss-Hermite quadrature (the quadrature centred on each speaker's
mode and scaled by its curvature, as lme4's ``glmer`` does with ``nAGQ`` above
one). With a single random intercept the integrand of a speaker depends on its
utterances only through the speaker's total count and the sum of its expected
counts, so the quadrature is cheap.

statsmodels (BSD-3-Clause) does the maximum-likelihood fit
(``GenericLikelihoodModel``) and the numerical Hessian the standard errors
come from. Without statsmodels the caller reports ``could_not_check``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

#: Quadrature nodes per speaker. Adaptive quadrature at 15 nodes is far past
#: the point where the log-likelihood moves in the sixth decimal on error
#: counts of the size an utterance has.
N_NODES = 15

#: The speaker standard deviation is fitted on the log scale and bounded
#: below at exp(-7), about 0.0009: at that value the model is plain Poisson
#: regression, and the bound keeps the Hessian finite.
LOG_SD_BOUNDS = (-7.0, 3.0)


@dataclass
class GlmmFit:
    """The parts of one fit the disparity reading uses."""

    params: np.ndarray
    cov: Optional[np.ndarray]
    cov_robust: Optional[np.ndarray]
    log_likelihood: float
    converged: bool
    speaker_sd: float
    sd_at_boundary: bool
    n_clusters: int
    n_obs: int
    reason: Optional[str] = None


def _log_marginal(
    beta: np.ndarray,
    log_sd: float,
    y: np.ndarray,
    X: np.ndarray,
    offset: np.ndarray,
    inv: np.ndarray,
    n_clusters: int,
    y_by_cluster: np.ndarray,
    log_factorial_by_cluster: np.ndarray,
    gh_x: np.ndarray,
    gh_w: np.ndarray,
) -> np.ndarray:
    """Marginal log-likelihood of each cluster."""
    sd = math.exp(log_sd)
    eta = X @ beta + offset
    const = np.bincount(inv, weights=y * eta, minlength=n_clusters) - log_factorial_by_cluster
    a = np.bincount(inv, weights=np.exp(eta), minlength=n_clusters)
    ys = y_by_cluster
    # Mode of h(u) = sd*Y*u - A*exp(sd*u) - u^2/2 per cluster, by Newton steps.
    u = np.zeros(n_clusters)
    for _ in range(60):
        e = a * np.exp(sd * u)
        step = (sd * ys - sd * e - u) / (-(sd * sd) * e - 1.0)
        u = u - step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    tau = 1.0 / np.sqrt(sd * sd * a * np.exp(sd * u) + 1.0)
    nodes = u[:, None] + math.sqrt(2.0) * tau[:, None] * gh_x[None, :]
    h = sd * ys[:, None] * nodes - a[:, None] * np.exp(sd * nodes) - 0.5 * nodes**2
    h = h + gh_x[None, :] ** 2
    top = h.max(axis=1, keepdims=True)
    per = (
        top[:, 0]
        + np.log((np.exp(h - top) * gh_w[None, :]).sum(axis=1))
        + np.log(math.sqrt(2.0) * tau)
        - 0.5 * math.log(2.0 * math.pi)
    )
    return const + per


def fit_poisson_random_intercept(
    y: np.ndarray, X: np.ndarray, offset: np.ndarray, cluster: np.ndarray
) -> GlmmFit:
    """Fit the model by maximum likelihood; ``cov`` is None when the Hessian
    cannot be inverted (the reason says so)."""
    from scipy import special
    from statsmodels.base.model import GenericLikelihoodModel

    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    offset = np.asarray(offset, dtype=float)
    _codes, inv = np.unique(np.asarray(cluster), return_inverse=True)
    n_clusters = int(inv.max()) + 1 if len(inv) else 0
    y_by_cluster = np.bincount(inv, weights=y, minlength=n_clusters)
    log_factorial_by_cluster = np.bincount(
        inv, weights=special.gammaln(y + 1.0), minlength=n_clusters
    )
    gh_x, gh_w = np.polynomial.hermite.hermgauss(N_NODES)
    k = X.shape[1]

    def per_cluster(params: np.ndarray) -> np.ndarray:
        return _log_marginal(
            np.asarray(params[:k]),
            float(params[k]),
            y,
            X,
            offset,
            inv,
            n_clusters,
            y_by_cluster,
            log_factorial_by_cluster,
            gh_x,
            gh_w,
        )

    def loglike(params: np.ndarray) -> float:
        return float(per_cluster(params).sum())

    class _Model(GenericLikelihoodModel):
        def loglike(self, params: np.ndarray) -> float:  # noqa: D102
            return loglike(params)

    model = _Model(y, X, extra_params_names=["log_speaker_sd"])
    start = np.zeros(k + 1)
    total = float(y.sum())
    exposure = float(np.exp(offset).sum())
    start[0] = math.log(max(total, 0.5) / exposure)
    start[k] = math.log(0.3)
    bounds = [(None, None)] * k + [LOG_SD_BOUNDS]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(start_params=start, method="lbfgs", bounds=bounds, maxiter=500, disp=False)
        params = np.asarray(res.params, dtype=float)
        converged = bool(res.mle_retvals.get("converged", False))
        hess = np.asarray(model.hessian(params), dtype=float)
    ll = loglike(params)
    log_sd = float(params[k])
    at_boundary = log_sd <= LOG_SD_BOUNDS[0] + 0.05
    cov: Optional[np.ndarray] = None
    cov_robust: Optional[np.ndarray] = None
    reason: Optional[str] = None
    # At the lower bound the speaker deviation is not an interior estimate, so
    # the fixed effects are read from their own block (plain Poisson regression).
    block = hess[:k, :k] if at_boundary else hess
    if np.all(np.isfinite(block)):
        neg = -block
        eig = np.linalg.eigvalsh((neg + neg.T) / 2.0)
        if float(eig.min()) > 1e-10:
            bread = np.linalg.inv(neg)
            cov = bread[:k, :k]
            m = bread.shape[0]
            jac = np.zeros((n_clusters, m))
            for j in range(m):
                h = 1e-5 * max(1.0, abs(float(params[j])))
                up, dn = params.copy(), params.copy()
                up[j] += h
                dn[j] -= h
                jac[:, j] = (per_cluster(up) - per_cluster(dn)) / (2 * h)
            meat = jac.T @ jac
            robust = bread @ meat @ bread * n_clusters / max(n_clusters - 1, 1)
            cov_robust = robust[:k, :k]
        else:
            reason = "the information matrix is not positive definite at the fit"
    else:
        reason = "the Hessian at the fit is not finite"
    return GlmmFit(
        params=params[:k],
        cov=cov,
        cov_robust=cov_robust,
        log_likelihood=float(ll),
        converged=converged and math.isfinite(ll),
        speaker_sd=math.exp(log_sd),
        sd_at_boundary=bool(at_boundary),
        n_clusters=n_clusters,
        n_obs=len(y),
        reason=reason,
    )
