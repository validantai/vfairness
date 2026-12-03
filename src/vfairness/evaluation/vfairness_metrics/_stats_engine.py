"""One regression engine for the conditional fairness tests (G-18, G-20, G-21, G-22).

The differential prediction and DIF tests, the stratified analysis, the
explained/unexplained decomposition and the legitimate-factor pay gap all fit
ordinary regressions and compare nested models. They share this module, so
there is one place where a fit is called, its convergence is checked and a
likelihood-ratio or F test is read, rather than four hand-built ones.

statsmodels (BSD-3-Clause) does the fitting. It is an optional dependency,
declared in the ``stats`` extra (``pip install 'vfairness[stats]'``); without
it every caller returns ``available`` False with the reason, never a number.
"""

from __future__ import annotations

import math
import numbers
import sys
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: What a caller says when statsmodels is missing.
STATS_EXTRA_HINT = (
    "statsmodels is not installed; install the optional extra with pip install 'vfairness[stats]'"
)

#: The model families the engine fits.
LOGISTIC = "logistic"
LINEAR = "linear"
ORDINAL = "ordinal_logistic"

#: A sum of squares at or below this share of the outcome's own (uncentred) sum
#: of squares is float rounding, not variance: a residual RMS below 1e-11 of the
#: outcome's RMS, far above the rounding a fit leaves (about 1e-15 relative) and
#: far below any variation a real outcome carries.
_ROUNDING_SHARE = 1e-22


def statsmodels_available() -> bool:
    """Whether statsmodels can be imported."""
    try:
        import statsmodels.api  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class Fit:
    """One fitted model, reduced to what the tests read."""

    family: str
    names: List[str]
    params: np.ndarray
    bse: np.ndarray
    llf: float
    nobs: int
    df_model: int
    converged: bool
    ssr: float = float("nan")
    df_resid: float = float("nan")
    rsquared: float = float("nan")
    llnull: float = float("nan")
    tvalues_df: float = float("nan")
    reason: Optional[str] = None
    #: Uncentred sum of squares of the outcome (linear fits), the scale a
    #: residual sum of squares is judged against in :func:`compare`.
    yss: float = float("nan")

    def coef(self, name: str) -> Tuple[float, float]:
        """``(estimate, standard error)`` of one named coefficient."""
        i = self.names.index(name)
        return float(self.params[i]), float(self.bse[i])

    def wald(self, name: str, confidence: float = 0.95) -> Dict[str, Any]:
        """Estimate, interval and two-sided p-value of one coefficient.

        A linear model reads the t distribution on its residual degrees of
        freedom; the likelihood models read the normal.
        """
        from scipy import stats

        est, se = self.coef(name)
        if not (math.isfinite(est) and math.isfinite(se) and se > 0):
            return {"value": None, "se": None, "ci": None, "pvalue": None}
        if self.family == LINEAR and math.isfinite(self.df_resid) and self.df_resid > 0:
            q = float(stats.t.ppf(0.5 + confidence / 2, self.df_resid))
            p = float(2 * stats.t.sf(abs(est / se), self.df_resid))
        else:
            q = float(stats.norm.ppf(0.5 + confidence / 2))
            p = float(2 * stats.norm.sf(abs(est / se)))
        return {"value": est, "se": se, "ci": [est - q * se, est + q * se], "pvalue": p}


def fit(
    y: np.ndarray, X: np.ndarray, names: Sequence[str], family: str, *, maxiter: int = 200
) -> Fit:
    """Fit ``y`` on the columns of ``X`` (``X`` holds its own constant).

    An ordinal model takes no constant column: its thresholds play that part,
    so the caller passes ``X`` without one. A fit that did not converge, or
    that statsmodels flags for perfect separation, comes back with
    ``converged`` False and the reason; its numbers must not be read.
    """
    import statsmodels.api as sm

    names = list(names)
    # AN OUTCOME THAT NEVER VARIES HAS NOTHING TO EXPLAIN (P2 audit, 2026-11-29).
    # OLS fits it anyway and leaves float rounding as the residual: on 400 rows of
    # 0.3 the fit came back converged with no reason, R squared -41, standard
    # errors of 1e-17 and a Wald p-value of 0.00014 for a coefficient of 1e-16,
    # and differential_prediction read its F tests as "found" at p 1e-219. The
    # spread is judged against the outcome's own scale, so a constant of 50000
    # is as constant as one of 0.3.
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    yss = float(np.sum(y_arr * y_arr)) if y_arr.size else 0.0
    spread = float(np.sum((y_arr - y_arr.mean()) ** 2)) if y_arr.size else 0.0
    if not spread > _ROUNDING_SHARE * yss:
        return Fit(
            family=family,
            names=names,
            params=np.full(len(names), np.nan),
            bse=np.full(len(names), np.nan),
            llf=float("nan"),
            nobs=int(y_arr.size),
            df_model=0,
            converged=False,
            reason=(
                "the outcome takes one value over the rows fitted, so there is no variance "
                "for a model to explain and no test on it can be read"
            ),
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if family == LINEAR:
                res = sm.OLS(y, X).fit()
                out = Fit(
                    family=family,
                    names=names,
                    params=np.asarray(res.params, dtype=float),
                    bse=np.asarray(res.bse, dtype=float),
                    llf=float(res.llf),
                    nobs=int(res.nobs),
                    df_model=int(round(res.df_model)),
                    converged=True,
                    ssr=float(res.ssr),
                    df_resid=float(res.df_resid),
                    rsquared=float(res.rsquared),
                    yss=yss,
                )
            elif family == LOGISTIC:
                res = sm.Logit(y, X).fit(disp=0, maxiter=maxiter)
                conv = bool(res.mle_retvals.get("converged", False))
                out = Fit(
                    family=family,
                    names=names,
                    params=np.asarray(res.params, dtype=float),
                    bse=np.asarray(res.bse, dtype=float),
                    llf=float(res.llf),
                    nobs=int(res.nobs),
                    df_model=int(round(res.df_model)),
                    converged=conv,
                    llnull=float(res.llnull),
                )
            elif family == ORDINAL:
                from statsmodels.miscmodels.ordinal_model import OrderedModel

                res = OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=0, maxiter=maxiter)
                conv = bool(res.mle_retvals.get("converged", False))
                k = X.shape[1]
                out = Fit(
                    family=family,
                    names=names,
                    params=np.asarray(res.params, dtype=float)[:k],
                    bse=np.asarray(res.bse, dtype=float)[:k],
                    llf=float(res.llf),
                    nobs=int(res.nobs),
                    df_model=k,
                    converged=conv,
                    llnull=float(_ordinal_null_llf(y)),
                )
            else:  # pragma: no cover - programming error
                raise ValueError(f"unknown family {family!r}")
        except (np.linalg.LinAlgError, ValueError) as exc:
            return Fit(
                family=family,
                names=names,
                params=np.full(len(names), np.nan),
                bse=np.full(len(names), np.nan),
                llf=float("nan"),
                nobs=int(len(y)),
                df_model=0,
                converged=False,
                reason=f"the {family} fit failed: {exc}",
            )
    texts = [str(w.message) for w in caught]
    separation = [t for t in texts if "separation" in t.lower()]
    if separation:
        out.converged = False
        out.reason = (
            "the outcome is perfectly or quasi perfectly separated by the predictors, so the "
            "coefficients are not finite estimates"
        )
    elif not out.converged:
        out.reason = f"the {family} fit did not converge"
    elif not (np.all(np.isfinite(out.params)) and np.all(np.isfinite(out.bse))):
        out.converged = False
        out.reason = "the fit returned a non-finite coefficient or standard error"
    elif family == LINEAR and not out.ssr > _ROUNDING_SHARE * yss:
        # AN EXACT FIT IS THE LINEAR FORM OF PERFECT SEPARATION (G2 audit,
        # 2026-12-01). The constant-outcome refusal above caught one way of
        # leaving rounding as the residual; an outcome that is exactly linear in
        # the predictors is the other. Measured: fit(1 + 2*s, [1, s, group])
        # came back converged with an ssr of 1.7e-27 and standard errors of
        # 1e-16, and differential_prediction published an intercept difference
        # of -2.2e-16 with p 0.042 and a slope difference of 4.4e-16 with p
        # 1.8e-05 beside status could_not_check; feature_dif a group shift the
        # same way. The residual is judged on the outcome's scale, the same
        # floor compare() uses for the F test.
        out.converged = False
        out.reason = (
            "the predictors reproduce the outcome exactly (no residual variance beyond "
            "float rounding), so the standard errors are rounding noise and no "
            "coefficient test can be read"
        )
    elif family == LINEAR:
        # A COEFFICIENT THE DATA CANNOT SEPARATE HAS NO ESTIMATE (G2 audit,
        # 2026-12-01). OLS solves a rank-deficient design by pseudo-inverse and
        # returns the minimum-norm split, with a finite standard error, for
        # columns that only their sum identifies: a zero column, or in
        # differential_prediction a group whose score is constant, where
        # x:group[B] is a multiple of group[B]. Measured there: a slope
        # difference of 0.199 with p 1.9e-07 for a group with one score value.
        # The fit and its F tests stay readable (they use the column space);
        # only the unidentified coefficients become NaN, which wald() reports
        # as None.
        lost = _unidentified_columns(X)
        if lost.any():
            out.params = np.where(lost, np.nan, out.params)
            out.bse = np.where(lost, np.nan, out.bse)
    return out


def _unidentified_columns(X: np.ndarray) -> np.ndarray:
    """True for each column of ``X`` whose coefficient the design cannot identify.

    A coefficient is identified when no direction of the design's null space
    moves it; the null space comes from the SVD at numpy's own rank tolerance.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] == 0:
        return np.zeros(0 if X.ndim != 2 else X.shape[1], dtype=bool)
    _, sv, vt = np.linalg.svd(X, full_matrices=True)
    tol = (sv.max() if sv.size else 0.0) * max(X.shape) * np.finfo(float).eps
    rank = int(np.sum(sv > tol))
    null = vt[rank:]
    if not len(null):
        return np.zeros(X.shape[1], dtype=bool)
    return np.any(np.abs(null) > 1e-8, axis=0)


def _ordinal_null_llf(y: np.ndarray) -> float:
    """Log-likelihood of the thresholds-only ordinal model: the category shares."""
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return float(np.sum(counts * np.log(p)))


def compare(big: Fit, small: Fit) -> Dict[str, Any]:
    """Test the nested ``small`` model against ``big``.

    A linear pair reads the exact F test on the residual sums of squares; the
    likelihood families read the likelihood-ratio chi-squared. ``pvalue`` is
    None when either fit cannot be read.
    """
    from scipy import stats

    ddf = int(big.df_model - small.df_model)
    if not (big.converged and small.converged) or ddf <= 0:
        reason = big.reason or small.reason or "the models are not nested"
        return {"test": None, "statistic": None, "df": ddf, "pvalue": None, "reason": reason}
    if big.family == LINEAR:
        # SCALE-AWARE, not `> 0` (P2 audit, 2026-11-29): a model that fits every
        # row leaves float rounding (an ssr of 5e-29 on an outcome of 0.3) and the
        # F test was read from that noise in either direction. Rounding scales
        # with the outcome, so the floor does too.
        floor = _ROUNDING_SHARE * big.yss if math.isfinite(big.yss) else 0.0
        if not (big.df_resid > 0 and big.ssr > floor):
            return {
                "test": "F",
                "statistic": None,
                "df": ddf,
                "pvalue": None,
                "reason": "no residual variance is left, so no F test can be read",
            }
        F = ((small.ssr - big.ssr) / ddf) / (big.ssr / big.df_resid)
        F = max(F, 0.0)
        return {
            "test": "F",
            "statistic": float(F),
            "df": [ddf, float(big.df_resid)],
            "pvalue": float(stats.f.sf(F, ddf, big.df_resid)),
        }
    lr = max(2.0 * (big.llf - small.llf), 0.0)
    return {
        "test": "likelihood ratio",
        "statistic": float(lr),
        "df": ddf,
        "pvalue": float(stats.chi2.sf(lr, ddf)),
    }


def nagelkerke(f: Fit) -> float:
    """Nagelkerke's pseudo R squared of a likelihood fit (NaN when unread)."""
    if not (f.converged and math.isfinite(f.llnull) and math.isfinite(f.llf)):
        return float("nan")
    n = f.nobs
    cox_snell = 1.0 - math.exp(2.0 * (f.llnull - f.llf) / n)
    ceiling = 1.0 - math.exp(2.0 * f.llnull / n)
    return float(cox_snell / ceiling) if ceiling > 0 else float("nan")


def finite_or_none(x: Any) -> Optional[float]:
    """A float for JSON, or None when it is not a finite real number.

    Decided by type, not by catching a failed conversion: the metric core may
    not swallow errors (tests/test_no_silent_swallow_core.py). A bool is not a
    measurement (True became 1.0), and an int past the float range has no
    finite float (``float(10**400)`` raised OverflowError); both are None
    (G2 audit, 2026-12-01).
    """
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (numbers.Real, np.number)):
        return None
    if isinstance(x, int) and abs(x) > sys.float_info.max:
        return None
    v = float(x)
    return v if math.isfinite(v) else None
