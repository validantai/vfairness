"""Group gaps at equal score: the shared engine of G-13 and G-23 (private).

Both the label-choice test (``label_choice_test``) and the guarded outcome test
(``outcome_test``) ask the same question of different columns: among rows with
the SAME score, does one group differ from another on some measure (a second
measure of the construct, the success of the selected, the decision itself)?

The rows are put into score bands (pooled quantiles, or the distinct values
when the score has few). Inside a band the two groups can still sit at
different scores, because a band has width: a decile of a normal score spans
more than a standard deviation in its tails. A plain difference of band means
then carries part of the score gap into the result, and at large n that part
is detected as a group gap that is not there. ``adjust="linear"`` removes it:
within each band the measure is regressed on the score with one slope shared
by both groups (an analysis of covariance per band), and the band's gap is the
difference of the group means at the same score. ``adjust="none"`` keeps the
plain difference, for comparison with the literature that bins without it.

The pooled gap weights each band by the number of compared rows in it, so it
reads as "the average gap over these rows, at equal score". Its standard error
combines the per-band variances (residual variance per group, plus the
variance the shared slope adds); the two-sided p-value is the normal test of
that pooled gap.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

#: Band assignment methods, as reported.
QUANTILE = "pooled_quantiles"
DISTINCT = "distinct_values"

ADJUSTMENTS = ("linear", "none")


def _score_bands(
    s: np.ndarray, n_bands: int, *, cut_at: Optional[float] = None
) -> Tuple[np.ndarray, List[Dict[str, Any]], str]:
    """Band index per row (0..k-1), the band ranges, and the method.

    ``s`` must be finite. With ``n_bands`` or fewer distinct values each value
    is its own band. Otherwise the edges are the pooled quantiles; ``cut_at``
    (a decision threshold) is added as an edge so that no band straddles it.
    """
    s = np.asarray(s, dtype=float)
    uniq = np.unique(s)
    if len(uniq) <= n_bands:
        idx = np.searchsorted(uniq, s)
        ranges = [{"band": i, "low": float(v), "high": float(v)} for i, v in enumerate(uniq)]
        return idx.astype(int), ranges, DISTINCT
    edges = np.quantile(s, np.linspace(0.0, 1.0, n_bands + 1))
    inner = list(edges[1:-1])
    if cut_at is not None and float(uniq[0]) < float(cut_at) <= float(uniq[-1]):
        inner.append(float(cut_at))
    inner_arr = np.unique(np.asarray(inner, dtype=float))
    # A value equal to an inner edge goes to the band above it, so a row AT a
    # threshold sits with the rows at or above it.
    idx = np.searchsorted(inner_arr, s, side="right")
    lows = [float(uniq[0])] + [float(e) for e in inner_arr]
    highs = [float(e) for e in inner_arr] + [float(uniq[-1])]
    present = np.unique(idx)
    remap = np.full(len(lows), -1, dtype=int)
    remap[present] = np.arange(len(present))
    ranges = [{"band": int(remap[b]), "low": lows[b], "high": highs[b]} for b in present.tolist()]
    return remap[idx].astype(int), ranges, QUANTILE


def _sums(
    y: np.ndarray, s: np.ndarray, band: np.ndarray, mask: np.ndarray, k: int
) -> Dict[str, np.ndarray]:
    b = band[mask]
    yy = y[mask]
    ss = s[mask]
    return {
        "n": np.bincount(b, minlength=k).astype(float),
        "y": np.bincount(b, weights=yy, minlength=k),
        "s": np.bincount(b, weights=ss, minlength=k),
        "yy": np.bincount(b, weights=yy * yy, minlength=k),
        "ss": np.bincount(b, weights=ss * ss, minlength=k),
        "sy": np.bincount(b, weights=ss * yy, minlength=k),
    }


def _gap_from_sums(
    f: Dict[str, np.ndarray],
    r: Dict[str, np.ndarray],
    *,
    adjust: str,
    min_per_band: int,
    binary: bool,
) -> Dict[str, Any]:
    """Per-band gaps, the pooled gap and its standard error, from band sums."""
    nf, nr = f["n"], r["n"]
    used = (nf >= min_per_band) & (nr >= min_per_band)
    with np.errstate(divide="ignore", invalid="ignore"):
        my_f = np.where(nf > 0, f["y"] / nf, np.nan)
        my_r = np.where(nr > 0, r["y"] / nr, np.nan)
        ms_f = np.where(nf > 0, f["s"] / nf, np.nan)
        ms_r = np.where(nr > 0, r["s"] / nr, np.nan)
        sxx_f = np.where(nf > 0, f["ss"] - nf * ms_f**2, 0.0)
        sxx_r = np.where(nr > 0, r["ss"] - nr * ms_r**2, 0.0)
        sxy_f = np.where(nf > 0, f["sy"] - nf * ms_f * my_f, 0.0)
        sxy_r = np.where(nr > 0, r["sy"] - nr * ms_r * my_r, 0.0)
        syy_f = np.where(nf > 0, f["yy"] - nf * my_f**2, 0.0)
        syy_r = np.where(nr > 0, r["yy"] - nr * my_r**2, 0.0)
    sxx = np.clip(sxx_f, 0.0, None) + np.clip(sxx_r, 0.0, None)
    if adjust == "linear":
        # A band whose scores do not vary (one distinct value) needs no slope:
        # both groups already sit at the same score there.
        scale = np.maximum(np.abs(f["ss"]) + np.abs(r["ss"]), 1e-300)
        has_spread = sxx > 1e-12 * scale
        beta = np.where(has_spread, (sxy_f + sxy_r) / np.where(has_spread, sxx, 1.0), 0.0)
    else:
        has_spread = np.zeros_like(sxx, dtype=bool)
        beta = np.zeros_like(sxx)
    raw = my_f - my_r
    ds = ms_f - ms_r
    gap = raw - beta * ds
    rss_f = np.clip(syy_f - 2 * beta * sxy_f + beta**2 * sxx_f, 0.0, None)
    rss_r = np.clip(syy_r - 2 * beta * sxy_r + beta**2 * sxx_r, 0.0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        v_f = rss_f / np.maximum(nf - 1, 1)
        v_r = rss_r / np.maximum(nr - 1, 1)
        if binary:
            # A band where every row of a group is 0 (or 1) has no observed
            # variance; the adjusted Bernoulli variance keeps its weight honest.
            pf = (f["y"] + 0.5) / (nf + 1.0)
            pr = (r["y"] + 0.5) / (nr + 1.0)
            v_f = np.where(v_f > 0, v_f, pf * (1 - pf))
            v_r = np.where(v_r > 0, v_r, pr * (1 - pr))
        df_pool = np.maximum(nf + nr - (3 if adjust == "linear" else 2), 1)
        sigma2 = (rss_f + rss_r) / df_pool
        slope_var = np.where(has_spread, sigma2 * ds**2 / np.where(has_spread, sxx, 1.0), 0.0)
        var_b = v_f / np.maximum(nf, 1) + v_r / np.maximum(nr, 1) + slope_var
    w = np.where(used, nf + nr, 0.0)
    total_w = float(w.sum())
    if total_w <= 0:
        return {"value": None, "se": None, "used": used, "gap": gap, "raw": raw, "var": var_b}
    value = float(np.sum(w[used] * gap[used]) / total_w)
    var = float(np.sum((w[used] ** 2) * var_b[used]) / total_w**2)
    return {
        "value": value,
        "se": math.sqrt(var) if var > 0 else None,
        "used": used,
        "gap": gap,
        "raw": raw,
        "var": var_b,
        "beta": beta,
        "my_f": my_f,
        "my_r": my_r,
        "ms_f": ms_f,
        "ms_r": ms_r,
    }


def _pooled_value(
    y: np.ndarray,
    s: np.ndarray,
    band: np.ndarray,
    focal: np.ndarray,
    reference: np.ndarray,
    k: int,
    *,
    adjust: str,
    min_per_band: int,
    binary: bool,
) -> float:
    """Only the pooled gap (for a bootstrap statistic); NaN when no band is usable."""
    out = _gap_from_sums(
        _sums(y, s, band, focal, k),
        _sums(y, s, band, reference, k),
        adjust=adjust,
        min_per_band=min_per_band,
        binary=binary,
    )
    return float("nan") if out["value"] is None else float(out["value"])


def _banded_gap(
    y: np.ndarray,
    s: np.ndarray,
    band: np.ndarray,
    focal: np.ndarray,
    reference: np.ndarray,
    ranges: List[Dict[str, Any]],
    *,
    adjust: str = "linear",
    min_per_band: int = 10,
    binary: bool = False,
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """Focal minus reference on ``y`` at equal ``s``, banded and pooled.

    ``focal`` and ``reference`` are boolean row masks over the same arrays.
    Returns the per-band rows, the bands used and dropped, the pooled gap with
    its standard error, a Wald interval and the two-sided normal p-value.
    """
    from scipy import stats as _st

    if adjust not in ADJUSTMENTS:
        raise ValueError(f"adjust must be one of {ADJUSTMENTS}")
    k = len(ranges)
    f = _sums(y, s, band, focal, k)
    r = _sums(y, s, band, reference, k)
    core = _gap_from_sums(f, r, adjust=adjust, min_per_band=min_per_band, binary=binary)
    used = core["used"]
    per_band: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for b, rg in enumerate(ranges):
        nf_b, nr_b = int(f["n"][b]), int(r["n"][b])
        row = {
            "band": b,
            "score_low": rg["low"],
            "score_high": rg["high"],
            "n_group": nf_b,
            "n_reference": nr_b,
        }
        if not used[b]:
            row["reason"] = f"fewer than {min_per_band} rows of one group in this band"
            dropped.append(row)
            continue
        row.update(
            {
                "mean_group": float(core["my_f"][b]),
                "mean_reference": float(core["my_r"][b]),
                "mean_score_group": float(core["ms_f"][b]),
                "mean_score_reference": float(core["ms_r"][b]),
                "raw_gap": float(core["raw"][b]),
                "gap": float(core["gap"][b]),
            }
        )
        per_band.append(row)
    n_used = int(np.sum((f["n"] + r["n"])[used]))
    n_all = int(np.sum(f["n"] + r["n"]))
    value, se = core["value"], core["se"]
    if value is None:
        return {
            "value": None,
            "se": None,
            "ci": None,
            "pvalue": None,
            "per_band": per_band,
            "bands_used": 0,
            "bands_dropped": dropped,
            "rows_compared": 0,
            "share_of_rows_in_used_bands": 0.0 if n_all else None,
        }
    if se is None or not math.isfinite(se):
        ci = None
        p = None
    else:
        zc = float(_st.norm.ppf(1 - (1 - confidence_level) / 2))
        ci = [value - zc * se, value + zc * se]
        p = float(math.erfc(abs(value / se) / math.sqrt(2.0))) if se > 0 else None
    return {
        "value": value,
        "se": se,
        "ci": ci,
        "pvalue": p,
        "per_band": per_band,
        "bands_used": len(per_band),
        "bands_dropped": dropped,
        "rows_compared": n_used,
        "share_of_rows_in_used_bands": (n_used / n_all) if n_all else None,
    }


def _bh_adjust(pvalues: List[Optional[float]]) -> List[Optional[float]]:
    """Benjamini-Hochberg adjusted p-values over the entries that were tested."""
    from ._statistics import benjamini_hochberg_correction

    arr = np.array([np.nan if p is None else float(p) for p in pvalues], dtype=float)
    if not np.isfinite(arr).any():
        return [None] * len(pvalues)
    res = benjamini_hochberg_correction(arr)
    return [None if not np.isfinite(v) else float(v) for v in res.adjusted_p_values]
