"""poststratified_disparity: coded raking gives the previous results to the bit.

The bootstrap of :func:`poststratified_disparity` used to copy the frame and
match every row to the margins through a Python call in every draw. It now
matches each row once and indexes integer codes per draw. The claim is that
nothing else changed: for the same seed the function returns exactly what the
previous code returned. The previous code (library main 3bcc6404) is kept
below, unchanged except for its names, as the reference; the tests compare
whole results, every float to the bit (nan equal to nan), which is why they
use exact equality instead of a tolerance.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

from vfairness.evaluation.vfairness_metrics import weighting as W
from vfairness.evaluation.vfairness_metrics.weighting import (
    POSTSTRAT_LIMITS,
    _favourable,
    _key,
    _label,
    design_difference,
    design_group_rates,
    kish_effective_n,
    poststratified_disparity,
    rake,
)
from vfairness.exceptions import ConfigurationError


# The reference: the previous implementation, verbatim apart from the names.
# fmt: off
def _old_match_margins(
    df: pd.DataFrame, margins: Mapping[str, Mapping[Any, Any]]
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray], Dict[str, Any]]:
    """Margins normalised to 1 and each row's category per margin, plus problems."""
    targets: Dict[str, Dict[str, float]] = {}
    codes: Dict[str, np.ndarray] = {}
    info: Dict[str, Any] = {"unmatched_values": {}, "absent_categories": {}, "margin_totals": {}}
    for attr, shares in margins.items():
        if attr not in df.columns:
            raise ConfigurationError(f"rake: margin {attr!r} is not a column of the frame")
        clean = {
            _key(k): float(v)
            for k, v in shares.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
        }
        total = sum(clean.values())
        if total <= 0:
            raise ConfigurationError(f"rake: margin {attr!r} holds no positive share")
        info["margin_totals"][attr] = total
        targets[attr] = {k: v / total for k, v in clean.items() if v > 0}
        col = df[attr].map(lambda v: None if pd.isna(v) else _key(v))
        info["unmatched_values"][attr] = sorted(
            {_label(v) for v, k in zip(df[attr], col) if k is not None and k not in targets[attr]}
        )
        present = set(col.dropna())
        info["absent_categories"][attr] = sorted(set(targets[attr]) - present)
        codes[attr] = col.to_numpy(dtype=object)
    return targets, codes, info


def _old_rake(
    df: pd.DataFrame,
    margins: Mapping[str, Mapping[Any, Any]],
    *,
    weight_column: Optional[str] = None,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> Dict[str, Any]:
    """Raking ratio weights so the weighted rows match the population margins.

    Args:
        df: the rows.
        margins: ``{attribute: {value: share}}``, the shape of the platform's
            ``benchmarks``; values are matched case-insensitively and the
            shares of each attribute are scaled to sum to 1.
        weight_column: starting (design) weights; equal weights otherwise.
        max_iter, tol: iterative proportional fitting stops when every
            weighted share is within ``tol`` of its target.

    Returns:
        ``status`` (raked or could_not_check), ``reason``, ``weights`` (one per
        row of ``df``; 0 for rows left out), ``rows_used``, ``rows_left_out``
        (a value the margins do not name, or a missing value),
        ``unmatched_values``, ``absent_categories``, ``margins_used``,
        ``margin_totals``, ``converged``, ``iterations``,
        ``max_margin_error``, ``kish_n_effective``, ``weight_ratio`` (largest
        over smallest positive weight) and ``method``.
    """
    targets, codes, info = _old_match_margins(df, margins)
    n = len(df)
    w0 = np.ones(n) if weight_column is None else df[weight_column].to_numpy(dtype=float)
    keep = np.isfinite(w0) & (w0 > 0)
    for attr, c in codes.items():
        keep &= np.array([v is not None and v in targets[attr] for v in c], dtype=bool)
    base: Dict[str, Any] = {
        **info,
        "margins_used": targets,
        "rows_used": int(keep.sum()),
        "rows_left_out": int(n - keep.sum()),
        "method": "raking ratio by iterative proportional fitting (Deville and Sarndal 1992)",
    }
    absent = {a: v for a, v in info["absent_categories"].items() if v}
    if absent:
        return {
            **base,
            "status": "could_not_check",
            "reason": (
                "the population holds categories no row of the sample has ("
                + "; ".join(f"{a}: {', '.join(v)}" for a, v in absent.items())
                + "); no reweighting of these rows can represent them"
            ),
            "weights": None,
        }
    if keep.sum() == 0:
        return {
            **base,
            "status": "could_not_check",
            "reason": "no row can be raked",
            "weights": None,
        }
    w = np.where(keep, w0, 0.0).astype(float)
    total = w.sum()
    err = float("inf")
    it = 0
    for it in range(1, int(max_iter) + 1):
        for attr, c in codes.items():
            for cat, share in targets[attr].items():
                m = keep & (c == cat)
                s = w[m].sum()
                if s > 0:
                    w[m] *= share * total / s
        err = 0.0
        for attr, c in codes.items():
            for cat, share in targets[attr].items():
                err = max(err, abs(w[keep & (c == cat)].sum() / total - share))
        if err < tol:
            break
    pos = w[w > 0]
    return {
        **base,
        "status": "raked",
        "reason": None,
        "weights": w,
        "converged": bool(err < tol),
        "iterations": int(it),
        "max_margin_error": float(err),
        "kish_n_effective": kish_effective_n(pos),
        "weight_ratio": float(pos.max() / pos.min()) if pos.size else None,
    }


def _old_poststratified_disparity(
    df: pd.DataFrame,
    outcome: str,
    attribute: str,
    margins: Mapping[str, Mapping[Any, Any]],
    *,
    strata: Optional[Sequence[str]] = None,
    favourable_value: Any = None,
    reference_group: Any = None,
    weight_column: Optional[str] = None,
    cluster_column: Optional[str] = None,
    confidence_level: float = 0.95,
    n_bootstrap: int = 500,
    seed: int = 0,
    max_iter: int = 200,
) -> Dict[str, Any]:
    """An outcome's group rates and gaps in the sample and in the served population.

    The audit sample is raked to known population margins (``margins``, the
    platform's ``benchmarks`` shape, restricted to ``strata`` when given) and
    the disparity is reported twice, side by side: as the sample shows it
    (with the design weights in ``weight_column`` when given) and as the
    reweighted rows estimate it for the population.

    Raking on the compared attribute alone leaves every group's rate where it
    was: a Hajek rate does not move when one group's weights are scaled
    together. The population view moves through the other margins (age,
    region, or the other protected attributes of a reference population).

    Args:
        df: the audit rows.
        outcome: a two-valued outcome column.
        attribute: the protected attribute whose groups are compared.
        margins: ``{column: {value: share}}`` of the served population.
        strata: the margin columns to rake on (default: every margin).
        favourable_value: the favourable outcome; undeclared, a recognised
            label is assumed and ``direction_basis`` says so.
        reference_group: the group the gaps are taken against (default: the
            highest population rate).
        weight_column: design weights the sample already carries.
        cluster_column: clusters (several decisions per person or branch),
            resampled whole in the bootstrap and used by the sample's
            linearised variance.
        confidence_level, n_bootstrap, seed: the percentile bootstrap of the
            population figures (rows or clusters resampled and re-raked in
            every draw).
        max_iter: raking iterations.

    Returns:
        ``status`` (measured or could_not_check), ``reason``, ``outcome``,
        ``attribute``, ``favourable_value``, ``direction_basis``, ``strata``,
        ``raking`` {converged, iterations, max_margin_error,
        kish_n_effective, weight_ratio, margins_used, unmatched_values,
        rows_left_out}, ``reference_group``, ``reference_basis``, ``sample``
        and ``population`` (each {groups {g: {n, n_effective, rate,
        interval}}, comparisons [{group, reference_group, difference, ci}]}),
        ``shift`` [{group, sample_difference, population_difference,
        change}], ``confidence_level``, ``n_bootstrap``, ``interval_method``,
        ``statement`` and ``limits``. Differences are group minus reference.
    """
    for col in [outcome, attribute, weight_column, cluster_column]:
        if col is not None and col not in df.columns:
            raise ConfigurationError(f"poststratified_disparity: {col!r} is not a column")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 100:
        raise ConfigurationError("poststratified_disparity: n_bootstrap is an integer >= 100")
    if not (0.0 < float(confidence_level) < 1.0):
        raise ConfigurationError("poststratified_disparity: confidence_level lies in (0, 1)")
    use = {k: v for k, v in margins.items() if strata is None or k in strata}
    if strata is not None and set(strata) - set(use):
        raise ConfigurationError(
            f"poststratified_disparity: strata {sorted(set(strata) - set(use))} have no margin"
        )
    base: Dict[str, Any] = {
        "outcome": outcome,
        "attribute": attribute,
        "strata": sorted(use),
        "confidence_level": float(confidence_level),
        "n_bootstrap": n_bootstrap,
        "interval_method": (
            "sample: Wilson / Wald on the linearised covariance; population: percentile "
            "bootstrap, " + ("clusters" if cluster_column else "rows") + " resampled and "
            "re-raked in every draw"
        ),
        "limits": POSTSTRAT_LIMITS,
    }

    def refuse(reason: str, **extra: Any) -> Dict[str, Any]:
        return {**base, **extra, "status": "could_not_check", "reason": reason}

    if not use:
        return refuse("no margin was given for the population")
    fav, basis, why = _favourable(df[outcome], outcome, favourable_value)
    if fav is None:
        return refuse(why or "the favourable outcome could not be determined")
    base["favourable_value"] = _label(fav)
    base["direction_basis"] = basis
    y = np.where(df[outcome].isna(), np.nan, (df[outcome] == fav).astype(float))
    grp = df[attribute]
    rk = _old_rake(df, use, weight_column=weight_column, max_iter=max_iter)
    raking = {k: rk.get(k) for k in (
        "converged", "iterations", "max_margin_error", "kish_n_effective", "weight_ratio",
        "margins_used", "unmatched_values", "absent_categories", "rows_left_out", "method",
    )}  # fmt: skip
    base["raking"] = raking
    if rk["status"] != "raked":
        return refuse(rk["reason"])
    if not rk["converged"]:
        return refuse(
            f"raking did not converge in {rk['iterations']} iterations (largest margin error "
            f"{rk['max_margin_error']:.2g}); the margins may contradict each other"
        )
    w_pop = rk["weights"]
    w_samp = np.ones(len(df)) if weight_column is None else df[weight_column].to_numpy(dtype=float)
    clusters = None if cluster_column is None else df[cluster_column]
    samp = design_group_rates(y, grp, weights=w_samp, clusters=clusters,
                              confidence_level=confidence_level)  # fmt: skip
    pop = design_group_rates(y, grp, weights=w_pop, clusters=clusters,
                             confidence_level=confidence_level)  # fmt: skip
    names = [g for g in pop["names"] if pop["groups"][g]["weight_total"] > 0]
    if len(names) < 2:
        return refuse(f"fewer than two groups of {attribute!r} keep a row after raking")
    if reference_group is not None:
        ref = _label(reference_group)
        if ref not in names:
            return refuse(f"the reference group {ref!r} has no row after raking")
        ref_basis = "declared"
    else:
        ref = max(names, key=lambda g: (pop["groups"][g]["rate"], g))
        ref_basis = "highest population rate"
    others = [g for g in names if g != ref]

    # Bootstrap of the population figures, re-raking in every draw.
    rng = np.random.default_rng(seed)
    if cluster_column is not None:
        cl_codes, cl_index = pd.factorize(df[cluster_column], use_na_sentinel=False)
        n_units = len(cl_index)
    else:
        cl_codes, n_units = None, len(df)
    members = (
        None
        if cl_codes is None
        else pd.Series(np.arange(len(df))).groupby(cl_codes).apply(lambda s: s.to_numpy())
    )
    draws: Dict[str, List[float]] = {g: [] for g in names}
    diffs: Dict[str, List[float]] = {g: [] for g in others}
    failed = 0
    for _ in range(n_bootstrap):
        picks = rng.integers(0, n_units, size=n_units)
        if cl_codes is None:
            idx = picks
        else:
            assert members is not None
            idx = np.concatenate([members.iloc[c] for c in picks])
        sub = df.iloc[idx]
        r_b = _old_rake(sub, use, weight_column=weight_column, max_iter=max_iter)
        if r_b["status"] != "raked":
            failed += 1
            continue
        wb = r_b["weights"]
        yb = y[idx]
        gb = sub[attribute].map(lambda v: None if pd.isna(v) else _label(v)).to_numpy(dtype=object)
        rates_b: Dict[str, float] = {}
        for g in names:
            m = (gb == g) & np.isfinite(yb) & (wb > 0)
            s = wb[m].sum()
            rates_b[g] = float((wb[m] * yb[m]).sum() / s) if s > 0 else float("nan")
        if any(not np.isfinite(rates_b[g]) for g in names):
            failed += 1
            continue
        for g in names:
            draws[g].append(rates_b[g])
        for g in others:
            diffs[g].append(rates_b[g] - rates_b[ref])
    if failed > 0.1 * n_bootstrap:
        return refuse(
            f"{failed} of {n_bootstrap} bootstrap draws could not be raked or lost a group; "
            f"the sample is too thin in some weighting cell for an interval"
        )
    lo_q, hi_q = (1 - confidence_level) / 2, 1 - (1 - confidence_level) / 2

    def side(est: Mapping[str, Any], boot: bool) -> Dict[str, Any]:
        groups = {}
        for g in names:
            row = est["groups"][g]
            interval = (
                [float(np.quantile(draws[g], lo_q)), float(np.quantile(draws[g], hi_q))]
                if boot
                else row["interval"]
            )
            groups[g] = {
                "n": row["n"],
                "n_effective": row["n_effective"],
                "rate": row["rate"],
                "interval": interval,
            }
        comps = []
        for g in others:
            d = design_difference(est, g, ref)
            ci = (
                [float(np.quantile(diffs[g], lo_q)), float(np.quantile(diffs[g], hi_q))]
                if boot
                else d["ci"]
            )
            comps.append({"group": g, "reference_group": ref, "difference": d["value"], "ci": ci})
        return {"groups": groups, "comparisons": comps}

    sample_side = side(samp, False)
    pop_side = side(pop, True)
    shift = []
    for cs, cp in zip(sample_side["comparisons"], pop_side["comparisons"]):
        shift.append(
            {
                "group": cs["group"],
                "sample_difference": cs["difference"],
                "population_difference": cp["difference"],
                "change": cp["difference"] - cs["difference"],
            }
        )
    worst = max(shift, key=lambda s: abs(s["change"])) if shift else None
    return {
        **base,
        "status": "measured",
        "reason": None,
        "reference_group": ref,
        "reference_basis": ref_basis,
        "sample": sample_side,
        "population": pop_side,
        "shift": shift,
        "n_bootstrap_used": n_bootstrap - failed,
        "statement": (
            f"Raked to {len(use)} population margin(s), the reweighted rows are worth about "
            f"{rk['kish_n_effective']:.0f} independent rows. "
            + (
                f"The largest change is for {worst['group']}: a gap of "
                f"{worst['sample_difference']:+.3f} in the sample is "
                f"{worst['population_difference']:+.3f} in the population."
                if worst
                else ""
            )
        ),
    }


# fmt: on


def _same(a: Any, b: Any, path: str = "") -> None:
    """Assert two results are identical, floats to the bit."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), path
        for k in a:
            _same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype, path
        np.testing.assert_array_equal(a, b, err_msg=path, strict=True)
    elif isinstance(a, float):
        assert isinstance(b, float), path
        assert (np.isnan(a) and np.isnan(b)) or a == b, f"{path}: {a!r} != {b!r}"
    else:
        assert type(a) is type(b) and a == b, f"{path}: {a!r} != {b!r}"


def _without_later_keys(res: Dict[str, Any]) -> Dict[str, Any]:
    """The result less the keys added after the reference was frozen.

    G2-03 fix (2026-12-01): ``constant_groups`` and each comparison's
    ``reason``, which the reference cannot carry. Every frame here has an
    outcome that varies within each group, so they must be empty and None.
    """
    assert res["constant_groups"] == []
    out = {k: v for k, v in res.items() if k != "constant_groups"}
    for side in ("sample", "population"):
        comps = out[side]["comparisons"]
        assert all(c["reason"] is None for c in comps)
        out[side] = {
            **out[side],
            "comparisons": [{k: v for k, v in c.items() if k != "reason"} for c in comps],
        }
    return out


def _frame(n: int, seed: int, *, weights: bool, holes: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.choice(["Young", "young", "old", "OLD"], size=n, p=[0.5, 0.3, 0.15, 0.05])
    region = rng.choice(["n", "s", "e", "x"], size=n, p=[0.45, 0.35, 0.17, 0.03])
    grp = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.35, 0.15])
    p = 0.4 + 0.2 * (np.char.lower(age.astype(str)) == "old") - 0.1 * (grp == "B")
    df = pd.DataFrame(
        {
            "age": age.astype(object),
            "region": region.astype(object),
            "group": grp.astype(object),
            "approved": (rng.random(n) < p).astype(int),
            "person": rng.integers(0, max(2, n // 4), size=n),
        }
    )
    if weights:
        df["w"] = rng.gamma(2.0, 1.0, size=n)
        df.loc[rng.random(n) < 0.02, "w"] = np.nan
        df.loc[rng.random(n) < 0.02, "w"] = 0.0
    if holes:
        for col in ["age", "region", "group"]:
            df.loc[rng.random(n) < 0.03, col] = None
        df["approved"] = df["approved"].astype(float)
        df.loc[rng.random(n) < 0.03, "approved"] = np.nan
    return df


MARGINS = {
    "age": {"young": 0.35, "Old": 0.65},
    "region": {"N": 30, "s": 50, "e": 20, "w": 0},
}

CASES = [
    # seed, n, weights, holes, clusters
    (1, 600, False, False, False),
    (2, 600, True, False, False),
    (3, 800, False, True, False),
    (4, 800, True, True, False),
    (5, 900, False, False, True),
    (6, 900, True, True, True),
]


@pytest.mark.parametrize("seed,n,weights,holes,clusters", CASES)
def test_same_result_as_the_previous_code_for_the_same_seed(seed, n, weights, holes, clusters):
    df = _frame(n, seed, weights=weights, holes=holes)
    kw = dict(
        weight_column="w" if weights else None,
        cluster_column="person" if clusters else None,
        n_bootstrap=120,
        seed=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new = poststratified_disparity(df, "approved", "group", MARGINS, **kw)
        old = _old_poststratified_disparity(df, "approved", "group", MARGINS, **kw)
    assert new["status"] == "measured", new.get("reason")
    _same(_without_later_keys(new), old)
    _same(
        rake(df, MARGINS, weight_column=kw["weight_column"]),
        _old_rake(df, MARGINS, weight_column=kw["weight_column"]),
    )


def test_same_result_when_some_draws_lose_a_rare_category():
    """A category four rows carry: a few draws miss it and are dropped, in both."""
    df = _frame(500, 11, weights=False, holes=False)
    df["band"] = "common"
    df.loc[df.index[:4], "band"] = "rare"
    margins = {"band": {"common": 0.7, "rare": 0.3}, "age": MARGINS["age"]}
    new = poststratified_disparity(df, "approved", "group", margins, n_bootstrap=200, seed=3)
    old = _old_poststratified_disparity(df, "approved", "group", margins, n_bootstrap=200, seed=3)
    assert new["status"] == "measured"
    assert 0 < 200 - new["n_bootstrap_used"] <= 20
    _same(_without_later_keys(new), old)


def test_same_refusal_when_a_margin_names_a_category_the_sample_lacks():
    df = _frame(400, 12, weights=True, holes=True)
    margins = {"age": {"young": 0.3, "old": 0.5, "middle": 0.2}}
    new = poststratified_disparity(df, "approved", "group", margins, weight_column="w")
    old = _old_poststratified_disparity(df, "approved", "group", margins, weight_column="w")
    assert new["status"] == "could_not_check" and "middle" in new["reason"]
    _same(new, old)
    _same(rake(df, margins, weight_column="w"), _old_rake(df, margins, weight_column="w"))


@pytest.mark.parametrize(
    "values,margin",
    [
        # Values that compare equal but print apart are matched by what they print as.
        ([1, 1.0, True, "1", None, "TRUE"], {"1": 0.5, "1.0": 0.2, "true": 0.3}),
        ([0.0, -0.0, np.nan, 2.5], {"0.0": 0.6, "-0.0": 0.2, "2.5": 0.2}),
        (["a", "A", " b ", None], {"a": 0.5, "B": 0.5}),
    ],
)
def test_matching_of_awkward_values_is_unchanged(values, margin):
    rng = np.random.default_rng(13)
    n = 300
    col = pd.Series([values[i % len(values)] for i in rng.permutation(n)], dtype=object)
    if all(isinstance(v, float) for v in values):
        col = col.astype(float)
    df = pd.DataFrame({"m": col, "w": rng.gamma(2.0, 1.0, size=n)})
    for kind in [col.dtype, "category"]:
        frame = df.assign(m=df["m"].astype(kind)) if kind == "category" else df
        new_t, new_c, new_i = W._match_margins(frame, {"m": margin})
        old_t, old_c, old_i = _old_match_margins(frame, {"m": margin})
        _same(new_t, old_t)
        _same(new_i, old_i)
        keys = list(new_t["m"])
        as_keys = np.array([keys[j] if j >= 0 else None for j in new_c["m"]], dtype=object)
        named = np.array([v is not None and v in new_t["m"] for v in old_c["m"]])
        assert np.array_equal(new_c["m"] >= 0, named)
        assert np.array_equal(as_keys[named], old_c["m"][named])
        _same(rake(frame, {"m": margin}, weight_column="w"),
              _old_rake(frame, {"m": margin}, weight_column="w"))  # fmt: skip


def test_rows_are_matched_once_per_call_not_once_per_draw(monkeypatch):
    calls = []
    real = W._match_margins

    def counting(df, margins):
        calls.append(len(df))
        return real(df, margins)

    monkeypatch.setattr(W, "_match_margins", counting)
    df = _frame(400, 14, weights=False, holes=False)
    out = W.poststratified_disparity(df, "approved", "group", MARGINS, n_bootstrap=100)
    assert out["status"] == "measured"
    assert calls == [400]


def test_refusals_still_raise_the_same_errors():
    df = _frame(200, 15, weights=False, holes=False)
    with pytest.raises(ConfigurationError):
        rake(df, {"nope": {"a": 1}})
    with pytest.raises(ConfigurationError):
        rake(df, {"age": {"young": 0, "old": -1}})
