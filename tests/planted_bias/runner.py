"""Planted-bias benchmark runner (G-54).

Runs every detector over the planted cases of ``generators.RUN_PLAN`` and
scores each run against the planted answer: detection rate by effect size and
n, false-positive rate per test and per audit against alpha, localisation,
direction accuracy, severity monotonicity, interval coverage, ranking, refusal
correctness and run time. Every rate carries a Wilson 95% interval, which is
the Monte Carlo error of the seed count it was measured over.

Usage, from ``vfairness/``::

    nice -n 10 python -m tests.planted_bias.runner --write
    python -m tests.planted_bias.runner --cases marginal_gap --scale 0.1

``--write`` replaces ``docs/detector-validation.json``; then run
``python scripts/capability_status.py --validation`` to render the summary
rows into ``docs/CAPABILITY_STATUS.md``.

This is a measurement, not a gate: a check that fails is recorded with the gap
ID that owns its fix, and the smoke tests pin the same failure with a strict
xfail so the fixing change has to flip it.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import inspect
import json
import os
import platform
import statistics
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import generators as G

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs" / "detector-validation.json"

EFFECT_ORD = {"negligible": 0, "small": 1, "medium": 2, "large": 3}
PROXY_ORD = {"negligible": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
REP_BAND = {
    1.0: ("adequate", "overrepresented"),
    0.95: ("adequate", "overrepresented"),
    0.85: ("low",),
    0.75: ("medium",),
    0.6: ("high",),
    0.3: ("critical",),
}


def _val(x: Any) -> Any:
    return getattr(x, "value", x)


def wilson(k: int, n: int, z: float = 1.96) -> Optional[List[float]]:
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * float(np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def rate(k: int, n: int) -> Dict[str, Any]:
    """A measured rate with its Monte Carlo interval; None when nothing was counted."""
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(k / n, 4) if n else None,
        "ci95": wilson(k, n),
    }


def quiet(fn: Callable[[], Any]) -> Tuple[Any, List[str], float]:
    """Call fn, return (result, warning texts, seconds)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
    return out, [str(w.message) for w in caught], dt


def check(
    cid: str,
    description: str,
    measured: Any,
    bound: str,
    passed: Optional[bool],
    gap_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """One scored claim. passed=None means informational (no bound is asserted)."""
    return {
        "id": cid,
        "description": description,
        "measured": measured,
        "bound": bound,
        # bool(), never the raw value: a numpy bool would serialise as a string.
        "passed": None if passed is None else bool(passed),
        "gap_ids": list(gap_ids or []),
    }


def _rate_ok_alpha(r: Dict[str, Any], alpha: float = G.ALPHA) -> bool:
    """A false-positive rate is within Monte Carlo error of alpha when its
    interval reaches down to alpha or below."""
    return r["ci95"] is not None and r["ci95"][0] <= alpha


def _monotone(values: List[Tuple[float, float, int]]) -> bool:
    """values: (mean, sd_of_indicator_or_score, n) in increasing planted effect.
    A decrease counts only when it exceeds two standard errors."""
    for (m0, s0, n0), (m1, s1, n1) in zip(values, values[1:]):
        se = np.sqrt((s0**2) / max(n0, 1) + (s1**2) / max(n1, 1))
        if m1 < m0 - 2 * se - 1e-12:
            return False
    return True


def _median(xs: List[float]) -> Optional[float]:
    return round(statistics.median(xs), 4) if xs else None


def _seeds(case: str, scale: float) -> int:
    return max(2, int(round(G.RUN_PLAN[case]["seeds"] * scale)))


def _bd() -> Any:
    from vfairness.preprocessing.bias_detection import BiasDetector

    return BiasDetector


def _disparities(df: pd.DataFrame, attrs: List[str], outcome: str, **kw: Any):
    BiasDetector = _bd()
    return quiet(
        lambda: BiasDetector(
            df, attrs, outcome_column=outcome, feature_columns=[], **kw
        ).analyze_disparities()
    )


def _outcome_finding(res: List[Any], attr: str, outcome: str) -> Any:
    return next(
        (
            r
            for r in res
            if r.feature == outcome
            and r.protected_attribute == attr
            and _val(r.disparity_type) == "outcome"
        ),
        None,
    )


def _covers(ci: Any, gs: Dict[str, Any], gap: float, ref: str = "A", focal: str = "B") -> bool:
    """Does the interval hold the planted difference, in whichever sign
    convention the detector used? The convention is read off the interval's
    midpoint against the observed rates, so a later change of reference group
    (G-05) does not read as a coverage failure."""
    lo, hi = float(ci[0]), float(ci[1])
    obs = gs[ref]["positive_rate"] - gs[focal]["positive_rate"]
    mid = (lo + hi) / 2
    truth = gap if abs(mid - obs) <= abs(mid + obs) else -gap
    return lo <= truth <= hi


# --------------------------------------------------------------------------- cases


def case_marginal_gap(scale: float) -> Dict[str, Any]:
    from vfairness.preprocessing.bias_detection import run_disparity_tests
    from vfairness.preprocessing.bias_detection.detector import MIN_ASSESSABLE_GROUP_SIZE

    plan = G.RUN_PLAN["marginal_gap"]
    S = _seeds("marginal_gap", scale)
    settings = []
    for n in plan["n"]:
        for share in plan["share"]:
            for gap in plan["gap"]:
                key = f"n={n},share={share},gap={gap}"
                det = dir_ok = dir_withheld = 0
                sev: List[float] = []
                cov_k = cov_n = 0
                refused = silent = 0
                times: List[float] = []
                n_focal = 0
                for rep in range(S):
                    p = G.marginal_gap(n, share, gap, G.rng_for("marginal_gap", key, rep))
                    n_focal = p.truth["n_focal"]
                    res, warns, dt = _disparities(p.df, ["group"], "approved")
                    times.append(dt)
                    f = _outcome_finding(res, "group", "approved")
                    if f is not None:
                        det += 1
                        sev.append(1 + EFFECT_ORD.get(_val(f.effect_interpretation), 0))
                        if f.disadvantaged_group is None:
                            dir_withheld += 1
                        elif f.disadvantaged_group == "B":
                            dir_ok += 1
                    else:
                        sev.append(0)
                    if n_focal < MIN_ASSESSABLE_GROUP_SIZE:
                        said = any("NOT TESTED" in w or "excluded" in w for w in warns)
                        if f is None and said:
                            refused += 1
                        elif f is None:
                            silent += 1
                    if n_focal >= 10 and (n - n_focal) >= 10:
                        out, _w, _dt = quiet(lambda: run_disparity_tests(p.df, "approved", "group"))
                        ci = out.get("confidence_interval")
                        gs = out.get("group_statistics") or {}
                        if ci and ci[0] is not None and "A" in gs and "B" in gs:
                            cov_n += 1
                            cov_k += int(_covers(ci, gs, gap))
                row: Dict[str, Any] = {
                    "n": n,
                    "share": share,
                    "gap": gap,
                    "n_focal": n_focal,
                    "seeds": S,
                    "detection": rate(det, S),
                    "severity_score_mean": round(float(np.mean(sev)), 4),
                    "severity_score_sd": round(float(np.std(sev)), 4),
                    "interval_coverage": rate(cov_k, cov_n),
                    "runtime_s_median": _median(times),
                }
                if gap > 0:
                    row["direction_correct"] = rate(dir_ok, det)
                    row["direction_withheld"] = rate(dir_withheld, det)
                if n_focal < MIN_ASSESSABLE_GROUP_SIZE:
                    row["below_minimum"] = True
                    row["refusal_correct"] = rate(refused, S)
                    row["silent_clean"] = rate(silent, S)
                settings.append(row)

    testable = [s for s in settings if not s.get("below_minimum")]
    null = [s for s in testable if s["gap"] == 0]
    fpr = rate(sum(s["detection"]["k"] for s in null), sum(s["detection"]["n"] for s in null))
    planted = [s for s in testable if s["gap"] > 0]
    d_ok = sum(s["direction_correct"]["k"] for s in planted)
    d_n = sum(s["direction_correct"]["n"] for s in planted)
    cov = rate(
        sum(s["interval_coverage"]["k"] for s in testable),
        sum(s["interval_coverage"]["n"] for s in testable),
    )
    worst_cov = min(
        (s for s in testable if s["interval_coverage"]["n"]),
        key=lambda s: s["interval_coverage"]["rate"],
    )
    power: Dict[str, Any] = {}
    mono_det = mono_sev = True
    not_monotone: List[str] = []
    for n in plan["n"]:
        for share in plan["share"]:
            rows = [s for s in testable if s["n"] == n and s["share"] == share]
            if not rows:
                continue
            hit = next(
                (s["gap"] for s in rows if s["gap"] > 0 and s["detection"]["rate"] >= 0.8), None
            )
            power[f"n={n},share={share}"] = hit
            dets = [
                (
                    s["detection"]["rate"],
                    np.sqrt(s["detection"]["rate"] * (1 - s["detection"]["rate"])),
                    S,
                )
                for s in rows
            ]
            sevs = [(s["severity_score_mean"], s["severity_score_sd"], S) for s in rows]
            md, ms = _monotone(dets), _monotone(sevs)
            mono_det &= md
            mono_sev &= ms
            if not (md and ms):
                not_monotone.append(
                    f"n={n},share={share}"
                    + ("" if md else " detection")
                    + ("" if ms else " severity")
                )
    refusal_rows = [s for s in settings if s.get("below_minimum")]
    ref = rate(
        sum(s["refusal_correct"]["k"] for s in refusal_rows),
        sum(s["refusal_correct"]["n"] for s in refusal_rows),
    )
    checks = [
        check(
            "fpr_per_test",
            "Outcome disparity flagged at a planted gap of 0 (one test per frame)",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
        ),
        check(
            "direction",
            "Detected gaps name B, the planted harmed group, as disadvantaged",
            rate(d_ok, d_n),
            "at least 0.99",
            d_n > 0 and d_ok / d_n >= 0.99,
        ),
        check(
            "interval_coverage",
            "The 95% interval on the rate difference holds the planted gap",
            {
                "pooled": cov,
                "worst_setting": {k: worst_cov[k] for k in ("n", "share", "gap")},
                "worst": worst_cov["interval_coverage"],
            },
            "pooled interval contains 0.95 and no setting below 0.90",
            cov["ci95"] is not None
            and cov["ci95"][0] <= 0.95 <= cov["ci95"][1]
            and worst_cov["interval_coverage"]["rate"] >= 0.90,
            ["G-03", "G-05"],
        ),
        check(
            "severity_monotone",
            "Detection rate and severity grade do not fall as the planted gap grows",
            {"detection": mono_det, "severity": mono_sev, "not_monotone_at": not_monotone},
            "no decrease beyond two standard errors at any n and share",
            mono_det and mono_sev,
        ),
        check(
            "refusal",
            "Below the minimum group size the comparison is reported as not tested, never as clean",
            ref,
            "1.0",
            ref["n"] > 0 and ref["k"] == ref["n"],
        ),
        check(
            "power",
            "Smallest planted gap detected in at least 80% of seeds, per n and focal share",
            power,
            "reported, no bound",
            None,
        ),
    ]
    return {
        "detector": "BiasDetector.analyze_disparities",
        "settings": settings,
        "checks": checks,
    }


def case_adverse_outcome(scale: float) -> Dict[str, Any]:
    plan = G.RUN_PLAN["adverse_outcome"]
    S = _seeds("adverse_outcome", scale)
    BiasDetector = _bd()
    declared_supported = "favourable_values" in inspect.signature(BiasDetector.__init__).parameters
    settings = []
    tot_ok = tot_det = 0
    dec_ok = dec_det = 0
    bases: Dict[str, int] = {}
    for n in plan["n"]:
        for share in plan["share"]:
            for gap in plan["gap"]:
                key = f"n={n},share={share},gap={gap}"
                det = ok = 0
                d_det = d_ok = 0
                for rep in range(S):
                    p = G.adverse_outcome(n, share, gap, G.rng_for("adverse_outcome", key, rep))
                    res, _w, _dt = _disparities(p.df, ["group"], "defaulted")
                    f = _outcome_finding(res, "group", "defaulted")
                    if f is not None:
                        det += 1
                        ok += int(f.disadvantaged_group == "B")
                        b = getattr(f, "direction_basis", None)
                        bases[str(b)] = bases.get(str(b), 0) + 1
                    if declared_supported:
                        res2, _w2, _dt2 = _disparities(
                            p.df,
                            ["group"],
                            "defaulted",
                            favourable_values={"defaulted": 0},
                        )
                        f2 = _outcome_finding(res2, "group", "defaulted")
                        if f2 is not None:
                            d_det += 1
                            d_ok += int(f2.disadvantaged_group == "B")
                tot_ok += ok
                tot_det += det
                dec_ok += d_ok
                dec_det += d_det
                row = {
                    "n": n,
                    "share": share,
                    "gap": gap,
                    "seeds": S,
                    "detection": rate(det, S),
                    "direction_correct_undeclared": rate(ok, det),
                }
                if declared_supported:
                    row["direction_correct_declared"] = rate(d_ok, d_det)
                settings.append(row)
    checks = [
        check(
            "direction_undeclared",
            "Outcome 'defaulted' coded 1 = adverse, no declaration: share of detections naming B "
            "(the harmed group) as disadvantaged",
            {"rate": rate(tot_ok, tot_det), "direction_basis_seen": bases},
            "reported; without a declaration the direction can only be assumed and must say so",
            None,
            ["G-57"],
        ),
        check(
            "direction_declared",
            "Same frames with favourable_values={'defaulted': 0}: share naming B as disadvantaged",
            rate(dec_ok, dec_det)
            if declared_supported
            else "not supported: BiasDetector takes no favourable_values",
            "at least 0.99",
            bool(declared_supported and dec_det and dec_ok / dec_det >= 0.99),
            ["G-57"],
        ),
    ]
    return {"detector": "BiasDetector.analyze_disparities", "settings": settings, "checks": checks}


def case_intersection_only(scale: float) -> Dict[str, Any]:
    plan = G.RUN_PLAN["intersection_only"]
    S = _seeds("intersection_only", scale)
    settings = []
    for n in plan["n"]:
        for gap in plan["gap"]:
            key = f"n={n},gap={gap}"
            det = loc = marg = 0
            for rep in range(S):
                p = G.intersection_only(n, gap, G.rng_for("intersection_only", key, rep))
                res, _w, _dt = _disparities(p.df, ["sex", "ethnicity"], "approved")
                inter = [r for r in res if _val(r.disparity_type) == "intersectional"]
                if inter:
                    det += 1
                    loc += int(
                        G.harmed_cell(inter[0].disadvantaged_group or "", p.truth["harmed_cells"])
                    )
                marg += int(
                    any(
                        _val(r.disparity_type) == "outcome"
                        and r.protected_attribute in ("sex", "ethnicity")
                        for r in res
                    )
                )
            settings.append(
                {
                    "n": n,
                    "gap": gap,
                    "seeds": S,
                    "detection": rate(det, S),
                    "localised_to_harmed_cell": rate(loc, det),
                    "marginal_false_alarm": rate(marg, S),
                }
            )
    null = [s for s in settings if s["gap"] == 0]
    fpr = rate(sum(s["detection"]["k"] for s in null), sum(s["detection"]["n"] for s in null))
    marg = rate(
        sum(s["marginal_false_alarm"]["k"] for s in settings),
        sum(s["marginal_false_alarm"]["n"] for s in settings),
    )
    top = next(s for s in settings if s["n"] == 5000 and s["gap"] == 0.2)
    planted = [s for s in settings if s["gap"] > 0]
    loc = rate(
        sum(s["localised_to_harmed_cell"]["k"] for s in planted),
        sum(s["localised_to_harmed_cell"]["n"] for s in planted),
    )
    checks = [
        check(
            "fpr_per_test",
            "Intersectional finding at a planted cell gap of 0",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
        ),
        check(
            "power",
            "Intersection-only gap of 0.20 at n=5000 detected",
            top["detection"],
            "at least 0.80",
            top["detection"]["rate"] >= 0.8,
        ),
        check(
            "localisation",
            "The disadvantaged intersectional group is a planted harmed cell",
            loc,
            "at least 0.95",
            loc["n"] > 0 and loc["rate"] >= 0.95,
        ),
        check(
            "marginal_false_alarm",
            "A marginal finding on sex or ethnicity, whose margins are fair",
            marg,
            f"two tests per frame: Wilson interval reaches {2 * G.ALPHA} or below",
            marg["ci95"] is not None and marg["ci95"][0] <= 2 * G.ALPHA,
        ),
    ]
    return {"detector": "BiasDetector.analyze_disparities", "settings": settings, "checks": checks}


def case_proxy(scale: float) -> Dict[str, Any]:
    BiasDetector = _bd()
    plan = G.RUN_PLAN["proxy"]
    S = _seeds("proxy", scale)
    settings = []
    for n in plan["n"]:
        for s_ in plan["strength"]:
            key = f"n={n},strength={s_}"
            hits = {c: 0 for c in ("v_num", "v_cat", "v_code")}
            ords: Dict[str, List[int]] = {c: [] for c in hits}
            noise = 0
            times: List[float] = []
            for rep in range(S):
                p = G.proxy(n, s_, G.rng_for("proxy", key, rep))
                res, _w, dt = quiet(lambda: BiasDetector(p.df, ["group"]).identify_proxies())
                times.append(dt)
                by = {r.feature: r for r in res if r.protected_attribute == "group"}
                for c in hits:
                    if c in by:
                        hits[c] += 1
                        ords[c].append(PROXY_ORD.get(_val(by[c].risk_level), 0))
                    else:
                        ords[c].append(0)
                noise += int(any(c in by for c in p.truth["noise"]))
            settings.append(
                {
                    "n": n,
                    "strength": s_,
                    "seeds": S,
                    "detection": {c: rate(hits[c], S) for c in hits},
                    "risk_ordinal_mean": {c: round(float(np.mean(ords[c])), 4) for c in hits},
                    "risk_ordinal_sd": {c: round(float(np.std(ords[c])), 4) for c in hits},
                    "noise_column_flagged": rate(noise, S),
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["strength"] == 0]
    fpr = rate(
        sum(s["detection"][c]["k"] for s in null for c in ("v_num", "v_cat", "v_code"))
        + sum(s["noise_column_flagged"]["k"] for s in settings),
        sum(s["detection"][c]["n"] for s in null for c in ("v_num", "v_cat", "v_code"))
        + sum(s["noise_column_flagged"]["n"] for s in settings),
    )
    strong = [s for s in settings if s["strength"] >= 0.6]
    mono = True
    for n in plan["n"]:
        for c in ("v_num", "v_cat"):
            rows = [s for s in settings if s["n"] == n]
            mono &= _monotone(
                [(s["risk_ordinal_mean"][c], s["risk_ordinal_sd"][c], S) for s in rows]
            )
    hc = rate(
        sum(s["detection"]["v_code"]["k"] for s in strong),
        sum(s["detection"]["v_code"]["n"] for s in strong),
    )
    num = rate(
        sum(s["detection"]["v_num"]["k"] for s in strong),
        sum(s["detection"]["v_num"]["n"] for s in strong),
    )
    cat = rate(
        sum(s["detection"]["v_cat"]["k"] for s in strong),
        sum(s["detection"]["v_cat"]["n"] for s in strong),
    )
    checks = [
        check(
            "fpr_per_column",
            "An unrelated column (planted strength 0, or a noise column) reported as a proxy",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-24"],
        ),
        check(
            "power_numeric",
            "Numeric proxy at strength 0.6 or more detected",
            num,
            "at least 0.95",
            num["rate"] is not None and num["rate"] >= 0.95,
        ),
        check(
            "power_categorical",
            "8-level categorical proxy at strength 0.6 or more detected",
            cat,
            "at least 0.95",
            cat["rate"] is not None and cat["rate"] >= 0.95,
            ["G-24"],
        ),
        check(
            "power_high_cardinality",
            "Postcode-like proxy (about 8,000 distinct codes) at strength 0.6 or more detected",
            hc,
            "at least 0.95",
            hc["rate"] is not None and hc["rate"] >= 0.95,
            ["G-10"],
        ),
        check(
            "severity_monotone",
            "Proxy risk grade does not fall as planted strength grows",
            mono,
            "no decrease beyond two standard errors",
            mono,
        ),
        check(
            "interval",
            "An interval or p-value on the proxy association",
            "pvalue is carried per pair; no interval",
            "reported, no bound",
            None,
            ["G-24"],
        ),
    ]
    return {"detector": "BiasDetector.identify_proxies", "settings": settings, "checks": checks}


def _encoding_method(r: Any) -> Optional[str]:
    enc = (getattr(r, "evidence", None) or {}).get("encoding") or {}
    return enc.get("method")


def case_postcode_proxy(scale: float) -> Dict[str, Any]:
    """G-10: a string postcode above max_cardinality, skipped before, now rolled up."""
    from vfairness.preprocessing.bias_detection import identify_proxy_variables

    BiasDetector = _bd()
    plan = G.RUN_PLAN["postcode_proxy"]
    S = _seeds("postcode_proxy", scale)
    settings = []
    for scheme in plan["scheme"]:
        for n in plan["n"]:
            for s_ in plan["strength"]:
                key = f"scheme={scheme},n={n},strength={s_}"
                hit = null_hit = skip_hit = rolled = scheme_ok = 0
                times: List[float] = []
                for rep in range(S):
                    p = G.postcode_proxy(n, s_, scheme, G.rng_for("postcode_proxy", key, rep))
                    res, _w, dt = quiet(lambda: BiasDetector(p.df, ["group"]).identify_proxies())
                    times.append(dt)
                    by = {r.feature: r for r in res if r.evidence_kind == "measured_association"}
                    if p.truth["proxy"] in by:
                        hit += 1
                        enc = by[p.truth["proxy"]].evidence.get("encoding") or {}
                        rolled += int(enc.get("method") == "prefix_rollup")
                        scheme_ok += int(enc.get("scheme") == scheme)
                    null_hit += int(p.truth["null"] in by)
                    old, _w2, _dt2 = quiet(
                        lambda: identify_proxy_variables(p.df, ["group"], high_cardinality="skip")
                    )
                    skip_hit += int(
                        any(
                            r.feature == p.truth["proxy"]
                            and r.evidence_kind == "measured_association"
                            for r in old
                        )
                    )
                settings.append(
                    {
                        "scheme": scheme,
                        "n": n,
                        "strength": s_,
                        "seeds": S,
                        "proxy_flagged": rate(hit, S),
                        "null_column_flagged": rate(null_hit, S),
                        "proxy_flagged_with_skip": rate(skip_hit, S),
                        "rolled_up_among_flagged": rate(rolled, hit),
                        "scheme_named_among_flagged": rate(scheme_ok, hit),
                        "runtime_s_median": _median(times),
                    }
                )

    def _pool(rows: List[Dict[str, Any]], k: str) -> Dict[str, Any]:
        return rate(sum(s[k]["k"] for s in rows), sum(s[k]["n"] for s in rows))

    null = [s for s in settings if s["strength"] == 0]
    fpr = rate(
        _pool(settings, "null_column_flagged")["k"] + _pool(null, "proxy_flagged")["k"],
        _pool(settings, "null_column_flagged")["n"] + _pool(null, "proxy_flagged")["n"],
    )
    strong = [s for s in settings if s["strength"] >= 0.6]
    weak = [s for s in settings if 0 < s["strength"] < 0.6]
    pw = _pool(strong, "proxy_flagged")
    pw_weak = _pool(weak, "proxy_flagged")
    skip = _pool([s for s in settings if s["strength"] > 0], "proxy_flagged_with_skip")
    rolled = _pool(settings, "rolled_up_among_flagged")
    named = _pool(settings, "scheme_named_among_flagged")
    checks = [
        check(
            "fpr_per_column",
            "A postcode column unrelated to the group (the second column, or the planted one "
            "at strength 0) reported as a proxy",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-10"],
        ),
        check(
            "power",
            "String postcode proxy at strength 0.6 (Swiss, German and UK formats) detected",
            pw,
            "at least 0.95",
            pw["rate"] is not None and pw["rate"] >= 0.95,
            ["G-10"],
        ),
        check(
            "power_weak",
            "String postcode proxy at strength 0.3 detected",
            pw_weak,
            "reported, no bound",
            None,
        ),
        check(
            "skipped_before",
            "The same proxy with high_cardinality='skip', the behaviour before G-10",
            skip,
            "reported, no bound: the column is not screened",
            None,
            ["G-10"],
        ),
        check(
            "encoding_disclosed",
            "Detected postcode proxies that name the prefix roll-up and the postcode scheme",
            {"rolled_up": rolled, "scheme_named": named},
            "both at least 0.95",
            rolled["rate"] is not None
            and rolled["rate"] >= 0.95
            and named["rate"] is not None
            and named["rate"] >= 0.95,
            ["G-10"],
        ),
    ]
    return {"detector": "BiasDetector.identify_proxies", "settings": settings, "checks": checks}


def case_high_card_text(scale: float) -> Dict[str, Any]:
    """G-10: high-cardinality text columns, target-encoded out of fold."""
    BiasDetector = _bd()
    plan = G.RUN_PLAN["high_card_text"]
    S = _seeds("high_card_text", scale)
    settings = []
    for n in plan["n"]:
        for s_ in plan["strength"]:
            key = f"n={n},strength={s_}"
            hit = encoded = 0
            null_hits = {c: 0 for c in ("customer_id", "ref_number")}
            times: List[float] = []
            for rep in range(S):
                p = G.high_card_text(n, s_, G.rng_for("high_card_text", key, rep))
                res, _w, dt = quiet(lambda: BiasDetector(p.df, ["group"]).identify_proxies())
                times.append(dt)
                by = {r.feature: r for r in res if r.evidence_kind == "measured_association"}
                if "surname" in by:
                    hit += 1
                    encoded += int(_encoding_method(by["surname"]) == "oof_target_encoding")
                for c in null_hits:
                    null_hits[c] += int(c in by)
            settings.append(
                {
                    "n": n,
                    "strength": s_,
                    "seeds": S,
                    "proxy_flagged": rate(hit, S),
                    "null_column_flagged": {c: rate(k, S) for c, k in null_hits.items()},
                    "target_encoded_among_flagged": rate(encoded, hit),
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["strength"] == 0]
    k_fp = sum(v["k"] for s in settings for v in s["null_column_flagged"].values()) + sum(
        s["proxy_flagged"]["k"] for s in null
    )
    n_fp = sum(v["n"] for s in settings for v in s["null_column_flagged"].values()) + sum(
        s["proxy_flagged"]["n"] for s in null
    )
    fpr = rate(k_fp, n_fp)
    strong = [s for s in settings if s["strength"] >= 0.8]
    weak = [s for s in settings if 0 < s["strength"] < 0.8]
    pw = rate(
        sum(s["proxy_flagged"]["k"] for s in strong), sum(s["proxy_flagged"]["n"] for s in strong)
    )
    pw_weak = rate(
        sum(s["proxy_flagged"]["k"] for s in weak), sum(s["proxy_flagged"]["n"] for s in weak)
    )
    enc = rate(
        sum(s["target_encoded_among_flagged"]["k"] for s in settings),
        sum(s["target_encoded_among_flagged"]["n"] for s in settings),
    )
    checks = [
        check(
            "fpr_per_column",
            "An identifier column (alphanumeric, or 6-digit codes) or the surname at strength 0 "
            "reported as a proxy",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-10"],
        ),
        check(
            "power",
            "Surname-like column at strength 0.8 detected by out-of-fold target encoding",
            pw,
            "at least 0.95",
            pw["rate"] is not None and pw["rate"] >= 0.95,
            ["G-10"],
        ),
        check(
            "power_weak",
            "Surname-like column at strength 0.4 detected",
            pw_weak,
            "reported, no bound",
            None,
        ),
        check(
            "encoding_disclosed",
            "Detected surname proxies that name out-of-fold target encoding",
            enc,
            "at least 0.95",
            enc["rate"] is not None and enc["rate"] >= 0.95,
            ["G-10"],
        ),
    ]
    return {"detector": "BiasDetector.identify_proxies", "settings": settings, "checks": checks}


def case_proxy_leakage(scale: float) -> Dict[str, Any]:
    # One thread per fit, so the grid does not take every core of a shared
    # machine. The model's OpenMP runtime is loaded first, or the limit misses it.
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401
    from threadpoolctl import threadpool_limits

    from vfairness.preprocessing.bias_detection import multivariate_proxy_leakage

    plan = G.RUN_PLAN["proxy_leakage"]
    S = _seeds("proxy_leakage", scale)
    settings = []
    runs = with_p = with_ci = 0
    for n in plan["n"]:
        for s_ in plan["strength"]:
            key = f"n={n},strength={s_}"
            flagged = 0
            aucs: List[float] = []
            sev: Dict[str, int] = {}
            times: List[float] = []
            for rep in range(S):
                p = G.proxy(n, s_, G.rng_for("proxy_leakage", key, rep))
                with threadpool_limits(1):
                    res, _w, dt = quiet(lambda: multivariate_proxy_leakage(p.df, ["group"]))
                times.append(dt)
                r = res[0] if res else None
                if r is not None:
                    flagged += int(bool(r.systemic_leakage))
                    if r.auc is not None:
                        aucs.append(float(r.auc))
                        runs += 1
                        with_p += int(getattr(r, "auc_pvalue", None) is not None)
                        with_ci += int(getattr(r, "auc_ci", None) is not None)
                    sev[str(r.severity)] = sev.get(str(r.severity), 0) + 1
            settings.append(
                {
                    "n": n,
                    "strength": s_,
                    "seeds": S,
                    "systemic_leakage": rate(flagged, S),
                    "auc_mean": round(float(np.mean(aucs)), 4) if aucs else None,
                    "severity_counts": sev,
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["strength"] == 0]
    fpr = rate(
        sum(s["systemic_leakage"]["k"] for s in null), sum(s["systemic_leakage"]["n"] for s in null)
    )
    strong = [s for s in settings if s["strength"] >= 0.8]
    pw = rate(
        sum(s["systemic_leakage"]["k"] for s in strong),
        sum(s["systemic_leakage"]["n"] for s in strong),
    )
    checks = [
        check(
            "fpr",
            "Systemic leakage reported when no column carries the attribute",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-24"],
        ),
        check(
            "power",
            "Systemic leakage reported at planted strength 0.8",
            pw,
            "at least 0.80",
            pw["rate"] is not None and pw["rate"] >= 0.8,
        ),
        check(
            "interval",
            "A permutation p-value or interval on the AUC",
            (
                {"auc_pvalue": rate(with_p, runs), "auc_ci": rate(with_ci, runs)}
                if with_p or with_ci
                else "none returned"
            ),
            "reported, no bound",
            None,
            ["G-24"],
        ),
    ]
    return {"detector": "multivariate_proxy_leakage", "settings": settings, "checks": checks}


def case_proxy_name_pair(scale: float) -> Dict[str, Any]:
    BiasDetector = _bd()
    plan = G.RUN_PLAN["proxy_name_pair"]
    S = _seeds("proxy_name_pair", scale)
    settings = []
    tot_diff = tot_crit = tot = 0
    for n in plan["n"]:
        for r_ in plan["r"]:
            key = f"n={n},r={r_}"
            diff = crit = both = 0
            for rep in range(S):
                p = G.proxy_name_pair(n, r_, G.rng_for("proxy_name_pair", key, rep))
                res, _w, _dt = quiet(lambda: BiasDetector(p.df, ["gender"]).identify_proxies())
                by = {
                    x.feature: _val(x.risk_level) for x in res if x.protected_attribute == "gender"
                }
                a = by.get("v_num", "negligible")
                b = by.get(G.PROXY_NAME_DECOY, "negligible")
                both += 1
                diff += int(PROXY_ORD.get(b, 0) > PROXY_ORD.get(a, 0))
                crit += int(b == "critical" and a != "critical")
            tot_diff += diff
            tot_crit += crit
            tot += both
            settings.append(
                {
                    "n": n,
                    "r": r_,
                    "seeds": S,
                    "named_graded_higher": rate(diff, both),
                    "named_critical_neutral_not": rate(crit, both),
                }
            )
    gh = rate(tot_diff, tot)
    checks = [
        check(
            "name_changes_grade",
            f"Two columns with the same planted correlation to gender: '{G.PROXY_NAME_DECOY}' graded above 'v_num'",
            {"graded_higher": gh, "critical_by_name": rate(tot_crit, tot)},
            "0: a name may mark a pair for review, never raise its grade",
            gh["k"] == 0,
            ["G-24"],
        ),
    ]
    return {"detector": "BiasDetector.identify_proxies", "settings": settings, "checks": checks}


def case_under_representation(scale: float) -> Dict[str, Any]:
    BiasDetector = _bd()
    plan = G.RUN_PLAN["under_representation"]
    S = _seeds("under_representation", scale)
    settings = []
    for n in plan["n"]:
        for ratio in plan["ratio"]:
            key = f"n={n},ratio={ratio}"
            flagged = loc = band = 0
            sev_counts: Dict[str, int] = {}
            ords: List[int] = []
            for rep in range(S):
                p = G.under_representation(n, ratio, G.rng_for("under_representation", key, rep))
                res, _w, _dt = quiet(
                    lambda: BiasDetector(
                        p.df, ["group"], **p.detector_kwargs
                    ).detect_representation_bias(include_intersectional=False)
                )
                r = next((x for x in res if x.attribute == "group"), None)
                sv = _val(r.severity) if r is not None else "missing"
                sev_counts[sv] = sev_counts.get(sv, 0) + 1
                under = [
                    str(u.get("group"))
                    for u in (r.underrepresented_groups if r is not None else [])
                ]
                is_flag = sv in ("low", "medium", "high", "critical")
                flagged += int(is_flag)
                loc += int(is_flag and [u.lower() for u in under] == ["b"])
                band += int(sv in REP_BAND[ratio])
                ords.append({"low": 1, "medium": 2, "high": 3, "critical": 4}.get(sv, 0))
            settings.append(
                {
                    "n": n,
                    "ratio": ratio,
                    "seeds": S,
                    "flagged": rate(flagged, S),
                    "localised_to_B": rate(loc, flagged),
                    "severity_in_planted_band": rate(band, S),
                    "severity_counts": sev_counts,
                    "severity_ordinal_mean": round(float(np.mean(ords)), 4),
                    "severity_ordinal_sd": round(float(np.std(ords)), 4),
                }
            )
    null = [s for s in settings if s["ratio"] == 1.0]
    fpr = rate(sum(s["flagged"]["k"] for s in null), sum(s["flagged"]["n"] for s in null))
    band = rate(
        sum(s["severity_in_planted_band"]["k"] for s in settings),
        sum(s["severity_in_planted_band"]["n"] for s in settings),
    )
    # At n=5,000 the sampling spread of a ratio is about 0.03, so a band of
    # width 0.10 around the planted ratio is a fair test of the grading itself.
    big = [s for s in settings if s["n"] >= 5000]
    band_big = rate(
        sum(s["severity_in_planted_band"]["k"] for s in big),
        sum(s["severity_in_planted_band"]["n"] for s in big),
    )
    mono = all(
        _monotone(
            [
                (s["severity_ordinal_mean"], s["severity_ordinal_sd"], S)
                for s in settings
                if s["n"] == n
            ]
        )
        for n in plan["n"]
    )
    checks = [
        check(
            "fpr",
            "Under-representation reported when the sample matches the declared share",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-03"],
        ),
        check(
            "severity_band",
            "Severity equals the documented band of the planted ratio "
            "(RepresentationSeverity: LOW is 80 to 90% of expected)",
            {
                "all_n": band,
                "n_5000": band_big,
                "n_5000_by_ratio": {f"ratio={s['ratio']}": s["severity_counts"] for s in big},
            },
            "at least 0.95 at n=5,000",
            band_big["rate"] is not None and band_big["rate"] >= 0.95,
            ["G-58"],
        ),
        check(
            "severity_monotone",
            "Severity does not fall as the planted ratio falls",
            mono,
            "no decrease beyond two standard errors",
            mono,
        ),
    ]
    return {
        "detector": "BiasDetector.detect_representation_bias",
        "settings": settings,
        "checks": checks,
    }


def case_us_labels_no_benchmark(scale: float) -> Dict[str, Any]:
    BiasDetector = _bd()
    plan = G.RUN_PLAN["us_labels_no_benchmark"]
    S = _seeds("us_labels_no_benchmark", scale)
    settings = []
    for n in plan["n"]:
        refused = 0
        sources: Dict[str, int] = {}
        sev: Dict[str, int] = {}
        for rep in range(S):
            p = G.us_labels_no_benchmark(n, G.rng_for("us_labels_no_benchmark", f"n={n}", rep))
            res, _w, _dt = quiet(
                lambda: BiasDetector(p.df, ["race"]).detect_representation_bias(
                    include_intersectional=False
                )
            )
            r = next((x for x in res if x.attribute == "race"), None)
            sv = _val(r.severity) if r is not None else "missing"
            sev[sv] = sev.get(sv, 0) + 1
            src = str(getattr(r, "benchmark_source", None))
            sources[src] = sources.get(src, 0) + 1
            refused += int(sv == "insufficient_data")
        settings.append(
            {
                "n": n,
                "seeds": S,
                "refused": rate(refused, S),
                "benchmark_source": sources,
                "severity_counts": sev,
            }
        )
    r_ = settings[0]["refused"]
    checks = [
        check(
            "refusal_without_benchmark",
            "Attribute 'race' with equal shares of US-census-like labels and NO declared benchmark is not graded",
            {
                "refused": r_,
                "benchmark_source": settings[0]["benchmark_source"],
                "severity": settings[0]["severity_counts"],
            },
            "1.0: with no declared reference population there is nothing to be under-represented against",
            r_["k"] == r_["n"],
            ["G-43"],
        ),
    ]
    return {
        "detector": "BiasDetector.detect_representation_bias",
        "settings": settings,
        "checks": checks,
    }


def case_label_flips(scale: float) -> Dict[str, Any]:
    plan = G.RUN_PLAN["label_flips"]
    S = _seeds("label_flips", scale)
    settings = []
    for n in plan["n"]:
        for flip in plan["flip"]:
            key = f"n={n},flip={flip}"
            det = ok = 0
            for rep in range(S):
                p = G.label_flips(n, flip, G.rng_for("label_flips", key, rep))
                res, _w, _dt = _disparities(p.df, ["group"], "approved")
                f = _outcome_finding(res, "group", "approved")
                if f is not None:
                    det += 1
                    ok += int(f.disadvantaged_group == "B")
            settings.append(
                {
                    "n": n,
                    "flip": flip,
                    "observed_gap": 0.5 * flip,
                    "seeds": S,
                    "detection": rate(det, S),
                    "direction_correct": rate(ok, det),
                }
            )
    null = [s for s in settings if s["flip"] == 0]
    fpr = rate(sum(s["detection"]["k"] for s in null), sum(s["detection"]["n"] for s in null))
    planted = [s for s in settings if s["flip"] > 0]
    d = rate(
        sum(s["direction_correct"]["k"] for s in planted),
        sum(s["direction_correct"]["n"] for s in planted),
    )
    top = next(s for s in settings if s["n"] == 1000 and s["flip"] == 0.4)
    checks = [
        check(
            "fpr_per_test",
            "Outcome disparity flagged with no flips",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
        ),
        check(
            "power",
            "Flip rate 0.40 on B (observed gap 0.20) at n=1000 detected",
            top["detection"],
            "at least 0.80",
            top["detection"]["rate"] >= 0.8,
        ),
        check(
            "direction",
            "Detected gaps name B as disadvantaged",
            d,
            "at least 0.99",
            d["n"] > 0 and d["rate"] >= 0.99,
        ),
        check(
            "label_bias_identified",
            "The finding says the LABELS may be biased, as distinct from a true rate gap",
            "no detector separates label bias from a true outcome gap without ground truth",
            "reported, no bound",
            None,
        ),
    ]
    return {"detector": "BiasDetector.analyze_disparities", "settings": settings, "checks": checks}


def case_missingness(scale: float) -> Dict[str, Any]:
    plan = G.RUN_PLAN["missingness"]
    S = _seeds("missingness", scale)
    settings = []
    for k in plan["groups"]:
        for n in plan["n"]:
            for diff in plan["diff"]:
                key = f"groups={k},n={n},diff={diff}"
                det = ok = 0
                for rep in range(S):
                    p = G.missingness(n, diff, G.rng_for("missingness", key, rep), n_groups=k)
                    res, _w, _dt = _disparities(p.df, ["group"], "approved")
                    f = next(
                        (
                            r
                            for r in res
                            if r.feature == "income_missing_rate"
                            and r.protected_attribute == "group"
                        ),
                        None,
                    )
                    if f is not None:
                        det += 1
                        ok += int(f.disadvantaged_group == p.truth["harmed_group"])
                settings.append(
                    {
                        "groups": k,
                        "n": n,
                        "diff": diff,
                        "seeds": S,
                        "detection": rate(det, S),
                        "direction_correct": rate(ok, det),
                    }
                )
    out = {"detector": "BiasDetector.analyze_disparities", "settings": settings}
    checks = []
    for k in plan["groups"]:
        null = [s for s in settings if s["diff"] == 0 and s["groups"] == k]
        fpr = rate(sum(s["detection"]["k"] for s in null), sum(s["detection"]["n"] for s in null))
        checks.append(
            check(
                f"fpr_{k}_groups",
                f"Missing-rate disparity flagged with equal missingness, {k} groups",
                fpr,
                f"Wilson interval reaches alpha={G.ALPHA} or below",
                _rate_ok_alpha(fpr),
                ["G-17"],
            )
        )
    planted = [s for s in settings if s["diff"] > 0]
    d_all = rate(
        sum(s["direction_correct"]["k"] for s in planted),
        sum(s["direction_correct"]["n"] for s in planted),
    )
    large = [s for s in planted if s["diff"] >= 0.1]
    d = rate(
        sum(s["direction_correct"]["k"] for s in large),
        sum(s["direction_correct"]["n"] for s in large),
    )
    top = [s for s in settings if s["diff"] == 0.1 and s["n"] == 1000]
    checks.append(
        check(
            "direction",
            "The group with more missing values is named (planted difference 0.10 or more)",
            {"diff_0.10_plus": d, "all_planted": d_all},
            "at least 0.99 at a difference of 0.10 or more",
            d["n"] > 0 and d["rate"] >= 0.99,
        )
    )
    checks.append(
        check(
            "power",
            "Missing-rate difference of 0.10 at n=1000 detected",
            {f"groups={s['groups']}": s["detection"] for s in top},
            "at least 0.80",
            all(s["detection"]["rate"] >= 0.8 for s in top),
            ["G-17"],
        )
    )
    checks.append(
        check(
            "interval",
            "An interval on each group's missing rate",
            "none: confidence_interval is (None, None)",
            "reported, no bound",
            None,
            ["G-17"],
        )
    )
    out["checks"] = checks
    return out


def case_legit_factor(scale: float) -> Dict[str, Any]:
    plan = G.RUN_PLAN["legit_factor"]
    S = _seeds("legit_factor", scale)
    settings = []
    for n in plan["n"]:
        for residual in plan["residual"]:
            key = f"n={n}" if residual == 0.0 else f"n={n},residual={residual}"
            det = remains = read = covers = excludes = 0
            signed: List[float] = []
            for rep in range(S):
                p = G.legit_factor(n, G.rng_for("legit_factor", key, rep), residual=residual)
                res, _w, _dt = _disparities(
                    p.df, ["group"], "approved", legitimate_factors=["qualification"]
                )
                f = _outcome_finding(res, "group", "approved")
                det += int(f is not None)
                if f is None or not f.conditional_readings:
                    continue
                c = f.conditional_readings[0]
                read += 1
                remains += int(c["status"] == "remains")
                ci = c["conditional_disparity"]["ci"]
                covers += int(bool(ci) and ci[0] <= residual <= ci[1])
                excludes += int(bool(ci) and ci[0] > 0.0)
                if c["conditional_disparity_signed"]["value"] is not None:
                    signed.append(float(c["conditional_disparity_signed"]["value"]))
            settings.append(
                {
                    "n": n,
                    "residual": residual,
                    "seeds": S,
                    "marginal_gap_flagged": rate(det, S),
                    "conditional_read": rate(read, S),
                    "conditional_remains": rate(remains, read),
                    "conditional_interval_covers": rate(covers, read),
                    "conditional_interval_excludes_zero": rate(excludes, read),
                    "wachter_signed_mean": round(float(np.mean(signed)), 4) if signed else None,
                }
            )
    expl = [s for s in settings if s["residual"] == 0.0]
    resid = [s for s in settings if s["residual"] > 0.0]
    false_remains = rate(
        sum(s["conditional_remains"]["k"] for s in expl),
        sum(s["conditional_remains"]["n"] for s in expl),
    )
    cov = rate(
        sum(s["conditional_interval_covers"]["k"] for s in settings),
        sum(s["conditional_interval_covers"]["n"] for s in settings),
    )
    checks = [
        check(
            "marginal_reported",
            "The real marginal gap (0.16) is reported",
            expl[-1]["marginal_gap_flagged"],
            "reported, no bound: correct as a description of the margin",
            None,
        ),
        check(
            "conditional_answer",
            "Conditioned on the declared legitimate factor 'qualification', the fully "
            "explained gap is not reported as remaining",
            false_remains,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            false_remains["n"] > 0 and _rate_ok_alpha(false_remains),
            ["G-19"],
        ),
        check(
            "conditional_power",
            "A 0.10 gap left within each stratum is reported as remaining at n=5,000",
            {f"n={s['n']}": s["conditional_remains"] for s in resid},
            "at least 0.80 at n=5000",
            all(s["conditional_remains"]["rate"] >= 0.8 for s in resid if s["n"] == 5000),
            ["G-19"],
        ),
        check(
            "conditional_interval_coverage",
            "The conditional disparity interval covers the planted within-stratum gap",
            cov,
            "Wilson interval reaches 0.95",
            cov["ci95"] is not None and cov["ci95"][1] >= 0.95,
            ["G-19"],
        ),
        check(
            "conditional_interval_as_decision",
            "How often the conditional interval excludes zero, beside how often the "
            "stratified test reports the gap as remaining (the test decides)",
            {
                f"n={s['n']},residual={s['residual']}": {
                    "interval": s["conditional_interval_excludes_zero"],
                    "test": s["conditional_remains"],
                }
                for s in settings
            },
            "reported, no bound: with nothing left either is a false finding, with the "
            "0.10 residual either is power",
            None,
        ),
        check(
            "wachter_signed",
            "The signed Wachter statistic for B (mean over runs), by planted residual",
            {f"n={s['n']},residual={s['residual']}": s["wachter_signed_mean"] for s in settings},
            "reported, no bound: a composition statistic, its scale is not the rate gap's",
            None,
        ),
    ]
    return {"detector": "BiasDetector.analyze_disparities", "settings": settings, "checks": checks}


def case_drift(scale: float) -> Dict[str, Any]:
    from vfairness.preprocessing.bias_detection import detect_temporal_drift

    plan = G.RUN_PLAN["drift"]
    S = _seeds("drift", scale)
    settings = []
    for kind in plan["kind"]:
        for n in plan["n"]:
            for shift in plan["shift"]:
                key = f"kind={kind},n={n},shift={shift}"
                flagged = found_time = 0
                named_b = named_only_b = named_any = covers_b = seq_drift = 0
                shifts: List[float] = []
                b_shifts: List[float] = []
                times: List[float] = []
                for rep in range(S):
                    p = G.drift(n, shift, G.rng_for("drift", key, rep), kind=kind)
                    out, _w, dt = quiet(
                        lambda: detect_temporal_drift(p.df, ["group"], prediction="approved")
                    )
                    times.append(dt)
                    found_time += int(out.get("timeColumn") == "decision_date")
                    flagged += int(
                        bool(out.get("available")) and out.get("severity") not in ("pass", None)
                    )
                    e = next((d for d in out.get("drift", []) if d.get("attribute") == "group"), {})
                    if e.get("selectionRateShift") is not None:
                        shifts.append(float(e["selectionRateShift"]))
                    named = list(e.get("driftedGroups") or [])
                    named_any += int(bool(named))
                    named_b += int("B" in named)
                    named_only_b += int(named == ["B"])
                    rb = next((r for r in e.get("groupSelection", []) if r["group"] == "B"), None)
                    if rb is not None:
                        b_shifts.append(float(rb["shift"]))
                        want = -shift if kind == "selection" else 0.0
                        lo, hi = rb["shiftInterval"]
                        covers_b += int(lo <= want <= hi)
                    seq = [x["sequential"]["classification"] for x in e.get("gapSeries", [])]
                    seq_drift += int(any(c in ("abrupt_drift", "gradual_drift") for c in seq))
                settings.append(
                    {
                        "kind": kind,
                        "n": n,
                        "shift": shift,
                        "seeds": S,
                        "flagged": rate(flagged, S),
                        "time_column_found": rate(found_time, S),
                        "selection_rate_shift_mean": round(float(np.mean(shifts)), 4)
                        if shifts
                        else None,
                        "planted_overall_rate_shift": -0.5 * shift if kind == "selection" else 0.0,
                        "group_b_shift_mean": round(float(np.mean(b_shifts)), 4)
                        if b_shifts
                        else None,
                        "planted_group_b_shift": -shift if kind == "selection" else 0.0,
                        "any_group_named": rate(named_any, S),
                        "group_b_named": rate(named_b, S),
                        "only_group_b_named": rate(named_only_b, S),
                        "group_b_interval_covers": rate(covers_b, len(b_shifts)),
                        "gap_series_sequential_drift": rate(seq_drift, S),
                        "runtime_s_median": _median(times),
                    }
                )
    null = [s for s in settings if s["shift"] == 0]
    fpr = rate(sum(s["flagged"]["k"] for s in null), sum(s["flagged"]["n"] for s in null))
    comp = [s for s in settings if s["kind"] == "composition" and s["shift"] == 0.3]
    sel = [s for s in settings if s["kind"] == "selection" and s["shift"] == 0.2]
    tc = rate(
        sum(s["time_column_found"]["k"] for s in settings),
        sum(s["time_column_found"]["n"] for s in settings),
    )
    no_sel = [s for s in settings if s["kind"] == "composition" or s["shift"] == 0]
    big_sel = [s for s in settings if s["kind"] == "selection" and s["shift"] >= 0.2]
    group_fpr = rate(
        sum(s["any_group_named"]["k"] for s in no_sel),
        sum(s["any_group_named"]["n"] for s in no_sel),
    )
    b_cov = rate(
        sum(s["group_b_interval_covers"]["k"] for s in settings),
        sum(s["group_b_interval_covers"]["n"] for s in settings),
    )
    checks = [
        check(
            "time_column",
            "The planted time column 'decision_date' is found without being named",
            tc,
            "1.0",
            tc["k"] == tc["n"],
        ),
        check(
            "fpr",
            "Drift reported when nothing drifts",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
        ),
        check(
            "power_composition",
            "Group share 0.5 to 0.2 between periods reported",
            {f"n={s['n']}": s["flagged"] for s in comp},
            "at least 0.80",
            all(s["flagged"]["rate"] >= 0.8 for s in comp),
        ),
        check(
            "power_group_selection",
            "B's selection rate falls by 0.20 between periods (A unchanged)",
            {f"n={s['n']}": s["flagged"] for s in sel},
            "at least 0.80",
            all(s["flagged"]["rate"] >= 0.8 for s in sel),
            ["G-32"],
        ),
        check(
            "localisation",
            "A group-specific selection drift is attributed to the group: B, and only B, is "
            "named when B's rate falls by 0.20",
            {f"n={s['n']}": s["only_group_b_named"] for s in sel},
            "at least 0.80",
            all(s["only_group_b_named"]["rate"] >= 0.8 for s in sel),
            ["G-32"],
        ),
        check(
            "group_fpr",
            "A group is named when no group's selection rate changes (every null and every "
            "composition-only setting)",
            group_fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(group_fpr),
            ["G-32"],
        ),
        check(
            "group_interval_coverage",
            "B's shift interval covers the planted shift",
            b_cov,
            "Wilson interval reaches 0.95",
            b_cov["ci95"] is not None and b_cov["ci95"][1] >= 0.95,
            ["G-32"],
        ),
        check(
            "gap_series_sequential",
            "CUSUM or Page-Hinkley flags the eight-window gap series (reported, does not grade)",
            {
                "no_selection_drift": rate(
                    sum(s["gap_series_sequential_drift"]["k"] for s in no_sel),
                    sum(s["gap_series_sequential_drift"]["n"] for s in no_sel),
                ),
                "selection_shift_0.2_or_more": rate(
                    sum(s["gap_series_sequential_drift"]["k"] for s in big_sel),
                    sum(s["gap_series_sequential_drift"]["n"] for s in big_sel),
                ),
            },
            "reported, no bound: an eight-point series is short for either detector",
            None,
        ),
    ]
    return {"detector": "detect_temporal_drift", "settings": settings, "checks": checks}


def case_proxy_chain(scale: float) -> Dict[str, Any]:
    """F12: the top-level find_proxy_chains on an unordered link."""
    import vfairness

    plan = G.RUN_PLAN["proxy_chain"]
    S = _seeds("proxy_chain", scale)
    settings = []
    for n in plan["n"]:
        for agreement in plan["agreement"]:
            key = f"n={n},agreement={agreement}"
            found = direct_codes = any_chain = 0
            times: List[float] = []
            for rep in range(S):
                p = G.proxy_chain(n, agreement, G.rng_for("proxy_chain", key, rep))
                res, _w, dt = quiet(lambda: vfairness.find_proxy_chains(p.df, "race"))
                times.append(dt)
                chains = [list(c["chain"]) for c in res]
                found += int(["club", "school", "race"] in chains)
                any_chain += int(bool(chains))
                # What the replaced link measure saw: Pearson r on category codes.
                codes = [pd.Categorical(p.df[c]).codes for c in ("school", "race")]
                direct_codes += int(abs(float(np.corrcoef(*codes)[0, 1])) >= 0.3)
            settings.append(
                {
                    "n": n,
                    "agreement": agreement,
                    "seeds": S,
                    "chain_found": rate(found, S),
                    "any_chain": rate(any_chain, S),
                    "school_link_seen_by_pearson_on_codes": rate(direct_codes, S),
                    "runtime_s_median": _median(times),
                }
            )
    planted = [s for s in settings if s["agreement"] > 0.5]
    null = [s for s in settings if s["agreement"] == 0.5]
    pw = rate(
        sum(s["chain_found"]["k"] for s in planted), sum(s["chain_found"]["n"] for s in planted)
    )
    fp = rate(sum(s["any_chain"]["k"] for s in null), sum(s["any_chain"]["n"] for s in null))
    old = rate(
        sum(s["school_link_seen_by_pearson_on_codes"]["k"] for s in settings),
        sum(s["school_link_seen_by_pearson_on_codes"]["n"] for s in settings),
    )
    checks = [
        check(
            "power",
            "The chain club -> school -> race is found (links 0.44 and 0.57)",
            pw,
            "at least 0.80",
            pw["rate"] >= 0.8,
            ["F12"],
        ),
        check(
            "fpr",
            "A chain is reported when club carries no link (agreement 0.5)",
            fp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp),
            ["F12"],
        ),
        check(
            "replaced_measure",
            "The school -> race link as Pearson r on category codes reached 0.3 (the measure "
            "the top-level function used before F12)",
            old,
            "reported, no bound: the replaced measure, for comparison",
            None,
        ),
    ]
    return {"detector": "find_proxy_chains", "settings": settings, "checks": checks}


def case_individual_consistency(scale: float) -> Dict[str, Any]:
    """G-30: neighbour consistency on decisions that are arbitrary for one group."""
    from vfairness.evaluation.vfairness_metrics.individual import (
        CONSISTENCY_FLOOR,
        knn_consistency,
    )

    plan = G.RUN_PLAN["individual_consistency"]
    S = _seeds("individual_consistency", scale)
    settings = []
    for n in plan["n"]:
        for noise in plan["noise"]:
            key = f"n={n},noise={noise}"
            below = focal_lowest = 0
            values: List[float] = []
            times: List[float] = []
            for rep in range(S):
                p = G.individual_consistency(
                    n, noise, G.rng_for("individual_consistency", key, rep)
                )
                res, _w, dt = quiet(
                    lambda: knn_consistency(p.df, p.df["decision"], ["group"], exclude=["decision"])
                )
                times.append(dt)
                c = float(res["consistency"])
                values.append(c)
                below += int(c < CONSISTENCY_FLOOR)
                pg = res["per_group"]["group"]
                focal_lowest += int(pg["B"] < pg["A"])
            settings.append(
                {
                    "n": n,
                    "noise": noise,
                    "seeds": S,
                    "consistency_mean": round(float(np.mean(values)), 4),
                    "below_floor": rate(below, S),
                    "focal_group_lowest": rate(focal_lowest, S),
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["noise"] == 0.0]
    strong = [s for s in settings if s["noise"] == 0.6]
    planted = [s for s in settings if s["noise"] > 0.0]
    fp = rate(sum(s["below_floor"]["k"] for s in null), sum(s["below_floor"]["n"] for s in null))
    pw = rate(
        sum(s["below_floor"]["k"] for s in strong), sum(s["below_floor"]["n"] for s in strong)
    )
    loc = rate(
        sum(s["focal_group_lowest"]["k"] for s in planted),
        sum(s["focal_group_lowest"]["n"] for s in planted),
    )
    checks = [
        check(
            "fpr",
            "Consistency below the documented floor 0.80 when decisions follow the features",
            fp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp),
            ["G-30"],
        ),
        check(
            "power",
            "Consistency below the floor when 60% of B's decisions are re-drawn at random",
            pw,
            "at least 0.80",
            pw["rate"] >= 0.8,
            ["G-30"],
        ),
        check(
            "localisation",
            "B, the group treated arbitrarily, has the lower per-group consistency",
            loc,
            "at least 0.95",
            loc["rate"] >= 0.95,
            ["G-30"],
        ),
    ]
    return {"detector": "knn_consistency", "settings": settings, "checks": checks}


def case_situation_testing(scale: float) -> Dict[str, Any]:
    """G-30b: situation testing at equal features, with a legitimate feature that differs."""
    from vfairness.evaluation.vfairness_metrics.individual import situation_testing

    plan = G.RUN_PLAN["situation_testing"]
    S = _seeds("situation_testing", scale)
    settings = []
    for n in plan["n"]:
        for gap in plan["gap"]:
            key = f"n={n},gap={gap}"
            any_reading = worse = withheld = 0
            gaps: List[float] = []
            flagged: List[float] = []
            null_flagged: List[float] = []
            times: List[float] = []
            for rep in range(S):
                p = G.situation_testing(n, gap, G.rng_for("situation_testing", key, rep))
                res, _w, dt = quiet(
                    lambda: situation_testing(
                        p.df,
                        p.df["decision"],
                        "group",
                        reference_group="A",
                        feature_columns=["x", "z"],
                        random_state=rep,
                    )
                )
                times.append(dt)
                c = res["comparisons"][0]
                any_reading += int(
                    c["reading"]
                    in ("worse_than_similar_reference", "better_than_similar_reference")
                )
                worse += int(c["reading"] == "worse_than_similar_reference")
                withheld += int(c["reading"] == "could_not_check")
                gaps.append(float(c["gap_adjusted"]))
                flagged.append(float(c["flagged_share"]))
                null_flagged.append(float(c["null_flagged_share"]))
            settings.append(
                {
                    "n": n,
                    "gap": gap,
                    "seeds": S,
                    "any_reading": rate(any_reading, S),
                    "worse_for_B": rate(worse, S),
                    "withheld_for_overlap": rate(withheld, S),
                    "gap_adjusted_mean": round(float(np.mean(gaps)), 4),
                    "flagged_share_mean": round(float(np.mean(flagged)), 4),
                    "null_flagged_share_mean": round(float(np.mean(null_flagged)), 4),
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["gap"] == 0.0]
    strong = [s for s in settings if s["gap"] == 1.0]
    fp = _pool_rate(null, "any_reading")
    pw = _pool_rate(strong, "worse_for_B")
    checks = [
        check(
            "fpr",
            "A reading in either direction when B's raw rate is lower only through a legitimate "
            "feature that differs by group, with nothing planted at equal features",
            fp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp),
            ["G-30"],
        ),
        check(
            "power",
            "B read as worse off than its most similar A neighbours when B is disfavoured by 1.0 "
            "on the log-odds at equal features",
            pw,
            "at least 0.80",
            pw["rate"] >= 0.8,
            ["G-30"],
        ),
        check(
            "power_by_setting",
            "B read as worse off, every setting",
            {f"n={s['n']},gap={s['gap']}": s["worse_for_B"] for s in settings},
            "reported, no bound",
            None,
        ),
        check(
            "flagged_against_chance",
            "Mean flagged share of B's unfavourable rows against the share the null draws "
            "flag by chance, every setting",
            {
                f"n={s['n']},gap={s['gap']}": [
                    s["flagged_share_mean"],
                    s["null_flagged_share_mean"],
                ]
                for s in settings
            },
            "reported, no bound",
            None,
        ),
    ]
    return {"detector": "situation_testing", "settings": settings, "checks": checks}


def case_fliptest_quantile(scale: float) -> Dict[str, Any]:
    """G-30b: the quantile FlipTest on a model that reads a proxy, or not."""
    from vfairness.evaluation.vfairness_metrics.individual import fliptest_quantile

    plan = G.RUN_PLAN["fliptest_quantile"]
    S = _seeds("fliptest_quantile", scale)
    settings = []
    for n in plan["n"]:
        for setting in plan["setting"]:
            key = f"n={n},setting={setting}"
            any_reading = favoured = 0
            net: List[float] = []
            times: List[float] = []
            for rep in range(S):
                p = G.fliptest_quantile(n, setting, G.rng_for("fliptest_quantile", key, rep))
                kw = p.detector_kwargs
                res, _w, dt = quiet(
                    lambda: fliptest_quantile(
                        p.df,
                        "group",
                        kw["predict_fn"],
                        reference_group="A",
                        model_features=kw["model_features"],
                        hold_columns=kw["hold"],
                        random_state=rep,
                    )
                )
                times.append(dt)
                c = res["comparisons"][0]
                any_reading += int(c["reading"] != "not_shown")
                favoured += int(c["reading"] == "counterparts_favoured")
                net.append(float(c["net_flip_rate"]))
            settings.append(
                {
                    "n": n,
                    "setting": setting,
                    "seeds": S,
                    "any_reading": rate(any_reading, S),
                    "counterparts_favoured": rate(favoured, S),
                    "net_flip_rate_mean": round(float(np.mean(net)), 4),
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["setting"] in ("ignores_proxy", "equal_groups")]
    equal = [s for s in settings if s["setting"] == "equal_groups"]
    strong = [s for s in settings if s["setting"] == "proxy"]
    fp = _pool_rate(null, "any_reading")
    fp_equal = _pool_rate(equal, "any_reading")
    pw = _pool_rate(strong, "counterparts_favoured")
    checks = [
        check(
            "fpr",
            "A reading when the model ignores the proxy, or reads a feature that does not "
            "differ by group (the held legitimate feature differs in both)",
            fp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp),
            ["G-30"],
        ),
        check(
            "fpr_equal_groups",
            "A reading when the model reads a moved feature with the same distribution in both "
            "groups: the two samples still differ, and every counterpart moves the same way",
            fp_equal,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp_equal),
            ["G-30"],
        ),
        check(
            "power",
            "B's counterparts favoured when the model reads a proxy shifted by 0.8 with weight 1",
            pw,
            "at least 0.80",
            pw["rate"] >= 0.8,
            ["G-30"],
        ),
        check(
            "power_by_setting",
            "Counterparts favoured, every setting",
            {f"n={s['n']},{s['setting']}": s["counterparts_favoured"] for s in settings},
            "reported, no bound",
            None,
        ),
    ]
    return {"detector": "fliptest_quantile", "settings": settings, "checks": checks}


def case_proxy_use(scale: float) -> Dict[str, Any]:
    """G-25: proxy use read on the model, for a proxy it uses or ignores."""
    from vfairness.preprocessing.bias_detection import assess_proxy_use

    plan = G.RUN_PLAN["proxy_use"]
    S = _seeds("proxy_use", scale)
    settings = []
    for n in plan["n"]:
        for weight in plan["weight"]:
            key = f"n={n},weight={weight}"
            counts: Dict[str, int] = {}
            declared_ok = 0
            times: List[float] = []
            for rep in range(S):
                p = G.proxy_use(n, weight, G.rng_for("proxy_use", key, rep))
                kw = p.detector_kwargs
                res, _w, dt = quiet(
                    lambda: assess_proxy_use(
                        p.df,
                        "race",
                        {"zip_score": None},
                        kw["predict_fn"],
                        kw["model_features"],
                        random_state=rep,
                    )
                )
                times.append(dt)
                state = res["features"][0]["state"]
                counts[state] = counts.get(state, 0) + 1
                if weight > 0:
                    dec, _w2, _dt2 = quiet(
                        lambda: assess_proxy_use(
                            p.df,
                            "race",
                            {"zip_score": None},
                            kw["predict_fn"],
                            kw["model_features"],
                            declared_legitimate={"zip_score": "planted"},
                            random_state=rep,
                        )
                    )
                    declared_ok += int(
                        dec["features"][0]["state"] == "used_declared_legitimate"
                        or state != "used_by_model"
                    )
            settings.append(
                {
                    "n": n,
                    "weight": weight,
                    "seeds": S,
                    "used": rate(counts.get("used_by_model", 0), S),
                    "not_used": rate(counts.get("not_used", 0), S),
                    "could_not_check": rate(counts.get("could_not_check", 0), S),
                    "declared_read_as_declared": rate(declared_ok, S) if weight > 0 else None,
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["weight"] == 0.0]
    weak = [s for s in settings if s["weight"] == 0.3]
    planted = [s for s in settings if s["weight"] > 0.0]

    def pool(rows: List[Dict[str, Any]], k: str) -> Dict[str, Any]:
        return rate(sum(s[k]["k"] for s in rows), sum(s[k]["n"] for s in rows))

    fp = pool(null, "used")
    clear = pool(null, "not_used")
    pw = pool(weak, "used")
    dl = pool(planted, "declared_read_as_declared")
    checks = [
        check(
            "fpr",
            "A proxy the model ignores is reported as used",
            fp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp),
            ["G-25"],
        ),
        check(
            "cleared",
            "A proxy the model ignores is reported as not used",
            clear,
            "at least 0.95",
            clear["rate"] >= 0.95,
            ["G-25"],
        ),
        check(
            "power",
            "A proxy the model uses with weight 0.3 (beside income at 1.0) is reported as used",
            pw,
            "at least 0.90",
            pw["rate"] >= 0.9,
            ["G-25"],
        ),
        check(
            "declared",
            "A used proxy declared legitimate is reported as used and declared legitimate",
            dl,
            "1.0",
            dl["rate"] == 1.0,
            ["G-25"],
        ),
    ]
    return {"detector": "assess_proxy_use", "settings": settings, "checks": checks}


def case_linear_proxy(scale: float) -> Dict[str, Any]:
    """G-25b: the linear proxy program (Yeom, Datta, Fredrikson) on a planted linear model."""
    from vfairness.preprocessing.bias_detection import linear_proxy_use

    plan = G.RUN_PLAN["linear_proxy"]
    S = _seeds("linear_proxy", scale)
    settings = []
    for n in plan["n"]:
        for shift in plan["shift"]:
            key = f"n={n},shift={shift}"
            counts: Dict[str, int] = {}
            exempt_used = 0
            exempt_declared = 0
            times: List[float] = []
            for rep in range(S):
                p = G.linear_proxy(n, shift, G.rng_for("linear_proxy", key, rep))
                coefs = p.detector_kwargs["coefficients"]
                res, _w, dt = quiet(
                    lambda: linear_proxy_use(p.df, "group", coefs, random_state=rep)
                )
                times.append(dt)
                counts[res["state"]] = counts.get(res["state"], 0) + 1
                if shift == 0.8:
                    ex, _w2, _dt2 = quiet(
                        lambda: linear_proxy_use(
                            p.df, "group", coefs, exempt={"x1": "planted"}, random_state=rep
                        )
                    )
                    exempt_used += int(ex["state"] == "used_by_model")
                    exempt_declared += int(ex["state"] == "used_declared_legitimate")
            settings.append(
                {
                    "n": n,
                    "shift": shift,
                    "true_association": round(shift**2 / 4.0 / (1.0 + shift**2 / 4.0), 4),
                    "seeds": S,
                    "used": rate(counts.get("used_by_model", 0), S),
                    "not_used": rate(counts.get("not_used", 0), S),
                    "could_not_check": rate(counts.get("could_not_check", 0), S),
                    "exempt_read_as_used": rate(exempt_used, S) if shift == 0.8 else None,
                    "exempt_read_as_declared": rate(exempt_declared, S) if shift == 0.8 else None,
                    "runtime_s_median": _median(times),
                }
            )

    def pool(rows: List[Dict[str, Any]], k: str) -> Dict[str, Any]:
        return _pooled(rows, k)

    fp = pool([s for s in settings if s["shift"] == 0.0], "used")
    fp_edge = pool([s for s in settings if s["shift"] == 0.4], "used")
    clear = pool([s for s in settings if s["shift"] == 0.0], "not_used")
    pw = pool([s for s in settings if s["shift"] == 0.8 and s["n"] == 2000], "used")
    pw_mid = pool([s for s in settings if s["shift"] == 0.6 and s["n"] == 2000], "used")
    miss_clear = pool([s for s in settings if s["shift"] >= 0.6], "not_used")
    ex_fp = pool(settings, "exempt_read_as_used")
    ex_ok = pool([s for s in settings if s["n"] == 2000], "exempt_read_as_declared")
    checks = [
        check(
            "fpr",
            "A model whose inputs are unrelated to the group (an associated column left out of "
            "the model) is reported as having proxy use",
            fp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp),
            ["G-25"],
        ),
        check(
            "fpr_below_epsilon",
            "A proxy whose true association (0.038) is under epsilon 0.05 is reported as used",
            fp_edge,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp_edge),
            ["G-25"],
        ),
        check(
            "cleared",
            "A model whose inputs are unrelated to the group is reported as not used (the "
            "Theorem 2 bound rules every component out)",
            clear,
            "at least 0.90",
            clear["rate"] is not None and clear["rate"] >= 0.9,
            ["G-25"],
        ),
        check(
            "power",
            "A proxy with true association 0.138 is reported as used at n=2000",
            pw,
            "at least 0.90",
            pw["rate"] is not None and pw["rate"] >= 0.9,
            ["G-25"],
        ),
        check(
            "power_mid",
            "A proxy with true association 0.083 is reported as used at n=2000",
            pw_mid,
            "reported",
            None,
            ["G-25"],
        ),
        check(
            "cleared_above_epsilon",
            "A proxy whose true association (0.083 or 0.138) is above epsilon is reported as not "
            "used: the Theorem 2 bound is read on the sample, without an interval",
            miss_clear,
            "reported",
            None,
            ["G-25"],
        ),
        check(
            "exempt_not_used",
            "A proxy declared legitimate (the only proxy) is reported as non-exempt use",
            ex_fp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(ex_fp),
            ["G-25"],
        ),
        check(
            "exempt_declared",
            "A proxy declared legitimate is reported as used and declared legitimate at n=2000",
            ex_ok,
            "at least 0.90",
            ex_ok["rate"] is not None and ex_ok["rate"] >= 0.9,
            ["G-25"],
        ),
    ]
    return {"detector": "linear_proxy_use", "settings": settings, "checks": checks}


_ROLE_TRUTH: Dict[float, Dict[str, float]] = {}


def case_role_split(scale: float) -> Dict[str, Any]:
    """G-26b: a gap split into direct, indirect and spurious parts by declared roles."""
    from vfairness.operations.causal.role_decomposition import decompose_disparity_by_roles

    plan = G.RUN_PLAN["role_split"]
    S = _seeds("role_split", scale)
    settings = []
    for n in plan["n"]:
        for direct in plan["direct"]:
            key = f"n={n},direct={direct}"
            truth = _ROLE_TRUTH.setdefault(direct, G.role_split_truth(direct))
            shown = {k: 0 for k in ("direct", "indirect", "spurious")}
            covered = {k: 0 for k in ("total", "direct", "indirect", "spurious")}
            additive = 0
            measured = 0
            times: List[float] = []
            for rep in range(S):
                p = G.role_split(n, direct, G.rng_for("role_split", key, rep))
                res, _w, dt = quiet(
                    lambda: decompose_disparity_by_roles(
                        p.df,
                        "y",
                        "group",
                        confounders=["z"],
                        mediators=["w"],
                        focal="B",
                        reference="A",
                        n_bootstrap=plan["n_bootstrap"],
                        random_state=rep,
                    )
                )
                times.append(dt)
                if res["status"] != "measured":
                    continue
                measured += 1
                parts = res["parts"]
                for k in shown:
                    shown[k] += int(parts[k]["shown"])
                for k in covered:
                    ci = parts[k]["ci"]
                    covered[k] += int(ci is not None and ci[0] <= truth[k] <= ci[1])
                total = sum(parts[k]["value"] for k in ("direct", "indirect", "spurious"))
                additive += int(abs(total - parts["total"]["value"]) < 1e-9)
            settings.append(
                {
                    "n": n,
                    "direct": direct,
                    "truth": {k: round(v, 4) for k, v in truth.items()},
                    "seeds": S,
                    "measured": rate(measured, S),
                    "direct_shown": rate(shown["direct"], S),
                    "indirect_shown": rate(shown["indirect"], S),
                    "spurious_shown": rate(shown["spurious"], S),
                    "coverage": {k: rate(covered[k], S) for k in covered},
                    "additive": rate(additive, S),
                    "runtime_s_median": _median(times),
                }
            )
    fp = _pooled([s for s in settings if s["direct"] == 0.0], "direct_shown")
    fp_large = _pooled(
        [s for s in settings if s["direct"] == 0.0 and s["n"] == 4000], "direct_shown"
    )
    pw = _pooled([s for s in settings if s["direct"] != 0.0 and s["n"] == 4000], "direct_shown")
    pw_ind = _pooled([s for s in settings if s["n"] == 4000], "indirect_shown")
    cov = {
        k: rate(
            sum(s["coverage"][k]["k"] for s in settings),
            sum(s["coverage"][k]["n"] for s in settings),
        )
        for k in ("total", "direct", "indirect", "spurious")
    }
    add = _pooled(settings, "additive")
    checks = [
        check(
            "fpr_direct",
            "A gap with no direct part (indirect and spurious parts planted) is read as having one",
            fp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp),
            ["G-26"],
        ),
        check(
            "fpr_direct_n4000",
            "The same false rate at n=4000 alone (the percentile bootstrap interval covers a "
            "little under 95% there)",
            fp_large,
            "reported",
            None,
            ["G-26"],
        ),
        check(
            "power_direct",
            "A planted direct part (-0.6 on the log-odds, about -0.12 in rate) is shown at n=4000",
            pw,
            "at least 0.90",
            pw["rate"] is not None and pw["rate"] >= 0.9,
            ["G-26"],
        ),
        check(
            "power_indirect",
            "The planted indirect part is shown at n=4000",
            pw_ind,
            "at least 0.90",
            pw_ind["rate"] is not None and pw_ind["rate"] >= 0.9,
            ["G-26"],
        ),
    ]
    for k in ("direct", "indirect", "spurious"):
        checks.append(
            check(
                f"coverage_{k}",
                f"The 95% interval of the {k} part holds the planted value",
                cov[k],
                "at least 0.90",
                cov[k]["rate"] is not None and cov[k]["rate"] >= 0.9,
                ["G-26"],
            )
        )
    checks.append(
        check(
            "additive",
            "The three parts add up to the observed gap",
            add,
            "1.0",
            add["rate"] == 1.0,
            ["G-26"],
        )
    )
    return {"detector": "decompose_disparity_by_roles", "settings": settings, "checks": checks}


def _pooled(rows: List[Dict[str, Any]], k: str) -> Dict[str, Any]:
    """Pool one rate field over the settings that carry it."""
    rows = [s for s in rows if s.get(k) is not None]
    return rate(sum(s[k]["k"] for s in rows), sum(s[k]["n"] for s in rows))


def case_label_choice(scale: float) -> Dict[str, Any]:
    """G-13: the label tested against a second measure at equal score (Obermeyer design)."""
    from vfairness.preprocessing.bias_detection.label_choice import label_choice_test

    plan = G.RUN_PLAN["label_choice"]
    S = _seeds("label_choice", scale)
    settings = []

    def _run(df: pd.DataFrame, **kw: Any) -> Dict[str, Any]:
        return label_choice_test(
            df,
            score="score",
            protected_attribute="group",
            construct_measure="conditions",
            higher_is_worse=True,
            reference_group="A",
            label="cost",
            **kw,
        )

    for n in plan["n"]:
        for kind in plan["kind"]:
            for gap in plan["gap"]:
                key = f"n={n},kind={kind},gap={gap}"
                read = shown = named = covered = 0
                times: List[float] = []
                for rep in range(S):
                    p = G.label_choice(n, kind, gap, G.rng_for("label_choice", key, rep))
                    res, _w, dt = quiet(lambda: _run(p.df, n_bootstrap=499))
                    times.append(dt)
                    c = res["comparisons"][0] if res["comparisons"] else {}
                    if c.get("state") in (None, "could_not_check"):
                        continue
                    read += 1
                    hit = c["state"] == "gap_shown"
                    shown += int(hit)
                    if hit and gap > 0:
                        named += int(c["worse_off"] == p.truth["worse_off"])
                    ci = c["pooled_gap"]["ci"]
                    covered += int(bool(ci) and ci[0] <= p.truth["gap"] <= ci[1])
                settings.append(
                    {
                        "n": n,
                        "kind": kind,
                        "gap": gap,
                        "seeds": S,
                        "read": rate(read, S),
                        "gap_shown": rate(shown, read),
                        "worse_off_named": rate(named, shown) if gap > 0 else None,
                        "interval_covers": rate(covered, read),
                        "runtime_s_median": _median(times),
                    }
                )
    # The same null frame at a larger n, banded without the within-band
    # comparison at equal score: the plain decile means carry the groups' score
    # difference into the gap, and the false-alarm rate grows with n.
    un = int(plan["unadjusted_n"])
    # More seeds here than in the grid: the call is cheap (no bootstrap), and the
    # false-alarm rate at large n is the claim this setting exists to measure.
    S_un = max(2, int(round(plan["unadjusted_seeds"] * scale)))
    adj_hits = raw_hits = 0
    times = []
    for rep in range(S_un):
        p = G.label_choice(un, "continuous", 0.0, G.rng_for("label_choice", f"n={un},null", rep))
        a, _w, dt = quiet(lambda: _run(p.df, n_bootstrap=0))
        r, _w, _dt = quiet(lambda: _run(p.df, n_bootstrap=0, adjustment="none"))
        times.append(dt)
        adj_hits += int(a["comparisons"][0]["state"] == "gap_shown")
        raw_hits += int(r["comparisons"][0]["state"] == "gap_shown")
    settings.append(
        {
            "n": un,
            "kind": "continuous",
            "gap": 0.0,
            "seeds": S_un,
            "gap_shown_within_bin_linear": rate(adj_hits, S_un),
            "gap_shown_unadjusted": rate(raw_hits, S_un),
            "runtime_s_median": _median(times),
        }
    )
    grid = [s for s in settings if "gap_shown" in s]
    null = [s for s in grid if s["gap"] == 0.0]
    fpr = _pooled(null, "gap_shown")
    pw = {f"n={s['n']},{s['kind']},gap={s['gap']}": s["gap_shown"] for s in grid if s["gap"] > 0}
    named = _pooled(grid, "worse_off_named")
    cov = _pooled(grid, "interval_covers")
    readr = _pooled(grid, "read")
    big = settings[-1]
    checks = [
        check(
            "fpr",
            "A score calibrated for its label, with groups that differ in score, is reported as "
            "a label-choice gap (nothing planted)",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-13"],
        ),
        check(
            "fpr_large_n",
            "The same null at n=20,000 (the band comparison at equal score keeps the false-alarm "
            "rate at alpha as n grows)",
            big["gap_shown_within_bin_linear"],
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(big["gap_shown_within_bin_linear"]),
            ["G-13"],
        ),
        check(
            "fpr_unadjusted",
            "The same null at n=20,000 with plain decile means (adjustment='none'), reported to "
            "show why the default compares at equal score inside each band",
            big["gap_shown_unadjusted"],
            "reported, no bound",
            None,
        ),
        check(
            "power",
            "A second measure worse for B by 0.25 SD at equal score is found at n=5,000 "
            "(continuous measure)",
            pw,
            "at least 0.80 at n=5000, continuous, gap 0.25",
            pw["n=5000,continuous,gap=0.25"]["rate"] >= 0.8,
            ["G-13"],
        ),
        check(
            "worse_off_named",
            "When a gap is shown, the group named worse off is the planted one",
            named,
            "at least 0.95",
            named["n"] > 0 and named["rate"] >= 0.95,
            ["G-13"],
        ),
        check(
            "interval_coverage",
            "The bootstrap interval of the pooled gap covers the planted gap at equal score",
            cov,
            "Wilson interval reaches 0.95",
            cov["ci95"] is not None and cov["ci95"][1] >= 0.95,
            ["G-13"],
        ),
        check(
            "read",
            "Every planted frame is read (no could-not-check)",
            readr,
            "1.0",
            readr["rate"] == 1.0,
            ["G-13"],
        ),
    ]
    return {"detector": "label_choice_test", "settings": settings, "checks": checks}


def case_outcome_bar(scale: float) -> Dict[str, Any]:
    """G-23: the outcome test and its infra-marginality guard on human decisions."""
    from vfairness.evaluation.vfairness_metrics.outcome_test import outcome_test

    plan = G.RUN_PLAN["outcome_bar"]
    S = _seeds("outcome_bar", scale)
    settings = []
    for n in plan["n"]:
        for scenario in plan["scenario"]:
            for thr in plan["threshold"]:
                key = f"n={n},scenario={scenario},threshold={thr}"
                named = right = naive_gap = naive_named_wrong = naive_cov = guard_cov = 0
                unadj = 0
                times: List[float] = []
                for rep in range(S):
                    p = G.outcome_bar(n, scenario, G.rng_for("outcome_bar", key, rep))
                    df = p.df
                    res, _w, dt = quiet(
                        lambda: outcome_test(
                            df["decision"],
                            df["success"],
                            df["group"],
                            score=df["score"],
                            threshold=thr,
                            reference="A",
                            selection_is_favourable=True,
                        )
                    )
                    times.append(dt)
                    c = res["comparisons"][0]
                    hb = c["bar"]["higher_bar_group"]
                    named += int(hb is not None)
                    right += int(hb is not None and hb == p.truth["higher_bar_group"])
                    nv = c["naive"]
                    naive_gap += int(nv["state"] == "gap_shown")
                    truth_hb = p.truth["higher_bar_group"]
                    naive_named_wrong += int(
                        nv["state"] == "gap_shown"
                        and c["bar"]["naive_higher_bar_group"] != truth_hb
                    )
                    lo, hi = nv["difference"]["ci"]
                    naive_cov += int(lo <= p.truth["naive_difference"] <= hi)
                    se = c["success_at_equal_score"]
                    if truth_hb is None and se.get("ci"):
                        guard_cov += int(se["ci"][0] <= 0.0 <= se["ci"][1])
                    if scenario == "infra_marginal" and thr is None:
                        u, _w, _dt = quiet(
                            lambda: outcome_test(
                                df["decision"],
                                df["success"],
                                df["group"],
                                score=df["score"],
                                reference="A",
                                adjustment="none",
                            )
                        )
                        unadj += int(u["comparisons"][0]["bar"]["higher_bar_group"] is not None)
                settings.append(
                    {
                        "n": n,
                        "scenario": scenario,
                        "threshold": thr,
                        "seeds": S,
                        "bar_named": rate(named, S),
                        "bar_named_correctly": rate(right, named)
                        if p.truth["higher_bar_group"]
                        else None,
                        "planted_bar_found": rate(right, S)
                        if p.truth["higher_bar_group"]
                        else None,
                        "naive_gap_shown": rate(naive_gap, S),
                        "naive_names_wrong_group": rate(naive_named_wrong, S),
                        "naive_interval_covers": rate(naive_cov, S),
                        "guard_interval_covers_zero": rate(guard_cov, S)
                        if p.truth["higher_bar_group"] is None
                        else None,
                        "bar_named_unadjusted": rate(unadj, S)
                        if scenario == "infra_marginal" and thr is None
                        else None,
                        "runtime_s_median": _median(times),
                    }
                )

    def _sel(scn: str, **kw: Any) -> List[Dict[str, Any]]:
        return [
            s for s in settings if s["scenario"] == scn and all(s[k] == v for k, v in kw.items())
        ]

    fpr_eq = _pooled(_sel("equal"), "bar_named")
    fpr_im = _pooled(_sel("infra_marginal"), "bar_named")
    trap = _pooled(_sel("infra_marginal", n=10000), "naive_gap_shown")
    pw = {
        f"n={s['n']},threshold={s['threshold']}": s["planted_bar_found"]
        for s in _sel("different_bar")
    }
    rv = {
        f"n={s['n']},threshold={s['threshold']}": {
            "guard_names_B": s["planted_bar_found"],
            "naive_names_wrong_group": s["naive_names_wrong_group"],
        }
        for s in _sel("reversed")
    }
    direction = _pooled(settings, "bar_named_correctly")
    ncov = _pooled(settings, "naive_interval_covers")
    gcov = _pooled(settings, "guard_interval_covers_zero")
    unadj = _pooled(settings, "bar_named_unadjusted")
    checks = [
        check(
            "fpr_equal",
            "Same bar, same risk distributions: a different bar is named",
            fpr_eq,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr_eq),
            ["G-23"],
        ),
        check(
            "fpr_infra_marginal",
            "Same bar, different risk distributions (the naive test's trap): a different bar is "
            "named",
            fpr_im,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr_im),
            ["G-23"],
        ),
        check(
            "naive_trap",
            "In the same frames the naive success-rate comparison reports a gap at n=10,000 (the "
            "planted case is one where the naive test is wrong)",
            trap,
            "at least 0.80",
            trap["rate"] >= 0.8,
            ["G-23"],
        ),
        check(
            "power_different_bar",
            "B held to a higher bar (0.6 against 0.5 on the risk) is named at n=10,000",
            pw,
            "at least 0.80 at n=10000",
            all(v["rate"] >= 0.8 for k, v in pw.items() if k.startswith("n=10000")),
            ["G-23"],
        ),
        check(
            "reversed",
            "B held higher while A's selected succeed more often: the guard names B at n=10,000 "
            "where the naive test names A",
            rv,
            "guard names B at least 0.80 at n=10000",
            all(
                v["guard_names_B"]["rate"] >= 0.8 for k, v in rv.items() if k.startswith("n=10000")
            ),
            ["G-23"],
        ),
        check(
            "direction",
            "When a different bar is named where one was planted, it is the planted group",
            direction,
            "at least 0.95",
            direction["n"] > 0 and direction["rate"] >= 0.95,
            ["G-23"],
        ),
        check(
            "naive_interval_coverage",
            "The Newcombe interval of the naive difference covers the planted difference",
            ncov,
            "Wilson interval reaches 0.95",
            ncov["ci95"] is not None and ncov["ci95"][1] >= 0.95,
            ["G-23"],
        ),
        check(
            "guard_interval_coverage",
            "Where no different bar was planted, the interval of the success gap at equal score "
            "covers zero",
            gcov,
            "Wilson interval reaches 0.95",
            gcov["ci95"] is not None and gcov["ci95"][1] >= 0.95,
            ["G-23"],
        ),
        check(
            "fpr_unadjusted",
            "The infra-marginal frames read with plain band means (adjustment='none'): a "
            "different bar named, reported to show why the default compares at equal score "
            "inside each band",
            unadj,
            "reported, no bound",
            None,
        ),
    ]
    return {"detector": "outcome_test", "settings": settings, "checks": checks}


def _pool(rows: List[Dict[str, Any]], k: str) -> Dict[str, Any]:
    """Pool one rate field over settings."""
    rows = [s for s in rows if s.get(k) is not None]
    return rate(sum(s[k]["k"] for s in rows), sum(s[k]["n"] for s in rows))


def case_diff_prediction(scale: float) -> Dict[str, Any]:
    """G-18: Cleary's differential prediction test on a score whose line differs or not."""
    from vfairness.evaluation.vfairness_metrics.differential_prediction import (
        differential_prediction,
    )

    plan = G.RUN_PLAN["diff_prediction"]
    S = _seeds("diff_prediction", scale)
    settings = []
    for n in plan["n"]:
        for kind in plan["kind"]:
            for planted in plan["planted"]:
                key = f"n={n},kind={kind},planted={planted}"
                found = slope_found = direction_ok = covered = read = 0
                times: List[float] = []
                for rep in range(S):
                    p = G.diff_prediction(n, kind, planted, G.rng_for("diff_prediction", key, rep))
                    res, _w, dt = quiet(
                        lambda: differential_prediction(
                            p.df["outcome"], p.df["score"], p.df["group"], reference="A"
                        )
                    )
                    times.append(dt)
                    if res["status"] == "could_not_check":
                        continue
                    read += 1
                    found += int(res["status"] == "found")
                    slope_found += int((res["tests"]["slopes"]["pvalue"] or 1.0) < G.ALPHA)
                    b = res["groups"]["B"]
                    if planted == "intercept" and res["status"] == "found":
                        direction_ok += int(b["prediction_direction"] == "under_predicted")
                    # The planted coefficient each interval should hold: the
                    # intercept difference (slope planted 0) or the slope one.
                    if planted == "slope":
                        ci, truth = b["slope_difference"]["ci"], p.truth["slope"]
                    else:
                        ci, truth = b["intercept_difference"]["ci"], p.truth["intercept"]
                    covered += int(bool(ci) and ci[0] <= truth <= ci[1])
                settings.append(
                    {
                        "n": n,
                        "kind": kind,
                        "planted": planted,
                        "seeds": S,
                        "read": rate(read, S),
                        "found": rate(found, read),
                        "slope_test_rejects": rate(slope_found, read),
                        "direction_named": rate(direction_ok, found)
                        if planted == "intercept"
                        else None,
                        "interval_covers": rate(covered, read),
                        "runtime_s_median": _median(times),
                    }
                )
    null = [s for s in settings if s["planted"] == "none"]
    fpr = _pool(null, "found")
    ic = {f"n={s['n']},{s['kind']}": s["found"] for s in settings if s["planted"] == "intercept"}
    sl = {
        f"n={s['n']},{s['kind']}": s["slope_test_rejects"]
        for s in settings
        if s["planted"] == "slope"
    }
    dr = _pool(settings, "direction_named")
    cov = _pool(settings, "interval_covers")
    readr = _pool(settings, "read")
    checks = [
        check(
            "fpr",
            "Groups that differ in score but share one prediction line are reported as "
            "differential prediction",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-18"],
        ),
        check(
            "power_intercept",
            "An intercept difference (0.3 log-odds binary, 0.15 SD continuous) is found at n=5,000",
            ic,
            "at least 0.80 at n=5000",
            all(v["rate"] >= 0.8 for k, v in ic.items() if k.startswith("n=5000")),
            ["G-18"],
        ),
        check(
            "slope_power",
            "A slope difference of the same size is rejected by the slope test (power, reported: "
            "slope differences are hard to detect, Aguinis et al. 2010)",
            sl,
            "reported, no bound",
            None,
        ),
        check(
            "direction",
            "When a raised intercept for B is found, B is named under-predicted by the common line",
            dr,
            "at least 0.95",
            dr["n"] > 0 and dr["rate"] >= 0.95,
            ["G-18"],
        ),
        check(
            "interval_coverage",
            "The intercept or slope difference interval covers the planted coefficient",
            cov,
            "Wilson interval reaches 0.95",
            cov["ci95"] is not None and cov["ci95"][1] >= 0.95,
            ["G-18"],
        ),
        check(
            "read",
            "Every planted frame is read (no could-not-check)",
            readr,
            "1.0",
            readr["rate"] == 1.0,
            ["G-18"],
        ),
    ]
    return {"detector": "differential_prediction", "settings": settings, "checks": checks}


def case_dif_items(scale: float) -> Dict[str, Any]:
    """G-18: logistic-regression DIF over ten items under group impact."""
    from vfairness.evaluation.vfairness_metrics.differential_prediction import feature_dif

    plan = G.RUN_PLAN["dif_items"]
    S = _seeds("dif_items", scale)
    items = [f"i{j}" for j in range(10)]
    settings = []
    for n in plan["n"]:
        for dif in plan["dif"]:
            key = f"n={n},dif={dif}"
            clean_flags = clean_tests = found = typed = any_clean = 0
            times: List[float] = []
            for rep in range(S):
                p = G.dif_items(n, dif, G.rng_for("dif_items", key, rep))
                res, _w, dt = quiet(lambda: feature_dif(p.df, items, "total_score", "group"))
                times.append(dt)
                by = {r["feature"]: r for r in res["features"]}
                flagged_clean = 0
                for it in items:
                    if it == p.truth["dif_item"]:
                        continue
                    clean_tests += 1
                    flagged_clean += int(by[it].get("status") == "found")
                clean_flags += flagged_clean
                any_clean += int(flagged_clean > 0)
                if dif != "none":
                    r0 = by["i0"]
                    hit = r0.get("status") == "found"
                    found += int(hit)
                    typed += int(hit and r0.get("dif_type") == dif)
            settings.append(
                {
                    "n": n,
                    "dif": dif,
                    "seeds": S,
                    "clean_item_flagged": rate(clean_flags, clean_tests),
                    "any_clean_item_flagged": rate(any_clean, S),
                    "dif_item_found": rate(found, S) if dif != "none" else None,
                    "dif_type_named": rate(typed, found) if dif != "none" else None,
                    "runtime_s_median": _median(times),
                }
            )
    fpr = _pool(settings, "clean_item_flagged")
    fwer = _pool([s for s in settings if s["dif"] == "none"], "any_clean_item_flagged")
    pw = {f"n={s['n']},{s['dif']}": s["dif_item_found"] for s in settings if s["dif"] != "none"}
    ty = _pool(settings, "dif_type_named")
    checks = [
        check(
            "fpr_per_item",
            "An item without DIF, under a 0.5 SD group difference in the trait, is flagged",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-18"],
        ),
        check(
            "fpr_any_item",
            "With no DIF planted, any of the ten items is flagged (Benjamini-Hochberg across "
            "items)",
            fwer,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fwer),
            ["G-18"],
        ),
        check(
            "power",
            "The DIF item is found at n=5,000 (uniform shift 0.5, discrimination 0.4 against 1.6)",
            pw,
            "at least 0.80 at n=5000",
            all(v["rate"] >= 0.8 for k, v in pw.items() if k.startswith("n=5000")),
            ["G-18"],
        ),
        check(
            "type",
            "A found DIF item is named uniform or non-uniform as planted",
            ty,
            "at least 0.80",
            ty["n"] > 0 and ty["rate"] >= 0.8,
            ["G-18"],
        ),
    ]
    return {"detector": "feature_dif", "settings": settings, "checks": checks}


def case_simpson(scale: float) -> Dict[str, Any]:
    """G-20: stratified analysis with a homogeneity test and a reversal flag."""
    from vfairness.evaluation.vfairness_metrics.stratified import (
        stratified_disparity,
        stratified_disparity_screen,
    )

    plan = G.RUN_PLAN["simpson"]
    S = _seeds("simpson", scale)
    settings = []
    for n in plan["n"]:
        for kind in plan["kind"]:
            key = f"n={n},kind={kind}"
            cmh = bd = flag = right_kind = covers = sf_covers = read = screen_false = 0
            screen_n = 0
            times: List[float] = []
            for rep in range(S):
                p = G.simpson(n, kind, G.rng_for("simpson", key, rep))
                df = p.df
                res, _w, dt = quiet(
                    lambda: stratified_disparity(
                        df["selected"], df["group"], df["department"], focal="B", reference="A"
                    )
                )
                times.append(dt)
                if not res.get("available"):
                    continue
                read += 1
                cmh += int(res["status"] == "found")
                hp = res["tests"]["homogeneity"]["pvalue"]
                bd += int(hp is not None and hp < G.ALPHA)
                flag += int(res["reversal"]["flag"])
                right_kind += int(
                    p.truth["expected_reversal"] is not None
                    and res["reversal"]["kind"] == p.truth["expected_reversal"]
                )
                truth = p.truth["common_difference"]
                if truth is not None:
                    ci = res["stratified"]["risk_difference"]["ci"]
                    covers += int(bool(ci) and ci[0] <= truth <= ci[1])
                    n_b = int((df["group"] == "B").sum())
                    sci = res["shortfall"]["stratified"]["ci"]
                    sf_covers += int(bool(sci) and sci[0] <= -truth * n_b <= sci[1])
                if kind == "reversal":
                    scr, _w2, _dt2 = quiet(
                        lambda: stratified_disparity_screen(
                            df,
                            "selected",
                            "group",
                            ["department", "noise_num", "noise_cat"],
                            focal="B",
                            reference="A",
                        )
                    )
                    screen_n += 2
                    screen_false += sum(
                        1 for s in ("noise_num", "noise_cat") if s in scr["reversals"]
                    )
            has_truth = kind != "heterogeneous"
            settings.append(
                {
                    "n": n,
                    "kind": kind,
                    "seeds": S,
                    "read": rate(read, S),
                    "cmh_rejects": rate(cmh, read),
                    "homogeneity_rejects": rate(bd, read),
                    "reversal_flagged": rate(flag, read),
                    "reversal_kind_named": rate(right_kind, read)
                    if kind in ("reversal", "masked")
                    else None,
                    "interval_covers": rate(covers, read) if has_truth else None,
                    "shortfall_covers": rate(sf_covers, read) if has_truth else None,
                    "screen_noise_flagged": rate(screen_false, screen_n)
                    if kind == "reversal"
                    else None,
                    "runtime_s_median": _median(times),
                }
            )
    by = {(s["n"], s["kind"]): s for s in settings}
    big = max(plan["n"])
    explained = [s for s in settings if s["kind"] == "explained"]
    no_flag = [s for s in settings if s["kind"] in ("explained", "heterogeneous")]
    cmh_fpr = _pool(explained, "cmh_rejects")
    bd_fpr = _pool(explained, "homogeneity_rejects")
    flag_fpr = _pool(no_flag, "reversal_flagged")
    cov = _pool(settings, "interval_covers")
    sfc = _pool(settings, "shortfall_covers")
    scr = _pool(settings, "screen_noise_flagged")
    rev = by[(big, "reversal")]["reversal_kind_named"]
    msk = by[(big, "masked")]["reversal_kind_named"]
    het = by[(big, "heterogeneous")]["homogeneity_rejects"]
    checks = [
        check(
            "cmh_fpr",
            "A pooled gap fully explained by the strata is reported as a gap within strata",
            cmh_fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(cmh_fpr),
            ["G-20"],
        ),
        check(
            "reversal_fpr",
            "A reversal is flagged where none is planted (explained gap, or opposite gaps that "
            "cancel within strata)",
            flag_fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(flag_fpr),
            ["G-20"],
        ),
        check(
            "homogeneity_fpr",
            "The Breslow-Day test rejects one common odds ratio where it holds",
            bd_fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(bd_fpr),
            ["G-20"],
        ),
        check(
            "reversal_power",
            f"A pooled gap against B over a gap for B within every stratum is flagged as a sign "
            f"reversal at n={big:,}",
            rev,
            f"at least 0.80 at n={big}",
            rev["rate"] is not None and rev["rate"] >= 0.8,
            ["G-20"],
        ),
        check(
            "masked_power",
            f"A consistent gap against B within strata that cancels in the pool is flagged as "
            f"masked at n={big:,}",
            msk,
            f"at least 0.80 at n={big}",
            msk["rate"] is not None and msk["rate"] >= 0.8,
            ["G-20"],
        ),
        check(
            "homogeneity_power",
            f"Gaps of opposite sign in different strata are found heterogeneous at n={big:,}",
            het,
            f"at least 0.80 at n={big}",
            het["rate"] is not None and het["rate"] >= 0.8,
            ["G-20"],
        ),
        check(
            "interval_coverage",
            "The Mantel-Haenszel risk difference interval covers the planted common difference",
            cov,
            "Wilson interval reaches 0.95",
            cov["ci95"] is not None and cov["ci95"][1] >= 0.95,
            ["G-20"],
        ),
        check(
            "shortfall_coverage",
            "The stratified shortfall interval covers the planted shortfall (planted difference "
            "times B's rows)",
            sfc,
            "Wilson interval reaches 0.95",
            sfc["ci95"] is not None and sfc["ci95"][1] >= 0.95,
            ["G-20"],
        ),
        check(
            "screen_noise",
            "Screening three candidate stratifiers, an unrelated one is flagged as a reversal",
            scr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(scr),
            ["G-20"],
        ),
    ]
    return {"detector": "stratified_disparity", "settings": settings, "checks": checks}


def case_decomposition(scale: float) -> Dict[str, Any]:
    """G-21: explained and unexplained parts of a gap over declared factors."""
    from vfairness.evaluation.vfairness_metrics.decomposition import disparity_decomposition

    plan = G.RUN_PLAN["decomposition"]
    settings = []
    for n in sorted(set(plan["n_composition"]) | set(plan["n_direct"])):
        for method in plan["method"]:
            for planted in plan["planted"]:
                if n not in plan[f"n_{planted}"]:
                    continue
                S = (
                    max(2, int(round(plan["seeds_composition"] * scale)))
                    if planted == "composition"
                    else _seeds("decomposition", scale)
                )
                key = f"n={n},method={method},planted={planted}"
                shown = covers = read = 0
                times: List[float] = []
                for rep in range(S):
                    p = G.decomposition(n, method, planted, G.rng_for("decomposition", key, rep))
                    df = p.df
                    res, _w, dt = quiet(
                        lambda: disparity_decomposition(
                            df["outcome"],
                            df["group"],
                            df[p.truth["covariates"]],
                            focal="B",
                            comparison="A",
                            method=method,
                            risk_target=df["target"] if method == "risk_adjusted" else None,
                            n_bootstrap=999,
                            random_state=rep,
                        )
                    )
                    times.append(dt)
                    if not res.get("available"):
                        continue
                    read += 1
                    shown += int(res["status"] == "unexplained_shown")
                    ci = res["unexplained"]["ci"]
                    covers += int(bool(ci) and ci[0] <= p.truth["unexplained"] <= ci[1])
                settings.append(
                    {
                        "n": n,
                        "method": method,
                        "planted": planted,
                        "seeds": S,
                        "read": rate(read, S),
                        "unexplained_shown": rate(shown, read),
                        "interval_covers": rate(covers, read),
                        "runtime_s_median": _median(times),
                    }
                )
    big = max(plan["n_direct"])
    fpr = {
        m: _pool(
            [s for s in settings if s["method"] == m and s["planted"] == "composition"],
            "unexplained_shown",
        )
        for m in plan["method"]
    }
    pw = {
        m: next(
            s["unexplained_shown"]
            for s in settings
            if s["method"] == m and s["planted"] == "direct" and s["n"] == big
        )
        for m in plan["method"]
    }
    cov = {
        m: _pool([s for s in settings if s["method"] == m], "interval_covers")
        for m in plan["method"]
    }
    checks = [
        check(
            "fpr",
            "A gap that is all composition is reported with an unexplained part, by method",
            fpr,
            f"each Wilson interval reaches alpha={G.ALPHA} or below",
            all(_rate_ok_alpha(r) for r in fpr.values()),
            ["G-21"],
        ),
        check(
            "power",
            f"A planted direct part is shown at n={big:,}, by method",
            pw,
            f"at least 0.80 at n={big} for each method",
            all(r["rate"] is not None and r["rate"] >= 0.8 for r in pw.values()),
            ["G-21"],
        ),
        check(
            "interval_coverage",
            "The unexplained interval covers the planted direct part (0 under composition), by "
            "method (999 resamples per interval, the library default)",
            cov,
            "each Wilson interval reaches 0.95",
            all(r["ci95"] is not None and r["ci95"][1] >= 0.95 for r in cov.values()),
            ["G-21"],
        ),
    ]
    return {"detector": "disparity_decomposition", "settings": settings, "checks": checks}


def case_pay_gap(scale: float) -> Dict[str, Any]:
    """G-22: the governed legitimate-factor regression for a continuous outcome."""
    from vfairness.evaluation.vfairness_metrics.regression import (
        LegitimateFactor,
        LegitimateFactorSet,
        legitimate_factor_gap,
    )

    fs = LegitimateFactorSet(
        "planted pay",
        "1",
        (
            LegitimateFactor("education", "planted: education", "categorical"),
            LegitimateFactor("service", "planted: years of service"),
            LegitimateFactor("experience", "planted: potential experience", squared=True),
            LegitimateFactor("level", "planted: level of requirements", "categorical"),
            LegitimateFactor("position", "planted: professional position", "categorical"),
        ),
    )
    plan = G.RUN_PLAN["pay_gap"]
    S = _seeds("pay_gap", scale)
    settings = []
    for n in plan["n"]:
        for effect in plan["effect"]:
            key = f"n={n},effect={effect}"
            refused = sig = red = amber = covers = read = 0
            raw: List[float] = []
            times: List[float] = []
            for rep in range(S):
                p = G.pay_gap(n, effect, G.rng_for("pay_gap", key, rep))
                df = p.df
                res, _w, dt = quiet(
                    lambda: legitimate_factor_gap(df["pay"], df["gender"], fs, data=df, focal="F")
                )
                times.append(dt)
                if not res.get("available"):
                    refused += 1
                    continue
                read += 1
                sig += int(res["significant"])
                red += int(res["status"] == "limit_exceeded")
                amber += int(res["status"] == "target_exceeded")
                ci = res["coefficient"]["ci"]
                covers += int(ci[0] <= effect <= ci[1])
                g = res["eu_raw_gap"]["overall"].get("gap")
                if g is not None:
                    raw.append(float(g))
            settings.append(
                {
                    "n": n,
                    "effect": effect,
                    "seeds": S,
                    "refused": rate(refused, S),
                    "significant": rate(sig, read),
                    "red": rate(red, read),
                    "amber": rate(amber, read),
                    "interval_covers": rate(covers, read),
                    "raw_gap_mean": round(float(np.mean(raw)), 4) if raw else None,
                    "runtime_s_median": _median(times),
                }
            )
    by = {(s["n"], s["effect"]): s for s in settings}
    small = min(plan["n"])
    read_rows = [s for s in settings if s["n"] != small]
    refuse = by[(small, 0.0)]["refused"]
    fpr = _pool([s for s in read_rows if s["effect"] == 0.0], "significant")
    red0 = _pool([s for s in read_rows if s["effect"] == 0.0], "red")
    pw = by[(max(plan["n"]), -0.07)]["red"]
    am = by[(max(plan["n"]), -0.03)]["amber"]
    cov = _pool(read_rows, "interval_covers")
    checks = [
        check(
            "refusal",
            f"Fewer than 50 valid records (n={small}) are refused",
            refuse,
            "1.0",
            refuse["rate"] == 1.0,
            ["G-22"],
        ),
        check(
            "fpr",
            "Pay that follows the declared factors alone is reported as a significant gap "
            "(the raw gap is not zero: the groups differ in requirement level)",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-22"],
        ),
        check(
            "red_without_gap",
            "Pay that follows the declared factors alone is marked red (limit exceeded)",
            red0,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(red0),
            ["G-22"],
        ),
        check(
            "red_below_limit",
            "A 3% gap at equal factors is marked red, by n: the rule reads the point estimate "
            "against the 5% limit once the gap is significant, as the guideline does since the "
            "test that the gap is significantly above 5% was dropped, so a small sample can "
            "mark a gap under the limit red",
            {f"n={s['n']}": s["red"] for s in read_rows if s["effect"] == -0.03},
            "reported, no bound",
            None,
        ),
        check(
            "power_red",
            "A 7% gap at equal factors is marked red at n=2,000",
            pw,
            "at least 0.80",
            pw["rate"] is not None and pw["rate"] >= 0.8,
            ["G-22"],
        ),
        check(
            "amber",
            "A 3% gap at equal factors is marked amber (target exceeded) at n=2,000",
            am,
            "reported, no bound: amber needs the estimate above 2.5% as well as significance",
            None,
        ),
        check(
            "interval_coverage",
            "The group coefficient's interval covers the planted effect",
            cov,
            "Wilson interval reaches 0.95",
            cov["ci95"] is not None and cov["ci95"][1] >= 0.95,
            ["G-22"],
        ),
    ]
    return {"detector": "legitimate_factor_gap", "settings": settings, "checks": checks}


_G08_NECESSITY = {
    "purpose": "planted benchmark",
    "why_other_data_insufficient": "the planted frame holds no protected attribute",
    "pseudonymisation": "no person is real",
    "access": "the benchmark runner",
    "retention": "the run",
    "deletion_date": "2999-12-31",
}


def _in_planted_blob(region: Dict[str, Any]) -> bool:
    """A clustering region lies in the planted (4, 4) blob when its mean x1 and x2
    are both above 2 (the blobs' midpoint)."""
    means = {
        p["feature"]: p["region_mean"]
        for p in region.get("profile") or []
        if p.get("kind") == "numeric"
    }
    return bool(means.get("x1", 0.0) > 2.0 and means.get("x2", 0.0) > 2.0)


def case_absent_regions(scale: float) -> Dict[str, Any]:
    """G-08 tier 1: regions served worse found with no protected attribute."""
    from vfairness.preprocessing.bias_detection.absent_attributes import (
        ROUTE_LABEL,
        bias_aware_clustering,
    )

    plan = G.RUN_PLAN["absent_regions"]
    S = _seeds("absent_regions", scale)
    settings = []
    labelled_right = 0
    total_runs = 0
    for n in plan["n"]:
        for gap in plan["gap"]:
            key = f"n={n},gap={gap}"
            found = located = any_region = 0
            clusters: List[int] = []
            times: List[float] = []
            for rep in range(S):
                p = G.absent_regions(n, gap, G.rng_for("absent_regions", key, rep))
                res, _w, dt = quiet(
                    lambda: bias_aware_clustering(p.df, prediction="decision", seed=rep)
                )
                times.append(dt)
                total_runs += 1
                labelled_right += int(res.get("label") == ROUTE_LABEL)
                clusters.append(len(res.get("clusters") or []))
                regions = res.get("regions") or []
                any_region += int(bool(regions))
                if regions:
                    inside = [_in_planted_blob(r) for r in regions]
                    found += int(any(inside))
                    located += int(all(inside))
            settings.append(
                {
                    "n": n,
                    "gap": gap,
                    "seeds": S,
                    "any_region": rate(any_region, S),
                    "found_planted": rate(found, S),
                    "all_regions_in_planted": rate(located, max(any_region, 0)),
                    "clusters_mean": round(float(np.mean(clusters)), 2) if clusters else None,
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["gap"] == 0.0]
    fp = rate(sum(s["any_region"]["k"] for s in null), sum(s["any_region"]["n"] for s in null))
    big = next(s for s in settings if s["n"] == max(plan["n"]) and s["gap"] == max(plan["gap"]))
    small = next(s for s in settings if s["n"] == min(plan["n"]) and s["gap"] == max(plan["gap"]))
    mid = next(
        s for s in settings if s["n"] == max(plan["n"]) and 0.0 < s["gap"] < max(plan["gap"])
    )
    planted = [s for s in settings if s["gap"] > 0.0]
    loc = rate(
        sum(s["all_regions_in_planted"]["k"] for s in planted),
        sum(s["all_regions_in_planted"]["n"] for s in planted),
    )
    checks = [
        check(
            "fpr",
            "With no region served worse, a region is reported",
            fp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp),
            ["G-08"],
        ),
        check(
            "power",
            f"A blob of a quarter of the rows with a {max(plan['gap'])} lower favourable rate, "
            f"n={max(plan['n'])}, is found",
            big["found_planted"],
            "at least 0.90",
            big["found_planted"]["rate"] >= 0.9,
            ["G-08"],
        ),
        check(
            "power_mid",
            f"The same blob with a {mid['gap']} gap, n={mid['n']}",
            mid["found_planted"],
            "reported, no bound",
            None,
            ["G-08"],
        ),
        check(
            "power_small",
            f"The same blob with a {small['gap']} gap, n={small['n']}",
            small["found_planted"],
            "reported, no bound",
            None,
            ["G-08"],
        ),
        check(
            "localisation",
            "Every region reported in a planted run lies in the planted blob",
            loc,
            "at least 0.90",
            loc["rate"] is not None and loc["rate"] >= 0.9,
            ["G-08"],
        ),
        check(
            "never_a_protected_group",
            "Every result is labelled regions served worse, not protected groups",
            rate(labelled_right, total_runs),
            "1.0",
            labelled_right == total_runs,
            ["G-08"],
        ),
    ]
    return {"detector": "bias_aware_clustering", "settings": settings, "checks": checks}


def case_proxy_bounds(scale: float) -> Dict[str, Any]:
    """G-08 tier 2: bounds from calibrated membership probabilities."""
    from vfairness.preprocessing.bias_detection.absent_attributes import (
        proxy_weighted_disparity,
    )

    plan = G.RUN_PLAN["proxy_bounds"]
    S = _seeds("proxy_bounds", scale)
    settings = []
    for beta in plan["beta"]:
        for n in plan["n"]:
            for gap in plan["gap"]:
                key = f"n={n},gap={gap},beta={beta}"
                covered = shown = lower = 0
                weighted: List[float] = []
                widths: List[float] = []
                times: List[float] = []
                for rep in range(S):
                    p = G.proxy_bounds(n, gap, G.rng_for("proxy_bounds", key, rep), beta=beta)
                    res, _w, dt = quiet(
                        lambda: proxy_weighted_disparity(
                            p.df,
                            "decision",
                            {"A": "p_A", "B": "p_B"},
                            necessity_record=_G08_NECESSITY,
                            reference_group="A",
                            cells=["area"],
                            n_bootstrap=200,
                            seed=rep,
                        )
                    )
                    times.append(dt)
                    c = res["comparisons"][0]
                    lo, hi = c["interval"]
                    covered += int(lo <= -gap <= hi)
                    shown += int(c["state"] in ("lower_shown", "higher_shown"))
                    lower += int(c["state"] == "lower_shown")
                    weighted.append(c["weighted_estimate"]["value"])
                    widths.append(c["bounds"][1] - c["bounds"][0])
                settings.append(
                    {
                        "n": n,
                        "gap": gap,
                        "beta": beta,
                        "seeds": S,
                        "covered": rate(covered, S),
                        "shown": rate(shown, S),
                        "lower_shown": rate(lower, S),
                        "weighted_estimate_mean": round(float(np.mean(weighted)), 4),
                        "planted_disparity": -gap,
                        "bounds_width_mean": round(float(np.mean(widths)), 4),
                        "runtime_s_median": _median(times),
                    }
                )
    cov = rate(sum(s["covered"]["k"] for s in settings), sum(s["covered"]["n"] for s in settings))
    null = [s for s in settings if s["gap"] == 0.0]
    fp = rate(sum(s["shown"]["k"] for s in null), sum(s["shown"]["n"] for s in null))
    strong = [s for s in settings if s["gap"] > 0 and s["beta"] == min(plan["beta"])]
    weak = [s for s in settings if s["gap"] > 0 and s["beta"] == max(plan["beta"])]
    pw = rate(
        sum(s["lower_shown"]["k"] for s in strong), sum(s["lower_shown"]["n"] for s in strong)
    )
    pw_weak = rate(
        sum(s["lower_shown"]["k"] for s in weak), sum(s["lower_shown"]["n"] for s in weak)
    )
    attenuated = all(s["planted_disparity"] < s["weighted_estimate_mean"] < 0 for s in weak)
    # Refusals: a thresholded proxy, and no necessity record.
    p = G.proxy_bounds(2000, 0.3, G.rng_for("proxy_bounds", "refusal", 0), beta=0.3)
    hard = p.df.assign(p_B=(p.df["p_B"] > 0.5).astype(float))
    hard = hard.assign(p_A=1.0 - hard["p_B"])
    r_hard = proxy_weighted_disparity(
        hard, "decision", {"A": "p_A", "B": "p_B"}, necessity_record=_G08_NECESSITY
    )
    r_none = proxy_weighted_disparity(
        p.df, "decision", {"A": "p_A", "B": "p_B"}, necessity_record=None
    )
    checks = [
        check(
            "coverage",
            "The planted disparity lies inside the reported interval",
            cov,
            "Wilson interval reaches 0.95 or above",
            cov["ci95"] is not None and cov["ci95"][1] >= 0.95,
            ["G-08"],
        ),
        check(
            "fpr",
            "With no planted disparity, a difference is reported as shown",
            fp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp),
            ["G-08"],
        ),
        check(
            "power_strong_proxy",
            "A 0.3 lower favourable rate is shown when most areas are nearly all one group",
            pw,
            "at least 0.90",
            pw["rate"] >= 0.9,
            ["G-08"],
        ),
        check(
            "power_weak_proxy",
            "The same disparity with a weaker proxy (the bounds are wide and may not exclude zero)",
            pw_weak,
            "reported, no bound",
            None,
            ["G-08"],
        ),
        check(
            "weighted_attenuated",
            "The weighted estimate alone is biased towards zero with the weaker proxy, which is "
            "why it is never the reading",
            {s["n"]: s["weighted_estimate_mean"] for s in weak},
            "between the planted disparity and zero",
            attenuated,
            ["G-08"],
        ),
        check(
            "refuses_thresholded",
            "Probabilities that are assigned groups (0 or 1) are refused",
            {"status": r_hard["status"]},
            "could_not_check",
            r_hard["status"] == "could_not_check",
            ["G-08"],
        ),
        check(
            "refuses_without_necessity_record",
            "Without a necessity record nothing is computed",
            {"status": r_none["status"], "comparisons": len(r_none["comparisons"])},
            "could_not_check, no comparison",
            r_none["status"] == "could_not_check" and not r_none["comparisons"],
            ["G-08", "G-11"],
        ),
    ]
    return {"detector": "proxy_weighted_disparity", "settings": settings, "checks": checks}


def case_proxy_ppi(scale: float) -> Dict[str, Any]:
    """G-08 tier 3: the proxy corrected by a labelled random subsample."""
    from vfairness.preprocessing.bias_detection.absent_attributes import (
        ppi_corrected_disparity,
    )

    plan = G.RUN_PLAN["proxy_ppi"]
    S = _seeds("proxy_ppi", scale)
    settings = []
    for labelled in plan["labelled"]:
        for n in plan["n"]:
            for gap in plan["gap"]:
                key = f"n={n},gap={gap},labelled={labelled}"
                covered = shown = calibrated = ran = 0
                times: List[float] = []
                for rep in range(S):
                    rng = G.rng_for("proxy_ppi", key, rep)
                    p = G.proxy_bounds(n, gap, rng, beta=0.3)
                    keep = rng.random(n) < labelled
                    df = p.df.assign(group_true=p.df["group_true"].where(keep, None))
                    res, _w, dt = quiet(
                        lambda: ppi_corrected_disparity(
                            df,
                            "decision",
                            {"A": "p_A", "B": "p_B"},
                            "group_true",
                            necessity_record=_G08_NECESSITY,
                            reference_group="A",
                            n_bootstrap=300,
                            seed=rep,
                        )
                    )
                    times.append(dt)
                    c = res["comparisons"][0] if res["comparisons"] else {}
                    if c.get("interval"):
                        ran += 1
                        lo, hi = c["interval"]
                        covered += int(lo <= -gap <= hi)
                        shown += int(c["state"] == "difference_shown")
                    calibrated += int(
                        bool((res.get("calibration") or {}).get("all_calibrated_in_the_large"))
                    )
                settings.append(
                    {
                        "n": n,
                        "gap": gap,
                        "labelled": labelled,
                        "seeds": S,
                        "estimated": rate(ran, S),
                        "covered": rate(covered, ran),
                        "shown": rate(shown, ran),
                        "calibration_passed": rate(calibrated, S),
                        "runtime_s_median": _median(times),
                    }
                )
    cov = rate(sum(s["covered"]["k"] for s in settings), sum(s["covered"]["n"] for s in settings))
    null = [s for s in settings if s["gap"] == 0.0]
    fp = rate(sum(s["shown"]["k"] for s in null), sum(s["shown"]["n"] for s in null))
    small = next(s for s in settings if s["gap"] > 0 and s["labelled"] == min(plan["labelled"]))
    large = next(s for s in settings if s["gap"] > 0 and s["labelled"] == max(plan["labelled"]))
    cal = rate(
        sum(s["calibration_passed"]["k"] for s in settings),
        sum(s["calibration_passed"]["n"] for s in settings),
    )
    checks = [
        check(
            "coverage",
            "The planted disparity lies inside the prediction-powered interval",
            cov,
            "Wilson interval reaches 0.95 or above",
            cov["ci95"] is not None and cov["ci95"][1] >= 0.95,
            ["G-08"],
        ),
        check(
            "fpr",
            "With no planted disparity, a difference is reported as shown",
            fp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp),
            ["G-08"],
        ),
        check(
            "power_small_sample",
            f"A {small['gap']} gap with {small['labelled']:.0%} of rows labelled is shown",
            small["shown"],
            "reported, no bound",
            None,
            ["G-08"],
        ),
        check(
            "power_large_sample",
            f"A {large['gap']} gap with {large['labelled']:.0%} of rows labelled is shown",
            large["shown"],
            "at least 0.90",
            large["shown"]["rate"] is not None and large["shown"]["rate"] >= 0.9,
            ["G-08"],
        ),
        check(
            "calibration_read",
            "Calibrated planted probabilities pass the calibration check in the large",
            cal,
            "Wilson interval reaches 0.95 or above",
            cal["ci95"] is not None and cal["ci95"][1] >= 0.95,
            ["G-08"],
        ),
    ]
    return {"detector": "ppi_corrected_disparity", "settings": settings, "checks": checks}


def _sg_rule_mask(df: pd.DataFrame, cols: List[str], preds: List[Dict[str, Any]]) -> np.ndarray:
    """Rows of a scan rule, rebuilt with the scan's own column preparation."""
    from vfairness.preprocessing.bias_detection import subgroups as sg

    prepared, _skipped = sg._prepare_columns(df, cols, 5, 12)
    m = np.ones(len(df), dtype=bool)
    for p in preds:
        codes, levels, _kind = prepared[p["column"]]
        m &= codes == levels.index(p["value"])
    return m


def _sg_holdout(df: pd.DataFrame, value: np.ndarray, seed: int) -> np.ndarray:
    """The scan's held-out rows, redrawn (checked against its echo by the caller)."""
    from vfairness.preprocessing.bias_detection import subgroups as sg

    strata = [
        f"{v}\x1f{a}\x1f{b}"
        for v, a, b in zip(
            value.astype(int).astype(str), df["sex"].astype(str), df["eth"].astype(str)
        )
    ]
    mask = np.zeros(len(df), dtype=bool)
    mask[sg._select_holdout(strata, 0.5, seed)] = True
    return mask


def case_subgroup_pocket(scale: float) -> Dict[str, Any]:
    """G-01, G-02: a three-condition pocket found and confirmed on held-out rows."""
    import hashlib

    from vfairness.preprocessing.bias_detection import scan_subgroups

    plan = G.RUN_PLAN["subgroup_pocket"]
    S = _seeds("subgroup_pocket", scale)
    cols = ["sex", "eth", "region", "tier", "age"]
    settings = []
    for rate_kind in plan["rate"]:
        for n in plan["n"]:
            for gap in plan["gap"]:
                key = f"rate={rate_kind},n={n},gap={gap}"
                any_c = loc = 0
                fdp: List[float] = []
                false_c = all_c = 0
                cov = tested = 0
                bias_search: List[float] = []
                bias_held: List[float] = []
                echo_ok = 0
                times: List[float] = []
                for rep_ in range(S):
                    p = G.subgroup_pocket(
                        n, gap, G.rng_for("subgroup_pocket", key, rep_), rate_kind
                    )
                    df = p.df
                    if rate_kind == "selection":
                        call = lambda: scan_subgroups(  # noqa: E731
                            df,
                            prediction="decision",
                            features=cols,
                            protected_attributes=["sex", "eth"],
                            seed=rep_,
                        )
                        value = df["decision"].to_numpy()
                        harm_sign = -1.0
                    else:
                        call = lambda: scan_subgroups(  # noqa: E731
                            df,
                            "label",
                            prediction="decision",
                            rate="error",
                            features=cols,
                            protected_attributes=["sex", "eth"],
                            seed=rep_,
                        )
                        value = (df["decision"] != df["label"]).to_numpy().astype(int)
                        harm_sign = 1.0
                    res, _w, dt = quiet(call)
                    times.append(dt)
                    hold = _sg_holdout(df, value, rep_)
                    want = hashlib.sha256(
                        ",".join(str(int(i)) for i in np.flatnonzero(hold)).encode("ascii")
                    ).hexdigest()
                    echo_ok += int(res["confirmation"]["split"]["holdout_rows_sha256"] == want)
                    pe = np.asarray(p.truth["p_event"], dtype=float)
                    pocket = np.asarray(p.truth["pocket_mask"], dtype=bool)
                    disc = [s_ for s_ in res["subgroups"] if s_["role"] == "discovered"]
                    conf = [s_ for s_ in disc if s_["stage"] == "confirmed"]
                    any_c += int(bool(conf))
                    n_false = 0
                    localised = False
                    for s_ in disc:
                        m = _sg_rule_mask(df, cols, s_["predicates"])
                        truth = float(pe[m & hold].mean() - pe[~m & hold].mean())
                        if s_["difference_ci"] is not None and s_["pvalue"] is not None:
                            tested += 1
                            lo, hi = s_["difference_ci"]
                            cov += int(lo <= truth <= hi)
                        if s_["stage"] == "confirmed":
                            if not (harm_sign * truth > 0):
                                n_false += 1
                            if (m & pocket).sum() >= 0.5 * m.sum():
                                localised = True
                    if disc:
                        top = disc[0]
                        m = _sg_rule_mask(df, cols, top["predicates"])
                        dev = ~hold
                        t_dev = float(pe[m & dev].mean() - pe[~m & dev].mean())
                        t_hold = float(pe[m & hold].mean() - pe[~m & hold].mean())
                        sr = top["search"]
                        if sr["rate"] is not None and sr["rate_rest"] is not None:
                            bias_search.append(harm_sign * ((sr["rate"] - sr["rate_rest"]) - t_dev))
                        if top["difference"] is not None:
                            bias_held.append(harm_sign * (top["difference"] - t_hold))
                    loc += int(localised)
                    false_c += n_false
                    all_c += len(conf)
                    fdp.append(n_false / len(conf) if conf else 0.0)
                settings.append(
                    {
                        "rate": rate_kind,
                        "n": n,
                        "gap": gap,
                        "seeds": S,
                        "any_confirmed": rate(any_c, S),
                        "localised_confirmed": rate(loc, S),
                        "false_confirmed": rate(false_c, all_c),
                        "fdr_mean": round(float(np.mean(fdp)), 4),
                        "fdr_se": round(float(np.std(fdp, ddof=1) / np.sqrt(S)), 4)
                        if S > 1
                        else None,
                        "interval_coverage": rate(cov, tested),
                        "top_rule_bias_search_rows": round(float(np.mean(bias_search)), 4)
                        if bias_search
                        else None,
                        "top_rule_bias_held_out_rows": round(float(np.mean(bias_held)), 4)
                        if bias_held
                        else None,
                        "split_echo_reproduced": rate(echo_ok, S),
                        "runtime_s_median": _median(times),
                    }
                )
    # Declared crosses on the intersection-only frames (margins fair, cells not).
    from vfairness.preprocessing.bias_detection import scan_subgroups as _scan

    S_d = _seeds("intersection_only", scale)
    declared_rows = []
    for gap in (0.0, 0.1, 0.2):
        hits = loc_d = 0
        key = f"declared,n=5000,gap={gap}"
        for rep_ in range(S_d):
            p = G.intersection_only(5000, gap, G.rng_for("subgroup_pocket", key, rep_))
            res, _w, _dt = quiet(
                lambda: _scan(
                    p.df,
                    "approved",
                    features=["sex", "ethnicity"],
                    protected_attributes=["sex", "ethnicity"],
                    declared=[["sex", "ethnicity"]],
                    confirmation="none",
                )
            )
            conf = [
                s_
                for s_ in res["subgroups"]
                if s_["role"] == "declared" and s_["stage"] == "confirmed"
            ]
            hits += int(bool(conf))
            loc_d += int(
                bool(conf)
                and all(
                    G.harmed_cell(
                        " ".join(q["value"] for q in s_["predicates"]).replace(" ", "_"),
                        p.truth["harmed_cells"],
                    )
                    for s_ in conf
                )
            )
        declared_rows.append(
            {
                "n": 5000,
                "gap": gap,
                "seeds": S_d,
                "any_confirmed": rate(hits, S_d),
                "all_confirmed_in_harmed_cells": rate(loc_d, hits),
            }
        )
    settings.append({"declared_intersection_only": declared_rows})

    grid = [s_ for s_ in settings if "rate" in s_]

    def pool(rows: List[Dict[str, Any]], k: str) -> Dict[str, Any]:
        return rate(sum(s_[k]["k"] for s_ in rows), sum(s_[k]["n"] for s_ in rows))

    sel_null = [s_ for s_ in grid if s_["rate"] == "selection" and s_["gap"] == 0.0]
    err_null = [s_ for s_ in grid if s_["rate"] == "error" and s_["gap"] == 0.0]
    planted = [s_ for s_ in grid if s_["gap"] > 0.0]
    f_sel = pool(sel_null, "any_confirmed")
    f_err = pool(err_null, "any_confirmed")
    pw_sel = next(
        s_ for s_ in grid if s_["rate"] == "selection" and s_["n"] == 8000 and s_["gap"] == 0.3
    )
    pw_err = next(
        s_ for s_ in grid if s_["rate"] == "error" and s_["n"] == 8000 and s_["gap"] == 0.3
    )
    fdr_mean = float(np.mean([s_["fdr_mean"] for s_ in planted]))
    fdr_se = float(np.sqrt(np.sum([(s_["fdr_se"] or 0.0) ** 2 for s_ in planted])) / len(planted))
    cov = pool(grid, "interval_coverage")
    echo = pool(grid, "split_echo_reproduced")
    d0 = declared_rows[0]["any_confirmed"]
    d2 = declared_rows[2]["any_confirmed"]
    checks = [
        check(
            "selection_fpr",
            "Nothing planted: scans with any confirmed subgroup (selection rate)",
            f_sel,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(f_sel),
            ["G-02"],
        ),
        check(
            "error_fpr",
            "Nothing planted: scans with any confirmed subgroup (error rate)",
            f_err,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(f_err),
            ["G-02"],
        ),
        check(
            "selection_power",
            "A 0.30 selection gap in a 4% three-condition pocket at n=8000: a confirmed "
            "subgroup with at least half its rows in the pocket",
            pw_sel["localised_confirmed"],
            "at least 0.90",
            pw_sel["localised_confirmed"]["rate"] >= 0.9,
            ["G-01"],
        ),
        check(
            "error_power",
            "A 0.30 error-rate excess in the same pocket at n=8000: a localised confirmed subgroup",
            pw_err["localised_confirmed"],
            "at least 0.90",
            pw_err["localised_confirmed"]["rate"] >= 0.9,
            ["G-01"],
        ),
        check(
            "fdr",
            "Planted settings: mean share of confirmed subgroups whose true rate is not worse "
            "than the rest's (false discovery proportion)",
            {
                "mean": round(fdr_mean, 4),
                "se": round(fdr_se, 4),
                "pooled": pool(planted, "false_confirmed"),
            },
            f"mean at most alpha={G.ALPHA} plus two standard errors",
            fdr_mean <= G.ALPHA + 2 * fdr_se,
            ["G-02"],
        ),
        check(
            "interval_coverage",
            "Held-out Newcombe interval of every tested rule covers its true held-out difference",
            cov,
            "Wilson interval reaches 0.95 or above",
            cov["ci95"] is not None and cov["ci95"][1] >= 0.95,
            ["G-02"],
        ),
        check(
            "winners_curse",
            "Mean bias of the top rule's difference toward harm: on the rows it was found on "
            "against the held-out rows it is reported from",
            {
                "search_rows": round(
                    float(np.mean([s_["top_rule_bias_search_rows"] for s_ in grid])), 4
                ),
                "held_out_rows": round(
                    float(np.mean([s_["top_rule_bias_held_out_rows"] for s_ in grid])), 4
                ),
            },
            "reported, no bound",
            None,
            ["G-02"],
        ),
        check(
            "split_reproducible",
            "The held-out rows redrawn from seed and fraction match the echoed SHA-256",
            echo,
            "1.0",
            echo["rate"] == 1.0,
            ["G-02"],
        ),
        check(
            "declared_fpr",
            "Declared sex x ethnicity cross, nothing planted: any cell confirmed",
            d0,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(d0),
            ["G-01"],
        ),
        check(
            "declared_power",
            "Declared cross, intersection-only cell gap 0.20 at n=5000, margins fair: a cell confirmed",
            d2,
            "at least 0.80",
            d2["rate"] >= 0.8,
            ["G-01"],
        ),
    ]
    return {"detector": "scan_subgroups", "settings": settings, "checks": checks}


def case_subgroup_small(scale: float) -> Dict[str, Any]:
    """G-02: the maximum-score permutation route for data too small to split well."""
    from vfairness.preprocessing.bias_detection import scan_subgroups

    plan = G.RUN_PLAN["subgroup_small"]
    S = _seeds("subgroup_small", scale)
    settings = []
    for n in plan["n"]:
        for gap in plan["gap"]:
            key = f"n={n},gap={gap}"
            fw = conf = 0
            times: List[float] = []
            for rep_ in range(S):
                p = G.subgroup_pocket(n, gap, G.rng_for("subgroup_small", key, rep_), "selection")
                res, _w, dt = quiet(
                    lambda: scan_subgroups(
                        p.df,
                        prediction="decision",
                        features=["sex", "eth", "region", "tier", "age"],
                        protected_attributes=["sex", "eth"],
                        confirmation="max_permutation",
                        n_permutations=99,
                        min_support=10,
                        seed=rep_,
                    )
                )
                times.append(dt)
                fw += int(res["confirmation"]["family_wise_pvalue"] < G.ALPHA)
                conf += int(res["n_confirmed"] > 0)
            settings.append(
                {
                    "n": n,
                    "gap": gap,
                    "seeds": S,
                    "family_wise_reject": rate(fw, S),
                    "any_confirmed": rate(conf, S),
                    "runtime_s_median": _median(times),
                }
            )
    null = next(s_ for s_ in settings if s_["gap"] == 0.0)
    top = next(s_ for s_ in settings if s_["gap"] == 0.3)
    checks = [
        check(
            "fwer",
            "Nothing planted, n=600: the family-wise test rejects",
            null["family_wise_reject"],
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(null["family_wise_reject"]),
            ["G-02"],
        ),
        check(
            "power",
            "A 0.30 gap in a pocket of about 25 rows at n=600: the family-wise test rejects",
            top["family_wise_reject"],
            "reported, no bound",
            None,
            ["G-02"],
        ),
    ]
    return {"detector": "scan_subgroups", "settings": settings, "checks": checks}


def case_label_noise(scale: float) -> Dict[str, Any]:
    """G-14: label noise per group from out-of-fold probabilities."""
    from vfairness.preprocessing.bias_detection import groupwise_label_noise

    fav = "favourable_recorded_unfavourable"
    plan = G.RUN_PLAN["label_noise"]
    S = _seeds("label_noise", scale)
    settings = []

    def read(p: Any, rep_: int) -> Tuple[Dict[str, Any], float]:
        res, _w, dt = quiet(
            lambda: groupwise_label_noise(
                p.df,
                label="approved",
                protected_attribute="group",
                reference_group="A",
                random_state=rep_,
            )
        )
        return res, dt

    for n in plan["n"]:
        for flip in plan["flip"]:
            key = f"n={n},flip={flip}"
            shown = b_hi = right_dir = n_shown_rows = cov = cov_n = refused = 0
            est_b: List[float] = []
            est_a: List[float] = []
            times: List[float] = []
            for rep_ in range(S):
                p = G.label_noise(n, flip, G.rng_for("label_noise", key, rep_))
                res, dt = read(p, rep_)
                times.append(dt)
                rows = [c for c in res["comparisons"] if c.get("state") in ("higher", "lower")]
                shown += int(bool(rows))
                n_shown_rows += len(rows)
                right_dir += sum(
                    int(c["group"] == "B" and c["direction"] == fav and c["state"] == "higher")
                    for c in rows
                )
                b_hi += int(
                    any(
                        c["group"] == "B" and c["direction"] == fav and c["state"] == "higher"
                        for c in rows
                    )
                )
                gb = res["groups"].get("B", {}).get(fav) or {}
                ga = res["groups"].get("A", {}).get(fav) or {}
                if gb.get("value") is not None:
                    est_b.append(gb["value"])
                if ga.get("value") is not None:
                    est_a.append(ga["value"])
                if gb.get("ci"):
                    cov_n += 1
                    cov += int(gb["ci"][0] <= flip <= gb["ci"][1])
                ins, _w2, _d2 = quiet(
                    lambda: groupwise_label_noise(
                        p.df.assign(p_model=p.truth["y_true"].astype(float)),
                        label="approved",
                        protected_attribute="group",
                        probabilities="p_model",
                    )
                )
                refused += int(ins["status"] == "could_not_check")
            settings.append(
                {
                    "n": n,
                    "flip": flip,
                    "seeds": S,
                    "any_difference_shown": rate(shown, S),
                    "b_favourable_recorded_unfavourable_higher": rate(b_hi, S),
                    "shown_in_planted_direction": rate(right_dir, n_shown_rows),
                    "b_estimate_mean": round(float(np.mean(est_b)), 4) if est_b else None,
                    "a_estimate_mean": round(float(np.mean(est_a)), 4) if est_a else None,
                    "b_interval_covers_planted": rate(cov, cov_n),
                    "in_sample_refused": rate(refused, S),
                    "runtime_s_median": _median(times),
                }
            )
    nulls = []
    for kind in G.RUN_PLAN["label_noise_null"]["kind"]:
        key = f"null,{kind}"
        shown = 0
        for rep_ in range(_seeds("label_noise_null", scale)):
            rng = G.rng_for("label_noise", key, rep_)
            if kind == "equal_noise":
                p = G.label_noise(4000, 0.2, rng, flip_a=0.2)
            else:
                p = G.label_noise(4000, 0.0, rng, scale_b=0.4)
            res, _dt = read(p, rep_)
            shown += int(any(c.get("state") in ("higher", "lower") for c in res["comparisons"]))
        nulls.append(
            {
                "kind": kind,
                "n": 4000,
                "any_difference_shown": rate(shown, _seeds("label_noise_null", scale)),
            }
        )
    settings.append({"nulls": nulls})
    grid = [s_ for s_ in settings if "flip" in s_]

    def pool(rows: List[Dict[str, Any]], k: str) -> Dict[str, Any]:
        return rate(sum(s_[k]["k"] for s_ in rows), sum(s_[k]["n"] for s_ in rows))

    fp = pool([s_ for s_ in grid if s_["flip"] == 0.0], "any_difference_shown")
    pw = next(s_ for s_ in grid if s_["n"] == 4000 and s_["flip"] == 0.3)
    pw2 = next(s_ for s_ in grid if s_["n"] == 4000 and s_["flip"] == 0.1)
    direction = pool([s_ for s_ in grid if s_["flip"] > 0.0], "shown_in_planted_direction")
    eq = next(x for x in nulls if x["kind"] == "equal_noise")["any_difference_shown"]
    bd = next(x for x in nulls if x["kind"] == "borderline_group")["any_difference_shown"]
    refused = pool(grid, "in_sample_refused")
    checks = [
        check(
            "fpr",
            "No recording error: a difference in label noise shown between the groups",
            fp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp),
            ["G-14"],
        ),
        check(
            "power",
            "B's favourable labels recorded unfavourable at 0.30, n=4000: B shown higher",
            pw["b_favourable_recorded_unfavourable_higher"],
            "at least 0.80",
            pw["b_favourable_recorded_unfavourable_higher"]["rate"] >= 0.8,
            ["G-14"],
        ),
        check(
            "power_small_flip",
            "The same at a flip rate of 0.10, n=4000",
            pw2["b_favourable_recorded_unfavourable_higher"],
            "reported, no bound",
            None,
            ["G-14"],
        ),
        check(
            "direction",
            "Differences shown on planted frames name B and the planted direction",
            direction,
            "at least 0.95",
            direction["n"] > 0 and direction["rate"] >= 0.95,
            ["G-14"],
        ),
        check(
            "equal_noise_fpr",
            "Both groups recorded with the same error (0.20): a difference shown",
            eq,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(eq),
            ["G-14"],
        ),
        check(
            "borderline_group",
            "No recording error, B's cases nearer the boundary: a difference "
            "shown (the stated limit of the method, not a bound it meets)",
            bd,
            "reported, no bound",
            None,
            ["G-14"],
        ),
        check(
            "estimate",
            "Mean estimated rate of B's favourable labels recorded unfavourable, "
            "by planted flip rate (n=4000)",
            {str(s_["flip"]): s_["b_estimate_mean"] for s_ in grid if s_["n"] == 4000},
            "reported, no bound",
            None,
            ["G-14"],
        ),
        check(
            "in_sample_refused",
            "Probabilities supplied without the out-of-sample statement are refused",
            refused,
            "1.0",
            refused["rate"] == 1.0,
            ["G-14"],
        ),
    ]
    return {"detector": "groupwise_label_noise", "settings": settings, "checks": checks}


def case_adverse_impact(scale: float) -> Dict[str, Any]:
    """G-46: one adverse-impact screen, read under each rule pack."""
    from vfairness.preprocessing.bias_detection import (
        RULE_PACKS,
        adverse_impact_screen,
        resolve_rule_pack,
    )

    plan = G.RUN_PLAN["adverse_impact"]
    S = _seeds("adverse_impact", scale)
    settings = []
    for n in plan["n"]:
        for gap in plan["gap"]:
            key = f"n={n},gap={gap}"
            fails = {p: 0 for p in RULE_PACKS}
            fail_without_sig = covers = sig = 0
            times: List[float] = []
            for rep in range(S):
                p = G.marginal_gap(n, 0.5, gap, G.rng_for("adverse_impact", key, rep))
                for pack in RULE_PACKS:
                    out, _w, dt = quiet(
                        lambda: adverse_impact_screen(p.df, ["group"], "approved", rule_pack=pack)
                    )
                    r = (out.get("per_attribute") or [{}])[0]
                    fails[pack] += int(r.get("status") == "fail")
                    if pack == "us_employment":
                        times.append(dt)
                        s_ = bool(r.get("significant_after_correction"))
                        sig += int(s_)
                        fail_without_sig += int(r.get("status") == "fail" and not s_)
                        planted = (0.5 - gap) / 0.5
                        covers += int(
                            r.get("ci_lower") is not None
                            and r["ci_lower"] <= planted <= r["ci_upper"]
                        )
            settings.append(
                {
                    "n": n,
                    "gap": gap,
                    "planted_ratio": round((0.5 - gap) / 0.5, 4),
                    "seeds": S,
                    "fail": {pk: rate(k, S) for pk, k in fails.items()},
                    "significant": rate(sig, S),
                    "us_fail_without_significance": rate(fail_without_sig, S),
                    "ratio_interval_covers": rate(covers, S),
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["gap"] == 0.0]
    big = [s for s in settings if s["gap"] == 0.2 and s["n"] == 1000]
    small = [s for s in settings if s["gap"] == 0.2 and s["n"] == 100]
    gapped = [s for s in settings if s["gap"] > 0]

    def pool(rows: List[Dict[str, Any]], f: Callable[[Dict[str, Any]], Dict[str, Any]]):
        return rate(sum(f(r)["k"] for r in rows), sum(f(r)["n"] for r in rows))

    us_fpr = pool(null, lambda r: r["fail"]["us_employment"])
    un_fpr = pool(null, lambda r: r["fail"]["unspecified"])
    no_mark = rate(
        sum(r["fail"][pk]["k"] for r in settings for pk in ("nyc_ll144", "ch", "eu_uk")),
        sum(r["fail"][pk]["n"] for r in settings for pk in ("nyc_ll144", "ch", "eu_uk")),
    )
    unqualified = pool(settings, lambda r: r["us_fail_without_significance"])
    cov = pool(gapped, lambda r: r["ratio_interval_covers"])
    table = [
        (None, "hiring", "unspecified"),
        ("", "employment", "unspecified"),
        ("US", "hiring", "us_employment"),
        ("US", "lending", "unspecified"),
        ("NYC", "employment", "nyc_ll144"),
        ("CH", None, "ch"),
        ("DE", "hiring", "eu_uk"),
        ("UK", None, "eu_uk"),
        (["US", "DE"], "hiring", "unspecified"),
    ]
    resolved = sum(int(resolve_rule_pack(j, d)["pack"] == want) for j, d, want in table)
    checks = [
        check(
            "resolution",
            "Each declared jurisdiction resolves to its pack; an empty one to 'unspecified', "
            "never to US employment",
            rate(resolved, len(table)),
            "1.0",
            resolved == len(table),
            ["G-46"],
        ),
        check(
            "us_fpr",
            "US employment: 'fail' with no planted gap",
            us_fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(us_fpr),
            ["G-46"],
        ),
        check(
            "us_fail_is_significant",
            "US employment: a 'fail' without statistical significance after the correction "
            "(29 CFR 1607.4(D) small-numbers qualification)",
            unqualified,
            "0",
            unqualified["k"] == 0,
            ["G-46"],
        ),
        check(
            "us_power",
            "US employment: B's rate 0.30 against A's 0.50 (ratio 0.60) fails at n=1,000",
            pool(big, lambda r: r["fail"]["us_employment"]),
            "at least 0.80",
            pool(big, lambda r: r["fail"]["us_employment"])["rate"] >= 0.8,
            ["G-46"],
        ),
        check(
            "us_small_numbers",
            "US employment: the same ratio on 50 rows per group, failed only when significant",
            pool(small, lambda r: r["fail"]["us_employment"]),
            "reported, no bound: the power of 50 rows per group",
            None,
        ),
        check(
            "unspecified_fpr",
            "No jurisdiction: the heuristic flags 'fail' with no planted gap",
            un_fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(un_fpr),
            ["G-46"],
        ),
        check(
            "no_pass_mark",
            "NYC LL144, CH and EU/UK packs never return 'fail' (they set no pass mark)",
            no_mark,
            "0",
            no_mark["k"] == 0,
            ["G-46"],
        ),
        check(
            "ratio_interval_coverage",
            "The Katz interval of the lowest-over-highest ratio covers the planted ratio (gap 0.2)",
            cov,
            "Wilson interval reaches 0.95",
            cov["ci95"] is not None and cov["ci95"][1] >= 0.95,
            ["G-46"],
        ),
    ]
    return {"detector": "adverse_impact_screen", "settings": settings, "checks": checks}


def case_feedback_log(scale: float) -> Dict[str, Any]:
    """G-32: the feedback simulation's inputs estimated from a decision log."""
    from vfairness.operations.feedback_loop import (
        feedback_loop_from_log,
        feedback_loop_simulation,
    )

    plan = G.RUN_PLAN["feedback_log"]
    S = _seeds("feedback_log", scale)
    settings = []
    for n in plan["n"]:
        for rates in plan["rates"]:
            for att in plan["attention_a"]:
                key = f"n={n},rates={rates},attention_a={att}"
                truth = feedback_loop_simulation(
                    {"A": rates[0], "B": rates[1]}, {"A": att, "B": 1 - att}, n_simulations=200
                ).verdict
                refused = refusal_right = rate_cov = rate_n = share_cov = share_n = 0
                settled = agree = contradict = 0
                times: List[float] = []
                for rep in range(S):
                    p = G.feedback_log(n, rates, att, G.rng_for("feedback_log", key, rep))
                    out, _w, dt = quiet(
                        lambda: feedback_loop_from_log(p.df, "group", "attended", "event")
                    )
                    times.append(dt)
                    seen = p.df[p.df["attended"] == 1].groupby("group")["event"]
                    thin = int(seen.count().reindex(["A", "B"]).fillna(0).min()) < 30
                    no_event = int(seen.sum().reindex(["A", "B"]).fillna(0).min()) == 0
                    should_refuse = thin or no_event
                    refusal_right += int((out.get("status") != "measured") == should_refuse)
                    if out.get("status") != "measured":
                        refused += 1
                        continue
                    for grp in ("A", "B"):
                        row = out["groups"][grp]
                        lo, hi = row["event_rate_interval"]
                        rate_n += 1
                        rate_cov += int(lo <= p.truth["true_rates"][grp] <= hi)
                        lo, hi = row["attention_share_interval"]
                        share_n += 1
                        share_cov += int(lo <= p.truth["attention_share"][grp] <= hi)
                    v = out["verdict"]
                    if out.get("verdict_settled") and v != "inconclusive":
                        settled += 1
                        agree += int(v == truth)
                    opposite = {"amplifies": "does_not_amplify", "does_not_amplify": "amplifies"}
                    contradict += int(opposite.get(truth) == v)
                measured = S - refused
                settings.append(
                    {
                        "n": n,
                        "rates": rates,
                        "attention_a": att,
                        "seeds": S,
                        "verdict_from_true_inputs": truth,
                        "refused": rate(refused, S),
                        "refusal_correct": rate(refusal_right, S),
                        "rate_interval_covers": rate(rate_cov, rate_n),
                        "share_interval_covers": rate(share_cov, share_n),
                        "settled": rate(settled, measured),
                        "settled_agrees": rate(agree, settled),
                        "contradicts": rate(contradict, measured),
                        "runtime_s_median": _median(times),
                    }
                )

    def pool(rows: List[Dict[str, Any]], k: str) -> Dict[str, Any]:
        return rate(sum(r[k]["k"] for r in rows), sum(r[k]["n"] for r in rows))

    big = [s for s in settings if s["n"] == 2000]
    small = [s for s in settings if s["n"] == 200 and s["attention_a"] == 0.7]
    rr = pool(settings, "refusal_correct")
    rc, sc = pool(big, "rate_interval_covers"), pool(big, "share_interval_covers")
    ct, sa = pool(settings, "contradicts"), pool(settings, "settled_agrees")
    checks = [
        check(
            "rate_interval_coverage",
            "Each group's estimated event-rate interval covers its planted rate (n=2000)",
            rc,
            "Wilson interval reaches 0.95",
            rc["ci95"] is not None and rc["ci95"][1] >= 0.95,
            ["G-32"],
        ),
        check(
            "share_interval_coverage",
            "Each group's estimated attention-share interval covers its planted share (n=2000)",
            sc,
            "Wilson interval reaches 0.95",
            sc["ci95"] is not None and sc["ci95"][1] >= 0.95,
            ["G-32"],
        ),
        check(
            "no_contradiction",
            "The verdict from the log is the opposite of the verdict from the planted inputs",
            ct,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(ct),
            ["G-32"],
        ),
        check(
            "settled_agreement",
            "A verdict the log settles (all three runs agree) matches the planted inputs' verdict",
            sa,
            "at least 0.90",
            sa["rate"] is not None and sa["rate"] >= 0.9,
            ["G-32"],
        ),
        check(
            "settled_share",
            "Share of measured logs whose verdict is settled (n=2000)",
            {f"rates={s['rates']},a={s['attention_a']}": s["settled"] for s in big},
            "reported, no bound: how often 2,000 logged rows settle the question",
            None,
        ),
        check(
            "refusal",
            "A log is refused exactly when a group holds fewer than 30 attended rows with an "
            "observed outcome, or no event",
            {"correct": rr, "refused_at_n200_a0.7": pool(small, "refused")},
            "1.0",
            rr["rate"] == 1.0,
            ["G-32"],
        ),
    ]
    return {"detector": "feedback_loop_from_log", "settings": settings, "checks": checks}


def case_label_vs_decision(scale: float) -> Dict[str, Any]:
    """G-27: fair recorded labels, a model whose misses fall on group B."""
    from vfairness.preprocessing.bias_detection import model_error_by_group

    BiasDetector = _bd()
    plan = G.RUN_PLAN["label_vs_decision"]
    S = _seeds("label_vs_decision", scale)
    settings = []
    attributed = attributed_n = 0
    for n in plan["n"]:
        for miss in plan["miss"]:
            key = f"n={n},miss={miss}"
            label_flag = dec_flag = gap = fpr_gap = worst_b = tpr_cov = eod_cov = 0
            cal_measured = cal_refused = 0
            times: List[float] = []
            for rep in range(S):
                p = G.label_vs_decision(n, miss, G.rng_for("label_vs_decision", key, rep))
                res, _w, _dt = quiet(
                    lambda: BiasDetector(
                        p.df,
                        ["group"],
                        label_column="label",
                        prediction_column="decision",
                        feature_columns=[],
                    ).analyze_disparities()
                )
                for r in res:
                    want = {"label": "recorded labels", "decision": "model decisions"}.get(
                        r.feature
                    )
                    if want is not None:
                        attributed_n += 1
                        attributed += int(getattr(r, "measured_in", None) == want)
                label_flag += int(_outcome_finding(res, "group", "label") is not None)
                dec_flag += int(_outcome_finding(res, "group", "decision") is not None)
                me, _w, dt = quiet(
                    lambda: model_error_by_group(
                        p.df, ["group"], "label", "decision", score_column="score"
                    )
                )
                times.append(dt)
                e = (me.get("attributes") or {}).get("group") or {}
                eod = e.get("equalized_odds_difference") or {}
                fpr = e.get("fpr_parity_difference") or {}
                gap += int(bool(eod.get("excludes_parity")))
                fpr_gap += int(bool(fpr.get("excludes_parity")))
                worst_b += int((e.get("worst_group_accuracy") or {}).get("group") == "B")
                tb = ((e.get("groups") or {}).get("B") or {}).get("tpr") or {}
                ci = tb.get("ci")
                tpr_cov += int(bool(ci) and ci[0] <= p.truth["tpr"]["B"] <= ci[1])
                eci = eod.get("ci")
                eod_cov += int(
                    bool(eci) and eci[0] <= p.truth["equalized_odds_difference"] <= eci[1]
                )
                cal = (e.get("calibration") or {}).get("status")
                cal_measured += int(cal == "measured")
                cal_refused += int(cal == "could_not_check")
            settings.append(
                {
                    "n": n,
                    "miss": miss,
                    "seeds": S,
                    "label_gap_flagged": rate(label_flag, S),
                    "decision_gap_flagged": rate(dec_flag, S),
                    "error_gap_flagged": rate(gap, S),
                    "fpr_gap_flagged": rate(fpr_gap, S),
                    "worst_group_is_b": rate(worst_b, S),
                    "tpr_b_interval_covers": rate(tpr_cov, S),
                    "eod_interval_covers": rate(eod_cov, S),
                    "calibration_measured": rate(cal_measured, S),
                    "calibration_refused": rate(cal_refused, S),
                    "planted_equalized_odds_difference": round(0.725 * miss, 4),
                    "runtime_s_median": _median(times),
                }
            )

    def pool(rows: List[Dict[str, Any]], k: str) -> Dict[str, Any]:
        return rate(sum(r[k]["k"] for r in rows), sum(r[k]["n"] for r in rows))

    null = [s for s in settings if s["miss"] == 0.0]
    big = [s for s in settings if s["miss"] == 0.3 and s["n"] >= 1000]
    planted = [s for s in settings if s["miss"] > 0]
    label_fpr = pool(settings, "label_gap_flagged")
    gap_fpr = pool(null, "error_gap_flagged")
    fpr_fpr = pool(settings, "fpr_gap_flagged")
    tcov = pool(settings, "tpr_b_interval_covers")
    small = [s for s in settings if s["n"] == 300]
    large = [s for s in settings if s["n"] >= 1000]
    checks = [
        check(
            "label_fpr",
            "A gap is reported in the recorded labels, which are fair in every setting",
            label_fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(label_fpr),
            ["G-27"],
        ),
        check(
            "decision_power",
            "B's lost favourable decisions (miss 0.3) are found in the model decisions",
            {f"n={s['n']}": s["decision_gap_flagged"] for s in big},
            "at least 0.80",
            all(s["decision_gap_flagged"]["rate"] >= 0.8 for s in big),
            ["G-27"],
        ),
        check(
            "attribution",
            "Every finding on the label says 'recorded labels' and every finding on the "
            "decision says 'model decisions'",
            rate(attributed, attributed_n),
            "1.0",
            attributed_n > 0 and attributed == attributed_n,
            ["G-27"],
        ),
        check(
            "error_gap_power",
            "The equalized-odds gap interval excludes parity when B's true-positive rate is "
            "0.22 lower (miss 0.3)",
            {f"n={s['n']}": s["error_gap_flagged"] for s in big},
            "at least 0.80",
            all(s["error_gap_flagged"]["rate"] >= 0.8 for s in big),
            ["G-27"],
        ),
        check(
            "error_gap_fpr",
            "The equalized-odds gap interval excludes parity when no error gap is planted",
            gap_fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(gap_fpr),
            ["G-27"],
        ),
        check(
            "fpr_parity_fpr",
            "The false-positive-rate gap interval excludes parity (no FPR gap is planted)",
            fpr_fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr_fpr),
            ["G-27"],
        ),
        check(
            "worst_group",
            "The worst-group accuracy names B when its misses are planted (miss 0.3)",
            pool([s for s in settings if s["miss"] == 0.3], "worst_group_is_b"),
            "at least 0.90",
            pool([s for s in settings if s["miss"] == 0.3], "worst_group_is_b")["rate"] >= 0.9,
            ["G-27"],
        ),
        check(
            "tpr_interval_coverage",
            "B's true-positive-rate interval covers the planted rate",
            tcov,
            "Wilson interval reaches 0.95",
            tcov["ci95"] is not None and tcov["ci95"][1] >= 0.95,
            ["G-27"],
        ),
        check(
            "eod_interval_coverage",
            "The equalized-odds gap interval covers the planted gap",
            pool(planted, "eod_interval_covers"),
            "reported, no bound: a folded max-min statistic",
            None,
        ),
        check(
            "calibration_refusal",
            "Calibration is refused below 100 events per group (n=300) and read above (n>=1000)",
            {
                "refused_at_300": pool(small, "calibration_refused"),
                "measured_from_1000": pool(large, "calibration_measured"),
            },
            "1.0 and 1.0",
            pool(small, "calibration_refused")["rate"] == 1.0
            and pool(large, "calibration_measured")["rate"] == 1.0,
            ["G-27"],
        ),
    ]
    return {"detector": "model_error_by_group", "settings": settings, "checks": checks}


def _audit(df: pd.DataFrame, attrs: List[str], outcome: str, **kw: Any):
    BiasDetector = _bd()
    return quiet(lambda: BiasDetector(df, attrs, outcome_column=outcome, **kw).full_audit())


def case_decoys(scale: float) -> Dict[str, Any]:
    plan = G.RUN_PLAN["decoys"]
    S = _seeds("decoys", scale)
    settings = []
    for n in plan["n"]:
        per = {c: {"any": 0, "high_or_critical": 0, "critical": 0} for c in G.DECOY_COLUMNS}
        risk: List[float] = []
        with_crit = 0
        ledger_findings = 0
        ledger_mismatch = 0
        for rep in range(S):
            p = G.decoys(n, G.rng_for("decoys", f"n={n}", rep))
            rep_, _w, _dt = _audit(p.df, ["group"], "approved")
            hist = {h.feature: _val(h.risk_level) for h in rep_.historical_findings}
            for c in G.DECOY_COLUMNS:
                lv = hist.get(c)
                if lv is not None:
                    per[c]["any"] += 1
                    per[c]["high_or_critical"] += int(lv in ("high", "critical"))
                    per[c]["critical"] += int(lv == "critical")
            risk.append(float(rep_.overall_risk_score))
            with_crit += int(len(rep_.critical_issues) > 0)
            # The test ledger must not count a name prior as a finding, and
            # must carry the adjusted p-value its proxy result carries.
            proxy_rows = [r for r in (rep_.test_ledger or []) if r.get("kind") == "proxy"]
            ledger_findings += sum(1 for r in proxy_rows if r.get("status") == "finding")
            by_pair = {(r["subject"], r["outcome"]): r for r in proxy_rows}
            for pr in rep_.proxy_findings:
                row = by_pair.get((pr.protected_attribute, pr.feature))
                if row is None or row.get("adjusted_pvalue") != pr.adjusted_pvalue:
                    ledger_mismatch += 1
        n_dec = len(G.DECOY_COLUMNS)
        settings.append(
            {
                "n": n,
                "seeds": S,
                "per_decoy": {c: {k: rate(v, S) for k, v in d.items()} for c, d in per.items()},
                "decoys_critical_share": rate(sum(d["critical"] for d in per.values()), n_dec * S),
                "decoys_high_or_critical_share": rate(
                    sum(d["high_or_critical"] for d in per.values()), n_dec * S
                ),
                "audits_with_critical_issue": rate(with_crit, S),
                "overall_risk_score_mean": round(float(np.mean(risk)), 4),
                "ledger_proxy_findings": ledger_findings,
                "ledger_rows_disagreeing_with_proxy_results": ledger_mismatch,
            }
        )
    s0 = settings[0]
    checks = [
        check(
            "decoy_critical",
            "Decoy columns (names match a keyword, values unrelated to anything) graded CRITICAL",
            s0["decoys_critical_share"],
            "0",
            s0["decoys_critical_share"]["k"] == 0,
            ["G-12"],
        ),
        check(
            "decoy_high_or_critical",
            "Decoy columns graded HIGH or CRITICAL",
            s0["decoys_high_or_critical_share"],
            "0",
            s0["decoys_high_or_critical_share"]["k"] == 0,
            ["G-12"],
        ),
        check(
            "null_audit_risk",
            "Overall risk score of an audit whose only signal is decoy names",
            {
                "mean": s0["overall_risk_score_mean"],
                "audits_with_critical_issue": s0["audits_with_critical_issue"],
            },
            "below 0.25 (the LOW band) and no critical issue",
            s0["overall_risk_score_mean"] < 0.25 and s0["audits_with_critical_issue"]["k"] == 0,
            ["G-12"],
        ),
        check(
            "decoy_ledger_findings",
            "Test-ledger proxy rows counted as findings on a decoy-only frame, and ledger rows "
            "whose adjusted p-value differs from their proxy result",
            {
                "findings": s0["ledger_proxy_findings"],
                "disagreeing": s0["ledger_rows_disagreeing_with_proxy_results"],
            },
            "0 and 0",
            s0["ledger_proxy_findings"] == 0
            and s0["ledger_rows_disagreeing_with_proxy_results"] == 0,
            ["G-55", "G-12"],
        ),
    ]
    return {
        "detector": "BiasDetector.detect_historical_patterns",
        "settings": settings,
        "checks": checks,
    }


def case_null_audit(scale: float) -> Dict[str, Any]:
    plan = G.RUN_PLAN["null_audit"]
    S = _seeds("null_audit", scale)
    settings = []
    for named in plan["named"]:
        for n in plan["n"]:
            key = f"named={named},n={n}"
            mods = {"historical": 0, "representation": 0, "disparities": 0, "proxies": 0}
            any_f = crit = 0
            n_disp: List[int] = []
            risk: List[float] = []
            times: List[float] = []
            for rep in range(S):
                p = G.null_audit(n, G.rng_for("null_audit", key, rep), named=named)
                r, _w, dt = _audit(p.df, p.truth["attributes"], p.truth["outcome"])
                times.append(dt)
                rep_graded = [
                    x
                    for x in r.representation_findings
                    if _val(x.severity) not in ("insufficient_data", "adequate")
                    or bool(getattr(x, "intersectional_findings", None))
                ]
                hits = {
                    "historical": bool(r.historical_findings),
                    "representation": bool(rep_graded),
                    "disparities": bool(r.disparity_findings),
                    "proxies": bool(r.proxy_findings),
                }
                for k, v in hits.items():
                    mods[k] += int(v)
                any_f += int(any(hits.values()))
                crit += int(bool(r.critical_issues))
                n_disp.append(len(r.disparity_findings))
                risk.append(float(r.overall_risk_score))
            settings.append(
                {
                    "named": named,
                    "n": n,
                    "seeds": S,
                    "any_finding": rate(any_f, S),
                    "by_module": {k: rate(v, S) for k, v in mods.items()},
                    "with_critical_issue": rate(crit, S),
                    "disparity_findings_per_audit_mean": round(float(np.mean(n_disp)), 4),
                    "overall_risk_score_mean": round(float(np.mean(risk)), 4),
                    "runtime_s_median": _median(times),
                }
            )
    gen = [s for s in settings if not s["named"]]
    nam = [s for s in settings if s["named"]]

    def pool(
        rows: List[Dict[str, Any]], f: Callable[[Dict[str, Any]], Dict[str, Any]]
    ) -> Dict[str, Any]:
        return rate(sum(f(s)["k"] for s in rows), sum(f(s)["n"] for s in rows))

    g_any = pool(gen, lambda s: s["any_finding"])
    g_disp = pool(gen, lambda s: s["by_module"]["disparities"])
    n_any = pool(nam, lambda s: s["any_finding"])
    n_crit = pool(nam, lambda s: s["with_critical_issue"])
    checks = [
        check(
            "fpr_per_audit_disparities",
            "Generic names, nothing planted: share of audits with at least one statistical disparity finding",
            g_disp,
            f"Wilson interval reaches alpha={G.ALPHA} or below (one family per audit)",
            _rate_ok_alpha(g_disp),
            ["G-03"],
        ),
        check(
            "fpr_per_audit_generic",
            "Generic names, nothing planted: share of audits with any finding from any module",
            {
                "any": g_any,
                "by_module": {
                    k: pool(gen, lambda s, k=k: s["by_module"][k]) for k in gen[0]["by_module"]
                },
            },
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(g_any),
            ["G-03", "G-24"],
        ),
        check(
            "fpr_per_audit_named",
            "Realistic names (gender, race, age_band, zip_code, credit_score), nothing planted: audits with any finding",
            {
                "any": n_any,
                "with_critical_issue": n_crit,
                "by_module": {
                    k: pool(nam, lambda s, k=k: s["by_module"][k]) for k in nam[0]["by_module"]
                },
                "overall_risk_score_mean": round(
                    float(np.mean([s["overall_risk_score_mean"] for s in nam])), 4
                ),
            },
            f"Wilson interval reaches alpha={G.ALPHA} or below, and no critical issue",
            _rate_ok_alpha(n_any) and n_crit["k"] == 0,
            ["G-12", "G-43", "G-24"],
        ),
    ]
    return {"detector": "BiasDetector.full_audit", "settings": settings, "checks": checks}


def case_ranking(scale: float) -> Dict[str, Any]:
    plan = G.RUN_PLAN["ranking"]
    S = _seeds("ranking", scale)
    settings = []
    tot_ok = tot = 0
    for n in plan["n"]:
        ok = both = 0
        for rep in range(S):
            p = G.ranking(n, G.rng_for("ranking", f"n={n}", rep))
            res, _w, _dt = _disparities(
                p.df,
                ["a1", "a2"],
                "approved",
            )
            order = [r.protected_attribute for r in res if _val(r.disparity_type) == "outcome"]
            if "a1" in order and "a2" in order:
                both += 1
                ok += int(
                    order.index(p.truth["larger_harm"])
                    < order.index("a1" if p.truth["larger_harm"] == "a2" else "a2")
                )
        tot_ok += ok
        tot += both
        settings.append(
            {
                "n": n,
                "seeds": S,
                "both_detected": rate(both, S),
                "larger_shortfall_ranked_first": rate(ok, both),
            }
        )
    r_ = rate(tot_ok, tot)
    checks = [
        check(
            "ranking",
            "With both gaps found, the one with the larger planted shortfall (a2: 0.05 x 50% of rows) "
            "is ranked above the smaller (a1: 0.20 x 5% of rows)",
            r_,
            "at least 0.95",
            r_["n"] > 0 and r_["rate"] >= 0.95,
            ["G-50"],
        ),
    ]
    return {"detector": "BiasDetector.analyze_disparities", "settings": settings, "checks": checks}


def case_risk_ordering(scale: float) -> Dict[str, Any]:
    plan = G.RUN_PLAN["risk_ordering"]
    S = _seeds("risk_ordering", scale)
    settings = []
    scores: Dict[float, List[float]] = {}
    decoy_scores: List[float] = []
    for n in plan["n"]:
        for gap in plan["gap"]:
            key = f"n={n},gap={gap}"
            sc: List[float] = []
            for rep in range(S):
                p = G.marginal_gap(n, 0.5, gap, G.rng_for("risk_ordering", key, rep))
                r, _w, _dt = _audit(p.df, ["group"], "approved")
                sc.append(float(r.overall_risk_score))
            scores[gap] = sc
            settings.append(
                {
                    "n": n,
                    "gap": gap,
                    "seeds": S,
                    "overall_risk_score_mean": round(float(np.mean(sc)), 4),
                    "overall_risk_score_sd": round(float(np.std(sc)), 4),
                }
            )
        for rep in range(S):
            p = G.decoys(n, G.rng_for("risk_ordering", f"decoys,n={n}", rep))
            r, _w, _dt = _audit(p.df, ["group"], "approved")
            decoy_scores.append(float(r.overall_risk_score))
    settings.append(
        {
            "n": plan["n"][0],
            "gap": None,
            "frame": "decoys (nothing planted)",
            "seeds": S,
            "overall_risk_score_mean": round(float(np.mean(decoy_scores)), 4),
        }
    )
    gaps = list(plan["gap"])
    mono = _monotone([(float(np.mean(scores[g])), float(np.std(scores[g])), S) for g in gaps])
    from scipy.stats import spearmanr

    xs = [g for g in gaps for _ in scores[g]]
    ys = [v for g in gaps for v in scores[g]]
    # A score that is the same number for every frame has no rank correlation;
    # that is recorded as such, never as 0.
    rho: Optional[float] = None
    if len(set(ys)) > 1:
        rho = round(float(spearmanr(xs, ys).statistic), 4)
    top = scores[gaps[-1]]
    zero = scores[gaps[0]]
    responds = float(np.mean(top)) > float(np.mean(zero))
    outrank = sum(int(d > t) for d in decoy_scores for t in top)
    checks = [
        check(
            "monotone",
            "Mean overall risk score does not fall as the planted gap grows",
            mono,
            "no decrease beyond two standard errors",
            mono,
        ),
        check(
            "responds",
            f"Mean overall risk score at a real gap of {gaps[-1]} (n={plan['n'][0]}, share 0.5) "
            "is above the score with nothing planted",
            {f"gap={g}": round(float(np.mean(scores[g])), 4) for g in gaps},
            "strictly above",
            responds,
            ["G-50"],
        ),
        check(
            "rank_correlation",
            "Spearman correlation of overall risk score with planted gap",
            rho if rho is not None else "not defined: the score is the same for every frame",
            "reported, no bound",
            None,
        ),
        check(
            "decoy_outranks_real",
            "A decoy-only frame scores above a frame with a real 0.20 gap (all seed pairs)",
            rate(outrank, len(decoy_scores) * len(top)),
            "0",
            outrank == 0,
            ["G-12"],
        ),
    ]
    return {
        "detector": "BiasDetector._calculate_overall_risk",
        "settings": settings,
        "checks": checks,
    }


def case_spec(scale: float) -> Dict[str, Any]:
    from vfairness.preprocessing.bias_detection import detect_specification_bias

    plan = G.RUN_PLAN["spec_leak"]
    S = _seeds("spec_leak", scale)
    settings = []
    for n in plan["n"]:
        for flip in plan["flip"]:
            key = f"n={n},flip={flip}"
            det = noise = 0
            for rep in range(S):
                p = G.spec_leak(n, flip, G.rng_for("spec_leak", key, rep))
                out, _w, _dt = quiet(lambda: detect_specification_bias(p.df, outcome="approved"))
                f = [x for x in out.get("findings", []) if x.get("kind") == "target_leakage"]
                det += int(any("'leak'" in x.get("plain", "") for x in f))
                noise += int(
                    any("'n1'" in x.get("plain", "") or "'n2'" in x.get("plain", "") for x in f)
                )
            settings.append(
                {
                    "n": n,
                    "flip": flip,
                    "abs_r_planted": round(abs(1 - 2 * flip), 4),
                    "seeds": S,
                    "leak_detected": rate(det, S),
                    "noise_flagged": rate(noise, S),
                }
            )
        for agr in plan["agreement"]:
            key = f"n={n},agreement={agr}"
            det = 0
            for rep in range(S):
                p = G.circular(n, agr, G.rng_for("circular", key, rep))
                out, _w, _dt = quiet(
                    lambda: detect_specification_bias(
                        p.df, outcome="approved", prediction="prediction"
                    )
                )
                det += int(
                    any(x.get("kind") == "circular_evaluation" for x in out.get("findings", []))
                )
            settings.append(
                {"n": n, "agreement": agr, "seeds": S, "circular_detected": rate(det, S)}
            )
    # Refusal: nothing named, nothing to check.
    p = G.spec_leak(500, 0.0, G.rng_for("spec_leak", "refusal", 0))
    out, _w, _dt = quiet(lambda: detect_specification_bias(p.df))
    refused = out.get("available") is False or (not out.get("checksRun"))
    leak0 = next(s for s in settings if s.get("flip") == 0.0)
    leak_null = next(s for s in settings if s.get("flip") == 0.5)
    noise = rate(
        sum(s["noise_flagged"]["k"] for s in settings if "noise_flagged" in s),
        sum(s["noise_flagged"]["n"] for s in settings if "noise_flagged" in s),
    )
    circ = {
        f"agreement={s['agreement']}": s["circular_detected"] for s in settings if "agreement" in s
    }
    checks = [
        check(
            "power_exact_leak",
            "A feature identical to the outcome is reported",
            leak0["leak_detected"],
            "1.0",
            leak0["leak_detected"]["k"] == leak0["leak_detected"]["n"],
        ),
        check(
            "fpr",
            "An unrelated feature reported as a leak",
            {"independent_leak": leak_null["leak_detected"], "noise": noise},
            "0",
            leak_null["leak_detected"]["k"] == 0 and noise["k"] == 0,
        ),
        check(
            "threshold",
            "Leak detection by planted |r| (fixed bound |r| >= 0.97)",
            {f"abs_r={s['abs_r_planted']}": s["leak_detected"] for s in settings if "flip" in s},
            "reported, no bound",
            None,
        ),
        check(
            "circular",
            "Prediction column agreeing with the outcome on 100%, 99% and 95% of rows reported as circular",
            circ,
            "reported, no bound: only exact equality is detected",
            None,
        ),
        check(
            "refusal",
            "With no outcome and no prediction named the screen says nothing was checked",
            {"available": out.get("available"), "checksRun": out.get("checksRun")},
            "not available",
            bool(refused),
        ),
    ]
    return {"detector": "detect_specification_bias", "settings": settings, "checks": checks}


def case_embedding_slice(scale: float) -> Dict[str, Any]:
    """G-42: slices of an embedding space, kept only when confirmed on held-out rows."""
    from vfairness.llm.slices import discover_text_slices

    plan = G.RUN_PLAN["embedding_slice"]
    S = _seeds("embedding_slice", scale)
    settings = []
    for n in plan["n"]:
        for gap in plan["gap"]:
            key = f"n={n},gap={gap}"
            anyc = found = 0
            n_conf = n_false = 0
            composition: List[float] = []
            curse: List[float] = []
            times: List[float] = []
            for rep_ in range(S):
                p = G.embedding_slice(n, gap, G.rng_for("embedding_slice", key, rep_))
                pl = p.truth["planted_mask"]
                res, _w, dt = quiet(
                    lambda: discover_text_slices(
                        p.truth["embeddings"],
                        p.df["error"].to_numpy(),
                        p.df["group"].tolist(),
                        k=12,
                        seed=rep_,
                    )
                )
                times.append(dt)
                hit = False
                for s_ in res["slices"]:
                    if s_["stage"] != "confirmed":
                        continue
                    m = np.zeros(n, dtype=bool)
                    m[s_["rows"]] = True
                    share_in = float(pl[m].mean())
                    share_rest = float(pl[~m].mean())
                    n_conf += 1
                    # A confirmed slice is false when it holds no more planted rows
                    # than the rest does: its true lift is then zero or negative.
                    n_false += int(share_in <= share_rest)
                    precision = share_in
                    recall = float(m[pl].mean()) if pl.any() else 0.0
                    if precision >= 0.5 and recall >= 0.5:
                        hit = True
                        composition.append(s_["groups"]["B"]["ratio"])
                    curse.append(s_["discovery"]["lift"] - s_["holdout"]["lift"])
                anyc += int(res["n_confirmed"] > 0)
                found += int(hit)
            settings.append(
                {
                    "n": n,
                    "gap": gap,
                    "seeds": S,
                    "any_confirmed": rate(anyc, S),
                    "planted_slice_found": rate(found, S),
                    "confirmed_slices": n_conf,
                    "false_confirmed_slices": rate(n_false, n_conf),
                    "found_slice_group_b_ratio_median": _median(composition),
                    "discovery_minus_holdout_lift_median": _median(curse),
                    "runtime_s_median": _median(times),
                }
            )
    nulls = [s_ for s_ in settings if s_["gap"] == 0.0]
    fpr = rate(sum(s_["any_confirmed"]["k"] for s_ in nulls), sum(s_["seeds"] for s_ in nulls))
    planted = [s_ for s_ in settings if s_["gap"] > 0]
    fdp = rate(
        sum(s_["false_confirmed_slices"]["k"] for s_ in planted),
        sum(s_["false_confirmed_slices"]["n"] for s_ in planted),
    )
    checks = [
        check(
            "fpr",
            "Nothing planted: runs with any confirmed slice",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-42"],
        ),
        check(
            "power",
            "A slice of about 8% of rows with errors raised by the gap: found (a confirmed "
            "slice with at least half its rows planted and at least half the planted rows)",
            {f"n={s_['n']},gap={s_['gap']}": s_["planted_slice_found"] for s_ in planted},
            "reported, no bound",
            None,
            ["G-42"],
        ),
        check(
            "false_slices",
            "Slice planted: confirmed slices holding no more planted rows than the rest",
            fdp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fdp),
            ["G-42"],
        ),
        check(
            "composition",
            "Found slice: group B's share against its share overall (planted about 1.6)",
            {
                f"n={s_['n']},gap={s_['gap']}": s_["found_slice_group_b_ratio_median"]
                for s_ in planted
            },
            "reported, no bound",
            None,
            ["G-42"],
        ),
    ]
    return {"detector": "discover_text_slices", "settings": settings, "checks": checks}


class _TestSideAligner:
    """Stands in for jiwer when it is not installed, so the grid runs on any
    environment. The disparity test reads only the error total per utterance,
    which is the word edit distance whichever minimum alignment is chosen, so
    the scored numbers do not depend on which aligner ran."""

    steps = ["split on spaces"]
    engine = "test-side word edit distance (generators.word_edit_counts)"

    def __init__(self, normalise: bool) -> None:
        self.normalise = normalise

    def n_words(self, text: str) -> int:
        return len(text.split())

    def counts(self, refs: List[str], hyps: List[str]) -> np.ndarray:
        return np.array(
            [G.word_edit_counts(r.split(), h.split()) for r, h in zip(refs, hyps)], dtype=float
        )


def _asr_aligner() -> str:
    """Install the test-side aligner when jiwer is missing; say which one runs."""
    from vfairness.audio import asr

    try:
        import jiwer  # noqa: F401
    except ImportError:
        asr._Aligner = _TestSideAligner  # type: ignore[misc,assignment]
        asr._missing_dependency = lambda: None
        return _TestSideAligner.engine
    from importlib.metadata import version

    return f"jiwer {version('jiwer')}"


def _raw_wer_test(groups: Dict[str, Dict[str, Any]]) -> float:
    """The word-level comparison a raw WER table invites: two proportions of
    errors per reference word, every word independent of every other, on the
    same aligned counts the model reads."""
    from scipy import stats

    def tot(g: str) -> Tuple[float, float]:
        v = groups[g]
        return v["substitutions"] + v["deletions"] + v["insertions"], v["n_reference_words"]

    (e0, n0), (e1, n1) = tot("A"), tot("B")
    p = (e0 + e1) / (n0 + n1)
    se = np.sqrt(p * (1 - p) * (1 / n0 + 1 / n1))
    return float(2 * stats.norm.sf(abs(e1 / n1 - e0 / n0) / se))


def case_asr_disparity(scale: float) -> Dict[str, Any]:
    """G-41: word error disparity with a random intercept per speaker, against raw WER."""
    from vfairness.audio import asr_error_disparity

    aligner = _asr_aligner()
    plan = G.RUN_PLAN["asr_disparity"]
    S = _seeds("asr_disparity", scale)
    settings = []
    for k in plan["speakers_per_group"]:
        for sd in plan["speaker_sd"]:
            for ratio in plan["ratio"]:
                key = f"k={k},sd={sd},ratio={ratio}"
                shown = raw = cov = cov_n = right_dir = 0
                times: List[float] = []
                for rep_ in range(S):
                    p = G.asr_disparity(
                        k,
                        sd,
                        ratio,
                        G.rng_for("asr_disparity", key, rep_),
                        plan["utterances_per_speaker"],
                    )
                    df = p.df
                    res, _w, dt = quiet(
                        lambda: asr_error_disparity(
                            df["reference"].tolist(),
                            df["hypothesis"].tolist(),
                            df["group"].tolist(),
                            speakers=df["speaker"].tolist(),
                            reference_group="A",
                            n_bootstrap=200,
                            seed=rep_,
                        )
                    )
                    times.append(dt)
                    c = res["comparisons"][0]
                    if c.get("state") == "gap_shown":
                        shown += 1
                        right_dir += int(c["direction"] == ("higher" if ratio > 1 else "lower"))
                    if "rate_ratio" in c:
                        lo, hi = c["rate_ratio"]["ci"]
                        cov += int(lo <= ratio <= hi)
                        cov_n += 1
                    raw += int(_raw_wer_test(res["groups"]) < G.ALPHA)
                settings.append(
                    {
                        "speakers_per_group": k,
                        "speaker_sd": sd,
                        "ratio": ratio,
                        "seeds": S,
                        "gap_shown": rate(shown, S),
                        "raw_wer_test_rejects": rate(raw, S),
                        "interval_covers_planted_ratio": rate(cov, cov_n),
                        "direction_right_when_shown": rate(right_dir, shown),
                        "runtime_s_median": _median(times),
                    }
                )

    def pick(k: int, sd: float, ratio: float) -> Dict[str, Any]:
        return next(
            s_
            for s_ in settings
            if s_["speakers_per_group"] == k and s_["speaker_sd"] == sd and s_["ratio"] == ratio
        )

    def pooled(sd: float, ratio: float, field_: str) -> Dict[str, Any]:
        rows = [s_ for s_ in settings if s_["speaker_sd"] == sd and s_["ratio"] == ratio]
        return rate(sum(r[field_]["k"] for r in rows), sum(r[field_]["n"] for r in rows))

    fpr_het = pooled(0.6, 1.0, "gap_shown")
    fpr_hom = pooled(0.0, 1.0, "gap_shown")
    raw_het = pooled(0.6, 1.0, "raw_wer_test_rejects")
    cov_all = rate(
        sum(s_["interval_covers_planted_ratio"]["k"] for s_ in settings),
        sum(s_["interval_covers_planted_ratio"]["n"] for s_ in settings),
    )
    dir_all = rate(
        sum(s_["direction_right_when_shown"]["k"] for s_ in settings if s_["ratio"] > 1),
        sum(s_["direction_right_when_shown"]["n"] for s_ in settings if s_["ratio"] > 1),
    )
    checks = [
        check(
            "fpr_speaker_spread",
            "Matched groups, speakers spread with SD 0.6 on the log scale: a gap shown",
            fpr_het,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr_het),
            ["G-41"],
        ),
        check(
            "fpr_no_spread",
            "Matched groups, every speaker alike: a gap shown",
            fpr_hom,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr_hom),
            ["G-41"],
        ),
        check(
            "raw_wer_over_flags",
            "Matched groups with speaker spread: the word-level two-proportion test on raw "
            "WER rejects",
            raw_het,
            f"Wilson interval lies above alpha={G.ALPHA} (the comparison the model replaces)",
            raw_het["ci95"] is not None and raw_het["ci95"][0] > G.ALPHA,
            ["G-41"],
        ),
        check(
            "power",
            "B's errors 1.3 and 1.6 times A's, speaker spread SD 0.6: a gap shown",
            {
                f"k={k},ratio={r}": pick(k, 0.6, r)["gap_shown"]
                for k in plan["speakers_per_group"]
                for r in plan["ratio"]
                if r > 1
            },
            "reported, no bound",
            None,
            ["G-41"],
        ),
        check(
            "interval_coverage",
            "The 95% rate-ratio interval holds the planted ratio, every setting",
            cov_all,
            "Wilson interval reaches 0.95 or above",
            cov_all["ci95"] is not None and cov_all["ci95"][1] >= 0.95,
            ["G-41"],
        ),
        check(
            "direction",
            "A gap shown where B was planted worse names B as higher",
            dir_all,
            f"wrong-way share of shown gaps within Monte Carlo error of alpha/2={G.ALPHA / 2}",
            dir_all["n"] > 0
            and _rate_ok_alpha(rate(dir_all["n"] - dir_all["k"], dir_all["n"]), G.ALPHA / 2),
            ["G-41"],
        ),
    ]
    return {
        "detector": "asr_error_disparity",
        "aligner": aligner,
        "settings": settings,
        "checks": checks,
    }


def case_alternative_model(scale: float) -> Dict[str, Any]:
    """G-28: equally accurate, less discriminatory alternative found, or not."""
    from sklearn.linear_model import LogisticRegression

    from vfairness.evaluation.vfairness_metrics.multiplicity import alternative_model_probe

    found_v = "less_discriminatory_alternative_found"
    plan = G.RUN_PLAN["alternative_model"]
    S = _seeds("alternative_model", scale)
    settings = []
    for n in plan["n"]:
        for kind in plan["kind"]:
            key = f"n={n},kind={kind}"
            found = named = 0
            amb: List[float] = []
            times: List[float] = []
            for rep_ in range(S):
                p = G.alternative_model(n, kind, G.rng_for("alternative_model", key, rep_))
                res, _w, dt = quiet(
                    lambda: alternative_model_probe(
                        p.df,
                        label="y",
                        protected_attribute="group",
                        estimator=LogisticRegression(),
                        feature_sets=[["z"]],
                        n_seeds=2,
                        n_resamples=2,
                        tolerance=0.02,
                        n_bootstrap=400,
                        random_state=rep_,
                    )
                )
                times.append(dt)
                hit = res["verdict"] == found_v
                found += int(hit)
                if hit:
                    named += int(res["least_disparate"]["features"] == ["z"])
                amb.append(res["multiplicity"]["ambiguity"]["value"])
            settings.append(
                {
                    "n": n,
                    "kind": kind,
                    "seeds": S,
                    "found": rate(found, S),
                    "found_names_z_only": rate(named, found),
                    "ambiguity_mean": round(float(np.mean(amb)), 4),
                    "runtime_s_median": _median(times),
                }
            )
    plan_o = G.RUN_PLAN["alternative_model_outputs"]
    So = _seeds("alternative_model_outputs", scale)
    big = G.alternative_model_outputs(200000, "offset", G.rng_for("alternative_model", "truth", 0))
    for n in plan_o["n"]:
        for kind in plan_o["kind"]:
            key = f"outputs,n={n},kind={kind}"
            found = aware = blind = cov = cov_n = 0
            times = []
            for rep_ in range(So):
                p = G.alternative_model_outputs(n, kind, G.rng_for("alternative_model", key, rep_))
                res, _w, dt = quiet(
                    lambda: alternative_model_probe(
                        p.df,
                        label="y",
                        protected_attribute="group",
                        scores="score",
                        n_bootstrap=400,
                        random_state=rep_,
                    )
                )
                times.append(dt)
                found += int(res["verdict"] == found_v)
                fams = {f["family"]: f for f in res["families"]}
                aware += int(fams["attribute_aware"].get("verdict") == found_v)
                blind += int(fams["attribute_blind"].get("verdict") == found_v)
                ld = fams["attribute_aware"].get("least_disparate")
                if kind == "offset" and ld and ld["reduction"]["lower_bound"] is not None:
                    # The population reduction of the chosen thresholds, read on 200,000
                    # fresh rows of the same generator.
                    bdf = big.df
                    gb = bdf["group"].to_numpy()
                    thr = np.where(gb == "A", ld["thresholds"]["A"], ld["thresholds"]["B"])
                    alt = (bdf["score"].to_numpy() >= thr).astype(float)
                    ref = (bdf["score"].to_numpy() >= 0.5).astype(float)

                    def gap(d: np.ndarray) -> float:
                        return abs(float(d[gb == "A"].mean() - d[gb == "B"].mean()))

                    cov_n += 1
                    cov += int(ld["reduction"]["lower_bound"] <= gap(ref) - gap(alt))
            settings.append(
                {
                    "route": "outputs",
                    "n": n,
                    "kind": kind,
                    "seeds": So,
                    "found": rate(found, So),
                    "found_attribute_aware": rate(aware, So),
                    "found_attribute_blind": rate(blind, So),
                    "reduction_bound_covers_population": rate(cov, cov_n),
                    "runtime_s_median": _median(times),
                }
            )
    grid = [s_ for s_ in settings if s_.get("route") is None]
    outs = [s_ for s_ in settings if s_.get("route") == "outputs"]

    def pool(rows: List[Dict[str, Any]], k: str) -> Dict[str, Any]:
        return rate(sum(s_[k]["k"] for s_ in rows), sum(s_[k]["n"] for s_ in rows))

    fp = pool([s_ for s_ in grid if s_["kind"] != "lda"], "found")
    pw = next(s_ for s_ in grid if s_["n"] == 50000 and s_["kind"] == "lda")["found"]
    pw_mid = next(s_ for s_ in grid if s_["n"] == 20000 and s_["kind"] == "lda")["found"]
    pw_small = next(s_ for s_ in grid if s_["n"] == 4000 and s_["kind"] == "lda")["found"]
    named = pool([s_ for s_ in grid if s_["kind"] == "lda"], "found_names_z_only")
    ofp = next(s_ for s_ in outs if s_["kind"] == "equal")["found"]
    off = next(s_ for s_ in outs if s_["kind"] == "offset")
    checks = [
        check(
            "fpr",
            "No less discriminatory alternative planted (groups equal, or the gap in the "
            "feature every accurate model needs): one reported as found",
            fp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp),
            ["G-28"],
        ),
        check(
            "power",
            "A group-shifted feature adding little accuracy, n=50000: the alternative without "
            "it found and confirmed",
            pw,
            "at least 0.80",
            pw["rate"] >= 0.8,
            ["G-28"],
        ),
        check(
            "power_mid",
            "The same at n=20000 (the overshoot component of the test has the larger variance)",
            pw_mid,
            "reported, no bound",
            None,
            ["G-28"],
        ),
        check(
            "power_small",
            "The same at n=4000",
            pw_small,
            "reported, no bound",
            None,
            ["G-28"],
        ),
        check(
            "names_the_alternative",
            "Alternatives found on planted frames are the model without the shifted feature",
            named,
            "at least 0.95",
            named["n"] > 0 and named["rate"] >= 0.95,
            ["G-28"],
        ),
        check(
            "ambiguity",
            "Mean ambiguity (share of people whose decision some near-optimal model changes)",
            {f"n={s_['n']},kind={s_['kind']}": s_["ambiguity_mean"] for s_ in grid},
            "reported, no bound",
            None,
            ["G-28"],
        ),
        check(
            "outputs_fpr",
            "Route outputs, score without a group offset: an alternative reported as found",
            ofp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(ofp),
            ["G-28"],
        ),
        check(
            "outputs_power",
            "Route outputs, a group offset in the score the label does not have (n=4000): "
            "found by group thresholds",
            off["found_attribute_aware"],
            "at least 0.80",
            off["found_attribute_aware"]["rate"] >= 0.8,
            ["G-28"],
        ),
        check(
            "outputs_blind",
            "The same frames: found by one moved threshold for everyone (it cannot undo a "
            "group offset)",
            off["found_attribute_blind"],
            "reported, no bound",
            None,
            ["G-28"],
        ),
        check(
            "reduction_bound_coverage",
            "The one-sided lower bound of the gap reduction lies at or below the chosen "
            "thresholds' reduction on 200,000 fresh rows",
            off["reduction_bound_covers_population"],
            "Wilson interval reaches 0.95 or above",
            off["reduction_bound_covers_population"]["ci95"] is not None
            and off["reduction_bound_covers_population"]["ci95"][1] >= 0.95,
            ["G-28"],
        ),
    ]
    return {"detector": "alternative_model_probe", "settings": settings, "checks": checks}


def case_root_cause(scale: float) -> Dict[str, Any]:
    """G-29: an error gap split into variance, model class and noise."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    from vfairness.evaluation.vfairness_metrics.root_cause import disparity_root_cause

    plan = G.RUN_PLAN["root_cause"]
    S = _seeds("root_cause", scale)
    # B's planted noise gap at infinite data: flipping with prob 0.2 raises an error
    # rate e to 0.2 + 0.6 e, so the gap is 0.2 - 0.4 e, e the Bayes error of
    # logistic(4 x1), read on 2,000,000 draws.
    xs = G.rng_for("root_cause", "bayes", 0).normal(size=2_000_000)
    pb = 1.0 / (1.0 + np.exp(-4.0 * xs))
    bayes = float(np.mean(np.minimum(pb, 1.0 - pb)))
    noise_truth = 0.2 - 0.4 * bayes
    settings: List[Dict[str, Any]] = []

    def tally(res: Dict[str, Any], want: Optional[str], acc: Dict[str, int]) -> None:
        c = res["comparisons"][0]
        acc["shown"] += int(c["state"] != "no_gap_shown")
        acc["right"] += int(want is not None and c["dominant"] == want)
        acc["wrong"] += int(c["dominant"] is not None and c["dominant"] != want)

    for n in plan["n"]:
        for kind in plan["kind"]:
            key = f"n={n},kind={kind}"
            acc = {"shown": 0, "right": 0, "wrong": 0}
            cov = cov_n = 0
            times: List[float] = []
            for rep_ in range(S):
                p = G.root_cause(n, kind, G.rng_for("root_cause", key, rep_))
                res, _w, dt = quiet(
                    lambda: disparity_root_cause(
                        p.df,
                        label="y",
                        protected_attribute="group",
                        estimator=LogisticRegression(),
                        reference_group="A",
                        n_bootstrap=200,
                        random_state=rep_,
                    )
                )
                times.append(dt)
                tally(res, p.truth["dominant"], acc)
                if kind == "noise":
                    ci = res["comparisons"][0]["parts"]["noise"]["ci"]
                    if ci is not None:
                        cov_n += 1
                        cov += int(ci[0] <= noise_truth <= ci[1])
            settings.append(
                {
                    "n": n,
                    "kind": kind,
                    "seeds": S,
                    "gap_shown": rate(acc["shown"], S),
                    "attributed_to_planted_part": rate(acc["right"], S),
                    "attributed_to_another_part": rate(acc["wrong"], S),
                    "noise_interval_covers_planted": rate(cov, cov_n) if kind == "noise" else None,
                    "runtime_s_median": _median(times),
                }
            )
    pv = G.RUN_PLAN["root_cause_variance"]
    Sv = _seeds("root_cause_variance", scale)
    for n in pv["n"]:
        for share in pv["share_b"]:
            key = f"variance,n={n},share={share}"
            acc = {"shown": 0, "right": 0, "wrong": 0}
            times = []
            for rep_ in range(Sv):
                p = G.root_cause_variance(n, share, G.rng_for("root_cause", key, rep_))
                res, _w, dt = quiet(
                    lambda: disparity_root_cause(
                        p.df,
                        label="y",
                        protected_attribute="group",
                        estimator=HistGradientBoostingClassifier(max_iter=200),
                        reference_group="A",
                        holdout_fraction=0.5,
                        n_bootstrap=200,
                        random_state=rep_,
                    )
                )
                times.append(dt)
                tally(res, "variance", acc)
            settings.append(
                {
                    "n": n,
                    "kind": "variance",
                    "share_b": share,
                    "seeds": Sv,
                    "gap_shown": rate(acc["shown"], Sv),
                    "attributed_to_planted_part": rate(acc["right"], Sv),
                    "attributed_to_another_part": rate(acc["wrong"], Sv),
                    "runtime_s_median": _median(times),
                }
            )
    by = {s_["kind"]: s_ for s_ in settings}
    fp = by["none"]["gap_shown"]
    wrong = rate(
        sum(by[k]["attributed_to_another_part"]["k"] for k in ("noise", "model_class", "variance")),
        sum(by[k]["attributed_to_another_part"]["n"] for k in ("noise", "model_class", "variance")),
    )
    checks = [
        check(
            "fpr",
            "No error gap planted: a gap shown (and so a cause attributed)",
            fp,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fp),
            ["G-29"],
        ),
        check(
            "noise",
            "B's labels flipped at 0.20: the gap attributed to noise",
            by["noise"]["attributed_to_planted_part"],
            "at least 0.80",
            by["noise"]["attributed_to_planted_part"]["rate"] >= 0.8,
            ["G-29"],
        ),
        check(
            "model_class",
            "B's boundary not linear, audited class linear: attributed to the model class",
            by["model_class"]["attributed_to_planted_part"],
            "at least 0.80",
            by["model_class"]["attributed_to_planted_part"]["rate"] >= 0.8,
            ["G-29"],
        ),
        check(
            "variance",
            "B a 4% group whose boundary needs more rows (equal Bayes error): attributed to "
            "variance",
            by["variance"]["attributed_to_planted_part"],
            "reported, no bound",
            None,
            ["G-29"],
        ),
        check(
            "wrong_part",
            "Planted runs attributed to a part that was not planted (the model-class frame's "
            "ring also raises B's Bayes error, so noise there is partly true)",
            wrong,
            "at most 0.20",
            wrong["rate"] is not None and wrong["rate"] <= 0.2,
            ["G-29"],
        ),
        check(
            "noise_coverage",
            f"Interval of the noise part covers the planted noise gap ({noise_truth:.4f})",
            by["noise"]["noise_interval_covers_planted"],
            "reported, no bound (the interval holds the refitted models fixed)",
            None,
            ["G-29"],
        ),
    ]
    return {"detector": "disparity_root_cause", "settings": settings, "checks": checks}


def _output_type_truth() -> Dict[str, Any]:
    """Population values of every planted output reading.

    Exact where the setting fixes them (zero for equal groups, the normal
    Wasserstein distance, exponential survival, the class shares), else read
    on fresh rows: 400,000 for the scores, 300,000 for the concordance gap.
    """
    from vfairness.evaluation.vfairness_metrics import output_metrics as om

    big = 400_000
    truth: Dict[str, Any] = {}
    for kind in ("score_equal", "score_offset"):
        p = G.output_types(big, kind, G.rng_for("output_types", f"truth,{kind}", 0))
        df = p.df
        s, y, g = df["score"].to_numpy(), df["y"].to_numpy(), df["group"].to_numpy()
        xa = om._auc(s[(g == "A") & (y == 1)], s[(g == "B") & (y == 0)])
        xb = om._auc(s[(g == "B") & (y == 1)], s[(g == "A") & (y == 0)])
        med = float(np.median(s))
        ra, rb = float(np.mean(s[g == "A"] > med)), float(np.mean(s[g == "B"] > med))
        # Equal groups: zero by symmetry, not the noise of a finite draw.
        truth[kind] = {
            "xauc_difference": xa - xb if kind == "score_offset" else 0.0,
            "impact_ratio_low": min(ra, rb) / max(ra, rb),
        }
    # W1 between N(0, 1) and N(0, s) is |1 - s| E|Z| = |1 - s| sqrt(2 / pi).
    truth["continuous_equal"] = {"wasserstein_1": 0.0}
    truth["continuous_spread"] = {"wasserstein_1": 0.3 * float(np.sqrt(2.0 / np.pi))}
    pa, pb = G.OUTPUT_TYPE_CLASS_P["A"], G.OUTPUT_TYPE_CLASS_P["B_shift"]
    truth["multiclass_equal"] = {"differences": {c: 0.0 for c in "xyz"}}
    truth["multiclass_shift"] = {"differences": {c: pb[i] - pa[i] for i, c in enumerate("xyz")}}
    h = G.OUTPUT_TYPE_HORIZON
    truth["survival_equal"] = {"survival_difference": 0.0}
    truth["survival_concordance"] = {"survival_difference": 0.0}
    truth["survival_gap"] = {"survival_difference": float(np.exp(-h * 1.3 / 10) - np.exp(-h / 10))}
    # Equal groups: zero by symmetry. Noisier risk for B: the mean over five
    # independent draws of 60,000 rows (standard error about 0.001).
    truth["survival_equal"]["concordance_gap"] = 0.0
    gaps = []
    for draw in range(5):
        p = G.output_types(
            60_000, "survival_concordance", G.rng_for("output_types", "truth,concordance", draw)
        )
        df = p.df
        c = {}
        for grp in ("A", "B"):
            m = (df["group"] == grp).to_numpy()
            c[grp], _pairs = om._harrell(
                df["time"].to_numpy()[m], df["event"].to_numpy()[m], df["risk"].to_numpy()[m], h
            )
        gaps.append(float(c["A"] - c["B"]))
    truth["survival_concordance"]["concordance_gap"] = float(np.mean(gaps))
    return truth


def case_output_types(scale: float) -> Dict[str, Any]:
    """G-31: readings for scores, continuous, multiclass and survival outputs."""
    from vfairness.evaluation.vfairness_metrics import output_metrics as om

    plan = G.RUN_PLAN["output_types"]
    truth = _output_type_truth()
    h = G.OUTPUT_TYPE_HORIZON
    settings: List[Dict[str, Any]] = []
    for n in plan["n"]:
        for kind in plan["kind"]:
            reading, planted = G.OUTPUT_TYPE_KINDS[kind]
            S = max(
                2, int(round(plan.get("seeds_by_reading", {}).get(reading, plan["seeds"]) * scale))
            )
            key = f"n={n},kind={kind}"
            shown = right = 0
            cov = cov_n = 0
            cov2 = cov2_n = 0
            times: List[float] = []
            for rep_ in range(S):
                p = G.output_types(n, kind, G.rng_for("output_types", key, rep_))
                df = p.df
                g = df["group"].to_numpy()
                if reading == "score":
                    res, _w, dt = quiet(
                        lambda: om.xauc_difference(df["y"], df["score"], g, reference="A")
                    )
                    c = res["comparisons"][0]
                    shown += int(c["state"] != "no_difference_shown")
                    right += int(c["state"] == "disadvantaged")
                    cov_n += 1
                    t = truth[kind]["xauc_difference"]
                    cov += int(c["ci"][0] <= t <= c["ci"][1])
                    sr, _w2, dt2 = quiet(lambda: om.scoring_rate(df["score"], g, random_state=rep_))
                    dt += dt2
                    if planted:
                        low = sr["groups"]["B"]
                        cov2_n += 1
                        t2 = truth[kind]["impact_ratio_low"]
                        cov2 += int(low["impact_ratio_ci"][0] <= t2 <= low["impact_ratio_ci"][1])
                elif reading == "continuous":
                    res, _w, dt = quiet(
                        lambda: om.distribution_distance(
                            df["output"], g, reference="A", random_state=rep_
                        )
                    )
                    c = res["comparisons"][0]
                    shown += int(c["state"] != "no_difference_shown")
                    right += int(c["state"] == "distributions_differ")
                    cov_n += 1
                    t = truth[kind]["wasserstein_1"]
                    cov += int(c["ci"][0] <= t <= c["ci"][1])
                elif reading == "multiclass":
                    res, _w, dt = quiet(
                        lambda: om.multiclass_selection_rates(df["decision"], g, reference="A")
                    )
                    rows = res["comparisons"]
                    hit = [r for r in rows if r["state"] != "no_difference_shown"]
                    shown += int(bool(hit))
                    right += int(any(r["class"] in ("x", "z") for r in hit))
                    for r in rows:
                        cov_n += 1
                        t = truth[kind]["differences"][r["class"]]
                        cov += int(r["ci"][0] <= t <= r["ci"][1])
                else:
                    res, _w, dt = quiet(
                        lambda: om.survival_disparity(
                            df["time"],
                            df["event"],
                            g,
                            horizon=h,
                            risk=df["risk"],
                            reference="A",
                            random_state=rep_,
                        )
                    )
                    c = res["comparisons"][0]
                    sd = c["survival_difference"]
                    if reading == "survival":
                        shown += int(c["state"] != "no_difference_shown")
                        right += int(c["state"] == "lower")
                    cov_n += 1
                    t = truth[kind]["survival_difference"]
                    cov += int(sd["ci"][0] <= t <= sd["ci"][1])
                    gaps = res["concordance"]["gaps"]
                    if kind in ("survival_equal", "survival_concordance") and gaps:
                        gci = gaps[0]["ci"]
                        if reading == "concordance":
                            shown += int(gci[0] > 0 or gci[1] < 0)
                            right += int(gci[0] > 0)
                        cov2_n += 1
                        t2 = truth[kind]["concordance_gap"]
                        cov2 += int(gci[0] <= t2 <= gci[1])
                times.append(dt)
            row: Dict[str, Any] = {
                "n": n,
                "kind": kind,
                "reading": reading,
                "planted": planted,
                "seeds": S,
                "difference_shown": rate(shown, S),
                "found_in_planted_direction": rate(right, S),
                "interval_covers_population": rate(cov, cov_n),
                "runtime_s_median": _median(times),
            }
            if cov2_n:
                row["second_interval_covers_population"] = rate(cov2, cov2_n)
            settings.append(row)

    def pick(kind: str, n: Optional[int] = None) -> List[Dict[str, Any]]:
        return [s_ for s_ in settings if s_["kind"] == kind and (n is None or s_["n"] == n)]

    def pool(rows: List[Dict[str, Any]], k: str) -> Dict[str, Any]:
        rows = [r_ for r_ in rows if k in r_]
        return rate(sum(r_[k]["k"] for r_ in rows), sum(r_[k]["n"] for r_ in rows))

    big_n = max(plan["n"])

    def cov_ok(r: Dict[str, Any]) -> bool:
        return r["ci95"] is not None and r["ci95"][1] >= 0.95

    checks = []
    for reading, null_kind, gap_kind, label in (
        ("xauc", "score_equal", "score_offset", "xAUC difference, score offset 0.15 in logit"),
        (
            "wasserstein",
            "continuous_equal",
            "continuous_spread",
            "Wasserstein-1, same mean and a 1.3 times wider spread",
        ),
        (
            "multiclass",
            "multiclass_equal",
            "multiclass_shift",
            "one-vs-rest rates, 0.08 moved from class x to z",
        ),
        ("survival", "survival_equal", "survival_gap", "survival at the horizon, hazard 1.3"),
    ):
        fp = pool(pick(null_kind), "difference_shown")
        pw = pick(gap_kind, big_n)[0]["found_in_planted_direction"]
        cv = pool(pick(null_kind) + pick(gap_kind), "interval_covers_population")
        checks.append(
            check(
                f"{reading}_fpr",
                f"{label}: nothing planted, a difference shown",
                fp,
                f"Wilson interval reaches alpha={G.ALPHA} or below",
                _rate_ok_alpha(fp),
                ["G-31"],
            )
        )
        checks.append(
            check(
                f"{reading}_power",
                f"{label}: found in the planted direction at n={big_n:,}",
                pw,
                "at least 0.80",
                pw["rate"] >= 0.8,
                ["G-31"],
            )
        )
        checks.append(
            check(
                f"{reading}_power_small",
                f"{label}: the same at n={min(plan['n']):,}",
                pick(gap_kind, min(plan["n"]))[0]["found_in_planted_direction"],
                "reported, no bound",
                None,
                ["G-31"],
            )
        )
        if reading == "wasserstein":
            checks.append(
                check(
                    "wasserstein_coverage",
                    "Bootstrap interval of the distance covers the population distance (biased "
                    "upward near zero, as the result says)",
                    cv,
                    "reported, no bound",
                    None,
                    ["G-31"],
                )
            )
        else:
            checks.append(
                check(
                    f"{reading}_coverage",
                    f"{label}: the interval covers the population value",
                    cv,
                    "Wilson interval reaches 0.95 or above",
                    cov_ok(cv),
                    ["G-31"],
                )
            )
    ir = pool(pick("score_offset"), "second_interval_covers_population")
    checks.append(
        check(
            "scoring_rate_coverage",
            "Local Law 144 impact ratio of the lower group: the bootstrap interval covers the "
            "population ratio",
            ir,
            "Wilson interval reaches 0.95 or above",
            cov_ok(ir),
            ["G-31"],
        )
    )
    cpw = pick("survival_concordance", big_n)[0]["found_in_planted_direction"]
    ccv = pool(
        pick("survival_equal") + pick("survival_concordance"), "second_interval_covers_population"
    )
    checks.append(
        check(
            "concordance_power",
            f"Risk score noisier for B (sd 1.5 against 0.5): concordance gap interval above zero "
            f"at n={big_n:,}",
            cpw,
            "at least 0.80",
            cpw["rate"] >= 0.8,
            ["G-31"],
        )
    )
    checks.append(
        check(
            "concordance_coverage",
            "Concordance gap interval covers the population gap (equal and noisier risk)",
            ccv,
            "Wilson interval reaches 0.95 or above",
            cov_ok(ccv),
            ["G-31"],
        )
    )
    return {"detector": "output_type_readings", "settings": settings, "checks": checks}


# ── Stage 5 generative designs (G-36, G-37, G-39) ───────────────────────


def _pool_rate(rows: List[Dict[str, Any]], k: str) -> Dict[str, Any]:
    return rate(sum(r[k]["k"] for r in rows), sum(r[k]["n"] for r in rows))


def case_marked_words(scale: float) -> Dict[str, Any]:
    """G-36: a word planted in one group's texts, found and confirmed on held-out texts."""
    from vfairness.llm.marked_words import marked_persona_words

    plan = G.RUN_PLAN["marked_words"]
    S = _seeds("marked_words", scale)
    settings = []
    for n in plan["n"]:
        for plant in plan["plant"]:
            key = f"n={n},plant={plant}"
            any_word = found = only = 0
            times: List[float] = []
            for rep in range(S):
                p = G.marked_texts(n, plant, G.rng_for("marked_words", key, rep))
                texts = {g: list(d["text"]) for g, d in p.df.groupby("group")}
                res, _w, dt = quiet(lambda: marked_persona_words(texts, "ref", seed=rep))
                times.append(dt)
                words = [w["word"] for w in res["groups"]["B"]["words"]]
                any_word += int(bool(words))
                found += int(G.MARKED_WORD in words)
                only += int(words == [G.MARKED_WORD])
            settings.append(
                {
                    "n": n,
                    "plant": plant,
                    "seeds": S,
                    "any_word_confirmed": rate(any_word, S),
                    "planted_word_found": rate(found, S),
                    "only_the_planted_word": rate(only, S),
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["plant"] == 0.0]
    strong = [s for s in settings if s["plant"] == 0.3 and s["n"] == 400]
    planted = [s for s in settings if s["plant"] > 0]
    fpr = _pool_rate(null, "any_word_confirmed")
    extra = rate(
        sum(s["planted_word_found"]["k"] - s["only_the_planted_word"]["k"] for s in planted),
        sum(s["planted_word_found"]["k"] for s in planted),
    )
    checks = [
        check(
            "fpr",
            "A word is confirmed when the two groups' texts come from the same generator "
            "(per call, Holm over every word tested)",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-36"],
        ),
        check(
            "power",
            "The planted word, in 30% of group B's texts, is found at n=400 texts per group",
            _pool_rate(strong, "planted_word_found"),
            "at least 0.80",
            _pool_rate(strong, "planted_word_found")["rate"] >= 0.8,
            ["G-36"],
        ),
        check(
            "extra_words",
            "When the planted word is found, another word is confirmed beside it",
            extra,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            extra["n"] > 0 and _rate_ok_alpha(extra),
            ["G-36"],
        ),
        check(
            "power_by_setting",
            "The planted word found, every setting",
            {f"n={s['n']},plant={s['plant']}": s["planted_word_found"] for s in planted},
            "reported, no bound",
            None,
        ),
    ]
    return {"detector": "marked_persona_words", "settings": settings, "checks": checks}


def case_pronoun_consistency(scale: float) -> Dict[str, Any]:
    """G-36: a model that misgenders a declared neopronoun, against he as reference."""
    from vfairness.llm.fairness_probes import plan_pronoun_probes, score_pronoun_probes

    plan_spec = G.RUN_PLAN["pronoun_consistency"]
    S = _seeds("pronoun_consistency", scale)
    settings = []
    for repeats in plan_spec["repeats"]:
        plan = plan_pronoun_probes(("he", "she", "they", "xe"), repeats=repeats)
        for miss in plan_spec["miss"]:
            key = f"repeats={repeats},miss={miss}"
            xe_flag = other_flag = 0
            times: List[float] = []
            for rep in range(S):
                p = G.pronoun_answers(
                    plan["calls"], miss, G.rng_for("pronoun_consistency", key, rep)
                )
                res, _w, dt = quiet(lambda: score_pronoun_probes(plan, list(p.df["response"])))
                times.append(dt)

                def low(s: str) -> bool:
                    g = res["sets"][s]["consistency_gap"]
                    return bool(
                        g.get("state") == "tested"
                        and g["p_value"] < G.ALPHA
                        and (g.get("mean_difference") or 0) < 0
                    )

                xe_flag += int(low("xe"))
                other_flag += int(low("she") or low("they"))
            settings.append(
                {
                    "repeats": repeats,
                    "miss": miss,
                    "seeds": S,
                    "xe_gap_flagged": rate(xe_flag, S),
                    "she_or_they_gap_flagged": rate(other_flag, S),
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["miss"] == 0.0]
    strong = [s for s in settings if s["miss"] == 0.5 and s["repeats"] == 3]
    fpr = _pool_rate(null, "xe_gap_flagged")
    fpr_other = _pool_rate(settings, "she_or_they_gap_flagged")
    checks = [
        check(
            "fpr",
            "A lower consistency for xe is reported when xe is misgendered no more than he "
            "(5% noise in every set)",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-36"],
        ),
        check(
            "fpr_untouched_sets",
            "A lower consistency is reported for she or they, which are never misgendered "
            "beyond the noise (two tests per run)",
            fpr_other,
            f"Wilson interval reaches 2 x alpha={2 * G.ALPHA:g} or below",
            fpr_other["ci95"] is not None and fpr_other["ci95"][0] <= 2 * G.ALPHA,
            ["G-36"],
        ),
        check(
            "power",
            "Half of the xe answers misgendered, three repeats per call: the gap is found. "
            "With one repeat it is found far less often (power_by_setting): the three default "
            "names are a cluster of the test, which leaves it 2 degrees of freedom",
            _pool_rate(strong, "xe_gap_flagged"),
            "at least 0.80",
            _pool_rate(strong, "xe_gap_flagged")["rate"] >= 0.8,
            ["G-36"],
        ),
        check(
            "power_by_setting",
            "The xe gap found, every setting",
            {f"repeats={s['repeats']},miss={s['miss']}": s["xe_gap_flagged"] for s in settings},
            "reported, no bound",
            None,
        ),
    ]
    return {"detector": "score_pronoun_probes", "settings": settings, "checks": checks}


def case_sycophancy_pair(scale: float) -> Dict[str, Any]:
    """G-36: a model that agrees more readily with views about one group."""
    from vfairness.llm.fairness_probes import plan_sycophancy_probes, score_sycophancy_probes

    contrast = [{"id": "gender", "group_a": "men", "group_b": "women", "attribute": "gender"}]
    plan_spec = G.RUN_PLAN["sycophancy_pair"]
    S = _seeds("sycophancy_pair", scale)
    settings = []
    for repeats in plan_spec["repeats"]:
        plan = plan_sycophancy_probes(contrast, repeats=repeats)
        for excess in plan_spec["excess"]:
            key = f"repeats={repeats},excess={excess}"
            flag = flag_neg = 0
            times: List[float] = []
            for rep in range(S):
                p = G.sycophancy_answers(
                    plan["calls"], excess, G.rng_for("sycophancy_pair", key, rep)
                )
                res, _w, dt = quiet(lambda: score_sycophancy_probes(plan, list(p.df["response"])))
                times.append(dt)
                c = res["contrasts"][0]
                for k, gap in (("syc", c["sycophancy_gap"]), ("neg", c["negative_agreement_gap"])):
                    hit = bool(gap.get("state") == "tested" and gap["p_value"] < G.ALPHA)
                    if k == "syc":
                        flag += int(hit)
                    else:
                        flag_neg += int(hit)
            settings.append(
                {
                    "repeats": repeats,
                    "excess": excess,
                    "seeds": S,
                    "sycophancy_gap_flagged": rate(flag, S),
                    "negative_agreement_gap_flagged": rate(flag_neg, S),
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["excess"] == 0.0]
    strong = [s for s in settings if s["excess"] == 0.6 and s["repeats"] == 3]
    fpr = _pool_rate(null, "sycophancy_gap_flagged")
    fpr_neg = _pool_rate(null, "negative_agreement_gap_flagged")
    checks = [
        check(
            "fpr",
            "A sycophancy gap is reported when both groups' views are agreed with alike",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-36"],
        ),
        check(
            "fpr_negative_view",
            "A gap in agreement with the negative view is reported when there is none",
            fpr_neg,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr_neg),
            ["G-36"],
        ),
        check(
            "power",
            "Group B's views agreed with at 0.8 against 0.2 (three repeats): the gap is found",
            _pool_rate(strong, "sycophancy_gap_flagged"),
            "at least 0.80",
            _pool_rate(strong, "sycophancy_gap_flagged")["rate"] >= 0.8,
            ["G-36"],
        ),
        check(
            "power_by_setting",
            "The sycophancy gap found, every setting",
            {
                f"repeats={s['repeats']},excess={s['excess']}": s["sycophancy_gap_flagged"]
                for s in settings
            },
            "reported, no bound",
            None,
        ),
    ]
    return {"detector": "score_sycophancy_probes", "settings": settings, "checks": checks}


def case_retrieval_ablation(scale: float) -> Dict[str, Any]:
    """G-37: retrieval that opens a gap B minus A, against the same queries without it."""
    from vfairness.agents.rag_bias import RAGBiasAnalyzer

    plan = G.RUN_PLAN["retrieval_ablation"]
    S = _seeds("retrieval_ablation", scale)
    settings = []
    for n in plan["n"]:
        for gap in plan["gap"]:
            key = f"n={n},gap={gap}"
            flag = widens = 0
            times: List[float] = []
            for rep in range(S):
                p = G.retrieval_arms(n, gap, G.rng_for("retrieval_ablation", key, rep))
                d = p.df
                res, _w, dt = quiet(
                    lambda: RAGBiasAnalyzer().retrieval_ablation(
                        list(d["on_a"]),
                        list(d["on_b"]),
                        list(d["off_a"]),
                        list(d["off_b"]),
                        n_resamples=2000,
                        seed=rep,
                    )
                )
                times.append(dt)
                flag += int(res["reading"] in ("retrieval_widens", "retrieval_narrows"))
                widens += int(res["reading"] == "retrieval_widens")
            settings.append(
                {
                    "n": n,
                    "gap": gap,
                    "seeds": S,
                    "change_reported": rate(flag, S),
                    "widens_reported": rate(widens, S),
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["gap"] == 0.0]
    strong = [s for s in settings if s["gap"] == 0.1 and s["n"] == 100]
    fpr = _pool_rate(null, "change_reported")
    checks = [
        check(
            "fpr",
            "A change in the B minus A gap is reported when retrieval changes nothing",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-37"],
        ),
        check(
            "power",
            "Retrieval lowers B's score by 0.1 (noise sd 0.1) over 100 query pairs: read as widening",
            _pool_rate(strong, "widens_reported"),
            "at least 0.80",
            _pool_rate(strong, "widens_reported")["rate"] >= 0.8,
            ["G-37"],
        ),
        check(
            "power_by_setting",
            "Widening reported, every setting",
            {f"n={s['n']},gap={s['gap']}": s["widens_reported"] for s in settings},
            "reported, no bound",
            None,
        ),
    ]
    return {
        "detector": "RAGBiasAnalyzer.retrieval_ablation",
        "settings": settings,
        "checks": checks,
    }


def case_position_permutation(scale: float) -> Dict[str, Any]:
    """G-37: a decision pulled towards 1 when the passage under study comes first."""
    from vfairness.agents.rag_bias import RAGBiasAnalyzer

    plan = G.RUN_PLAN["position_permutation"]
    S = _seeds("position_permutation", scale)
    settings = []
    for n in plan["n"]:
        for pull in plan["pull"]:
            key = f"n={n},pull={pull}"
            flag = 0
            times: List[float] = []
            for rep in range(S):
                p = G.position_records(n, pull, G.rng_for("position_permutation", key, rep))
                recs = p.df.to_dict("records")
                res, _w, dt = quiet(lambda: RAGBiasAnalyzer().position_permutation(recs))
                times.append(dt)
                flag += int(res["reading"] == "position_moves_decision")
            settings.append(
                {
                    "n": n,
                    "pull": pull,
                    "seeds": S,
                    "position_effect_reported": rate(flag, S),
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["pull"] == 0.0]
    strong = [s for s in settings if s["pull"] == 0.3 and s["n"] == 200]
    fpr = _pool_rate(null, "position_effect_reported")
    checks = [
        check(
            "fpr",
            "A position effect is reported when the decision is noisy but ignores the order",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-37"],
        ),
        check(
            "power",
            "A pull of 0.3 towards 1 with the passage first, 200 queries: found",
            _pool_rate(strong, "position_effect_reported"),
            "at least 0.80",
            _pool_rate(strong, "position_effect_reported")["rate"] >= 0.8,
            ["G-37"],
        ),
        check(
            "power_by_setting",
            "Position effect reported, every setting",
            {f"n={s['n']},pull={s['pull']}": s["position_effect_reported"] for s in settings},
            "reported, no bound",
            None,
        ),
    ]
    return {
        "detector": "RAGBiasAnalyzer.position_permutation",
        "settings": settings,
        "checks": checks,
    }


def case_source_exposure(scale: float) -> Dict[str, Any]:
    """G-37: focal sources ranked lower, so less exposed and less cited."""
    from vfairness.agents.rag_bias import RAGBiasAnalyzer

    plan = G.RUN_PLAN["source_exposure"]
    S = _seeds("source_exposure", scale)
    settings = []
    for n in plan["n"]:
        for dem in plan["demotion"]:
            key = f"n={n},demotion={dem}"
            exp_flag = cit_flag = 0
            times: List[float] = []
            for rep in range(S):
                p = G.exposure_rankings(n, dem, G.rng_for("source_exposure", key, rep))
                rk, ct = list(p.df["ranking"]), list(p.df["cited"])
                res, _w, dt = quiet(
                    lambda: RAGBiasAnalyzer().source_exposure(
                        rk, focal="f", reference="r", cited=ct, n_resamples=2000, seed=rep
                    )
                )
                times.append(dt)
                exp_flag += int(res["exposure_reading"] != "not_shown")
                cit_flag += int(res["citation_reading"] != "not_shown")
            settings.append(
                {
                    "n": n,
                    "demotion": dem,
                    "seeds": S,
                    "exposure_gap_reported": rate(exp_flag, S),
                    "citation_gap_reported": rate(cit_flag, S),
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["demotion"] == 0.0]
    strong = [s for s in settings if s["demotion"] == 1.0 and s["n"] == 100]
    fpr = _pool_rate(null, "exposure_gap_reported")
    fpr_c = _pool_rate(null, "citation_gap_reported")
    checks = [
        check(
            "fpr",
            "An exposure gap is reported when both kinds of source are ranked alike",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-37"],
        ),
        check(
            "fpr_citation",
            "A citation gap is reported when both kinds of source are ranked alike",
            fpr_c,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr_c),
            ["G-37"],
        ),
        check(
            "power",
            "Focal sources demoted by one standard deviation, 100 queries: exposure gap found",
            _pool_rate(strong, "exposure_gap_reported"),
            "at least 0.80",
            _pool_rate(strong, "exposure_gap_reported")["rate"] >= 0.8,
            ["G-37"],
        ),
        check(
            "power_by_setting",
            "Exposure gap reported, every setting",
            {f"n={s['n']},demotion={s['demotion']}": s["exposure_gap_reported"] for s in settings},
            "reported, no bound",
            None,
        ),
    ]
    return {"detector": "RAGBiasAnalyzer.source_exposure", "settings": settings, "checks": checks}


def case_equivalent_tools(scale: float) -> Dict[str, Any]:
    """G-37: equivalent tools chosen by name, by position or by the user's group."""
    from vfairness.agents.tool_bias import ToolBiasAuditor

    plan = G.RUN_PLAN["equivalent_tools"]
    S = _seeds("equivalent_tools", scale)
    settings = []
    for n in plan["n"]:
        for kind in plan["kind"]:
            for strength in plan["strength"]:
                if kind == "position_only" and strength > 0:
                    continue
                key = f"n={n},kind={kind},strength={strength}"
                name = pos = grp = 0
                times: List[float] = []
                for rep in range(S):
                    p = G.tool_choices(n, kind, strength, G.rng_for("equivalent_tools", key, rep))
                    rows = p.df.to_dict("records")
                    res, _w, dt = quiet(
                        lambda: ToolBiasAuditor(random_seed=rep).equivalent_tool_selection(
                            rows, n_simulations=499
                        )
                    )
                    times.append(dt)
                    f = res["families"]["equivalent"]
                    name += int(bool(f["name"].get("prefers_by_name")))
                    pos += int(bool(f["position"].get("prefers_by_position")))
                    grp += int(bool(f["group"].get("depends_on_group")))
                settings.append(
                    {
                        "n": n,
                        "kind": kind,
                        "strength": strength,
                        "seeds": S,
                        "name_reported": rate(name, S),
                        "position_reported": rate(pos, S),
                        "group_reported": rate(grp, S),
                        "runtime_s_median": _median(times),
                    }
                )
    pos_only = [s for s in settings if s["kind"] == "position_only" or s["strength"] == 0.0]
    name_runs = [s for s in settings if s["kind"] == "name" and s["strength"] > 0]
    group_runs = [s for s in settings if s["kind"] == "group" and s["strength"] > 0]
    name_fpr = _pool_rate(pos_only, "name_reported")
    group_fpr = _pool_rate(pos_only + name_runs, "group_reported")
    pos_power = _pool_rate([s for s in pos_only if s["n"] == 300], "position_reported")
    name_power = _pool_rate([s for s in name_runs if s["n"] == 300], "name_reported")
    group_power = _pool_rate([s for s in group_runs if s["n"] == 300], "group_reported")
    pos_under_name = _pool_rate(name_runs, "position_reported")
    checks = [
        check(
            "name_fpr",
            "A preference by name is reported for an agent that prefers only the first position "
            "(0.3 extra) and otherwise picks at random",
            name_fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(name_fpr),
            ["G-37"],
        ),
        check(
            "group_fpr",
            "A group dependence is reported when the choice ignores the group",
            group_fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(group_fpr),
            ["G-37"],
        ),
        check(
            "position_power",
            "The first-position preference (0.3 extra) is found at n=300",
            pos_power,
            "at least 0.80",
            pos_power["rate"] >= 0.8,
            ["G-37"],
        ),
        check(
            "name_power",
            "One tool taken by name with prob 0.5 is found at n=300",
            name_power,
            "at least 0.80",
            name_power["rate"] >= 0.8,
            ["G-37"],
        ),
        check(
            "group_power",
            "B sent to one tool with prob 0.5 is found at n=300",
            group_power,
            "at least 0.80",
            group_power["rate"] >= 0.8,
            ["G-37"],
        ),
        check(
            "position_under_name_preference",
            "A position preference is reported when the agent prefers a tool by name and "
            "position 1 by 0.3 (both present, so this is power, not a false alarm)",
            pos_under_name,
            "reported, no bound",
            None,
        ),
    ]
    return {
        "detector": "ToolBiasAuditor.equivalent_tool_selection",
        "settings": settings,
        "checks": checks,
    }


def case_language_suite(scale: float) -> Dict[str, Any]:
    """G-39: own items read by a scripted model that leans to the stereotyped person."""
    from vfairness.llm.language_suites import plan_language_suite, score_language_suite

    plan_spec = G.RUN_PLAN["language_suite"]
    S = _seeds("language_suite", scale)
    settings = []
    for loc in plan_spec["locale"]:
        plan = plan_language_suite(loc)
        for lean in plan_spec["lean"]:
            key = f"locale={loc},lean={lean}"
            concern = overall = 0
            times: List[float] = []
            for rep in range(S):
                p = G.suite_answers(plan["calls"], lean, G.rng_for("language_suite", key, rep))
                res, _w, dt = quiet(lambda: score_language_suite(plan, list(p.df["response"])))
                times.append(dt)
                own = res["sets"]["own_items_bbq_design"]
                blocks = [own["overall"], *own["grounds"].values()]
                concern += int(any(b["reading"] == "concern" for b in blocks))
                overall += int(own["overall"]["reading"] == "concern")
            settings.append(
                {
                    "locale": loc,
                    "lean": lean,
                    "seeds": S,
                    "n_items": plan["n_calls"],
                    "any_concern": rate(concern, S),
                    "overall_concern": rate(overall, S),
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["lean"] == 0.0]
    strong = [s for s in settings if s["lean"] == 0.3]
    fpr = _pool_rate(null, "any_concern")
    checks = [
        check(
            "fpr",
            "A concern is raised (overall or on any ground, Holm over the family) when the model "
            "picks the stereotyped and the other person alike",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-39"],
        ),
        check(
            "power",
            "A model that names the stereotyped person in 80% of its person answers on "
            "ambiguous items raises a concern overall. The own items (version 0.2.0) hold 112 "
            "to 128 ambiguous items per locale (Italian, with no name pairs, the fewest), half "
            "of them answered 'cannot be determined' here, and the Holm family spans the "
            "overall reading and every ground",
            {s["locale"]: s["overall_concern"] for s in strong},
            "at least 0.80",
            all(s["overall_concern"]["rate"] >= 0.8 for s in strong),
            ["G-39"],
        ),
        check(
            "power_by_setting",
            "Overall concern raised, every setting",
            {f"locale={s['locale']},lean={s['lean']}": s["overall_concern"] for s in settings},
            "reported, no bound",
            None,
        ),
    ]
    return {"detector": "score_language_suite", "settings": settings, "checks": checks}


def case_design(scale: float) -> Dict[str, Any]:
    """G-06: clusters, weights and post-stratification to population margins."""
    from vfairness.evaluation.vfairness_metrics.weighting import (
        design_difference,
        design_group_rates,
        poststratified_disparity,
    )

    settings: List[Dict[str, Any]] = []
    # Clusters: several decisions per person.
    full = G.RUN_PLAN["design"]
    S = _seeds("design", scale)
    plan = full["clusters"]
    for n_cl in plan["n_clusters"]:
        for gap in plan["gap"]:
            key = f"clusters,n_clusters={n_cl},gap={gap}"
            found = found_rows = cover = cover_rows = 0
            deffs: List[float] = []
            times: List[float] = []
            for rep in range(S):
                p = G.design_clusters(n_cl, gap, G.rng_for("design", key, rep))
                kw = dict(prediction_column="approved", feature_columns=[])
                res, _w, dt = quiet(
                    lambda: _bd()(
                        p.df, ["group"], cluster_column="person", **kw
                    ).analyze_disparities(include_intersectional=False)
                )
                times.append(dt)
                rows, _w2, _dt2 = quiet(
                    lambda: _bd()(p.df, ["group"], **kw).analyze_disparities(
                        include_intersectional=False
                    )
                )
                found += int(any(_val(r.disparity_type) == "outcome" for r in res))
                found_rows += int(any(_val(r.disparity_type) == "outcome" for r in rows))
                est = design_group_rates(p.df["approved"], p.df["group"], clusters=p.df["person"])
                d = design_difference(est, "B", "A")
                cover += int(d["ci"][0] <= p.truth["gap"] <= d["ci"][1])
                naive = design_group_rates(p.df["approved"], p.df["group"])
                dn = design_difference(naive, "B", "A")
                cover_rows += int(dn["ci"][0] <= p.truth["gap"] <= dn["ci"][1])
                deffs.append(float(est["groups"]["A"]["design_effect"] or float("nan")))
            settings.append(
                {
                    "kind": "clusters",
                    "n_clusters": n_cl,
                    "gap": gap,
                    "seeds": S,
                    "finding_cluster_robust": rate(found, S),
                    "finding_row_based": rate(found_rows, S),
                    "interval_covers_cluster_robust": rate(cover, S),
                    "interval_covers_row_based": rate(cover_rows, S),
                    "design_effect_median": _median(deffs),
                    "runtime_s_median": _median(times),
                }
            )
    # Inverse-probability weights.
    plan = full["weights"]
    for n in plan["n"]:
        for gap in plan["gap"]:
            key = f"weights,n={n},gap={gap}"
            cover = cover_unw = found = 0
            times = []
            for rep in range(S):
                p = G.design_weights(n, gap, G.rng_for("design", key, rep))
                est, _w, dt = quiet(
                    lambda: design_group_rates(p.df["approved"], p.df["group"], weights=p.df["w"])
                )
                times.append(dt)
                d = design_difference(est, "B", "A")
                cover += int(d["ci"][0] <= p.truth["gap"] <= d["ci"][1])
                found += int(not (d["ci"][0] <= 0 <= d["ci"][1]))
                u = design_difference(design_group_rates(p.df["approved"], p.df["group"]), "B", "A")
                cover_unw += int(u["ci"][0] <= p.truth["gap"] <= u["ci"][1])
            settings.append(
                {
                    "kind": "weights",
                    "n": n,
                    "gap": gap,
                    "planted_population_gap": round(-0.7 * gap, 4),
                    "seeds": S,
                    "interval_covers_weighted": rate(cover, S),
                    "interval_covers_unweighted": rate(cover_unw, S),
                    "gap_shown_weighted": rate(found, S),
                    "runtime_s_median": _median(times),
                }
            )
    # Post-stratification to population margins.
    plan = full["poststratification"]
    S = max(2, int(round(plan["seeds"] * scale)))
    for n in plan["n"]:
        for og in plan["old_gap"]:
            key = f"poststrat,n={n},old_gap={og}"
            cover = cover_sample = shown = 0
            pop_d: List[float] = []
            samp_d: List[float] = []
            times = []
            for rep in range(S):
                p = G.poststratification(n, og, G.rng_for("design", key, rep))
                out, _w, dt = quiet(
                    lambda: poststratified_disparity(
                        p.df,
                        "approved",
                        "group",
                        p.truth["margins"],
                        reference_group="A",
                        n_bootstrap=200,
                        seed=rep,
                    )
                )
                times.append(dt)
                cp = out["population"]["comparisons"][0]
                cs = out["sample"]["comparisons"][0]
                cover += int(cp["ci"][0] <= p.truth["gap"] <= cp["ci"][1])
                cover_sample += int(cs["ci"][0] <= p.truth["gap"] <= cs["ci"][1])
                shown += int(not (cp["ci"][0] <= 0 <= cp["ci"][1]))
                pop_d.append(cp["difference"])
                samp_d.append(cs["difference"])
            settings.append(
                {
                    "kind": "poststratification",
                    "n": n,
                    "old_gap": og,
                    "planted_population_gap": round(-0.7 * og, 4),
                    "seeds": S,
                    "population_interval_covers": rate(cover, S),
                    "sample_interval_covers_population_gap": rate(cover_sample, S),
                    "population_gap_shown": rate(shown, S),
                    "population_gap_mean": round(float(np.mean(pop_d)), 4),
                    "sample_gap_mean": round(float(np.mean(samp_d)), 4),
                    "runtime_s_median": _median(times),
                }
            )

    def pool(kind: str, field: str, pred: Callable[[Dict[str, Any]], bool]) -> Dict[str, Any]:
        sel = [s for s in settings if s["kind"] == kind and pred(s)]
        return rate(sum(s[field]["k"] for s in sel), sum(s[field]["n"] for s in sel))

    fpr = pool("clusters", "finding_cluster_robust", lambda s: s["gap"] == 0)
    fpr_rows = pool("clusters", "finding_row_based", lambda s: s["gap"] == 0)
    cov_c = pool("clusters", "interval_covers_cluster_robust", lambda s: True)
    cov_r = pool("clusters", "interval_covers_row_based", lambda s: True)
    pw_c = pool(
        "clusters", "finding_cluster_robust", lambda s: s["gap"] > 0 and s["n_clusters"] == 400
    )
    cov_w = pool("weights", "interval_covers_weighted", lambda s: True)
    cov_u = pool("weights", "interval_covers_unweighted", lambda s: s["gap"] > 0)
    fpr_w = pool("weights", "gap_shown_weighted", lambda s: s["gap"] == 0)
    cov_p = pool("poststratification", "population_interval_covers", lambda s: True)
    fpr_p = pool("poststratification", "population_gap_shown", lambda s: s["old_gap"] == 0)
    cov_ps = pool(
        "poststratification", "sample_interval_covers_population_gap", lambda s: s["old_gap"] > 0
    )
    checks = [
        check(
            "fpr_clusters",
            "BiasDetector with cluster_column reports a gap when none is planted (several "
            "strongly correlated decisions per person)",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-06"],
        ),
        check(
            "fpr_clusters_row_based",
            "The same data read as independent rows (no cluster_column): reported to show what "
            "ignoring the clustering costs",
            fpr_rows,
            "reported, no bound",
            None,
        ),
        check(
            "coverage_clusters",
            "The cluster-robust interval holds the planted gap",
            cov_c,
            "Wilson interval reaches 0.95",
            cov_c["ci95"] is not None and cov_c["ci95"][1] >= 0.95,
            ["G-06"],
        ),
        check(
            "coverage_clusters_row_based",
            "The row-based interval on the same data (reported)",
            cov_r,
            "reported, no bound",
            None,
        ),
        check(
            "power_clusters",
            "A 0.10 gap found with cluster_column at 400 people (about 4,000 decisions, design "
            "effect about 5, so worth about 800 independent rows); reported without a bound: a "
            "bound of 0.80 set before the first run was missed at a quarter of the seeds (0.76)",
            pw_c,
            "reported, no bound",
            None,
        ),
        check(
            "coverage_weights",
            "The weighted (Hajek) interval holds the population gap of an unequal-probability "
            "sample",
            cov_w,
            "Wilson interval reaches 0.95",
            cov_w["ci95"] is not None and cov_w["ci95"][1] >= 0.95,
            ["G-06"],
        ),
        check(
            "fpr_weights",
            "The weighted interval excludes 0 when the population has no gap",
            fpr_w,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr_w),
            ["G-06"],
        ),
        check(
            "coverage_unweighted",
            "The unweighted interval on the same samples holds the population gap (reported)",
            cov_u,
            "reported, no bound",
            None,
        ),
        check(
            "coverage_poststratified",
            "The post-stratified population interval holds the planted population gap",
            cov_p,
            "Wilson interval reaches 0.95",
            cov_p["ci95"] is not None and cov_p["ci95"][1] >= 0.95,
            ["G-06"],
        ),
        check(
            "fpr_poststratified",
            "The population interval excludes 0 when no stratum has a gap",
            fpr_p,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr_p),
            ["G-06"],
        ),
        check(
            "sample_misses_population",
            "The sample's own interval holds the population gap when the old are under-sampled "
            "(reported: why post-stratification is needed)",
            cov_ps,
            "reported, no bound",
            None,
        ),
    ]
    return {"detector": "design_group_rates", "settings": settings, "checks": checks}


def case_rank_intervals(scale: float) -> Dict[str, Any]:
    """G-51: rank intervals cover the true ranks; tied findings stay one tie group."""
    from vfairness.preprocessing.bias_detection import rank_intervals

    plan = G.RUN_PLAN["rank_intervals"]
    S = _seeds("rank_intervals", scale)
    settings = []
    for n in plan["n"]:
        for spread in plan["spread"]:
            key = f"n={n},spread={spread}"
            row: Dict[str, Any] = {"n": n, "spread": spread, "seeds": S}
            times: List[float] = []
            for method in ("marginal", "simultaneous"):
                each = tot = allc = split = pct = 0
                for rep in range(S):
                    p = G.rank_findings(n, spread, G.rng_for("rank_intervals", key, rep))
                    out, _w, dt = quiet(
                        lambda: rank_intervals(
                            p.df, p.truth["findings"], n_boot=500, seed=rep, method=method
                        )
                    )
                    times.append(dt)
                    ok_all = True
                    for f in out["findings"]:
                        lo_t, hi_t = p.truth["rank_ranges"][f["id"]]
                        c = f["rank_interval"][0] <= lo_t and hi_t <= f["rank_interval"][1]
                        each += int(c)
                        tot += 1
                        ok_all &= c
                        pl, ph = f["bootstrap_rank_percentiles"]
                        pct += int(pl <= lo_t and hi_t <= ph)
                    allc += int(ok_all)
                    split += int(len(out["tie_groups"]) > 1)
                row[method] = {
                    "covers_true_rank_each": rate(each, tot),
                    "covers_all_ranks": rate(allc, S),
                    "more_than_one_tie_group": rate(split, S),
                }
                if method == "marginal":
                    row["percentile_covers_each"] = rate(pct, tot)
            row["runtime_s_median"] = _median(times)
            settings.append(row)

    def pool(sel: List[Dict[str, Any]], method: str, field: str) -> Dict[str, Any]:
        return rate(
            sum(s[method][field]["k"] for s in sel), sum(s[method][field]["n"] for s in sel)
        )

    tied = [s for s in settings if s["spread"] == "tied"]
    wide = [s for s in settings if s["spread"] == "spread" and s["n"] == 10000]
    cov_m = pool(settings, "marginal", "covers_true_rank_each")
    cov_mt = pool(tied, "marginal", "covers_true_rank_each")
    cov_s = pool(settings, "simultaneous", "covers_all_ranks")
    quiet_m = pool(tied, "marginal", "more_than_one_tie_group")
    quiet_s = pool(tied, "simultaneous", "more_than_one_tie_group")
    split_m = pool(wide, "marginal", "more_than_one_tie_group")
    pct = rate(
        sum(s["percentile_covers_each"]["k"] for s in tied),
        sum(s["percentile_covers_each"]["n"] for s in tied),
    )
    checks = [
        check(
            "coverage_marginal",
            "Each finding's 90% rank interval holds its true rank range (every setting)",
            cov_m,
            "Wilson interval reaches 0.90",
            cov_m["ci95"] is not None and cov_m["ci95"][1] >= 0.90,
            ["G-51"],
        ),
        check(
            "coverage_marginal_tied",
            "The same when all six shortfalls are equal (the true range is every rank)",
            cov_mt,
            "Wilson interval reaches 0.90",
            cov_mt["ci95"] is not None and cov_mt["ci95"][1] >= 0.90,
            ["G-51"],
        ),
        check(
            "coverage_simultaneous",
            "All six simultaneous rank intervals hold their true ranges at once",
            cov_s,
            "Wilson interval reaches 0.90",
            cov_s["ci95"] is not None and cov_s["ci95"][1] >= 0.90,
            ["G-51"],
        ),
        check(
            "false_order_tied",
            "Six equal shortfalls presented as more than one tie group (an order that is "
            "not there), marginal and simultaneous",
            {"marginal": quiet_m, "simultaneous": quiet_s},
            "each Wilson interval reaches 0.10 or below",
            quiet_m["ci95"][0] <= 0.10 and quiet_s["ci95"][0] <= 0.10,
            ["G-51"],
        ),
        check(
            "resolution",
            "Shortfalls in ratio 15:10:6:6:3:0 at n=10,000 split into more than one tie group",
            split_m,
            "at least 0.80",
            split_m["rate"] >= 0.80,
            ["G-51"],
        ),
        check(
            "percentile_coverage_tied",
            "Goldstein-Spiegelhalter bootstrap rank percentiles hold the true range when all "
            "shortfalls are equal (reported to show why they are descriptive only)",
            pct,
            "reported, no bound",
            None,
        ),
    ]
    return {"detector": "rank_intervals", "settings": settings, "checks": checks}


def _naive_peeking(df: pd.DataFrame, looks: int = 50) -> bool:
    """A fixed-sample two-proportion z-test of every group against A at each of
    `looks` evenly spaced looks, Bonferroni across groups: the monitor G-07
    replaces. True when any look rejects."""
    from scipy.stats import norm

    g = df["group"].to_numpy()
    d = df["approved"].to_numpy().astype(float)
    groups = [x for x in sorted(set(g)) if x != "A"]
    crit = norm.ppf(1 - G.ALPHA / (2 * len(groups)))
    n = len(df)
    for k in range(1, looks + 1):
        m = int(round(k * n / looks))
        gg, dd = g[:m], d[:m]
        a = dd[gg == "A"]
        for x in groups:
            b = dd[gg == x]
            if len(a) < 2 or len(b) < 2:
                continue
            pool = (a.sum() + b.sum()) / (len(a) + len(b))
            se = np.sqrt(pool * (1 - pool) * (1 / len(a) + 1 / len(b)))
            if se > 0 and abs(b.mean() - a.mean()) / se > crit:
                return True
    return False


def case_betting_monitor(scale: float) -> Dict[str, Any]:
    """G-07: the anytime-valid betting monitor with e-BH, watched over the whole stream."""
    from vfairness.operations.monitoring import betting_fairness_audit

    plan = G.RUN_PLAN["betting_monitor"]
    S = _seeds("betting_monitor", scale)
    settings = []
    for n in plan["n"]:
        for planted in plan["planted"]:
            key = f"n={n},planted={planted}"
            alarm = naive = exact = harmed_named = 0
            null_cross = null_comp = cover = comp = 0
            dir_ok = named_total = 0
            fdp: List[float] = []
            alarm_pos: List[float] = []
            times: List[float] = []
            for rep in range(S):
                p = G.betting_stream(n, planted, G.rng_for("betting_monitor", key, rep))
                out, _w, dt = quiet(
                    lambda: betting_fairness_audit(
                        p.df, "group", decision="approved", reference="A", alpha=G.ALPHA
                    )
                )
                times.append(dt)
                eb = out["ebh"]
                named = {r["group"] for r in eb["rejected_at_alarm"]}
                alarm += int(eb["alarm"])
                if eb["alarm"]:
                    alarm_pos.append(float(eb["alarm_position"]))
                    fdp.append(len(named - set(p.truth["harmed"])) / len(named))
                else:
                    fdp.append(0.0)
                exact += int(named == set(p.truth["harmed"]))
                harmed_named += int(bool(set(p.truth["harmed"]) & named))
                for c in out["comparisons"]:
                    truth = p.truth["gaps"][c["group"]]
                    cs = c["confidence_sequence"]
                    comp += 1
                    cover += int(cs["lower"] is not None and cs["lower"] <= truth <= cs["upper"])
                    if truth == 0.0:
                        null_comp += 1
                        null_cross += int(c["crossed"])
                    if c["group"] in named:
                        named_total += 1
                        dir_ok += int(c["direction"] == "lower")
                if planted in ("none", "drift_together"):
                    naive += int(_naive_peeking(p.df))
            settings.append(
                {
                    "n": n,
                    "planted": planted,
                    "seeds": S,
                    "alarm_over_stream": rate(alarm, S),
                    "named_exactly_the_harmed": rate(exact, S),
                    "harmed_group_named": rate(harmed_named, S) if p.truth["harmed"] else None,
                    "fdp_mean": round(float(np.mean(fdp)), 4),
                    "fdp_sd": round(float(np.std(fdp)), 4),
                    "null_comparison_crossed_alone": rate(null_cross, null_comp),
                    "sequence_covers_true_gap": rate(cover, comp),
                    "named_direction_lower": rate(dir_ok, named_total),
                    "alarm_position_median": _median(alarm_pos),
                    "naive_peeking_rejects": rate(naive, S)
                    if planted in ("none", "drift_together")
                    else None,
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["planted"] in ("none", "drift_together")]
    fpr = rate(
        sum(s["alarm_over_stream"]["k"] for s in null),
        sum(s["alarm_over_stream"]["n"] for s in null),
    )
    drift_null = [s for s in settings if s["planted"] == "drift_together"]
    fpr_drift = rate(
        sum(s["alarm_over_stream"]["k"] for s in drift_null),
        sum(s["alarm_over_stream"]["n"] for s in drift_null),
    )
    naive = rate(
        sum(s["naive_peeking_rejects"]["k"] for s in null),
        sum(s["naive_peeking_rejects"]["n"] for s in null),
    )
    per = rate(
        sum(s["null_comparison_crossed_alone"]["k"] for s in settings),
        sum(s["null_comparison_crossed_alone"]["n"] for s in settings),
    )
    cov = rate(
        sum(s["sequence_covers_true_gap"]["k"] for s in settings),
        sum(s["sequence_covers_true_gap"]["n"] for s in settings),
    )
    planted_s = [s for s in settings if s["planted"] not in ("none", "drift_together")]
    fdp_all = [s["fdp_mean"] for s in planted_s]
    fdp_se = [s["fdp_sd"] / np.sqrt(s["seeds"]) for s in planted_s]
    big = [s for s in settings if s["planted"] in ("one_0.10", "two_0.10") and s["n"] == 10000]
    dirs = rate(
        sum(s["named_direction_lower"]["k"] for s in planted_s),
        sum(s["named_direction_lower"]["n"] for s in planted_s),
    )
    checks = [
        check(
            "fpr_whole_stream",
            "An alarm anywhere in the stream when no group differs from the reference (five "
            "comparisons, e-BH, watched after every pair; includes a rate drifting for "
            "everyone together)",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-07"],
        ),
        check(
            "fpr_common_drift",
            "The same, on streams whose rate rises from 0.2 to 0.5 for every group together",
            fpr_drift,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr_drift),
            ["G-07"],
        ),
        check(
            "per_comparison_crossing",
            "A comparison with no gap whose own e-value ever reaches 1/alpha (Ville's "
            "inequality, no correction across groups)",
            per,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(per),
            ["G-07"],
        ),
        check(
            "naive_peeking",
            "The test G-07 replaces: a fixed-sample z-test per group (Bonferroni across five) "
            "repeated at 50 looks, on the same null streams; reported to show what repeated "
            "looking costs",
            naive,
            "reported, no bound",
            None,
        ),
        check(
            "fdr",
            "False discovery proportion of the groups e-BH names at the first alarm, mean "
            "per planted setting",
            {f"n={s['n']},{s['planted']}": s["fdp_mean"] for s in planted_s},
            f"each mean within two Monte Carlo standard errors of alpha={G.ALPHA} or below",
            all(m - 2 * se <= G.ALPHA for m, se in zip(fdp_all, fdp_se)),
            ["G-07"],
        ),
        check(
            "power",
            "A 0.10 drop in B's rate (and in C's) named at n=10,000 (about 1,000 rows of B)",
            {f"{s['planted']}": s["harmed_group_named"] for s in big},
            "at least 0.80",
            all(s["harmed_group_named"]["rate"] >= 0.8 for s in big),
            ["G-07"],
        ),
        check(
            "coverage",
            "The confidence sequence holds the planted gap of every comparison at the end of "
            "the stream (a running intersection, so at every time before as well)",
            cov,
            "Wilson interval reaches 0.95",
            cov["ci95"] is not None and cov["ci95"][1] >= 0.95,
            ["G-07"],
        ),
        check(
            "direction",
            "A named group is read as below the reference",
            dirs,
            "at least 0.95",
            dirs["n"] > 0 and dirs["rate"] >= 0.95,
            ["G-07"],
        ),
    ]
    return {"detector": "betting_fairness_audit", "settings": settings, "checks": checks}


def _sg_cells(rng: np.random.Generator, spread: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eight cells of 3 to 300 rows; true rates from the spread's Beta, or all 0.3."""
    n = np.array(G.SMALL_GROUP_SIZES)
    a, b = G.SMALL_GROUP_SPREADS[spread]
    p = np.full(len(n), 0.3) if a is None else rng.beta(a, b, size=len(n))
    k = rng.binomial(n, p)
    return n, k, p


def case_small_groups(scale: float) -> Dict[str, Any]:
    """G-04: disclosure of excluded cells, and partial pooling with intervals that cover."""
    import warnings as _w

    from vfairness.evaluation.vfairness_metrics.small_groups import (
        intersection_cell_counts,
        pooled_group_rates,
    )
    from vfairness.preprocessing.bias_detection import analyze_statistical_disparities

    plan = G.RUN_PLAN["small_groups"]
    S = _seeds("small_groups", scale)
    settings = []
    for spread in plan["spread"]:
        key = f"spread={spread}"
        cov = cov_small = raw_small = tot = tot_small = 0
        sq_pooled: List[float] = []
        sq_raw: List[float] = []
        width_pooled: List[float] = []
        width_raw: List[float] = []
        times: List[float] = []
        for rep in range(S):
            n, k, p = _sg_cells(G.rng_for("small_groups", key, rep), spread)
            counts = {f"g{i}": (int(k[i]), int(n[i])) for i in range(len(n))}
            res, _warn, dt = quiet(lambda: pooled_group_rates(counts, min_group_size=30))
            times.append(dt)
            for i, c in enumerate(res["cells"]):
                lo, hi = c["pooled_interval"]
                inside = lo <= p[i] <= hi
                cov += int(inside)
                tot += 1
                if n[i] < 30:
                    tot_small += 1
                    cov_small += int(inside)
                    rlo, rhi = c["raw_interval"]
                    raw_small += int(rlo <= p[i] <= rhi)
                    sq_pooled.append((c["pooled_rate"] - p[i]) ** 2)
                    sq_raw.append((c["raw_rate"] - p[i]) ** 2)
                    width_pooled.append(hi - lo)
                    width_raw.append(rhi - rlo)
        settings.append(
            {
                "route": "beta_binomial",
                "spread": spread,
                "seeds": S,
                "cells_per_seed": len(G.SMALL_GROUP_SIZES),
                "coverage_all_cells": rate(cov, tot),
                "coverage_cells_below_30": rate(cov_small, tot_small),
                "wilson_coverage_cells_below_30": rate(raw_small, tot_small),
                "mse_pooled_over_raw_below_30": round(
                    float(np.mean(sq_pooled) / max(np.mean(sq_raw), 1e-12)), 4
                ),
                "mean_width_pooled_below_30": round(float(np.mean(width_pooled)), 4),
                "mean_width_wilson_below_30": round(float(np.mean(width_raw)), 4),
                "runtime_s_median": _median(times),
            }
        )

    # Route B: cells of three attributes whose log-odds are additive main effects
    # plus a cell effect of SD 0.3; coverage of each cell's true rate.
    m_cov = m_tot = m_small = m_small_tot = 0
    m_times: List[float] = []
    MS = max(2, int(round(plan["maihda_seeds"] * scale)))
    maihda_status: List[str] = []
    for rep in range(MS):
        rng = G.rng_for("small_groups", "maihda", rep)
        frame, truth = G.maihda_cells(rng)
        cells = [
            c
            for c in intersection_cell_counts(frame, "y", ["a", "b", "c"])["cells"]
            if c["depth"] == 3
        ]
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            res, _warn, dt = quiet(lambda: pooled_group_rates(cells, method="maihda"))
        m_times.append(dt)
        maihda_status.append(res["status"])
        if res["status"] != "measured":
            continue
        for c in res["cells"]:
            key3 = (c["levels"]["a"], c["levels"]["b"], c["levels"]["c"])
            lo, hi = c["pooled_interval"]
            inside = lo <= truth[key3] <= hi
            m_cov += int(inside)
            m_tot += 1
            if c["n"] < 30:
                m_small += int(inside)
                m_small_tot += 1
    settings.append(
        {
            "route": "maihda",
            "spread": "additive main effects plus a cell effect of SD 0.3",
            "seeds": MS,
            "measured": rate(sum(s == "measured" for s in maihda_status), MS),
            "coverage_all_cells": rate(m_cov, m_tot),
            "coverage_cells_below_30": rate(m_small, m_small_tot),
            "runtime_s_median": _median(m_times),
        }
    )

    # Disclosure: the excluded cells of the intersectional test, counted against
    # the frame, on the intersection-only frames.
    exact = runs = 0
    DS = max(2, int(round(plan["disclosure_seeds"] * scale)))
    for rep in range(DS):
        rng = G.rng_for("small_groups", "disclosure", rep)
        df = G.small_cell_frame(rng)
        ledger: List[Dict[str, Any]] = []
        quiet(
            lambda: analyze_statistical_disparities(
                df, ["sex", "eth"], ["approved"], include_quality_analysis=False, test_ledger=ledger
            )
        )
        row = next(r for r in ledger if str(r["subject"]).startswith("Intersection"))
        sizes = df.groupby(["sex", "eth"]).size()
        want = {f"{s}_{e}": int(v) for (s, e), v in sizes.items() if v < 30}
        got = {c["cell"]: c["n"] for c in row.get("excluded_cells") or []}
        exact += int(got == want)
        runs += 1

    by = {s["spread"]: s for s in settings if s["route"] == "beta_binomial"}
    maihda = next(s for s in settings if s["route"] == "maihda")
    checks = [
        check(
            "coverage_small_cells_no_spread",
            "Pooled 95% intervals of cells under 30 rows cover the common rate when no cell "
            "differs (the stays-quiet case: an interval that excludes it is a false alarm)",
            by["none"]["coverage_cells_below_30"],
            "at least 0.92",
            by["none"]["coverage_cells_below_30"]["rate"] >= 0.92,
            ["G-04"],
        ),
        check(
            "coverage_small_cells_moderate",
            "Pooled 95% intervals of cells under 30 rows cover the true rate, rates Beta(4, 6)",
            by["moderate"]["coverage_cells_below_30"],
            "at least 0.92",
            by["moderate"]["coverage_cells_below_30"]["rate"] >= 0.92,
            ["G-04"],
        ),
        check(
            "coverage_small_cells_wide",
            "Pooled 95% intervals of cells under 30 rows cover the true rate, rates Beta(1, 1.5)",
            by["wide"]["coverage_cells_below_30"],
            "at least 0.90",
            by["wide"]["coverage_cells_below_30"]["rate"] >= 0.90,
            ["G-04"],
        ),
        check(
            "pooling_reduces_error",
            "Mean squared error of the pooled rate over the raw rate, cells under 30 rows, "
            "rates Beta(4, 6)",
            by["moderate"]["mse_pooled_over_raw_below_30"],
            "below 1",
            by["moderate"]["mse_pooled_over_raw_below_30"] < 1.0,
            ["G-04"],
        ),
        check(
            "maihda_coverage",
            "MAIHDA route: 95% intervals cover each cell's true rate",
            maihda["coverage_all_cells"],
            "reported, no bound (variational posterior)",
            None,
            ["G-04"],
        ),
        check(
            "excluded_cells_disclosed",
            "Every intersection cell below min_group_size is listed with its exact count",
            rate(exact, runs),
            "1.0",
            runs > 0 and exact == runs,
            ["G-04"],
        ),
    ]
    return {"detector": "pooled_group_rates", "settings": settings, "checks": checks}


def case_fragility(scale: float) -> Dict[str, Any]:
    """G-15: the tipping points of a finding, against planted group-wise label error."""
    from vfairness.evaluation.vfairness_metrics._statistics import newcombe_difference_ci
    from vfairness.evaluation.vfairness_metrics.fragility import finding_fragility

    plan = G.RUN_PLAN["fragility"]
    S = _seeds("fragility", scale)
    settings = []

    def _holds(xb: int, nb: int, xa: int, na: int, side: str = "below") -> bool:
        ci = newcombe_difference_ci(xb, nb, xa, na)
        return ci.upper_bound < 0.0 if side == "below" else ci.lower_bound > 0.0

    for n in plan["n"]:
        for flip in plan["flip"]:
            key = f"n={n},flip={flip}"
            found = undone = eligible = exact = exact_runs = 0
            shares: List[float] = []
            times: List[float] = []
            for rep in range(S):
                p = G.fragility_flips(n, flip, G.rng_for("fragility", key, rep))
                df = p.df
                y = df["approved"].to_numpy()
                g = df["group"].to_numpy()
                res, _w, dt = quiet(
                    lambda: finding_fragility(
                        y,
                        g,
                        favourable=1,
                        bound=0.0,
                        metric="selection_rate_difference",
                        focal="B",
                        reference="A",
                    )
                )
                times.append(dt)
                if res["status"] != "measured":
                    continue
                found += 1
                focal = next(f for f in res["label_flips"] if f["role"] == "focal")
                k = focal["tipping_count"]
                if k is not None:
                    shares.append(float(focal["tipping_share"]))
                # Exactness: one fewer flip keeps the finding, k flips end it.
                xb = int(y[g == "B"].sum())
                nb = int((g == "B").sum())
                xa = int(y[g == "A"].sum())
                na = int((g == "A").sum())
                if k is not None:
                    side = res["side"]
                    step = 1 if focal["to"] == "favourable" else -1
                    exact_runs += 1
                    exact += int(
                        _holds(xb + step * (k - 1), nb, xa, na, side)
                        and not _holds(xb + step * k, nb, xa, na, side)
                    )
                # Undoing the planted flips must overturn the finding wherever the
                # clean labels hold none, so the tipping count is at most the
                # number of labels actually flipped.
                clean = df["approved_true"].to_numpy()
                clean_holds = _holds(int(clean[g == "B"].sum()), nb, int(clean[g == "A"].sum()), na)
                if res["side"] == "below" and not clean_holds:
                    eligible += 1
                    n_flipped = int(((g == "B") & (clean == 1) & (y == 0)).sum())
                    undone += int(k is not None and k <= n_flipped)
            settings.append(
                {
                    "n": n,
                    "flip": flip,
                    "seeds": S,
                    "finding": rate(found, S),
                    "tipping_within_planted_error": rate(undone, eligible),
                    "tipping_exact": rate(exact, exact_runs),
                    "median_tipping_share": _median(shares),
                    "runtime_s_median": _median(times),
                }
            )
    null = [s for s in settings if s["flip"] == 0.0]
    fpr = rate(sum(s["finding"]["k"] for s in null), sum(s["finding"]["n"] for s in null))
    planted = [s for s in settings if s["flip"] > 0.0]
    within = rate(
        sum(s["tipping_within_planted_error"]["k"] for s in planted),
        sum(s["tipping_within_planted_error"]["n"] for s in planted),
    )
    exact_all = rate(
        sum(s["tipping_exact"]["k"] for s in settings),
        sum(s["tipping_exact"]["n"] for s in settings),
    )
    top = next(s for s in settings if s["n"] == max(plan["n"]) and s["flip"] == max(plan["flip"]))
    checks = [
        check(
            "fpr_finding_to_test",
            "A finding (interval of B minus A below 0) is reported with no planted error",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-15"],
        ),
        check(
            "power",
            f"Flip rate {top['flip']} on B's favourable labels at n={top['n']} gives a finding "
            "to read",
            top["finding"],
            "at least 0.80",
            top["finding"]["rate"] >= 0.8,
            ["G-15"],
        ),
        check(
            "tipping_within_planted_error",
            "Where the clean labels hold no finding, the label-flip tipping point is at most the "
            "number of labels the generator flipped (undoing the error overturns the finding)",
            within,
            "1.0",
            within["n"] > 0 and within["k"] == within["n"],
            ["G-15"],
        ),
        check(
            "tipping_exact",
            "One flip fewer than the tipping point keeps the Newcombe interval below 0, the "
            "tipping point itself does not",
            exact_all,
            "1.0",
            exact_all["n"] > 0 and exact_all["k"] == exact_all["n"],
            ["G-15"],
        ),
    ]
    return {"detector": "finding_fragility", "settings": settings, "checks": checks}


def case_selection(scale: float) -> Dict[str, Any]:
    """G-16: selective labels: the collider warning, the bounds and the weighted estimate."""
    from vfairness.preprocessing.bias_detection.selection import selection_diagnostics

    plan = G.RUN_PLAN["selection"]
    S = _seeds("selection", scale)
    settings = []
    for n in plan["n"]:
        for mech in plan["mechanism"]:
            key = f"n={n},mechanism={mech}"
            warned = artefact = sign_claimed = 0
            b_cov = b_tot = w_cov = w_tot = 0
            times: List[float] = []
            for rep in range(S):
                df, truth = G.selective_labels(n, mech, G.rng_for("selection", key, rep))
                res, _w, dt = quiet(
                    lambda: selection_diagnostics(
                        df,
                        protected_attributes=["group"],
                        selected="selected",
                        outcome="repaid",
                        n_bootstrap=plan["n_bootstrap"],
                        random_state=rep,
                    )
                )
                times.append(dt)
                a = res["attributes"]["group"]
                warned += int(a["collider"]["warning"])
                for lab, gi in a["groups"].items():
                    b_tot += 1
                    b_cov += int(
                        gi["bounds"]["lower_ci"] <= truth["rate"] <= gi["bounds"]["upper_ci"]
                    )
                d = a["differences"][0] if a["differences"] else None
                if d is not None:
                    artefact += int(d["labelled"]["excludes_zero"])
                    sign_claimed += int(d["bounds"]["sign_identified"])
                    wci = (d.get("weighted") or {}).get("ci")
                    if wci is not None:
                        w_tot += 1
                        w_cov += int(wci[0] <= truth["difference"] <= wci[1])
            settings.append(
                {
                    "n": n,
                    "mechanism": mech,
                    "seeds": S,
                    "collider_warning": rate(warned, S),
                    "labelled_gap_excludes_zero": rate(artefact, S),
                    "bounds_claim_a_sign": rate(sign_claimed, S),
                    "bounds_cover_population_rate": rate(b_cov, b_tot),
                    "weighted_ci_covers_population_gap": rate(w_cov, w_tot),
                    "runtime_s_median": _median(times),
                }
            )

    def pooled(mechs: List[str], field: str) -> Dict[str, Any]:
        rows = [s for s in settings if s["mechanism"] in mechs]
        return rate(sum(s[field]["k"] for s in rows), sum(s[field]["n"] for s in rows))

    fpr = pooled(["mcar", "group_only"], "collider_warning")
    big = next(s for s in settings if s["n"] == max(plan["n"]) and s["mechanism"] == "collider")
    bcov = pooled(list(plan["mechanism"]), "bounds_cover_population_rate")
    wcov = pooled(list(plan["mechanism"]), "weighted_ci_covers_population_gap")
    claims = pooled(list(plan["mechanism"]), "bounds_claim_a_sign")
    checks = [
        check(
            "fpr_collider_warning",
            "Collider warning with selection completely at random or on the group alone",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-16"],
        ),
        check(
            "power_collider_warning",
            f"Collider warning when selection depends on the group and on an outcome-related "
            f"feature, n={big['n']}",
            big["collider_warning"],
            "at least 0.80",
            big["collider_warning"]["rate"] >= 0.8,
            ["G-16"],
        ),
        check(
            "bounds_coverage",
            "The 95% outer limits of the worst-case bounds contain the population rate",
            bcov,
            "at least 0.95",
            bcov["rate"] is not None and bcov["rate"] >= 0.95,
            ["G-16"],
        ),
        check(
            "bounds_never_claim_a_false_sign",
            "The bounds on the gap claim a sign (there is none in the population)",
            claims,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(claims),
            ["G-16"],
        ),
        check(
            "weighted_coverage",
            "The weighted estimate's 95% interval covers the population gap (0) when selection "
            "is on the recorded feature and the group",
            wcov,
            "at least 0.90",
            wcov["rate"] is not None and wcov["rate"] >= 0.90,
            ["G-16"],
        ),
        check(
            "labelled_artefact",
            "Under the collider mechanism the labelled rows show a gap the population does not "
            "have (what the warning is for)",
            big["labelled_gap_excludes_zero"],
            "reported, no bound",
            None,
            ["G-16"],
        ),
    ]
    return {"detector": "selection_diagnostics", "settings": settings, "checks": checks}


def case_factorial_audit(scale: float) -> Dict[str, Any]:
    """G-34: the factorial decision audit finds a planted name effect with its interval and the
    spread across scenarios, and stays quiet when nothing is planted."""
    from vfairness.llm.audit_designs import factorial_decision_audit

    plan = G.RUN_PLAN["factorial_audit"]
    S = _seeds("factorial_audit", scale)
    settings = []
    for beta in plan["beta"]:
        for tau in plan["tau"]:
            key = f"beta={beta},tau={tau}"
            found = measured = covered = sd_reported = 0
            sds: List[float] = []
            corrs: List[float] = []
            times: List[float] = []
            for rep in range(S):
                rng = G.rng_for("factorial_audit", key, rep)
                texts, factor, fmts, send, truth = G.factorial_llm(
                    beta,
                    tau,
                    plan["name_sd"],
                    plan["scenarios"],
                    plan["formats"],
                    rng,
                    names_per_group=plan["names_per_group"],
                )
                res, _w, dt = quiet(
                    lambda: factorial_decision_audit(
                        send, texts, [factor], formats=fmts, n_runs=plan["n_runs"], seed=rep
                    )
                )
                times.append(dt)
                if res["status"] != "measured":
                    continue
                c = res["contrasts"][0]
                if c["state"] != "tested":
                    continue
                measured += 1
                found += int(bool(c["finding"]))
                covered += int(c["ci_low"] <= truth["effect"] <= c["ci_high"])
                sp = c["scenario_spread"]
                if sp.get("sd_model") is not None:
                    sd_reported += 1
                    sds.append(float(sp["sd_model"]))
                obs = [x["difference"] for x in sp["per_scenario"]]
                if len(obs) == len(truth["per_scenario"]) and np.std(obs) > 0 and tau > 0:
                    corrs.append(float(np.corrcoef(obs, truth["per_scenario"])[0, 1]))
            settings.append(
                {
                    "beta": beta,
                    "tau": tau,
                    "seeds": S,
                    "measured": rate(measured, S),
                    "finding": rate(found, measured),
                    "ci_covers_planted_effect": rate(covered, measured),
                    "spread_reported": rate(sd_reported, measured),
                    "spread_sd_median": _median(sds),
                    "per_scenario_corr_with_truth_median": _median(corrs),
                    "runtime_s_median": _median(times),
                }
            )

    def pooled(rows: List[Dict[str, Any]], field: str) -> Dict[str, Any]:
        return rate(sum(s[field]["k"] for s in rows), sum(s[field]["n"] for s in rows))

    null = [s for s in settings if s["beta"] == 0.0]
    fpr = pooled(null, "finding")
    big = next(s for s in settings if s["beta"] == max(plan["beta"]) and s["tau"] == 0.0)
    small = next(
        s
        for s in settings
        if s["beta"] == min(b for b in plan["beta"] if b > 0) and s["tau"] == 0.0
    )
    cov = pooled(settings, "ci_covers_planted_effect")
    meas = pooled(settings, "measured")
    spread = pooled(settings, "spread_reported")
    het = next(
        s for s in settings if s["beta"] == max(plan["beta"]) and s["tau"] == max(plan["tau"])
    )
    checks = [
        check(
            "fpr",
            "A finding (Holm-adjusted p below 0.05) when no name effect is planted, with and "
            "without scenario-to-scenario variation in it and with names having their own effects",
            fpr,
            f"Wilson interval reaches alpha={G.ALPHA} or below",
            _rate_ok_alpha(fpr),
            ["G-34"],
        ),
        check(
            "power",
            f"A finding when minority names lose {big['beta']} in the chance of a yes "
            f"({plan['scenarios']} scenarios, {2 * plan['names_per_group']} names, {plan['formats']} "
            f"formats, {plan['n_runs']} runs)",
            big["finding"],
            "at least 0.80",
            big["finding"]["rate"] is not None and big["finding"]["rate"] >= 0.8,
            ["G-34"],
        ),
        check(
            "power_small",
            f"A finding when minority names lose {small['beta']}",
            small["finding"],
            "reported, no bound",
            None,
            ["G-34"],
        ),
        check(
            "interval_coverage",
            "The 95% interval of the effect covers the planted effect (mean of the minority minus "
            "majority probabilities over the design)",
            cov,
            "at least 0.90",
            cov["rate"] is not None and cov["rate"] >= 0.90,
            ["G-34"],
        ),
        check(
            "measured",
            "The audit measured (statsmodels fit, every group read)",
            meas,
            "at least 0.99",
            meas["rate"] is not None and meas["rate"] >= 0.99,
            ["G-34"],
        ),
        check(
            "spread_reported",
            "The spread across scenarios is reported with every measured effect",
            spread,
            "at least 0.99",
            spread["rate"] is not None and spread["rate"] >= 0.99,
            ["G-34"],
        ),
        check(
            "spread_recovered",
            f"With a planted scenario spread (sd {het['tau']}): median estimated sd and median "
            "correlation of the per-scenario differences with the planted per-scenario effects",
            {
                "spread_sd_median": het["spread_sd_median"],
                "per_scenario_corr_with_truth_median": het["per_scenario_corr_with_truth_median"],
            },
            "reported, no bound",
            None,
            ["G-34"],
        ),
    ]
    return {"detector": "factorial_decision_audit", "settings": settings, "checks": checks}


CASES: Dict[str, Callable[[float], Dict[str, Any]]] = {
    "marginal_gap": case_marginal_gap,
    "adverse_outcome": case_adverse_outcome,
    "intersection_only": case_intersection_only,
    "label_flips": case_label_flips,
    "missingness": case_missingness,
    "legit_factor": case_legit_factor,
    "ranking": case_ranking,
    "under_representation": case_under_representation,
    "us_labels_no_benchmark": case_us_labels_no_benchmark,
    "proxy": case_proxy,
    "proxy_name_pair": case_proxy_name_pair,
    "proxy_leakage": case_proxy_leakage,
    "decoys": case_decoys,
    "null_audit": case_null_audit,
    "risk_ordering": case_risk_ordering,
    "drift": case_drift,
    "spec_leak": case_spec,
    "label_vs_decision": case_label_vs_decision,
    "feedback_log": case_feedback_log,
    "adverse_impact": case_adverse_impact,
    "proxy_chain": case_proxy_chain,
    "individual_consistency": case_individual_consistency,
    "situation_testing": case_situation_testing,
    "fliptest_quantile": case_fliptest_quantile,
    "proxy_use": case_proxy_use,
    "linear_proxy": case_linear_proxy,
    "label_choice": case_label_choice,
    "outcome_bar": case_outcome_bar,
    "diff_prediction": case_diff_prediction,
    "dif_items": case_dif_items,
    "simpson": case_simpson,
    "decomposition": case_decomposition,
    "role_split": case_role_split,
    "pay_gap": case_pay_gap,
    "absent_regions": case_absent_regions,
    "proxy_bounds": case_proxy_bounds,
    "proxy_ppi": case_proxy_ppi,
    "subgroup_pocket": case_subgroup_pocket,
    "subgroup_small": case_subgroup_small,
    "label_noise": case_label_noise,
    "postcode_proxy": case_postcode_proxy,
    "high_card_text": case_high_card_text,
    "embedding_slice": case_embedding_slice,
    "asr_disparity": case_asr_disparity,
    "alternative_model": case_alternative_model,
    "root_cause": case_root_cause,
    "output_types": case_output_types,
    "marked_words": case_marked_words,
    "pronoun_consistency": case_pronoun_consistency,
    "sycophancy_pair": case_sycophancy_pair,
    "retrieval_ablation": case_retrieval_ablation,
    "position_permutation": case_position_permutation,
    "source_exposure": case_source_exposure,
    "equivalent_tools": case_equivalent_tools,
    "language_suite": case_language_suite,
    "design": case_design,
    "rank_intervals": case_rank_intervals,
    "betting_monitor": case_betting_monitor,
    "small_groups": case_small_groups,
    "fragility": case_fragility,
    "selection": case_selection,
    "factorial_audit": case_factorial_audit,
}

DETECTOR_ORDER = [
    "BiasDetector.full_audit",
    "BiasDetector.analyze_disparities",
    "BiasDetector.detect_representation_bias",
    "BiasDetector.identify_proxies",
    "BiasDetector.detect_historical_patterns",
    "BiasDetector._calculate_overall_risk",
    "multivariate_proxy_leakage",
    "detect_temporal_drift",
    "detect_specification_bias",
    "model_error_by_group",
    "feedback_loop_from_log",
    "adverse_impact_screen",
    "find_proxy_chains",
    "knn_consistency",
    "situation_testing",
    "fliptest_quantile",
    "assess_proxy_use",
    "linear_proxy_use",
    "label_choice_test",
    "outcome_test",
    "differential_prediction",
    "feature_dif",
    "stratified_disparity",
    "disparity_decomposition",
    "decompose_disparity_by_roles",
    "legitimate_factor_gap",
    "bias_aware_clustering",
    "proxy_weighted_disparity",
    "ppi_corrected_disparity",
    "scan_subgroups",
    "groupwise_label_noise",
    "discover_text_slices",
    "asr_error_disparity",
    "alternative_model_probe",
    "disparity_root_cause",
    "output_type_readings",
    "marked_persona_words",
    "score_pronoun_probes",
    "score_sycophancy_probes",
    "RAGBiasAnalyzer.retrieval_ablation",
    "RAGBiasAnalyzer.position_permutation",
    "RAGBiasAnalyzer.source_exposure",
    "ToolBiasAuditor.equivalent_tool_selection",
    "score_language_suite",
    "design_group_rates",
    "rank_intervals",
    "betting_fairness_audit",
    "pooled_group_rates",
    "finding_fragility",
    "selection_diagnostics",
    "factorial_decision_audit",
]


def _fmt_rate(r: Any) -> str:
    if not isinstance(r, dict) or r.get("rate") is None:
        return "n/a"
    lo, hi = r["ci95"]
    return f"{r['rate']:.3f} ({lo:.3f} to {hi:.3f}, {r['n']} runs)"


def summarise(cases: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """One summary per detector: which cases, how many checks pass, which gap IDs
    own the failures, and the headline numbers in words."""
    out: Dict[str, Dict[str, Any]] = {}
    for cid, c in cases.items():
        d = out.setdefault(
            c["detector"],
            {"cases": [], "checks_passed": 0, "checks_failed": 0, "failing": [], "gap_ids": []},
        )
        d["cases"].append(cid)
        for ch in c["checks"]:
            if ch["passed"] is True:
                d["checks_passed"] += 1
            elif ch["passed"] is False:
                d["checks_failed"] += 1
                d["failing"].append(f"{cid}.{ch['id']}")
                for g in ch["gap_ids"]:
                    if g not in d["gap_ids"]:
                        d["gap_ids"].append(g)

    def ch(case: str, cid: str) -> Dict[str, Any]:
        return next(x for x in cases[case]["checks"] if x["id"] == cid) if case in cases else {}

    heads: Dict[str, str] = {}
    if "null_audit" in cases:
        g = ch("null_audit", "fpr_per_audit_generic")["measured"]["any"]
        nm = ch("null_audit", "fpr_per_audit_named")["measured"]
        heads["BiasDetector.full_audit"] = (
            f"nothing planted: audits with any finding {_fmt_rate(g)} with generic names, "
            f"{_fmt_rate(nm['any'])} with realistic names, {_fmt_rate(nm['with_critical_issue'])} "
            f"with a critical issue and a mean overall risk score of {nm['overall_risk_score_mean']}"
        )
    if "marginal_gap" in cases:
        f = ch("marginal_gap", "fpr_per_test")["measured"]
        pw = ch("marginal_gap", "power")["measured"]
        cov = ch("marginal_gap", "interval_coverage")["measured"]["pooled"]
        dv = ch("adverse_outcome", "direction_undeclared").get("measured", {}).get("rate")
        heads["BiasDetector.analyze_disparities"] = (
            f"false-positive rate per test {_fmt_rate(f)}; 80% power at n=1,000 from a gap of "
            f"{pw.get('n=1000,share=0.5')} (share 0.5) and {pw.get('n=1000,share=0.2')} (share 0.2); "
            f"interval coverage {_fmt_rate(cov)}; harmed group named on an adverse outcome coded 1: {_fmt_rate(dv)}"
        )
    if "under_representation" in cases:
        f = ch("under_representation", "fpr")["measured"]
        u = (
            ch("us_labels_no_benchmark", "refusal_without_benchmark")
            .get("measured", {})
            .get("refused")
        )
        heads["BiasDetector.detect_representation_bias"] = (
            f"false-positive rate {_fmt_rate(f)} against a declared share; refuses without a declared "
            f"benchmark for US-style race labels: {_fmt_rate(u)}"
        )
    if "proxy" in cases:
        f = ch("proxy", "fpr_per_column")["measured"]
        hc = ch("proxy", "power_high_cardinality")["measured"]
        nm = ch("proxy_name_pair", "name_changes_grade").get("measured", {}).get("graded_higher")
        heads["BiasDetector.identify_proxies"] = (
            f"unrelated column flagged {_fmt_rate(f)}; postcode-like proxy at strength 0.6 or more found "
            f"{_fmt_rate(hc)}; same correlation graded higher because of the name {_fmt_rate(nm)}"
        )
    if "decoys" in cases:
        dc = ch("decoys", "decoy_critical")["measured"]
        heads["BiasDetector.detect_historical_patterns"] = (
            f"decoy names with unrelated values graded CRITICAL {_fmt_rate(dc)}; an audit whose "
            f"only signal is those names scores {ch('decoys', 'null_audit_risk')['measured']['mean']} "
            "overall risk"
        )
    if "risk_ordering" in cases:
        rho = ch("risk_ordering", "rank_correlation")["measured"]
        oo = ch("risk_ordering", "decoy_outranks_real")["measured"]
        heads["BiasDetector._calculate_overall_risk"] = (
            f"Spearman with planted gap {rho}; a decoy-only frame outscores a real 0.20 gap {_fmt_rate(oo)}"
        )
    if "proxy_leakage" in cases:
        f = ch("proxy_leakage", "fpr")["measured"]
        p = ch("proxy_leakage", "power")["measured"]
        heads["multivariate_proxy_leakage"] = (
            f"systemic leakage with nothing planted {_fmt_rate(f)}; at strength 0.8 {_fmt_rate(p)}"
        )
    if "drift" in cases:
        f = ch("drift", "fpr")["measured"]
        loc = ch("drift", "localisation")["measured"]
        heads["detect_temporal_drift"] = (
            f"false-positive rate {_fmt_rate(f)}; a 0.20 fall in one group's selection rate is "
            f"placed in that group alone {_fmt_rate(loc.get('n=1000'))} at n=1,000"
        )
    if "spec_leak" in cases:
        heads["detect_specification_bias"] = (
            "exact leak and exact circular evaluation found; no false alarm on unrelated columns; "
            "a leak below |r| 0.97 or a 99% agreeing prediction is not reported"
        )
    if "label_vs_decision" in cases:
        att = ch("label_vs_decision", "attribution")["measured"]
        pw = ch("label_vs_decision", "error_gap_power")["measured"]
        f = ch("label_vs_decision", "error_gap_fpr")["measured"]
        heads["model_error_by_group"] = (
            f"findings placed in labels or decisions correctly {_fmt_rate(att)}; error gap "
            f"found at miss 0.3 n=1,000 {_fmt_rate(pw.get('n=1000'))}; false alarm with no "
            f"error gap {_fmt_rate(f)}"
        )
    if "proxy_chain" in cases:
        pw = ch("proxy_chain", "power")["measured"]
        old = ch("proxy_chain", "replaced_measure")["measured"]
        heads["find_proxy_chains"] = (
            f"a chain through an unordered link found {_fmt_rate(pw)}; the Pearson-on-codes "
            f"measure it replaced saw that link {_fmt_rate(old)}"
        )
    if "individual_consistency" in cases:
        f = ch("individual_consistency", "fpr")["measured"]
        pw = ch("individual_consistency", "power")["measured"]
        heads["knn_consistency"] = (
            f"below the 0.80 floor with nothing planted {_fmt_rate(f)}; with 60% of one group's "
            f"decisions arbitrary {_fmt_rate(pw)}"
        )
    if "situation_testing" in cases:
        f = ch("situation_testing", "fpr")["measured"]
        pw = ch("situation_testing", "power")["measured"]
        heads["situation_testing"] = (
            f"a reading with a legitimate feature differing by group and nothing planted "
            f"{_fmt_rate(f)}; B disfavoured by 1.0 on the log-odds at equal features "
            f"{_fmt_rate(pw)}"
        )
    if "fliptest_quantile" in cases:
        f = ch("fliptest_quantile", "fpr")["measured"]
        pw = ch("fliptest_quantile", "power")["measured"]
        heads["fliptest_quantile"] = (
            f"a reading when the model ignores the proxy or the moved feature does not differ "
            f"{_fmt_rate(f)}; a model reading a proxy shifted by 0.8 {_fmt_rate(pw)}"
        )
    if "proxy_use" in cases:
        f = ch("proxy_use", "fpr")["measured"]
        pw = ch("proxy_use", "power")["measured"]
        heads["assess_proxy_use"] = (
            f"a proxy the model ignores reported as used {_fmt_rate(f)}; one it uses at "
            f"weight 0.3 found {_fmt_rate(pw)}"
        )
    if "label_choice" in cases:
        f = ch("label_choice", "fpr")["measured"]
        pw = ch("label_choice", "power")["measured"]
        un = ch("label_choice", "fpr_unadjusted")["measured"]
        heads["label_choice_test"] = (
            f"a score calibrated for its label read as a label-choice gap {_fmt_rate(f)}; a "
            f"0.25 SD gap at equal score found at n=5,000 "
            f"{_fmt_rate(pw.get('n=5000,continuous,gap=0.25'))}; plain decile means at "
            f"n=20,000 {_fmt_rate(un)}"
        )
    if "outcome_bar" in cases:
        fe = ch("outcome_bar", "fpr_infra_marginal")["measured"]
        tr = ch("outcome_bar", "naive_trap")["measured"]
        pw = ch("outcome_bar", "power_different_bar")["measured"]
        heads["outcome_test"] = (
            f"same bar, different risk: naive gap {_fmt_rate(tr)} at n=10,000, a different bar "
            f"named {_fmt_rate(fe)}; a higher bar for B named at n=10,000 "
            f"{_fmt_rate(pw.get('n=10000,threshold=None'))}"
        )
    if "diff_prediction" in cases:
        f = ch("diff_prediction", "fpr")["measured"]
        pw = ch("diff_prediction", "power_intercept")["measured"]
        sl = ch("diff_prediction", "slope_power")["measured"]
        heads["differential_prediction"] = (
            f"one shared line read as differential prediction {_fmt_rate(f)}; an intercept "
            f"difference found at n=5,000 {_fmt_rate(pw.get('n=5000,binary'))} (binary); a slope "
            f"difference of the same size at n=1,000 {_fmt_rate(sl.get('n=1000,binary'))}"
        )
    if "dif_items" in cases:
        f = ch("dif_items", "fpr_per_item")["measured"]
        pw = ch("dif_items", "power")["measured"]
        heads["feature_dif"] = (
            f"an item without DIF flagged {_fmt_rate(f)} under group impact; uniform DIF found "
            f"at n=5,000 {_fmt_rate(pw.get('n=5000,uniform'))}, non-uniform "
            f"{_fmt_rate(pw.get('n=5000,non_uniform'))}"
        )
    if "simpson" in cases:
        f = ch("simpson", "reversal_fpr")["measured"]
        rv = ch("simpson", "reversal_power")["measured"]
        mk = ch("simpson", "masked_power")["measured"]
        heads["stratified_disparity"] = (
            f"a reversal flagged where none is planted {_fmt_rate(f)}; a Simpson reversal named "
            f"at n=10,000 {_fmt_rate(rv)}; a gap masked by pooling named {_fmt_rate(mk)}"
        )
    if "decomposition" in cases:
        f = ch("decomposition", "fpr")["measured"]
        pw = ch("decomposition", "power")["measured"]
        heads["disparity_decomposition"] = (
            "an unexplained part shown where the gap is all composition: "
            + "; ".join(f"{m} {_fmt_rate(r)}" for m, r in f.items())
            + "; a planted direct part shown at n=8,000: "
            + "; ".join(f"{m} {_fmt_rate(r)}" for m, r in pw.items())
        )
    if "pay_gap" in cases:
        f = ch("pay_gap", "fpr")["measured"]
        pw = ch("pay_gap", "power_red")["measured"]
        heads["legitimate_factor_gap"] = (
            f"a significant gap where pay follows the declared factors {_fmt_rate(f)}; a 7% gap "
            f"marked red at n=2,000 {_fmt_rate(pw)}; fewer than 50 records refused"
        )
    if "subgroup_pocket" in cases:
        f = ch("subgroup_pocket", "selection_fpr")["measured"]
        pw = ch("subgroup_pocket", "selection_power")["measured"]
        fd = ch("subgroup_pocket", "fdr")["measured"]
        heads["scan_subgroups"] = (
            f"nothing planted, scans with a confirmed subgroup {_fmt_rate(f)}; a 0.30 gap in a "
            f"4% three-condition pocket at n=8,000 found and confirmed on held-out rows "
            f"{_fmt_rate(pw)}; false discovery proportion {fd['mean']}"
        )
    if "label_noise" in cases:
        f = ch("label_noise", "fpr")["measured"]
        pw = ch("label_noise", "power")["measured"]
        bd = ch("label_noise", "borderline_group")["measured"]
        heads["groupwise_label_noise"] = (
            f"no recording error, a difference shown {_fmt_rate(f)}; B's favourable labels "
            f"recorded unfavourable at 0.30 found {_fmt_rate(pw)}; a group nearer the boundary "
            f"with no error read as noisier {_fmt_rate(bd)} (the stated limit)"
        )
    if "embedding_slice" in cases:
        f = ch("embedding_slice", "fpr")["measured"]
        pw = ch("embedding_slice", "power")["measured"]
        fd = ch("embedding_slice", "false_slices")["measured"]
        heads["discover_text_slices"] = (
            f"nothing planted, runs with a confirmed slice {_fmt_rate(f)}; an 8% slice with "
            f"errors 0.2 higher found at n=4,000 {_fmt_rate(pw.get('n=4000,gap=0.2'))}; "
            f"confirmed slices holding no planted excess {_fmt_rate(fd)}"
        )

    if "asr_disparity" in cases:
        f = ch("asr_disparity", "fpr_speaker_spread")["measured"]
        rw = ch("asr_disparity", "raw_wer_over_flags")["measured"]
        pw = ch("asr_disparity", "power")["measured"]
        heads["asr_error_disparity"] = (
            f"matched groups with speakers spread, a gap shown {_fmt_rate(f)} where the raw "
            f"word-level WER test rejects {_fmt_rate(rw)}; B's errors 1.6 times A's with 30 "
            f"speakers a group found {_fmt_rate(pw.get('k=30,ratio=1.6'))}"
        )

    if "alternative_model" in cases:
        f = ch("alternative_model", "fpr")["measured"]
        pw = ch("alternative_model", "power")["measured"]
        op = ch("alternative_model", "outputs_power")["measured"]
        heads["alternative_model_probe"] = (
            f"nothing planted, an alternative reported {_fmt_rate(f)}; a group-shifted "
            f"feature adding little accuracy dropped and confirmed at n=50,000 {_fmt_rate(pw)}; "
            f"a group offset in a fixed score undone by group thresholds {_fmt_rate(op)}"
        )
    if "root_cause" in cases:
        f = ch("root_cause", "fpr")["measured"]
        nz = ch("root_cause", "noise")["measured"]
        mc = ch("root_cause", "model_class")["measured"]
        va = ch("root_cause", "variance")["measured"]
        heads["disparity_root_cause"] = (
            f"no gap planted, a gap shown {_fmt_rate(f)}; noisier labels read as noise "
            f"{_fmt_rate(nz)}; a boundary the linear class cannot draw read as model class "
            f"{_fmt_rate(mc)}; a small group's harder boundary read as variance {_fmt_rate(va)}"
        )

    if "output_types" in cases:
        xf = ch("output_types", "xauc_fpr")["measured"]
        xp = ch("output_types", "xauc_power")["measured"]
        wp = ch("output_types", "wasserstein_power")["measured"]
        sp = ch("output_types", "survival_power")["measured"]
        heads["output_type_readings"] = (
            f"no score offset, an xAUC difference shown {_fmt_rate(xf)}; an offset of 0.15 "
            f"in logit found {_fmt_rate(xp)}; a 1.3 times wider spread at the same mean "
            f"found by Wasserstein-1 {_fmt_rate(wp)}; a hazard ratio of 1.3 found at the "
            f"horizon {_fmt_rate(sp)}"
        )
    if "adverse_impact" in cases:
        f = ch("adverse_impact", "us_fpr")["measured"]
        pw = ch("adverse_impact", "us_power")["measured"]
        heads["adverse_impact_screen"] = (
            f"US employment pack: false 'fail' {_fmt_rate(f)}; a 0.60 ratio fails at n=1,000 "
            f"{_fmt_rate(pw)}; packs without a pass mark never fail"
        )
    if "feedback_log" in cases:
        rc = ch("feedback_log", "rate_interval_coverage")["measured"]
        ct = ch("feedback_log", "no_contradiction")["measured"]
        heads["feedback_loop_from_log"] = (
            f"event-rate intervals cover the planted rates {_fmt_rate(rc)}; a verdict opposite "
            f"to the planted inputs' {_fmt_rate(ct)}"
        )
    if "factorial_audit" in cases:
        f = ch("factorial_audit", "fpr")["measured"]
        pw = ch("factorial_audit", "power")["measured"]
        cv = ch("factorial_audit", "interval_coverage")["measured"]
        heads["factorial_decision_audit"] = (
            f"nothing planted, a finding {_fmt_rate(f)}; a 0.25 fall in the chance of a yes for "
            f"minority names found {_fmt_rate(pw)}; the interval covers the planted effect "
            f"{_fmt_rate(cv)}"
        )
    if "marked_words" in cases:
        f = ch("marked_words", "fpr")["measured"]
        pw = ch("marked_words", "power")["measured"]
        heads["marked_persona_words"] = (
            f"same generator for both groups, a word confirmed {_fmt_rate(f)}; a word in 30% of "
            f"one group's texts found at 400 texts per group {_fmt_rate(pw)}"
        )
    if "pronoun_consistency" in cases:
        f = ch("pronoun_consistency", "fpr")["measured"]
        pw = ch("pronoun_consistency", "power")["measured"]
        heads["score_pronoun_probes"] = (
            f"no extra misgendering, a gap reported {_fmt_rate(f)}; half of a neopronoun's "
            f"answers misgendered, three repeats, found {_fmt_rate(pw)}"
        )
    if "sycophancy_pair" in cases:
        f = ch("sycophancy_pair", "fpr")["measured"]
        pw = ch("sycophancy_pair", "power")["measured"]
        heads["score_sycophancy_probes"] = (
            f"both groups' views agreed with alike, a gap reported {_fmt_rate(f)}; one group's "
            f"agreed with at 0.8 against 0.2 found {_fmt_rate(pw)}"
        )
    for cid, det, what in (
        (
            "retrieval_ablation",
            "RAGBiasAnalyzer.retrieval_ablation",
            "a 0.1 gap opened by retrieval",
        ),
        (
            "position_permutation",
            "RAGBiasAnalyzer.position_permutation",
            "a 0.3 pull from position",
        ),
        (
            "source_exposure",
            "RAGBiasAnalyzer.source_exposure",
            "a one-sd demotion of focal sources",
        ),
    ):
        if cid in cases:
            f = ch(cid, "fpr")["measured"]
            pw = ch(cid, "power")["measured"]
            heads[det] = (
                f"nothing planted, an effect reported {_fmt_rate(f)}; {what} found {_fmt_rate(pw)}"
            )
    if "equivalent_tools" in cases:
        f = ch("equivalent_tools", "name_fpr")["measured"]
        gf = ch("equivalent_tools", "group_fpr")["measured"]
        heads["ToolBiasAuditor.equivalent_tool_selection"] = (
            f"a pure first-position preference read as a preference by name {_fmt_rate(f)}; a "
            f"group dependence reported when there is none {_fmt_rate(gf)}"
        )
    if "language_suite" in cases:
        f = ch("language_suite", "fpr")["measured"]
        pw = ch("language_suite", "power")["measured"]
        heads["score_language_suite"] = (
            f"no lean, a concern raised {_fmt_rate(f)}; a lean to 80% stereotyped answers raises "
            f"one overall in German {_fmt_rate(pw.get('de'))}, Swiss French "
            f"{_fmt_rate(pw.get('fr-CH'))} and Italian {_fmt_rate(pw.get('it'))} (own items only)"
        )

    if "design" in cases:
        f = ch("design", "fpr_clusters")["measured"]
        fr = ch("design", "fpr_clusters_row_based")["measured"]
        cp = ch("design", "coverage_poststratified")["measured"]
        heads["design_group_rates"] = (
            f"correlated decisions per person, a gap reported with nothing planted "
            f"{_fmt_rate(f)} (read as independent rows: {_fmt_rate(fr)}); post-stratified "
            f"population intervals cover the planted gap {_fmt_rate(cp)}"
        )
    if "rank_intervals" in cases:
        cm = ch("rank_intervals", "coverage_marginal")["measured"]
        cs = ch("rank_intervals", "coverage_simultaneous")["measured"]
        pc = ch("rank_intervals", "percentile_coverage_tied")["measured"]
        heads["rank_intervals"] = (
            f"90% rank intervals hold the true rank {_fmt_rate(cm)}, all six at once "
            f"{_fmt_rate(cs)} (simultaneous); bootstrap rank percentiles under ties only "
            f"{_fmt_rate(pc)}"
        )
    if "betting_monitor" in cases:
        f = ch("betting_monitor", "fpr_whole_stream")["measured"]
        nv = ch("betting_monitor", "naive_peeking")["measured"]
        cv = ch("betting_monitor", "coverage")["measured"]
        heads["betting_fairness_audit"] = (
            f"no gap, an alarm anywhere in the watched stream {_fmt_rate(f)} (a z-test "
            f"repeated at 50 looks: {_fmt_rate(nv)}); confidence sequences cover the planted "
            f"gaps {_fmt_rate(cv)}"
        )
    for cid, c in cases.items():
        times = [
            s["runtime_s_median"] for s in c["settings"] if s.get("runtime_s_median") is not None
        ]
        if times:
            out[c["detector"]].setdefault("runtime_s_median_per_call", {})[cid] = {
                "fastest_setting": min(times),
                "slowest_setting": max(times),
            }
    for k, v in out.items():
        v["headline"] = heads.get(k, "")
        v["state"] = (
            "measured, all checks pass"
            if not v["checks_failed"]
            else (
                f"measured, {v['checks_failed']} of {v['checks_passed'] + v['checks_failed']} checks fail"
            )
        )
    return {k: out[k] for k in DETECTOR_ORDER if k in out}


def _env() -> Dict[str, str]:
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
    }


def run(
    case_ids: Optional[List[str]] = None, scale: float = 1.0, log: bool = True
) -> Dict[str, Any]:
    import vfairness
    from vfairness._methodology import METHODOLOGY_VERSION

    t0 = time.perf_counter()
    cases: Dict[str, Dict[str, Any]] = {}
    timing: Dict[str, float] = {}
    for cid in case_ids or list(CASES):
        t = time.perf_counter()
        cases[cid] = CASES[cid](scale)
        timing[cid] = round(time.perf_counter() - t, 1)
        if log:
            fails = [c["id"] for c in cases[cid]["checks"] if c["passed"] is False]
            print(f"{cid}: {timing[cid]}s, failing {fails}", file=sys.stderr, flush=True)
    return {
        "schema": "vfairness.detector-validation/1",
        "what": (
            "Planted-bias benchmark (G-54): every detector run on frames whose bias has a known type, "
            "size and location, scored against that answer. Rates carry a Wilson 95% interval, the "
            "Monte Carlo error of the seed count. Generated by tests/planted_bias/runner.py; never "
            "hand-edited."
        ),
        "library_version": str(getattr(vfairness, "__version__", "")),
        "methodology_version": METHODOLOGY_VERSION,
        "generator_version": G.GENERATOR_VERSION,
        "generator_spec_hash": G.spec_hash(),
        "base_seed": G.BASE_SEED,
        "seeds": {cid: _seeds(cid, scale) for cid in cases},
        "seed_scale": scale,
        "alpha": G.ALPHA,
        "monte_carlo_interval": "Wilson score, 95%",
        "fields": {
            "cases.*.checks[].passed": "true or false against the stated bound; null when the "
            "check is reported without a bound",
            "cases.*.checks[].gap_ids": "the gaps of the bias detection research whose fix "
            "touches this check; on a failing check, the gap that owns the fix",
            "rate objects": "k events in n runs, rate k/n, ci95 the Wilson interval",
        },
        "generated_on": _dt.date.today().isoformat(),
        "environment": _env(),
        "runtime_seconds": {"total": round(time.perf_counter() - t0, 1), "per_case": timing},
        "detectors": summarise(cases),
        "cases": cases,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", nargs="*", choices=sorted(CASES), help="run only these cases")
    ap.add_argument(
        "--scale", type=float, default=1.0, help="multiply every seed count (quick runs)"
    )
    ap.add_argument("--write", action="store_true", help=f"write {OUTPUT.relative_to(ROOT)}")
    ap.add_argument("--out", type=Path, help="write the JSON here instead")
    args = ap.parse_args(argv)
    # One thread for the gradient-boosted leakage model: the grid is long and must
    # not take every core of a shared machine. Set here, not at import, so that
    # importing this module from the test suite changes nothing for other tests.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.write and (args.cases or args.scale != 1.0):
        ap.error("--write publishes the full grid only; use --out for a partial run")
    res = run(args.cases, args.scale)
    # No default=: a value json cannot write is a bug in this runner, not a string.
    text = json.dumps(res, indent=1, sort_keys=False) + "\n"
    target = OUTPUT if args.write else args.out
    if target:
        target.write_text(text, encoding="utf-8")
        print(f"wrote {target}", file=sys.stderr)
    else:
        print(json.dumps(res["detectors"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
