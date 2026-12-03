"""G-01 and G-02: subgroup search beyond pairs, confirmed on held-out rows.

``scan_subgroups`` searches conjunctions of conditions to depth three, compares
each with the rest on one rate, and reports a subgroup as a finding only after
it was tested on rows the search never saw, with Benjamini-Yekutieli across the
tested rules (or a maximum-score permutation test when the data are too small
to split). Pulse's error-cohort table is computed by the same scan, unchanged.
"""

from __future__ import annotations

import hashlib
import math
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from vfairness.evaluation.vfairness_metrics._statistics import (
    benjamini_hochberg_correction,
    benjamini_yekutieli_correction,
)
from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection import BiasDetector, scan_subgroups
from vfairness.preprocessing.bias_detection import subgroups as sg


def _pocket(n: int, gap: float, seed: int) -> pd.DataFrame:
    """Selection rate 0.55, minus ``gap`` in the cell sex=F & eth=Y & region=s."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "sex": rng.choice(["F", "M"], n),
            "eth": rng.choice(["X", "Y"], n),
            "region": rng.choice(["n", "s", "e", "w"], n),
            "income": rng.normal(50, 10, n),
        }
    )
    cell = (df.sex == "F") & (df.eth == "Y") & (df.region == "s")
    df["approved"] = (rng.random(n) < np.where(cell, 0.55 - gap, 0.55)).astype(int)
    return df


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


# ------------------------------------------------------------ Benjamini-Yekutieli


def test_benjamini_yekutieli_matches_the_published_step_up():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    m = len(p)
    c_m = sum(1.0 / i for i in range(1, m + 1))
    order = np.argsort(p)
    want = np.empty(m)
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * m * c_m / rank)
        want[i] = min(running, 1.0)
    got = benjamini_yekutieli_correction(p, alpha=0.05)
    assert np.allclose(got.adjusted_p_values, want, rtol=1e-12, atol=0)
    assert got.method == "benjamini_yekutieli"
    bh = benjamini_hochberg_correction(p, alpha=0.05)
    # BY divides every threshold by c(m) > 1, so it is never less strict than BH.
    assert np.all(got.adjusted_p_values >= bh.adjusted_p_values - 1e-15)
    assert got.n_rejected == int(np.sum(want < 0.05)) == 1


def test_benjamini_yekutieli_leaves_untested_entries_out_of_the_family():
    with pytest.warns(UserWarning, match="NOT tested"):
        got = benjamini_yekutieli_correction(np.array([0.01, np.nan, 0.02]), alpha=0.05)
    # Family of two: c(2) = 1.5.
    assert math.isclose(got.adjusted_p_values[0], min(0.01 * 2 * 1.5 / 1, 0.02 * 2 * 1.5 / 2))
    assert math.isnan(got.adjusted_p_values[1])
    assert list(got.tested_mask) == [True, False, True]
    with pytest.raises(ConfigurationError):
        benjamini_yekutieli_correction(np.array([0.5, 1.2]))


# ------------------------------------------------------------------ search


def test_finds_a_three_condition_subgroup_that_no_pair_test_names():
    df = _pocket(6000, 0.30, seed=1)
    res = scan_subgroups(df, "approved", protected_attributes=["sex", "eth"], seed=3)
    assert res["status"] == "measured"
    rules = [f["rule"] for f in res["findings"]]
    assert "sex=F & eth=Y & region=s" in rules
    top = res["findings"][0]
    assert top["stage"] == "confirmed" and top["role"] == "discovered"
    # Measured on the held-out rows, not on the rows it was found on.
    assert top["estimated_on"] == "held_out_rows"
    assert top["search"]["n"] != top["n"] or top["search"]["rate"] != top["rate"]
    assert top["n"] + top["n_rest"] == res["confirmation"]["split"]["holdout_rows"]
    assert top["difference_ci"][1] < 0.0
    assert top["adjusted_pvalue"] < 0.05 and top["correction"] == "benjamini_yekutieli"


def test_nothing_planted_rarely_confirms_anything():
    hits = 0
    runs = 40
    for seed in range(runs):
        df = _pocket(2000, 0.0, seed=100 + seed)
        res = scan_subgroups(df, "approved", protected_attributes=["sex", "eth"], seed=seed)
        assert res["status"] == "measured"
        hits += int(res["n_confirmed"] > 0)
    # Under the global null the BY-controlled family has P(any) <= 0.05; at 40
    # runs the binomial 99.9th percentile of Bin(40, 0.05) is 7.
    assert hits <= 7


def test_selection_scan_reads_only_subgroups_that_include_a_protected_attribute():
    df = _pocket(4000, 0.3, seed=5)
    res = scan_subgroups(df, "approved", protected_attributes=["sex"], confirmation="none")
    assert res["require_protected"] is True
    assert res["subgroups"]
    assert all("sex" in s["protected_columns"] for s in res["subgroups"])
    err = scan_subgroups(
        df.assign(pred=df["approved"]),
        "approved",
        prediction="pred",
        rate="error",
        protected_attributes=["sex"],
        confirmation="none",
    )
    assert err["require_protected"] is False


def test_numeric_columns_are_read_in_quantile_bands():
    df = _pocket(3000, 0.0, seed=8)
    res = scan_subgroups(df, "approved", protected_attributes=["sex"], confirmation="none")
    assert "income" in res["numeric_bands"] and len(res["numeric_bands"]["income"]) == 5
    kinds = {
        p["kind"] for s in res["subgroups"] for p in s["predicates"] if p["column"] == "income"
    }
    assert kinds == {"band"}


def test_pruned_search_returns_the_exact_top_rules():
    """The optimistic bound never drops a rule the full enumeration would rank in."""
    rng = np.random.default_rng(4)
    n = 3000
    codes = [rng.integers(0, k, n) for k in (2, 3, 4, 3, 2)]
    # A rare harmful outcome (5%, 30% in one pocket), where the bound bites.
    harm = (rng.random(n) < np.where((codes[0] == 1) & (codes[2] == 3), 0.30, 0.05)).astype(float)
    kw = dict(
        max_depth=3, min_support=30, protected_idx=[], require_protected=False, max_slices=10**6
    )
    pruned = sg._search(codes, harm, top_k=5, exhaustive=False, **kw)
    full = sg._search(codes, harm, top_k=5, exhaustive=True, **kw)
    assert pruned["pruned_subtrees"] > 0
    assert pruned["n_slices_evaluated"] < full["n_slices_evaluated"]
    # Apply the same candidate rules to the full enumeration by hand: positive
    # score, more extreme than the slice it refines, and not the same rows.
    by_preds = {s.preds: s for s in full["candidates"]}
    eligible = [
        s
        for s in full["candidates"]
        if s.score > 0
        and (
            len(s.preds) == 1
            or (s.score > by_preds[s.preds[:-1]].score and s.n < by_preds[s.preds[:-1]].n)
        )
    ]
    want = sorted(eligible, key=lambda s: -s.score)[:5]
    assert len(want) == 5
    assert [s.preds for s in pruned["candidates"]] == [s.preds for s in want]
    # With a protected column first, only slices that include it qualify, and
    # the lattice beyond them is skipped without losing any.
    kw_p = {**kw, "protected_idx": [0], "require_protected": True}
    pruned_p = sg._search(codes, harm, top_k=5, exhaustive=False, **kw_p)
    want_p = sorted((s for s in eligible if s.preds[0][0] == 0), key=lambda s: -s.score)[:5]
    assert pruned_p["n_slices_evaluated"] < pruned["n_slices_evaluated"]
    assert [s.preds for s in pruned_p["candidates"]] == [s.preds for s in want_p]


def test_subtree_bound_is_an_upper_bound_on_every_inner_slice():
    rng = np.random.default_rng(9)
    total_n, total_h = 1000, 400
    for _ in range(300):
        n = int(rng.integers(40, 900))
        h = int(rng.integers(0, min(n, total_h) + 1))
        bound = sg._subtree_bound(h, n, total_h, total_n, 30)
        sizes = np.arange(30, n + 1)
        for m in sizes[:: max(1, len(sizes) // 40)]:
            for hh in range(max(0, h - (n - m)), min(h, m) + 1, max(1, m // 10)):
                z = sg._z_scores(np.array([hh], float), np.array([m], float), total_h, total_n)[0]
                assert z <= bound + 1e-9


# ------------------------------------------------------------------ the split


def _plan_holdout(strata, fraction, seed):
    """The platform's plan holdout draw, copied, to pin that the scan draws the same rows."""
    n = len(strata)
    rs = np.random.RandomState(seed)
    tie = rs.random_sample(n)
    start = rs.random_sample()
    _, codes = np.unique(np.asarray(strata, dtype=object).astype(str), return_inverse=True)
    order = np.lexsort((tie, codes))
    j = np.arange(n, dtype=np.float64)
    take = (np.floor((j + 1.0 + start) * fraction) - np.floor((j + start) * fraction)) >= 1.0
    return np.sort(order[take])


def test_split_echo_names_seed_fraction_and_the_held_out_rows():
    df = _pocket(2000, 0.2, seed=2)
    a = scan_subgroups(df, "approved", protected_attributes=["sex", "eth"], seed=11)
    b = scan_subgroups(df, "approved", protected_attributes=["sex", "eth"], seed=11)
    c = scan_subgroups(df, "approved", protected_attributes=["sex", "eth"], seed=12)
    ea, ec = a["confirmation"]["split"], c["confirmation"]["split"]
    assert ea == b["confirmation"]["split"]
    assert ea["seed"] == 11 and ea["fraction"] == 0.5 and ea["method"] == "stratified_systematic"
    assert ea["holdout_rows_sha256"] != ec["holdout_rows_sha256"]
    strata = [f"{y}\x1f{s}\x1f{e}" for y, s, e in zip(df.approved.astype(str), df.sex, df.eth)]
    rows = _plan_holdout(strata, 0.5, 11)
    want = hashlib.sha256(",".join(str(int(p)) for p in rows).encode("ascii")).hexdigest()
    assert ea["holdout_rows_sha256"] == want
    assert ea["holdout_rows"] == len(rows)
    # Stratified: each outcome keeps its share within one row per stratum.
    share = df.approved.iloc[rows].mean()
    assert abs(share - df.approved.mean()) < 0.01


def test_too_few_rows_to_split_is_could_not_check_and_names_the_permutation_route():
    df = _pocket(100, 0.2, seed=3)
    res = scan_subgroups(df, "approved", protected_attributes=["sex"])
    assert res["status"] == "could_not_check"
    assert "max_permutation" in res["reason"]
    assert res["findings"] == []


def test_max_permutation_gives_a_family_wise_p_value():
    planted = scan_subgroups(
        _pocket(1500, 0.35, seed=4),
        "approved",
        protected_attributes=["sex", "eth"],
        confirmation="max_permutation",
        n_permutations=99,
        seed=1,
    )
    null = scan_subgroups(
        _pocket(1500, 0.0, seed=4),
        "approved",
        protected_attributes=["sex", "eth"],
        confirmation="max_permutation",
        n_permutations=99,
        seed=1,
    )
    assert planted["confirmation"]["family_wise_pvalue"] <= 0.02
    assert planted["findings"] and planted["findings"][0]["estimated_on"] == "all_rows"
    assert "biased upward" in planted["confirmation"]["winners_curse"]
    assert null["confirmation"]["family_wise_pvalue"] > 0.05
    assert null["n_confirmed"] == 0


# ------------------------------------------------------------------ declared


def test_declared_cross_is_tested_on_all_rows_with_joint_bounds():
    rng = np.random.default_rng(6)
    n = 4000
    df = pd.DataFrame({"sex": rng.choice(["F", "M"], n), "eth": rng.choice(["X", "Y"], n)})
    harmed = ((df.sex == "F") & (df.eth == "Y")) | ((df.sex == "M") & (df.eth == "X"))
    df["approved"] = (rng.random(n) < np.where(harmed, 0.4, 0.6)).astype(int)
    df["tiny"] = np.where(np.arange(n) < 10, "rare", "common")
    res = scan_subgroups(
        df,
        "approved",
        protected_attributes=["sex", "eth"],
        declared=[["sex", "eth"], {"sex": "F", "tiny": "rare"}],
        confirmation="none",
    )
    declared = {s["rule"]: s for s in res["subgroups"] if s["role"] == "declared"}
    assert declared["sex=F & eth=Y"]["stage"] == "confirmed"
    assert declared["sex=M & eth=X"]["stage"] == "confirmed"
    assert declared["sex=F & eth=X"]["stage"] == "not_confirmed"
    assert declared["sex=F & eth=Y"]["estimated_on"] == "all_rows"
    assert res["declared"]["family_size"] == 4
    excluded = res["declared"]["excluded_cells"]
    assert excluded and excluded[0]["n"] < 30 and "min_support" in excluded[0]["reason"]
    bounds = res["declared"]["simultaneous_bounds"][0]
    assert bounds["available"] and bounds["nGroups"] == 4


# ------------------------------------------------------------------ rates


def test_error_rates_are_read_against_the_favourable_label():
    # 8 rows per group; label 1 favourable.
    df = pd.DataFrame(
        {
            "g": ["a"] * 40 + ["b"] * 40,
            "label": ([1] * 20 + [0] * 20) * 2,
            "pred": [1] * 20 + [0] * 20 + [0] * 10 + [1] * 10 + [1] * 10 + [0] * 10,
        }
    )
    kw = dict(prediction="pred", features=["g"], min_support=10, confirmation="none")
    fnr = scan_subgroups(df, "label", rate="fnr", **kw)
    fpr = scan_subgroups(df, "label", rate="fpr", **kw)
    err = scan_subgroups(df, "label", rate="error", **kw)
    pick = lambda r, lv: next(s for s in r["subgroups"] if s["rule"] == f"g={lv}")  # noqa: E731
    # b: of its 20 favourable labels 10 are decided unfavourably.
    assert pick(fnr, "b")["rate"] == pytest.approx(0.5) and pick(fnr, "a")["rate"] == 0.0
    assert pick(fnr, "b")["n"] == 20
    assert pick(fpr, "b")["rate"] == pytest.approx(0.5) and pick(fpr, "a")["rate"] == 0.0
    assert pick(err, "b")["rate"] == pytest.approx(0.5) and pick(err, "a")["rate"] == 0.0


def test_refusals_say_why():
    df = _pocket(2000, 0.0, seed=1)
    with pytest.raises(ConfigurationError, match="pass both"):
        scan_subgroups(df, "approved", rate="error")
    with pytest.raises(ConfigurationError, match="rate"):
        scan_subgroups(df, "approved", rate="lift")
    with pytest.raises(ConfigurationError, match="not a column"):
        scan_subgroups(df, "approved", protected_attributes=["nope"])
    constant = scan_subgroups(df.assign(approved=1), "approved", protected_attributes=["sex"])
    assert constant["status"] == "could_not_check" and "same measured outcome" in constant["reason"]
    three = scan_subgroups(
        df.assign(approved=np.arange(len(df)) % 3), "approved", protected_attributes=["sex"]
    )
    assert three["status"] == "could_not_check" and three["findings"] == []
    no_protected = scan_subgroups(
        df, "approved", protected_attributes=["income"], features=["region"], max_levels=3
    )
    assert no_protected["status"] == "could_not_check"


# ------------------------------------------------------------------ BiasDetector


def test_full_audit_reports_confirmed_subgroups_in_their_own_family():
    df = _pocket(4000, 0.3, seed=7).rename(columns={"approved": "pred"})
    df["label"] = np.random.default_rng(0).integers(0, 2, len(df))
    det = BiasDetector(df, ["sex", "eth"], label_column="label", prediction_column="pred")
    rep = _quiet(lambda: det.full_audit())
    sub = rep.subgroups
    assert sub["status"] == "measured" and set(sub["scans"]) == {"selection", "error"}
    assert any(f["rule"] == "sex=F & eth=Y & region=s" for f in sub["findings"])
    assert sub["scans"]["selection"]["measured_in"] == "model decisions"
    tested = [s for s in sub["scans"]["selection"]["subgroups"] if s["role"] == "discovered"]
    assert tested and all(s["family_size"] == 10 for s in tested)
    assert all(s["correction"] == "benjamini_yekutieli" for s in tested)
    # Their own family on held-out rows: kept out of the ledger, whose audit
    # scope pools every tested row into one family, and out of modules_run.
    assert not any(r.get("kind") == "subgroup" for r in rep.test_ledger)
    assert "subgroups" not in rep.modules_run
    audit = _quiet(lambda: det.full_audit(correction_scope="audit"))
    pooled = [r for r in audit.test_ledger if r.get("pvalue") is not None]
    assert all(r["family_size"] == len(pooled) for r in pooled)
    assert (
        rep.metadata["run_manifest"]["thresholds"]["subgroups"]["correction"]
        == "benjamini_yekutieli"
    )
    assert any("sex=F & eth=Y & region=s" in line for line in rep.recommendations)
    assert "subgroups" in rep.to_dict()
    # Not a *_findings key: readers walking those expect lists of findings.
    assert not any(
        k.endswith("_findings") and isinstance(v, dict) for k, v in rep.to_dict().items()
    )


def test_full_audit_subgroups_switched_off_or_without_outcome_is_not_run():
    df = _pocket(1000, 0.0, seed=1)
    off = _quiet(
        lambda: BiasDetector(df, ["sex"], prediction_column="approved").full_audit(
            include_subgroups=False
        )
    )
    assert off.subgroups["status"] == "not_run"
    # Part of the disparity analysis: off with it.
    no_disp = _quiet(
        lambda: BiasDetector(df, ["sex"], prediction_column="approved").full_audit(
            include_disparities=False
        )
    )
    assert no_disp.subgroups["status"] == "not_run"
    none = _quiet(lambda: BiasDetector(df.drop(columns="approved"), ["sex"]).full_audit())
    assert none.subgroups["status"] == "not_run"


def test_declared_subgroups_reach_the_scan_from_full_audit():
    df = _pocket(3000, 0.3, seed=9)
    rep = _quiet(
        lambda: BiasDetector(df, ["sex", "eth"], prediction_column="approved").full_audit(
            declared_subgroups=[{"sex": "F", "eth": "Y", "region": "s"}]
        )
    )
    declared = [
        s for s in rep.subgroups["scans"]["selection"]["subgroups"] if s["role"] == "declared"
    ]
    assert len(declared) == 1 and declared[0]["stage"] == "confirmed"


# ------------------------------------------------------------------ Pulse


def _old_cohort_scan(work, y_pred, y_true, skip):
    """The Pulse depth-2 loop before G-01, kept here as the reference."""
    err = (np.asarray(y_pred) != np.asarray(y_true)).astype(float)
    baseline = float(err.mean())
    cand = []
    for c in work.columns:
        if str(c).lower() in skip:
            continue
        s = work[c].astype("string").fillna("missing")
        nu = int(s.nunique())
        if 2 <= nu <= 8:
            cand.append((nu, str(c)))
    cand.sort()
    features = [c for _nu, c in cand[:12]]
    arrays = {c: work[c].astype("string").fillna("missing").to_numpy() for c in features}
    found, seen = [], 0
    for f1, f2 in combinations(features, 2):
        a1, a2 = arrays[f1], arrays[f2]
        for l1 in pd.unique(a1):
            m1 = a1 == l1
            if int(m1.sum()) < 30:
                continue
            for l2 in pd.unique(a2):
                m_ = m1 & (a2 == l2)
                if int(m_.sum()) < 30:
                    continue
                seen += 1
                er = float(err[m_].mean())
                found.append(
                    {
                        "cohort": f"{f1}={l1} & {f2}={l2}",
                        "features": [f1, f2],
                        "n": int(m_.sum()),
                        "errorRate": er,
                        "baselineErrorRate": baseline,
                        "lift": er / baseline if baseline > 0 else None,
                    }
                )
    found.sort(key=lambda d: (d["errorRate"], d["n"]), reverse=True)
    return seen, found[:50]


def test_pulse_cohort_table_is_unchanged_and_the_confirmation_sits_beside_it():
    from vfairness.operations.pulse import run_pulse

    rng = np.random.default_rng(21)
    n = 900
    df = pd.DataFrame(
        {
            "sex": rng.choice(["F", "M"], n),
            "region": rng.choice(["north", "south", "east"], n),
            "tier": rng.choice(["a", "b", "c"], n),
            "label": rng.integers(0, 2, n),
        }
    )
    pocket = (df.region == "south") & (df.tier == "c")
    flip = (rng.random(n) < 0.1) | (pocket & (rng.random(n) < 0.5))
    df["prediction"] = np.where(flip, 1 - df.label, df.label)
    out = _quiet(lambda: run_pulse(df, {"protected_attributes": ["sex"]}))
    cohorts = out["data"]["cohorts"]
    seen, found = _old_cohort_scan(
        df.drop(columns=["label", "prediction"]), df.prediction, df.label, {"label", "prediction"}
    )
    assert cohorts["available"] is True
    assert cohorts["nCohortsSeen"] == seen
    assert cohorts["worst"] == found[:5]
    conf = cohorts["confirmation"]
    assert conf["available"] is True and conf["rate"] == "error"
    assert conf["correction"] == "benjamini_yekutieli" and conf["split"]["seed"] == 0
    assert any("region=south" in r["rule"] and "tier=c" in r["rule"] for r in conf["confirmed"])
    sel = cohorts["selectionScan"]
    assert sel["available"] is True and sel["rate"] == "selection"


def test_pulse_selection_scan_runs_without_ground_truth():
    from vfairness.operations.pulse import run_pulse

    rng = np.random.default_rng(22)
    n = 2400
    df = pd.DataFrame(
        {
            "sex": rng.choice(["F", "M"], n),
            "region": rng.choice(["north", "south", "east", "west"], n),
        }
    )
    p = np.where((df.sex == "F") & (df.region == "south"), 0.2, 0.6)
    df["prediction"] = (rng.random(n) < p).astype(int)
    out = _quiet(lambda: run_pulse(df, {"protected_attributes": ["sex"]}))
    cohorts = out["data"]["cohorts"]
    assert cohorts["available"] is False  # the error table still needs labels
    sel = cohorts["selectionScan"]
    assert sel["available"] is True
    assert sel["confirmed"] and sel["confirmed"][0]["rule"] == "sex=F & region=south"
    assert sel["confirmed"][0]["estimatedOn"] == "held_out_rows"


def test_pulse_cohort_ties_keep_the_old_order():
    """Cohorts with equal error rate and size are listed in the old loop's order."""
    from vfairness.operations.pulse import run_pulse

    rows = []
    rng = np.random.default_rng(23)
    for a in ("a1", "a2", "a3"):
        for b in ("b1", "b2", "b3"):
            for c in ("c1", "c2", "c3"):
                for k in range(40):
                    label = int(rng.integers(0, 2))
                    # Exactly 4 of every 40 rows of each cell are wrong, 2 per sex.
                    pred = 1 - label if k < 4 else label
                    sex = "F" if k % 2 == 0 else "M"
                    rows.append(
                        {"sex": sex, "a": a, "b": b, "c": c, "label": label, "prediction": pred}
                    )
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=1).reset_index(drop=True)
    out = _quiet(lambda: run_pulse(df, {"protected_attributes": ["sex"]}))
    cohorts = out["data"]["cohorts"]
    seen, found = _old_cohort_scan(
        df.drop(columns=["label", "prediction"]), df.prediction, df.label, {"label", "prediction"}
    )
    # Every cohort errs at exactly 0.1 and every (sex, x) cell holds 180 rows, so
    # only the enumeration order ranks them: the old loop lists all (sex, a)
    # cells first, a lattice would interleave (sex=F, b) before (sex=M, a).
    assert {d["errorRate"] for d in found} == {0.1}
    assert [d["n"] for d in found[:5]] == [180] * 5
    assert [d["features"] for d in found[:5]] == [["sex", "a"]] * 5
    assert cohorts["nCohortsSeen"] == seen
    assert cohorts["worst"] == found[:5]
