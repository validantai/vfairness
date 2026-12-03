"""G-10 (addition half): high-cardinality columns are screened by encoding, not
skipped, and undeclared attributes are recognised from names and values.

Every behaviour test here fails on the code before G-10: the postcode and the
surname were skipped as "not testable", the leakage test dropped them without a
word, and the audit had no ``undeclared_attribute_candidates``.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.evaluation.vfairness_metrics.discovery import detect_protected_attributes
from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection import (
    BiasDetector,
    identify_proxy_variables,
    multivariate_proxy_leakage,
)
from vfairness.preprocessing.bias_detection._encoding import (
    _feature_codes,
    _oof_encode,
    _target_encoding_screen,
)
from vfairness.preprocessing.protected_binning import (
    _postcode_prefix,
    _postcode_rollup_for_screen,
    _postcode_scheme,
)


def _groups(rng: np.random.Generator, n: int) -> np.ndarray:
    return np.where(rng.random(n) < 0.5, "A", "B")


def _swiss_postcode_frame(n: int, strength: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = _groups(rng, n)
    own = rng.random(n) < strength
    area = np.where(
        own,
        np.where(g == "B", rng.integers(0, 15, n), rng.integers(15, 30, n)),
        rng.integers(0, 30, n),
    )
    postcode = [f"{10 + 2 * a}{r:02d}" for a, r in zip(area, rng.integers(0, 100, n))]
    return pd.DataFrame({"group": g, "postcode": postcode, "noise": rng.normal(size=n)})


def _surname_frame(n: int, strength: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    g = _groups(rng, n)
    own = rng.random(n) < strength
    token = np.where(
        own,
        np.where(g == "B", rng.integers(0, 150, n), rng.integers(150, 300, n)),
        rng.integers(300, 450, n),
    )
    return pd.DataFrame(
        {
            "group": g,
            "surname": [f"sn{k:03d}x" for k in token],
            "customer_id": [f"C{k:05d}" for k in rng.integers(0, n // 2, n)],
        }
    )


def _screen(df: pd.DataFrame, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return identify_proxy_variables(df, ["group"], **kw)


# ── Postcode formats and roll-up levels ─────────────────────────────────────


@pytest.mark.parametrize(
    ("col", "values", "scheme"),
    [
        ("postcode", ["8001", "8400", "1201", "3011", "6900"], "ch"),
        ("npa", ["1201", "1003", "2000", "1700", "1950"], "ch"),
        ("plz", ["80331", "10115", "20095", "50667", "01067"], "de"),
        ("zip_code", ["02134", "94105", "10001", "60601", "2134"], "us"),
        ("home", ["SW1A 1AA", "M1 1AE", "B33 8TH", "CR2 6XH", "DN55 1PT"], "uk"),
        ("postcode", ["SW1A", "M1", "B33", "CR2", "DN55"], "uk"),
        ("account_code", ["004821", "731002", "550019", "120934", "998102"], "digits"),
    ],
)
def test_postcode_scheme_is_read_from_name_and_values(col, values, scheme):
    s = pd.Series(values * 20)
    found = _postcode_scheme(col, s)
    assert found is not None and found[0] == scheme


@pytest.mark.parametrize(
    ("col", "values"),
    [
        ("customer_id", ["C00012", "C99812", "A00001"]),  # alphanumeric identifier
        ("comment", ["fine", "late payment", "ok"]),  # free text
        ("amount", ["12", "1500", "7"]),  # digits of mixed length, no postcode name
    ],
)
def test_non_postcodes_are_not_read_as_postcodes(col, values):
    assert _postcode_scheme(col, pd.Series(values * 20)) is None


def test_prefix_levels_are_the_real_units():
    ch = _postcode_prefix(pd.Series(["8001", "CH-8400", "x"]), "ch", 2)
    assert ch.tolist()[:2] == ["80", "84"] and pd.isna(ch.iloc[2])
    de = _postcode_prefix(pd.Series(["80331", "D-01067"]), "de", 2)
    assert de.tolist() == ["80", "01"]
    us = _postcode_prefix(pd.Series(["2134", "94105"]), "us", 3)
    assert us.tolist() == ["021", "941"]  # a ZIP stored as a number lost its zero
    uk_d = _postcode_prefix(pd.Series(["SW1A 1AA", "m1 1ae", "B33 8TH"]), "uk", "district")
    uk_a = _postcode_prefix(pd.Series(["SW1A 1AA", "m1 1ae", "B33 8TH"]), "uk", "area")
    assert uk_d.tolist() == ["SW1A", "M1", "B33"]
    assert uk_a.tolist() == ["SW", "M", "B"]


def test_rollup_picks_the_finest_level_within_the_cap():
    df = _swiss_postcode_frame(3000, 0.0, 1)
    roll = _postcode_rollup_for_screen("postcode", df["postcode"], 50)
    assert roll["scheme"] == "ch" and roll["fits"]
    assert roll["levels_before"] > 50 and roll["levels_after"] <= 30
    assert "first 2 digits" in roll["level"]
    # With a cap below 30 areas the first digit (postal district) is used.
    coarse = _postcode_rollup_for_screen("postcode", df["postcode"], 8)
    assert "first digit" in coarse["level"] and coarse["levels_after"] <= 8


# ── identify_proxy_variables ────────────────────────────────────────────────


def test_string_postcode_proxy_is_screened_and_flagged_instead_of_skipped():
    df = _swiss_postcode_frame(3000, 0.6, 2)
    res = _screen(df)
    hit = {r.feature: r for r in res}
    assert "postcode" in hit, "the postcode proxy was not screened"
    r = hit["postcode"]
    assert r.evidence_kind == "measured_association"
    assert r.adjusted_pvalue is not None and r.adjusted_pvalue < 0.05
    assert r.evidence["encoding"]["method"] == "prefix_rollup"
    assert r.evidence["encoding"]["scheme"] == "ch"
    row = next(x for x in res.test_ledger if x["outcome"] == "postcode")
    assert row["status"] == "finding"
    assert "first 2 digits" in row["test"]
    assert "noise" not in hit


def test_skip_mode_keeps_the_behaviour_before_g10():
    df = _swiss_postcode_frame(3000, 0.6, 2)
    res = _screen(df, high_cardinality="skip")
    assert "postcode" not in {r.feature for r in res}
    row = next(x for x in res.test_ledger if x["outcome"] == "postcode")
    assert row["status"] == "not_testable"


def test_unknown_high_cardinality_mode_is_refused():
    df = _swiss_postcode_frame(300, 0.0, 3)
    with pytest.raises(ConfigurationError):
        identify_proxy_variables(df, ["group"], high_cardinality="drop")
    with pytest.raises(ConfigurationError):
        multivariate_proxy_leakage(df, ["group"], high_cardinality="drop")


def test_surname_proxy_is_found_by_out_of_fold_target_encoding():
    df = _surname_frame(2000, 0.8, 4)
    res = _screen(df)
    hit = {r.feature: r for r in res}
    assert "surname" in hit
    r = hit["surname"]
    assert r.evidence["encoding"]["method"] == "oof_target_encoding"
    assert r.evidence["encoding"]["auc"] > 0.75
    # Somers' D is 2 AUC - 1, on the screen's association scale.
    assert abs(r.correlation - (2 * r.evidence["encoding"]["auc"] - 1)) < 1e-9
    assert r.adjusted_pvalue < 0.05
    assert "customer_id" not in hit


@pytest.mark.parametrize("seed", [5, 6, 7])
def test_random_identifiers_stay_quiet(seed):
    rng = np.random.default_rng(seed)
    n = 2000
    df = pd.DataFrame(
        {
            "group": _groups(rng, n),
            "customer_id": [f"C{k:05d}" for k in rng.integers(0, 900, n)],
            "unique_id": [f"U{k:07d}" for k in rng.permutation(n)],
            "ref_number": [f"{k:06d}" for k in rng.integers(0, 1_000_000, n)],
        }
    )
    res = _screen(df)
    assert [r.feature for r in res] == []
    rows = {x["outcome"]: x for x in res.test_ledger}
    # A repeated identifier, and a numeric code rolled up by its first digits,
    # are screened and read clean.
    for c in ("customer_id", "ref_number"):
        assert rows[c]["status"] == "clean", rows[c]
    # A value seen once is scored with the prior, so an identifier unique on
    # (almost) every row carries no information the encoding could test: it is
    # not testable, never clean and never a perfect association (G2-R re-audit,
    # 2026-12-01: "clean" there was 0 by construction).
    assert rows["unique_id"]["status"] == "not_testable", rows["unique_id"]
    assert "occurs more than once" in rows["unique_id"]["reason"]


def test_the_screen_returns_no_column_values():
    df = _surname_frame(1500, 0.8, 8)
    df["postcode"] = _swiss_postcode_frame(1500, 0.6, 8)["postcode"]
    res = _screen(df)
    blob = json.dumps([r.to_dict() for r in res], default=str) + json.dumps(
        res.test_ledger, default=str
    )
    for value in list(df["surname"].unique()[:50]) + list(df["postcode"].unique()[:50]):
        assert f'"{value}"' not in blob


def test_oof_encoding_never_sees_its_own_row():
    # Every level is unique, so a held-out row's level is never in its training
    # fold: every score is the training prior and the AUC is exactly chance.
    n = 400
    codes = _feature_codes(pd.Series([f"id{i}" for i in range(n)]))
    labels = np.array([0, 1] * (n // 2))
    folds = [(np.setdiff1d(np.arange(n), te), te) for te in np.array_split(np.arange(n), 4)]
    enc = _oof_encode(codes, labels, 2, folds)
    centred = _oof_encode(codes, labels, 2, folds, centred=True)
    for tr, te in folds:
        prior = np.bincount(labels[tr], minlength=2) / len(tr)
        assert np.allclose(enc[te], prior)
        assert np.allclose(centred[te], 0.0)
    screen = _target_encoding_screen(
        pd.Series([f"id{i}" for i in range(n)]), pd.Series(labels), attr_nominal=True
    )
    # The screen does not publish that chance AUC as a measurement (G2-R, 2026-12-01).
    assert screen["auc"] is None and np.isnan(screen["value"])
    assert screen["repeated_level_share"] == 0.0 and "occurs more than once" in screen["reason"]


# ── multivariate_proxy_leakage ──────────────────────────────────────────────


def test_leakage_encodes_high_cardinality_columns_and_says_so():
    df = _surname_frame(1200, 0.8, 9).drop(columns=["customer_id"])
    df["postcode"] = _swiss_postcode_frame(1200, 0.0, 9)["postcode"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = multivariate_proxy_leakage(df, ["group"], n_permutations=199, n_bootstrap=0)[0]
    methods = {c["column"]: c["method"] for c in r.encoded_columns}
    assert methods == {"surname": "oof_target_encoding", "postcode": "prefix_rollup"}
    assert r.auc is not None and r.auc > 0.8 and r.systemic_leakage
    assert r.top_contributors[0]["feature"] == "surname"
    d = r.to_dict()
    assert d["encoded_columns"] and d["columns_not_used"] == []


def test_leakage_skip_mode_warns_and_lists_the_columns():
    df = _surname_frame(1200, 0.8, 10)
    df["x"] = np.random.default_rng(10).normal(size=len(df))
    with pytest.warns(UserWarning, match="left out of the leakage model"):
        r = multivariate_proxy_leakage(
            df, ["group"], high_cardinality="skip", n_permutations=99, n_bootstrap=0
        )[0]
    assert {c["column"] for c in r.columns_not_used} == {"surname", "customer_id"}
    assert r.encoded_columns == []


def test_leakage_with_one_numeric_predictor_is_assessed():
    # Under copy-on-write pandas the one-block matrix was read-only and the
    # median fill raised, so the attribute came back not assessed.
    rng = np.random.default_rng(11)
    n = 800
    g = _groups(rng, n)
    df = pd.DataFrame({"group": g, "x": (g == "B") * 1.0 + rng.normal(size=n)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = multivariate_proxy_leakage(df, ["group"], n_permutations=99, n_bootstrap=0)[0]
    assert r.auc is not None and r.auc > 0.65, r.interpretation


# ── Undeclared attribute candidates ─────────────────────────────────────────


def _candidate_frame(n: int = 500, seed: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "group": rng.choice(["A", "B"], n),
            "col_x": rng.choice(["male", "female"], n),
            "home": [
                f"{a}{d} {i}AB"
                for a, d, i in zip(
                    rng.choice(["SW", "M", "B", "LS"], n),
                    rng.integers(1, 20, n),
                    rng.integers(1, 9, n),
                )
            ],
            "plz": [f"{k}" for k in rng.integers(1000, 9999, n)],
            "score_band": rng.choice(["low", "mid", "high"], n),
            "approved": rng.integers(0, 2, n),
        }
    )


def test_audit_lists_undeclared_candidates_as_advisory_only():
    df = _candidate_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = BiasDetector(df, ["group"], prediction_column="approved").full_audit(
            include_proxies=False
        )
    block = report.undeclared_attribute_candidates
    assert block["status"] == "measured" and block["advisory"] is True
    by = {c["column"]: c for c in block["candidates"]}
    assert by["col_x"]["basis"] == "values"
    assert "gender" in by["col_x"]["value_patterns"]
    assert by["home"]["postcode_scheme"] == "uk" and by["home"]["basis"] == "values"
    assert by["plz"]["postcode_scheme"] == "ch" and by["plz"]["basis"] == "name and values"
    assert "score_band" not in by
    # Declared and decision columns are never candidates, and nothing is tested.
    assert "group" not in by and "approved" not in by
    assert report.protected_attributes == ["group"]
    assert "undeclared_attribute_candidates" not in (report.modules_run or [])
    assert all(row["subject"] == "group" for row in report.test_ledger)
    blob = json.dumps(report.to_dict()["undeclared_attribute_candidates"])
    for value in ("male", "female", "SW1", "AB"):
        assert value not in blob


def test_candidates_can_be_switched_off():
    df = _candidate_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = BiasDetector(df, ["group"], prediction_column="approved").full_audit(
            include_proxies=False, include_attribute_candidates=False
        )
    assert report.undeclared_attribute_candidates["status"] == "not_run"
    assert report.undeclared_attribute_candidates["candidates"] == []


def test_detect_protected_attributes_records_its_evidence_kinds():
    df = _candidate_frame()
    found = {c.column: c for c in detect_protected_attributes(df)}
    assert "binary_value_pattern" in found["col_x"].signals
    assert "gender" in found["col_x"].value_patterns
    d = found["col_x"].to_dict()
    assert d["signals"] == found["col_x"].signals
