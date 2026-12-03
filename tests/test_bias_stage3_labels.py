"""G-27: recorded labels and model decisions are two columns, and the model's
error rates are read by group when both are declared.

Before this change ``BiasDetector`` had one ``outcome_column`` and no way to
say whether it held what happened or what a model decided; Pulse passed the
model's decisions there and the report called them outcomes. The outcome
auto-detection also took any column named ``prediction`` or ``score`` for an
outcome the data records.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.exceptions import ConfigurationError
from vfairness.preprocessing.bias_detection import BiasDetector
from vfairness.preprocessing.bias_detection import detector as detector_module
from vfairness.preprocessing.bias_detection import statistical as S

# Literals, not imports: the base this was written against has no such module,
# and each test should fail on its own claim there, not on one import.
MEASURED_IN_DECISIONS = "model decisions"
MEASURED_IN_LABELS = "recorded labels"


def model_error_by_group(*args, **kwargs):
    from vfairness.preprocessing.bias_detection.model_error import model_error_by_group as f

    return f(*args, **kwargs)


def _frame(n: int, miss: float, seed: int, *, share: float = 0.5) -> pd.DataFrame:
    """Labels fair by construction; B's qualified rows lose a favourable
    decision with probability ``miss``. The score is calibrated in both groups."""
    rng = np.random.default_rng(seed)
    g = np.where(rng.random(n) < share, "B", "A").astype(object)
    q = rng.uniform(0.05, 0.95, n)
    y = (rng.random(n) < q).astype(int)
    p = (q > 0.5).astype(int)
    p = np.where((g == "B") & (p == 1) & (y == 1) & (rng.random(n) < miss), 0, p)
    return pd.DataFrame({"group": g, "label": y, "pred": p, "score": q, "n1": rng.normal(size=n)})


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


# ------------------------------------------------------------- auto-detection


@pytest.mark.parametrize("column", ["prediction", "model_score", "score"])
def test_a_prediction_or_score_column_is_not_an_outcome_the_data_records(column):
    df = pd.DataFrame({column: [0.0, 1.0], "sex": [0, 1]})
    assert column not in S._detect_outcome_columns(df, ["sex"])


@pytest.mark.parametrize("column", ["approved", "label", "target", "risk_score", "y"])
def test_recorded_outcome_columns_are_still_detected(column):
    df = pd.DataFrame({column: [0.0, 1.0], "sex": [0, 1]})
    assert column in S._detect_outcome_columns(df, ["sex"])


# -------------------------------------------------------- the two readings


def test_each_disparity_says_what_it_was_measured_in():
    df = _frame(6000, 0.4, 1)
    df.loc[df["group"] == "B", "label"] = (
        np.random.default_rng(9).random(int((df["group"] == "B").sum())) < 0.3
    ).astype(int)
    rep = _quiet(
        lambda: BiasDetector(
            df, ["group"], label_column="label", prediction_column="pred"
        ).full_audit(include_historical=False, include_proxies=False)
    )
    by = {d.feature: d for d in rep.disparity_findings if d.disparity_type.value == "outcome"}
    assert by["pred"].measured_in == MEASURED_IN_DECISIONS
    assert by["label"].measured_in == MEASURED_IN_LABELS
    assert by["label"].measured_in_basis == "declared"
    d = rep.to_dict()["disparity_findings"]
    assert {x["measured_in"] for x in d if x["disparity_type"] == "outcome"} == {
        MEASURED_IN_DECISIONS,
        MEASURED_IN_LABELS,
    }
    rows = [r for r in rep.test_ledger if r.get("kind") == "outcome"]
    assert {r["outcome"]: r["measured_in"] for r in rows} == {
        "label": MEASURED_IN_LABELS,
        "pred": MEASURED_IN_DECISIONS,
    }
    assert rep.dataset_info["label_column"] == "label"
    assert rep.dataset_info["prediction_column"] == "pred"


def test_outcome_column_alone_is_read_as_labels_and_says_so():
    df = _frame(2000, 0.0, 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        det = BiasDetector(df, ["group"], outcome_column="label")
    assert any("read as the recorded labels" in str(w.message) for w in caught)
    assert det.label_column == "label" and det.prediction_column is None
    df.loc[df["group"] == "B", "label"] = 0
    res = _quiet(lambda: BiasDetector(df, ["group"], outcome_column="label").analyze_disparities())
    f = next(r for r in res if r.feature == "label")
    assert f.measured_in == MEASURED_IN_LABELS
    assert f.measured_in_basis == "assumed: outcome_column read as recorded labels"


def test_outcome_column_may_repeat_a_declared_column_without_a_warning():
    df = _frame(500, 0.0, 3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        det = BiasDetector(df, ["group"], outcome_column="pred", prediction_column="pred")
    assert not any("read as the recorded labels" in str(w.message) for w in caught)
    assert det.outcome_column == "pred" and det.label_column is None


def test_contradicting_declarations_are_refused():
    df = _frame(200, 0.0, 4)
    with pytest.raises(ConfigurationError):
        BiasDetector(df, ["group"], outcome_column="n1", label_column="label")
    with pytest.raises(ConfigurationError):
        BiasDetector(df, ["group"], label_column="pred", prediction_column="pred")


def test_label_prediction_and_score_are_never_proxy_candidates():
    df = _frame(3000, 0.0, 5)
    # Make every decision-side column follow the group, so a screen that
    # looked at them would flag each one.
    df["pred"] = (df["group"] == "B").astype(int)
    df["score"] = np.where(df["group"] == "B", 0.9, 0.1)
    df["label"] = (df["group"] == "B").astype(int)
    det = BiasDetector(
        df, ["group"], label_column="label", prediction_column="pred", score_column="score"
    )
    found = {p.feature for p in _quiet(det.identify_proxies)}
    assert not found & {"label", "pred", "score"}


# ------------------------------------------------------------ model error


def test_a_planted_error_rate_gap_is_found_and_placed_in_the_model():
    df = _frame(5000, 0.3, 6)
    rep = _quiet(
        lambda: BiasDetector(
            df, ["group"], label_column="label", prediction_column="pred", score_column="score"
        ).full_audit(include_historical=False, include_proxies=False, include_representation=False)
    )
    me = rep.model_error
    assert me["status"] == "measured"
    assert "model_error" in rep.modules_run
    e = me["attributes"]["group"]
    eod = e["equalized_odds_difference"]
    # Planted: B's true-positive rate is 0.725 * 0.7 against A's 0.725.
    assert eod["excludes_parity"] is True
    assert eod["ci"][0] <= 0.725 * 0.3 <= eod["ci"][1] + 0.02
    assert e["groups"]["B"]["tpr"]["value"] < e["groups"]["A"]["tpr"]["value"]
    assert e["worst_group_accuracy"]["group"] == "B"
    fpr = e["fpr_parity_difference"]
    assert fpr["excludes_parity"] is False
    assert any(r.startswith("MODEL ERROR") for r in rep.recommendations)
    assert rep.to_dict()["model_error"]["status"] == "measured"


def test_no_planted_error_gap_stays_within_alpha_over_seeds():
    flagged = 0
    for seed in range(20):
        me = _quiet(
            lambda: model_error_by_group(
                _frame(1000, 0.0, 100 + seed), ["group"], "label", "pred", n_bootstrap=199
            )
        )
        flagged += int(me["attributes"]["group"]["equalized_odds_difference"]["excludes_parity"])
    # Expected 1 of 20 at alpha 0.05; 5 or more has probability below 0.003.
    assert flagged <= 4


def test_calibration_is_read_only_where_each_group_holds_the_events():
    small = _quiet(
        lambda: model_error_by_group(
            _frame(300, 0.0, 7), ["group"], "label", "pred", score_column="score", n_bootstrap=99
        )
    )
    cal = small["attributes"]["group"]["calibration"]
    assert cal["status"] == "could_not_check"
    assert "events" in cal["reason"]
    assert cal["calibration_difference"] is None
    big = _quiet(
        lambda: model_error_by_group(
            _frame(4000, 0.0, 8), ["group"], "label", "pred", score_column="score", n_bootstrap=99
        )
    )
    cal = big["attributes"]["group"]["calibration"]
    assert cal["status"] == "measured"
    for g in ("A", "B"):
        assert abs(cal["groups"][g]["calibration_in_the_large"]) < 0.05
    assert big["attributes"]["group"]["auroc_parity"]["value"] is not None
    assert cal["groups"]["A"]["events"] >= 100


def test_a_score_outside_zero_one_is_not_read_as_a_probability():
    df = _frame(1000, 0.0, 9)
    df["score"] = df["score"] * 100
    me = _quiet(lambda: model_error_by_group(df, ["group"], "label", "pred", score_column="score"))
    e = me["attributes"]["group"]
    assert e["auroc_parity"]["value"] is None
    assert "not a probability" in e["auroc_parity"]["reason"]
    assert e["calibration"]["status"] == "not_run"


def test_text_decisions_need_a_declared_favourable_value():
    df = _frame(1000, 0.0, 10)
    df["pred"] = np.where(df["pred"] == 1, "invite", "decline")
    df["label"] = np.where(df["label"] == 1, "hired_well", "left_early")
    me = _quiet(lambda: model_error_by_group(df, ["group"], "label", "pred", n_bootstrap=99))
    assert me["status"] == "could_not_check"
    assert "favourable" in me["reason"]
    me = _quiet(
        lambda: model_error_by_group(
            df,
            ["group"],
            "label",
            "pred",
            favourable_values={"pred": "invite", "label": "hired_well"},
            n_bootstrap=99,
        )
    )
    assert me["status"] == "measured"
    assert me["favourable"]["pred"]["direction_basis"] == "declared"


def test_model_error_says_why_it_did_not_run():
    df = _frame(500, 0.0, 11)
    rep = _quiet(
        lambda: BiasDetector(df, ["group"], label_column="label").full_audit(
            include_historical=False, include_proxies=False
        )
    )
    assert rep.model_error["status"] == "not_run"
    assert "prediction_column" in rep.model_error["reason"]
    assert "model_error" not in rep.modules_run
    off = _quiet(
        lambda: BiasDetector(
            df, ["group"], label_column="label", prediction_column="pred"
        ).full_audit(include_historical=False, include_proxies=False, include_model_error=False)
    )
    assert off.model_error["status"] == "not_run"


def test_small_groups_are_a_could_not_check():
    df = _frame(400, 0.0, 12, share=0.04)
    me = _quiet(lambda: model_error_by_group(df, ["group"], "label", "pred", n_bootstrap=99))
    assert me["status"] == "could_not_check"
    assert me["attributes"]["group"]["status"] == "could_not_check"


# ---------------------------------------------------------- the callers


class _Captured(BaseException):
    pass


def test_pulse_passes_decisions_and_labels_as_two_columns(monkeypatch):
    from vfairness.operations.pulse import orchestrator as o

    seen = {}

    class Spy(BiasDetector):
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            raise _Captured()

    monkeypatch.setattr(detector_module, "BiasDetector", Spy)
    rng = np.random.default_rng(13)
    n = 400
    df = pd.DataFrame(
        {
            "gender": rng.choice(["m", "f"], n),
            "prediction": rng.integers(0, 2, n),
            "label": rng.integers(0, 2, n),
            "income": rng.normal(0, 1, n),
        }
    )
    with pytest.raises(_Captured):
        _quiet(
            lambda: o.run_pulse(
                df,
                {
                    "source_kind": "predictive",
                    "protected_attributes": ["gender"],
                    "outcome_polarity": "positive_unfavorable",
                },
            )
        )
    assert seen["prediction_column"] == "prediction"
    assert seen["label_column"] == "label"
    assert "outcome_column" not in seen
    assert seen["favourable_values"] == {"prediction": 0, "label": 0}


def test_the_mcp_audit_reads_its_target_as_labels_without_assuming():
    from vfairness.mcp import tools

    rng = np.random.default_rng(14)
    df = pd.DataFrame({"gender": rng.choice(["m", "f"], 300), "target": rng.integers(0, 2, 300)})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tools.triage_dataset(df, ["gender"], target_column="target")
    assert not any("read as the recorded labels" in str(w.message) for w in caught)
