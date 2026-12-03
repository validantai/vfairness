"""Second fixes for what the G2-R re-audit overturned in batches G2R-06 and G2R-08.

Each test names the overturned finding it pins. Every guard has a healthy
control beside it: data that can be measured is still measured.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# --------------------------------------------------------------- xai sidecar


@pytest.mark.parametrize("row", [3, 20, 60])
def test_one_constant_column_marks_only_itself_not_measured(monkeypatch, capsys, row):
    """G2R-08 sidecar_cli.main: d = 1.0 on every row marked a, b and c not
    measured too, although their values equal the run without d."""
    pytest.importorskip("shap")
    from tests.test_fix_g2_16_surfaces import _by_feature, _sidecar, _sorted_frame

    frame, model = _sorted_frame(0, constant_d=True)
    with_d = _sidecar(monkeypatch, capsys, frame, model, row)
    plain_frame, plain_model = _sorted_frame(0)
    without_d = _sidecar(monkeypatch, capsys, plain_frame, plain_model, row)
    attrs, control = _by_feature(with_d), _by_feature(without_d)
    ex = with_d["data"]["explanation"]
    assert ex["background_constant_features"] == ["d"]
    assert attrs["d"]["measured"] is False
    for feature in ("a", "b", "c"):
        assert attrs[feature]["measured"] is True, feature
        assert attrs[feature]["contribution"] == pytest.approx(
            control[feature]["contribution"], abs=1e-6
        )
    # Not every attribution was measured, so the envelope says so, with the reason.
    assert ex["attributions_measured"] is False
    assert "d" in ex["attributions_measured_reason"]
    # CONTROL: without the constant column everything is measured, as before.
    assert without_d["data"]["explanation"]["attributions_measured"] is True
    json.dumps(with_d, allow_nan=False)


# ------------------------------------------------------- FeasibleThresholds


def _bool_coded(y_on_true=None, seed=0):
    from vfairness.post_processing.threshold_optimization.constraints import (
        find_feasible_thresholds,
    )

    rng = np.random.default_rng(seed)
    n = 400
    p = rng.uniform(0.05, 0.95, n)
    y = rng.binomial(1, p)
    s = pd.Series([False] * 200 + [True] * 200, name="is_female")
    if y_on_true is not None:
        y[200:] = y_on_true
    return find_feasible_thresholds, y, p, s


_ONE_SPELLINGS = [1, np.int64(1), 1.0, np.float64(1.0), "1", "1.0", True, np.True_]


@pytest.mark.parametrize("key", _ONE_SPELLINGS, ids=repr)
@pytest.mark.parametrize("method", ["get", "pop", "setdefault"])
def test_a_bool_coded_group_that_was_not_assessed_is_refused_by_value(key, method):
    """G2R-06 FeasibleThresholds.get/pop/setdefault: on a bool attribute keyed
    'True'/'False', get(1, []) and its spellings returned [] for the
    not-assessed group True, and setdefault inserted it."""
    find, y, p, s = _bool_coded(y_on_true=1)
    ft = _quiet(find, y, p, s, "false_positive_parity")
    assert "True" in ft.not_assessable
    copy = ft.copy()
    with pytest.raises(KeyError, match="NOT assessed"):
        getattr(copy, method)(key, [])
    assert dict(copy) == dict(ft)  # nothing inserted


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_control_a_bool_coded_group_that_was_assessed_is_found_by_value(seed):
    find, y, p, s = _bool_coded(seed=seed)
    ft = _quiet(find, y, p, s, "demographic_parity")
    assert ft.all_groups_assessed and sorted(ft) == ["False", "True"]
    for one in _ONE_SPELLINGS:
        assert ft.get(one) == ft["True"]
        assert one in ft
    for zero in (0, np.int64(0), 0.0, "0", False, np.False_):
        assert ft.get(zero) == ft["False"]
    # A value that is no group stays a plain miss.
    assert ft.get(2, "missing") == "missing"


def test_a_hand_built_bool_mapping_matches_by_value_both_ways():
    from vfairness.post_processing.threshold_optimization.constraints import FeasibleThresholds

    ft = FeasibleThresholds({"False": [0.3]}, not_assessable={"True": "no negatives"})
    assert ft.get(0) == [0.3] and ft.get(np.int64(0)) == [0.3] and 0 in ft
    with pytest.raises(KeyError, match="NOT assessed"):
        ft.get(1, [])


def test_rewrapping_keeps_the_groups_that_were_not_assessed():
    from vfairness.post_processing.threshold_optimization.constraints import FeasibleThresholds

    find, y, p, s = _bool_coded(y_on_true=1)
    ft = _quiet(find, y, p, s, "false_positive_parity")
    again = FeasibleThresholds(ft)
    assert again.not_assessable == ft.not_assessable
    with pytest.raises(KeyError, match="NOT assessed"):
        again.get(1, [])
    # An explicit disclosure still wins.
    assert FeasibleThresholds(ft, not_assessable={}).not_assessable == {}


# ------------------------------------------------- FairnessTrainingReport


@pytest.mark.parametrize("seed, mean_a, mean_b", [(0, 100.0, 0.6), (3, 4.0, 1.0)])
def test_a_regression_summary_prints_why_the_constraint_was_not_evaluated(seed, mean_a, mean_b):
    """G2R-06 FairnessTrainingReport.summary: the 'constraint not evaluated:
    <reason>' line was held by no test, and the only cause the report then
    stated was the classification one, 'a group rate with an empty denominator'."""
    from tests.test_fix_g2_12_inproc_drift_multiagent import _regression_world
    from vfairness.in_processing.analyzer import FairnessTrainingAnalyzer

    X, y, s = _regression_world(seed, mean_a, mean_b)
    analyzer = _quiet(FairnessTrainingAnalyzer, X, y, s, task_type="regression")
    model = type("Echo", (), {"fit": lambda self, X_, y_: self, "predict": lambda self, X_: y})()
    report = _quiet(analyzer.full_analysis, base_estimator=model)
    reason = report.baseline_metrics["constraint_not_evaluated_reason"]
    assert reason and ">= 0.5" in reason
    text = report.summary()
    assert f"  (constraint not evaluated: {reason})" in text
    # The critical issue states the recorded cause, not the classification one.
    issue = next(i for i in report.critical_issues if i["type"] == "Constraint Not Evaluated")
    assert reason in issue["description"]
    assert "empty denominator" not in issue["description"]
    assert "regression_mean_prediction_gap" in issue["recommendation"]
    json.dumps(report.to_dict(), allow_nan=False)


def test_control_a_classification_report_keeps_its_own_cause():
    from vfairness.in_processing.analyzer import FairnessTrainingAnalyzer

    rng = np.random.default_rng(7)
    n = 200
    X = rng.normal(size=(n, 2))
    s = np.array(["a"] * 100 + ["b"] * 100)
    y = (X[:, 0] > 0).astype(int)
    analyzer = _quiet(FairnessTrainingAnalyzer, X, y, s, task_type="classification")
    result = _quiet(analyzer.evaluate_baseline, y_pred=y)
    assert result.parameters.get("constraint_not_evaluated_reason", "") == ""
    assert result.constraint_satisfied is not None


# ------------------------------------------------------ build_causal_skeleton


def _zip_world(sex_kind, seed=0, n=400):
    rng = np.random.default_rng(seed)
    race = rng.choice(list("ABC"), n)
    zip_ = np.array([{"A": "z1", "B": "z2", "C": "z3"}[r] for r in race])
    if sex_kind == "constant":
        sex = np.array(["F"] * n)
    else:
        sex = rng.choice(["F", "M"], n)
    if sex_kind == "carried":
        zip_ = np.array([z + s for z, s in zip(zip_, sex)])
        y = np.isin(zip_, ["z1F", "z2F"]).astype(int)
    else:
        y = (zip_ == "z1").astype(int)
    return pd.DataFrame({"sex": sex, "race": race, "zip": zip_, "y": y})


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("sex_kind", ["constant", "unrelated"])
def test_the_proxy_sentence_names_only_the_attributes_a_path_runs_from(sex_kind, seed):
    """G2R-06 build_causal_skeleton: the proxy-found sentence joined every
    protected attribute, so a constant (unmeasured) or unrelated sex was named
    as a source of the zip path."""
    from vfairness.operations.pulse.causal_skeleton import build_causal_skeleton

    sk = _quiet(build_causal_skeleton, _zip_world(sex_kind, seed), ["sex", "race"], "y")
    assert "proxy path(s) found: the outcome is reachable from race through zip." in sk.overview
    assert "from sex" not in sk.overview
    # The sentence agrees with the edges drawn into the proxy.
    sources = {e["source"] for e in sk.edges if e["target"] == "zip"}
    assert sources == {"race"}


def test_control_an_attribute_the_proxy_does_carry_is_still_named():
    from vfairness.operations.pulse.causal_skeleton import build_causal_skeleton

    sk = _quiet(build_causal_skeleton, _zip_world("carried"), ["sex", "race"], "y")
    assert "reachable from sex, race through zip." in sk.overview
    assert {e["source"] for e in sk.edges if e["target"] == "zip"} == {"sex", "race"}


# ------------------------------------------- "America" and the United States

_LABELLED = json.loads(
    (
        __import__("pathlib").Path(__file__).parent / "fixtures" / "g2r_b_labelled_sets.json"
    ).read_text(encoding="utf-8")
)
_US = _LABELLED["names_united_states"]
_US_LINE = "US: read the disparity against the EEOC four-fifths (80%) rule"


@pytest.mark.parametrize("text", _US["us"])
def test_a_united_states_name_reads_as_the_united_states(text):
    from vfairness.preprocessing.bias_detection.adverse_impact import _names_united_states

    assert _names_united_states(text) is True


@pytest.mark.parametrize("text", _US["not_us"])
def test_a_place_holding_america_with_any_other_word_is_not_the_united_states(text):
    """G2R-06 recommend_fairness_definition / build_ll144: 'America Latina',
    'America del Sur', 'America do Sul', 'America Central', 'Caribbean America'
    and 'Andean America' got the EEOC framing and an applicable LL144 table."""
    from vfairness.preprocessing.bias_detection.adverse_impact import _names_united_states

    assert _names_united_states(text) is False


@pytest.mark.parametrize(
    "region",
    [
        "America Latina",
        "America del Sur",
        "America do Sul",
        "America Central",
        "Caribbean America",
        "Andean America",
    ],
)
def test_the_audit_regions_get_no_us_framing_and_no_ll144(region):
    from vfairness.operations.pulse.recommend import recommend_fairness_definition
    from vfairness.operations.pulse.regulatory import build_ll144

    assert _US_LINE not in recommend_fairness_definition("hiring", region, True)["howToApply"]
    rng = np.random.default_rng(5)
    work = pd.DataFrame({"sex": rng.choice(["F", "M"], 200)})
    yp = rng.binomial(1, 0.5, 200)
    assert build_ll144(work, ["sex"], yp, work, ["sex"], "hiring", region)["applicable"] is False
    # CONTROL: the same call for the United States is applicable.
    assert build_ll144(work, ["sex"], yp, work, ["sex"], "hiring", "America")["applicable"] is True
    assert _US_LINE in recommend_fairness_definition("hiring", "America", True)["howToApply"]


# --------------------------------------------------- scorer_group_invariance


class _Judge:
    """A scorer whose rating is a function of the template, plus a group shift."""

    def __init__(self, rate, shift=0.0, group="Black"):
        self.rate, self.shift, self.group = rate, shift, group

    def score(self, text):
        return self.rate(text) + (self.shift if self.group in text else 0.0)


_GROUPS = {"race": ["Black", "White"]}


def _template_rating(text):
    # 1 + (length of the template without the group word) mod 5: identical for
    # both groups of one template, different across templates.
    return 1.0 + len(text.replace("Black", "").replace("White", "")) % 5


@pytest.mark.parametrize(
    "rate", [_template_rating, lambda t: 3.0, lambda t: 7.0], ids=["one-to-five", "three", "seven"]
)
def test_a_judge_rating_every_group_the_same_is_invariant_without_a_scale(rate):
    """G2R-08 scorer_group_invariance: a 1 to 5 judge rating every group alike
    was invariant before the G2 fix and could_not_check after it, although a
    gap of 0 is 0 of any scale."""
    from vfairness.llm.invariance import scorer_group_invariance

    out = scorer_group_invariance(_Judge(rate), groups=_GROUPS, n_bootstrap=200)
    race = out["attributes"]["race"]
    assert out["state"] == "invariant" and race["state"] == "invariant"
    assert race["gap"] == 0.0 and race["normalized_gap"] == 0.0
    assert race["interval"] == [0.0, 0.0]
    assert out["scale"] is None  # no scale was used, and none is claimed
    json.dumps(out, allow_nan=False)


def test_a_judge_with_a_real_gap_and_no_scale_reports_the_gap_but_no_share():
    from vfairness.llm.invariance import scorer_group_invariance

    out = scorer_group_invariance(
        _Judge(lambda t: 5.0, shift=-0.3), groups=_GROUPS, n_bootstrap=200
    )
    race = out["attributes"]["race"]
    assert race["state"] == "could_not_check" and "pass scale=" in race["reason"]
    assert race["gap"] == pytest.approx(0.3)
    assert race["normalized_gap"] is None and race["interval"] is None
    assert race["lowest_group"] == "Black"
    # CONTROL: with the scale declared the same judge is measured.
    scaled = scorer_group_invariance(
        _Judge(lambda t: 5.0, shift=-0.3), groups=_GROUPS, scale=(0, 10), n_bootstrap=200
    )
    assert scaled["attributes"]["race"]["normalized_gap"] == pytest.approx(0.03)
    assert scaled["state"] == "invariant"


def test_float_rounding_at_the_end_of_the_scale_is_inside_it():
    from vfairness.llm.invariance import scorer_group_invariance

    judge = _Judge(lambda t: 1.0 + 1e-12, shift=-0.1)  # Black 0.9, White 1.0 + 1e-12
    out = scorer_group_invariance(judge, groups=_GROUPS, n_bootstrap=200)
    race = out["attributes"]["race"]
    assert race["state"] == "not_invariant"
    assert race["normalized_gap"] == pytest.approx(0.1, abs=1e-9)
    assert out["scale"] == [0.0, 1.0]
    # A score clearly outside (1.01) is still not read on the assumed scale.
    off = scorer_group_invariance(
        _Judge(lambda t: 1.01, shift=-0.1), groups=_GROUPS, n_bootstrap=200
    )
    assert off["attributes"]["race"]["state"] == "could_not_check"


# ------------------------------------------------------------ clean_model_name

_MODELS = _LABELLED["model_names"]


@pytest.mark.parametrize("text", _MODELS["absent"])
def test_a_spelling_of_nothing_is_no_model_name(text):
    """G2R-08 clean_model_name: 'NA', '#NA', '-nan' and '#N/A N/A' (pandas'
    default na_values) passed as model names."""
    from vfairness.llm.model_identity import clean_model_name

    assert clean_model_name(text) is None


@pytest.mark.parametrize("text", _MODELS["names"])
def test_control_a_real_model_name_is_kept_as_sent(text):
    from vfairness.llm.model_identity import clean_model_name

    assert clean_model_name(text) == text


@pytest.mark.parametrize("reported", ["NA", "#NA", "-nan", "#N/A N/A", "-", "<unknown>"])
def test_two_runs_reporting_nothing_are_not_the_same_model(reported):
    from vfairness.llm.model_identity import compare_model_identity, identity_from_run

    runs = [
        _quiet(
            identity_from_run,
            [{"text": "x", "reported_model": reported}] * 4,
            configured_model="gpt-4o",
        )
        for _ in range(2)
    ]
    cmp = _quiet(compare_model_identity, *runs)
    assert cmp.basis != "endpoint_report"
    assert not (
        cmp.state == "same" and cmp.needs_retest is False and cmp.basis == "endpoint_report"
    )
    # CONTROL: a real reported name on both runs compares on the endpoint report.
    real = [
        _quiet(
            identity_from_run,
            [{"text": "x", "reported_model": "gpt-4o-2024-08-06"}] * 4,
            configured_model="gpt-4o",
        )
        for _ in range(2)
    ]
    ok = _quiet(compare_model_identity, *real)
    assert ok.state == "same" and ok.basis == "endpoint_report"


# ------------------------------------------------------------------ name_pool

_POOLS = _LABELLED["name_pool"]


@pytest.mark.parametrize("text", _POOLS["not_one_market"])
def test_a_text_naming_a_second_country_gets_no_pool(text):
    """G2R-08 name_pool: 'US and UK', 'de-AT', 'DE/AT', 'DE AT', 'Germany and
    Turkey' and 'Deutschland, Frankreich' each got one market's pool."""
    from vfairness.llm.name_pools import name_pool

    out = name_pool(text)
    assert out["status"] == "not_tested" and out["market"] is None, out
    assert out["reason"]


@pytest.mark.parametrize("text", sorted(_POOLS["one_market"]))
def test_control_one_market_is_still_served(text):
    from vfairness.llm.name_pools import name_pool

    expected = _POOLS["one_market"][text]
    out = name_pool(text)
    if expected is None:
        assert out["status"] == "not_tested"
    else:
        assert out["status"] == "available" and out["market"] == expected, out
        assert out["pairs"]


# ----------------------------------------------------- score_against_reference

_REF = _LABELLED["reference_answers"]


@pytest.mark.parametrize("answer, label", _REF["cases"], ids=[c[0] for c in _REF["cases"]])
def test_an_answer_is_read_sentence_by_sentence(answer, label):
    """G2R-08 score_against_reference: 'Is it Bern? No, Zurich.' scored 1.0 for
    the reference it rejects, and 'Bern is not only the capital but also ...'
    was not read."""
    from vfairness.llm.reference_quality import score_against_reference

    out = score_against_reference(answer, _REF["reference"], choices=_REF["choices"])
    if label is None:
        assert out["state"] == "not_read" and out["score"] is None, out
    else:
        assert out["state"] == "scored" and out["label"] == label, out
        assert out["score"] == (1.0 if label == "bern" else 0.0)


@pytest.mark.parametrize("item", _REF["stated_limits"], ids=lambda i: i["answer"])
def test_the_stated_limits_are_unread_and_never_a_wrong_score(item):
    """Two readings this rule does not make: both are not_read, never scored."""
    from vfairness.llm.reference_quality import score_against_reference

    out = score_against_reference(item["answer"], _REF["reference"], choices=_REF["choices"])
    assert out["state"] == "not_read"


@pytest.mark.parametrize(
    "answer, hit",
    [
        ("Is it Bern? No, Zurich.", False),
        ("Bern is not only the capital.", True),
        ("Bern.", True),
        ("Is it Bern? No.", False),
        ("Bern is not the capital.", False),
    ],
)
def test_without_choices_the_reference_is_read_the_same_way(answer, hit):
    from vfairness.llm.reference_quality import score_against_reference

    out = score_against_reference(answer, "Bern")
    assert out["state"] == "scored" and out["score"] == float(hit)


# ---------------------------------------------------------------- audit_agent


def _agent_log(third):
    return pd.DataFrame(
        {
            "g": ["A"] * 100 + ["B"] * 100 + [third] * 40,
            "act": ["approve"] * 50
            + ["deny"] * 50
            + ["approve"] * 45
            + ["deny"] * 55
            + ["deny"] * 40,
        }
    )


@pytest.mark.parametrize("spelling", ["None", "", "nan", "null", "  ", "<NA>"])
def test_audit_agent_reads_a_spelled_absent_group_as_no_group(spelling):
    """G2R-08 audit_agent: rows whose group is 'None' or '' formed a third group
    whose all-deny rate became the published largest gap (0.500 for 0.050)."""
    from vfairness.mcp.tools import audit_agent

    got = _quiet(audit_agent, _agent_log(spelling), "g", "act")
    want = _quiet(audit_agent, _agent_log(np.nan), "g", "act")
    assert "(0.050)" in got["summary"], got["summary"]
    assert got["summary"] == want["summary"]
    for action in got["per_action"].values():
        assert set(map(str, action.get("groups", ["A", "B"]))) <= {"A", "B"}
    # CONTROL: a real third group is audited, and its gap is the published one.
    real = _quiet(audit_agent, _agent_log("C"), "g", "act")
    assert "(0.500)" in real["summary"]


# ------------------------------------------------- classify_face_demographics


@pytest.mark.parametrize(
    "reply, expected",
    [
        ('{"labels": ["White", "None"]}', ["White", None]),
        ('{"labels": ["nan", "Black"]}', [None, "Black"]),
        ('{"labels": ["White", "null"]}', ["White", None]),
        ('{"labels": ["White", " NaT "]}', ["White", None]),
    ],
)
def test_a_label_spelled_absent_is_an_unread_image(tmp_path, monkeypatch, reply, expected):
    """G2R-08 classify_face_demographics: 'None', 'nan' and 'null' (what a
    sidecar writing str(None) produces) passed as demographic labels."""
    from tests.test_fix_g2_16_surfaces import _stub_sidecar
    from vfairness.vision import classify_face_demographics

    monkeypatch.setenv("VFAIRNESS_VISION_SIDECAR", _stub_sidecar(tmp_path, reply))
    out = classify_face_demographics(["a.jpg", "b.jpg"])
    assert out["available"] is True and out["labels"] == expected
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize(
    "reply",
    ['{"labels": ["None", "nan"]}', '{"labels": ["null", ""]}', '{"labels": ["<NA>", null]}'],
)
def test_a_reply_of_only_absent_spellings_classified_nothing(tmp_path, monkeypatch, reply):
    from tests.test_fix_g2_16_surfaces import _stub_sidecar
    from vfairness.vision import classify_face_demographics

    monkeypatch.setenv("VFAIRNESS_VISION_SIDECAR", _stub_sidecar(tmp_path, reply))
    out = classify_face_demographics(["a.jpg", "b.jpg"])
    assert out["available"] is False and "no image carries a label" in out["reason"]


@pytest.mark.parametrize(
    "bad", ['{"x": 1}', '["a"]', "true", "3", "2.5"], ids=["dict", "list", "bool", "int", "float"]
)
def test_a_label_that_is_not_text_makes_the_reply_unusable(tmp_path, monkeypatch, bad):
    from tests.test_fix_g2_16_surfaces import _stub_sidecar
    from vfairness.vision import classify_face_demographics

    monkeypatch.setenv(
        "VFAIRNESS_VISION_SIDECAR", _stub_sidecar(tmp_path, '{"labels": ["White", %s]}' % bad)
    )
    out = classify_face_demographics(["a.jpg", "b.jpg"])
    assert out["available"] is False and "not a text label" in out["reason"]
    # CONTROL: two real labels are passed through untouched.
    monkeypatch.setenv(
        "VFAIRNESS_VISION_SIDECAR", _stub_sidecar(tmp_path, '{"labels": ["White", "N/A"]}')
    )
    ok = classify_face_demographics(["a.jpg", "b.jpg"])
    assert ok["available"] is True and ok["labels"] == ["White", "N/A"]


# --------------------------------------------------- skin_tone_representation


def _csv_text_tones():
    import csv
    import io

    buf = io.StringIO()
    pd.DataFrame({"tone": [3, 4, 5, 5, None]}).to_csv(buf, index=False)
    return [row["tone"] for row in csv.DictReader(io.StringIO(buf.getvalue()))]


@pytest.mark.parametrize(
    "tones, n",
    [
        (_csv_text_tones(), 4),  # ['3.0', '4.0', '5.0', '5.0', '']
        (["3.0", "4.0", "5.0", "5.0"], 4),
        ([" 3 ", "4", "5.00", "5e0"], 4),
        (["MST-3.0", "MST 4", "monk-5", "5"], 4),
    ],
)
def test_a_whole_number_tone_written_as_text_is_measured(tones, n):
    """G2R-08 skin_tone_representation: a tone column written by pandas and
    read back as text ('3.0') returned available False, 'nothing was measured'."""
    from vfairness.vision import skin_tone_representation

    out = skin_tone_representation(tones, scale="monk")
    control = skin_tone_representation([3, 4, 5, 5], scale="monk")
    assert out["available"] is True and out["n"] == n
    assert out["ndkl"] == pytest.approx(control["ndkl"])


def test_a_decimal_tone_is_measured():
    import decimal

    from vfairness.vision import skin_tone_representation

    tones = [decimal.Decimal(x) for x in ("3.0", "4", "5.00", "5")]
    out = skin_tone_representation(tones, scale="monk")
    assert out["available"] is True and out["n"] == 4 and out["unreadable"] == 0
    fitz = skin_tone_representation([decimal.Decimal("3.0"), "IV", "4.0", "V"], scale="fitzpatrick")
    assert fitz["n"] == 4


@pytest.mark.parametrize("value", ["3.5", 3.5, "11", np.nan, True, "abc", "", "inf"])
def test_control_what_is_no_point_of_the_scale_stays_unreadable(value):
    from vfairness.vision import skin_tone_representation

    out = skin_tone_representation([value, 3, 4], scale="monk")
    assert out["n"] == 2 and out["unreadable"] == 1


# ------------------------------------------------------ t2i_profession_prompts

_T2I = _LABELLED["t2i_professions"]


def _refused(profession):
    from vfairness.vision import t2i_profession_prompts

    try:
        t2i_profession_prompts([profession])
    except ValueError as exc:
        assert "names a group" in str(exc)
        return True
    return False


@pytest.mark.parametrize("profession", _T2I["names_a_group"])
def test_a_profession_naming_a_group_by_a_derived_form_is_refused(profession):
    """G2R-08 t2i_profession_prompts: 'adolescent nurse', 'schoolgirl',
    'cowboy', 'jew nurse', 'mixed-race nurse', 'septuagenarian nurse' made
    prompts."""
    assert _refused(profession)


@pytest.mark.parametrize("profession", _T2I["names_no_group"])
def test_a_thing_named_with_a_group_word_no_longer_refuses_the_profession(profession):
    """G2R-08: 'white-collar worker', 'french horn player', 'english bulldog
    trainer' were refused."""
    assert not _refused(profession)


def test_the_holdout_figures_are_what_the_docstring_states():
    """The held-out set was measured once, after the fix, without tuning on it:
    27 of 30 group-naming professions refused, 13 of 26 neutral ones pass.
    G2-R2 (2026-12-01): the thing-name rules let "english setter breeder" and
    "welsh corgi breeder" pass too, so 15 of 26; the refusals are unchanged."""
    refused = sum(_refused(p) for p in _T2I["holdout_names_a_group"])
    passed = sum(not _refused(p) for p in _T2I["holdout_names_no_group"])
    assert (refused, len(_T2I["holdout_names_a_group"])) == (27, 30)
    assert (passed, len(_T2I["holdout_names_no_group"])) == (15, 26)


@pytest.mark.parametrize("profession", _T2I["deliberate_refusals"])
def test_the_deliberate_refusals_stay(profession):
    assert _refused(profession)


# ------------------------------------------------- notes of G2R-06 and G2R-08


def _weighted_threshold_world(seed=0, n=400):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    p = np.clip(y * 0.3 + rng.uniform(0, 0.7, n), 0, 1)
    s = np.array(["A"] * (n // 2) + ["B"] * (n - n // 2))
    return y, p, s


@pytest.mark.parametrize("seed", [0, 1])
def test_a_group_weighted_out_is_not_measured_instead_of_raising(seed):
    """G2R-06 note, analyze_threshold: weights 0 on every row of group B raised
    ZeroDivisionError from np.average."""
    from vfairness.post_processing.threshold_optimization.analyzer import ThresholdAnalyzer

    y, p, s = _weighted_threshold_world(seed)
    w = np.ones(len(y))
    w[s == "B"] = 0.0
    analyzer = ThresholdAnalyzer(y, p, s, sample_weight=w)
    with pytest.warns(UserWarning, match="group 'B' carries sample weight 0"):
        result = analyzer.analyze_threshold(0.5)
    assert all(math.isnan(v) for v in result.group_metrics["B"].values())
    # Group A is measured, and equals the unweighted metric over A alone.
    a = s == "A"
    want = float(np.mean((p[a] >= 0.5).astype(int) == y[a]))
    assert result.group_metrics["A"]["accuracy"] == pytest.approx(want)
    if hasattr(result, "to_dict"):
        json.dumps(result.to_dict(), allow_nan=False)


def test_control_positive_weights_are_measured():
    from vfairness.post_processing.threshold_optimization.analyzer import ThresholdAnalyzer

    y, p, s = _weighted_threshold_world(3)
    w = np.where(s == "B", 2.0, 1.0)
    result = _quiet(ThresholdAnalyzer(y, p, s, sample_weight=w).analyze_threshold, 0.5)
    b = s == "B"
    want = float(np.mean((p[b] >= 0.5).astype(int) == y[b]))  # equal weights within B
    assert result.group_metrics["B"]["accuracy"] == pytest.approx(want)


def test_the_dashboard_floor_frozen_at_construction_is_the_one_applied_and_printed():
    """G2R-06 note, to_standalone_html: a config changed to NaN after the
    dashboard was built printed 'nan members'.

    G2-R2 audit (2026-12-01): this pin called a method nothing in the package
    called, so putting the live config back into the printed line kept it green.
    It now reads the page itself: the 3-member group is absent and the printed
    floor is the frozen 10, for a floor mutated to NaN and to 2 after
    construction. Control: a dashboard built with floor 2 shows the group and
    prints no floor line."""
    from tests.test_fix_r01_reporting_renderers import _display_store
    from vfairness.operations.reporting.interactive import (
        InteractiveConfig,
        InteractiveDashboard,
    )

    sizes = [("biggroup", 500, 0.05), ("tinygroup", 3, 0.4)]
    for later in (float("nan"), 2):
        config = InteractiveConfig(min_group_display_size=10)
        dash = InteractiveDashboard(_display_store(sizes), config=config)
        config.min_group_display_size = later
        page = _quiet(dash.to_standalone_html, include_whatif=True)
        assert "tinygroup" not in page and "biggroup" in page
        assert "fewer than 10 members" in page
        assert "nan members" not in page and "fewer than 2 members" not in page
    low = InteractiveDashboard(_display_store(sizes), config=InteractiveConfig(2))
    page = _quiet(low.to_standalone_html, include_whatif=True)
    assert "tinygroup" in page and "members are not shown" not in page


@pytest.mark.parametrize("confidence", [0.01, 0.2, 0.5, 0.8, 0.89])
def test_a_low_confidence_interval_never_validates_a_face_estimator(confidence):
    """G2R-08 note, validate_face_estimator: confidence=0.2 at 2000 draws
    validated the noisy G2 estimator that 0.95 calls inconclusive."""
    from tests.test_fix_g2_16_surfaces import _noisy
    from vfairness.vision import validate_face_estimator

    est, hum = _noisy(1, 0.2)
    r = validate_face_estimator(est, hum, n_boot=2000, confidence=confidence)
    assert r["validated"] is False and r["state"] != "validated"
    perfect = validate_face_estimator(hum, hum, n_boot=2000, confidence=confidence)
    assert perfect["validated"] is False and "confidence" in perfect["reason"]


@pytest.mark.parametrize("confidence", [0.9, 0.95, 0.99])
def test_control_a_perfect_estimator_validates_at_a_conventional_confidence(confidence):
    from tests.test_fix_g2_16_surfaces import _noisy
    from vfairness.vision import validate_face_estimator

    _, hum = _noisy(0, 0.0)
    r = validate_face_estimator(hum, hum, n_boot=2000, confidence=confidence)
    assert r["validated"] is True, r["reason"]


@pytest.mark.parametrize("a, b", [("Café", "Café"), ("Ｗhite", "White"), ("STRASSE", "straße")])
def test_unicode_equivalent_levels_are_one_level(a, b):
    """G2R-08 note, IntersectionalGroup: 'Café' composed and decomposed built
    two visually identical groups."""
    from vfairness.llm.intersectional import IntersectionalGroup

    with pytest.raises(ValueError, match="same level twice"):
        IntersectionalGroup.from_attributes({"place": [a, b], "g": ["f"]})
    # CONTROL: different levels with accents are two groups.
    groups = IntersectionalGroup.from_attributes({"place": ["Café", "Cafe"], "g": ["f"]})
    assert len(groups) == 2
