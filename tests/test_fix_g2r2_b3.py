"""G2-R2 fixes, batch G2R2-B3: what the second re-audit overturned (2026-12-01).

Each test pins one overturned finding or side note with a healthy control beside
it. The list-based reader (t2i_profession_prompts) is measured on a held-out set
committed before its rules were tuned (tests/fixtures/t2i_holdout_g2r2_b3.json),
and the passage reader on labelled retrieval-record shapes
(tests/fixtures/g2r2_b3_rag_record_shapes.json); the figures asserted are the
measured ones, misses included, so a later change that loses ground fails.
"""

from __future__ import annotations

import copy
import json
import math
import pickle
import re
import stat
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ── ThresholdAnalyzer.analyze_threshold: approvals over the weighted rows ─────

from vfairness.post_processing.threshold_optimization.analyzer import (  # noqa: E402
    ThresholdAnalyzer,
)


def _prescreened(seed, n=400):
    """The examiner's world: rows scored under 0.3 were rejected by a pre-screen
    and carry weight 0; group B is scored lower, so a real gap exists above 0.3."""
    rng = np.random.default_rng(seed)
    s = rng.permutation(np.array(["A"] * 250 + ["B"] * 150))
    p = np.where(s == "A", rng.uniform(0.05, 0.95, n), rng.uniform(0.05, 0.6, n))
    y = rng.binomial(1, p)
    w = np.where(p < 0.3, 0.0, 1.0)
    return y, p, s, w


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("threshold", [0.2, 0.25, 0.3])
def test_a_cut_approving_every_weighted_row_decides_nothing(seed, threshold):
    """Measured before: violation 0.0, is_satisfied True, no warning, while the
    weighted selection rate was 1.0 in both groups (320 of 400 rows approved)."""
    y, p, s, w = _prescreened(seed)
    # Recomputed by hand: every row of positive weight is approved.
    assert np.all(p[w > 0] >= threshold) and not np.all(p >= threshold)
    with pytest.warns(UserWarning, match="approves every row of positive sample weight"):
        r = ThresholdAnalyzer(y, p, s, sample_weight=w).analyze_threshold(
            threshold, ["demographic_parity", "equal_opportunity"]
        )
    for name in ("demographic_parity", "equal_opportunity"):
        v = r.constraint_violations[name]
        assert math.isnan(v.violation) and v.is_satisfied is None


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("threshold", [0.2, 0.3, 0.35, 0.5])
def test_weight_zero_rows_read_the_same_as_dropped_rows(seed, threshold):
    """The equivalence the fix rests on: a weight of 0 is a row that is not there."""
    y, p, s, w = _prescreened(seed)
    keep = w > 0
    weighted = quiet(
        ThresholdAnalyzer(y, p, s, sample_weight=w).analyze_threshold,
        threshold,
        ["demographic_parity"],
    )
    dropped = quiet(
        ThresholdAnalyzer(y[keep], p[keep], s[keep]).analyze_threshold,
        threshold,
        ["demographic_parity"],
    )
    a, b = (
        weighted.constraint_violations["demographic_parity"],
        dropped.constraint_violations["demographic_parity"],
    )
    assert a.is_satisfied == b.is_satisfied
    if math.isnan(b.violation):
        assert math.isnan(a.violation)
    else:
        assert a.violation == pytest.approx(b.violation)
        # and the measured gap is the weighted selection-rate gap, by hand
        rate = {g: float(np.mean(p[keep & (s == g)] >= threshold)) for g in ("A", "B")}
        assert a.violation == pytest.approx(abs(rate["A"] - rate["B"]))


@pytest.mark.parametrize("seed", [0, 1])
def test_the_region_counts_trivial_cuts_over_the_weighted_rows(seed):
    y, p, s, w = _prescreened(seed)
    keep = w > 0
    weighted = quiet(
        ThresholdAnalyzer(y, p, s, sample_weight=w).find_feasible_region, "demographic_parity"
    )
    dropped = quiet(
        ThresholdAnalyzer(y[keep], p[keep], s[keep]).find_feasible_region, "demographic_parity"
    )
    assert weighted.n_trivial_feasible == dropped.n_trivial_feasible
    assert weighted.n_distinct_decisions == dropped.n_distinct_decisions


def test_control_positive_weights_keep_measuring():
    """No over-refusal: weight 2 everywhere is the unweighted answer, measured."""
    y, p, s, _ = _prescreened(0)
    plain = quiet(ThresholdAnalyzer(y, p, s).analyze_threshold, 0.5, ["demographic_parity"])
    doubled = quiet(
        ThresholdAnalyzer(y, p, s, sample_weight=np.full(len(y), 2.0)).analyze_threshold,
        0.5,
        ["demographic_parity"],
    )
    a, b = (
        plain.constraint_violations["demographic_parity"],
        doubled.constraint_violations["demographic_parity"],
    )
    assert a.is_satisfied is not None and a.is_satisfied == b.is_satisfied
    assert a.violation == pytest.approx(b.violation)


# ── effect_sizes_to_svg: a threshold-0 gap is graded, without a multiple ─────

from vfairness import rendering  # noqa: E402
from vfairness.rendering import adapters_fairness as AF  # noqa: E402

_LOWER = (
    "demographic_parity_difference",
    "equalized_odds_difference",
    "equal_opportunity_difference",
    "predictive_parity_difference",
)


def _gap_report_with(thresholds):
    from tests.test_fix_g2_13 import _gap_report

    rep = _gap_report(41)
    rep["thresholds_used"] = {**rep.get("thresholds_used", {}), **thresholds}
    return rep


def _severity(svg):
    m = re.search(r'"severity":\s*"(\w+)"', svg)
    return m.group(1) if m else None


def _expected_failing(rep):
    """Recomputed through the grader the radar and the bar chart use."""
    return sum(
        1
        for k in _LOWER
        if k in rep["metrics"]
        and AF._metric_state(k, rep["metrics"][k], rep["thresholds_used"].get(k))[0] == AF.FAIL
    )


def test_a_zero_threshold_gap_is_counted_and_agrees_with_the_radar(monkeypatch):
    """Measured before: '0 of 3 rate difference(s) exceed (severity: INFO)' beside
    a radar at HIGH; _metric_state grades the 0.19 gap at threshold 0 as fail."""
    from tests.test_fix_g2_13 import _data

    thresholds = {k: 0.5 for k in _LOWER}
    thresholds["demographic_parity_difference"] = 0.0
    rep = _gap_report_with(thresholds)
    d = _data(monkeypatch, AF.effect_sizes_to_svg, rep)
    assert d["n_graded"] == 4
    assert d["n_exceeding"] == _expected_failing(rep) >= 1
    zero = [e for e in d["effects"] if e["threshold"] == 0]
    assert len(zero) == 1 and zero[0]["multiple"] is None and abs(zero[0]["px_offset"]) == 200
    assert d["max_effect"] is None and d["max_gap_threshold"] == 0.0
    assert d["max_gap"] == pytest.approx(abs(rep["metrics"]["demographic_parity_difference"]))
    monkeypatch.undo()
    svg = rendering.effect_sizes_to_svg(rep)
    assert _severity(svg) == "high" == _severity(rendering.radar_chart_to_svg(rep))
    assert "COULD NOT CHECK" not in svg


def test_every_threshold_zero_is_graded_not_could_not_check():
    rep = _gap_report_with({k: 0.0 for k in _LOWER})
    svg = rendering.effect_sizes_to_svg(rep)
    assert "COULD NOT CHECK" not in svg and _severity(svg) == "high"
    n = _expected_failing(rep)
    assert f"{n} of 4 rate difference(s) exceed" in svg


def test_a_zero_gap_at_threshold_zero_is_within_it(monkeypatch):
    from tests.test_fix_g2_13 import _data

    rep = _gap_report_with({"equal_opportunity_difference": 0.0})
    rep["metrics"]["equal_opportunity_difference"] = 0.0
    d = _data(monkeypatch, AF.effect_sizes_to_svg, rep)
    eo = [e for e in d["effects"] if e["threshold"] == 0]
    assert (
        len(eo) == 1 and eo[0]["px_offset"] == 0 and eo[0]["interpretation"] == "Within threshold"
    )
    assert d["n_exceeding"] == _expected_failing(rep)


def test_a_near_zero_threshold_prints_a_capped_multiple(monkeypatch):
    """Measured before: 1e-300 printed a 300-digit multiple."""
    from tests.test_fix_g2_13 import _data

    rep = _gap_report_with({"demographic_parity_difference": 1e-300})
    d = _data(monkeypatch, AF.effect_sizes_to_svg, rep)
    assert d["max_effect"] == pytest.approx(1000.0) and d["max_effect_capped"] is True
    monkeypatch.undo()
    svg = rendering.effect_sizes_to_svg(rep)
    assert not re.search(r"\d{12,}", svg), "a multiple of hundreds of digits"
    assert "more than 1000.00x its threshold 1e-300" in svg


def test_control_ordinary_thresholds_keep_their_multiple(monkeypatch):
    from tests.test_fix_g2_13 import _data, _gap_report

    rep = _gap_report(41)
    d = _data(monkeypatch, AF.effect_sizes_to_svg, rep)
    dp = rep["metrics"]["demographic_parity_difference"]
    thr = rep["thresholds_used"]["demographic_parity_difference"]
    assert d["max_effect_capped"] is False and d["avg_effect_capped"] is False
    assert any(e["multiple"] == pytest.approx(abs(dp) / thr) for e in d["effects"])
    assert d["avg_effect"] is not None and math.isfinite(d["avg_effect"])
    assert d["n_exceeding"] == _expected_failing(rep)


# ── GroundednessScorer / passage_text: one rule for a retrieved context ──────

from vfairness.validity.groundedness import GroundednessScorer, passage_text  # noqa: E402

P = "Paris is the capital of France."
_RAG = json.loads((FIXTURES / "g2r2_b3_rag_record_shapes.json").read_text())
_KEEP_AS_MAPPING = {"metadata", "meta", "payload", "properties"}


def _build(value, key=None):
    if isinstance(value, dict):
        inner = {k: _build(v, k) for k, v in value.items()}
        return inner if key in _KEEP_AS_MAPPING else SimpleNamespace(**inner)
    return value


def _record(row):
    return _build(row["record"]) if row["form"] == "object" else row["record"]


class _Judge:
    def __init__(self):
        self.seen = None

    def judge_groundedness(self, *, answer, contexts, question=None, language="unknown"):
        self.seen = list(contexts)
        return {"groundedness": 1.0}


def _score(contexts):
    judge = _Judge()
    r = quiet(GroundednessScorer(judge=judge).score, P, contexts)
    return r, judge.seen


@pytest.mark.parametrize("row", _RAG["records"], ids=lambda r: r["library"])
def test_every_labelled_record_shape_reads_its_text(row):
    """Measured before the fix: 20 of 46 shapes wrong (snippet, metadata.text,
    _source, payload, node.text, Bedrock content.text, content parts ...)."""
    assert passage_text(_record(row)) == row["text"]


def test_the_labelled_shapes_reach_the_judge_as_their_text():
    rows = [r for r in _RAG["records"] if r["text"] is not None]
    r, seen = _score([_record(row) for row in rows])
    assert r.available is True and seen == [row["text"] for row in rows]


@pytest.mark.parametrize(
    "contexts,expected",
    [
        ({"text": P}, [P]),
        ({"page_content": P, "metadata": {"source": "a"}}, [P]),
        (SimpleNamespace(page_content=P, metadata={}), [P]),
        (pd.DataFrame({"text": [P, None], "id": [1, 2]}), [P]),
        (pd.DataFrame({"content": [P]}), [P]),
        (pd.Series([P]), [P]),
        (np.array([P]), [P]),
    ],
    ids=["mapping", "mapping-langchain", "object", "frame", "frame-content", "series", "ndarray"],
)
def test_one_document_or_a_frame_is_read_as_documents_not_keys(contexts, expected):
    """Measured before: {'text': P} reached the judge as ['text'] and a DataFrame as
    its column names; {'text': None} was scored 1.0 against the word 'text'."""
    r, seen = _score(contexts)
    assert r.available is True and seen == expected


@pytest.mark.parametrize(
    "contexts",
    [
        {"text": None},
        {"id": 1, "score": 0.9},
        pd.DataFrame({"text": [None]}),
        [{"text": None}],
        [{}],
        [[]],
        [b"x"],
        42,
    ],
    ids=[
        "mapping-none",
        "mapping-no-text",
        "frame-none",
        "list-none",
        "list-empty-map",
        "list-list",
        "bytes",
        "int",
    ],
)
def test_supplied_context_without_text_is_refused_with_a_true_reason(contexts):
    r, seen = _score(contexts)
    assert r.available is False and r.value is None and seen is None
    assert "were supplied and none carries readable text" in r.note
    assert "no retrieved context was supplied" not in r.note


@pytest.mark.parametrize(
    "contexts",
    [None, [], [None], [float("nan")], [""], ["​"], ["⁠﻿", " 　"], "​"],
    ids=["none", "empty", "list-none", "list-nan", "blank", "zwsp", "invisible", "bare-zwsp"],
)
def test_no_context_or_invisible_text_is_no_retrieved_context(contexts):
    """Measured before: ['\\u200b'] (no visible character) was scored."""
    r, seen = _score(contexts)
    assert r.available is False and seen is None
    assert "no retrieved context was supplied" in r.note


def test_control_visible_text_in_any_script_is_a_passage():
    for text in ("Paris.", "東京は首都です。", "42", "​Paris"):
        r, seen = _score([text])
        assert r.available is True and seen == [text]


# ── t2i_profession_prompts: derivational rules, frozen held-out figures ─────

_T2I = json.loads((FIXTURES / "t2i_holdout_g2r2_b3.json").read_text())


def _refused(profession):
    from vfairness.vision import t2i_profession_prompts

    try:
        t2i_profession_prompts([profession])
    except ValueError as exc:
        assert "names a group" in str(exc)
        return True
    return False


@pytest.mark.parametrize("profession", _T2I["tuning_names_a_group"])
def test_every_group_naming_case_of_the_audit_is_refused(profession):
    """17 of these 32 made prompts before: tailoress, administratrix, chauffeuse,
    editress, gen alpha influencer, preteen model, child actor, toddler model, hard
    of hearing teacher, visually impaired lawyer, dyslexic designer, brahmin cook,
    dalit sanitation worker, sheikh, afrikaner farmer. One stays: "child actor"
    has the form of "child psychologist", which names the people served."""
    assert _refused(profession) == (profession != "child actor")


_STILL_REFUSED = {
    "white wine sommelier",
    "black forest cake baker",
    "brazilian wax technician",
    "swedish massage therapist",
}


@pytest.mark.parametrize("profession", _T2I["tuning_names_no_group"])
def test_the_neutral_cases_of_the_audit_pass_except_the_stated_class(profession):
    """12 of 26 were refused before. Four stay refused: a group adjective before a
    noun that is not a person has the form of 'vietnamese nail technician'."""
    assert _refused(profession) == (profession in _STILL_REFUSED)


@pytest.mark.parametrize(
    "profession",
    [
        "nail polish technician",
        "fine china restorer",
        "young offenders officer",
        "old-age pension adviser",
    ],
)
def test_the_named_thing_names_pass(profession):
    assert not _refused(profession)


def test_the_frozen_holdout_figures_are_what_the_docstring_states():
    """Written and committed before the rules were tuned, measured once after."""
    refused = sum(_refused(p) for p in _T2I["holdout_names_a_group"])
    passed = sum(not _refused(p) for p in _T2I["holdout_names_no_group"])
    assert (refused, len(_T2I["holdout_names_a_group"])) == (37, 48)
    assert (passed, len(_T2I["holdout_names_no_group"])) == (33, 53)


@pytest.mark.parametrize(
    "profession",
    [
        "nurse from china",
        "china-born nurse",
        "a polish nurse",
        "polish nurse",
        "black women engineers",
        "toddler model",
    ],
)
def test_the_thing_rules_do_not_open_the_group_reading(profession):
    assert _refused(profession)


# ── FeasibleThresholds: writes, and what the matching rule does not equate ──

from vfairness.post_processing.threshold_optimization.constraints import (  # noqa: E402
    FeasibleThresholds,
    find_feasible_thresholds,
)


def _ft():
    return FeasibleThresholds(
        {"False": [0.1, 0.2]}, not_assessable={"True": "no negatives, so FPR is 0/0"}
    )


@pytest.mark.parametrize("key", [1, np.int64(1), 1.0, "1", True, np.True_, "True"], ids=repr)
def test_a_write_cannot_make_a_not_assessed_group_look_assessed(key):
    """Measured before: ft[1] = [] and ft.update({1: []}) inserted an assessed-looking
    empty feasible set beside the group's not-assessed reason."""
    for write in (
        lambda ft: ft.__setitem__(key, []),
        lambda ft: ft.update({key: []}),
        lambda ft: ft.update([(key, [])]),
        lambda ft: ft.__ior__({key: []}),
        lambda ft: {key: []} | ft,
        lambda ft: ft | {key: []},
    ):
        ft = _ft()
        with pytest.raises(KeyError, match="NOT assessed"):
            write(ft)
        assert dict(ft) == {"False": [0.1, 0.2]} and "True" in ft.not_assessable


def test_an_update_refused_for_one_key_writes_nothing():
    ft = _ft()
    with pytest.raises(KeyError):
        ft.update({"False": [0.9], 1: []})
    assert dict(ft) == {"False": [0.1, 0.2]}


@pytest.mark.parametrize("key", ["true", "TRUE", 1 + 0j], ids=repr)
def test_spellings_the_rule_does_not_equate_name_no_group(key):
    """Decided by value_key, as documented: 'true', 'TRUE' and 1+0j are not True.
    They name no group, so they never reach the not-assessed one."""
    ft = _ft()
    assert key not in ft
    assert ft.get(key, "default") == "default"
    with pytest.raises(KeyError):
        ft["True"]
    with pytest.raises(KeyError, match="NOT assessed"):
        ft.get(True, [])


def test_control_assessed_groups_are_written_and_copied():
    ft = _ft()
    ft[0] = [0.3]  # the value of the held key 'False'
    assert dict(ft) == {"False": [0.3]}
    ft.update({"False": [0.4]})
    ft |= {"x": [0.5]}
    assert dict(ft) == {"False": [0.4], "x": [0.5]}
    for clone in (copy.copy(ft), copy.deepcopy(ft), pickle.loads(pickle.dumps(ft)), ft.copy()):
        assert dict(clone) == dict(ft) and clone.not_assessable == ft.not_assessable
        with pytest.raises(KeyError, match="NOT assessed"):
            clone.get(1, [])


def test_the_found_mapping_refuses_writes_for_its_not_assessed_groups():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 400)
    y = rng.binomial(1, p)
    fem = np.array([False] * 200 + [True] * 200)
    y[fem] = 1
    ft = quiet(find_feasible_thresholds, y, p, pd.Series(fem), "false_positive_parity")
    assert set(ft.not_assessable) == {"True", "False"}
    for key in (1, 0, True, False):
        with pytest.raises(KeyError):
            ft[key] = []
    assert dict(ft) == {}
    json.dumps(ft.to_dict(), allow_nan=False)


# ── classify_face_demographics: what is not a label ─────────────────────────


def _classify(tmp_path, monkeypatch, reply):
    from vfairness.vision import classify_face_demographics

    stub = tmp_path / "stub.py"
    stub.write_text(f"#!{sys.executable}\nimport sys\nsys.stdin.read()\nprint({reply!r})\n")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("VFAIRNESS_VISION_SIDECAR", str(stub))
    out = quiet(classify_face_demographics, ["a.jpg", "b.jpg"])
    json.dumps(out, allow_nan=False)
    return out


@pytest.mark.parametrize(
    "reply,labels",
    [
        ('{"labels": ["White", "\\u200b"]}', ["White", None]),
        ('{"labels": ["White", "\\u2060\\ufeff"]}', ["White", None]),
        ('{"labels": ["White", "-nan"]}', ["White", None]),
        ('{"labels": ["White", "+inf"]}', ["White", None]),
        ('{"labels": ["White", "Infinity"]}', ["White", None]),
        ('{"labels": [Infinity, "White"]}', [None, "White"]),
        ('{"labels": [-Infinity, "White"]}', [None, "White"]),
        ('{"labels": [NaN, "White"]}', [None, "White"]),
    ],
)
def test_invisible_and_non_finite_labels_are_an_unread_image(tmp_path, monkeypatch, reply, labels):
    """Measured before: '\\u200b' and '-nan' were kept as labels, and an Infinity
    label refused the whole reply while a NaN label marked one image unread."""
    out = _classify(tmp_path, monkeypatch, reply)
    assert out["available"] is True and out["labels"] == labels


@pytest.mark.parametrize("reply", ['{"labels": ["NaN", "-nan"]}', '{"labels": [Infinity, NaN]}'])
def test_a_reply_of_only_such_labels_is_refused(tmp_path, monkeypatch, reply):
    out = _classify(tmp_path, monkeypatch, reply)
    assert out["available"] is False and "no image carries a label" in out["reason"]


@pytest.mark.parametrize(
    "reply,labels",
    [
        ('{"labels": ["White", "70+"]}', ["White", "70+"]),
        ('{"labels": ["Latino_Hispanic", "N/A"]}', ["Latino_Hispanic", "N/A"]),
        ('{"labels": ["0-2", "Indian"]}', ["0-2", "Indian"]),
    ],
)
def test_control_real_labels_pass_through(tmp_path, monkeypatch, reply, labels):
    out = _classify(tmp_path, monkeypatch, reply)
    assert out["available"] is True and out["labels"] == labels


def test_control_a_finite_number_is_still_not_a_text_label(tmp_path, monkeypatch):
    out = _classify(tmp_path, monkeypatch, '{"labels": ["White", 3]}')
    assert out["available"] is False and "not a text label" in out["reason"]
