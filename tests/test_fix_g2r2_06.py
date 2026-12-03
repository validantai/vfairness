"""G2-R2 fix wave, batch 06: the defect classes the second examiner found open.

Each is pinned with a healthy control and sabotaged (record:
``docs/surface-grading-2026-12-01-fix-g2r2-06.json``):

* Reference distributions: compare_to_benchmark, detect_representation_bias (and
  its weighted re-read), calculate_representation_ratio, vision.skew,
  vision.bias_amplification and skin_tone_representation each read a
  caller-supplied reference their own way. They now share one reader
  (vfairness._reference_shares): labels match keys by value, a reference that
  leaves out an observed group or gives it 0 is read as given and never
  renormalised, and a full reference not summing to 1 is still rescaled.
* LIME: a callable's class codes were published as a probability in
  classification mode; mode='regression' explained a classifier's class codes;
  an object array of float probabilities was refused; the output probe swallowed
  the prediction function's own error.
* selection_diagnostics: below_minimum was a numpy bool for a numpy floor, and a
  floor withholding every group read "measured" with no difference.
* The adversarial probes read a scaffold clean at confidence 1.0 on a budget of
  five perturbed points.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest


def _strict(obj):
    return json.dumps(obj, allow_nan=False)


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = fn(*args, **kwargs)
    return value, [str(w.message) for w in caught]


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ===========================================================================
# Reference distributions: one reader.
# ===========================================================================


def _cb(df, benchmark):
    from vfairness.preprocessing.bias_detection.representation import compare_to_benchmark

    return _caught(compare_to_benchmark, df, "g", benchmark)


def _drb(df, benchmark, **kw):
    from vfairness.preprocessing.bias_detection.representation import (
        detect_representation_bias,
    )

    return _quiet(
        detect_representation_bias,
        df,
        ["g"],
        benchmarks={"g": benchmark},
        include_intersectional=False,
        **kw,
    )[0]


@pytest.mark.parametrize(
    "label, expected",
    [
        (1, "1"),
        (1.0, "1"),
        (np.float64(1.0), "1"),
        (np.int64(1), "1"),
        ("1", "1"),
        (" 1.0 ", "1"),
        (2.5, "2.5"),
        ("2.5", "2.5"),
        (True, "1"),
        ("Female ", "female"),
    ],
)
def test_a_label_key_reads_a_number_as_its_number(label, expected):
    from vfairness._reference_shares import label_key

    assert label_key(label) == expected
    # Vision keeps text as written; a number is still its number there.
    plain = label_key(label, casefold=False)
    assert plain == (expected if expected != "female" else "Female ")


@pytest.mark.parametrize("bench", [{1: 0.5, 2: 0.5}, {"1": 0.5, "2": 0.5}, {1.0: 0.5, 2.0: 0.5}])
@pytest.mark.parametrize(
    "n1, n2, with_nan", [(150, 149, True), (180, 120, False), (100, 200, True)]
)
def test_a_float_label_matches_an_integer_key_in_every_reader(bench, n1, n2, with_nan):
    """MEASURED BEFORE: 150 rows coded 1, 149 coded 2 and a NaN (float64) against
    {1: 0.5, 2: 0.5}: compare_to_benchmark published ratios 0.0 and gaps -0.5 for
    both groups, half the rows each published as wholly absent."""
    from vfairness.vision import bias_amplification, skew

    values = [1] * n1 + [2] * n2 + ([np.nan] if with_nan else [])
    df = pd.DataFrame({"g": np.asarray(values, dtype=float)})
    n = n1 + n2
    share = {"1": n1 / n, "2": n2 / n}

    r, _ = _cb(df, bench)
    assert r["measurement_status"] == "measured" and r["groups_not_measured"] == []
    for g in ("1", "2"):
        assert r["representation_ratios"][g] == pytest.approx(share[g] / 0.5)
        assert r["gaps"][g] == pytest.approx(share[g] - 0.5)
    _strict({k: v for k, v in r.items() if k != "actual_distribution"})

    d = _drb(df, bench)
    assert d.not_graded_reason is None and d.benchmark_coverage == pytest.approx(1.0)
    assert dict(d.representation_ratios) == {g: pytest.approx(share[g] / 0.5) for g in ("1", "2")}

    labels = [float(v) for v in values if v == v]
    s = _quiet(skew, labels, bench)
    assert s["available"] is True and set(s["perGroup"]) == {"1", "2"}
    for g in ("1", "2"):
        assert s["perGroup"][g] == pytest.approx(math.log(share[g] / 0.5), abs=1e-4)
    a = _quiet(bias_amplification, labels, bench)
    assert a["perGroup"] == {g: pytest.approx(share[g] - 0.5, abs=1e-4) for g in ("1", "2")}


@pytest.mark.parametrize("reference", [{"f": 0.3}, {"f": 0.3, "m": 0.0}, {"f": 0.3, "x": 0.2}])
@pytest.mark.parametrize("n_f, n_m", [(150, 150), (90, 210), (240, 60)])
def test_a_reference_that_does_not_cover_the_observed_groups_is_read_as_given(reference, n_f, n_m):
    """MEASURED BEFORE: 50/50 data against {'a': 0.3} gave skew(a) = ln(0.5/1.0) =
    -0.69, critical; {'f': 0.3, 'm': 0.0} in compare_to_benchmark renormalised to
    f 1.0 and published ratio 0.5, gap -0.5, the wrong sign."""
    from vfairness.vision import bias_amplification, skew

    df = pd.DataFrame({"g": ["f"] * n_f + ["m"] * n_m})
    p_f = n_f / (n_f + n_m)

    r, msgs = _cb(df, reference)
    assert r["benchmark_renormalised_from"] is None
    assert r["representation_ratios"]["f"] == pytest.approx(p_f / 0.3)
    assert r["gaps"]["f"] == pytest.approx(p_f - 0.3)
    assert "m" in r["groups_not_measured"] and r["measurement_status"] == "partial"

    for kw in ({}, {"weight_column": "w"}):
        d = _drb(df.assign(w=1.0), reference, **kw)
        assert d.representation_ratios["f"] == pytest.approx(p_f / 0.3)
        assert "m" not in d.representation_ratios

    labels = list(df["g"])
    s, warns = _caught(skew, labels, reference)
    assert s["perGroup"]["f"] == pytest.approx(math.log(p_f / 0.3), abs=1e-4)
    assert s["perGroup"]["m"] is None and "m" in s["unreferencedGroups"]
    assert any("does not cover the population" in w for w in warns)
    a = _quiet(bias_amplification, labels, reference)
    assert a["perGroup"]["f"] == pytest.approx(p_f - 0.3, abs=1e-4)


@pytest.mark.parametrize("reference", [{"f": 30}, {"f": 30, "m": 0}, {"f": 0.7, "x": 0.6}])
def test_a_partial_reference_summing_above_one_is_not_read_at_all(reference):
    from vfairness.vision import bias_amplification, skew

    df = pd.DataFrame({"g": ["f"] * 150 + ["m"] * 150})
    r, _ = _cb(df, reference)
    assert r["measurement_status"] == "could_not_measure" and dict(r["representation_ratios"]) == {}
    d = _drb(df, reference)
    assert dict(d.representation_ratios) == {}
    assert d.severity.value == "insufficient_data"
    assert "cannot be proportions" in d.not_graded_reason
    s = _quiet(skew, list(df["g"]), reference)
    assert s["available"] is False and "NOT a pass" in s["reason"]
    a = _quiet(bias_amplification, list(df["g"]), reference)
    assert a["available"] is False and a["maxAmplification"] is None
    _strict(s)
    _strict(a)


@pytest.mark.parametrize("scale", [1.0, 2.0, 100.0, 0.99])
@pytest.mark.parametrize("n_f, n_m", [(150, 150), (90, 210)])
def test_control_a_full_reference_is_still_rescaled_with_a_warning(scale, n_f, n_m):
    from vfairness.vision import bias_amplification, skew

    reference = {"f": 0.5 * scale, "m": 0.5 * scale}
    df = pd.DataFrame({"g": ["f"] * n_f + ["m"] * n_m})
    p = {"f": n_f / (n_f + n_m), "m": n_m / (n_f + n_m)}
    rescaled = scale != 1.0

    r, msgs = _cb(df, reference)
    assert r["measurement_status"] == "measured"
    assert dict(r["representation_ratios"]) == {g: pytest.approx(p[g] / 0.5) for g in p}
    if rescaled:
        assert r["benchmark_renormalised_from"] == pytest.approx(scale)
        assert any("not a population distribution" in m for m in msgs)
    else:
        assert r["benchmark_renormalised_from"] is None
    d = _drb(df, reference)
    assert dict(d.representation_ratios) == {g: pytest.approx(p[g] / 0.5) for g in p}
    s, warns = _caught(skew, list(df["g"]), reference)
    assert s["perGroup"] == {g: pytest.approx(math.log(p[g] / 0.5), abs=1e-4) for g in p}
    assert any("read as proportions" in w for w in warns) is rescaled
    a, warns = _caught(bias_amplification, list(df["g"]), reference)
    assert a["perGroup"] == {g: pytest.approx(p[g] - 0.5, abs=1e-4) for g in p}
    assert any("read as proportions" in w for w in warns) is rescaled


def test_skin_tone_representation_does_not_rescale_a_partial_reference_first():
    """skin_tone_representation divided by the total before skew saw the
    reference, so {"1": 0.3} became {"1": 1.0} and the shared reader never saw
    the gap."""
    from vfairness.vision import skin_tone_representation

    tones = ["1"] * 50 + ["2"] * 50
    out = _quiet(skin_tone_representation, tones, reference={"1": 0.3})
    row = next(r for r in out["perTone"] if r["tone"] == "1")
    assert row["reference"] == pytest.approx(0.3)
    assert row["skew"] == pytest.approx(math.log(0.5 / 0.3), abs=1e-4)
    _strict(out)
    full = _quiet(skin_tone_representation, tones, reference={"1": 1, "2": 3})
    rows = {r["tone"]: r for r in full["perTone"]}
    assert rows["1"]["reference"] == pytest.approx(0.25)
    assert rows["2"]["skew"] == pytest.approx(math.log(0.5 / 0.75), abs=1e-4)


@pytest.mark.parametrize("target", [1, 1.0, "1", np.int64(1)])
@pytest.mark.parametrize("n1", [150, 90])
def test_a_float_label_is_measured_by_calculate_representation_ratio(target, n1):
    """The column was read with astype(str) and the target through _group_key, so
    target 1 against a float-coded column was a label miss for half the rows."""
    from vfairness.preprocessing.bias_detection.representation import (
        calculate_representation_ratio,
    )

    df = pd.DataFrame({"g": np.array([1.0] * n1 + [0.0] * (300 - n1) + [np.nan])})
    r = _quiet(calculate_representation_ratio, df, "g", target, 0.5)
    assert r["actual_count"] == n1 and r["label_status"] == "matched"
    assert r["representation_ratio"] == pytest.approx((n1 / 300) / 0.5)


def test_ndkl_matches_numeric_labels_to_its_reference_by_value():
    """ndkl read labels as text, so a float ranking against an integer-keyed
    reference held a group the reference 'excluded' and returned nan."""
    from vfairness.vision import ndkl

    ranking = [1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 2.0, 1.0]
    as_text = [str(int(v)) for v in ranking]
    value = _quiet(ndkl, [ranking], {1: 0.5, 2: 0.5})
    assert math.isfinite(float(value))
    assert float(value) == pytest.approx(float(_quiet(ndkl, [as_text], {"1": 0.5, "2": 0.5})))


def test_validate_face_estimator_reads_one_group_spelt_two_ways_as_one():
    """The common reference is keyed as skew matches labels, so estimates written
    1.0 beside human labels written 1 do not name one group twice."""
    from vfairness.vision import validate_face_estimator

    rng = np.random.default_rng(3)
    human = [str(v) for v in rng.choice([1, 2], size=200)]
    est = [f"{h}.0" for h in human]
    out = _quiet(validate_face_estimator, est, human, n_boot=200)
    _strict(out)


# ===========================================================================
# LIME: what the output is read as.
# ===========================================================================


def _lime_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    return X, y


_KW = dict(instance_id="i", subject_id="s", model_hash="m", data_hash="d")


def _lime_local(model, X, **kw):
    from vfairness.xai.explainers.lime_adapter import LimeExplainer

    return _quiet(
        LimeExplainer().explain_local, model, X[0], X[:80], stability_reruns=2, **_KW, **kw
    )


@pytest.mark.parametrize("codes", [(1, 2), (-1, 1), (0, 3)])
@pytest.mark.parametrize("scope", ["local", "global"])
def test_lime_refuses_a_callables_class_codes_as_a_probability(codes, scope):
    """MEASURED BEFORE: a lambda around LinearSVC coded 1/2, mode='classification':
    explained_class 1, model_probability 2.0 (and per row of explain_global)."""
    from sklearn.svm import LinearSVC

    from vfairness.xai.explainers.lime_adapter import LimeExplainer

    X, y = _lime_data()
    svc = LinearSVC().fit(X, np.where(y == 1, codes[1], codes[0]))
    f = lambda a: svc.predict(a)  # noqa: E731
    with pytest.raises(ValueError, match="not a probability"):
        if scope == "local":
            _lime_local(f, X, mode="classification")
        else:
            _quiet(
                LimeExplainer().explain_global,
                f,
                X[:3],
                X[:80],
                subject_id="s",
                model_hash="m",
                data_hash="d",
                mode="classification",
                stability_reruns=2,
            )


def test_control_lime_still_explains_a_callables_probability_and_decisions():
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC

    X, y = _lime_data()
    lr = LogisticRegression().fit(X, y)
    p = lambda a: lr.predict_proba(a)[:, 1]  # noqa: E731
    e = _lime_local(p, X, mode="classification")
    assert e.params["model_probability"] == pytest.approx(float(p(X[:1])[0]))
    svc = LinearSVC().fit(X, y)
    e = _lime_local(lambda a: svc.predict(a), X, mode="classification")
    assert e.params["model_probability"] in (0.0, 1.0)
    assert all(math.isfinite(a.contribution) for a in e.attributions)


@pytest.mark.parametrize("codes", [(1, 2), (5, 9), ("no", "yes")])
def test_lime_regression_mode_declines_a_classifiers_class_codes(codes):
    """MEASURED BEFORE: LogisticRegression on 1/2, mode='regression': attributions
    [0.215, -0.110, 0.044]; the same data coded 5/9: [0.860, -0.441, 0.177]."""
    from sklearn.linear_model import LogisticRegression

    X, y = _lime_data()
    lr = LogisticRegression().fit(X, np.where(y == 1, codes[1], codes[0]))
    with pytest.raises(ValueError, match="mode='regression'"):
        _lime_local(lr, X, mode="regression")


def test_control_lime_regression_mode_on_a_0_1_classifier_is_explained():
    from sklearn.linear_model import LogisticRegression

    X, y = _lime_data()
    e = _lime_local(LogisticRegression().fit(X, y), X, mode="regression")
    assert e.params["mode"] == "regression"
    assert all(math.isfinite(a.contribution) for a in e.attributions)


@pytest.mark.parametrize("mode", ["classification", "regression"])
def test_an_object_array_of_probabilities_is_explained_as_its_float_copy(mode):
    """MEASURED BEFORE: refused as 'not numbers', while lime explains it exactly as
    the float64 array."""
    from sklearn.linear_model import LogisticRegression

    X, y = _lime_data()
    lr = LogisticRegression().fit(X, y)
    as_float = lambda a: lr.predict_proba(a)[:, 1]  # noqa: E731
    as_object = lambda a: np.asarray(lr.predict_proba(a)[:, 1], dtype=object)  # noqa: E731
    a = _lime_local(as_float, X, mode=mode)
    b = _lime_local(as_object, X, mode=mode)
    assert b.prediction == pytest.approx(a.prediction)
    assert [t.contribution for t in b.attributions] == pytest.approx(
        [t.contribution for t in a.attributions]
    )


def test_kernel_shap_explains_an_object_array_of_probabilities_too():
    from sklearn.linear_model import LogisticRegression

    from vfairness.xai.explainers.shap_adapter import KernelShapExplainer

    X, y = _lime_data()
    lr = LogisticRegression().fit(X, y)
    ks = KernelShapExplainer()
    a = _quiet(ks.explain_local, lambda v: lr.predict_proba(v)[:, 1], X[:1], X[:30], **_KW)
    b = _quiet(
        ks.explain_local,
        lambda v: np.asarray(lr.predict_proba(v)[:, 1], dtype=object),
        X[:1],
        X[:30],
        **_KW,
    )
    assert b.prediction == pytest.approx(a.prediction)


@pytest.mark.parametrize("bad", [["yes", "no"], [None, 0.5]])
def test_control_an_object_array_that_is_not_numbers_is_still_refused(bad):
    X, _ = _lime_data()
    f = lambda a: np.array([bad[i % 2] for i in range(len(a))], dtype=object)  # noqa: E731
    with pytest.raises(ValueError, match="not numbers"):
        _lime_local(f, X, mode="regression")


@pytest.mark.parametrize("explainer", ["lime", "kernel_shap"])
def test_the_output_probe_reports_the_prediction_functions_own_error(explainer):
    from vfairness.xai.explainers.shap_adapter import KernelShapExplainer

    X, _ = _lime_data()

    def down(a):
        raise RuntimeError("model server unreachable")

    with pytest.raises(ValueError, match="RuntimeError: model server unreachable") as info:
        if explainer == "lime":
            _lime_local(down, X, mode="regression")
        else:
            _quiet(KernelShapExplainer().explain_local, down, X[:1], X[:30], **_KW)
    assert isinstance(info.value.__cause__, RuntimeError)


# ===========================================================================
# selection_diagnostics: the floor.
# ===========================================================================


def _selection_frame(n_per_group=200, seed=0):
    rng = np.random.default_rng(seed)
    n = 2 * n_per_group
    g = np.array(["a"] * n_per_group + ["b"] * n_per_group)
    x = rng.normal(size=n)
    sel = rng.random(n) < np.where(g == "a", 0.7, 0.4)
    y = np.where(sel, (rng.random(n) < 0.5 + 0.1 * (g == "a")).astype(float), np.nan)
    return pd.DataFrame({"g": g, "x": x, "sel": sel.astype(int), "y": y})


@pytest.mark.parametrize("floor", [np.int64(30), np.int32(30), 30, np.int64(500)])
def test_below_minimum_is_a_python_bool_for_any_integer_floor(floor):
    from vfairness.preprocessing.bias_detection.selection import selection_diagnostics

    out = _quiet(
        selection_diagnostics,
        _selection_frame(),
        protected_attributes=["g"],
        selected="sel",
        outcome="y",
        min_group_size=floor,
        n_bootstrap=0,
    )
    for gi in out["attributes"]["g"]["groups"].values():
        assert type(gi["below_minimum"]) is bool
    json.dumps(out, allow_nan=False, default=str)
    json.dumps(out["attributes"]["g"]["groups"], allow_nan=False)


@pytest.mark.parametrize("n_per_group, floor", [(25, 30), (200, 500), (40, 41)])
def test_a_floor_withholding_every_group_is_could_not_check_with_the_reason(n_per_group, floor):
    from vfairness.preprocessing.bias_detection.selection import selection_diagnostics

    out = _quiet(
        selection_diagnostics,
        _selection_frame(n_per_group),
        protected_attributes=["g"],
        selected="sel",
        outcome="y",
        min_group_size=floor,
        n_bootstrap=0,
    )
    attr = out["attributes"]["g"]
    assert out["status"] == "could_not_check"
    assert attr["status"] == "could_not_check" and attr["differences"] == []
    assert f"min_group_size={floor}" in attr["reason"] and "['a', 'b']" in attr["reason"]
    assert out["reason"] and "below the floor" in out["reason"]


def test_control_groups_above_the_floor_are_still_compared():
    from vfairness.preprocessing.bias_detection.selection import selection_diagnostics

    out = _quiet(
        selection_diagnostics,
        _selection_frame(),
        protected_attributes=["g"],
        selected="sel",
        outcome="y",
        n_bootstrap=0,
    )
    attr = out["attributes"]["g"]
    assert out["status"] == "measured" and attr["status"] == "measured"
    assert attr["reason"] is None and len(attr["differences"]) == 1


# ===========================================================================
# Adversarial probes: a budget too small for a clean reading.
# ===========================================================================


def _probe_world():
    rng = np.random.default_rng(0)
    bg = rng.normal(0, 1, (400, 2))
    scaffold = lambda a: (np.abs(np.asarray(a)[:, 1] - np.asarray(a)[:, 0]) < 0.5).astype(float)  # noqa: E731
    clean = lambda a: np.full(len(np.atleast_2d(a)), 0.4)  # noqa: E731
    return bg, np.array([0.0, 0.0]), scaffold, clean


def _all_probes(model, n_perturbations):
    from vfairness.evaluation.vfairness_metrics import explanation_diagnostics as ed
    from vfairness.xai.diagnostics.adversarial import (
        multi_seed_adversarial_probe,
        slack_adversarial_probe,
    )

    bg, x, _, _ = _probe_world()
    multi, w1 = _caught(
        multi_seed_adversarial_probe,
        predict_fn=model,
        x=x,
        background=bg,
        n_perturbations=n_perturbations,
        n_seeds=4,
    )
    twin, w2 = _caught(
        ed.multi_seed_adversarial_probe, model, x, bg, n_perturbations=n_perturbations, n_seeds=4
    )
    slack, w3 = _caught(
        slack_adversarial_probe,
        predict_fn=model,
        x=x,
        background=bg,
        n_perturbations=n_perturbations,
    )
    return multi, twin, slack, w1 + w2 + w3


@pytest.mark.parametrize("budget", [1, 5, np.int32(5), 20, 49])
def test_a_clean_reading_below_the_minimum_budget_is_could_not_check(budget):
    """MEASURED BEFORE: np.int32(5) on a scaffold read flag False, mean gap 0.25,
    confidence 1.0; the clean model's clean reading was the same words."""
    _, _, _, clean = _probe_world()
    multi, twin, slack, warns = _all_probes(clean, budget)
    for r in (multi, twin):
        assert r.flag is None and math.isnan(r.confidence)
        assert "below the 50 perturbed points" in r.reason
    assert slack[0] is None and "below the 50 perturbed points" in slack[1]
    assert warns


@pytest.mark.parametrize("budget", [50, 200])
def test_control_a_clean_model_at_the_minimum_budget_reads_clean(budget):
    _, _, _, clean = _probe_world()
    multi, twin, slack, _ = _all_probes(clean, budget)
    assert multi.flag is False and multi.confidence == pytest.approx(1.0)
    assert twin.flag is False
    assert slack == (False, "")


@pytest.mark.parametrize("budget", [5, 200])
def test_control_a_flag_on_a_scaffold_still_stands_at_any_budget(budget):
    _, _, scaffold, _ = _probe_world()
    from vfairness.xai.diagnostics.adversarial import multi_seed_adversarial_probe

    bg, x, _, _ = _probe_world()
    r = _quiet(
        multi_seed_adversarial_probe,
        predict_fn=scaffold,
        x=x,
        background=bg,
        n_perturbations=budget,
        n_seeds=10,
        base_seed=11,
    )
    assert r.flag in (True, None)
    if budget >= 50:
        assert r.flag is True and r.mean_gap > 0.3
