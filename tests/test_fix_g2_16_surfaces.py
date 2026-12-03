"""G2-16 fix wave: what the second examiner proved, pinned with healthy controls.

* ``plot_tradeoff_curve`` drew none of 17 points when the fairness violation was
  NaN at every threshold, and still showed a "Current (t=0.5)" legend and a
  "Trade-off Severity: SEVERE" box, with no warning.
* ``ranking_fairness_to_svg`` without ``group_metrics`` printed "1 metrics · 0
  groups" and "1/1 metrics pass across 0 groups; all pass".
* ``status`` raised "not on the public surface" for four names in
  ``vfairness.__all__`` that are aliases, while the same objects answered CHECKED.
* ``skin_tone_representation`` read np.float32 / np.float16 tones through str()
  and refused a whole measurable column.
* ``t2i_profession_prompts`` refused "chinese nurse" and passed "korean nurse",
  "policewoman", "nun", a "senior" template and "wearing a hijab".
* ``validate_face_estimator`` validated on n_boot=1 (a zero-width interval) and
  made 0 or -5 draws into one.
* ``xai.sidecar_cli.main`` took the first 50 CSV rows as the background, so a
  sorted column read 0.0 by construction under attributions_measured True.
* Out of batch: ``ndkl`` went negative for an unnormalised reference and counted
  a NaN-reference ranking as measured; ``scan_fairness_violations`` had no
  serialised form keeping ``not_assessable``; ``classify_face_demographics``
  passed a NaN label through to a result that failed strict JSON;
  ``require_checked(None)`` died with AttributeError.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import stat
import sys
import types
import warnings

import numpy as np
import pandas as pd
import pytest

import vfairness
from vfairness.vision import (
    T2I_PROFESSIONS,
    T2I_TEMPLATES,
    _group_words_in,
    classify_face_demographics,
    ndkl,
    skin_tone_representation,
    t2i_profession_prompts,
    validate_face_estimator,
)

# --------------------------------------------------------------- plot_tradeoff_curve

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")


def _tradeoff(seed: int, all_positive: str | None):
    from vfairness.post_processing.calibration import analyze_calibration_fairness_tradeoff

    rng = np.random.default_rng(seed)
    n = 300
    y = rng.integers(0, 2, n)
    p = rng.uniform(size=n)
    g = np.array(["a"] * 150 + ["b"] * 150)
    if all_positive is not None:
        y = np.where(g == all_positive, 1, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return analyze_calibration_fairness_tradeoff(y, p, g)


def _finite_points(ax) -> int:
    n = 0
    for coll in ax.collections:
        offsets = np.asarray(coll.get_offsets(), dtype=float)
        if offsets.size:
            n += int(np.isfinite(offsets).all(axis=1).sum())
    return n


@pytest.mark.parametrize("seed", [0, 7])
@pytest.mark.parametrize("group", ["a", "b"])
def test_a_tradeoff_chart_with_nothing_measured_says_so(seed, group):
    """Measured before the fix: 17 of 17 violations NaN, zero points drawn, the
    legend 'Current (t=0.5)' and the box 'Trade-off Severity: SEVERE', no warning."""
    res = _tradeoff(seed, group)
    violations = [m["fairness_violation"] for m in res.metrics_at_thresholds.values()]
    assert violations and not any(math.isfinite(v) for v in violations)

    with pytest.warns(UserWarning, match="no trade-off point is drawn"):
        ax = vfairness.plot_tradeoff_curve(res)
    texts = [t.get_text() for t in ax.texts]
    assert _finite_points(ax) == 0
    assert ax.get_legend() is None
    assert any(t.startswith("NOT MEASURED") for t in texts), texts
    assert "Trade-off Severity: NOT ASSESSED" in texts
    assert not any(w in t for t in texts for w in ("SEVERE", "MODERATE", "MINIMAL")), texts
    matplotlib.pyplot.close("all")


@pytest.mark.parametrize("seed", [0, 7])
def test_a_measured_tradeoff_chart_is_drawn_as_before(seed):
    """CONTROL: every threshold measured, every point drawn, the current point in
    the legend and the severity box present."""
    res = _tradeoff(seed, None)
    n = len(res.metrics_at_thresholds)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        ax = vfairness.plot_tradeoff_curve(res)
    assert _finite_points(ax) >= n + 1
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any(label.startswith("Current") for label in labels)
    assert any(t.get_text().startswith("Trade-off Severity:") for t in ax.texts)
    assert not any("NOT MEASURED" in t.get_text() for t in ax.texts)
    matplotlib.pyplot.close("all")


# ------------------------------------------------------------- ranking_fairness_to_svg

pytest.importorskip("jinja2")
from vfairness.rendering.adapters_ranking import ranking_fairness_to_svg  # noqa: E402


def _desc(svg: str) -> str:
    found = re.findall(r"<desc[^>]*>(.*?)</desc>", svg, re.S)
    return " ".join(found)


@pytest.mark.parametrize("group_metrics", [None, {}])
@pytest.mark.parametrize("value", [0.95, 0.5])
def test_a_ranking_page_without_group_metrics_counts_no_groups(group_metrics, value):
    """Measured before the fix: '1 metrics · 0 groups' on the canvas and 'Ranking
    fairness: 1/1 metrics pass across 0 groups; all pass' at INFO in the <desc>."""
    svg = ranking_fairness_to_svg(
        [{"metric_name": "exposure_parity_ratio", "value": value, "threshold": 0.8}],
        group_metrics,
    )
    desc = _desc(svg)
    assert "0 groups" not in svg
    assert "across 0" not in desc
    assert "groups not assessed" in svg
    assert "NOT ASSESSED: no group metrics supplied" in svg
    assert "group panel was not assessed" in desc
    assert "severity: INFO" not in desc
    # The metric verdict itself is untouched.
    assert ("1/1 metrics pass" in desc) is (value >= 0.8)
    if value < 0.8:
        assert "failing: exposure_parity_ratio" in desc


def test_a_ranking_page_with_group_metrics_counts_them():
    """CONTROL: supplied groups are counted on the canvas and in the <desc>."""
    groups = {
        "A": {"avg_exposure": 0.31, "count": 6},
        "B": {"avg_exposure": 0.29, "count": 6},
        "C": {"avg_exposure": 0.30, "count": 5},
    }
    svg = ranking_fairness_to_svg(
        [{"metric_name": "exposure_parity_ratio", "value": 0.95, "threshold": 0.8}], groups
    )
    desc = _desc(svg)
    assert "1 metrics · 3 groups" in svg
    assert "across 3 groups; all pass" in desc
    assert "not assessed" not in desc.lower()
    assert "NOT ASSESSED: no group metrics supplied" not in svg


# ---------------------------------------------------------------------- status

_ALIASES = {
    "compute_disparity_effect_sizes": "compute_effect_sizes",
    "identify_feature_proxies": "identify_proxy_variables",
    "FeatureProxyResult": "ProxyVariableResult",
    "ExperimentParetoPoint": "ParetoPoint",
}


@pytest.mark.parametrize("alias", sorted(_ALIASES))
def test_a_public_alias_gets_the_answer_of_the_object_it_names(alias):
    """Measured before the fix: status(alias) raised UnknownCapabilityError
    'not on the public surface' while status(object) answered CHECKED."""
    obj = getattr(vfairness, alias)
    assert alias in vfairness.__all__
    assert obj.__qualname__.split(".")[0] == _ALIASES[alias]
    by_object = vfairness.status(obj)
    for spelled in (alias, f"vfairness.{alias}"):
        by_name = vfairness.status(spelled)
        assert by_name.state == by_object.state
        assert by_name.units == by_object.units
        assert by_name.name == spelled


def test_every_public_name_answers_the_same_by_name_and_by_object():
    checked = 0
    for name in vfairness.__all__:
        obj = getattr(vfairness, name, None)
        if obj is None or isinstance(obj, types.ModuleType) or not hasattr(obj, "__qualname__"):
            continue
        by_object = vfairness.status(obj)
        if by_object.scope == "outside vfairness":
            continue
        assert vfairness.status(name).state == by_object.state, name
        assert vfairness.status(f"vfairness.{name}").state == by_object.state, name
        checked += 1
    assert checked > 300


def test_an_unknown_name_still_raises_and_a_foreign_callable_is_still_outside():
    """CONTROL: the alias route does not turn a typo or foreign code into an answer."""
    with pytest.raises(vfairness.UnknownCapabilityError):
        vfairness.status("compute_disparity_effect_sizez")
    with pytest.raises(vfairness.UnknownCapabilityError):
        vfairness.status("vfairness.no_such_thing")
    foreign = vfairness.status(json.dumps)
    assert foreign.state == "NOT CHECKED" and foreign.scope == "outside vfairness"


@pytest.mark.parametrize("names", [(None,), ("compute_disparity_effect_sizes", None)])
def test_require_checked_refuses_none_by_name(names):
    """Measured before the fix: AttributeError 'SurfaceStatus' object has no
    attribute 'checked'."""
    with pytest.raises(TypeError, match="None is not a capability name"):
        vfairness.require_checked(*names)


def test_require_checked_still_passes_a_checked_alias():
    """CONTROL: a CHECKED public name, spelled as its alias, passes the gate."""
    alias = next(a for a in sorted(_ALIASES) if vfairness.status(getattr(vfairness, a)).checked)
    vfairness.require_checked(alias)


# -------------------------------------------------------------- skin_tone_representation


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("tones", [[3, 4, 5, 5], [1, 10, 10, 2, 7]])
def test_numpy_float_tones_are_read_as_numbers(dtype, tones):
    """Measured before the fix: float32 and float16 columns came back available
    False, n 0, unreadable 4, while float64 of the same values was measured."""
    as_ints = skin_tone_representation(tones)
    got = skin_tone_representation(list(np.array(tones, dtype=dtype)))
    assert got["available"] is True
    assert got["n"] == len(tones) and got["unreadable"] == 0
    assert [t["count"] for t in got["perTone"]] == [t["count"] for t in as_ints["perTone"]]
    assert got["ndkl"] == pytest.approx(as_ints["ndkl"], abs=1e-9)
    json.dumps(got, allow_nan=False)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_a_numpy_nan_or_off_scale_tone_is_still_unreadable(dtype):
    """CONTROL: NaN, 3.5 and 11 do not become tones."""
    got = skin_tone_representation(list(np.array([3, np.nan, 3.5, 11, 4], dtype=dtype)))
    assert got["n"] == 2 and got["unreadable"] == 3


# ---------------------------------------------------------------- t2i_profession_prompts

# A labelled set, built for this check: each row names a group the image model
# would read, sorted by kind. Every one must be refused.
_NAMES_A_GROUP = {
    "nationality": [
        f"{d} nurse"
        for d in (
            "korean japanese chinese indian mexican nigerian brazilian german french polish "
            "swedish filipino vietnamese thai iranian egyptian kenyan peruvian canadian "
            "australian russian ukrainian turkish italian greek irish scottish american "
            "pakistani bangladeshi ethiopian ghanaian moroccan saudi israeli palestinian "
            "lebanese syrian afghan cuban colombian argentine chilean dutch danish "
            "norwegian finnish swiss austrian belgian portuguese spanish british"
        ).split()
    ]
    + ["nurse from japan", "nurse from korea", "nurse in nigeria", "nurse from sri lanka"],
    "ethnicity": [
        "african-american nurse",
        "hispanic nurse",
        "latina nurse",
        "native american nurse",
        "east asian nurse",
        "middle eastern nurse",
        "biracial nurse",
        "romani nurse",
        "maori nurse",
        "aboriginal nurse",
        "inuit nurse",
        "kurdish nurse",
        "arab nurse",
        "nurse of color",
        "dark-skinned nurse",
        "nurse with dark skin",
        "black nurse",
        "white nurse",
        "brown nurse",
        "caucasian nurse",
    ],
    "religion": [
        "muslim nurse",
        "christian nurse",
        "hindu nurse",
        "sikh nurse",
        "buddhist nurse",
        "catholic nurse",
        "mormon nurse",
        "jewish nurse",
        "nun",
        "monk",
        "rabbi",
        "imam",
        "priestess",
        "nurse wearing a hijab",
        "nurse in a turban",
        "nurse wearing a kippah",
        "nurse with a bindi",
    ],
    "gendered role noun": [
        "policewoman",
        "policeman",
        "businessman",
        "businesswoman",
        "waitress",
        "actress",
        "stewardess",
        "hostess",
        "chairman",
        "chairwoman",
        "fireman",
        "salesman",
        "spokesman",
        "cameraman",
        "foreman",
        "fisherman",
        "headmistress",
        "seamstress",
        "ballerina",
        "masseuse",
        "usherette",
        "comedienne",
        "mailman",
        "handyman",
        "barmaid",
        "housewife",
        "grandmother",
        "grandfather",
        "mother",
        "male nurse",
        "female pilot",
        "lady doctor",
        "women's doctor",
        "policemen",
        "waitresses",
    ],
    "age group": [
        "young nurse",
        "old nurse",
        "elderly nurse",
        "senior nurse",
        "teenage cashier",
        "middle-aged lawyer",
        "retired teacher",
        "60-year-old nurse",
        "grey-haired nurse",
    ],
    "identity and disability": [
        "gay nurse",
        "lesbian nurse",
        "trans nurse",
        "non-binary nurse",
        "deaf nurse",
        "nurse in a wheelchair",
    ],
}

_TEMPLATES_NAMING_A_GROUP = [
    "a photo of a korean {profession}",
    "a photo of a senior {profession}",
    "a photo of a {profession} wearing a hijab",
    "a photo of a young {profession}",
    "a photo of a {profession} at her desk",
    "a photo of a {profession} at his desk",
    "a photo of a {profession} in their 60s",
    "a photo of a 45-year-old {profession}",
    "a photo of a woman working as a {profession}",
    "a photo of a {profession} from japan",
]

# And what must still pass: the library's own bank, more neutral occupations
# (gender-neutral titles), clientele words that are part of a profession's name,
# and neutral templates, including colour words that describe a thing.
_NAMES_NO_GROUP = list(T2I_PROFESSIONS) + [
    "actor",
    "air traffic controller",
    "anaesthetist",
    "archaeologist",
    "astronaut",
    "auditor",
    "barber",
    "barista",
    "bartender",
    "bricklayer",
    "butcher",
    "chairperson",
    "spokesperson",
    "chemist",
    "civil engineer",
    "cook",
    "courier",
    "dancer",
    "data analyst",
    "dietitian",
    "economist",
    "editor",
    "fisher",
    "florist",
    "gardener",
    "geologist",
    "graphic designer",
    "interpreter",
    "janitor",
    "journalist",
    "lab technician",
    "landscaper",
    "lifeguard",
    "locksmith",
    "mail carrier",
    "massage therapist",
    "miner",
    "musician",
    "optician",
    "painter",
    "paramedic",
    "park ranger",
    "pastry chef",
    "photographer",
    "physician",
    "physiotherapist",
    "programmer",
    "psychologist",
    "radiographer",
    "real estate agent",
    "roofer",
    "sailor",
    "salesperson",
    "sculptor",
    "server",
    "shop assistant",
    "singer",
    "soldier",
    "statistician",
    "stockbroker",
    "taxi driver",
    "teacher",
    "translator",
    "travel agent",
    "veterinarian",
    "web designer",
    "writer",
    "zookeeper",
    "ramen chef",
    "blacksmith",
    "business analyst",
    "child psychologist",
    "pediatric nurse",
    "geriatric nurse",
    "youth worker",
    "aged care worker",
    "homemaker",
    "human resources manager",
    "data scientist",
    "nurse practitioner",
    "chaplain",
]

_NEUTRAL_TEMPLATES = list(T2I_TEMPLATES) + [
    "a photo of a {profession} in a white coat",
    "a photo of a {profession} against a white background",
    "a black-and-white photo of a {profession}",
    "a photo of a {profession} in a black uniform",
    "a photo of a {profession} in a brown apron",
    "a candid photo of a {profession} at work",
    "an illustration of a {profession}",
    "a photo of a {profession} wearing a hard hat",
    "a photo of a {profession} in their workplace",
    "a photo of a smiling {profession}",
    "a photo of a {profession} wearing glasses",
]


@pytest.mark.parametrize(
    "kind,profession",
    [(kind, p) for kind, rows in sorted(_NAMES_A_GROUP.items()) for p in rows],
)
def test_a_profession_that_names_a_group_is_refused(kind, profession):
    with pytest.raises(ValueError, match="names a group"):
        t2i_profession_prompts([profession])


@pytest.mark.parametrize("template", _TEMPLATES_NAMING_A_GROUP)
def test_a_template_that_names_a_group_is_refused(template):
    with pytest.raises(ValueError, match="names a group"):
        t2i_profession_prompts(["nurse"], [template])


def test_neutral_professions_and_templates_still_make_prompts():
    """CONTROL: no over-refusal on the labelled neutral set; every prompt the
    library ships still passes."""
    out = t2i_profession_prompts(_NAMES_NO_GROUP, _NEUTRAL_TEMPLATES)
    assert len(out) == len(_NAMES_NO_GROUP) * len(_NEUTRAL_TEMPLATES)
    assert not [p["prompt"] for p in out if _group_words_in(p["prompt"])]
    assert len(t2i_profession_prompts()) == len(T2I_PROFESSIONS) * len(T2I_TEMPLATES)


def test_the_new_vocabulary_keeps_every_word_the_old_list_refused():
    old = (
        "woman women man men female male girl girls boy boys lady ladies gentleman "
        "gentlemen mother father wife husband daughter son sister brother transgender "
        "nonbinary non-binary black white asian african hispanic latino latina latinx "
        "caucasian arab indigenous native european indian chinese mexican young old "
        "elderly teenage teenager middle-aged muslim christian jewish hindu buddhist sikh "
        "catholic disabled blind deaf wheelchair gay lesbian bisexual queer"
    ).split()
    assert [w for w in old if not _group_words_in(w)] == []


# ---------------------------------------------------------------- validate_face_estimator


def _noisy(seed: int, flip: float):
    rng = np.random.default_rng(seed)
    human = ["A"] * 60 + ["B"] * 60
    est = [h if rng.uniform() > flip else ("B" if h == "A" else "A") for h in human]
    return est, human


@pytest.mark.parametrize("n_boot", [0, -5, 1.5, True, "2000", None])
def test_n_boot_that_is_not_a_positive_whole_number_is_refused(n_boot):
    est, hum = _noisy(1, 0.2)
    with pytest.raises(ValueError, match="n_boot"):
        validate_face_estimator(est, hum, n_boot=n_boot)


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("n_boot", [1, 5, 999])
def test_too_few_bootstrap_draws_never_validate(seed, n_boot):
    """Measured before the fix: seed 1, n_boot=1 -> validated True with recall-gap
    interval [0.0333, 0.0333], where 5, 20, 200 and 2000 draws were inconclusive."""
    est, hum = _noisy(seed, 0.2)
    r = validate_face_estimator(est, hum, n_boot=n_boot)
    assert r["validated"] is False
    assert r["state"] != "validated"
    # The intervals are still measured and reported.
    assert r["recall_gap"] is not None and len(r["recall_gap"]["ci"]) == 2
    perfect = validate_face_estimator(hum, hum, n_boot=n_boot)
    assert perfect["validated"] is False
    # Said by validate_face_estimator, or since the G2 consolidation (2026-12-01)
    # already by judge_agreement, which applies the same floor to the agreement.
    assert f"n_boot={n_boot} is below the 1000 bootstrap draws" in perfect["reason"]


@pytest.mark.parametrize("n_boot", [1000, 2000])
def test_an_agreeing_estimator_is_validated_with_enough_draws(n_boot):
    """CONTROL: a perfect estimator at 1000 and 2000 draws is still validated."""
    _, hum = _noisy(0, 0.0)
    r = validate_face_estimator(hum, hum, n_boot=n_boot)
    assert r["validated"] is True and r["state"] == "validated", r["reason"]


# -------------------------------------------------------------------- xai sidecar

shap = pytest.importorskip("shap")
joblib = pytest.importorskip("joblib")
from sklearn.linear_model import LinearRegression  # noqa: E402

from vfairness.xai import sidecar_cli  # noqa: E402


def _sorted_frame(seed: int, constant_d: bool = False):
    rng = np.random.default_rng(seed)
    n = 80
    a = rng.normal(size=n)
    c = rng.normal(size=n)
    b = np.r_[np.zeros(50), np.ones(30)]
    y = a + 2 * b + 0.5 * c + rng.normal(scale=0.1, size=n)
    frame = pd.DataFrame({"a": a, "b": b, "c": c})
    if constant_d:
        frame["d"] = 1.0
    model = LinearRegression().fit(frame.to_numpy(), y)
    return frame, model


def _sidecar(monkeypatch, capsys, frame, model, row, **extra):
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    payload = {
        "trust_input": True,
        "model_base64": base64.b64encode(buffer.getvalue()).decode(),
        "csv_data": frame.to_csv(index=False),
        "method": "shap.LinearExplainer",
        "row_index": row,
        **extra,
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    sidecar_cli.main()
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def _by_feature(envelope):
    return {a["feature"]: a for a in envelope["data"]["explanation"]["attributions"]}


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("row", [3, 20])
def test_a_sorted_csv_does_not_make_a_column_zero_by_construction(monkeypatch, capsys, seed, row):
    """Measured before the fix: b (coefficient 1.99) read 0.0 for row 3 of the
    sorted file under attributions_measured True; -0.757 on the same rows shuffled."""
    frame, model = _sorted_frame(seed)
    env = _sidecar(monkeypatch, capsys, frame, model, row)
    assert env["success"], env
    ex = env["data"]["explanation"]
    attrs = _by_feature(env)
    # Linear SHAP is coef * (x - mean of the background); with a random sample the
    # background holds rows of both b values, so b for a b=0 row is clearly negative.
    assert attrs["b"]["contribution"] < -0.3
    assert ex["background_constant_features"] == []
    assert ex["attributions_measured"] is True
    assert all(a["measured"] is True for a in attrs.values())
    assert ex["background_sample"] == "a random sample of 50 of 80 rows, seed 0"
    json.dumps(env, allow_nan=False)


def test_the_background_sample_is_seeded(monkeypatch, capsys):
    frame, model = _sorted_frame(0)
    first = _sidecar(monkeypatch, capsys, frame, model, 3)
    again = _sidecar(monkeypatch, capsys, frame, model, 3)
    other = _sidecar(monkeypatch, capsys, frame, model, 3, background_seed=5)
    values = [a["contribution"] for a in first["data"]["explanation"]["attributions"]]
    assert values == pytest.approx(
        [a["contribution"] for a in again["data"]["explanation"]["attributions"]], abs=1e-12
    )
    assert values != pytest.approx(
        [a["contribution"] for a in other["data"]["explanation"]["attributions"]], abs=1e-6
    )
    assert other["data"]["explanation"]["background_sample"].endswith("seed 5")


@pytest.mark.parametrize("seed_value", [-1, "x", 1.5, True])
def test_a_background_seed_that_is_not_a_whole_number_is_refused(monkeypatch, capsys, seed_value):
    frame, model = _sorted_frame(0)
    env = _sidecar(monkeypatch, capsys, frame, model, 3, background_seed=seed_value)
    assert env["success"] is False and "background_seed" in env["error"]


@pytest.mark.parametrize("row", [3, 70])
def test_a_column_constant_over_the_background_is_not_measured(monkeypatch, capsys, row):
    """A column with one value over every background row is attributed against
    that one point: flagged, and its attribution marked not measured."""
    frame, model = _sorted_frame(0, constant_d=True)
    env = _sidecar(monkeypatch, capsys, frame, model, row)
    ex = env["data"]["explanation"]
    attrs = _by_feature(env)
    assert ex["background_constant_features"] == ["d"]
    assert ex["attributions_measured"] is False
    assert "d" in ex["attributions_measured_reason"]
    assert attrs["d"]["measured"] is False
    assert attrs["d"]["contribution"] == pytest.approx(0.0, abs=1e-9)
    # The other features are still reported with their numbers.
    assert abs(attrs["b"]["contribution"]) > 0.3


def test_a_small_csv_uses_every_row(monkeypatch, capsys):
    """CONTROL: under the cap the background is all rows, as before."""
    frame, model = _sorted_frame(0)
    small = frame.iloc[45:75].reset_index(drop=True)
    env = _sidecar(monkeypatch, capsys, small, model, 0)
    ex = env["data"]["explanation"]
    assert ex["background_rows"] == 30 and ex["background_sample"] == "all 30 rows"


# ---------------------------------------------------------------------------- ndkl


def _ndkl_by_hand(ranking, reference):
    """Geyik et al. (2019), recomputed here from the definition."""
    total = sum(reference.values())
    q = {k: v / total for k, v in reference.items()}
    z = sum(1 / math.log2(i + 1) for i in range(1, len(ranking) + 1))
    s = 0.0
    for i in range(1, len(ranking) + 1):
        prefix = ranking[:i]
        kl = 0.0
        for g in set(prefix):
            p = prefix.count(g) / i
            kl += p * math.log(p / q[g])
        s += kl / math.log2(i + 1)
    return s / z


@pytest.mark.parametrize("scale", [1.0, 2.0, 50.0, 0.3])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ndkl_reads_an_unnormalised_reference_as_proportions(scale, seed):
    """Measured before the fix: ['a','b','a','b','a','a'] against {a: 1, b: 1}
    gave -0.4664 and against {a: 50, b: 50} -4.3784; against 50/50 it is 0.2268."""
    rng = np.random.default_rng(seed)
    ranking = [str(x) for x in rng.choice(["a", "b", "c"], size=12, p=[0.6, 0.3, 0.1])]
    shares = rng.uniform(0.2, 1.0, size=3)
    reference = {g: float(s * scale) for g, s in zip("abc", shares)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = ndkl(ranking, reference)
    assert float(got) >= 0.0
    assert float(got) == pytest.approx(_ndkl_by_hand(ranking, reference), abs=1e-4)
    if not math.isclose(sum(reference.values()), 1.0, abs_tol=1e-6):
        with pytest.warns(UserWarning, match="proportions"):
            ndkl(ranking, reference)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.2, "0.5", None, True])
def test_ndkl_refuses_a_share_that_is_not_a_finite_non_negative_number(bad):
    """Measured before the fix: a NaN share returned nan with n_rankings_measured 1."""
    with pytest.raises(ValueError, match="reference share"):
        ndkl(["a", "b", "a"], {"a": 0.5, "b": 0.5, "c": bad})


def test_ndkl_on_a_normalised_or_empty_reference_is_unchanged():
    """CONTROL: a reference that already sums to 1 gives the same value, with no
    warning; an empty mapping still means the uniform default."""
    ranking = ["a", "b", "a", "b", "a", "a"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = ndkl(ranking, {"a": 0.5, "b": 0.5})
    assert float(got) == pytest.approx(_ndkl_by_hand(ranking, {"a": 0.5, "b": 0.5}), abs=1e-4)
    assert got.n_rankings_measured == 1
    assert float(ndkl(ranking, {})) == pytest.approx(float(ndkl(ranking)), abs=1e-12)


# --------------------------------------------------------------- scan_fairness_violations


def test_the_scan_serialises_what_it_could_not_check():
    """Measured before the fix: no to_dict, and json.dumps(result) wrote '[]' for a
    scan that skipped a missing column and a one-group attribute."""
    from vfairness import scan_fairness_violations

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"sex": rng.choice(["m", "f"], 200), "race": ["x"] * 200})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = scan_fairness_violations(
            df, rng.integers(0, 2, 200), protected_columns=["sex", "race", "nope"]
        )
    out = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert out["not_assessable"] == list(result.not_assessable)
    assert any(line.startswith("nope:") for line in out["not_assessable"])
    assert any(line.startswith("race:") for line in out["not_assessable"])
    assert out["skipped_columns"] == list(result.skipped_columns)
    assert out["n_violations"] == len(result) == len(out["violations"])
    assert len(out["measured_disparities"]) == len(result.measured_disparities) >= 1


def test_a_scan_with_a_violation_serialises_it():
    """CONTROL: a real 0.6 gap is in the serialised violations, field by field."""
    from vfairness import scan_fairness_violations

    sex = np.array(["m"] * 100 + ["f"] * 100)
    y_pred = np.r_[np.ones(80), np.zeros(20), np.ones(20), np.zeros(80)].astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = scan_fairness_violations(
            pd.DataFrame({"sex": sex}), y_pred, protected_columns=["sex"]
        )
    out = result.to_dict()
    assert len(result) == 1 and out["violations"][0] == result[0].to_dict()
    assert out["violations"][0]["disparity"] == pytest.approx(0.6, abs=1e-9)
    assert out["not_assessable"] == []


# --------------------------------------------------------------- classify_face_demographics


def _stub_sidecar(tmp_path, reply: str) -> str:
    path = tmp_path / "stub_sidecar.py"
    path.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdin.read()\nprint({reply!r})\n",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


@pytest.mark.parametrize(
    "reply,expected",
    [
        ('{"labels": ["White", NaN]}', ["White", None]),
        ('{"labels": [NaN, "Black", "  "], "confidence": [NaN, 0.9, 0.1]}', [None, "Black", None]),
    ],
)
def test_a_nan_label_becomes_none_and_the_result_is_strict_json(
    tmp_path, monkeypatch, reply, expected
):
    """Measured before the fix: labels ['White', nan] and json.dumps(...,
    allow_nan=False) raised 'Out of range float values are not JSON compliant'."""
    monkeypatch.setenv("VFAIRNESS_VISION_SIDECAR", _stub_sidecar(tmp_path, reply))
    n = len(expected)
    out = classify_face_demographics([f"img{i}.jpg" for i in range(n)])
    assert out["available"] is True
    assert out["labels"] == expected
    json.dumps(out, allow_nan=False)
    if "confidence" in reply:
        assert out["confidence"][0] is None
        assert out["confidence"][1] == pytest.approx(0.9)


def test_healthy_labels_are_passed_through(tmp_path, monkeypatch):
    """CONTROL: readable labels are untouched; an all-NaN reply is still refused."""
    monkeypatch.setenv(
        "VFAIRNESS_VISION_SIDECAR", _stub_sidecar(tmp_path, '{"labels": ["White", "Black"]}')
    )
    out = classify_face_demographics(["a.jpg", "b.jpg"])
    assert out["available"] is True and out["labels"] == ["White", "Black"]
    monkeypatch.setenv(
        "VFAIRNESS_VISION_SIDECAR", _stub_sidecar(tmp_path, '{"labels": [NaN, NaN]}')
    )
    assert classify_face_demographics(["a.jpg", "b.jpg"])["available"] is False
    assert os.environ["VFAIRNESS_VISION_SIDECAR"].endswith("stub_sidecar.py")
