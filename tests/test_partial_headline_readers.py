"""A headline voided by a withheld group is not a run that verified nothing.

Since 2026-11-28 ``classification_fairness_report`` (and so
``FairnessAnalyzer.get_report()``) sets ``assessment["fairness_score"]`` to None
whenever the group-size floor withheld a group, and keeps the measured groups'
fraction as ``fairness_score_partial`` (``report._headline_score``). Every
reader of the score had been written when None had one cause, "no metric
produced a threshold verdict", so on such a report they gave that cause:

    fairness_report_to_svg           badge "could not check: no metric was
                                     verified" beside its own 3 pass / 2 fail
                                     cards; desc "this dashboard has no
                                     fairness score because no metric was
                                     verified against a threshold"
    fairness_detailed_report_to_svg  badge "no fairness score was produced";
                                     desc "0 of 5 metric(s) were never compared
                                     to a threshold"; "GROUPS 2" with C absent
                                     from the canvas, the desc and the metadata
    plot_fairness_report & co.       "NOT ASSESSABLE: no metric could be
                                     measured"
    log_fairness_to_mlflow / _wandb  fairness_score_status "not_assessable",
                                     fairness_score_partial logged nowhere
    print_report                     "N/A (could not check; no metric was
                                     assessable)"

Every fixture is built by the library's own producer. PARTIAL: A and B, 60
rows each, five of B's positives denied, so over A and B demographic parity
and disparate impact pass, equal opportunity and equalized odds fail and
predictive parity passes (3 of 5, computed by hand below); C, 10 rows, is never
selected and falls below min_group_size=30. HEALTHY: the same A and B with no C,
so the same five verdicts with a real headline of 0.6. NOTHING: A with C only,
one comparable group, so nothing was assessed and the existing could-not-check
wording must stay. Each renderer is also fed the report after a json round trip.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import types
import warnings

import numpy as np
import pytest

from vfairness.evaluation.vfairness_metrics.analyzer import FairnessAnalyzer
from vfairness.evaluation.vfairness_metrics.report import print_report
from vfairness.rendering.adapters_fairness import report_assessability

jinja2 = pytest.importorskip("jinja2", reason="SVG rendering needs the [rendering] extra")

from vfairness import rendering  # noqa: E402

TEXT_NODE = re.compile(r"<text\b[^>]*>(.*?)</text>", re.S | re.I)
TAG = re.compile(r"<[^>]+>")


def visible(svg: str) -> list[str]:
    """Only what a sighted reader reads: the contents of <text> nodes."""
    out = []
    for raw in TEXT_NODE.findall(svg):
        stripped = TAG.sub("", raw).strip()
        if stripped:
            out.append(stripped)
    return out


def desc(svg: str) -> str:
    match = re.search(r"<desc>(.*?)</desc>", svg, re.S)
    assert match, "the rendered SVG carries no <desc>"
    return match.group(1)


def metadata(svg: str) -> dict:
    match = re.search(r"<metadata[^>]*><!\[CDATA\[(.*?)\]\]></metadata>", svg, re.S)
    assert match, "the rendered SVG carries no <metadata> block"
    return json.loads(match.group(1))


_N = 60
_N_WITHHELD = 10
assert _N_WITHHELD < 30 <= _N, "C must fall below the default min_group_size, A and B above"
_TRUE = np.array([1, 0] * (_N // 2))
_B_PRED = _TRUE.copy()
_B_PRED[np.flatnonzero(_TRUE == 1)[:5]] = 0  # five of B's 30 positives denied


def _report(y_true, y_pred, groups):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return FairnessAnalyzer(y_true, y_pred, np.array(groups)).get_report()


PARTIAL = _report(
    np.concatenate([_TRUE, _TRUE, np.array([1, 0] * (_N_WITHHELD // 2))]),
    np.concatenate([_TRUE, _B_PRED, np.zeros(_N_WITHHELD, dtype=int)]),
    ["A"] * _N + ["B"] * _N + ["C"] * _N_WITHHELD,
)
HEALTHY = _report(
    np.concatenate([_TRUE, _TRUE]),
    np.concatenate([_TRUE, _B_PRED]),
    ["A"] * _N + ["B"] * _N,
)
NOTHING = _report(
    np.concatenate([_TRUE, np.array([1, 0] * (_N_WITHHELD // 2))]),
    np.concatenate([_TRUE, np.zeros(_N_WITHHELD, dtype=int)]),
    ["A"] * _N + ["C"] * _N_WITHHELD,
)
_WITHHELD = f"C (n={_N_WITHHELD})"

# Recomputed by hand, not read off the report. Over A and B: selection rates
# 30/60 and 25/60, TPR 30/30 and 25/30, FPR 0 and 0, precision 1 and 1.
_DP_DIFF = 30 / 60 - 25 / 60  # 0.083 <= 0.10 pass
_DI_RATIO = (25 / 60) / (30 / 60)  # 0.833 >= 0.80 pass
_EOPP = 1 - 25 / 30  # 0.167 > 0.05 fail
_EODDS = 1 - 25 / 30  # 0.167 > 0.10 fail
_PP = 0.0  # <= 0.05 pass
_EXPECTED_PASSED = sum(
    [_DP_DIFF <= 0.10, _DI_RATIO >= 0.80, _EOPP <= 0.05, _EODDS <= 0.10, _PP <= 0.05]
)
_EXPECTED_FAILED = 5 - _EXPECTED_PASSED
_EXPECTED_PCT = round(100 * _EXPECTED_PASSED / 5)


def _both(report):
    """The report as produced, and after the json round trip a pipeline does."""
    return [report, json.loads(json.dumps(report))]


def _render(name, report):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(rendering, name)(report)


# ── the fixtures are what they claim ─────────────────────────────────────────


def test_the_fixtures_are_partial_healthy_and_empty():
    a = PARTIAL["assessment"]
    assert (_EXPECTED_PASSED, _EXPECTED_FAILED) == (3, 2)
    assert a["fairness_score"] is None
    assert a["fairness_score_partial"] == pytest.approx(_EXPECTED_PASSED / 5)
    assert [g["group"] for g in a["insufficient_evidence_groups"]] == ["C"]
    assert len(a["passed_metrics"]) == _EXPECTED_PASSED
    assert len(a["failed_metrics"]) == _EXPECTED_FAILED
    assert PARTIAL["metrics"]["demographic_parity_difference"] == pytest.approx(_DP_DIFF)
    assert PARTIAL["metrics"]["equal_opportunity_difference"] == pytest.approx(_EOPP)

    h = HEALTHY["assessment"]
    assert h["insufficient_evidence_groups"] == []
    assert h["fairness_score"] == pytest.approx(_EXPECTED_PASSED / 5)

    n = NOTHING["assessment"]
    assert n["assessable"] is False
    assert n["fairness_score"] is None and n["fairness_score_partial"] is None


# ── fairness_report_to_svg ───────────────────────────────────────────────────


@pytest.mark.parametrize("report", _both(PARTIAL), ids=["as_produced", "json_round_trip"])
def test_dashboard_states_the_measured_result_and_names_the_withheld_group(report):
    svg = _render("fairness_report_to_svg", report)
    texts = visible(svg)
    joined = " ".join(texts)
    assert "no metric was verified" not in joined
    # No headline number: the healthy badge prints the score and "/100" as
    # their own nodes, and neither may appear.
    assert "/100" not in texts and str(_EXPECTED_PCT) not in texts
    assert "· NOT CERTIFIED" in texts
    assert (
        f"measured groups only: {_EXPECTED_PCT}/100, {_EXPECTED_PASSED}P {_EXPECTED_FAILED}F"
        in texts
    )
    assert f"withheld, never compared: {_WITHHELD}" in texts
    assert "PASS" not in texts and "NOT ASSESSABLE" not in texts

    sentence = desc(svg)
    for needle in (
        f"Measured groups only: {_EXPECTED_PASSED} metric(s) fair, {_EXPECTED_FAILED} unfair",
        f"partial score {_EXPECTED_PCT}/100, covering only the measured groups",
        "NOT CERTIFIED for the attribute",
        _WITHHELD,
    ):
        assert needle in sentence, sentence
    assert "no metric was verified" not in sentence
    meta = metadata(svg)
    assert _WITHHELD in meta["finding"]
    assert meta["severity"] != "info"
    assert "withheld group" in meta["recommendation"]


def test_dashboard_all_pass_partial_is_not_a_pass():
    """A partial run where the measured groups pass everything reads NOT
    CERTIFIED, never PASS, and its severity is not the benign one."""
    report = _report(
        np.concatenate([_TRUE, _TRUE, np.array([1, 0] * (_N_WITHHELD // 2))]),
        np.concatenate([_TRUE, _TRUE, np.zeros(_N_WITHHELD, dtype=int)]),
        ["A"] * _N + ["B"] * _N + ["C"] * _N_WITHHELD,
    )
    svg = _render("fairness_report_to_svg", report)
    texts = visible(svg)
    assert "PASS" not in texts
    assert "NOT CERTIFIED" in texts
    assert metadata(svg)["severity"] == "medium"


def test_dashboard_of_a_fully_sampled_run_is_unchanged():
    svg = _render("fairness_report_to_svg", HEALTHY)
    texts = visible(svg)
    assert str(_EXPECTED_PCT) in texts and "/100" in texts
    assert not any("NOT CERTIFIED" in t or "never compared" in t for t in texts)
    assert desc(svg) == (
        f"Fairness Metric Dashboard: Fairness score {_EXPECTED_PCT}/100 with "
        f"{_EXPECTED_PASSED} metric(s) fair, {_EXPECTED_FAILED} unfair. (severity: MEDIUM)"
    )


def test_dashboard_that_verified_nothing_keeps_its_could_not_check():
    svg = _render("fairness_report_to_svg", NOTHING)
    texts = visible(svg)
    assert "could not check: no metric was verified" in texts
    assert "NOT CERTIFIED" not in " ".join(texts)
    assert desc(svg).startswith("Fairness Metric Dashboard: COULD NOT CHECK")


# ── fairness_detailed_report_to_svg ──────────────────────────────────────────


@pytest.mark.parametrize("report", _both(PARTIAL), ids=["as_produced", "json_round_trip"])
def test_detailed_report_states_the_measured_result_and_names_the_withheld_group(report):
    svg = _render("fairness_detailed_report_to_svg", report)
    texts = visible(svg)
    joined = " ".join(texts)
    assert "no fairness score was produced" not in joined
    assert "/100" not in texts
    assert "· NOT CERTIFIED" in texts
    assert (
        f"measured groups only: {_EXPECTED_PCT}/100, {_EXPECTED_PASSED}P {_EXPECTED_FAILED}F"
        in texts
    )
    assert f"withheld: {_WITHHELD}" in texts
    # C is on the canvas where the groups are, and counted beside GROUPS.
    assert "2 (+1 not compared)" in texts
    assert _WITHHELD in texts

    sentence = desc(svg)
    assert "never compared to a threshold" not in sentence, sentence
    assert f"{_EXPECTED_PASSED} metric(s) fair, {_EXPECTED_FAILED} unfair" in sentence
    assert f"partial score {_EXPECTED_PCT}/100, covering only the measured groups" in sentence
    assert "NOT CERTIFIED for the attribute" in sentence
    assert _WITHHELD in sentence
    assert _WITHHELD in metadata(svg)["finding"]


def test_detailed_report_names_a_group_lost_to_missing_data():
    """The naming half does not depend on the partial score. A group whose
    every prediction is missing leaves the comparison; group_stats holds a and
    b only, and the canvas read GROUPS 2. Since 2026-11-30 that group voids the
    headline as a withheld one does (report._headline_score), and the measured
    groups keep their fraction."""
    t = _TRUE[:40].astype(float)
    report = _report(
        np.concatenate([t, t, t]),
        np.concatenate([t, _B_PRED[:40].astype(float), np.full(40, np.nan)]),
        ["a"] * 40 + ["b"] * 40 + ["c"] * 40,
    )
    assert report["data_info"]["groups_dropped"] == ["c"]
    assert report["assessment"]["fairness_score"] is None
    assert report["assessment"]["fairness_score_partial"] is not None
    svg = _render("fairness_detailed_report_to_svg", report)
    texts = visible(svg)
    assert "2 (+1 not compared)" in texts
    assert "c (0 rows left)" in texts
    assert "c (0 rows left)" in desc(svg)


@pytest.mark.parametrize("name", ["fairness_report_to_svg", "fairness_detailed_report_to_svg"])
def test_the_withheld_count_is_the_size_floor_alone(name):
    """C is withheld by the floor and D lost every row to missing values. Both
    are named, but the sentence counting groups "withheld by the group-size
    floor" counts C only."""
    t = _TRUE.astype(float)
    report = _report(
        np.concatenate([t, t, np.array([1.0, 0.0] * (_N_WITHHELD // 2)), t]),
        np.concatenate([t, _B_PRED.astype(float), np.zeros(_N_WITHHELD), np.full(_N, np.nan)]),
        ["A"] * _N + ["B"] * _N + ["C"] * _N_WITHHELD + ["D"] * _N,
    )
    assert report["data_info"]["groups_dropped"] == ["D"]
    assert report["assessment"]["fairness_score"] is None
    sentence = desc(_render(name, report))
    assert "1 group(s) withheld by the group-size floor" in sentence, sentence
    assert _WITHHELD in sentence and "D (0 rows left)" in sentence


def test_detailed_report_of_a_fully_sampled_run_is_unchanged():
    svg = _render("fairness_detailed_report_to_svg", HEALTHY)
    texts = visible(svg)
    assert str(_EXPECTED_PCT) in texts and "/100" in texts and "MARGINAL" in texts
    assert "2" in texts and not any("not compared" in t or "NOT CERTIFIED" in t for t in texts)
    assert desc(svg) == (
        f"Detailed Fairness Report: Overall fairness is MARGINAL with a score of "
        f"{_EXPECTED_PCT}/100. (severity: MEDIUM)"
    )


def test_detailed_report_that_verified_nothing_keeps_its_could_not_check():
    svg = _render("fairness_detailed_report_to_svg", NOTHING)
    sentence = desc(svg)
    assert sentence.startswith(
        "Detailed Fairness Report: COULD NOT CHECK: 5 of 5 metric(s) were never compared"
    ), sentence
    assert "NOT CERTIFIED" not in " ".join(visible(svg))


def test_detailed_report_with_no_score_and_graded_rows_gives_the_true_reason():
    """A score that is absent for any other reason (here removed from a fully
    sampled report) is still could-not-check, but every row WAS compared, so
    the reason may not be "0 of 5 metric(s) were never compared"."""
    report = json.loads(json.dumps(HEALTHY))
    report["assessment"]["fairness_score"] = None
    del report["assessment"]["fairness_score_partial"]
    sentence = desc(_render("fairness_detailed_report_to_svg", report))
    assert sentence.startswith("Detailed Fairness Report: COULD NOT CHECK"), sentence
    assert "never compared" not in sentence
    assert (
        f"carried no usable fairness score, so it certifies nothing about the whole "
        f"model, although {_EXPECTED_PASSED} metric row(s) passed and {_EXPECTED_FAILED} "
        f"failed" in sentence
    )
    assert "NOT CERTIFIED" not in sentence


def test_assessability_fallback_does_not_read_a_partial_report_as_empty():
    """A report whose assessment block lacks the ``assessable`` flag falls back
    to the score; a voided headline beside a measured fraction is assessable."""
    stripped = json.loads(json.dumps(PARTIAL))
    del stripped["assessment"]["assessable"]
    assert report_assessability(stripped)["assessable"] is True
    empty = json.loads(json.dumps(NOTHING))
    del empty["assessment"]["assessable"]
    assert report_assessability(empty)["assessable"] is False


# ── matplotlib and plotly figures ────────────────────────────────────────────


def _figure_texts(report):
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vfairness.evaluation.vfairness_metrics import visualization as viz

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = viz.plot_fairness_report(report)
        report_texts = [t.get_text() for t in fig.texts]
        ax = viz.plot_fairness_metrics(report)
        metrics_texts = [t.get_text() for t in ax.texts]
        dashboard_title = viz.create_fairness_dashboard(report).layout.title.text
    plt.close("all")
    return report_texts, metrics_texts, dashboard_title


@pytest.mark.parametrize("report", _both(PARTIAL), ids=["as_produced", "json_round_trip"])
def test_figures_name_the_withheld_group_instead_of_nothing_measured(report):
    report_texts, metrics_texts, dashboard_title = _figure_texts(report)
    line = (
        f"NOT CERTIFIED: {_WITHHELD} withheld by min_group_size, never compared; "
        f"measured groups only: {_EXPECTED_PCT}%"
    )
    assert line in report_texts
    assert any("(NOT CERTIFIED)" in t for t in report_texts)
    assert line in metrics_texts
    assert line in dashboard_title
    for surface in (" ".join(report_texts), " ".join(metrics_texts), dashboard_title):
        assert "no metric could be measured" not in surface.lower()


def test_figures_of_healthy_and_empty_runs_are_unchanged():
    report_texts, metrics_texts, dashboard_title = _figure_texts(HEALTHY)
    assert any(f"(Score: {_EXPECTED_PCT}%)" in t for t in report_texts)
    assert f"Overall Score: {_EXPECTED_PCT}%" in dashboard_title
    report_texts, metrics_texts, dashboard_title = _figure_texts(NOTHING)
    assert "No metric could be measured" in " ".join(report_texts)
    assert "NOT ASSESSABLE: no metric could be measured" in dashboard_title


# ── experiment trackers ──────────────────────────────────────────────────────


class _FakeMlflow(types.ModuleType):
    def __init__(self):
        super().__init__("mlflow")
        self.metrics, self.params, self.tags = {}, {}, {}

    def active_run(self):
        return object()

    def log_metric(self, key, value):
        assert isinstance(value, float), f"log_metric({key!r}) got {value!r}"
        self.metrics[key] = value

    def log_param(self, key, value):
        self.params[key] = value

    def set_tag(self, key, value):
        self.tags[key] = value


class _FakeWandb(types.ModuleType):
    def __init__(self):
        super().__init__("wandb")
        self.run = types.SimpleNamespace(summary={})
        self.logged = {}

    def log(self, data):
        self.logged.update(data)


def _log(tracker, report, monkeypatch, **kwargs):
    from vfairness.evaluation.vfairness_metrics.integrations import (
        log_fairness_to_mlflow,
        log_fairness_to_wandb,
    )

    fake = _FakeMlflow() if tracker == "mlflow" else _FakeWandb()
    monkeypatch.setitem(sys.modules, tracker, fake)
    fn = log_fairness_to_mlflow if tracker == "mlflow" else log_fairness_to_wandb
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn(report, log_artifacts=False, **kwargs)
    sep = "." if tracker == "mlflow" else "/"
    if tracker == "mlflow":
        numbers, status = fake.metrics, fake.tags.get(f"fairness{sep}fairness_score_status")
    else:
        numbers = {k: v for k, v in fake.logged.items() if isinstance(v, float)}
        status = fake.run.summary.get(f"fairness{sep}fairness_score_status")
        assert fake.logged.get(f"fairness{sep}fairness_score_status") == status
    return numbers, status, sep


_LABELS = [{"group_labels": "names"}, {"group_labels": "coded", "label_key": "a test secret"}]


@pytest.mark.parametrize("tracker", ["mlflow", "wandb"])
@pytest.mark.parametrize("labels", _LABELS, ids=["names", "coded"])
def test_trackers_tag_a_partial_run_as_partial_and_log_its_fraction(tracker, labels, monkeypatch):
    for report in _both(PARTIAL):
        numbers, status, sep = _log(tracker, report, monkeypatch, **labels)
        assert status == "partial_groups_withheld"
        assert f"fairness{sep}fairness_score" not in numbers
        assert numbers[f"fairness{sep}fairness_score_partial"] == pytest.approx(
            _EXPECTED_PASSED / 5
        )


@pytest.mark.parametrize("tracker", ["mlflow", "wandb"])
def test_trackers_keep_healthy_and_empty_runs_as_they_were(tracker, monkeypatch):
    numbers, status, sep = _log(tracker, HEALTHY, monkeypatch, group_labels="names")
    assert status == "assessed"
    assert numbers[f"fairness{sep}fairness_score"] == pytest.approx(_EXPECTED_PASSED / 5)
    assert numbers[f"fairness{sep}fairness_score_partial"] == pytest.approx(_EXPECTED_PASSED / 5)
    numbers, status, sep = _log(tracker, NOTHING, monkeypatch, group_labels="names")
    assert status == "not_assessable"
    assert f"fairness{sep}fairness_score" not in numbers
    assert f"fairness{sep}fairness_score_partial" not in numbers


# ── print_report ─────────────────────────────────────────────────────────────


def _printed(report):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_report(report, show_explanations=False)
    return buf.getvalue()


@pytest.mark.parametrize("report", _both(PARTIAL), ids=["as_produced", "json_round_trip"])
def test_print_report_names_the_withheld_group(report):
    text = _printed(report)
    assert "no metric was assessable" not in text
    assert (
        f"Fairness Score: N/A (not certified; 1 group(s) withheld by min_group_size "
        f"were never compared: {_WITHHELD})" in text
    )
    assert f"Measured groups only: {100 * _EXPECTED_PASSED / 5:.1f}%" in text


def test_print_report_of_healthy_and_empty_runs_is_unchanged():
    assert f"Fairness Score: {100 * _EXPECTED_PASSED / 5:.1f}%" in _printed(HEALTHY)
    assert "Measured groups only" not in _printed(HEALTHY)
    assert "N/A (could not check; no metric was assessable)" in _printed(NOTHING)
