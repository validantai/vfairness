"""BGL4 AUDIT of batch A-operations-4: the overturns, as executable evidence.

Every test in this file asserts the CORRECT behaviour. They were written by the
auditor as ``xfail(strict=True)`` because the shipped code did something else,
which made the file green while the defects were live and LOUD the moment one was
fixed (strict xfail turns an unexpected pass into a failure), so a marker could
not quietly outlive its defect.

STATUS, 2026-09-27, BGL5 fix wave: all 16 OVERTURN markers have been removed
because the defects they describe are fixed in ``src/`` and every one of those
tests now PASSES as an ordinary assertion. The per-test docstrings are kept
verbatim: each still names what was measured on the defective code, which is the
evidence the fix was needed. The corrected behaviour, its sabotages and its
over-correction controls are in ``tests/test_bgl5_operations_4.py``.

Two further tests were AUDIT FINDINGS rather than overturns, on units whose
grade the auditor CONFIRMED, and stayed ``xfail(strict=True)`` after that wave:
  * ``test_the_decomposition_refusal_survives_a_strict_json_boundary``
    (experimentation/analysis.py: the third state was a bare NaN token).
  * ``test_the_agent_probe_does_not_call_a_truncated_export_a_non_export``
    (pulse/agent_probe.py called maybe_flatten_spans without diagnostics).
STATUS, 2026-11-28: both are fixed and their markers removed. The decomposition
writes null for a value it did not compute, and the probe discloses a truncated
export as one. Each now has healthy controls beside it. The docstring's second
claim about the decomposition (the producer substituted 1e-10 for a zero total
effect and clamped it to 1.0) had already been fixed in G04, 2026-09-30, and was
re-measured end to end here: the producer, to_dict and the SVG renderer all
leave an undefined proportion unreported.
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.filterwarnings("ignore")


# ===========================================================================
# 1. monitoring.sequential: a non-finite decision parameter is not a test
# ===========================================================================


def _stepped_series():
    """50 windows at 0.10 then 50 at 0.90. The defaults call this abrupt_drift."""
    rng = np.random.default_rng(0)
    return list(rng.normal(0.10, 0.01, 50)) + list(rng.normal(0.90, 0.01, 50))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": float("nan")},
        {"threshold": float("inf")},
        {"slack": float("nan")},
        {"slack": 1e9},
    ],
)
def test_cusum_refuses_a_decision_parameter_that_specifies_no_test(kwargs):
    """Measured on HEAD: cusum_drift(step, threshold=nan) -> has_drift False,
    max_cusum 24.99, warnings []. The statistic reached 25 and the verdict said
    no drift. run_sprt was given exactly this guard for alpha/beta in the same
    wave; cusum_drift's own two decision parameters are unchecked.
    """
    from vfairness.operations.monitoring.sequential import cusum_drift

    result = cusum_drift(_stepped_series(), **kwargs)
    assert result["has_drift"] is None, (
        f"{kwargs} defines no decision boundary, so no CUSUM test ran; "
        f"has_drift was {result['has_drift']!r} with max_cusum {result['max_cusum']!r}"
    )


@pytest.mark.parametrize(
    "kwargs", [{"lambda_": float("nan")}, {"lambda_": float("inf")}, {"delta": float("nan")}]
)
def test_page_hinkley_refuses_a_decision_parameter_that_specifies_no_test(kwargs):
    """Measured on HEAD: page_hinkley(step, lambda_=nan) -> has_drift False,
    drift_index None, no warning, on a series the defaults flag at index 61.
    """
    from vfairness.operations.monitoring.sequential import page_hinkley

    result = page_hinkley(_stepped_series(), **kwargs)
    assert result["has_drift"] is None, (
        f"{kwargs} puts the PH threshold out of reach of any data, so nothing "
        f"was tested; has_drift was {result['has_drift']!r}"
    )


def test_the_wrapper_does_not_call_an_untested_series_stable():
    """Measured on HEAD:
        sequential_fairness_drift(step, {"threshold": nan}, {"lambda_": nan})
          -> classification 'stable', 0 warnings
    on the same series the defaults classify 'abrupt_drift'. The wrapper's own
    docstring: "stable ... is a MEASURED verdict and it requires both detectors
    to have run."
    """
    from vfairness.operations.monitoring.sequential import sequential_fairness_drift

    result = sequential_fairness_drift(
        _stepped_series(), {"threshold": float("nan")}, {"lambda_": float("nan")}
    )
    assert result["classification"] != "stable", (
        "neither detector had a decision boundary, so 'neither detector flags "
        "drift' is not a statement anyone can make"
    )


# ===========================================================================
# 2. monitoring.drift.run_sprt: ptp == 0.0 is defeated by one bit of jitter
# ===========================================================================


def test_sprt_refuses_a_stream_with_no_meaningful_variation():
    """Measured on HEAD:
        run_sprt([0.9]*40,               0.9, 0.2) -> ('could_not_check', 40, nan)
        run_sprt([0.9]*39 + [0.9+1e-15], 0.9, 0.2) -> ('stable', 1, -9.8e+30)
    One float-rounding artefact, which is what a real averaged metric stream
    carries, turns the refusal into the all-clear the method's own comment says
    it removed: "declared from a single observation, with a likelihood ratio of
    twenty billion behind it".
    """
    from vfairness.operations.monitoring.drift import FairnessDriftDetector

    stream = [0.9] * 39 + [0.9 + 1e-15]
    decision, n, llr = FairnessDriftDetector().run_sprt(stream, 0.9, 0.2)
    assert decision == "could_not_check", (
        f"a stream whose range is {float(np.ptp(np.asarray(stream))):.3g} carries no "
        f"variation to measure evidence against; got {decision!r} at observation {n} "
        f"with log_lambda {llr!r}"
    )


# ===========================================================================
# 3. reporting.interactive: a proposed threshold that is not a number
# ===========================================================================


def _metric_store(rows):
    from vfairness.operations.reporting.store import MetricsStore, StoredMetricRecord

    store = MetricsStore()
    now = datetime.now()
    for value, alert, group in rows:
        store._records.append(
            StoredMetricRecord(
                timestamp=now - timedelta(days=1),
                source="FairnessMonitor",
                metric_name="demographic_parity",
                value=float(value),
                group=group,
                alert=alert,
            )
        )
    return store


@pytest.mark.parametrize("threshold", [float("nan"), float("inf")])
def test_the_simulation_refuses_a_threshold_that_is_not_a_number(threshold):
    """Measured on HEAD, on a window holding 2 real alerts:
        simulate_threshold_change(store, "demographic_parity", nan)
          -> current 2, projected 0, groups_impacted [], change_abs -2,
             change_pct -100.0, records_simulated 3, not_simulated_reason ''
    Every `value > nan` is False, so no record was compared to anything, and an
    operator choosing a threshold is told the change removes both alerts. The
    same function refuses an unknown metric DIRECTION by contract, and the
    docstring says an empty groups_impacted "would read as no group is
    impacted, which is a measurement".
    """
    from vfairness.operations.reporting.interactive import simulate_threshold_change

    store = _metric_store([(0.02, False, "a"), (0.95, True, "b"), (0.9, True, "b")])
    result = simulate_threshold_change(store, "demographic_parity", threshold)
    assert result["projected_alerts"] is None and result["not_simulated_reason"], (
        f"a proposed threshold of {threshold!r} is not a comparison; got "
        f"projected_alerts={result['projected_alerts']!r}, "
        f"change_pct={result['change_pct']!r}, reason={result['not_simulated_reason']!r}"
    )


# ===========================================================================
# 4. cicd.quality_report: the outcome slot has no could-not-check state
# ===========================================================================


def _clean_frame_with_a_real_gap():
    rng = np.random.default_rng(11)
    n = 400
    g = np.where(rng.random(n) < 0.5, "M", "F")
    y = np.where(g == "M", rng.binomial(1, 0.8, n), rng.binomial(1, 0.3, n))
    return pd.DataFrame(
        {
            "applicant_id": [f"a{i}" for i in range(n)],
            "gender": g,
            "score": rng.normal(0, 1, n),
            "approved": y,
        }
    )


def test_an_outcome_check_that_never_ran_is_not_a_clean_one():
    """Measured on HEAD, same 400 clean rows, outcome deliberately clean:
        outcome_column='approved' -> tone pass, keys [vf_representation,
                                     vf_missing, vf_hygiene]
        outcome_column=None       -> BYTE-IDENTICAL
    The representation slot was given a could-not-check row in this campaign
    and a typo'd outcome name was given one too; naming no outcome column at
    all still produces three green tiles and "The data is fit for a reliable
    fairness read", with nothing saying the outcome-disparity and label-quality
    checks were never performed.
    """
    from vfairness.operations.cicd.quality_report import build_quality_report

    df = _clean_frame_with_a_real_gap()
    df["approved"] = np.random.default_rng(3).binomial(1, 0.6, len(df))  # no gap

    checked = build_quality_report(df, ["gender"], outcome_column="approved")
    never = build_quality_report(df, ["gender"], outcome_column=None)
    assert [c["key"] for c in checked["checks"]] != [c["key"] for c in never["checks"]], (
        "a report over an outcome column that was graded and one over no "
        "outcome column at all are the same document: "
        f"{[c['key'] for c in never['checks']]}"
    )


# ===========================================================================
# 5. reporting.compliance.build_assurance_verdict: partial assessability
# ===========================================================================


def test_five_unassessable_attributes_of_six_are_a_scope_limitation():
    """Measured on HEAD: 5 of 6 protected variables refused ("groups too
    small"), the sixth clean ->
        overall 'Unqualified', blocksDeployment False, unassessed [],
        "no material fairness defect found on the assessed attributes"
    byte-identical to a run where 'gender' was the only attribute requested.
    The function's own scope-limitation machinery is fed only from the `bias`
    list, never from per_variable entries carrying assessable=False.
    """
    from vfairness.operations.reporting.compliance import build_assurance_verdict

    per_variable = [
        {"attribute": "gender", "assessable": True, "gap": 0.01, "significant": False}
    ] + [
        {"attribute": a, "assessable": False, "reason": "groups too small"}
        for a in ("race", "age", "disability", "religion", "nationality")
    ]
    partial = build_assurance_verdict(per_variable=per_variable, has_truth=True)
    whole = build_assurance_verdict(
        per_variable=[per_variable[0]],
        has_truth=True,
    )
    assert (partial["overall"], partial["oneLineVerdict"]) != (
        whole["overall"],
        whole["oneLineVerdict"],
    ) or partial["unassessed"], (
        "an opinion covering one of six protected variables reads exactly like "
        f"one covering the only variable requested: {partial['oneLineVerdict']!r}"
    )


# ===========================================================================
# 6. reporting.compliance.generate_iso42001_evidence_map: presence is not evidence
# ===========================================================================


def test_contentless_evidence_does_not_earn_full_iso42001_coverage():
    """Measured on HEAD: nine evidence keys holding one contentless placeholder
    each ({"a": None}, [0], [{}], {"x": 0}) earn coverage_percent 92.3 with 11
    controls 'covered' and 0 gaps, the same figure the fix's note records for a
    full wizard; {"risk_register": [{}]} alone earns 26.9% with A.4.3 asserting
    "Treatment plans generated for each identified risk". The empty wizard was
    fixed to 0.0%; the adjacent input class still pays out in full.
    """
    from vfairness.operations.reporting.compliance import generate_iso42001_evidence_map

    placeholders = {
        "system_profile": {"a": None},
        "bias_results": [0],
        "metric_results": [0],
        "risk_register": [{}],
        "monitoring_config": {"x": 0},
        "intervention_results": [{}],
        "dpia": {"x": 0},
        "annex_iv": {"x": 0},
        "model_card": {"x": 0},
    }
    result = generate_iso42001_evidence_map(placeholders)
    assert result["coverage_percent"] < 90.0, (
        f"a wizard whose every section is an empty placeholder earned "
        f"{result['coverage_percent']}% of ISO 42001 with {result['covered']} "
        f"controls 'covered' and {result['gaps']} gaps"
    )


# ===========================================================================
# 7. cicd.precommit: a bound no value can exceed is a gate that cannot fail
# ===========================================================================


def test_a_bound_no_value_can_exceed_is_refused(tmp_path):
    """Measured on HEAD, end to end:
        check_fairness_config([fairness.json]) == 0   for
          {"metrics": ["demographic_parity_difference"],
           "thresholds": {"demographic_parity_difference": 1e9}}
        ModelFairnessGate built from it -> GateDecision(approved) for a
          demographic_parity_difference of 0.90
    which is verbatim the harm this checker's own comment exists to prevent
    ("that config APPROVED a model whose equalized_odds_difference was 0.90").
    A rate difference lies in [0, 1], so a bound of 1e9 is a gate that cannot
    fail; the checker validates the bound's TYPE and never its range.
    """
    from vfairness.operations.cicd.precommit import check_fairness_config

    path = tmp_path / "fairness.json"
    path.write_text(
        json.dumps(
            {
                "metrics": ["demographic_parity_difference"],
                "thresholds": {"demographic_parity_difference": 1e9},
            }
        )
    )
    assert check_fairness_config([str(path)]) == 1, (
        "a demographic-parity-difference bound of 1e9 cannot be exceeded by any "
        "value, so the gate it configures can never fail"
    )


def test_the_gate_no_longer_approves_that_disparity_either():
    """THE SECOND HALF, NOW CLOSED TOO. Its SUBJECT is unchanged: the harm of a
    bound no value can exceed is what the GATE built from that config does with a
    real disparity, not what the checker prints. That is why this test exists
    beside the one above, so the overturn never rested on reading the gate's code.

    What changed is the answer, and only because the defect was fixed. Executed
    here on 2026-09-27 and again on 2026-09-30 BEFORE the runtime guard landed:

        ModelFairnessGate(thresholds={demographic_parity_difference: 1e9})
        .evaluate_from_metrics({demographic_parity_difference: 0.90})
        -> GateDecision(approved, approved=True)

    so the pre-commit hook was the ONLY layer refusing it, and a gate configured
    in code never went past the hook at all. The gate now applies the same rule at
    runtime (a bound is unusable when the comparison it controls cannot be False
    for any data in the metric's range), so both halves refuse it and this asserts
    the current one. Keeping `assert approved is True` here would pin the defect.
    """
    from vfairness.operations.cicd.gate import ModelFairnessGate

    gate = ModelFairnessGate(
        metrics=["demographic_parity_difference"],
        thresholds={"demographic_parity_difference": 1e9},
    )
    decision = gate.evaluate_from_metrics({"demographic_parity_difference": 0.90})
    assert decision.approved is False, (
        f"a bound of 1e9 on a rate difference grades nothing, so a 0.90 disparity "
        f"must not be approved against it, got {decision!r}"
    )
    reasons = decision.blocking_reasons
    assert any("COULD NOT CHECK" in r for r in reasons), reasons
    # The measurement itself is still reported: what is withheld is the verdict.
    assert decision.metric_evaluations[0].value == 0.90


# ===========================================================================
# 8. causal.graph: a graph with roles and no edges was never traced
# ===========================================================================


def test_a_graph_with_no_edges_was_not_cleared_of_direct_discrimination():
    """Measured on HEAD: a graph declaring gender=protected and hiring=outcome
    and NO edges returns has_direct_discrimination() False, severity 'info',
    assessable True, not_assessable [], with no warning. The five shapes the
    fix pinned all have a MISSING ROLE; the edge-analogue of its own
    number_of_nodes() == 0 guard is absent, and the reason it prints for the
    empty graph ("no protected -> outcome pathway can exist by construction")
    is true word for word of a graph with no edges.
    """
    from vfairness.operations.causal.graph import CausalFairnessGraph

    g = CausalFairnessGraph()
    g.add_variable("gender", protected=True)
    g.add_variable("hiring", outcome=True)
    assert g.has_direct_discrimination() is None, (
        "no causal structure was authored, so the graph was not traced; "
        f"summary severity was {g.summary()['severity']!r}"
    )


# ===========================================================================
# 9. causal.task_handlers.load_dataset_from_payload: errors="replace"
# ===========================================================================


def test_undecodable_bytes_do_not_silently_merge_two_groups():
    """Measured on HEAD: a latin-1 CSV (what Excel exports) whose group column
    holds two distinct values 0xC4 and 0xC5 comes back as ONE group, because
    both bytes decode to U+FFFD under errors="replace". No warning. The column
    a fairness analysis groups by is the one being corrupted.
    """
    from vfairness.operations.causal.task_handlers import load_dataset_from_payload

    raw = "grp,y\n\xc4,1\n\xc5,0\n\xc4,1\n\xc5,0\n".encode("latin-1")
    df = load_dataset_from_payload({"dataset_bytes": raw})
    assert df is None or len(set(df["grp"])) == 2, (
        f"two distinct group labels became {sorted(set(df['grp']))!r}"
    )


def test_a_blob_that_is_not_text_is_not_a_dataset():
    """Measured on HEAD: gzip bytes (a stand-in for a still-encrypted or parquet
    payload the consumer was supposed to decode) return a 1x1 DataFrame whose
    column name is mojibake, with no warning, so the handlers' `data is None`
    refusal never fires and the mediation runs on one garbage cell.
    """
    import gzip

    from vfairness.operations.causal.task_handlers import load_dataset_from_payload

    df = load_dataset_from_payload({"dataset_bytes": gzip.compress(b"grp,y\na,1\n")})
    assert df is None, f"returned a {df.shape} frame with columns {list(df.columns)!r}"


# ===========================================================================
# 10. reporting.compliance.compute_adverse_action_reasons: the other direction
# ===========================================================================


def test_a_notice_that_never_saw_the_strongest_driver_is_not_complete():
    """Measured on HEAD: debt_ratio is the strongest adverse factor at -0.40 and
    is attributed in shap_values, but absent from feature_names. Result:
    RC01 income, RC02 credit_score, RC03 employment, RC04 zip_code (the proxy),
    complete True, unattributed [], zero warnings. R-6 fixed the mirror image
    (a name in feature_names with no attribution) and recorded exactly this
    harm: "the top reason became income and zip_code, a proxy, entered at
    RC04". `complete` asserts "the ranking considered the whole model".
    """
    from vfairness.operations.reporting.compliance import compute_adverse_action_reasons

    shap = {
        "debt_ratio": -0.40,
        "income": -0.30,
        "zip_code": -0.25,
        "credit_score": -0.20,
        "age_proxy": -0.15,
        "employment": -0.10,
    }
    names = ["income", "zip_code", "credit_score", "age_proxy", "employment"]
    notice = compute_adverse_action_reasons(shap, names, proxy_features=["zip_code", "age_proxy"])
    assert notice.complete is False, (
        "the strongest attributed adverse factor was never in the ranking, yet "
        f"the notice reports complete=True with top reason {notice[0]['feature']!r}"
    )


# ===========================================================================
# 11. reporting.compliance.compute_signed_test_log: what the seal covers
# ===========================================================================


def test_the_signed_log_seals_the_timestamp_the_caller_declared():
    """Measured on HEAD: test_results["timestamp"], documented in this
    function's own Parameters section, is never read. The sealed
    test_timestamp is the moment the log was BUILT, so an Annex IV provenance
    record asserts a test time nobody measured.
    """
    from vfairness.operations.reporting.compliance import compute_signed_test_log

    log = compute_signed_test_log(
        {
            "metrics": [{"name": "dp", "value": 0.02, "threshold": 0.1, "passed": True}],
            "overall_pass": True,
            "timestamp": "2024-01-15T09:00:00+00:00",
        },
        data_hash="abc123",
        lib_version="0.1.0",
    )
    assert log["test_timestamp"] == "2024-01-15T09:00:00+00:00", (
        f"declared 2024-01-15T09:00:00+00:00, sealed {log['test_timestamp']!r}"
    )


def test_the_content_hash_covers_the_intervention_history_it_returns():
    """Measured on HEAD: erasing every record from intervention_history leaves
    the recomputed content_hash IDENTICAL, so the field is not sealed. The
    docstring calls the result "a tamper-evident record of the test execution"
    and lists the interventions as "applied before testing".
    """
    import hashlib

    from vfairness.operations.reporting.compliance import compute_signed_test_log

    payload = {
        "metrics": [{"name": "dp", "value": 0.02, "threshold": 0.1, "passed": True}],
        "overall_pass": True,
    }
    log = compute_signed_test_log(
        payload,
        data_hash="abc123",
        lib_version="0.1.0",
        intervention_history=[{"intervention": "reweighting"}],
    )
    recomputed = hashlib.sha256(
        json.dumps(
            {
                "test_timestamp": log["test_timestamp"],
                "data_hash": log["data_hash"],
                "lib_version": log["library_version"],
                "metrics_snapshot": log["metrics_snapshot"],
                "summary": log["test_results_summary"],
            },
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()
    assert recomputed != log["content_hash"], (
        "the hash of the document with intervention_history erased equals the "
        "sealed hash, so the seal does not cover it"
    )


# ===========================================================================
# 12. cicd.task_handlers.main: a refusal exits 0
# ===========================================================================


def test_the_cli_does_not_exit_zero_on_a_refusal():
    """Measured on HEAD, as a shell sees it:
        python -m vfairness.operations.cicd.task_handlers vfairness_data_validation
        <<< a payload whose protected attributes are absent
          -> exit 0, stdout {"success": false, "error": "None of the protected
             attributes are present in the data, so group fairness cannot be
             validated."}
    The module header names CI jobs as a consumer, bad JSON and an unknown task
    type already exit 1, and the sibling precommit.main was fixed in this same
    campaign for exactly this: "pre-commit judges a hook purely by its exit
    code ... rather than reporting a pass it did not earn".
    """
    import io
    import sys

    from vfairness.operations.cicd import task_handlers

    frame = pd.DataFrame({"a": [1, 2, 3, 4], "y": [0, 1, 0, 1]})
    saved = (sys.argv, sys.stdin, sys.stdout)
    sys.argv = ["prog"]
    sys.stdin = io.StringIO(
        json.dumps({"csv_data": frame.to_csv(index=False), "protected_attributes": ["not_here"]})
    )
    sys.stdout = io.StringIO()
    try:
        code = task_handlers.main()
        out = sys.stdout.getvalue()
    finally:
        sys.argv, sys.stdin, sys.stdout = saved

    assert json.loads(out)["success"] is False, "the fixture stopped producing a refusal"
    assert code == 1, f"a refusal exited {code}, which a CI step reads as success"


# ===========================================================================
# 13. experimentation.analysis: the pinned NaN cannot cross a JSON boundary
# ===========================================================================


def test_the_decomposition_refusal_survives_a_strict_json_boundary():
    """Measured on HEAD: CausalDecomposition.to_dict() carries the undefined
    proportion as float nan, json.dumps writes the bare literal NaN, and
    json.dumps(allow_nan=False) refuses the document outright. This repo's own
    standard, tests/test_bgl2_cicd_and_experimentation.py: "a bare NaN token is
    an unparseable answer and reads as an infrastructure failure rather than as
    the refusal it is". Separately, the producer never emits that nan at all:
    analysis.py substitutes 1e-10 for a zero total effect and clamps, so an
    undefined proportion is reported as 1.0 ("fully mediated").
    """
    from vfairness.operations.experimentation.analysis import CausalDecomposition

    payload = CausalDecomposition(
        total_effect=0.0,
        direct_effect=0.0,
        indirect_effect=0.0,
        mediator="credit_score",
        proportion_mediated=float("nan"),
    ).to_dict()
    json.dumps(payload, allow_nan=False)
    # Strict JSON alone would also pass if the refusal became a number.
    assert "proportion_mediated" in payload and payload["proportion_mediated"] is None
    assert payload["proportion_mediated_raw"] is None
    # A supplied zero is a measurement, and still serialises as one.
    assert payload["total_effect"] == pytest.approx(0.0, abs=1e-12)


class _MediationArms:
    """The three attributes mediation_analysis reads from an experiment."""

    def __init__(self, control, treatment):
        self.control, self.treatment, self.outcome = control, treatment, "y"


def _slope(x, y):
    return float(np.polyfit(x, y, 1)[0])


@pytest.mark.parametrize("seed", [11, 23, 97])
@pytest.mark.parametrize("mediator_shift", [2.0, 5.0])
def test_the_producer_refusal_crosses_a_strict_json_boundary_as_null(seed, mediator_shift):
    """End to end, not on a hand-built object: treatment moves the MEDIATOR but
    not the outcome, so there is no total effect to apportion. The producer must
    leave the proportion unreported (no 1e-10 substitution, no clamp to 1.0), and
    the payload must be strict JSON with the measured effects still present."""
    from vfairness.operations.experimentation.analysis import ExperimentAnalysis

    rng = np.random.default_rng(seed)
    n = 300
    base = rng.normal(0, 1, n)
    arms = _MediationArms(
        pd.DataFrame({"y": base, "med": base}),
        pd.DataFrame({"y": rng.normal(0, 1, n), "med": rng.normal(0, 1, n) + mediator_shift}),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decomposition = ExperimentAnalysis(None, experiment=arms).mediation_analysis("med")
    assert decomposition.steps_satisfied["step1_treatment_to_outcome"] is False

    document = json.loads(json.dumps(decomposition.to_dict(), allow_nan=False))
    assert document["proportion_mediated"] is None
    assert document["proportion_mediated_raw"] is None
    for key in ("total_effect", "direct_effect", "indirect_effect"):
        assert isinstance(document[key], float), (key, document[key])


def test_a_decomposition_that_could_not_be_fitted_is_null_everywhere_in_json():
    """No row carries a mediator value, so nothing was fitted: every effect and
    the proportion are null in the document, and the steps stay None."""
    from vfairness.operations.experimentation.analysis import ExperimentAnalysis

    rng = np.random.default_rng(2)
    arms = _MediationArms(
        pd.DataFrame({"y": rng.normal(0, 1, 50), "med": [np.nan] * 50}),
        pd.DataFrame({"y": rng.normal(1, 1, 50), "med": [np.nan] * 50}),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decomposition = ExperimentAnalysis(None, experiment=arms).mediation_analysis("med")
    document = json.loads(json.dumps(decomposition.to_dict(), allow_nan=False))
    for key in (
        "total_effect",
        "direct_effect",
        "indirect_effect",
        "proportion_mediated",
        "proportion_mediated_raw",
    ):
        assert key in document and document[key] is None, (key, document.get(key))
    assert set(document["steps_satisfied"].values()) == {None}


@pytest.mark.parametrize("seed", [0, 5, 42])
@pytest.mark.parametrize("path_b,direct", [(0.8, 0.2), (0.5, 0.6), (1.2, 0.0)])
def test_healthy_control_a_real_mediation_is_still_measured_in_json(seed, path_b, direct):
    """A genuine mediated effect keeps its numbers. The expected proportion is
    recomputed here with numpy (c from Y ~ T, a from M ~ T, b from Y ~ T + M by
    least squares), not copied from the output."""
    from vfairness.operations.experimentation.analysis import ExperimentAnalysis

    rng = np.random.default_rng(seed)
    n = 300
    m0, m1 = rng.normal(0, 1, n), rng.normal(1, 1, n)
    arms = _MediationArms(
        pd.DataFrame({"med": m0, "y": path_b * m0 + rng.normal(0, 0.5, n)}),
        pd.DataFrame({"med": m1, "y": path_b * m1 + direct + rng.normal(0, 0.5, n)}),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decomposition = ExperimentAnalysis(None, experiment=arms).mediation_analysis("med")
    document = json.loads(json.dumps(decomposition.to_dict(), allow_nan=False))

    t = np.r_[np.zeros(n), np.ones(n)]
    m = np.r_[m0, m1]
    y = np.r_[arms.control["y"].to_numpy(), arms.treatment["y"].to_numpy()]
    c = _slope(t, y)
    a = _slope(t, m)
    design = np.column_stack([np.ones_like(t), t, m])
    b = float(np.linalg.lstsq(design, y, rcond=None)[0][2])
    expected_raw = abs(a * b / c)

    assert document["proportion_mediated_raw"] == pytest.approx(expected_raw, abs=1e-4)
    assert document["proportion_mediated"] == pytest.approx(min(expected_raw, 1.0), abs=1e-4)
    assert document["total_effect"] == pytest.approx(c, abs=1e-5)


# ===========================================================================
# 14. pulse.agent_probe: the second consumer cannot tell the two Nones apart
# ===========================================================================


def test_the_agent_probe_does_not_call_a_truncated_export_a_non_export():
    """maybe_flatten_spans is honest: it returns None, warns, and fills
    ``diagnostics`` so "the caller can now tell the two Nones apart" (its own
    docstring). agent_probe._resolve_trace_frame calls it WITHOUT diagnostics
    and then states the reassuring one. Measured on HEAD, on a truncated span
    export: notes = "The expected columns are missing and the frame is not a
    recognizable span/observation export; it was used as supplied."
    """
    from vfairness.operations.pulse.agent_probe import _resolve_trace_frame

    records = [
        {
            "trace_id": f"t{i}",
            "span_id": f"s{i}",
            "name": "tool.call",
            "attributes": {"tool.name": "search", "user.group": ["A", "B"][i % 2]},
            "start_time": 1000 + i,
        }
        for i in range(8)
    ]
    truncated = pd.DataFrame({"span": [json.dumps(r)[:60] for r in records]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _frame, _act, _grp, disclosure = _resolve_trace_frame(truncated, {}, "tool", "group")
    assert "is not a recognizable" not in disclosure["notes"], (
        f"a truncated trace export is disclosed as not being one: {disclosure['notes']!r}"
    )
    # Not merely silent about it: the disclosure says what happened.
    assert "not valid JSON" in disclosure["notes"], disclosure["notes"]
    assert "8 of 8 cell(s)" in disclosure["notes"], disclosure["notes"]


def _span_records(n):
    return [
        {
            "trace_id": f"t{i}",
            "span_id": f"s{i}",
            "name": "tool.call",
            "attributes": {"tool.name": "search", "user.group": ["A", "B"][i % 2]},
            "start_time": 1000 + i,
        }
        for i in range(n)
    ]


def test_the_truncation_disclosure_reaches_the_probe_payload():
    """The note is only worth something if it reaches agent.ingestion in the
    payload a consumer reads, not just the private resolver's return value."""
    from vfairness.operations.pulse.agent_probe import agent_probe_pulse

    truncated = pd.DataFrame({"span": [json.dumps(r)[:60] for r in _span_records(12)]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = agent_probe_pulse(truncated, {}, "tool", "group", "general", "EU")
    notes = out["data"]["agent"]["ingestion"]["notes"]
    assert "not valid JSON" in notes and "is not a recognizable" not in notes, notes


@pytest.mark.parametrize("n_records,bad_index", [(10, 3), (20, 0), (15, 14)])
def test_a_partly_truncated_export_is_flattened_and_says_rows_are_missing(n_records, bad_index):
    """One cell cut short, the rest intact: the export still flattens (above the
    80 percent floor), and the disclosure names the rows it could not read
    rather than presenting the flattened table as complete."""
    from vfairness.operations.pulse.agent_probe import _resolve_trace_frame

    cells = [
        json.dumps(r)[:60] if i == bad_index else json.dumps(r)
        for i, r in enumerate(_span_records(n_records))
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame, act, grp, disclosure = _resolve_trace_frame(
            pd.DataFrame({"span": cells}), {}, "tool", "group"
        )
    assert len(frame) == n_records - 1
    assert (act, grp) == ("tool", "group")
    assert f"1 of {n_records} cell(s)" in disclosure["notes"], disclosure["notes"]
    assert "rows from the unparseable cells are missing" in disclosure["notes"]


@pytest.mark.parametrize("n_records", [6, 10, 31])
def test_healthy_control_an_intact_export_is_flattened_without_a_truncation_note(n_records):
    from vfairness.operations.pulse.agent_probe import _resolve_trace_frame

    intact = pd.DataFrame({"span": [json.dumps(r) for r in _span_records(n_records)]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an intact export raises no truncation warning
        frame, act, grp, disclosure = _resolve_trace_frame(intact, {}, "tool", "group")
    assert len(frame) == n_records
    assert set(frame["group"]) == {"A", "B"}
    assert disclosure["form"] == "otel_spans"
    assert "not valid JSON" not in disclosure["notes"]


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}),
        pd.DataFrame({"note": ["plain text", "more text", "no json here"]}),
    ],
)
def test_healthy_control_a_genuine_non_export_keeps_the_honest_note(frame):
    """The reassuring note is still the TRUE answer for a frame that is not a
    trace export at all: the fix tells the two Nones apart, it does not drop one."""
    from vfairness.operations.pulse.agent_probe import _resolve_trace_frame

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out_frame, _act, _grp, disclosure = _resolve_trace_frame(frame, {}, "tool", "group")
    assert out_frame is frame
    assert "is not a recognizable" in disclosure["notes"], disclosure["notes"]
    assert "not valid JSON" not in disclosure["notes"]


# ===========================================================================
# 15. Follow-up on 13: the decomposition canvas, and the sibling serialisers
# ===========================================================================

_TICK, _CROSS, _UNREPORTED = "&#x2713;", "&#x2717;", "&#xb7;"

#: Panel label prefix -> the producer key that tests the same path. The
#: producer numbers its last two steps the other way round from the panel.
_PANEL_STEP_FOR_PRODUCER_KEY = {
    "Treatment → Outcome": "step1_treatment_to_outcome",
    "Treatment → Mediator": "step2_treatment_to_mediator",
    "Mediator → Outcome controlling Treatment": "step4_mediator_significant",
    "Direct effect reduced": "step3_mediator_controls_treatment",
}


def _step_markers(svg):
    """Panel label prefix -> the marker drawn beside it (tick, cross, dot)."""
    import re

    found = re.findall(r"(&#x2713;|&#x2717;|&#xb7;)</text>\s*<text[^>]*>([^<]+)</text>", svg)
    out = {}
    for marker, label in found:
        for prefix in _PANEL_STEP_FOR_PRODUCER_KEY:
            if label.startswith(prefix):
                out[prefix] = marker
    return out


def _mediated_arms(seed, path_b, direct, n=300):
    rng = np.random.default_rng(seed)
    m0, m1 = rng.normal(0, 1, n), rng.normal(1, 1, n)
    return _MediationArms(
        pd.DataFrame({"med": m0, "y": path_b * m0 + rng.normal(0, 0.5, n)}),
        pd.DataFrame({"med": m1, "y": path_b * m1 + direct + rng.normal(0, 0.5, n)}),
    )


@pytest.mark.parametrize("seed", [0, 7, 31])
@pytest.mark.parametrize("path_b,direct", [(0.8, 0.2), (0.0, 0.9), (1.2, 0.0)])
def test_the_canvas_reads_the_producers_own_step_keys(seed, path_b, direct):
    """HEALTHY CONTROL built by mediation_analysis itself. Measured before:
    every real decomposition drew four 'not reported' dots under "0/4
    Baron-Kenny steps satisfied · 4 steps not reported", because the panel read
    only step_1..step_4. path_b=0 is a noise mediator, so step 4 (b path) fails
    while the others are measured: the markers must follow each verdict BY
    MEANING, through the dataclass, its dict and a strict-JSON round trip."""
    from vfairness.operations.experimentation.analysis import ExperimentAnalysis
    from vfairness.rendering.adapters_experimentation import causal_decomposition_to_svg

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decomposition = ExperimentAnalysis(
            None, experiment=_mediated_arms(seed, path_b, direct)
        ).mediation_analysis("med")
    steps = decomposition.steps_satisfied
    assert all(v is not None for v in steps.values()), steps
    expected = {
        prefix: (_TICK if steps[key] else _CROSS)
        for prefix, key in _PANEL_STEP_FOR_PRODUCER_KEY.items()
    }
    n_true = sum(1 for v in steps.values() if v)
    as_json = json.loads(json.dumps(decomposition.to_dict(), allow_nan=False))
    for source in (decomposition, decomposition.to_dict(), as_json):
        svg = causal_decomposition_to_svg(source)
        assert _step_markers(svg) == expected
        assert f"{n_true}/4 Baron-Kenny steps satisfied" in svg
        assert "not reported" not in svg


def test_the_producer_keys_map_by_meaning_not_by_number():
    """Producer step 3 is "c' reduced" and step 4 is "b significant"; a ladder
    whose only failed step is the producer's step 3 must cross the c' < c row
    and tick the b-path row, never the other way round."""
    from vfairness.rendering.adapters_experimentation import causal_decomposition_to_svg

    svg = causal_decomposition_to_svg(
        {
            "total_effect": 0.3,
            "direct_effect": 0.25,
            "indirect_effect": 0.05,
            "mediator": "m",
            "proportion_mediated": 0.17,
            "steps_satisfied": {
                "step1_treatment_to_outcome": True,
                "step2_treatment_to_mediator": True,
                "step3_mediator_controls_treatment": False,
                "step4_mediator_significant": True,
            },
        }
    )
    markers = _step_markers(svg)
    assert markers["Direct effect reduced"] == _CROSS
    assert markers["Mediator → Outcome controlling Treatment"] == _TICK
    assert "3/4 Baron-Kenny steps satisfied" in svg


@pytest.mark.parametrize(
    "steps,n_unreported",
    [
        (
            {
                "step1_treatment_to_outcome": None,
                "step2_treatment_to_mediator": None,
                "step3_mediator_controls_treatment": None,
                "step4_mediator_significant": None,
            },
            4,
        ),
        ({"step1_treatment_to_outcome": True}, 3),
        ({"step1_treatment_to_outcome": False, "step4_mediator_significant": True}, 2),
    ],
)
def test_a_step_the_producer_did_not_report_is_still_no_verdict(steps, n_unreported):
    """The alias must not turn an absent or None step into a verdict."""
    from vfairness.rendering.adapters_experimentation import causal_decomposition_to_svg

    svg = causal_decomposition_to_svg({"mediator": "m", "steps_satisfied": steps})
    markers = _step_markers(svg)
    assert list(markers.values()).count(_UNREPORTED) == n_unreported, markers
    for prefix, key in _PANEL_STEP_FOR_PRODUCER_KEY.items():
        if steps.get(key) is not None:
            assert markers[prefix] == (_TICK if steps[key] else _CROSS)


@pytest.mark.parametrize("proportion", [0.757, 0.6371, 0.889, 0.5249, 0.351])
def test_the_canvas_prints_one_percentage_for_one_proportion(proportion):
    """Measured before: 0.755 read 75% on the gauge (truncated) and 76% in the
    recommendation (rounded) of the same SVG. Every printed percentage now
    comes from one rounded value; the expected one is computed here."""
    import re

    from vfairness.rendering.adapters_experimentation import causal_decomposition_to_svg

    expected = int(round(proportion * 100))
    svg = causal_decomposition_to_svg(
        {
            "total_effect": 0.3,
            "direct_effect": 0.1,
            "indirect_effect": 0.2,
            "mediator": "m",
            "proportion_mediated": proportion,
            "steps_satisfied": {"step_1": True},
        }
    )
    printed = re.findall(r"accounts for (\d+)%", svg) + re.findall(
        r"Partial mediation \((\d+)%\)", svg
    )
    printed += re.findall(r'font-size="18" font-weight="700" fill="#0f172a">(\d+)%<', svg)
    assert len(printed) >= 3, printed  # gauge, description, recommendation
    assert {int(p) for p in printed} == {expected}, printed


def _temporal_arms(n, seed=0):
    rng = np.random.default_rng(seed)
    return _MediationArms(
        pd.DataFrame({"t": np.arange(n), "y": rng.normal(0, 1, n), "med": 0.0}),
        pd.DataFrame({"t": np.arange(n), "y": rng.normal(0.5, 1, n), "med": 0.0}),
    )


def test_a_stability_check_that_could_not_run_is_null_in_strict_json():
    """8 rows per arm over 4 periods leaves no period with 5 rows in each arm,
    so no trend was estimated: slope and p-value are nan on the dataclass and
    were the bare NaN token in to_dict."""
    from vfairness.operations.experimentation.analysis import ExperimentAnalysis
    from vfairness.rendering.adapters_experimentation import causal_decomposition_to_svg

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ExperimentAnalysis(None, experiment=_temporal_arms(8)).temporal_stability_check(
            "t", n_periods=4
        )
    assert result.is_stable is None
    document = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert document["trend_slope"] is None and document["trend_p_value"] is None
    assert document["is_stable"] is None
    svg = causal_decomposition_to_svg({"mediator": "m", "total_effect": 0.2}, document)
    assert "COULD NOT CHECK" in svg and ">STABLE<" not in svg


@pytest.mark.parametrize("seed", [0, 3])
def test_healthy_control_a_measured_stability_check_keeps_its_numbers(seed):
    from vfairness.operations.experimentation.analysis import ExperimentAnalysis

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ExperimentAnalysis(
            None, experiment=_temporal_arms(400, seed)
        ).temporal_stability_check("t", n_periods=4)
    assert result.is_stable is not None
    document = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert document["trend_slope"] == pytest.approx(result.trend_slope, abs=1e-6)
    assert document["trend_p_value"] == pytest.approx(result.trend_p_value, abs=1e-6)
    assert document["effects_over_time"] == pytest.approx(result.effects_over_time, abs=1e-6)
    assert len(document["effects_over_time"]) == 4


def test_a_pareto_point_with_an_unmeasured_metric_is_null_in_strict_json():
    from vfairness.operations.experimentation.analysis import ExperimentAnalysis

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        points = ExperimentAnalysis(None).compute_pareto_frontier(
            {
                "treatment": {"revenue": float("nan"), "fairness": 0.95},
                "control": {"revenue": 1.00, "fairness": 0.98},
                "variant_b": {"revenue": 1.10, "fairness": 0.90},
            }
        )
    document = json.loads(json.dumps([p.to_dict() for p in points], allow_nan=False))
    by_variant = {d["variant"]: d for d in document}
    assert by_variant["treatment"]["metrics"]["revenue"] is None
    assert by_variant["treatment"]["is_pareto_optimal"] is None
    assert by_variant["treatment"]["missing_metrics"] == ["revenue"]
    # HEALTHY CONTROL in the same call: the measured values and verdicts stand.
    assert by_variant["treatment"]["metrics"]["fairness"] == pytest.approx(0.95)
    assert by_variant["control"]["metrics"] == pytest.approx({"revenue": 1.0, "fairness": 0.98})
    assert by_variant["control"]["is_pareto_optimal"] is True
    assert by_variant["variant_b"]["is_pareto_optimal"] is True


def _het_experiment(groups):
    from vfairness.operations.experimentation.experiment import (
        ExperimentConfig,
        FairnessExperiment,
    )

    spread = [0.0, 1.0, 2.0, 3.0] * 15

    def arm(shift):
        g, y = [], []
        for name, extra in groups:
            g += [name] * len(spread)
            y += [v + shift + extra for v in spread]
        return pd.DataFrame({"g": g, "y": y})

    return FairnessExperiment(
        arm(0.0), arm(0.5), ["g"], "y", config=ExperimentConfig(random_state=1234, n_bootstrap=200)
    )


def test_a_heterogeneity_test_that_could_not_run_is_null_in_strict_json():
    """One intersection: no between-group comparison, het p-value nan, written
    as the bare NaN token by to_dict and by save()."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _het_experiment([("A", 0.0)]).detect_heterogeneous_effects()
    assert result.heterogeneity_detected is None
    document = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert document["heterogeneity_p_value"] is None
    assert document["heterogeneity_detected"] is None


@pytest.mark.parametrize("extra_b", [0.0, 0.8])
def test_healthy_control_a_measured_experiment_keeps_every_number(extra_b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _het_experiment([("A", 0.0), ("B", extra_b)]).detect_heterogeneous_effects()
    document = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert document["heterogeneity_p_value"] == pytest.approx(
        result.heterogeneity_p_value, abs=1e-6
    )
    assert document["overall_effect"] == pytest.approx(result.overall_effect, abs=1e-6)
    assert document["overall_ci"] == pytest.approx(list(result.overall_ci), abs=1e-6)
    for row, effect in zip(document["intersection_effects"], result.intersection_effects):
        assert row["effect"] == pytest.approx(effect.effect, abs=1e-6)
        assert row["p_value"] == pytest.approx(effect.p_value, abs=1e-6)
        assert row["ci_lower"] == pytest.approx(effect.ci_lower, abs=1e-6)


def test_an_untested_intersection_is_null_in_json_and_nan_in_the_frame():
    """The JSON boundary gets null; the in-process tidy frame keeps its float
    columns with NaN, which is what to_dataframe readers test with isnan."""
    from vfairness.operations.experimentation.experiment import (
        ExperimentResult,
        IntersectionEffect,
    )

    nan = float("nan")
    untested = IntersectionEffect(("X",), 1.0, 6.0, 5.0, nan, nan, nan, nan, 1, 1, None, None)
    tested = IntersectionEffect(("Y",), 1.0, 1.5, 0.5, 0.1, 0.9, 0.012, 0.41, 40, 40, True, True)
    result = ExperimentResult(
        overall_effect=0.7,
        overall_ci=(nan, nan),
        overall_p_value=0.03,
        intersection_effects=[untested, tested],
        heterogeneity_detected=None,
        heterogeneity_p_value=nan,
        power_results={("X",): nan, ("Y",): 0.83},
        n_intersections=2,
    )
    document = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    row_x, row_y = document["intersection_effects"]
    for key in ("ci_lower", "ci_upper", "p_value", "effect_size_d"):
        assert row_x[key] is None, key
    assert row_x["effect"] == pytest.approx(5.0)
    assert row_y["p_value"] == pytest.approx(0.012)
    assert document["overall_ci"] == [None, None]
    assert document["power_results"] == {"('X',)": None, "('Y',)": pytest.approx(0.83)}

    frame = result.to_dataframe()
    assert frame["p_value"].dtype.kind == "f"
    assert np.isnan(frame["p_value"].iloc[0])
    assert frame["p_value"].iloc[1] == pytest.approx(0.012)
    # A column with no measured value at all is still a float column of NaN,
    # not an object column of None (which is what a frame built from the
    # JSON-safe dict would hold).
    import dataclasses

    only_untested = dataclasses.replace(result, intersection_effects=[untested])
    lone = only_untested.to_dataframe()
    assert lone["p_value"].dtype.kind == "f" and np.isnan(lone["p_value"].iloc[0])


# ===========================================================================
# 16. The last two NaN boundaries: get_summary and PowerResult
# ===========================================================================


def test_a_summary_with_an_untested_heterogeneity_is_null_in_strict_json():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        experiment = _het_experiment([("A", 0.0)])
        experiment.detect_heterogeneous_effects()
        summary = experiment.get_summary()
    document = json.loads(json.dumps(summary, allow_nan=False))
    assert "heterogeneity_p_value" in document and document["heterogeneity_p_value"] is None
    assert document["heterogeneity_detected"] is None


@pytest.mark.parametrize("extra_b", [0.0, 0.8])
def test_healthy_control_a_measured_summary_keeps_its_numbers(extra_b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        experiment = _het_experiment([("A", 0.0), ("B", extra_b)])
        result = experiment.detect_heterogeneous_effects()
        summary = experiment.get_summary()
    document = json.loads(json.dumps(summary, allow_nan=False))
    assert document["overall_effect"] == pytest.approx(result.overall_effect, abs=1e-4)
    assert document["overall_p_value"] == pytest.approx(result.overall_p_value, abs=1e-4)
    assert document["heterogeneity_p_value"] == pytest.approx(
        result.heterogeneity_p_value, abs=1e-4
    )


def _power_analyzer(n_per_group, observed_f):
    from vfairness.operations.experimentation.experiment import FairnessExperiment
    from vfairness.operations.experimentation.power import FairnessPowerAnalyzer, PowerConfig

    rng = np.random.default_rng(1)

    def arm():
        df = pd.DataFrame({"gender": np.repeat(["m", "f"], n_per_group)})
        df["y"] = rng.normal(0, 1, len(df))
        return df

    control, treatment = arm(), arm()
    if not observed_f:
        treatment.loc[treatment.gender == "f", "y"] = np.nan
    return FairnessPowerAnalyzer(
        FairnessExperiment(control, treatment, ["gender"], "y"), PowerConfig()
    )


@pytest.mark.parametrize("n_per_group", [40, 60, 90])
@pytest.mark.parametrize("effect_size", [0.3, 0.5])
def test_an_uncomputed_power_is_null_in_strict_json_and_nan_in_the_frame(n_per_group, effect_size):
    """The 'f' intersection has rows but no treatment outcome, so its power was
    not computed. PowerResult.to_dict wrote nan (the bare NaN token); it writes
    null now. get_power_summary is an in-process DataFrame and keeps NaN in a
    float column, which DataFrame.to_json already writes as null. The measured
    'm' intersection is the healthy control: its power is recomputed here from
    the two-sided normal approximation, not copied from the output."""
    from statistics import NormalDist

    analyzer = _power_analyzer(n_per_group, observed_f=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        detailed = {r.intersection: r for r in analyzer.get_detailed_results(effect_size)}
        summary = analyzer.get_power_summary(effect_size)

    document = json.loads(json.dumps([r.to_dict() for r in detailed.values()], allow_nan=False))
    by_name = {tuple(d["intersection"]): d for d in document}
    assert "power" in by_name[("f",)] and by_name[("f",)]["power"] is None
    assert by_name[("f",)]["is_powered"] is None

    z = NormalDist().inv_cdf(0.975)
    expected = NormalDist().cdf(effect_size * (n_per_group / 2) ** 0.5 - z)
    assert by_name[("m",)]["power"] == pytest.approx(expected, abs=2e-3)

    assert summary["power"].dtype.kind == "f"
    by_row = summary.set_index("intersection")
    assert np.isnan(by_row.loc["('f',)", "power"])
    assert by_row.loc["('m',)", "power"] == pytest.approx(expected, abs=2e-3)
    assert json.loads(summary.to_json(orient="records"))  # strict-parseable as is
    strict = json.loads(summary.to_json(orient="records"), parse_constant=lambda c: pytest.fail(c))
    assert {r["intersection"]: r["power"] for r in strict}["('f',)"] is None
