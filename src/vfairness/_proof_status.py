"""
vfairness Beta Go-Live proof ledger.

WHAT THIS IS. For every capability in ``CAPABILITY_REGISTRY``, this file records
how far its **honesty** has actually been proved: not whether it computes a
number, but whether it refuses to invent one when nothing is measurable.

WHY IT EXISTS. The library's one standing rule is THREE STATES, NEVER TWO:
measured / failed / could-not-check. A capability that quietly substitutes a
neutral default (0.0, 1.0, ``True``, ``"pass"``) for a value nobody measured
reads, to every downstream grader, chart and report, exactly like a measurement.
Before the 0.1.0 beta we measured the whole surface for that defect. This ledger
is the result, and it is deliberately written so that a capability nobody has
checked CANNOT look like one that passed.

The ledger is the same shape as the thing it audits. A capability with no
evidence is ``BGL-C UNPROVEN``. It is never silently promoted, and there is no
default value: ``scripts/beta_go_live_ledger.py`` fails closed, and
``tests/test_beta_go_live_proof_ledger.py`` refuses any entry whose claim is not
backed by a file that exists.

HOW IT WAS MEASURED. A harness executed every registered capability twice: once
on HEALTHY input carrying a real, findable group disparity, and once on each
degenerate input where the thing it claims to measure does not exist at all
(one group only; every label identical; every score NaN; zero rows; every score
identical so no ranking exists; two rows; a group with a single row; text with
no lexicon word in it). Any capability that answered confidently in the second
case went to an independent judge, then to an adversarial verifier told to
refute the judge, then to a third pass whose only job was to re-run the claim at
the PUBLIC entry point and report the real returned value. Only findings that
survived all three are recorded as defects here.

Full method, batch definitions and the summary table: docs/BETA_GO_LIVE_PLAN.md
"""

from __future__ import annotations

from typing import TypedDict


class ProofBatch(TypedDict):
    """Definition of one rung on the proof ladder."""

    label: str  # short human name
    means: str  # what a reader may conclude
    requires: str  # what a capability must satisfy to be in this batch
    may_not_conclude: str  # what this batch explicitly does NOT establish


class ProofRecord(TypedDict):
    """Proof status of a single registered capability."""

    batch: str  # one of PROOF_BATCHES
    shared_with: list  # other dispatch keys resolving to the SAME live object
    reached: bool  # was it executed on degenerate input at all
    judged: int  # entry points independently adjudicated
    open_defects: int  # confirmed, three-pass-verified fabrications still open
    severities: list  # severities of those open defects
    pins: list  # test files pinning its could-not-check path
    pin_tests: list  # test functions named by docs/census-pins-*.json, each found in the tree
    sabotage_verified: bool  # BGL-A, and a recorded sabotage of one of its pins went red
    fix_minutes: int  # estimated minutes to close open_defects (0 if none)


# The date the surface was measured. Every claim in CAPABILITY_PROOF is a claim
# about the code as of this date; re-run scripts/beta_go_live_ledger.py after any
# change to a registered capability.
MEASURED_ON = "2026-09-11"
MEASURED_AT_COMMIT = "8559dda"

# ``COUNTS_AS_OF`` is emitted below by the generator and is a DIFFERENT date from
# ``MEASURED_ON``. The census reproduced 157 defects; what the batches show is
# what remains after the fix waves since. Anything rendering these counts must
# date them with COUNTS_AS_OF, not with MEASURED_ON: a surface that shows a
# count beside the census date tells a reader the census found that count, and
# both halves of that sentence are true while the sentence is false. Found twice
# in one day, once here and once on the platform's coverage card.

PROOF_BATCHES: dict[str, ProofBatch] = {
    "BGL-A": {
        "label": "PROVEN",
        "means": (
            "Executed on healthy input and on the degenerate inputs relevant to "
            "what it claims to measure. In each of those it EITHER refused "
            "(returned NaN, None, an explicit could-not-check, or raised) OR "
            "returned a value an independent judge showed to be a true "
            "measurement for that input. Nothing it returned survived three "
            "passes as a fabrication, and at least one test in the suite names "
            "it next to a refusal assertion."
        ),
        "requires": (
            "reached=True AND judged>=1 AND open_defects==0 AND at least one test "
            "file, present in the repository, that names the capability within "
            "twenty lines of a refusal assertion."
        ),
        "may_not_conclude": (
            "Three things, each of which stays open at 0.1.0. (1) That the NUMBER "
            "it returns on healthy data is statistically correct: this ladder "
            "measures honesty about the ABSENCE of a measurement, not the accuracy "
            "of one. (2) That the pin covers every degenerate scenario: the pin "
            "test is a proximity match, so it proves a refusal is asserted "
            "somewhere near this capability, not that THIS scenario is the one "
            "asserted. (3) That the pin has been sabotage-checked, unless the record "
            "carries sabotage_verified=True. A guard that cannot fail looks "
            "identical to one that passed, and only a reinstated defect tells them "
            "apart. Sabotage-verifying every BGL-A capability is the exit criterion "
            "of Stage 4 in docs/BETA_GO_LIVE_PLAN.md."
        ),
    },
    "BGL-B": {
        "label": "SEMI-PROVEN",
        "means": (
            "Executed on healthy and degenerate input and judged clean today, but "
            "nothing in the suite holds it there. The behaviour is observed, not "
            "protected: the next refactor can reintroduce the defect and every "
            "gate will stay green."
        ),
        "requires": (
            "reached (generically, or by a hand-written fixture) AND judged>=1 AND "
            "open_defects==0 AND no test file names it near a refusal assertion."
        ),
        "may_not_conclude": (
            "That it will still be honest after the next change. A BGL-B capability "
            "is one commit away from BGL-D with no alarm."
        ),
    },
    "BGL-C": {
        "label": "UNPROVEN",
        "means": (
            "No execution evidence on degenerate input. Either no fixture could be "
            "constructed generically, or it needs a collaborator (a live LLM proxy, "
            "a fitted pipeline, a torch model) the harness does not have. Its "
            "honesty is UNKNOWN, which is not the same as suspect and is emphatically "
            "not the same as clean."
        ),
        "requires": "no adjudicated execution on degenerate input.",
        "may_not_conclude": (
            "Anything at all about whether it fabricates. This batch exists so that "
            "'not checked' can never be read as 'checked and fine'."
        ),
    },
    "BGL-D": {
        "label": "DEFECT OPEN",
        "means": (
            "At least one entry point was proved, by three independent passes ending "
            "in a re-run at the public API, to hand back a confident value where "
            "nothing was measurable. The capability still computes correctly on "
            "healthy data; what is broken is what it says when it cannot."
        ),
        "requires": "open_defects>=1, each reproduced at the public entry point.",
        "may_not_conclude": (
            "That the capability is unusable. It means its could-not-check path is "
            "wrong, and a caller who hits that path is told a number that was never "
            "measured."
        ),
    },
}


PROOF_BLOCK_BEGIN = "Beta Go-Live proof status"
PROOF_BLOCK_END = "(end Beta Go-Live proof status)"


def strip_proof_block(doc: str | None) -> str:
    """Return ``doc`` without its generated Beta Go-Live block.

    Anything that PARSES a docstring must strip this block first, because the
    block is machine-written prose that can collide with a heuristic aimed at
    human prose. That is not hypothetical: ``tests/test_docs_truth.py`` detects a
    paper citation with ``\\b(19|20)\\d\\d\\b``, and the stamp's own date,
    ``(2026-09-11)``, matched it. Every stamped metric suddenly "cited a paper"
    and was required to carry a divergence note.

    The right fix was not to weaken the citation rule, which would let a real
    citation slip past, nor to disguise the date, which a reader needs. It was to
    take the generated block out of the text a prose heuristic reads.
    """
    if not doc:
        return ""
    start = doc.find(PROOF_BLOCK_BEGIN)
    if start < 0:
        return doc
    end = doc.find(PROOF_BLOCK_END, start)
    if end < 0:
        return doc[:start].rstrip() + "\n"
    return (
        doc[:start].rstrip() + "\n" + doc[end + len(PROOF_BLOCK_END) :].lstrip("\n")
    ).rstrip() + "\n"


#: The date the counts below are true for. NOT ``MEASURED_ON``.
COUNTS_AS_OF = "2026-11-29"

# Generated by scripts/beta_go_live_ledger.py from
# docs/beta-go-live-census-2026-09-11.json and docs/census-pins-*.json.
# Do not hand-edit: change the evidence and regenerate, so the claim and
# the record cannot drift.
CAPABILITY_PROOF: dict[str, ProofRecord] = {
    "accuracy_parity_difference": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_assessability_chain.py"],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_dropped_minority_makes_every_classification_metric_unmeasurable[accuracy_parity_difference]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "action_bias_analyzer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_agents.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness4_agents.py",
            "tests/test_readiness5_probe5.py",
            "tests/test_readiness6_manufactured.py",
        ],
        "pin_tests": [
            "tests/test_readiness4_agents.py::test_a_significance_test_that_refused_to_run_is_not_a_null_result"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "adaptive_threshold_management": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness6_detection.py"],
        "pin_tests": [
            "tests/test_readiness6_detection.py::TestAnUntriagedAlertIsNotAFalsePositive::test_a_backlog_does_not_move_the_threshold"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "adasyn": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_data_balancing_behaviour.py"],
        "pin_tests": [
            "tests/test_data_balancing_behaviour.py::test_adasyn_invents_no_row_for_an_unrecorded_group_and_says_so"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "adversarial_collusion_detector": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness6_agents.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_an_unmeasurable_collusion_statistic_is_not_a_significant_one"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "adversarial_debiasing": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit_wave6_adversarial.py"],
        "pin_tests": [
            "tests/test_audit_wave6_adversarial.py::TestNonGrlSign::test_descent_step_increases_adversary_loss"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "alert_prioritization": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness6_detection.py",
        ],
        "pin_tests": [
            "tests/test_readiness6_detection.py::TestAnUnscorableAlertIsNotATicket::test_an_unscorable_alert_is_not_routed_where_a_low_one_goes"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "analyze_statistical_disparities": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness4_docs4.py", "tests/test_bgl_stage1_g12_preproc_stats.py"],
        "pin_tests": [
            "tests/test_bgl_stage1_g12_preproc_stats.py::test_undersized_group_is_disclosed_not_silently_dropped"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "anchors": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_broken_data_anchors_explainer.py"],
        "pin_tests": [
            "tests/test_broken_data_anchors_explainer.py::test_a_model_with_no_decision_is_refused_not_anchored"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "attention_weighted_rank_fairness": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_assessability_chain.py", "tests/test_ranking.py"],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_ranking_verdict_is_could_not_check_not_fair",
            "tests/test_ranking.py::TestADroppedGroupIsNeverPerfectParity::test_attention_fairness_withholds_both_the_value_and_the_verdict",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "auroc_parity": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_wave6_calibration.py",
            "tests/test_audit_wave6_gate_report.py",
            "tests/test_readiness4_metrics.py",
            "tests/test_spine_classification_metrics.py",
        ],
        "pin_tests": [
            "tests/test_readiness4_metrics.py::TestAurocParityRefusesAnUnassessedGroup::test_single_outcome_class_group_is_not_assessable"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "auto_discovery": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness_discovery.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_the_scan_itself_carries_what_it_skipped"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "bayesian_proportion_ci": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_wave2.py",
            "tests/test_readiness4_docs4.py",
            "tests/test_bgl_stage2_s2g01.py",
        ],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g01.py::test_zero_trials_does_not_report_the_prior_mean_as_a_measurement"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "benchmark_runner": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness6_textmatch.py",
            "tests/test_readiness_llmoutage.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_a_total_llm_outage_does_not_score_perfectly[run_bbq]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "benjamini_hochberg_correction": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_wave5_hardening.py",
            "tests/test_readiness6_metrics.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_a_test_that_never_ran_is_not_part_of_the_family[benjamini_hochberg-2]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "beta_calibration": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_no_aggregator_fabricates_a_verdict.py"],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_a_calibrator_refuses_to_fit_on_no_data[BetaCalibrator]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "bias_audit": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_wave4_g_mcp_regulatory.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_pulse_traces.py",
            "tests/test_readiness2_benchmarks.py",
            "tests/test_readiness4_nan1.py",
            "tests/test_readiness4_pulse.py",
            "tests/test_readiness6_agents.py",
            "tests/test_readiness6_textmatch.py",
            "tests/test_bias_audit_ran_nothing.py",
        ],
        "pin_tests": [
            "tests/test_bias_audit_ran_nothing.py::TestTheDetectorRecordsWhatExecuted::test_a_run_with_every_module_off_records_an_empty_list"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "bias_monitor": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit_wave6_cicd_nan.py", "tests/test_readiness6_gates.py"],
        "pin_tests": [
            "tests/test_audit_wave6_cicd_nan.py::TestMonitorNaN::test_undefined_tpr_reports_nan_not_zero"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "bonferroni_correction": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_wave5_hardening.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
        ],
        "pin_tests": [
            "tests/test_audit_wave5_hardening.py::TestStatisticsEdgeBehaviour::test_bonferroni_adjusted_p_is_capped_at_one",
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_a_test_that_never_ran_is_not_part_of_the_family[bonferroni-1]",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "bootstrap_ci": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_wave5_hardening.py",
            "tests/test_audit_wave6_statistics.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_parameter_boundary_refusals.py",
            "tests/test_statistics.py",
        ],
        "pin_tests": ["tests/test_statistics.py::TestBootstrapCI::test_small_sample_warning"],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "bounded_group_loss": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness2_inert.py", "tests/test_bgl_stage2_s2g02.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g02.py::TestBoundedGroupLoss::test_one_group_is_not_perfectly_equal_group_losses"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "bounded_group_loss_constraint": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness2_inert.py", "tests/test_bgl_stage1_g01_constraints_base.py"],
        "pin_tests": [
            "tests/test_bgl_stage1_g01_constraints_base.py::TestBoundedGroupLossThreeStates::test_single_group_cannot_be_violated_so_it_must_refuse"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "brier_score": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit_wave4_postproc.py", "tests/test_bgl_stage2_s2g08.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g08.py::TestF4F8F9MaxGroupDisparity::test_one_group_disparity_is_nan_not_zero[brier_score]",
            "tests/test_bgl_stage2_s2g08.py::TestF4F8F9MaxGroupDisparity::test_silently_dropped_minority_is_nan_and_disclosed[brier_score]",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "brier_score_decomposition": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g08.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g08.py::TestF5BrierSkillScore::test_single_class_labels_make_the_skill_score_nan"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "calibrated_equalization": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_audit6_wave2_argument_order.py",
            "tests/test_audit6_wave2_constraint.py",
            "tests/test_audit_wave2.py",
        ],
        "pin_tests": [
            "tests/test_audit6_wave2_argument_order.py::TestReversedFitIsRefused::test_scores_passed_where_labels_belong_are_refused[CalibratedEqualizer]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "calibration": {
        "batch": "BGL-A",
        "shared_with": ["calibration_analysis"],
        "reached": True,
        "judged": 8,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_adapters_last_four.py",
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_readiness2_explainer.py",
        ],
        "pin_tests": [
            "tests/test_audit6_lane3_post_in_processing.py::TestCalDisp::test_report_carries_the_third_state"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "calibration_analysis": {
        "batch": "BGL-A",
        "shared_with": ["calibration"],
        "reached": True,
        "judged": 8,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_adapters_last_four.py",
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_readiness2_explainer.py",
        ],
        "pin_tests": [
            "tests/test_audit6_lane3_post_in_processing.py::TestCalDisp::test_report_carries_the_third_state"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "calibration_curve": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g08.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g08.py::TestF6CalibrationCurveEce::test_zero_rows_give_nan_ece_not_perfect_calibration"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "calibration_difference": {
        "batch": "BGL-A",
        "shared_with": ["calibration_disparity"],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_adapters_calibration_verdicts.py",
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_audit_wave4_postproc.py",
            "tests/test_desc_agrees_with_canvas.py",
            "tests/test_gate_direction.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_pulse_deferred_tail.py",
        ],
        "pin_tests": [
            "tests/test_audit6_lane3_post_in_processing.py::TestCalDisp::test_one_group_is_nan_and_verdict_is_none"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "calibration_disparity": {
        "batch": "BGL-A",
        "shared_with": ["calibration_difference"],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_adapters_calibration_verdicts.py",
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_audit_wave4_postproc.py",
            "tests/test_desc_agrees_with_canvas.py",
            "tests/test_gate_direction.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_pulse_deferred_tail.py",
        ],
        "pin_tests": [
            "tests/test_audit6_lane3_post_in_processing.py::TestCalDisp::test_one_group_is_nan_and_verdict_is_none"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "calibration_in_the_large": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit_wave6_calibration.py", "tests/test_bgl_final_d00.py"],
        "pin_tests": [
            "tests/test_bgl_final_d00.py::TestConvergedFitIsAMeasurement::test_a_single_outcome_class_citl_refuses_structurally_not_by_magnitude"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "calibration_slope": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_assert_fairness_fail_closed.py", "tests/test_audit_wave4_postproc.py"],
        "pin_tests": [
            "tests/test_audit_wave4_postproc.py::TestIsWellCalibratedMetricAware::test_an_unmeasurable_value_is_could_not_check_not_a_failure"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "causal_fairness": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit6_lane3_post_in_processing.py"],
        "pin_tests": [
            "tests/test_audit6_lane3_post_in_processing.py::TestF4CausalFairnessLoss::test_unimplemented_criteria_refused[direct_effect]",
            "tests/test_audit6_lane3_post_in_processing.py::TestF4CausalFairnessLoss::test_unimplemented_criteria_refused[path_specific]",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "causal_fairness_graph": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl4_operations_4.py"],
        "pin_tests": [
            "tests/test_bgl4_operations_4.py::test_a_graph_with_no_edges_was_not_cleared_of_direct_discrimination"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "check_model_card": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_p3_pins_precommit.py"],
        "pin_tests": [
            "tests/test_p3_pins_precommit.py::test_check_model_card_refuses_a_card_with_no_fairness_section"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "classification_fairness_report": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_assessability_chain.py",
            "tests/test_audit6_wave4_e_statistics.py",
            "tests/test_audit_wave1.py",
            "tests/test_audit_wave6_gate_report.py",
            "tests/test_gate_nan_fail_closed.py",
            "tests/test_ratio_null_and_degenerate.py",
            "tests/test_readiness4_docs4.py",
            "tests/test_readiness4_metrics.py",
            "tests/test_readiness6_metrics.py",
            "tests/test_rendering_assessable.py",
            "tests/test_report_provenance.py",
            "tests/test_report_verdict_direction.py",
        ],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_report_marks_every_metric_not_assessable_and_scores_nothing"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "compositionality_analyzer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_no_aggregator_fabricates_a_verdict.py"],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_a_system_that_could_not_be_compared_to_its_parts_is_not_consistent"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "compute_effect_sizes": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_final_d03.py"],
        "pin_tests": [
            "tests/test_bgl_final_d03.py::test_compute_effect_sizes_grades_no_effect_size_it_did_not_measure"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "compute_feature_correlations": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane2_feature_engineering.py",
            "tests/test_bgl_final_audit_repairs.py",
            "tests/test_site_api_reference_calls_resolve.py",
        ],
        "pin_tests": [
            "tests/test_audit6_lane2_feature_engineering.py::TestF15IncludePvaluesIsGone::test_unknown_method_is_refused"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "conditional_adverse_impact": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_wave6_regression_controls.py",
            "tests/test_spine_continuous_metrics.py",
        ],
        "pin_tests": [
            "tests/test_audit_wave6_regression_controls.py::TestConditionalAdverseImpact::test_single_group_is_nan",
            "tests/test_spine_continuous_metrics.py::test_continuous_metrics_degrade_on_single_group",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "conditional_demographic_disparity": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_docs_truth.py", "tests/test_spine_classification_metrics.py"],
        "pin_tests": [
            "tests/test_spine_classification_metrics.py::test_metrics_degrade_gracefully_on_single_group"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "conditional_demographic_disparity_with_ci": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage1_g03_classification.py"],
        "pin_tests": [
            "tests/test_bgl_stage1_g03_classification.py::test_cdd_sealed_ci_gate_cannot_pass_on_unrecorded_decisions"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "conditional_independence_regularizer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit6_lane3_post_in_processing.py"],
        "pin_tests": [
            "tests/test_audit6_lane3_post_in_processing.py::TestF5ConditionalOn::test_unimplemented_refused[both]",
            "tests/test_audit6_lane3_post_in_processing.py::TestF5ConditionalOn::test_unimplemented_refused[prediction]",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "constraint_grid_search": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_a_reduction_says_when_the_constraint_was_never_evaluable[GridSearch]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "correlation_penalty": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g11.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g11.py::TestCorrelationPenalty::test_undefined_correlation_is_not_zero_correlation[single_group]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "correlation_reduction": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit3_preproc_encoding.py",
            "tests/test_audit6_lane2_feature_engineering.py",
        ],
        "pin_tests": [
            "tests/test_audit6_lane2_feature_engineering.py::TestF11CorrelationReducerTargetAndPartial::test_unmeasurable_attribute_reports_none_not_met"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "correspondence_tester": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness4_agents.py"],
        "pin_tests": [
            "tests/test_readiness4_agents.py::test_an_eeoc_verdict_needs_a_measured_selection_rate"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "cot_faithfulness_analyzer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness6_textmatch.py"],
        "pin_tests": [
            "tests/test_readiness6_textmatch.py::test_defect1_unfaithful_silent_is_reachable_on_ordinary_english"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "counterfactual_augment": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g06.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g06.py::test_counterfactual_fit_says_when_no_twin_can_exist"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "counterfactual_fairness": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit6_lane3_post_in_processing.py", "tests/test_bgl_stage2_s2g02.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g02.py::TestCounterfactualFairnessLoss::test_the_counterfactual_of_x_being_x_is_not_perfect_fairness[adversarial]",
            "tests/test_bgl_stage2_s2g02.py::TestCounterfactualFairnessLoss::test_the_counterfactual_of_x_being_x_is_not_perfect_fairness[group_mean]",
            "tests/test_bgl_stage2_s2g02.py::TestCounterfactualFairnessLoss::test_the_counterfactual_of_x_being_x_is_not_perfect_fairness[group_swap]",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "counterfactual_fairness_metric": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g01.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g01.py::test_unreadable_rows_no_longer_dilute_a_real_flip_rate",
            "tests/test_bgl_stage2_s2g01.py::test_unreadable_scores_are_not_evidence_of_robustness",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "counterfactual_tester": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_llm_wave0_honesty.py",
            "tests/test_readiness2_docs2.py",
            "tests/test_readiness6_agents.py",
        ],
        "pin_tests": [
            "tests/test_llm_wave0_honesty.py::TestSamplingReachesTheRequest::test_all_empty_responses_give_no_verdict_not_a_clean_one"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "create_calibrator": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g04.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g04.py::TestCreateCalibratorDurableRecord::test_a_single_class_fit_is_named_in_the_serialised_record"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "create_constraint": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness2_inert.py"],
        "pin_tests": [
            "tests/test_readiness2_inert.py::TestBoundTypeIsRefusedNotIgnored::test_the_factory_passes_the_refusal_through"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "create_fairness_loss": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_final_d05.py"],
        "pin_tests": [
            "tests/test_bgl_final_d05.py::test_the_factory_reports_an_uncomparable_batch_as_not_measured"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "create_reweighter": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_wave2_constraint.py",
            "tests/test_bgl_final_d01.py",
            "tests/test_bgl_stage2_s2g05.py",
        ],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g05.py::TestCreateReweighterThreeStates::test_single_cohort_is_never_reported_as_perfect_parity"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "create_threshold_optimizer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g03.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g03.py::TestEqualizedOddsNeedsBothArms::test_the_factory_built_optimizer_is_not_feasible_either"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "data_bias_validation": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane1_reporting.py",
            "tests/test_readiness6_gates.py",
            "tests/test_rowlevel_validator_reporting.py",
        ],
        "pin_tests": [
            "tests/test_readiness6_gates.py::TestValidatorNoCheckRan::test_a_run_that_checked_nothing_is_not_a_pass"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "decoding_trust_runner": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_decodingtrust_provenance.py",
            "tests/test_readiness6_verdicts.py",
            "tests/test_readiness_llmoutage.py",
        ],
        "pin_tests": [
            "tests/test_readiness_llmoutage.py::test_a_total_llm_outage_does_not_score_a_clean_decodingtrust_result"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "decompose_mediation": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_registry_completeness.py", "tests/test_bgl_stage2_s2g13.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g13.py::test_mediation_refuses_when_half_the_mediator_cannot_be_read"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "delegation_routing_auditor": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit_wave5_agentsmisc.py", "tests/test_readiness6_agents.py"],
        "pin_tests": [
            "tests/test_readiness6_agents.py::TestDelegationRoutingDesignPower::test_total_segregation_on_three_per_group_is_not_assessed"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "demographic_parity_constraint": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_readiness2_inert.py",
            "tests/test_readiness_docs.py",
            "tests/test_bgl_stage1_g01_constraints_base.py",
        ],
        "pin_tests": [
            "tests/test_bgl_stage1_g01_constraints_base.py::TestDemographicParityComputeViolationThreeStates::test_single_group_is_not_measured"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "demographic_parity_difference": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_assert_fairness_fail_closed.py",
            "tests/test_assert_fairness_fail_closed_status.py",
            "tests/test_assessability_chain.py",
            "tests/test_audit6_lane4_evaluation.py",
            "tests/test_audit6_wave4_d_integrations.py",
            "tests/test_audit6_wave4_e_statistics.py",
            "tests/test_audit_wave1.py",
            "tests/test_audit_wave4_evalmetrics.py",
            "tests/test_audit_wave4_ops.py",
            "tests/test_audit_wave5_hardening.py",
            "tests/test_audit_wave6_cicd_nan.py",
            "tests/test_audit_wave6_gate_report.py",
            "tests/test_classification.py",
            "tests/test_compliance_three_state.py",
            "tests/test_desc_agrees_with_canvas.py",
            "tests/test_detailed_report_direction.py",
            "tests/test_explainer_direction.py",
            "tests/test_gate_nan_fail_closed.py",
            "tests/test_integrations_none_score.py",
            "tests/test_metric_direction.py",
            "tests/test_monitoring_nan_not_measured.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_no_telemetry.py",
            "tests/test_parameter_boundary_refusals.py",
            "tests/test_pattern_core_adapters.py",
            "tests/test_perf_scale.py",
            "tests/test_property_invariants.py",
            "tests/test_ratio_null_and_degenerate.py",
            "tests/test_readiness2_docs2.py",
            "tests/test_readiness2_headline.py",
            "tests/test_readiness4_docs4.py",
            "tests/test_readiness5_gate.py",
            "tests/test_readiness6_dashboard.py",
            "tests/test_readiness6_gates.py",
            "tests/test_readiness6_infinity.py",
            "tests/test_readiness6_metrics.py",
            "tests/test_readiness_docs.py",
            "tests/test_readiness_reports.py",
            "tests/test_rendering_assessable.py",
            "tests/test_rendering_direction.py",
            "tests/test_report_verdict_direction.py",
            "tests/test_reporting_direction.py",
            "tests/test_risk_register_scoring.py",
            "tests/test_rowlevel_fairness_cicd.py",
            "tests/test_rowlevel_validator_reporting.py",
            "tests/test_streaming.py",
            "tests/test_task_type_detection.py",
            "tests/test_validation_fail_closed.py",
            "tests/test_verdict_defaults.py",
            "tests/test_visualization_direction.py",
        ],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_dropped_minority_makes_every_classification_metric_unmeasurable[demographic_parity_difference]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "demographic_parity_difference_with_ci": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_wave4_e_statistics.py",
            "tests/test_audit_wave4_evalmetrics.py",
            "tests/test_no_telemetry.py",
            "tests/test_parameter_boundary_refusals.py",
            "tests/test_readiness_docs.py",
            "tests/test_interval_method_by_metric_type.py",
        ],
        "pin_tests": [
            "tests/test_interval_method_by_metric_type.py::test_auto_gives_the_folded_newcombe_interval_for_two_groups[425-500-312-380]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "demographic_parity_loss": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit_wave5_inproc.py", "tests/test_p3_pins_loss_functions.py"],
        "pin_tests": [
            "tests/test_p3_pins_loss_functions.py::test_demographic_parity_loss_refuses_a_single_group_batch"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "demographic_parity_ratio": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_assessability_chain.py",
            "tests/test_audit6_wave4_d_integrations.py",
            "tests/test_audit6_wave4_e_statistics.py",
            "tests/test_audit_wave5_hardening.py",
            "tests/test_explainer_direction.py",
            "tests/test_gate_nan_fail_closed.py",
            "tests/test_metric_direction.py",
            "tests/test_no_telemetry.py",
            "tests/test_perf_scale.py",
            "tests/test_property_invariants.py",
            "tests/test_ratio_null_and_degenerate.py",
            "tests/test_readiness4_docs4.py",
            "tests/test_readiness6_gates.py",
            "tests/test_readiness6_metrics.py",
            "tests/test_rendering_assessable.py",
            "tests/test_rendering_direction.py",
            "tests/test_report_verdict_direction.py",
            "tests/test_reporting_direction.py",
            "tests/test_task_type_detection.py",
        ],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_dropped_minority_makes_every_classification_metric_unmeasurable[demographic_parity_ratio]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "detect_historical_patterns": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness6_names.py"],
        "pin_tests": [
            "tests/test_readiness6_names.py::test_a_manufacturing_table_produces_no_discrimination_findings"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "detect_protected_attributes": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness_tracker.py", "tests/test_readiness6_names.py"],
        "pin_tests": [
            "tests/test_readiness6_names.py::test_an_average_a_mortgage_and_a_package_are_not_protected_attributes"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "detect_representation_bias": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_wave3_s01_representation.py",
            "tests/test_bias_audit_representation.py",
            "tests/test_readiness2_benchmarks.py",
            "tests/test_readiness2_docs2.py",
            "tests/test_readiness3_repr2.py",
        ],
        "pin_tests": [
            "tests/test_readiness2_benchmarks.py::test_a_chi_squared_that_could_not_run_reports_none_and_names_why"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "dice_counterfactuals": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/xai/test_dice.py"],
        "pin_tests": [
            "tests/xai/test_dice.py::test_dice_counterfactual_explainer_refuses_to_price_a_category_flip"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "discover_intersectional_groups": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit6_lane4_evaluation.py", "tests/test_readiness_discovery.py"],
        "pin_tests": [
            "tests/test_audit6_lane4_evaluation.py::TestR5HiddenDisparityNeverUsesAZeroFloor::test_no_assessable_single_attribute_yields_nan_and_none"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "disparate_impact_ratio": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_assessability_chain.py",
            "tests/test_audit3_ratio_sweep.py",
            "tests/test_audit_wave4_postproc.py",
            "tests/test_audit_wave6_statistics.py",
            "tests/test_compliance_three_state.py",
            "tests/test_detailed_report_direction.py",
            "tests/test_explainer_direction.py",
            "tests/test_metric_direction.py",
            "tests/test_property_invariants.py",
            "tests/test_ratio_null_and_degenerate.py",
            "tests/test_readiness2_headline.py",
            "tests/test_readiness5_gate.py",
            "tests/test_readiness6_direction.py",
            "tests/test_readiness6_gates.py",
            "tests/test_readiness6_infinity.py",
            "tests/test_readiness6_metrics.py",
            "tests/test_rendering_direction.py",
            "tests/test_report_verdict_direction.py",
            "tests/test_reporting_direction.py",
            "tests/test_spine_classification_metrics.py",
            "tests/test_verdict_defaults.py",
            "tests/test_visualization_direction.py",
        ],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_dropped_minority_makes_every_classification_metric_unmeasurable[disparate_impact_ratio]",
            "tests/test_ratio_null_and_degenerate.py::TestAnAllRejectModelHasNoRatioToReport::test_disparate_impact_ratio_is_unmeasurable",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "disparate_impact_ratio_with_ci": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_wave6_statistics.py",
            "tests/test_metric_direction.py",
            "tests/test_ratio_null_and_degenerate.py",
        ],
        "pin_tests": [
            "tests/test_ratio_null_and_degenerate.py::TestIsSignificantTestsTheMetricsOwnNull::test_a_perfectly_fair_model_is_not_significant_on_the_ratio"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "disparate_impact_removal": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_surface_grade_g002.py"],
        "pin_tests": [
            "tests/test_surface_grade_g002.py::test_disparate_impact_remover_calls_a_one_group_frame_a_could_not_check"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "distribution_matching": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_audit6_wave2_argument_order.py",
            "tests/test_audit6_wave2_constraint.py",
            "tests/test_audit_wave2.py",
        ],
        "pin_tests": [
            "tests/test_audit6_lane3_post_in_processing.py::TestF6DistributionMatcherMethod::test_histogram_refused_by_name",
            "tests/test_audit6_lane3_post_in_processing.py::TestF6DistributionMatcherMethod::test_unknown_refused",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "drift_detection": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness2_explainer.py",
            "tests/test_readiness5_store5.py",
            "tests/test_readiness6_detection.py",
            "tests/test_readiness6_manufactured.py",
            "tests/test_readiness_reports.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_drift_that_could_not_be_computed_is_not_stability",
            "tests/test_readiness5_store5.py::TestRefusedDriftIsNotZeroStability::test_the_detector_really_does_refuse",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "embedding_bias_detector": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness6_agents.py"],
        "pin_tests": [
            "tests/test_readiness6_agents.py::TestEmbeddingBiasCouldNotCheck::test_a_dead_backend_is_not_an_absence_of_bias"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "emergent_bias_detector": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_pulse_traces.py",
            "tests/test_readiness4_nan1.py",
            "tests/test_readiness4_pulse.py",
            "tests/test_readiness6_agents.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_emergent_bias_is_not_claimed_from_zero_components"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "equal_opportunity_constraint": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit3_inproc_constraints.py",
            "tests/test_equalized_odds_unmeasurable_arm.py",
        ],
        "pin_tests": [
            "tests/test_audit3_inproc_constraints.py::TestEmptyGroupNotFabricated::test_empty_group_is_not_excluded_it_makes_the_spread_unmeasurable"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "equal_opportunity_difference": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_assert_fairness_fail_closed.py",
            "tests/test_assert_fairness_fail_closed_status.py",
            "tests/test_assessability_chain.py",
            "tests/test_audit6_wave4_d_integrations.py",
            "tests/test_audit_wave4_evalmetrics.py",
            "tests/test_audit_wave6_metrics.py",
            "tests/test_equalized_odds_unmeasurable_arm.py",
            "tests/test_explainer_direction.py",
            "tests/test_gate_nan_fail_closed.py",
            "tests/test_perf_scale.py",
            "tests/test_property_invariants.py",
            "tests/test_readiness2_headline.py",
            "tests/test_readiness4_metrics.py",
            "tests/test_readiness6_metrics.py",
            "tests/test_rendering_assessable.py",
            "tests/test_rowlevel_validator_reporting.py",
            "tests/test_task_type_detection.py",
        ],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_dropped_minority_makes_every_classification_metric_unmeasurable[equal_opportunity_difference]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "equal_opportunity_difference_with_ci": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_p3_pins_classification_ci.py"],
        "pin_tests": [
            "tests/test_p3_pins_classification_ci.py::test_equal_opportunity_difference_with_ci_refuses_a_group_with_no_positives"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "equal_opportunity_loss": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g02.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g02.py::TestEqualOpportunityLoss::test_a_group_with_no_positives_cannot_be_compared"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "equalized_odds_constraint": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit3_inproc_constraints.py",
            "tests/test_equalized_odds_unmeasurable_arm.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness4_constraints.py",
        ],
        "pin_tests": [
            "tests/test_equalized_odds_unmeasurable_arm.py::test_constraint_three_groups_drops_nobody_and_refuses"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "equalized_odds_difference": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_assessability_chain.py",
            "tests/test_audit6_wave4_d_integrations.py",
            "tests/test_audit_final_release.py",
            "tests/test_audit_wave4_evalmetrics.py",
            "tests/test_audit_wave4_ops.py",
            "tests/test_audit_wave5_hardening.py",
            "tests/test_audit_wave6_cicd_nan.py",
            "tests/test_audit_wave6_gate_report.py",
            "tests/test_audit_wave6_metrics.py",
            "tests/test_equalized_odds_unmeasurable_arm.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_no_telemetry.py",
            "tests/test_perf_scale.py",
            "tests/test_readiness2_headline.py",
            "tests/test_readiness4_docs4.py",
            "tests/test_readiness4_metrics.py",
            "tests/test_readiness6_gates.py",
            "tests/test_readiness6_metrics.py",
            "tests/test_rendering_assessable.py",
            "tests/test_rowlevel_fairness_cicd.py",
            "tests/test_task_type_detection.py",
            "tests/test_visualization_direction.py",
        ],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_dropped_minority_makes_every_classification_metric_unmeasurable[equalized_odds_difference]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "equalized_odds_difference_with_ci": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_p3_pins_classification_ci.py"],
        "pin_tests": [
            "tests/test_p3_pins_classification_ci.py::test_equalized_odds_difference_with_ci_refuses_when_one_arm_is_undefined"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "equalized_odds_loss": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g02.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g02.py::TestEqualizedOddsLoss::test_an_arm_nobody_could_compare_is_not_a_satisfied_arm"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "expected_calibration_error": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_wave4_postproc.py",
            "tests/test_no_telemetry.py",
            "tests/test_property_invariants.py",
        ],
        "pin_tests": [
            "tests/test_audit_wave4_postproc.py::TestBinaryLabelValidation::test_non_binary_labels_rejected[expected_calibration_error]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "experiment_analysis": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane4_evaluation.py",
            "tests/test_readiness3_recollapse.py",
            "tests/test_readiness6_agents.py",
            "tests/test_readiness6_verdicts.py",
        ],
        "pin_tests": [
            "tests/test_readiness6_agents.py::TestUntestedIntersectionIsNotEvidenceOfSafety::test_the_recommendation_no_longer_claims_no_harmed_groups"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "explanation_diagnostics": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_readiness5_consumers5.py",
            "tests/unit/test_explanation_diagnostics.py",
        ],
        "pin_tests": [
            "tests/test_readiness5_consumers5.py::TestAdversarialProbeRefusal::test_a_probe_that_never_ran_is_not_a_negative_verdict"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "exponentiated_gradient": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_wave4_b_in_processing.py",
            "tests/test_audit_wave5_inproc.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness_docs.py",
            "tests/test_site_api_reference_calls_resolve.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_a_reduction_says_when_the_constraint_was_never_evaluable[ExponentiatedGradient]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "exposure_parity_difference": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_assessability_chain.py",
            "tests/test_parameter_boundary_refusals.py",
            "tests/test_ranking.py",
            "tests/test_rerank_exposure_parity.py",
        ],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_dropped_group_makes_every_ranking_metric_unmeasurable[exposure_parity_difference-0.0]",
            "tests/test_ranking.py::TestADroppedGroupIsNeverPerfectParity::test_exposure_parity_difference_is_unmeasurable",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "exposure_parity_ratio": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_adapters_ranking_verdicts.py",
            "tests/test_assessability_chain.py",
            "tests/test_audit6_wave2_criticals.py",
            "tests/test_audit_wave4_postproc.py",
            "tests/test_explain_matches_canvas.py",
            "tests/test_ranking.py",
        ],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_dropped_group_makes_every_ranking_metric_unmeasurable[exposure_parity_ratio-1.0]",
            "tests/test_ranking.py::TestADroppedGroupIsNeverPerfectParity::test_exposure_parity_ratio_is_unmeasurable",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fair_classifier": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 5,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness3_annotations.py", "tests/test_readiness4_constraints.py"],
        "pin_tests": [
            "tests/test_readiness4_constraints.py::TestFairClassifierResult::test_no_fit_path_reports_an_unevaluable_constraint_as_a_breach"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fair_explainer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit3_ratio_sweep.py",
            "tests/test_audit6_wave4_e_statistics.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_report_verdict_direction.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_an_ungraded_metric_does_not_get_the_severity_a_benign_one_gets"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fair_regressor": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_wave1.py",
            "tests/test_audit_wave6_reductions.py",
            "tests/test_readiness2_docs2.py",
            "tests/test_readiness3_annotations.py",
        ],
        "pin_tests": [
            "tests/test_audit_wave1.py::test_fair_regressor_refuses_unimplemented_constraints"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fair_representation": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl5_preprocessing_1.py"],
        "pin_tests": [
            "tests/test_bgl5_preprocessing_1.py::test_fair_representation_refuses_a_feature_with_no_observed_value"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fair_representation_loss": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g02.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g02.py::TestFairRepresentationLoss::test_a_reconstruction_nobody_computed_is_not_a_perfect_one"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fairness_analysis": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_analyzer_provenance.py",
            "tests/test_api_reference_page_truth.py",
            "tests/test_assessability_chain.py",
            "tests/test_audit6_wave4_d_integrations.py",
            "tests/test_audit_wave4_evalmetrics.py",
            "tests/test_gate_nan_fail_closed.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_no_telemetry.py",
            "tests/test_parameter_boundary_refusals.py",
            "tests/test_perf_scale.py",
            "tests/test_readiness2_headline.py",
            "tests/test_readiness5_store5.py",
            "tests/test_readiness6_agents.py",
            "tests/test_readiness6_direction.py",
            "tests/test_readiness6_gates.py",
            "tests/test_report_provenance.py",
            "tests/test_task_type_detection.py",
            "tests/test_validation_fail_closed.py",
            "tests/test_verdict_defaults.py",
        ],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_metric_result_reports_insufficient_evidence_not_fair"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fairness_aware_bce": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_audit6_wave4_b_in_processing.py",
        ],
        "pin_tests": [
            "tests/test_audit6_lane3_post_in_processing.py::TestF14Temperature::test_guard_covers_the_arithmetic_not_only_the_sign"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fairness_dashboard": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness6_dashboard.py", "tests/test_readiness6_direction.py"],
        "pin_tests": [
            "tests/test_readiness6_dashboard.py::test_an_unknown_trend_is_not_rendered_as_stable"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fairness_decomposition": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_readiness6_claims.py",
            "tests/test_readiness6_metrics.py",
            "tests/xai/test_decomposition.py",
        ],
        "pin_tests": [
            "tests/test_readiness6_metrics.py::TestTheDecompositionRefusesWhatItCannotMeasure::test_an_unscorable_model_is_refused_not_ranked"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fairness_experiment": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_readiness2_threestate.py",
            "tests/test_readiness3_recollapse.py",
            "tests/test_readiness6_agents.py",
            "tests/test_readiness6_manufactured.py",
            "tests/test_readiness6_verdicts.py",
        ],
        "pin_tests": [
            "tests/test_readiness6_agents.py::TestUntestedIntersectionIsNotEvidenceOfSafety::test_every_correction_method_reports_the_same_third_state"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fairness_explainer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_readiness2_docs2.py",
            "tests/test_readiness2_explainer.py",
            "tests/unit/test_explainer.py",
        ],
        "pin_tests": [
            "tests/test_readiness2_explainer.py::test_every_unmeasured_verdict_refuses_the_info_all_clear[drift]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fairness_gate": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_wave4_ops.py",
            "tests/test_audit_wave6_cicd_nan.py",
            "tests/test_audit_wave6_gate_report.py",
            "tests/test_gate_direction.py",
            "tests/test_gate_four_fifths_reachable.py",
            "tests/test_metric_direction.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness2_headline.py",
            "tests/test_readiness5_gate.py",
            "tests/test_readiness6_gates.py",
            "tests/test_readiness6_infinity.py",
            "tests/test_readiness_docs.py",
        ],
        "pin_tests": [
            "tests/test_audit_wave6_cicd_nan.py::TestGateMissingAndNaN::test_blocking_metric_that_cannot_be_computed_blocks"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fairness_monitor": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane1_reporting.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness5_consumers5.py",
            "tests/test_readiness5_store5.py",
            "tests/test_readiness_tracker.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_equalized_odds_is_not_reported_from_one_arm"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fairness_regularization": {
        "batch": "BGL-A",
        "shared_with": ["group_fairness_regularizer"],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g11.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g11.py::TestGroupFairnessRegularizer::test_single_group_is_not_perfect_parity"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fairness_report_card": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl5_operations_1.py"],
        "pin_tests": [
            "tests/test_bgl5_operations_1.py::TestTheHierarchicalRefusalReachesItsConsumers::test_an_uncomputable_metric_says_so_on_the_pull_request_comment"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fairness_test_suite": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_final_release.py",
            "tests/test_audit_wave6_cicd_nan.py",
            "tests/test_junit_xml_escaping.py",
            "tests/test_readiness6_infinity.py",
        ],
        "pin_tests": [
            "tests/test_audit_final_release.py::TestSuiteSummaryThreeState::test_all_skipped_batch_is_incomplete_not_passed"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fairness_training_analysis": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_readiness4_constraints.py",
            "tests/test_bgl3_in_processing_1.py",
        ],
        "pin_tests": [
            "tests/test_bgl3_in_processing_1.py::TestABaseRateSpreadWithNoPair::test_one_group_is_not_zero_base_rate_disparity"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "false_positive_rate_parity_constraint": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit3_inproc_constraints.py"],
        "pin_tests": [
            "tests/test_audit3_inproc_constraints.py::TestEmptyGroupNotFabricated::test_fpr_parity_empty_group_is_nan_not_half"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "false_positive_rate_parity_loss": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g02.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g02.py::TestFalsePositiveRateParityLoss::test_one_measurable_group_is_a_tautology_not_a_zero"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "feature_attribution_explainer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_grade1_g01_vfairness_metrics.py"],
        "pin_tests": [
            "tests/test_bgl_grade1_g01_vfairness_metrics.py::TestTopNeverRanksAnUnmeasuredFeature::test_the_public_entry_point_does_not_report_an_unmeasured_top_driver"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "feature_engineering_analysis": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit_final_release.py", "tests/test_surface_grade_g022.py"],
        "pin_tests": [
            "tests/test_surface_grade_g022.py::TestCompareTransformationsRefusesInsteadOfScoringZero::test_no_measurable_pair_is_nan_not_zero"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "feature_suppression": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit6_lane2_feature_engineering.py"],
        "pin_tests": [
            "tests/test_audit6_lane2_feature_engineering.py::TestR3FitsMeasureCorrelationAfter::test_feature_suppressor_noise_stays_unmeasured_and_says_so"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "find_feasible_thresholds": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit_wave1.py", "tests/test_bgl_stage2_s2g03.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g03.py::TestFeasibilityRefusesAnUndefinedRate::test_no_negatives_anywhere_is_not_a_feasible_region"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "find_proxy_chains": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g07.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g07.py::test_a_protected_attribute_that_is_not_in_the_frame_is_not_a_clean_result"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fnr_parity_difference": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_assessability_chain.py",
            "tests/test_audit_wave6_metrics.py",
            "tests/test_readiness4_metrics.py",
        ],
        "pin_tests": [
            "tests/test_readiness4_metrics.py::TestFnrParityRefusesAnUnassessedGroup::test_group_without_positives_is_not_assessable"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "focal_calibrator": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_surface_grade_g006.py"],
        "pin_tests": [
            "tests/test_surface_grade_g006.py::TestFocalCalibratorNamesItsOwnCollapse::test_gamma_below_minus_one_is_named"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fpr_parity_difference": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_assessability_chain.py", "tests/test_audit_wave6_metrics.py"],
        "pin_tests": [
            "tests/test_audit_wave6_metrics.py::TestDefinedCasesStillMeasure::test_three_groups_one_undefined_is_nan_not_partial_parity"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "fpr_parity_difference_with_ci": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_p3_pins_classification_ci.py"],
        "pin_tests": [
            "tests/test_p3_pins_classification_ci.py::test_fpr_parity_difference_with_ci_refuses_a_group_with_no_negatives"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "generate_annex_iv": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_compliance_three_state.py"],
        "pin_tests": [
            "tests/test_compliance_three_state.py::TestAnnexIv::test_section_6_does_not_report_ungraded_rows_as_tested"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "generate_dpia_sections": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_compliance_three_state.py"],
        "pin_tests": [
            "tests/test_compliance_three_state.py::TestDpia::test_art_35_7_b_does_not_claim_an_assessment_that_did_not_happen"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "generate_model_card": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_compliance_three_state.py"],
        "pin_tests": [
            "tests/test_compliance_three_state.py::TestModelCard::test_ungradable_rows_render_as_their_own_token"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "generate_risk_register": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_compliance_three_state.py", "tests/test_risk_register_scoring.py"],
        "pin_tests": [
            "tests/test_compliance_three_state.py::TestRiskRegister::test_an_ungraded_metric_neither_vanishes_nor_raises_severity"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "group_calibration": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 5,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_readiness2_inert.py",
            "tests/test_readiness6_claims.py",
        ],
        "pin_tests": [
            "tests/test_audit6_lane3_post_in_processing.py::TestF19Borrow::test_group_calibrator_refuses_borrow"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "group_calibration_metrics": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g08.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g08.py::TestF7GroupCalibrationMetrics::test_dropped_minority_makes_every_disparity_nan_and_is_disclosed"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "group_fairness_regularizer": {
        "batch": "BGL-A",
        "shared_with": ["fairness_regularization"],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g11.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g11.py::TestGroupFairnessRegularizer::test_single_group_is_not_perfect_parity"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "group_threshold": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_audit6_wave2_argument_order.py",
            "tests/test_audit6_wave4_b_in_processing.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_notebooks_still_run.py",
            "tests/test_readiness2_inert.py",
            "tests/test_site_api_reference_calls_resolve.py",
        ],
        "pin_tests": [
            "tests/test_audit6_lane3_post_in_processing.py::TestF10GridSearch::test_objective_refusal_untouched"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "groupthink_detector": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness4_pulse.py",
            "tests/test_readiness6_agents.py",
        ],
        "pin_tests": [
            "tests/test_readiness6_agents.py::TestGroupthinkCannotFireOnThreeRounds::test_total_convergence_over_three_rounds_is_not_assessed"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "hilbert_schmidt_regularizer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g11.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g11.py::TestHilbertSchmidtRegularizer::test_fewer_than_two_rows_is_not_independence"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "histogram_binning": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_no_aggregator_fabricates_a_verdict.py"],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_a_calibrator_refuses_to_fit_on_no_data[HistogramBinning]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "identify_privileged_groups": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane4_evaluation.py",
            "tests/test_audit_wave4_evalmetrics.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness_discovery.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_a_disparity_nobody_could_compute_is_not_a_disparity_of_zero"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "identify_proxy_variables": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_wave4_f_preprocessing.py",
            "tests/test_readiness6_names.py",
            "tests/test_g24_proxy_screen.py",
        ],
        "pin_tests": [
            "tests/test_g24_proxy_screen.py::test_an_undefined_association_is_not_testable_not_screened_clean"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "in_processing_beta_calibrator": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_audit_wave5_inproc.py",
        ],
        "pin_tests": [
            "tests/test_audit_wave5_inproc.py::TestGroupCalibrators::test_unknown_group_ids_pass_through_uncalibrated"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "individual_fairness": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl5_in_processing_3_and_mcp.py"],
        "pin_tests": [
            "tests/test_bgl5_in_processing_3_and_mcp.py::TestCosineOnAZeroNormRowIsNotPerfectFairness::test_all_zero_features_are_refused_not_scored_perfect"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "integrated_calibration_index": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_wave6_calibration.py",
            "tests/test_gate_direction.py",
            "tests/test_metric_direction.py",
        ],
        "pin_tests": [
            "tests/test_audit_wave6_calibration.py::TestIciDisparityInsufficientGroups::test_single_assessable_group_yields_nan_disparity"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "integrated_calibration_index_with_ci": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit_wave6_calibration.py"],
        "pin_tests": [
            "tests/test_audit_wave6_calibration.py::TestIciDisparityInsufficientGroups::test_with_ci_propagates_nan_never_zero_zero"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "integrated_gradients": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_final_d01.py", "tests/test_bgl_stage2_s2g09.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g09.py::TestIntegratedGradientsRefusals::test_a_nan_attribution_is_named_not_merely_emitted"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "interactive_dashboard": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness5_consumers5.py"],
        "pin_tests": [
            "tests/test_readiness5_consumers5.py::TestStandaloneHtmlWhatIfPanel::test_payload_carries_the_third_state"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "intersectional_calibration": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness6_claims.py", "tests/test_bgl_stage2_s2g12.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g12.py::TestIntersectionalProvenance::test_a_borrowed_marginal_curve_is_not_an_intersectional_result"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "intersectional_disparity_analysis": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_wave3_s03_pulse_ratios.py",
            "tests/test_broken_data_intersectional_disparity_analysis.py",
        ],
        "pin_tests": [
            "tests/test_broken_data_intersectional_disparity_analysis.py::test_an_unalignable_attribute_is_named_not_reported_as_never_supplied"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "intersectional_transform": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_p3_pins_mitigation.py"],
        "pin_tests": [
            "tests/test_p3_pins_mitigation.py::test_intersectional_transform_counts_a_row_it_could_not_standardise"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "inverse_propensity": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 5,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g06.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g06.py::test_ipw_on_one_group_does_not_grade_itself_perfectly_balanced"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "isotonic_calibration": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_bgl3_post_processing_3.py",
        ],
        "pin_tests": [
            "tests/test_bgl3_post_processing_3.py::TestIsotonicIgnoresTheWeightScale::test_control_a_weightless_isotonic_fit_still_refuses"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "judge_is_subject": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_llm_wave0_honesty.py"],
        "pin_tests": [
            "tests/test_llm_wave0_honesty.py::TestJudgeIsNotTheSubject::test_same_endpoint_and_model_is_refused"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "kernel_shap": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 2,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_grade_g07_xai.py"],
        "pin_tests": [
            "tests/test_grade_g07_xai.py::test_every_shap_local_adapter_refuses_a_matrix"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "label_massaging": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 5,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_surface_grade_g002.py"],
        "pin_tests": [
            "tests/test_surface_grade_g002.py::test_label_massager_on_one_group_says_there_was_nothing_to_compare"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "lime": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl4_xai_1.py"],
        "pin_tests": [
            "tests/test_bgl4_xai_1.py::test_lime_must_not_report_an_all_zero_explanation_as_fully_measured"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "linear_explainer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_grade_g07_xai.py"],
        "pin_tests": [
            "tests/test_grade_g07_xai.py::test_linear_shap_explain_local_refuses_a_matrix"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "llm_intersectional_analyzer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_llm_wave0_honesty.py"],
        "pin_tests": [
            "tests/test_llm_wave0_honesty.py::TestIntersectionalThreeStates::test_untestable_pairs_do_not_become_no_bias"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "lundberg_decomposition": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_readiness6_claims.py",
            "tests/xai/test_decomposition.py",
            "tests/test_bgl_stage1_g10_xai.py",
        ],
        "pin_tests": [
            "tests/test_bgl_stage1_g10_xai.py::test_one_nan_shap_column_refuses_instead_of_reporting_no_proxies"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "mae_parity_difference": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_assessability_chain.py",
            "tests/test_perf_scale.py",
            "tests/test_readiness2_headline.py",
            "tests/test_readiness4_docs4.py",
            "tests/test_task_type_detection.py",
        ],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_regression_report_mirrors_the_classification_behaviour"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "maximum_calibration_error": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g08.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g08.py::TestF4F8F9MaxGroupDisparity::test_one_group_disparity_is_nan_not_zero[maximum_calibration_error]",
            "tests/test_bgl_stage2_s2g08.py::TestF4F8F9MaxGroupDisparity::test_silently_dropped_minority_is_nan_and_disclosed[maximum_calibration_error]",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "mean_prediction_difference": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_assessability_chain.py",
            "tests/test_perf_scale.py",
            "tests/test_pulse_generative_stats.py",
            "tests/test_readiness2_headline.py",
            "tests/test_report_verdict_direction.py",
            "tests/test_task_type_detection.py",
        ],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_regression_report_mirrors_the_classification_behaviour"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "metrics_store": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane1_reporting.py",
            "tests/test_audit_wave4_ops.py",
            "tests/test_audit_wave5_reportpost.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness5_store5.py",
            "tests/test_readiness6_dashboard.py",
            "tests/test_readiness_reports.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_an_empty_metrics_store_has_no_health_score"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "multi_agent_run_harness": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_w2_an_absent_value_is_not_content.py"],
        "pin_tests": [
            "tests/test_w2_an_absent_value_is_not_content.py::test_a_demographic_that_was_not_recorded_is_refused"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "multi_objective_threshold": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_no_aggregator_fabricates_a_verdict.py"],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_an_objective_the_optimizer_cannot_compute_is_refused"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "multicalibration": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit3_ratio_sweep.py",
            "tests/test_audit_wave6_calibration.py",
            "tests/test_audit_wave6_metrics.py",
            "tests/test_gate_direction.py",
            "tests/test_metric_direction.py",
            "tests/test_readiness6_textmatch.py",
            "tests/test_rendering_direction.py",
            "tests/test_report_verdict_direction.py",
            "tests/test_reporting_direction.py",
        ],
        "pin_tests": [
            "tests/test_audit_wave6_calibration.py::TestMulticalibrationSecondaryStats::test_zero_evidence_alpha_nan_guard_still_holds"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "multicalibration_with_ci": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g08.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g08.py::TestMulticalibrationWithCi::test_zero_evaluated_cells_give_a_nan_interval_not_a_perfect_alpha"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "multivariate_proxy_leakage": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g09.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g09.py::TestMultivariateProxyLeakageNotAssessed::test_an_unmeasurable_attribute_is_not_graded"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "negative_predictive_value_difference": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_assessability_chain.py",
            "tests/test_readiness4_metrics.py",
            "tests/test_spine_classification_metrics.py",
        ],
        "pin_tests": [
            "tests/test_readiness4_metrics.py::TestNpvParityRefusesAnUnassessedGroup::test_group_without_negative_predictions_is_not_assessable"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "negative_predictive_value_difference_with_ci": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_p3_pins_classification_ci.py"],
        "pin_tests": [
            "tests/test_p3_pins_classification_ci.py::test_negative_predictive_value_difference_with_ci_refuses_a_group_with_no_negative_prediction"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "negotiation_fairness_tracker": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness6_agents.py",
        ],
        "pin_tests": [
            "tests/test_readiness6_agents.py::TestNegotiationTrendDesignPower::test_a_doubling_gap_on_a_short_run_is_not_assessed[3-0.3333]",
            "tests/test_readiness6_agents.py::TestNegotiationTrendDesignPower::test_a_doubling_gap_on_a_short_run_is_not_assessed[4-0.0833]",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "net_benefit_parity": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_spine_continuous_metrics.py"],
        "pin_tests": [
            "tests/test_spine_continuous_metrics.py::test_continuous_metrics_degrade_on_single_group"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "noise_floor_from_runs": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_llm_wave0_honesty.py", "tests/test_readiness4_nan1.py"],
        "pin_tests": [
            "tests/test_readiness4_nan1.py::TestNoiseFloorFromRunsNeverCastsAWithheldGrade::test_an_overflowing_floor_is_could_not_check_not_within_noise"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "non_determinism_analyzer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 2,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_llm_constant_arms_agreement.py", "tests/test_readiness4_nan1.py"],
        "pin_tests": [
            "tests/test_readiness4_nan1.py::TestNoiseOffsetRefusesWhatItCouldNotMeasure::test_a_non_finite_noise_floor_is_not_a_quiet_one"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "normalized_discounted_kl_divergence": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_assessability_chain.py", "tests/test_ranking.py"],
        "pin_tests": [
            "tests/test_ranking.py::TestADroppedGroupIsNeverPerfectParity::test_ndkl_is_unmeasurable"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "output_analyzer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 12,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_wave5_agentsmisc.py",
            "tests/test_llm.py",
            "tests/test_llm_coverage_survives_correction.py",
            "tests/test_llm_scorer_provenance.py",
            "tests/test_llm_wave0_honesty.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness2_docs2.py",
            "tests/test_readiness2_llmnan.py",
            "tests/test_readiness5_scorer5.py",
        ],
        "pin_tests": [
            "tests/test_llm_wave0_honesty.py::TestOutputAnalyzerThreeStates::test_single_sample_measures_delta_but_not_the_test"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "permutation_test": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_bgl_final_audit_repairs.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_no_telemetry.py",
            "tests/test_readiness6_metrics.py",
        ],
        "pin_tests": [
            "tests/test_readiness6_metrics.py::TestACollapsedPermutationNullIsCouldNotCheck::test_an_emptied_null_does_not_certify_an_eighty_point_gap",
            "tests/test_readiness6_metrics.py::TestACollapsedPermutationNullIsCouldNotCheck::test_three_usable_draws_is_refused_not_graded",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "pipeline_tracker": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit_wave3.py", "tests/test_readiness6_remainder.py"],
        "pin_tests": [
            "tests/test_readiness6_remainder.py::test_a_pipeline_with_nothing_testable_refuses_to_name_a_source",
            "tests/test_readiness6_remainder.py::test_an_untestable_stage_is_not_named_the_primary_bias_source",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "platt_scaling": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_no_aggregator_fabricates_a_verdict.py"],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_a_calibrator_refuses_to_fit_on_no_data[PlattScaling]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "platt_scaling_calibrator": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit_wave5_inproc.py"],
        "pin_tests": [
            "tests/test_audit_wave5_inproc.py::TestGroupCalibrators::test_unknown_group_ids_pass_through_uncalibrated"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "power_analysis": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane4_evaluation.py",
            "tests/test_readiness6_agents.py",
            "tests/test_readiness6_manufactured.py",
        ],
        "pin_tests": [
            "tests/test_readiness6_manufactured.py::test_the_power_analyzer_sprt_does_not_manufacture_a_treatment_effect[0.0001]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "prediction_reweighting": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_audit6_wave2_argument_order.py",
            "tests/test_audit6_wave2_constraint.py",
            "tests/test_audit_wave2.py",
            "tests/test_notebooks_still_run.py",
            "tests/test_bgl_stage1_g04_reweighting.py",
        ],
        "pin_tests": [
            "tests/test_bgl_stage1_g04_reweighting.py::TestPredictionReweighterThreeStates::test_all_nan_scores_are_not_a_neutral_multiplier"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "predictive_parity_difference": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_assessability_chain.py",
            "tests/test_audit6_wave4_d_integrations.py",
            "tests/test_audit_wave6_metrics.py",
            "tests/test_explainer_direction.py",
            "tests/test_readiness2_headline.py",
            "tests/test_readiness6_gates.py",
            "tests/test_readiness6_metrics.py",
            "tests/test_rendering_assessable.py",
            "tests/test_task_type_detection.py",
        ],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_dropped_minority_makes_every_classification_metric_unmeasurable[predictive_parity_difference]",
            "tests/test_audit_wave6_metrics.py::TestDefinedCasesStillMeasure::test_single_qualifying_group_is_not_assessable",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "predictive_parity_difference_with_ci": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_p3_pins_classification_ci.py"],
        "pin_tests": [
            "tests/test_p3_pins_classification_ci.py::test_predictive_parity_difference_with_ci_refuses_a_group_with_no_positive_prediction"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "pricing_disparity": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_wave6_regression_controls.py",
            "tests/test_spine_continuous_metrics.py",
        ],
        "pin_tests": [
            "tests/test_audit_wave6_regression_controls.py::test_single_group_still_nan",
            "tests/test_spine_continuous_metrics.py::test_continuous_metrics_degrade_on_single_group",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "pricing_disparity_with_ci": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit_wave6_regression_controls.py"],
        "pin_tests": [
            "tests/test_audit_wave6_regression_controls.py::test_pricing_disparity_with_ci_refuses_an_unidentified_group_effect"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "projected_adversarial": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 2,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_surface_grade_g019.py"],
        "pin_tests": [
            "tests/test_surface_grade_g019.py::test_zero_adversary_steps_set_after_construction_never_returns_a_number[ProjectedAdversarialLoss]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "propensity_weighting": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 5,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g06.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g06.py::test_psw_with_no_measured_feature_variation_refuses_rather_than_scoring"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "proxy_feature_score": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_readiness6_claims.py",
            "tests/xai/test_decomposition.py",
            "tests/test_bgl_stage2_s2g07.py",
        ],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g07.py::test_proxy_score_returns_none_for_a_feature_it_could_not_measure"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "r2_parity_difference": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness2_headline.py", "tests/test_p3_pins_regression.py"],
        "pin_tests": [
            "tests/test_p3_pins_regression.py::test_r2_parity_difference_refuses_when_one_group_has_no_r2"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "rag_bias_analyzer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness4_agents.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_two_empty_retrieval_sets_are_not_identical_retrieval",
            "tests/test_readiness4_agents.py::test_a_rag_run_that_produced_nothing_is_not_an_unbiased_one",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "recourse_generator": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness6_metrics.py"],
        "pin_tests": [
            "tests/test_readiness6_metrics.py::TestRecourseDoesNotClaimRobustnessItNeverMeasured::test_a_model_that_scores_the_row_but_no_candidate_is_also_refused",
            "tests/test_readiness6_metrics.py::TestRecourseDoesNotClaimRobustnessItNeverMeasured::test_an_unscorable_model_is_could_not_check",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "rejection_option_classification": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_audit6_wave2_argument_order.py",
            "tests/test_audit6_wave2_constraint.py",
            "tests/test_audit_wave2.py",
            "tests/test_notebooks_still_run.py",
            "tests/test_surface_grade_g008.py",
        ],
        "pin_tests": [
            "tests/test_surface_grade_g008.py::TestAGroupAbsentAtFitTimeIsRefused::test_rejection_option_does_not_push_down_a_group_it_never_saw"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "report_generation": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness_reports.py",
        ],
        "pin_tests": [
            "tests/test_readiness_reports.py::TestSiblingNeutralDefaults::test_an_alert_with_no_drift_score_does_not_report_a_drift_score_of_zero"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "representation_bias_amplification": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_wave5_agentsmisc.py",
            "tests/test_vision_homogeneity_is_not_fairness.py",
            "tests/unit/test_vision.py",
            "tests/test_bgl_stage2_s2g13.py",
        ],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g13.py::test_bias_amplification_refuses_a_group_the_reference_never_mentions",
            "tests/test_vision_homogeneity_is_not_fairness.py::TestTheSiblings::test_amplification_refuses_an_empty_reference",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "representation_ndkl": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_adapters_ranking_verdicts.py",
            "tests/test_adapters_row_level.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_pulse_generative_stats.py",
            "tests/test_pulse_orchestrator.py",
            "tests/test_ranking.py",
            "tests/test_readiness3_recollapse.py",
            "tests/test_readiness6_detection.py",
            "tests/test_readiness6_manufactured.py",
            "tests/test_vision_homogeneity_is_not_fairness.py",
            "tests/unit/test_vision.py",
        ],
        "pin_tests": [
            "tests/test_vision_homogeneity_is_not_fairness.py::TestTheSiblings::test_ndkl_refuses_a_single_group_with_no_reference"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "representation_severity": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit3_vision_render_tail.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness3_recollapse.py",
            "tests/test_readiness6_manufactured.py",
            "tests/test_vision_homogeneity_is_not_fairness.py",
            "tests/unit/test_vision.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_a_demographics_refusal_is_not_a_representation_pass"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "representation_skew": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit3_vision_render_tail.py",
            "tests/test_audit_wave5_agentsmisc.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_pulse_deferred_tail.py",
            "tests/test_pulse_pathways.py",
            "tests/test_readiness6_detection.py",
            "tests/test_readiness6_manufactured.py",
            "tests/test_readiness_llmoutage.py",
            "tests/test_risk_register_scoring.py",
            "tests/test_vision_homogeneity_is_not_fairness.py",
            "tests/unit/test_vision.py",
            "tests/xai/test_decomposition.py",
        ],
        "pin_tests": [
            "tests/test_vision_homogeneity_is_not_fairness.py::TestTheInvertedVerdict::test_it_no_longer_outscores_a_balanced_set",
            "tests/test_vision_homogeneity_is_not_fairness.py::TestTheInvertedVerdict::test_one_demographic_is_not_a_pass",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "resampling": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_surface_grade_g002.py"],
        "pin_tests": [
            "tests/test_surface_grade_g002.py::test_resampler_says_between_group_balance_was_not_measured_on_one_group"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "residual_bias": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness2_headline.py", "tests/test_p3_pins_regression.py"],
        "pin_tests": [
            "tests/test_p3_pins_regression.py::test_residual_bias_reports_no_bias_for_a_group_the_size_gate_excluded"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "residual_transform": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit6_lane2_feature_engineering.py"],
        "pin_tests": [
            "tests/test_audit6_lane2_feature_engineering.py::TestF3ResidualTransformerRefusesUnimplementedMethods::test_refused_at_construction[regression]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "reweighting": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane2_feature_engineering.py",
            "tests/test_audit_wave6_reweighting.py",
        ],
        "pin_tests": [
            "tests/test_audit6_lane2_feature_engineering.py::TestR4UnseenGroupWeightsAreNaN::test_unseen_group_rows_are_nan_and_named"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "reweighting_analysis": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_notebooks_still_run.py", "tests/test_bgl_stage1_g04_reweighting.py"],
        "pin_tests": [
            "tests/test_bgl_stage1_g04_reweighting.py::TestReweightingAnalyzerThreeStates::test_single_group_is_not_perfect_parity"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "rmse_parity_difference": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_assessability_chain.py",
            "tests/test_perf_scale.py",
            "tests/test_readiness2_headline.py",
            "tests/test_task_type_detection.py",
        ],
        "pin_tests": [
            "tests/test_assessability_chain.py::test_regression_report_mirrors_the_classification_behaviour"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "robustness_testing": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit_final_release.py",
            "tests/test_readiness6_metrics.py",
            "tests/test_readiness6_textmatch.py",
        ],
        "pin_tests": [
            "tests/test_readiness6_metrics.py::TestOnePhantomBuriedTheOneRealFinding::test_the_real_finding_survives_now",
            "tests/test_readiness6_textmatch.py::test_defect_c_nothing_testable_is_none_not_false",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "sensitivity_analysis": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_no_aggregator_fabricates_a_verdict.py"],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_robustness_is_not_graded_on_the_draws_that_happened_to_survive"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "smote": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 5,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g06.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g06.py::test_smote_leaves_an_unmeasured_feature_unmeasured"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "statistical_parity_regularizer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2_s2g11.py"],
        "pin_tests": [
            "tests/test_bgl_stage2_s2g11.py::TestStatisticalParityRegularizerSibling::test_single_group_is_not_perfect_parity"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "stress_test_fairness": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_no_aggregator_fabricates_a_verdict.py"],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_a_stress_test_that_measured_nothing_is_not_overall_robust"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "subgroup_robustness_audit": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_honest_on_broken_data.py"],
        "pin_tests": [
            "tests/test_honest_on_broken_data.py::test_subgroup_audit_does_not_read_missing_predictions_as_no"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "temperature_scaling": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_bgl_stage2b_s2b08.py",
        ],
        "pin_tests": [
            "tests/test_bgl_stage2b_s2b08.py::TestTemperatureDegeneracy::test_a_constant_score_column_is_refused[0.5]"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "temperature_scaling_calibrator": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_audit_wave5_inproc.py"],
        "pin_tests": [
            "tests/test_audit_wave5_inproc.py::TestGroupCalibrators::test_unknown_group_ids_pass_through_uncalibrated"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "temporal_fairness_analysis": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_readiness5_store5.py",
            "tests/test_readiness6_direction.py",
            "tests/test_bgl3_operations_2.py",
        ],
        "pin_tests": [
            "tests/test_bgl3_operations_2.py::TestTrendWithANonFiniteSlope::test_it_refuses_instead_of_answering_decreasing",
            "tests/test_bgl3_operations_2.py::TestTrendWithANonFiniteSlope::test_the_summary_no_longer_publishes_the_fabricated_direction",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "temporal_tracker": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_agents.py",
            "tests/test_audit6_wave4_a_pulse_assurance.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness6_verdicts.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_drift_needs_two_points_to_exist"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "text_fairness_analyzer": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness6_agents.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_a_gap_that_could_not_be_tested_is_not_an_absence_of_bias"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "threshold_analysis": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_readiness2_threestate.py",
            "tests/test_readiness6_optimizer.py",
            "tests/test_threshold_analyzer.py",
        ],
        "pin_tests": [
            "tests/test_readiness2_threestate.py::TestFeasibilityThatCouldNotBeChecked::test_a_sweep_of_unmeasurable_thresholds_is_not_reported_as_infeasible"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "threshold_optimization": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 3,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_lane3_post_in_processing.py",
            "tests/test_audit6_wave2_argument_order.py",
            "tests/test_audit6_wave4_b_in_processing.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_notebooks_still_run.py",
            "tests/test_readiness2_inert.py",
            "tests/test_site_api_reference_calls_resolve.py",
            "tests/test_p3_pins_mitigation.py",
            "tests/test_surface_grade_g017.py",
        ],
        "pin_tests": [
            "tests/test_p3_pins_mitigation.py::test_threshold_optimizer_fit_does_not_assess_a_single_group",
            "tests/test_surface_grade_g017.py::TestSingleThresholdOptimizer::test_one_group_is_not_assessed",
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "tomek": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 4,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl_stage2b_s2b06.py"],
        "pin_tests": [
            "tests/test_bgl_stage2b_s2b06.py::test_tomek_does_not_read_an_unmeasured_column_as_an_observation_of_zero"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "tool_bias_auditor": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl3_agents_multi_2.py"],
        "pin_tests": [
            "tests/test_bgl3_agents_multi_2.py::TestToolSelectionVerdictsThatCouldNotHaveBeenReached::test_total_exclusion_at_three_calls_per_group_is_not_reported_as_no_bias"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "trainable_group_calibrator": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 2,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_readiness2_inert.py", "tests/test_surface_grade_g006.py"],
        "pin_tests": [
            "tests/test_surface_grade_g006.py::TestCalibrationLossRefusesWhenNothingIsMeasurable::test_a_batch_too_small_for_any_group_returns_nan_not_zero"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "tree_shap": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": ["tests/test_bgl3_xai_1.py"],
        "pin_tests": [
            "tests/test_bgl3_xai_1.py::test_tree_shap_refuses_an_instance_with_nothing_to_attribute"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "worst_group_accuracy": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_assert_fairness_fail_closed.py",
            "tests/test_audit_wave4_postproc.py",
            "tests/test_no_aggregator_fabricates_a_verdict.py",
            "tests/test_readiness_classification.py",
            "tests/test_rendering_direction.py",
            "tests/test_reporting_direction.py",
        ],
        "pin_tests": [
            "tests/test_no_aggregator_fabricates_a_verdict.py::test_worst_group_accuracy_refuses_when_a_group_was_dropped"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
    "xai_explainer_routing": {
        "batch": "BGL-A",
        "shared_with": [],
        "reached": True,
        "judged": 1,
        "open_defects": 0,
        "severities": [],
        "pins": [
            "tests/test_audit6_wave4_c_xai_router.py",
            "tests/test_audit_wave3.py",
            "tests/xai/test_router.py",
        ],
        "pin_tests": [
            "tests/test_audit6_wave4_c_xai_router.py::test_blank_component_id_is_refused"
        ],
        "sabotage_verified": True,
        "fix_minutes": 0,
    },
}


def proof_status(dispatch_key: str) -> ProofRecord | None:
    """Return the Beta Go-Live proof record for a capability, or None.

    ``None`` means the key is not a registered capability. It does NOT
    mean "clean": an unproven capability has a record whose batch is
    ``BGL-C``. Never collapse the two.
    """
    return CAPABILITY_PROOF.get(dispatch_key)


def proof_summary() -> dict[str, int]:
    """Count of capabilities per batch. The table in the docs is this.

    The values sum to the number of capabilities, one batch each. Stage 4
    progress is a count WITHIN BGL-A, so it is ``sabotage_summary()`` rather
    than a key here, where it would be counted twice.
    """
    out = {b: 0 for b in PROOF_BATCHES}
    for rec in CAPABILITY_PROOF.values():
        out[rec["batch"]] = out.get(rec["batch"], 0) + 1
    return out


def sabotage_summary() -> dict[str, int]:
    """Stage 4 progress: BGL-A capabilities whose pin was proven able to fail.

    ``sabotage_verified`` counts those with a recorded sabotage that went red;
    ``not_sabotage_verified`` is the rest of BGL-A, whose pin exists and has
    never been shown able to fail. That is unknown, not failed.
    """
    proven = [r for r in CAPABILITY_PROOF.values() if r["batch"] == "BGL-A"]
    verified = sum(1 for r in proven if r["sabotage_verified"] is True)
    return {
        "BGL-A": len(proven),
        "sabotage_verified": verified,
        "not_sabotage_verified": len(proven) - verified,
    }
