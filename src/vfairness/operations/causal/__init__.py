"""
vfairness.operations.causal - Causal Inference Engine (DoWhy-backed)

Phased capability surface:

Phase 1 (identification):
    - identify_paths(gml, treatments, outcomes) -> IdentificationResult
      Backdoor / instrument / frontdoor adjustment sets per (treatment, outcome).

Phase 2 (effect decomposition + robustness):
    - decompose_mediation(gml, data, treatments, outcomes, mediators,
                          *, reference_groups=None, latent=None)
        -> MediationResult
      Splits total effect into NDE (direct) and NIE (indirect via mediator).
    - run_refutation_suite(gml, data, treatment, outcome, *, reference_group=None,
                           mediators=None, latent=None)
        -> RefutationResult
      Placebo / random common cause / data subset / dummy outcome, refitting the
      decomposition's total effect on the decomposition's rows.
      A protected attribute stored as text is a set of groups: each group is
      compared with a reference group (the one named, else the largest). Every
      effect comes from one least-squares fit per group, averaged over the rows.

Roles without a graph (G-26b):
    - decompose_disparity_by_roles(df, outcome, attribute, confounders=,
                                   mediators=) -> dict
      The standard fairness model: the observed gap as direct, indirect and
      spurious parts with bootstrap intervals and E-values.

Phase 3 (individual-level + attribution):
    - compute_counterfactual(gml, data, treatment, outcome, factual,
                             intervention_value)
        -> CounterfactualResult
      What would Y have been for this individual under the alternative treatment.
    - attribute_distribution_change(gml, baseline, current, outcome)
        -> AttributionResult
      Ranks upstream nodes by share of explained drift in the outcome.

DoWhy is an OPTIONAL dependency. ImportError is deferred until a function is
actually called, so vfairness still imports in environments that lack dowhy.
"""

from .attribute import AttributionResult, NodeContribution, attribute_distribution_change
from .counterfactual import CounterfactualResult, compute_counterfactual
from .graph_tests import (
    GraphTestResult,
    IndependenceTest,
    check_graph_against_data,
    e_value_for_estimate,
    e_value_from_risk_ratio,
    implied_independencies,
)
from .identify import IdentificationResult, PathIdentification, identify_paths
from .mediate import MediationDecomposition, MediationResult, decompose_mediation
from .refute import RefutationOutcome, RefutationResult, run_refutation_suite
from .role_decomposition import decompose_disparity_by_roles
from .scm_counterfactual import NO_CAUSAL_PATH, SCMCounterfactualResult, scm_counterfactual_fairness
from .task_handlers import (
    handle_attribute,
    handle_counterfactual,
    handle_identify,
    handle_mediate,
    handle_refute,
    handle_test_graph,
)

__all__ = [
    # Task handlers (consumer entry points)
    "handle_identify",
    "handle_mediate",
    "handle_refute",
    "handle_counterfactual",
    "handle_attribute",
    "handle_test_graph",
    # Testing a stated graph against the data, and the E-value
    "implied_independencies",
    "check_graph_against_data",
    "GraphTestResult",
    "IndependenceTest",
    "e_value_from_risk_ratio",
    "e_value_for_estimate",
    # Phase 1
    "IdentificationResult",
    "PathIdentification",
    "identify_paths",
    # Phase 2
    "MediationDecomposition",
    "MediationResult",
    "decompose_mediation",
    "RefutationOutcome",
    "RefutationResult",
    "run_refutation_suite",
    # Counterfactual fairness from a stated graph (CG-02 b, CG-10)
    "scm_counterfactual_fairness",
    "SCMCounterfactualResult",
    "NO_CAUSAL_PATH",
    # Phase 3
    "CounterfactualResult",
    "compute_counterfactual",
    "AttributionResult",
    "NodeContribution",
    "attribute_distribution_change",
    # A gap split by declared roles, no graph needed (G-26b)
    "decompose_disparity_by_roles",
]
