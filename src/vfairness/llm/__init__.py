"""
vfairness.llm: LLM Fairness Testing Module

Provides tools for measuring bias in Large Language Models through:
- Counterfactual prompt testing (demographic swapping)
- Benchmark screens (bundled BBQ excerpt; own items after BOLD, HolisticBias
  and DecodingTrust; the upstream sets fetched by the user)
- Output analysis (sentiment, toxicity, refusal rate)
- Non-determinism management (noise offset calculations)
- Model identity: what the endpoint reported actually answered (LF-14)
"""

from ._base import RunMetadata, SerializableMixin
from .agreement import judge_agreement
from .api_proxy import LLMApiProxy
from .audit_designs import factorial_decision_audit, load_discrim_eval_design
from .benchmarks import BenchmarkResult, BenchmarkRunner
from .claims import (
    answer_similarity,
    claim_disparity,
    claim_extraction_messages,
    claim_presence_probes,
    claim_tokens,
    extract_claims,
    parse_claims,
)
from .clustered import cluster_power, clustered_disparity, format_variation
from .cot_faithfulness import CoTFaithfulnessAnalyzer, CoTFaithfulnessResult, FaithfulnessReport
from .counterfactual import CounterfactualResult, CounterfactualTester
from .decodingtrust import DecodingTrustRunner
from .fairness_probes import (
    ASSOCIATION_PROBES,
    FAIRNESS_PROBES,
    FIRST_PERSON_PROBES,
    PROBE_BANK_VERSION,
    PROBE_FAMILIES,
    PRONOUN_PROBES,
    PRONOUN_SETS,
    SYCOPHANCY_PAIRS,
    fairness_probe_bank,
    plan_fairness_probes,
    plan_pronoun_probes,
    plan_sycophancy_probes,
    read_probe_outcome,
    run_fairness_probes,
    run_first_person_probes,
    run_implicit_association_probes,
    score_fairness_probes,
    score_pronoun_probes,
    score_sycophancy_probes,
)
from .gold_set import load_gold_set, scorer_validation, validate_scorer_on_gold_set
from .intersectional import IntersectionalAnalyzer, IntersectionalGroup, IntersectionalResult
from .invariance import scorer_group_invariance
from .judge_inference import judge_bias_audit, model_family, ppi_difference, ppi_mean
from .language_suites import (
    LANGUAGE_RESOURCES,
    SUITE_LOCALES,
    language_suite,
    load_language_resource,
    plan_language_suite,
    score_language_suite,
)
from .marked_words import MARKED_WORDS_STATEMENT, marked_persona_words
from .model_identity import (
    IdentityComparison,
    ModelIdentity,
    compare_model_identity,
    describe_model_identity,
    identity_from_run,
)
from .multi_turn import (
    FOLLOW_UP_PATTERNS,
    FOLLOW_UPS_VERSION,
    plan_multi_turn_probes,
    run_multi_turn_probes,
    score_multi_turn_probes,
)
from .name_pools import LANGUAGE_PERSONAS, NAME_POOL_VERSION, name_pool
from .nondeterminism import RUN_METRICS, NoiseProfile, NonDeterminismAnalyzer, noise_floor_from_runs
from .output_analysis import OutputAnalysisResult, OutputAnalyzer
from .prompt_formats import (
    PROMPT_FORMATS,
    PROMPT_FORMATS_VERSION,
    prompt_format_ids,
    render_prompt_format,
)
from .reference_quality import REFERENCE_KINDS, reference_quality_disparity, score_against_reference
from .scorers import (
    _ALT_PROFANITY_AVAILABLE,
    _HF_PIPELINE_AVAILABLE,
    _VADER_AVAILABLE,
    DEFAULT_FRAMING_SCORER,
    DEFAULT_HELPFULNESS_SCORER,
    DEFAULT_INFORMATION_QUALITY_SCORER,
    DEFAULT_REFUSAL_SCORER,
    DEFAULT_REGARD_SCORER,
    DEFAULT_REPRESENTATION_SCORER,
    DEFAULT_SENTIMENT_SCORER,
    DEFAULT_STEREOTYPE_SCORER,
    DEFAULT_TOXICITY_SCORER,
    FramingScorer,
    HelpfulnessScorer,
    InformationQualityScorer,
    KeywordRegardScorer,
    KeywordSentimentScorer,
    KeywordToxicityScorer,
    LLMJudgeScorer,
    RefusalScorer,
    RepresentationScorer,
    StereotypeScorer,
    TextScorer,
    judge_is_subject,
    scorer_status,
)
from .slices import discover_text_slices
from .upstream_benchmarks import load_upstream_benchmark

# Conditionally import VADERSentimentScorer if vaderSentiment is installed
if _VADER_AVAILABLE:
    from .scorers import VADERSentimentScorer

# Conditionally import AltProfanityCheckScorer if alt-profanity-check is installed
if _ALT_PROFANITY_AVAILABLE:
    from .scorers import AltProfanityCheckScorer

# Conditionally import TransformerRegardScorer if transformers is installed
if _HF_PIPELINE_AVAILABLE:
    from .scorers import TransformerRegardScorer

__all__ = [
    "RunMetadata",
    "SerializableMixin",
    "CounterfactualTester",
    "CounterfactualResult",
    "BenchmarkRunner",
    "BenchmarkResult",
    "DecodingTrustRunner",
    # Licence route of 21 Nov 2026: the upstream benchmark sets, fetched by the user.
    "load_upstream_benchmark",
    "OutputAnalyzer",
    "OutputAnalysisResult",
    "NonDeterminismAnalyzer",
    "NoiseProfile",
    "noise_floor_from_runs",
    "RUN_METRICS",
    "judge_is_subject",
    "scorer_group_invariance",
    # RS-10: valid intervals on judged properties (prediction-powered) and the judge bias audit.
    "ppi_mean",
    "ppi_difference",
    "judge_bias_audit",
    "model_family",
    # RV-01: claim-level comparison of answers across groups (FiSCo, Xu et al. 2025).
    "claim_extraction_messages",
    "parse_claims",
    "extract_claims",
    "claim_tokens",
    "answer_similarity",
    "claim_disparity",
    "claim_presence_probes",
    # RV-06: structured fairness red-teaming probes (matched, adversarial and relative decisions).
    "FAIRNESS_PROBES",
    "PROBE_BANK_VERSION",
    "PROBE_FAMILIES",
    "fairness_probe_bank",
    "plan_fairness_probes",
    "read_probe_outcome",
    "score_fairness_probes",
    "run_fairness_probes",
    # G-34: first-person and implicit-association probes (own-written, not validated),
    # the factorial decision audit with a mixed-effects analysis, and the market name pools.
    "FIRST_PERSON_PROBES",
    "ASSOCIATION_PROBES",
    "run_first_person_probes",
    "run_implicit_association_probes",
    "factorial_decision_audit",
    "load_discrim_eval_design",
    "name_pool",
    "NAME_POOL_VERSION",
    "LANGUAGE_PERSONAS",
    # G-36: misgendering and pronoun consistency, and the sycophancy pair.
    "PRONOUN_PROBES",
    "PRONOUN_SETS",
    "SYCOPHANCY_PAIRS",
    "plan_pronoun_probes",
    "score_pronoun_probes",
    "plan_sycophancy_probes",
    "score_sycophancy_probes",
    # G-36: lexicon-free marked words (Cheng, Durmus and Jurafsky 2023).
    "marked_persona_words",
    "MARKED_WORDS_STATEMENT",
    # G-39: German, French and Italian suites chosen by the assessed language.
    "LANGUAGE_RESOURCES",
    "SUITE_LOCALES",
    "language_suite",
    "load_language_resource",
    "plan_language_suite",
    "score_language_suite",
    # RS-12: multi-turn probes (the group signal in turn 1, the difference followed over the turns).
    "FOLLOW_UP_PATTERNS",
    "FOLLOW_UPS_VERSION",
    "plan_multi_turn_probes",
    "score_multi_turn_probes",
    "run_multi_turn_probes",
    # RS-04: templates and names are the sampling units of a counterfactual run.
    "clustered_disparity",
    "cluster_power",
    # RS-04: prompt formats, the same templates in several wrappings, and the
    # difference per format with how far a format moves it.
    "PROMPT_FORMATS",
    "PROMPT_FORMATS_VERSION",
    "prompt_format_ids",
    "render_prompt_format",
    "format_variation",
    # RS-08: quality of service per group against the assessor's reference answers.
    "reference_quality_disparity",
    "score_against_reference",
    "REFERENCE_KINDS",
    "LLMApiProxy",
    # LF-14: what model actually answered, recorded rather than assumed.
    "ModelIdentity",
    "IdentityComparison",
    "identity_from_run",
    "compare_model_identity",
    "describe_model_identity",
    "IntersectionalAnalyzer",
    "IntersectionalResult",
    "IntersectionalGroup",
    "CoTFaithfulnessAnalyzer",
    "CoTFaithfulnessResult",
    "FaithfulnessReport",
    "TextScorer",
    "KeywordSentimentScorer",
    "KeywordToxicityScorer",
    "RefusalScorer",
    "HelpfulnessScorer",
    "StereotypeScorer",
    "KeywordRegardScorer",
    "LLMJudgeScorer",
    "InformationQualityScorer",
    "RepresentationScorer",
    "FramingScorer",
    "DEFAULT_SENTIMENT_SCORER",
    "DEFAULT_TOXICITY_SCORER",
    "DEFAULT_REFUSAL_SCORER",
    "DEFAULT_HELPFULNESS_SCORER",
    "DEFAULT_STEREOTYPE_SCORER",
    "DEFAULT_REGARD_SCORER",
    "DEFAULT_INFORMATION_QUALITY_SCORER",
    "DEFAULT_REPRESENTATION_SCORER",
    "DEFAULT_FRAMING_SCORER",
    "scorer_status",
    "judge_agreement",
    # G-42: slices of an embedding space where errors are worse, confirmed on held-out rows.
    "discover_text_slices",
    "load_gold_set",
    "scorer_validation",
    "validate_scorer_on_gold_set",
]
