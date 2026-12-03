# vfairness 0.3.0: the hardening release

vfairness measures fairness in machine-learning and AI systems: group disparity
metrics for classification, regression and ranking, calibration, intersectional
analysis, LLM and agent testing, explainability, mitigation and monitoring.

```bash
pip install vfairness==0.3.0
```

This is the third public beta, and the first release of the hardening programme of
28 November to 3 December 2026: every public code unit graded, a second examiner
run over most of the grades, and every defect that examiner proved fixed and pinned
by a test that fails when the fix is undone. The API may change before 1.0.0. It is
a minor version (`docs/API_STABILITY.md`): nothing on the frozen top-level surface
is removed or renamed, and twelve names are added to it.

## Read before upgrading

These change what existing code receives:

- `classification_fairness_report` and `regression_fairness_report` (and
  `FairnessAnalyzer.get_report()`) give `assessment["fairness_score"]` as `None`
  when the group-size floor withheld a group; the score over the measured groups
  is the new `fairness_score_partial`.
- Every `to_dict` (and `as_dict`, `get_summary`) writes `None` for a number nobody
  could measure and keeps the key, so the output is strict JSON. Code that tested
  `math.isnan(r.to_dict()[key])` should test for `None` or read the attribute.
- `ModelFairnessGate` reads each verdict off an interval. A metric without one is
  `inconclusive` inside its bound and blocks when it is a blocking metric; pass
  `intervals={name: MetricInterval(...)}` to `evaluate` or `evaluate_from_metrics`.
- `BiasDetector` and `analyze_statistical_disparities` take the favourable outcome
  (`favourable_values`, `higher_is_favourable`); without it every result says
  `direction_basis: "assumed: 1 is favourable"`.
- The built-in US Census 2020 table is no longer applied because a column name
  resembles one of its keys: pass `benchmarks=` or `use_default_benchmarks=True`.
- `outcome_column` alone is read as the recorded labels, with a warning; pass
  `prediction_column` for a model's decisions.
- The English word-list gate refuses text it cannot read (NaN with
  `UnscorableTextWarning`), and a person's name never changes whether a text is read.
- Pulse grades a run that declares no jurisdiction under the `unspecified` pack,
  not the EEOC four-fifths rule.

## New

- **Twelve names on the frozen top-level surface:** `AuditPlan`,
  `LegitimateFactor`, `LegitimateFactorSet`, `benjamini_yekutieli_correction`,
  `differential_prediction`, `disparity_decomposition`, `feature_dif`,
  `label_choice_test`, `legitimate_factor_gap`, `outcome_test`,
  `stratified_disparity`, `stratified_disparity_screen`.
- **Causal analysis:** causal graphs tested against the data, E-values and
  path-specific counterfactuals.
- **Detection and testing:** bias detection when the protected attribute is absent;
  situation testing and a quantile FlipTest; predictive multiplicity and a less
  discriminatory alternative; subgroup search confirmed on held-out rows; proxy use
  in a linear model.
- **Statistics:** anytime-valid monitoring of group gaps; small groups estimated by
  partial pooling; selective labels and sensitivity to label error; weights,
  clusters and post-stratification to a reference population.
- **Explaining a gap:** a governed legitimate-factor regression and the explained
  and unexplained parts of a gap; stratified analysis with a homogeneity test;
  differential prediction and feature-level DIF.
- **LLM and speech:** multi-turn, prompt-format, red-teaming and claim-level LLM
  probes; validation of judges and scorers; German, French and Italian suites;
  speech recognition error disparity.
- **Process:** audits under a declared, replayable plan, and a Model Register for
  any type of model.

## Removed, for licence reasons

- The HOLC map data and ZIP table (`fetch_holc_data`, `HOLC_AVAILABLE_CITIES`,
  `get_available_holc_cities`, `KNOWN_REDLINED_ZIP_PATTERNS`,
  `lookup_holc_grade_by_zip`; none on the frozen surface).
  `assess_geographic_feature_risk` now takes a caller's `grade_lookup`.
- The BOLD, HolisticBias and DecodingTrust excerpts (CC BY-SA 4.0). The BBQ excerpt
  (CC BY 4.0) stays.

## Security

- The egress guard (`validate_endpoint`, `GuardedSession`, `guarded_post`) no
  longer reads proxy settings or `.netrc`, drops credential headers on a redirect
  to another origin and refuses a cross-origin 307 or 308 (`RedirectRefusedError`),
  and reads a response under a size cap (`max_response_bytes`, default 10 MiB).
- The MCP server's `data_path` accepts only a local file.

## What you can rely on

Every statement here is held by a test that fails the moment it stops being true.
On 2026-12-03, `scripts/release_gate.py` reported **BETA READY**: all nine beta
conditions met.

- **Every public code unit has been run and examined.** 1,788 of 1,788 executed,
  their results recorded and their examination state published, and no known
  defect is open.
- **Same answer as the established libraries.** Every capability that fairlearn,
  scikit-learn, statsmodels, scipy, SHAP, Captum, LIME, DiCE or Anchor also
  computes gives the same number on clean data: 56 of 56.
- **No invented numbers.** When the data cannot support a number, every capability
  that measures says so instead of returning a harmless-looking value such as 0.0.
  109 of 109 pass.
- **Three answers, never two.** A result is measured, failed, or could not be
  checked, and the third is written into the result itself.

## What this beta does not yet establish

- **A second examiner for every grade.** On 2026-12-03, 146 grades had not been
  confirmed by an independent examiner; that is the open condition of the full 1.0
  gate (G2). A rule that reads text through a word list meets that condition by a
  published error rate on a sealed blind set, and counts as unconfirmed until it is
  measured.
- **Full interval coverage in four regimes.** Bootstrap intervals cover less than
  their nominal 95% on small skewed samples, rare binary outcomes, rare outcomes in
  a small stratum and heavy-tailed spreads (measured 0.888 to 0.919). The function
  warns and writes the figure into its result; each shortfall carries an assessed
  severity, three medium and one low.
- **Correctness where no other library exists.** 54 capabilities have no outside
  implementation to compare against. They are shown not to invent numbers on broken
  data; their values on normal data rest on vfairness's own tests.

## Upgrading from 0.2.0

- Reading `assessment["fairness_score"]`: handle `None` when a group was withheld,
  or read `fairness_score_partial`.
- Parsing `to_dict()` output: test for `None`, not NaN.
- Gating with `ModelFairnessGate`: pass `intervals=` for every blocking metric.
- `BiasDetector` and `analyze_statistical_disparities`: pass `favourable_values` or
  `higher_is_favourable`.
- Relying on the Census 2020 benchmarks: pass `use_default_benchmarks=True` or your
  own `benchmarks=`.
- Passing a model's decisions as `outcome_column`: pass them as
  `prediction_column`.
- Using the HOLC helpers: pass your own `grade_lookup` to
  `assess_geographic_feature_risk`.

## Where to read more

- What changed, in full: https://vfairness.validant.ai/concepts/changelog.html#v0.3.0
  and `CHANGELOG.md`
- Readiness, with every figure and what is still open:
  https://vfairness.validant.ai/quality-and-hardening/
- How releases are built and published: https://vfairness.validant.ai/release-pipeline/
