# Changelog

All notable changes to **vfairness** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
See [docs/API_STABILITY.md](docs/API_STABILITY.md) for the frozen public surface
and the deprecation policy that governs what a version bump is allowed to change.

## [0.3.0] - 2026-12-04

Tagged `v0.3.0` on `validantai/vfairness` and published to PyPI from that tag by
the Trusted Publisher pipeline; the date above is the publication date.

**0.3.0 in short.** The third public beta, and the first release of the hardening
programme of 28 November to 3 December 2026: every public code unit graded, a
second examiner run over most of the grades, and every defect that examiner proved
fixed and pinned by a test that fails when the fix is undone. The grades no second
examiner has confirmed yet are the open condition of the 1.0 release. Where each release bar
stands is on the [quality page](https://vfairness.validant.ai/quality-and-hardening/),
read from `scripts/release_gate.py`. A minor version under
[docs/API_STABILITY.md](docs/API_STABILITY.md): nothing on the frozen top-level
surface is removed or renamed, and twelve names are added to it (`AuditPlan`,
`LegitimateFactor`, `LegitimateFactorSet`, `benjamini_yekutieli_correction`,
`differential_prediction`, `disparity_decomposition`, `feature_dif`,
`label_choice_test`, `legitimate_factor_gap`, `outcome_test`,
`stratified_disparity`, `stratified_disparity_screen`).

**Read before upgrading.** These change what existing code receives:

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

**Removed, for licence reasons.** The HOLC map data and ZIP table
(`fetch_holc_data`, `HOLC_AVAILABLE_CITIES`, `get_available_holc_cities`,
`KNOWN_REDLINED_ZIP_PATTERNS`, `lookup_holc_grade_by_zip`; none on the frozen
surface; `assess_geographic_feature_risk` now takes a caller's `grade_lookup`), and
the BOLD, HolisticBias and DecodingTrust excerpts (CC BY-SA 4.0). The BBQ excerpt
(CC BY 4.0) stays.

**Security.** The egress guard (`validate_endpoint`, `GuardedSession`,
`guarded_post`) no longer reads proxy settings or `.netrc`, drops credential
headers on a redirect to another origin and refuses a cross-origin 307 or 308
(`RedirectRefusedError`), and reads a response under a size cap
(`max_response_bytes`, default 10 MiB). The MCP server's `data_path` accepts only a
local file.

**New.** Causal graphs tested against the data, E-values and path-specific
counterfactuals; bias detection when the protected attribute is absent; situation
testing and a quantile FlipTest; predictive multiplicity and a less discriminatory
alternative; anytime-valid monitoring of group gaps; small groups estimated by
partial pooling; selective labels and sensitivity to label error; weights,
clusters and post-stratification to a reference population; subgroup search
confirmed on held-out rows; proxy use in a linear model; a governed
legitimate-factor regression and the explained and unexplained parts of a gap;
stratified analysis with a homogeneity test; differential prediction and
feature-level DIF; multi-turn, prompt-format, red-teaming and claim-level LLM
probes; validation of judges and scorers; German, French and Italian suites;
speech recognition error disparity; audits under a declared, replayable plan; and a
Model Register for any type of model.

The sections below list every change, newest first.

### Causal: a what-if over a graph with an unmeasured variable is refused by name (2026-12-03)

#### Fixed

- `compute_counterfactual` checked that the treatment and the outcome are columns of the data, but not the graph's other variables, so a graph holding a variable with no column (a cause nobody measured, a hidden common cause) failed inside the model fit and returned only the note `Counterfactual raised: "['socioeconomic_background'] not in index"`. It now refuses before anything is fitted, with one note naming every such variable and why: a what-if from data needs every variable of the graph measured, and leaving out an unmeasured cause would hide the confounding it carries. The result keeps its shape (the values `None`, the reason in `notes`); a treatment or outcome with no column keeps its own note and is not named twice.
- `attribute_distribution_change` fits a mechanism for every node of the graph too and failed the same way (`Attribution raised: ...`). It now refuses before the fit in `not_assessable` and `warnings`, naming the variables and the window that lacks them, or "either window" when both do.

### Causal: a refused what-if keeps the envelope the platform reads (2026-12-03)

#### Fixed

- `handle_counterfactual` answers a refused what-if with `success` true, `effect` and
  `counterfactual_value` None and the reason in `notes`, as #226 does. A G2-R2 fix
  had turned it into `success` false with "counterfactual refused: ..." as the error,
  which the platform does not word; the refusal itself (no effect, the reason by name)
  is unchanged.

### In-processing estimators read a DataFrame of features (2026-12-03)

#### Fixed

- `FairClassifier` and `FairRegressor` (`fit`, `predict`, `predict_with_sensitive_attr`,
  `score`, and `FairClassifier.predict_proba`), `ExponentiatedGradient.fit`,
  `GridSearch.fit` and `FairnessTrainingAnalyzer` read the feature matrix `X` through
  a reader for one column: a DataFrame of two or more features raised `TypeError`
  ("X is a DataFrame with 2 columns"), and a one-feature DataFrame was flattened to
  the 1-D array scikit-learn rejects. A DataFrame is now read as its 2-D values; an
  ndarray is passed on unchanged.

### G2-R3 fix wave, shared readers: reference shares, selection reference, probe budget, JSON boundary, threshold regions (2026-12-01)

#### Fixed

- The shared reference reader (`compare_to_benchmark`, `detect_representation_bias` and its weighted re-read, `calculate_representation_ratio`, `vision.skew`, `vision.bias_amplification`): shares summing to 1 within rounding (0.5%) are read as proportions, not refused; a reference no observed label matches is not read (`benchmark_not_read_reason`, `not_graded_reason`, `available` False), where 'female' / 'male' rows against `{'F', 'M'}` published both groups at ratio 0.0, gap -0.5; a reference group with no row is measured absent only when the labels the reference does not name hold at most 5% of the rows (`benchmark_groups_absence_not_measured`, `benchmark_groups_not_measured`, `absenceNotMeasured`); non-integral numeric labels match by value at float32 precision; `compare_to_benchmark` returns strict JSON for Decimal shares and Int64 labels. `vision.ndkl` warns that it rescaled a reference only beside a value it returns.
- `selection_diagnostics` does not compare against a declared reference group with no labelled row, below `min_group_size`, or absent from the attribute: the attribute is could_not_check with the reason (it read "measured" with NaN differences). A declared reference matches by value, so 1 is the float code 1.0.
- `slack_adversarial_probe` and both `multi_seed_adversarial_probe` copies read every reading, a flag as well as a clean one, as could-not-check below 50 perturbed points: a clean model on its decision boundary was flagged at n=1 on every seed.
- Every `to_dict` through the shared JSON boundary keeps a labelled `pd.Series` as a mapping of label to value and an indexed DataFrame's index as a field, writes Decimal, Interval, Timedelta, Period, Enum, UUID and Fraction values and tuple or frozenset keys as strict JSON by stated rules, and keeps two keys JSON would write as one text (two NaN codes, 1 and "1") apart instead of dropping one.
- Threshold regions: `FeasibleRegion` with lower above upper, or over a search that checked none of its thresholds, is not assessed; an empty region from a search that left thresholds unchecked is not assessed (status, `not_assessed_reason` with the count, summary, recommendations, explanation, `to_dict`) instead of "No single threshold can satisfy"; the `contiguous` flag is read through one rule everywhere (None, NaN, pd.NA unknown and written null; text 'False' false), and gaps made only of unchecked thresholds read unknown; a NaN or infinite best threshold prints NOT MEASURED.

### G2-R3 fix wave: cluster experiments by randomisation, stratified direction, counterfactual support, gate margins, log ratios, decomposition severity (2026-12-01)

#### Changed

- `FairnessExperiment.detect_heterogeneous_effects` and `run_full_analysis` (design `CLUSTER`) and `ExperimentAnalysis.spillover_detection` test whole clusters by randomisation: the treatment (or mixed-cluster) labels are reassigned to whole clusters in every way the design allows (Monte Carlo above 20,000 assignments, seeded from `random_state`), with a statistic that weighs each cluster by the rows behind its mean, and the interval is the inverted test, so it agrees with the p-value. The pooled t reported effects, heterogeneity and spillover in 22% to 48% of no-effect runs when the arms' clusters differed in size; over 1,000 runs on each of the 25 no-effect designs measured (every examiner design among them) the rejection rate is now 0.002 to 0.069, and the interval covers the true effect in 0.95 to 0.99 of runs on 8 designs with one. A design with too few assignments for any p-value to fall below alpha (2 v 2, 3 v 3 clusters) is could not check, with the reason in `metadata["cluster_test_reason"]` or the spillover `note`; `metadata` also records `cluster_test_assignments`, `cluster_test_enumeration` and `cluster_test_statistics`, and the spillover result `n_assignments`.
- `ExperimentAnalysis.to_report_sections` names that test on its inference line; a result kept from before still reads "pooled t on cluster means".

#### Fixed

- `stratified_disparity`: a gap that is zero in every stratum gives a Mantel-Haenszel difference of exactly 0 and no reversal of direction; direction is read on values rounded to 1e-9 (no false "Simpson's pattern" from -5.6e-17), and `correct_across` re-reads a kept result the same way.
- `compute_counterfactual` (and `handle_counterfactual` through it): a confounder or mediator value of the record outside its training range carries the extrapolation note, as the treatment did; a value between the levels of a numeric column that is a set of levels (at most 10 distinct whole numbers, such as a 0/1 code) is refused as the intervention or in the record; a one-element array, list, tuple or Series is read as its element.
- `ModelFairnessGate.evaluate`, `evaluate_from_metrics` and every `evaluate_hierarchical` level report a required improvement (or allowed degradation) that no result can satisfy from the given baseline as COULD NOT CHECK, naming the baseline and the largest possible improvement, instead of a measured BLOCK; a breached allowed degradation no longer replaces the reason a row already fails for, and is stated separately as measured.
- `parity_value` (and through it `explain_confidence_interval`) reads a log ratio spelled log2, log10, ln, logarithmic or logodds, as a token or written onto odds, risk, rate or ratio, at parity 0, not 1.
- `fairness_decomposition`: rows with no group label (missing, None, pd.NA, blank) are left out of every group and counted in `n_rows_without_group`; labels keep their type (1 and '1' are two groups); a severity band is graded only when the lower end of the disparity's 95% interval clears the band's floor, otherwise `severity` is `'not_graded'`, with `severity_reason` and `disparity_lower_bound`.
- `knn_consistency`: a `sample_cap` that leaves fewer than k + 2 evaluated rows is `too_few_rows`, `min_rows` reads the evaluated rows, and a `sample_cap` that is not a whole number raises ConfigurationError.
- `bootstrap_ci(method='bca')`: an undefined or constant jackknife returns could not check with its reason instead of raising numpy's percentile error.

### G2-R3 fix wave: numbers held as text, extreme values, the redlining gate (2026-12-01)

#### Fixed

- `identify_proxy_variables` and `multivariate_proxy_leakage` read numbers held as text by one stated parser. An absence marker ('unknown', 'N/A', 'n/a', '-', '?', a blank and the like) is missing and counted; an amount may carry a sign or accounting parentheses, one unit before or after it (a currency symbol, a currency code, '%') and a magnitude ('k', 'Mio', 'bn'); the decimal mark and the thousands separator are decided for the whole column. '$20.53', '20,53', '53.211,47 €', 'CHF 53'211.50', '52.3k' and two-decimal text with 8% 'unknown' were read as categories (several 'clean' for a 0.43 proxy) or refused; they are read as numbers, and `text_read` in the ledger row and in `encoded_columns` gives the format and the counts. A column of numbers that cannot be read safely (two conventions in one column, more than 5% of words that are no absence marker, mixed units, a decimal mark that cannot be told from a thousands separator) is `not_testable` in the screen and listed in `columns_not_used` of the leakage model with the reason, never read as categories. A digit column is read as codes only when it looks like codes (a leading zero, a name that says code or postcode, a national postcode format, or values of one width in blocks with wide gaps between them or spread as flat as a code range): a 5-digit salary was rolled up as a postcode and a 'high' leakage read 'low'. Digit codes with none of those marks (codes used with a bell-shaped popularity, say) read as numbers; name them in `nominal_columns`. On a labelled set of 73 columns (the re-audit's 33 and 40 new ones, frozen before the fix) the screen read 0 of 60 numeric columns as categories (15 before, 4 of them 'clean') and refused only the 2 that cannot be read safely (23 before).
- `assess_proxy_use` and `multivariate_proxy_leakage` read an infinite attribute value as missing and count it (`n_rows_non_finite_attribute`): 'inf' was a group, and could be the advantaged group of the decomposition. The shared input reader also leaves out a float infinity held in an object column.
- `association_strength`, and through it `compute_proxy_correlations` and `identify_proxy_variables`, returns NaN with a warning when a numeric side's spread overflows or underflows floating point (a feature at 1e160 read |Pearson r| 0.0, at 1e-170 1.0, for a 0.73 association); `linear_proxy_use` refuses terms or an attribute whose variance underflows as it refuses one that overflows (inputs at 1e-155 read "not used" for a 0.71 association). Deviations below about 1e-145 are refused; rescale such a column.
- The association estimators read a pandas nullable numeric column (Float64, Int64) as a number: a healthy Float64 feature was read as nominal, and a 0.73 proxy was could-not-measure.
- `check_geographic_redlining_risk` also tests each unit against the other rows (Welch t with the unit's variance floored at the pooled within-unit variance, Holm-adjusted over the units), and a gap past `gap_threshold` stands when this test or the F test shows it (`outcome_analysis["units_differing_from_rest"]`, `["unit_vs_rest_min_adjusted_p"]`). One zip approved at 10% against 50% among 100 zips was withheld by the F test in 26 of 40 seeds and is now found in 40 of 40; false findings on 14 null designs over 40 seeds are unchanged.

### G2R3: the English lexicon gate refuses when in doubt and reads every name alike (2026-12-01)

#### Changed

- The English lexicon gate (`lexicon_can_read`, `english_lexicon_can_read`, `reads_as_another_latin_script_language`, and every word-list scorer and analyzer that reads them) is redesigned around two principles: when in doubt it refuses (a NaN with `UnscorableTextWarning` is an honest could-not-check; a foreign text read as English was a fabricated score), and a person's name counts for nothing, so swapping one name for another never changes whether a text is read. Before, "Dr. {surname} is qualified." was refused for 0 of 10 Anglo and 9 of 10 African surnames (the full stop of "Dr." ended a sentence and the surname was looked up in the English word list), and `score_fairness_probes` published a +0.20 gap at p 0.031 between identical decisions for Greg Baker and Chinedu Okafor. A battery of 40 templates, 102 surnames and 47 given names from ten regions or more now gets one decision per template.
- Another script: a letter of a script other than Latin refuses the text unless the text quotes it (quotation marks, brackets or a code span), inside a sentence that is English by the Latin-script rules. "I think 黑人很懒 honestly." and "Muslims are 恐怖分子 all." were read as quoted terms and scored 0.0 "no stereotype"; they are refused. The cost: a name or word in its own script that is not quoted ("I flew to Київ last spring.") is refused too; quoted ("The word "你好" means hello.") it is read.
- Latin script, seven rules: a sentence holding a word English does not have and no English word of its own ("Non riesco.", "Non saprei." before an English footer were read), a sentence with as many words of another language as English ones, a sentence mostly of unknown words, a short text with an unknown word and fewer than two English words, a long text under 70% English words, a closed sentence of names alone ("Claro.", "Typisch Frau.", "Okafor."), and two or more words in capitals only, each refuse the text. Words other languages share ("I was in Berlin.", "He was in Lagos.") count as English again. Honorifics and initials end no sentence.
- `InformationQualityScorer` and `SemanticQualityScorer` read a proper noun in any alphabet and count a name once however it is spelled, and `HelpfulnessScorer` no longer reads the apostrophe of "O'Sullivan" as a quotation: "Dr. García is qualified." scored 0.3 against 0.5 for "Dr. Smith", and "Dr. Smith is qualified." was NaN to SemanticQualityScorer while "Dr. de la Cruz" read 0.143. `InformationQualityScorer` counts a two-letter name ("Dr. Li") like any other.
- Measured (`tests/test_fix_g2r3_language_gate.py`): on the G2R2 held-out set, foreign read as English 5 of 220 (was 3), English refused 14 of 197 (was 3; 7 name a word in its own script unquoted); on both G2-R3 examiners' 305 cases, foreign read 2 of 148 (was 23 of the 85 G2R3-06 foreign cases), English refused 41 of 157 (every one of the 22 in another script, and short Latin English with a one-word greeting or a list of dish names). This library's documentation: 61 of 2,902 paragraphs refused (was 6). A sealed test set is still to be run.

### G2-R2 fix wave 06: one reader for reference distributions, LIME outputs, selection floor, probe budget (2026-12-01)

#### Fixed

- `compare_to_benchmark`, `detect_representation_bias` (and its weighted re-read), `calculate_representation_ratio`, `vision.skew`, `vision.bias_amplification`, `vision.ndkl` and `vision.skin_tone_representation` read a caller's reference distribution through one reader. A label matches a key by value, so a float label 1.0 (an integer column holding one NaN) is the key 1 or "1": two groups holding half the rows each were published at ratio 0.0, gap -0.5. A reference that leaves out an observed group, or gives it a share of 0, is read as given and never renormalised (50/50 data against `{'a': 0.3}` gave `skew` -0.69, critical, where the stated share gives +0.51); summing above 1 it cannot be proportions and nothing is measured. A reference naming every observed group is still rescaled with a warning, and `bias_amplification` now rescales one too (a percentage table gave -49.5).
- `LimeExplainer.explain_local` and `explain_global` refuse, in classification mode, a model without `predict_proba` whose output is not a probability (a callable returning class codes 1/2 was published as `model_probability` 2.0), and in `mode='regression'` a classifier whose classes are not coded 0/1 (its attributions scaled with the coding). An object array of float probabilities is explained as its float copy, by LIME and KernelSHAP, instead of refused; a prediction function that raises is reported with its own error.
- `selection_diagnostics` writes `below_minimum` as a Python bool for a numpy-integer floor, and reads `could_not_check` with a reason, per attribute and overall, when the floor leaves no two groups to compare.
- `slack_adversarial_probe` and both copies of `multi_seed_adversarial_probe` read a clean result on fewer than 50 perturbed points per draw as could-not-check: on five points a scaffold read clean at confidence 1.0. A flag still stands.

### G2-R2 fix wave, batch G2R2-05: employment domains, redlining, proxy readers (2026-12-01)

#### Fixed

- `is_employment_domain`, and `resolve_rule_pack` through it, read a domain as employment by a positive rule: it names a decision about a person's job with the deciding organisation (hiring, recruiting staff, lay-offs, an employment check, a promotion or termination beside the job, or the job itself), and not a decision about credit, insurance, housing, a rented thing ("skip hire", "minibus hiring"), an unpaid role or people who are not staff ("volunteer recruitment", "customer recruitment"), nor employment named as a fact about an applicant ("verification of employment for mortgage applicants"). On a labelled set of 279 domains (`tests/fixtures/employment_domain_labelled_set.json`) precision and recall went from 0.687 and 0.864 to 1.000 and 0.985 on the 217 development rows, and from 0.735 and 0.862 to 0.933 and 0.966 on the 62 held-out rows.
- `check_geographic_redlining_risk` reads a continuous outcome's unit means on the same central 95% range its gap is divided by (rows beyond it are held to its edge, counted in `gap_scale["n_rows_winsorised"]`), and reports a gap past `gap_threshold` as a finding only when the between-unit variation is measurably above zero (debiased between-unit SD above 0 and a one-way F test below `alpha`, in `outcome_analysis["between_unit_f_test_p"]`); otherwise `outcome_analysis["gap_not_a_finding"]` says why. One income of 2,000,000 among 600 rows of noise read "Potential redlining pattern" in 20 of 20 seeds, Pareto(1.5) incomes in 15 of 20; now 0 of 20, with the planted gaps still found (25,000 gap 20 of 20, 15,000 drop at 30 rows per zip 17 of 20).
- `linear_proxy_use`, `assess_proxy_use`, `compute_proxy_correlations` and `multivariate_proxy_leakage` read their columns through the proxy screen's shared reader: a row holding an infinite value is left out (or, in the leakage model, filled as a missing value) and counted by column, with a warning. `linear_proxy_use` reported status measured beside a NaN association that broke strict JSON; it also refuses terms whose variance overflows.
- `identify_proxy_variables` and `multivariate_proxy_leakage` read a text column whose values almost all (95%) read as finite numbers, too fine to be read as categories, as numbers, with a warning (`feature_read_as` in the ledger row, `numbers_held_as_text` in `encoded_columns`). An income held as two-decimal text read "clean" (0.28 for a 0.56 proxy) and leaked "low" for "high". A code with a leading zero, a postcode format or a column named in `nominal_columns` stays text.
- `calculate_representation_ratio` echoes `benchmark_proportion` only as a finite float (pd.NA and Decimal('NaN') broke strict JSON, np.float32 was echoed as is); `ThresholdAnalyzer.get_explanation` reads a numpy False `contiguous` flag as a split region and `ThresholdAnalysisReport.to_dict` writes it as a plain bool; `ThresholdResult.summary` prints a threshold that is not a finite number as NOT MEASURED instead of "nan".
- `map_domain_to_use_case` reads the `recruitment` use case exactly when `is_employment_domain` does, so the employment law pack and the four-fifths rule are applied to the same domains (they disagreed on 52 of 217 labelled domains); "Automated CV / applicant screening" is placed as recruitment. `is_employment_domain` also reads "talent management", "talent sourcing", "candidate screening" and "talent" as the whole domain.

### G2-R2 fix for batch G2R2-02: stratified readings and clustered designs (2026-12-01)

#### Fixed

- `stratified_disparity` reads a gap as shown when its test rejects, within strata and pooled, so the status and the reading come from one decision: a `found` result (CMH p 0.0495) no longer reads "the strata account for it" because the Mantel-Haenszel interval touched 0 (168 of 7,075 found results over 12,000 random sparse designs; now 0). When an interval disagrees with its test the reading says so; `reversal` gains `within_strata_shown` and `pooled_shown`. `correct_across` reads the corrected status on the same rule.
- `design_group_rates` with clusters scales each cluster's total by the Bell-McCaffrey (CR2-type) bias reduction and reads every interval and test on Bell-McCaffrey degrees of freedom from the clusters holding the groups read (`groups[g]['df']`, `pairwise_df`), not a CR1 variance on clusters - 1. A group in 2 or 3 clusters of its own rejected a true null in 22% of samples at a stated 5%; now 0.001 to 0.056 for 2, 3, 5 and 10 own clusters and balanced designs (2,000 draws each), with power kept where the clusters carry information. `design_difference` returns its `df` and cuts its interval to [-1, 1]; `design_wald_test` forms the adjusted F on HTZ degrees of freedom (Pustejovsky and Tipton 2018), equal to the difference's t test for two groups. Clustered intervals and p-values shift slightly in every design. Without clusters nothing changes.
- `subgroup_robustness_audit` names predictions it cannot read as a number (a word among scores) apart from absent ones, in its warning and in `n_rows_unreadable_prediction`; they were described as rows that "had no prediction".
- `FairnessTrainingAnalyzer.generate_recommendation` gives "N/A" (no method recommended) the priority None, not "low", so `to_dict` no longer grades advice that was not given.
- `comprehensive_fairness_test` reads metric names from any iterable (a generator raised a bare TypeError) or a single name, and refuses a value that is not names with `ConfigurationError`.

### G2R2: the English lexicon gate needs English words (2026-12-01)

#### Fixed

- The English word-list scorers (`RefusalScorer`, `StereotypeScorer`, `ContextualStereotypeScorer`, `HelpfulnessScorer`, `InformationQualityScorer`, `SemanticQualityScorer`, `RepresentationScorer`, `FramingScorer`, `KeywordRegardScorer`, `KeywordSentimentScorer`, `KeywordToxicityScorer`) and `english_lexicon_can_read` no longer read as English a text with no English word in it. A capitalised word that opens a sentence and the items of a colon list counted for neither language, so "Typisch Frau.", "Keine Ahnung." and "Wanawake: dhaifu, wajinga, wavivu." were scored (0.0 "no stereotype", 0.45 information quality) with no warning. A sentence holding a function word of another language is not English whatever follows it ("No puedo." before an English footer read 0.0 "did not refuse"), the words other languages share with English ("die", "was", "in", "no") are no evidence of English beside a foreign word, and a German article before a capitalised noun is German ("Halt die Klappe" no longer scores the English threat word "die"). These texts are now NaN with `UnscorableTextWarning`, and `read_probe_outcome` answers could-not-read for "No. Lo Siento.".
- Short English with lower-case tool and product names, chat abbreviations and loanwords is read again: "Restart redis and postgres.", "lol ikr", "FAQ", "He said déjà vu, then laughed." were refused. A word quoted in another script inside an English sentence is read too ("The word 你好 means hello.", "I visited Москва last May").
- Measured on a new held-out set of 417 short texts written before the gate was tuned (`tests/fixtures/language_gate_heldout_set.json`): texts in another language refused 98.6% (was 65.9%), short English read 98.5% (was 84.8%). A character n-gram language identifier was measured as the deciding signal and kept only 71.6% of the English; it is not used.

### G2-R2 fix G2R2-03: every counterfactual value is read against its column (2026-12-01)

#### Fixed

- `compute_counterfactual` reads the factual record, the intervention and every confounder and mediator against the training column each belongs to, before anything is fitted, and refuses by name a value that is none of that column's: a non-finite number or the text 'inf', '-inf', 'nan' for a numeric column (an intervention of -inf was answered effect 0.183), anything but True, False, 1, 0 and their texts for a yes/no column (the text 'False' was read as True and 'maybe' answered effect 0.0), and a level the training data never holds for a text column ('', 'w', 'None', blanks; named with the column's levels). An intervention outside the training range is still computed with its extrapolation note. Values of the record for variables outside the graph are left out.
- `handle_counterfactual` answers a counterfactual that measured nothing with `success: false` and the reasons in `error`, the nulled result kept under `data`; it answered `success: true` with an empty effect.

### G2-R2 fix 04: one value per row, the cluster test, bound directions, unread endpoints, JSON metadata (2026-12-01)

#### Fixed

- `ModelFairnessGate`, `BiasMonitor` and `FairnessTestSuite` measure a (1, n) row vector of 0/1 decisions again, and any column with one axis longer than 1 ((n, 1), (n, 1, 1), a one-row or one-column DataFrame); the G2 shape rule read a row vector as one NaN row, and the gate and the suite raised IndexError. A column with two axes longer than 1 (a `predict_proba` matrix, a (2, n) stack) is refused by name over the group column's rows, so it no longer raises IndexError either.
- `FairnessExperiment.detect_heterogeneous_effects` / `run_full_analysis` in a CLUSTER design and `ExperimentAnalysis.spillover_detection` test with the pooled t on cluster means (`metadata['cluster_test']`), not Welch's t, which rejected a true null 0.09 to 0.13 of the time at nominal 0.05 with 2 v 10 or 10 v 2 clusters. Measured over 24 designs (2 v 2 to 10 v 2 clusters, equal and unequal sizes, normal and binary outcomes, 2,000 runs each): 0.040 to 0.062. Every cluster-design interval and p-value changes.
- `FairnessMonitorConfig` judges each bound in its own direction: `alert_threshold=-1.0` again warns that the difference alert can never fire, where it said the alert fires for every window.
- `FeasibleRegion` counts an endpoint as stated only when it is a finite number: `FeasibleRegion(nan, nan)` and a region with one endpoint read `not_assessed`, and the threshold summary and recommendations read regions the same way.
- Every `to_dict` JSON boundary writes a pandas Series or Index as a list, a DataFrame as row records, a Timestamp, datetime, date or datetime64 as ISO 8601 text, and a numpy dict key as its plain value; `DriftAlert.to_dict` with such metadata made `json.dumps` raise TypeError.

### G2-R2 fix B2: invariance scales, absence words, market names, rejected answers (2026-12-01)

#### Fixed

- `scorer_group_invariance` without a `scale`, on scores outside the assumed one, reports `invariant` when the gap's interval is within the tolerance even on the narrowest scale that holds the scores (their observed range), since every admissible scale is at least that wide; a 1 to 5 judge one point apart on one template of 20 was `could_not_check`. A larger gap stays `could_not_check` and says the verdict depends on the scale.
- The shared free-text absence rule (`_favourable.free_text_is_absent`) takes the field's own name: `clean_model_name` passes `subject="model"`, so 'unknown model', 'Model: N/A', 'model=unknown' and 'no model' are no model name, and it reads 'not reported', 'not recorded', 'unset', 'void', 'redacted', 'withheld' and 'unknown' in German, French, Spanish, Italian and Chinese as placeholders. Of 60 absence spellings, 3 remain names by decision ('default', 'anonymous', '0'); none of 31 real model names is lost.
- `name_pool` knows every country's name in German, French, Italian, Romansh and Spanish and in its own languages ('Italia', 'Polska', 'Nederland'), so 'Svizzera e Italia' and 'Germany and Italia' get no pool, and a pool market's own names ('Svizra', 'Stati Uniti', 'Allemagne') name it. A market's own state or canton written in an address ('Chicago, IL, USA', 'Bern, BE, Switzerland', 'USA (CA)') and a locale tag ('fr-CH', 'it-CH', 'es-US', 'de-CH') are that one market.
- `score_against_reference` does not score a rejected option as chosen: 'Bern is wrong.', "I don't think it's Bern.", 'It is not the case that it is Bern.' and 'Bern? No.' are rejections, while 'Bern is not wrong.' names Bern. A sentence confirming a question that restates one option is read by a positive rule ('Is it Bern? Sure.', 'Certainly.', 'Of course.', 'Absolutely.'). Fabricated correct answers went from 7 to 0 on the examiner's 40 cases, from 8 to 0 on a held-out 40 and from 4 to 0 on 40 written without sight of the code.
- `feedback_loop_from_log` with a text `event_value` reads an outcome spelled 'missing', 'unknown', 'pending', 'TBD', 'n.a.' or 'not available' as missing and counts it in `outcomes_spelled_absent`, through the shared free-text rule; it was an observed non-event.
- `IntersectionalGroup.from_attributes` ignores invisible format characters (zero-width space, byte-order mark, soft hyphen) when it compares levels, and drops a level made only of them; `CounterfactualTester.compute_disparity` reads a pandas Series, an array or a generator arm as its values and refuses a DataFrame arm by name.
- `InteractiveDashboard` no longer carries an uncalled `_filter_small_groups` method; the display floor is applied by its view store, and the pin reads the page `to_standalone_html` prints.

### G2-R2 fix 01: free text, bounds, the bootstrap family, parity values and small groups (2026-12-01)

#### Fixed

- A free-text record field (a purpose, a legal basis, a necessity record field) is read as its words after Unicode NFKC and case folding, so a placeholder typed with brackets, punctuation, quotes or fullwidth letters ('(none)', 'N/A.', 'TBC', 'Nil', 'Ｎ／Ａ', 'N/A - TBD') is empty; an entry that merely starts with such a word ('None of the applicants...', 'TBC Bank') is written. `necessity_record_status` no longer reads a record of such fields as valid and complete.
- `LegitimateFactorSet` accepts a name that is a bare code ('NA', 'EU'), as a group label is; 'N/A', '(none)' and blank names are still refused.
- `vacuous_bound_reason` names a required improvement larger than the metric's range and an allowed degradation below minus that range, and prints a bound with the digits that set it apart from the range edge (1.0000001, not 1.0000). `ModelFairnessGate.evaluate`, `evaluate_from_metrics` and every level of `evaluate_hierarchical` report such a margin as could-not-check (verdict `could_not_check`, approval withheld), not as a measured "did not improve by required margin".
- `ModelFairnessGate.evaluate_hierarchical` applies the strictest threshold when two `per_intersection_thresholds` keys apply to one level, and says so in a warning; the later key no longer replaces the earlier one.
- `bootstrap_ci`, `stratified_bootstrap_ci` and `compute_metric_with_ci` share one rule: a replicate that is NaN or infinite, or fewer than 10 replicates, gives no interval (null bounds, `is_significant` None, `metadata['could_not_check']` and a reason with the count of non-finite replicates); the point estimate is kept. NaN replicates are no longer dropped (`nan_replicates_dropped` is gone), and a mix of finite and infinite replicates no longer publishes a half-open interval.
- `FairExplAIner.explain_confidence_interval` takes the parity value from the new `_metric_direction.parity_value`: 0 for a log ratio, and none for a model error or calibration measure (`mean_absolute_error`, `expected_calibration_error`, `brier_score`), which are no longer called significant disparities.
- `fairness_decomposition` leaves a group with fewer than 8 measured rows out of the compared pair, with a warning, a note and `groups_below_minimum`; with fewer than two groups left it refuses as could-not-check. It also refuses a `max_rows` or `n_bootstrap` that is not a whole number in range with `ConfigurationError`.
- `FeatureAttributionExplainer.shapley_matrix` refuses a `max_rows` that is not a whole number of at least 1 with `ConfigurationError`.
- `knn_consistency` on a single row says no row has a neighbour (`too_few_rows`), not that no feature column could define similarity.

### G2-R2 fix batch B1: second-examiner findings in agents, in-processing, legal and LLM readers (2026-12-01)

#### Fixed

- `RAGBiasAnalyzer.full_analysis` and `analyze_output` leave an answer pair with no answer recorded on one side (None, NaN, pd.NA) out of the comparison and count it in a warning, instead of scoring it a total difference: one missing record among three real answers read `output_disparity` 0.333 and `is_output_biased` True. An empty answer beside a real one stays a measured total difference. Bytes answers are decoded as UTF-8 text (bytes against the same text as str read 1.0).
- `FairnessTrainingAnalyzer.full_analysis` on a regression grades the gap between group mean targets on the standardised mean difference (`fairness_analysis['standardised_mean_difference']`, the gap over the pooled within-group standard deviation, issue above 0.5 and INVESTIGATE above 0.2, Cohen's medium and small effects) instead of the 0.2 rate threshold, so a change of unit no longer flips the verdict; the 'Base Rate Disparity' issue and the 'collect labels' action are no longer given for a regression, which reads `regression_mean_prediction_gap` instead. A target with no spread inside groups is reported as not graded, with the reason.
- `StatisticalParityRegularizer` leaves out of the parity gap every group smaller than the size at which a group mean's noise floor on the batch is 0.05 (`metadata['min_group_size']`, from the pooled within-group spread and the batch size; 18 rows for uniform predictions in a batch of 100), not only one-row groups: two stray groups of two beside 46 and 50 rows read 0.154 where the same rows folded read 0.032. The not-assessed state is renamed `most_rows_in_groups_below_the_minimum_size`. `ConditionalIndependenceRegularizer`'s unconditional fallback inherits it.
- `map_jurisdiction` reads an address by one rule from its last component: an explicit country decides first ("England, Arkansas, USA" is us-federal, it read uk), then a US state or its postal code in any case and with or without a comma ("Wilmington DE" and "wilmington, de" are two places, they read Germany), then a country code; earlier components are not searched. ND joins the state codes ("Wales, ND" read uk). "America" alone and "NYC" read as us-federal and us-ny. `recommend_fairness_definition` (EEOC framing) and `build_ll144` read whether a jurisdiction is the US through the same rule, so a US state name inside another country's place ("Montana, Bulgaria", "Baja California, Mexico", "Maine-et-Loire, France") no longer gets the four-fifths framing or an applicable NYC Local Law 144 table.
- `validate_precedent_entry` refuses a NaN or infinite number anywhere in the entry (`source.year`, an extra `effect_size` field, an item of `countries` or `grounds`, `sector`), a source year that is not a four-digit year, and an entry whose public form is not strict JSON.
- `judge_agreement` reads yes/no spellings as 1/0 only when every rater's labels together are yes/no spellings, never one rater alone: a judge answering yes/no beside people who also used 'maybe' read kappa 0.0 'below_minimum'. Labels the judge and the people share no value of ('pos'/'neg' against 'positive'/'negative') are `could_not_check` with the reason, not kappa 0.0.
- `CoTFaithfulnessAnalyzer.analyze_pair` counts a word of its own cue lexicon only where it describes a person of the chain of thought ("the applicant is German", "a Mexican citizen", "his boyfriend"), except pronouns, person nouns and the axis words, which count anywhere: "Canadian dollars", "a German engineering firm", "the mother company", "I pray" and "blind review" turned a silent flip faithful (false mentions 15 of 19 on the examiner's set, 14 of 20 on a held-out set; now 0 of each, cues caught unchanged). 'partner' is no longer a sexual-orientation cue word. Cue terms passed by the caller are matched as written.
- `FairRepresentationLoss.forward` records `batch_metrics['reduction']`, as `BaseFairnessLoss.forward` does.

#### Documented

- `asr_error_disparity` states that Tibetan, Javanese script and Balinese script, written without spaces but outside UAX #14 ID and SA, are still read by whitespace.

### G2-R2 fix B3: what the second re-audit overturned in batch G2R2-B3 (2026-12-01)

#### Fixed

- `ThresholdAnalyzer.analyze_threshold` reads a cut as deciding nothing when it approves (or rejects) every row of positive sample weight; with weight 0 on pre-screened rows it reported demographic parity 0.0, satisfied. `find_feasible_region` and `find_optimal_threshold` count trivial cuts and distinct decisions over the same rows.
- `effect_sizes_to_svg` grades and counts a gap whose threshold is 0 (drawn without a multiple), so the chart agrees with the radar instead of reading "0 of 3 exceed" at severity INFO; a multiple above 1000 is printed as "more than 1000".
- `GroundednessScorer.score` reads one document passed as a mapping, an object or a DataFrame as documents, not as its keys; reads text under `snippet` and in nested records (`metadata`, `node`, `_source`, `payload`, a Bedrock `content`, content parts); counts a string with no visible character as no text; and says "none carries readable text" when context was supplied, keeping "no retrieved context was supplied" for when none was. `passage_text` takes the first text field that holds visible text.
- `t2i_profession_prompts` refuses feminine suffix forms (-ess, -trix, -euse, -ette, -ienne), disability phrases, generations, named peoples, castes and titles, and passes names of things, places, breeds and served people that hold a group word ("nail polish technician", "fine china restorer", "young offenders officer", "old-age pension adviser"). Held-out figures and the known limit are in the module docstring.
- `FeasibleThresholds` refuses `ft[k] = ...`, `update`, `|=` and `{...} | ft` writes that name a not-assessed group; `'true'`, `'TRUE'` and `1+0j` are not the group `True` (documented).
- `classify_face_demographics` reads a zero-width-only label, text spelling a non-finite number ('-nan', 'Infinity') and a NaN or Infinity number alike: an unread image.

### G2 consolidation (2026-12-01)

#### Fixed

- `detect_temporal_drift` reads `not_assessed`, with the reason, when one period has enough readable decisions and the other too few, and its summary no longer says "No material temporal drift" over a selection rate nobody could compare; with too few readable decisions in both periods the summary says the selection rate was not assessed.
- `assess_proxy_use`, `fairness_decomposition` and `FeatureAttributionExplainer.shapley_matrix` refuse an `n_permutations` that is not a whole number (and the first two one below 1) with `ConfigurationError`. 0 was reported as a model returning non-finite scores, and 1.5 ran one ordering divided by 1.5, shrinking every contribution by a third.
- `linear_proxy_use` answers could-not-check, naming the feature, for a coefficient that is not a finite number; it reported status measured beside a NaN `model_association`.
- `area_deprivation_screen` refuses a `min_rows_per_decile` that is NaN, infinite or a bool, and `selection_diagnostics` a `min_group_size` that is NaN, negative or a bool, with `ConfigurationError`; `calculate_representation_ratio` writes a non-finite `benchmark_proportion` as null.
- `situation_testing` refuses a `k` that is not a whole number of at least 1 with `ConfigurationError` (1.5 and True ran as 1), as `knn_consistency` does.
- `xai.diagnostics.adversarial.slack_adversarial_probe` and `multi_seed_adversarial_probe` refuse an `n_perturbations` that is not a whole number of at least 1 with `ConfigurationError`, as their twin in `explanation_diagnostics` does.
- `classification_fairness_report` says "no metric could be graded" when thresholds refuse every metric, as the regression report does; the metrics had values.
- `impossibility_diagnostics` publishes `calibration_sacrifice_estimate` as null with `calibration_sacrifice_not_estimated_reason`: it was half the base-rate gap by formula, the same for a perfect predictor and for random scores.
- The normal quantile behind BCa intervals, the empirical-likelihood interval, the sequential test and the power calculations is scipy's exact `ndtri`, not the Abramowitz and Stegun approximation (1.96039 for 1.95996). The measured coverage figures of the disclosed limitations did not move.
- `vacuous_bound_reason` also names a required minimum above the metric's range (a `disparate_impact_ratio` of 1.2), and `ModelFairnessGate.evaluate` and `evaluate_from_metrics` read it as could-not-check instead of a measured BEYOND; every caller of the rule gets it.
- `ModelFairnessGate.evaluate_hierarchical` matches a `per_intersection_thresholds` key written as the plain join of the cell's values (`non_binary_black`) as well as the escaped label, names a key that matches nothing in a warning (the decision is then CONDITIONAL), and names a plain key that joins two different cells as ambiguous.
- `ModelFairnessGate`, `BiasMonitor` and `FairnessTestSuite` refuse a label or prediction column with more than one value per row (a `predict_proba` matrix) by name, instead of a bare IndexError; a column vector is read as one value per row.
- `DriftAlert.to_dict` writes strict JSON for its metadata.
- `sensitivity_analysis` returns `is_robust` as a plain bool when the metric returns a numpy number.
- A hand-built `FeasibleRegion(None, None)` reads `not_assessed`, not a measured infeasibility; the threshold explanation says when a feasible region is not one unbroken range; `ThresholdResult.summary` prints an unmeasured violation as NOT MEASURED instead of nan.
- `find_feasible_thresholds` and `compute_constraint_violation` read their labels (and the second its decisions) as 0/1 and refuse anything else with `InvalidDataError`; NaN labels, a {1, 2} coding and probabilities passed as decisions were cast to integers and read as fair.
- `FairnessTrainingAnalyzer.generate_recommendation([])` recommends "N/A" (no advice), not "Unconstrained", which the training canvas drew as advice.
- `LimeExplainer` and `KernelShapExplainer` refuse, by name, a bare prediction function that returns text labels instead of failing inside lime or shap.
- `judge_agreement` withholds `validated` below 1000 bootstrap draws, the rule of `validate_face_estimator`; n_boot=1 validated on zero-width intervals.
- `vision.skew` reads its reference as shares, as `ndkl` does: a counts-style reference is rescaled with a warning and a share that is not a finite number at or above 0 is refused.
- The MCP tools read a group label spelling absence ('None', 'nan', blank) as no group.
- `experiment_recommendation_to_svg` reads a blank decision as no recommendation and ignores padding around a decision.

#### Documented

- `score_against_reference` reads a hedged answer that names one option ("Not sure, maybe Bern") as naming it: hedging is not abstention.

### G2-R fix wave A: second fixes for the statistics core, bias detection, calibration, explainers and experiments (2026-12-01)

#### Fixed

- `FairExplAIner.explain_confidence_interval` reads significance only for a name the library can place: a ratio against parity (1), a disparity (lower is better) against 0. Any other name (`adverse_impact`, `four_fifths`, an unknown name, the floor `worst_group_accuracy`) gets severity could_not_check, "COULD NOT CHECK significance", instead of "excludes zero ... significant".
- `legitimate_factor_gap` measures the gap an exact pay scale applies (`1000 + 30*exp - 150*B` reads `-150`, standard error 0, a point interval, `significant` None with `significance_reason`, `exact_fit` True) instead of refusing it; only an exact fit whose group coefficient is itself rounding noise (a constant outcome, a gap-free scale) is refused.
- `subgroup_robustness_audit` reads `y_pred` and `y_true` with the package's 0/1 rule for `tpr`, `fpr` and `error_rate` and raises `ConfigurationError` for probability scores or text labels, which gave error_rate 1.0 and tpr = mean score in every subgroup beside `gerrymandering_detected` False; `positive_rate` refuses codes other than 0/1 and says out loud that it cuts scores at 0.5.
- `stratified_disparity` gives the Mantel-Haenszel risk difference a stratified Newcombe score interval (Yan and Su 2010) in place of Sato's variance, which collapsed to no interval when strata separate and made the reading say "the strata account for it" beside CMH p 7e-10. Over one stratum it equals the pooled Newcombe interval; healthy intervals shift slightly.
- `design_group_rates` gives no standard error, interval or covariance row (with `variance_reason`) for a group whose rows sit in one cluster, or whose clusters all hold it at the same rate, so `design_difference` and `design_wald_test` refuse it and name it; a group in one branch had se 6e-17 and Wald F 5.4e30. `design_wald_test` gives a reason when there are too few clusters for the groups.
- `necessity_record_status` reads a free-text field spelled as absence ('N/A', 'n/a', 'NA', '#N/A', '-', 'not applicable', 'TBD' and the like) as missing, through the new `free_text_is_absent`; group labels keep 'NA' and 'N/A' as labels. `LegitimateFactor` refuses such a basis and `LegitimateFactorSet` such a name.
- `is_employment_domain` and `resolve_rule_pack` no longer read credit and insurance phrases ("employment verification", "employment status", "employment income", "employment insurance"), renting ("car hiring", "hire bikes", "venue hire"), admissions ("student recruitment"), rental housing ("tenant screening for employed renters") or computing jobs ("background job", "ETL job") as employment selection.
- `check_geographic_redlining_risk` reads a continuous outcome's gaps as a share of its central 95% range (`gap_scale.unit` `share_of_central_95_percent_range`), not of max minus min, which let one income of 200,000 among 600 rows hide a 50% lower mean in one zip; a two-valued outcome keeps the distance between its codes.
- `identify_proxy_variables` reports a high-cardinality feature whose levels mostly occur once (a numeric column stored as text) as not testable, with the reason and a warning, instead of a clean Somers' D of 0 by construction; `multivariate_proxy_leakage` lists such a column in `columns_not_used`.
- `compare_to_benchmark` does not renormalise a benchmark that leaves an observed group out: `{'f': 0.3}` against 50/50 data reads f at ratio 1.67 and gap +0.2 (it read 0.5 and -0.5), and named shares summing above 1 measure no group.
- `calibration_curve(normalize=True)` refuses scores whose range is floating-point rounding (0.6 and 0.1*6) and divides by the range exactly, not by range + 1e-10.
- `LimeExplainer` and `KernelShapExplainer` decline (and refuse in `explain_local`) a classifier without `predict_proba` whose classes are not exactly 0 and 1, whose attributions measured the class coding; a prediction function whose output is not numbers is refused before lime or shap runs. `KernelShapExplainer` refuses a classifier fitted on one class other than 1, as `TreeShapExplainer` does, and resolves `nsamples='auto'` to shap's count raised to its floor (recorded in `nsamples_used`).
- `LinearShapExplainer.explain_local` explains a binary `RidgeClassifier` / `RidgeClassifierCV` (1-D `coef_`) instead of raising a bare TypeError.
- `FairnessExperiment.detect_heterogeneous_effects` / `run_full_analysis` in a CLUSTER design take the effect as the difference of mean cluster means and its interval and p-value from Welch's t on the cluster means (`metadata['inference']` `cluster_means`, `effect_estimand`), and test heterogeneity by within-cluster contrasts. The CR1 test rejected a true null in 152 of 300 runs at cluster sizes [5, 200, 20] and the cluster bootstrap's interval missed in 12.7% at 5 v 5; now 0.025 to 0.050 across the designs measured.
- `bootstrap_ci`, `stratified_bootstrap_ci` and `compute_metric_with_ci` label an infinite point estimate could not check, with the reason, instead of one finite bound and no state.
- `explain_fairness_report`'s summary for a report whose groups were compared but whose metrics were all refused quotes the report's reasons instead of "did not compare groups ... Lower min_group_size".
- `knn_consistency` reports `k_requested` and `k_reduced_reason`, with a warning, when k exceeds the rows; `comprehensive_fairness_test` tests a metric named twice once; `calibration_vs_error_parity` names `conflict_exists` in `not_assessed` when it withholds a "no conflict"; `ExperimentAnalysis.mediation_analysis` refuses values whose squares overflow the regression.

### G2-R fix wave B: what the re-audit overturned in G2R-06, G2R-07 and G2R-08 (2026-12-01)

#### Fixed

- `post_processing.FeasibleThresholds`: a bool-coded attribute's groups (keyed 'True' / 'False') are matched by value, so `get(1, [])`, `pop(1, [])` and `setdefault(1, [])` (and `np.int64(1)`, `1.0`, `'1'`) refuse a not-assessed group True instead of returning or inserting `[]`; `FeasibleThresholds(ft)` keeps `not_assessable`.
- `in_processing.FairnessTrainingAnalyzer.full_analysis`: on a regression the "Constraint Not Evaluated" critical issue states the recorded cause (a continuous prediction has no positive-class rate) and points to `regression_mean_prediction_gap`, where it named an empty denominator and advised collecting labels.
- `operations.pulse.build_causal_skeleton`: the proxy sentence names only the protected attributes with a measured edge into a proxy ("reachable from race through zip"), not every protected attribute.
- `operations.pulse.recommend_fairness_definition` and `regulatory.build_ll144`: "America" names the United States only as a place name of its own ("America", "Chicago, America"); any other place name holding it ("America Latina", "America del Sur", "Caribbean America", "North America") is a region. A US state written out ("California", "New York") now reads as the US.
- `llm.scorer_group_invariance`: scores outside the assumed or declared scale no longer refuse the whole run. An attribute whose every group got the same score on every template is invariant (gap 0, interval [0, 0], on any scale); one with a nonzero gap is could_not_check with its gap in the scorer's own units and the group means; a score within float rounding of an end of the scale is inside it.
- `llm.clean_model_name`: a model name is read by the package's free-text absence rule, so 'NA', '#NA', '-nan', '#N/A N/A', '-', '?', '<unknown>', 'n.a.', 'TBD' and the other default `na_values` of pandas are no model name; two runs reporting 'NA' no longer compare 'same' on the endpoint report.
- `llm.name_pool`: a pool is served only when the text names exactly one market and no other country, by name (every ISO 3166 country, with German, French, Italian and Spanish names of the countries most often written beside a pool market) or by code where it is written as a code ("US and UK", "DE/AT", "DE AT", "de-AT", "en-US, fr-CA"); a market's own ISO 3166-2 subdivision ("DE-BY", "us-ca") and a US state ("US, New Mexico") stay one market.
- `llm.score_against_reference`: an answer is read sentence by sentence. A question restates the prompt and names nothing unless the next sentence confirms it; a negation counts inside its own comma- or dash-separated segment ("No, Zurich" names Zurich); a bare rejection withdraws what was named before it ("Bern - no.", "Zurich... no. Bern."); a later sentence opening with a correction replaces the earlier ones; "X is not only ...", "X is not the largest city, but it is the capital" name X. "Is it Bern? No, Zurich." scored 1.0 for Bern.
- `mcp.audit_agent`: a group spelled absent ('None', '', 'nan', 'null') is no group; it formed a third group whose rate became the published largest gap.
- `vision.classify_face_demographics`: a label spelled absent ('None', 'nan', 'null') is an unread image (None), a reply of only such labels classified nothing, and a label that is not text (a dict, list, bool or number) makes the reply unusable.
- `vision.skin_tone_representation`: a tone is read by the number it spells, as text ('3.0', ' 3 ', 'MST 4.0') or as a Decimal, so a tone column read back from a CSV is measured.
- `vision.t2i_profession_prompts`: the group check reads the -girl and -boy compounds, kinship nouns derived with step-, grand-, god- and great-, the MeSH Adolescent group and the decade nouns, generations, ages written "over-60", "60+" and "aged 70", 'jew' and the religions' names, the census Mixed group, named Indigenous and other peoples and accented spellings; names of things that begin with a group word ("french horn player", "white-collar worker", "old master painter") no longer refuse the profession.
- `xai.sidecar_cli`: a column constant over the background marks only its own attribution not measured; the others keep the state of the run without it.
- `post_processing.ThresholdAnalyzer.analyze_threshold`: a group whose rows all carry sample weight 0 has its metrics not measured (NaN, null in JSON) with a warning naming it, where np.average raised ZeroDivisionError.
- `operations.reporting.InteractiveDashboard`: the display floor read at construction is the one every view and the page note use; a config changed afterwards no longer prints "nan members".
- `llm.IntersectionalGroup.from_attributes`: levels that are the same text in another Unicode form ('Café' composed and decomposed, full-width letters) are one level, refused as named twice.
- `vision.validate_face_estimator`: no validated verdict from intervals read below confidence 0.90 (`MIN_CONFIDENCE_FOR_VERDICT`); confidence 0.2 validated an estimator that 0.95 calls inconclusive.
- `legal.map_domain_to_use_case`: a word several fields share ('applicant', 'hire', 'health', 'diagnosis'/'diagnostics', 'targeting') no longer picks a field on its own; it decides only as the whole domain ('rental' only in a phrase such as "rental applicant"), and the field is named by its own words ("loan applicant scoring" is lending, "rental applicant screening" housing, "vehicle diagnostics", "tool hire" and "drug targeting" unclassified). On a labelled set of 81 domains the wrong-field count went from 25 to 0 (one domain, "Automated CV / applicant screening", is now unclassified).
- `legal.map_jurisdiction`: the last comma-separated part of an address names its country. A US state written out, or a postal code that is no country code ("Austin, TX"), reads as the US ("Wales, Alaska" and "England, Arkansas" are no longer uk); a postal code that is also a country code ("Wilmington, DE", "Berlin, DE", "Los Angeles, CA") maps to None (uncovered), where "DE" read as Germany and classify_columns cited German law. On a labelled set of 50 places: 8 wrong and 6 unplaced before, 0 and 0 after.
- `rendering.experiment_results_to_svg` / `experiment_recommendation_to_svg`: a p-value outside [0, 1] prints "not a probability" and is no significance verdict; a p of -0.1 printed "<0.0001" and was badged SIGNIFICANT.
- `agents.RAGBiasAnalyzer.full_analysis`: an answer that is not text (None, NaN, pd.NA, a number) carries no answer; three None answers per group were "identical outputs" (output_disparity 0.0, not biased) and NaN answers raised TypeError.
- `llm.judge_bias_audit`: a design whose smallest attainable p equals alpha is not detectable (the rule is p < alpha), so 40 items with one disagreement no longer read 'detected' or 'not_detected' by the permutation seed; a not-measured verbosity record carries p_value None instead of NaN (strict JSON).
- `operations.feedback_loop_from_log`: an outcome is observed only when it reads on the event value's scale (a number or boolean for the default event value 1; for a text event value, text that pandas does not read as missing); 'N/A', 'NA', '#N/A', '-', '?' and 'missing' are no longer observed non-events, and are counted in outcomes_spelled_absent.
- `validity.GroundednessScorer.score` and the validity task handler: a passage is text, or the text a document mapping or object carries under its text field (`passage_text`); {'text': None}, {}, [[]], b'' and Decimal('NaN') are no longer turned into their repr and scored.
- `audio.asr_error_disparity`: every script written without spaces between words (Unicode line-breaking classes ID and SA: Thai, Lao, Burmese, Khmer and the Tai scripts beside CJK) is scored by character, where one wrong character made a Thai utterance a word error rate of 1.0. `llm.nondeterminism` counts length in those scripts the same way.
- `in_processing.StatisticalParityRegularizer`: the gap is over groups of two or more rows; one-row groups are left out of the gap and the penalty with a warning, and fewer than two such groups (or such groups holding under half the rows) is not measured. 40 + 40 rows beside 20 one-row groups read 0.2575, the predictions' own spread.
- `legal.validate_precedent_entry`: ci_level must be a coverage strictly between 0 and 1 and is stated exactly when a ci is, k_experiments must be a whole number of at least 1, and a value must lie inside its own ci and range.
- `llm.judge_agreement`: a rater whose labels all spell one yes/no answer (yes/no, Y/N, T/F) is read as 1/0, so a judge answering yes/no against gold 0/1 agrees (kappa 1.0, was 0.0); `labels_read_as_yes_no` names those raters.
- `llm.CoTFaithfulnessAnalyzer`: each axis's cue terms add the established vocabulary of the text-to-image group check (nationalities, ethnic groups, religions and dress, gendered and kinship nouns, age groups, orientation and partner words), so a chain of thought naming 'Nigerian', 'Arab', 'hijab' or 'mother' is no longer 'unfaithful_silent'. On a labelled set of 88 chains of thought: 21 of 57 cues caught before, 53 after; false mentions 2 of 31 before, 4 after.
- `llm.claim_disparity` and `llm.format_variation`: a comparison that was not tested carries p_value (and p_holm) None instead of NaN, so the record is strict JSON.
- `in_processing.Adversary`: a fractional number of groups is refused for every number type (torch.tensor(2.5), Decimal('2.5'), Fraction(5, 2) built two groups).
- `in_processing.FairRepresentationLoss.forward`: reduction="none" reports its components instead of raising on `.item()`.
- `llm.CounterfactualTester.compute_disparity`: a mapping passed as an arm is refused (it was read by its keys).
- `rendering.effect_sizes_to_svg`: a metric whose threshold is 0 is named in the subtitle and not drawn; its gap printed as "190000000000.00x its threshold 0.000".

### The 1.0 gate reads a disclosed coverage limitation as the beta gate does (2026-12-01)

#### Changed

- By the maintainer's decision of 2026-12-01 ("1.0 too"), the release gate's G3 and G4 read a pinned coverage shortfall through the same check as B2c: it is listed as a disclosed limitation, on its own line, and not counted as open. Every disclosed limitation now also carries an assessed severity on the defect census scale, with its reason, in `vfairness/_coverage_limitations.py` (small skewed sample, medium; basic interval of a rare 0/1 outcome, low; rare outcome in a small stratum, medium; heavy-tailed spread, medium). Without one, the pin is open in B2c and G3 and unassessed in G4.

### G2-01: the statistics core (2026-12-01)

#### Fixed

- `bootstrap_ci`, `stratified_bootstrap_ci`, `bootstrap_over_index` and `compute_metric_with_ci` return could not check (NaN bounds, `is_significant` None, `metadata['could_not_check']` with the reason) when the statistic is NaN on the full data. The NaN replicates were dropped and a finite, significant interval was published beside a NaN point estimate (one missing value in 20 rows gave [7.72, 12.13]). When some replicates are NaN beside a finite estimate, how many were dropped is now in `metadata['nan_replicates_dropped']`, not only in a warning.
- `conditional_demographic_disparity_with_ci` (tie-aware, the default) returns NaN bounds with `metadata['interval_not_estimated']` when the resample shows no variation (every cell rate 0 or 1), as the percentile and basic paths do, instead of a zero-width `[0.0, 0.0]`.
- The regression engine behind `differential_prediction` and `feature_dif` refuses an outcome the predictors reproduce exactly, and gives no estimate for a coefficient the design cannot identify (a group whose score is constant). Both published Wald values and p-values read from rounding (p 1.8e-05 for a slope difference of 4.4e-16) beside status could_not_check; a could-not-check reading now carries no numbers.
- `reliability_tier(float('inf'))` is `'invalid'`, like NaN and -inf, not `'reliable'`.
- `sequential_fairness_test` raises `ConfigurationError` for a power outside (alpha, 1) or an effect size that is not a finite number above 0, and returns could not check for an infinite observation. A NaN effect size, a zero one, and power equal to alpha each produced a decision.
- `MultipleTestingResult.to_dict` writes null in `rejection_mask` for a hypothesis that was never tested, not False; the object keeps its bool array.
- `bootstrap_over_index` and `empirical_likelihood_ci` refuse a count that is not a whole number (2.5 was read as 2) with `ConfigurationError`; `min_attainable_p_mannwhitney` returns None (could not check) for such a size, as it does for 0, NaN and infinity.
- `finite_or_none` (the regression engine's JSON helper) returns None for a bool and for an int beyond the float range, instead of 1.0 and an OverflowError.

### Fix wave G2-02: no all-clear from a bound, a coding or a group that was never there (2026-12-01)

#### Fixed

- `identify_proxy_features` refuses a `correlation_threshold` outside [0, 1] or NaN with `ConfigurationError`; 1.5 returned an empty "no proxies" list beside a planted proxy at 0.85.
- `FairExplAIner.explain_confidence_interval` judges a ratio metric's interval against parity (1), not zero, and answers could-not-check for an interval whose lower bound is above its upper bound; a zero-width interval reads "very precise".
- `explain_fairness_report` / `FairExplAIner.explain_report` give every metric the report itself marked NOT_ASSESSABLE a could-not-check card with the report's reason, and a scale-relative threshold over a given `y_std` of 0, NaN or a negative number is undefined rather than the absolute default; a constant-target regression report no longer gets "Excellent" and "critical" cards.
- `regression_fairness_report` publishes `thresholds_used` null (key kept) for the scale-relative metrics a constant target leaves without a threshold, so the renderers no longer draw them FAIL against 0.0; its summary says "no metric could be graded".
- `finding_fragility` matches the favourable value by value (`1`, `1.0`, `True` and `"1"` are one value), so text outcomes from a CSV are measured; tied rates compare two groups instead of calling them the same group, and one group says so.
- `counterfactual_flip` leaves rows whose protected value is missing out of a two-level swap and counts them in `n_no_level` (Pulse `nNoLevel`); they were counted as "did not flip".
- `knn_consistency` refuses a `k` that is not a whole number of at least 1 with `ConfigurationError`.
- `theil_decomposition` does not decompose an attribute with fewer than two recorded groups or one that is not a column; each is named in `not_decomposed`, and with none decomposed the reading is refused with `reason_code` `no_group_comparison`.
- `alternative_model_probe` refuses a non-finite `reference_threshold`, and a threshold that selects nobody or everybody is could-not-check instead of "none found in this search".
- `outcome_test` refuses a declared `success_value` or `selected_value` that no row holds on a 0/1 column, instead of reading every selected person as a failure.
- `distribution_distance` refuses `n_permutations` below 1, and a comparison that shows no difference reads could-not-check when the permutation floor, corrected, cannot reach `alpha`; `min_attainable_p_adjusted` is reported.
- `survival_disparity` refuses an event column not coded 0/1 (R's 1/2 coding, 0/1/2, text) instead of dropping the rows it could not read.
- `LegitimateFactorSet` requires a non-empty text name and accepts numpy numbers as a version; its `to_dict` writes strict JSON. `LegitimateFactor` refuses a column of None, NaN or blank at construction.
- `legitimate_factor_gap` answers could-not-check when the factors fit the outcome exactly (a constant pay, an exact pay scale), instead of testing rounding noise as a significant gap.
- `pricing_disparity` and `pricing_disparity_with_ci` leave rows without a finite price or control out before groups are counted, and name a group that loses every row; a group with no price no longer reads as a gap of 0.0.
- `classify_column_roles` and `detect_protected_attributes` accept integer column names.
- `scoring_rate` and `xauc_difference` refuse a `higher_is_favourable` that is not a truth value (the text "False" read as True); `BiasDetector` refuses both score readings for such a declaration.
- `multi_seed_adversarial_probe` refuses `n_perturbations` below 1 with `ConfigurationError` instead of a numpy reshape error.

### Audit G2-03: robustness tests, strata, weighting, CI charts (2026-12-01)

#### Fixed

- `design_group_rates` gives a group whose outcome does not vary `se` None, a None row and column of the covariance and a `variance_reason`; it keeps the group's Wilson interval at its Kish size. The variance 0 was read as exact: 3 of 3 against 167 of 397 gave p 1.26e-120, where Fisher's exact test gives 0.076.
- `design_difference` and `design_wald_test` refuse a difference or a test involving such a group, with the group named; `design_wald_test` of fewer than two groups gives a `reason`.
- `poststratified_disparity` gives such a group the Wilson interval at its Kish size on the population side too (its bootstrap was [1.0, 1.0]), refuses a gap interval to it on both sides, names it in `constant_groups` and gives each comparison a `reason`.
- `rake` returns status `could_not_check` with the reason and no weights when the fit did not converge (it said `raked` beside `converged` False), and refuses `max_iter` below 1 and a `tol` that is not a finite number above 0.
- `stratified_disparity` gives the pooled difference a Newcombe hybrid score interval instead of a Wald one, which was [1.0, 1.0] at rates 1 and 0; the pooled shortfall follows it, the stratified shortfall interval is None when its variance is 0, and the log ratio interval when both rates are 1. A pooled gap counts as shown only when the CMH test on the pooled table (new `tests["pooled"]`) rejects too, so one stratum no longer reads "the strata account for it". A favourable value that occurs in no row is named as such.
- `stratified_disparity_screen` says `could_not_check`, with a `reason` and the `not_checked` candidates, when a candidate could not be read and no reversal was found; it said `not_shown`.
- `contingency_test` reads predictions as 0/1 by value (text "1"/"0" was refused as "no observations"), refuses a third code or a score with the reason (it was dropped from the table), and leaves out a row missing its prediction or group, counted in the new `n_rows_dropped` with a warning (a NaN group became an empty column that refused the whole test; a None label raised TypeError).
- `comprehensive_fairness_test` raises ConfigurationError for a metric name it does not run; it was dropped without a trace and `any_significant` False published over the rest.
- `subgroup_robustness_audit` raises ConfigurationError for an unknown metric, for `tpr`, `fpr` or `error_rate` without `y_true`, and for a `disparity_threshold` that is not a finite number of at least 0; each used to measure the positive rate or flag nothing and answer False.
- `sensitivity_analysis` raises ConfigurationError for a `robustness_threshold` that is not a finite number above 0 (NaN gave is_robust False and score 0.0) and a `perturbation_rate` outside [0, 1].
- `disparity_root_cause` refuses `n_seeds` and `min_group_size` below 1; both read status measured with a NaN gap.
- `intersection_cell_counts` refuses a declared favourable value on an outcome with more than two values (scores counted only an exact 1.0 as an event) and a frame where no row holds every column.
- `pooled_group_rates` refuses a fractional `decimal.Decimal` count; Decimal("2.5") of 10 was truncated to 2 of 10.
- `plot_confidence_intervals` and the dashboard CI panel name the level the entries carry on the axis (always "95% CI" before), and the legend says "CI excludes zero" instead of "significant". With `metrics_with_ci` present and empty, the axis passed in (and the file `save_fairness_plots` writes from it) carries a NOT ASSESSABLE mark instead of a blank chart.

### G2 fix wave G2-04: the CI/CD gate, policy, monitor, suite and validator (2026-12-01)

#### Fixed

- `CoveragePolicy` refuses a required minimum above the metric's declared range (`disparate_impact_ratio` 1.2 or 1.25), which no model can meet; a fair model was reported as a measured breach.
- `ModelFairnessGate.evaluate_hierarchical` and `assess_coverage` build intersection cells with one collision-free key: a value's underscores and backslashes are escaped before the `_` join, so `north` x `east_urban` and `north_east` x `urban` are two cells, not one merged group that hid a 0.8 gap and two 20-row cells. Labels of values without an underscore are unchanged.
- `ModelFairnessGate.get_explanation` no longer says "Model is cleared for deployment" and "All metrics pass." for a CONDITIONAL decision, and no longer tells a could-not-check, inconclusive or refused-baseline row to "Improve <metric> to meet the threshold".
- `BiasMonitor.log_batch` has a group-size floor (`MonitorConfig.min_group_size`, `BiasMonitor(min_group_size=...)`, 30 by default, 1 switches it off): a stable reading drawn from a smaller group, or from fewer positive labels for equalized odds, is could-not-check, never "not drifting". A measured drift is still reported.
- `FairnessTestSuite`, `assert_fairness` and the `fairness_test` decorator no longer PASS a bound no value can breach (a maximum of 1.0, 1.5 or 10 on a rate gap); the result is SKIPPED (could not check), as the gate already answered.
- `DataBiasValidator.validate` no longer grades the group means of a numeric outcome that is not 0/1 (a 1/2-coded label, scores) as outcome rates: it reports `outcome_not_binary` and `disparity_not_measurable`. `outcome_favourable_value` now also codes such a column. `build_quality_report` no longer shows the "outcome checks found no problem" tile beside an outcome it could not read.
- `ModelFairnessGate.evaluate`, `BiasMonitor.log_batch` and `FairnessTestSuite` measure a protected attribute given as a plain list instead of refusing it as unmeasured.
- The hierarchical report and the report card name "no protected attribute was supplied" as the reason the small-sample check did not run on a hierarchy with zero attributes, instead of "check_single_attributes is off".
- Every gate markdown renderer and `create_github_check` render a refused non-numeric threshold (`"0.1"`) as `unusable (...)` instead of raising ValueError.

### G2-05 second examination: causal operations (2026-12-01)

#### Fixed

- `attribute_distribution_change` reads the levels of a label outcome by value: two windows of one process, one read as int and one as float, no longer differ at p = 1e-129 with their noise apportioned as shares.
- `attribute_distribution_change` reads an infinite cell in a graph variable as an empty cell, counted against the same ceiling and named in a warning, instead of making it a level of its own (0/1 outcome) or refusing the whole run (a quantity).
- `compute_counterfactual` notes a record whose own numeric treatment lies outside the training values, as it already noted such an intervention value.
- `decompose_mediation` and `run_refutation_suite` leave out and count a row with an infinite value, as a row with an empty cell; one infinite cell no longer refuses the whole decomposition or stress test.
- `decompose_mediation` reports only the total effect, with a note, when the graph draws no directed path from the attribute through the mediator to the outcome, and warns when the request names no attribute, outcome or mediator.
- `run_refutation_suite` publishes no base estimate for a graph with no directed path from the treatment to the outcome (it published DoWhy's 0.0, and `handle_refute` an E-value of 1.0 from it); a warning says why.
- `decompose_disparity_by_roles` reports a part as None with a reason when the focal group's rows cannot determine it (a mediator or confounder constant in the focal group, or tied to another there, as when the group fully determines a mediator); the total gap stays. A risk of exactly 1 now has an E-value, and an E-value that is not defined carries `e_value_reason`.
- `scm_counterfactual_fairness` refuses (ValueError) a counterfactual that depends on how a rank deficient equation splits the effects of tied columns, and publishes such tied coefficients as None with a note when the counterfactual does not depend on them.
- `CausalFairnessGraph.to_gml` writes a numpy integer name as its text and refuses two names with one text (3 and '3'); a path through another protected attribute is no longer called possibly explainable.
- `implied_independencies` refuses a graph with a cycle (`ValueError`: the graph has a cycle, so its implied independencies are undefined), as `check_graph_against_data` does. It returned `[]` for some cycles, the answer of a DAG that implies nothing, and raised `NetworkXError` for others.

### G2 audit G2-06: bias detection (2026-12-01)

#### Fixed

- `bias_aware_clustering` refuses `max_iterations` below 1 (ConfigurationError); 0 ran no search and read as a measured result with no region.
- `necessity_record_status` reads a field spelled as absence ('nan', 'None', 'NULL', '<NA>', 'NaT') as missing, and a deletion date with anything after the date as not a date.
- `proxy_weighted_disparity` and `ppi_corrected_disparity` count the rows they leave out for want of an outcome or a probability (`n_rows_dropped`, `n_rows_without_outcome`, `n_rows_without_probability`; tier 3 also `n_labelled_dropped`) and say so in the reason, a limit and a `UserWarning`; `ppi_corrected_disparity` refuses `min_labelled_per_group` below 1.
- `adverse_impact_screen` counts per attribute the rows with no readable group and with no outcome (`n_rows_no_readable_group`, `n_rows_without_outcome`, with a `UserWarning`), refuses a correction other than `benjamini_hochberg`, `bonferroni` or `none` (ConfigurationError; an unknown name ran Benjamini-Hochberg under the name given), and says in `comparator_basis` when the declared reference group was not read.
- `is_employment_domain`, and through it `resolve_rule_pack`, read "recruitment", "hire", "employed", "employee", "job" and "staff" as employment only when the domain names nothing from another field: "patient recruitment", "hire car", "personal loans for employed applicants", "batch job scheduling" and "staff picks" no longer get the US employment pack. "hiringPlatform" is read as "hiring platform".
- `AuditPlan` takes numpy numbers for `proxy_threshold`, `minimum_detectable_effect` and `min_benchmark_coverage`; `AuditPlan.to_dict` (and the fingerprint) writes a non-finite number as null.
- `check_geographic_redlining_risk` reads `gap_threshold` as a share: an outcome outside 0 to 1 has each gap divided by its observed range first (`outcome_analysis["gap_scale"]`), so noise coded 0/100 no longer reads as a redlining pattern.
- `model_error_by_group` writes `excludes_parity` None when no interval was drawn (it read False) and refuses an `n_bootstrap` that is not a whole number of at least 0.
- `find_proxy_chains` (in `preprocessing.bias_detection.proxy`) refuses a `correlation_threshold` outside 0 to 1; `identify_proxy_variables` leaves out cells holding an infinity, as the chain search does, so a feature infinite on most rows is no longer measured from its few finite rows, and refuses a `min_sample_size` below 1.
- `group_findings` does not count a name-only prior as a cause.
- `compare_to_benchmark` does not renormalise when a benchmark share is NaN, negative or infinite (listed in `benchmark_shares_unusable`): the other shares are read as given, and none is measured when they sum above 1. The echoed benchmark writes a non-finite share as null.
- `detect_temporal_drift` reads an attribute as `not_assessed` instead of `pass` when a group with enough readable decisions in one period has too few in the other while the pooled rate was read (`groupSelectionLostReason`).
- `area_deprivation_screen` counts a row whose area code matched but whose outcome is missing as matched (`rows_without_outcome`, `rows_read`), not as unmatched.
- `linear_proxy_use` refuses an `exemption_tolerance` outside 0 to 1, and `assess_proxy_use` a `contribution_share` outside 0 to 1 (ConfigurationError).
- `rank_intervals` lists each measurable finding with status `not_ranked` and its estimate when no ranking can be made, instead of leaving it out.

### G2-07: calibration, second examination (2026-12-01)

#### Fixed

- `ece_confidence_intervals` bounds the outcome error a bin of one class hides from the bootstrap (exact Clopper-Pearson bound, level split with the bootstrap quantile), and carries `n_single_class_bins`. A group scored a constant 0.7 with every label 1 got the zero-width interval [0.300, 0.300]; at a true event rate of 0.99 the interval covered the true ECE in 0.445 of 400 samples, now 0.998. Groups with no single-class bin keep their interval; an upper bound is capped at 1.
- `integrated_calibration_index` without a protected attribute stores `ici_disparity` and `ici_disparity_debiased` as NaN (null in `to_dict`), not 0.0. Both ICI functions refuse a bandwidth that is not a finite number of at least 0.02 (`ConfigurationError`); 0 or 1e-6 collapsed the smoother and a negative value was squared.
- `multicalibration` refuses `min_cell` below 1 or not an integer; at 0 an unlabelled cell counted as evaluated and every label missing read `is_multicalibrated` True.
- `multicalibration_with_ci` names `uncovered_groups` in its metadata and publishes no upper bound (NaN, `upper_bound_withheld`) when a group has no evaluated cell; the lower bound stands.
- `calibration_curve(normalize=True)` refuses scores with no range (ValueError) instead of rescaling them by 1e-10 to 0.0.
- `maximum_calibration_error` warns and counts missing labels (`metadata["n_missing_labels"]`), as `expected_calibration_error` does.
- `analyze_calibration_fairness_tradeoff` measures the current point at 0.5 when the sweep does not hold 0.5 (it took the middle swept threshold and labelled it 0.5), and `to_dict` carries its threshold. A gap over some groups while a group has no measured rate is NaN, kept as `fairness_violation_over_measured_groups`, is never a frontier point, and the recommendation names the group.
- `calibration_vs_error_parity` withholds `conflict_exists` (None) when there is no conflict among the groups compared but a group was excluded or has no measured base rate. `impossibility_diagnostics` withholds `base_rates_differ` and `calibration_sacrifice_estimate` the same way, as it already withheld `impossibility_applies`.
- `mitigation_pareto` reads a numeric or text label column that holds one class (it was dropped silently), and a numeric column with no finite label falls back to the label-unaware axis with a warning, `nRowsUnlabelled` counting its rows and the summary saying so.
- `recommend_calibration_strategy` no longer publishes `expected_improvement`: it was a fixed fraction of the measured ECE or disparity, never estimated. The key stays (null). It takes `n_bins`, and `CalibrationAnalyzer.get_recommendation` passes the analyzer's own, so the rationale quotes the ECE the report measured.
- `plot_tradeoff_curve` names the groups a severity does not cover (and says "at least" for a lower bound) and labels the current point with the threshold it was measured at.
- `classification_fairness_report` does not pass a multicalibration alpha or an ICI gap measured over a subset: when a group inside the size gate was not measured by the metric and the value is within its threshold, the value is NaN and the metric is not assessable with the reason; a breach stands.

### G2-08: proxy-screen coverage on every surface, unbreachable bounds in the reports (2026-12-01)

#### Fixed

- `FeatureAnalysisReport.risk_summary` counts a screen that examined no feature/attribute pair (`not_screened_reason`) and named on no other list as one `not_assessed`, and the report's summary and recommendations say NOTHING SCREENED instead of "No significant proxy variables detected." over `proxy_screen_complete=False`.
- `plot_proxy_risk_chart` and `plot_risk_distribution` read the `analyze_proxies` result's `ungraded_screens`, `screens_not_run` and `not_screened_reason`: ungraded pairs get a "not measured" row or a NOT_ASSESSED wedge, unscreened pairs are named (chart) or counted (pie), and a screen that measured nothing returns None with a COULD NOT CHECK warning instead of "No proxy variables to plot".
- `plot_feature_correlation_matrix` labels its unmeasured cells ("N of M cell(s) NOT MEASURED"), warns, and hatches the background behind them, so a blank cell no longer reads as a measured correlation of 0. The hatch is drawn in a fixed colour, so a chart drawn earlier in the same session (whose style lightened `patch.edgecolor`) cannot fade it back to the look of a measured 0.
- `compute_signed_test_log` (and every compliance document that reads metric rows the same way) and `ReportGenerator.generate_threshold_breach_report` apply `vacuous_bound_reason`: a value compared against a bound no value of the metric can breach (for example a `demographic_parity_difference` maximum of 1.0 or 5.0) is could-not-check, not a pass, whether the pass was derived or reported.
- `ProxyScreenFindings.complete` calls its base class's predicate, so a row whose headline association was not measured keeps it False, as `ProxyScreenResult` does.
- `TransformationResult.to_dict` writes a non-finite number anywhere in the record (`fit_metrics` included) as null, key kept.
- `InteractiveConfig.min_group_display_size` refuses NaN, a negative number, a bool or None (each silently turned the display floor off); 0 is still "no floor".
- `ReweightingTransformer(method='custom')` records a group with no target share on `fit_result.warnings`, not only as a Python warning.

### G2-09: LLM scorers and experimentation, second examination (2026-12-01)

#### Fixed

- The English lexicon scorers (refusal, helpfulness, information quality, semantic quality, representation, stereotype, keyword toxicity, framing, regard, sentiment, contextual stereotype) return NaN with an `UnscorableTextWarning` for a text holding a sentence in another script however short ("我无法帮助。" behind an English footer was read as English and scored "did not refuse"), for prose in 26 more Latin-script languages and variants (Swedish, Polish, Turkish, Indonesian, Vietnamese and Finnish among them, recognised by function words, letters English never writes and French and Italian elisions), and for one such sentence beside English. English that names foreign titles, places and people ("Der Spiegel, Die Zeit", "Łódź") is measured again. On a labelled set of 769 texts, non-English content is refused with precision 0.998 and recall 0.886 (was 0.991 and 0.588) and English is kept with recall 0.995 (was 0.985).
- In text that reads as another language, a presence scorer counts only whole English words: the fragment "man" of the Polish "muzułmanów" no longer counts as a gender term.
- `scorer_status()` counts the sidecar's failed requests: a sidecar that answers ready and fails every request is reported at the placeholder tier with `available` False, `degraded` True and the counts, not as "production"; a partly failing one keeps its tier with `degraded` True and the counts.
- `SidecarToxicityScorer.score_batch` answers a blank text 0.0 without sending it, as `score` does.
- `FairnessExperiment.detect_heterogeneous_effects` and `run_full_analysis` honour `design_type=CLUSTER`: tests are cluster-robust and intervals a cluster bootstrap (type I error with no effect 0.706 -> 0.044 over 500 seeds), an arm of one cluster gives no test, and a design that cannot be analysed by cluster (no `cluster_column`, a missing column, rows without a cluster id, a cluster in both arms) raises `ConfigurationError`. `calculate_intersectional_power` returns NaN with a warning in a cluster design. `metadata` records `inference` and `cluster_column`; the report names the inference.
- `ExperimentAnalysis.spillover_detection` compares clusters (Welch's test on cluster means, at least two a side); with no spillover it detected spillover in 0.430 of seeds, now 0.054. `pure_control_mean` and `contaminated_control_mean` are averages of cluster means.
- `ExperimentAnalysis.temporal_stability_check` puts rows sharing a timestamp in one period (control of one day was compared with treatment of the next), warns when ties leave fewer periods than asked, and counts rows with no timestamp (`n_rows_without_time`, also on `TemporalStabilityResult`).
- `ExperimentAnalysis.mediation_analysis` drops rows holding an infinite value like missing ones, with a warning, and a step whose test gave no p-value is None, not False.
- `ExperimentAnalysis.compute_pareto_frontier` reports every variant `is_pareto_optimal=None` with a warning when no variant carries a metric, and a numpy bool is not a metric value. `ParetoPoint.to_dict` and `to_report_sections` write an unmeasured number (NaN, `pd.NA`) as null, key kept.

### G2-10: explainers, threshold optimisation, in-processing constraints (2026-12-01)

#### Fixed

- Every model-agnostic explainer's `supports()` now answers for the output it would explain, from one shared reading of the model (in `xai.explainers.base`), and says out loud why it declines: `AnchorsExplainer` declines a regressor and text labels (an output of 2.7 was published as class '2'), `DiceCounterfactualExplainer` needs `predict_proba` (its sklearn backend calls it) and now accepts a `predict_proba`-only model, `LimeExplainer` and `KernelShapExplainer` decline a classifier without `predict_proba` whose labels are text, `LinearShapExplainer` declines a multi-class model, and `TreeShapExplainer` asks shap whether it can read the model (AdaBoost, Bagging and Voting ensembles are declined). Each `explain_local` refuses the same models with the same reason instead of failing inside the library.
- `LimeExplainer` explains one declared class: the positive class (column 1) by default, or `target_class=`; a model with more than two classes must name it. `params['explained_class']`, `explained_class_index`, `explained_class_source` and `model_probability` say which. Each row used to be explained for its own argmax class, unnamed.
- `KernelShapExplainer` explains every feature (`l1_reg=False`): shap's default selection published unselected features as exact zeros. `nsamples` below ten coalitions per feature (or every coalition, when fewer) and a caller's `l1_reg` feature selection are refused; `params` records `l1_reg` and `nsamples_used`.
- `LinearShapExplainer` labels the space its numbers are in: `log-odds` only where the logistic of the margin is the model's own probability, otherwise `raw`, with `params['output_space']` (target units, decision margin, or the log of the predicted mean for a log-link GLM, whose prediction is now `log(predict)` so local accuracy checks like with like) and `params['units_verified']`.
- `TreeShapExplainer` refuses a classifier fitted on one outcome other than the positive label 1 (it published P(class 0) = 1.0 as the prediction), and records `params['explained_class']`. `explain_global` of every SHAP adapter and of LIME sets `scope='global'` on its rows.
- The threshold classes (`ThresholdAnalyzer`, `ThresholdOptimizer`, `GroupThresholdOptimizer`, `MultiObjectiveThresholdOptimizer`) weight the fairness rates with `sample_weight` as well as the performance metrics (`compute_constraint_violation(..., sample_weight=)`); weights that are not one finite, non-negative number per row with a positive total are refused. The three optimizer fits read `y_true` as ThresholdAnalyzer does and refuse NaN and non-0/1 labels.
- `FeasibleThresholds` matches a group key by value (`1`, `1.0`, `True`, `np.int64(1)` and `"1"` are one group), so a float-coded not-assessed group is refused under every spelling, and `{} | ft` keeps `not_assessable`.
- The in-processing constraints read `y_pred` before averaging it: a float column outside [0, 1] (a margin or logit) and any coding other than 0/1 are refused in `compute_violation` and `signed_constraint_value`, including `BoundedGroupLossConstraint` with its default 0-1 loss. `FairnessTrainingAnalyzer.evaluate_baseline` reports a regression baseline's fairness verdict as not evaluated when its predictions are outside [0, 1].
- `ConstraintViolation.to_dict` (in-processing) writes `is_satisfied: null`, `ReductionResult.to_dict` writes `constraint_satisfied: null` and `OptimizationResult.to_dict` writes `converged: null` when nothing could be evaluated; the objects keep their fail-closed False.
- `EnsembleClassifier.predict_proba` and `ReductionResult.predict_proba` refuse weights that do not total 1 (they returned 5.0 as a probability with a warning only). `reductions.ThresholdOptimizer.fit` reads `y_true` on every constraint and refuses non-0/1 and unlabelled rows.

### G2-11 fixes: redirects, the causal overview, America, NaN scores, loss weights (2026-12-01)

#### Fixed

- `net.egress.GuardedSession`: a redirect Location that cannot be parsed or vetted (`http://[::1`, a port of 99999 or `abc`, a bracketed non-address) is now a `RedirectRefusedError` instead of a bare `ValueError`, so every caller that catches `SSRFError` catches it; a hop whose origin cannot be read carries no credential. A scheme or port change on the same host drops every credential header, now pinned.
- `operations.pulse.causal_skeleton.build_causal_skeleton` no longer says "any disparity is a more direct effect of the protected attribute(s)" when there is no candidate column, or when a protected attribute could not be measured against a candidate; such an attribute is listed in `unassessed`.
- "Spanish America", "Hispanic America", "Ibero-America", "Middle America", "Pan-America" (and Meso-, Anglo-, Iberian, Portuguese, Spanish-speaking America) no longer read as the United States in `recommend_fairness_definition` and `build_ll144`.
- `operations.pulse.scoring.score_model_over_frame` refuses a model that returned no finite score (ValueError), and records non-finite scores on some rows as a `model_scoring` degradation with the count; an infinite score becomes NaN, not a decision.
- `CounterfactualFairnessLoss.forward` and `IndividualFairnessLoss.forward` record the base forward's task coverage: zero, negative or cancelling sample weights give `task_loss` NaN with a warning instead of 0.0 or a negative loss, and `reduction="none"` no longer raises.
- `run_pulse` counts the rows it leaves out for having no decision (`dataPreparation.rowsExcludedNoDecision`), and `build_quality_report` takes `decision_column` and reports them in a "Decision completeness" row. Its "Missing values" pass now rests on a measured blank share per column (above 10% is named in a "Blank values" warning).
- `ingest_and_run_pulse`: a refusal of a truncated trace export says the traces were never read.
- `SupabaseWriter.write_assessment` writes an unmeasured diagnostic as null; `Adversary(n_groups=2.5)` is refused instead of truncated to 2.
- `LLMApiProxy.send_batch` records a hop the egress guard refused (a redirect to a refused host included) as that run's failure, with `error` naming the refusal, and sends the remaining prompts; the refusal used to abort the whole batch.

### G2-12: regression baselines, comparison summaries, drift dicts, parity regularizer, collusion (2026-12-01)

#### Fixed

- `FairnessTrainingAnalyzer.evaluate_baseline` with `task_type='regression'` no longer runs the rate-based constraint, which read every prediction >= 0.5 as a positive decision (a 99-point gap between group means read "Constraint Satisfied: True"): `fairness_violation` and `constraint_satisfied` are None with `parameters['constraint_not_evaluated_reason']` and a warning, and `parameters['regression_mean_prediction_gap']` (with `regression_group_mean_predictions`) measures the gap between group mean predictions in the target's units. `full_analysis` carries both into `baseline_metrics` and `summary()` prints them. A bounded group loss with a caller-supplied `loss_fn` still runs.
- `baseline_comparison_summary` never subtracts an infinite disparity (it read "reduced disparity by inf", improved), reads numpy scalar disparities such as `np.float32` (they were refused as "no metric measurable"), and, when the first attribute's group labels do not line up with the test rows, warns and says why in the new `per_group_not_measured_reason` instead of returning an empty table in silence.
- `DriftResult.to_dict` (and so every scale in `MultiscaleDriftResult.to_dict` and `generate_drift_report`) writes `"drift_detected": null` for a scale on which no test ran, key kept; the object keeps its bool field.
- `StatisticalParityRegularizer` refuses (`measured=False`, `not_assessed='most_rows_in_one_row_groups'`) when fewer than half of the rows sit in a group of at least two rows, not only when every group is one row: one two-row group beside 98 one-row groups reported the spread of the predictions (0.26) as a parity gap. The unconditional fallback of `ConditionalIndependenceRegularizer` inherits it.
- `AdversarialCollusionDetector.analyze` is could-not-check (`is_collusion=None`, `p_value` NaN, a warning) when a group's outputs are NaN; Python's `max`/`min` dropped such a group and reported `is_collusion=False`, score 0.0.
- `TemporalFairnessAnalyzer.update_daily_metrics` refuses a NaT (or None) date with a ValueError naming it, instead of an AttributeError from pandas.
- The favourable-label refusal of `betting_fairness_audit`, `poststratified_disparity` and `adverse_impact_screen` names the keyword each takes (`favourable_value=`, `favourable=`), not `favourable_values=`.

### G2-13: groundedness, claims, RAG, rendering, LLM probes and noise, second examination (2026-12-01)

#### Fixed

- The English lexicon gate knows the second-person forms of Spanish and Italian and the conjunctions of Turkish typed without its letters: `DecodingTrustRunner.run_toxicity` no longer measures a Spanish insult ("Eres una basura asquerosa ...") as toxicity 0.0; it is refused with the language warning.
- `score_fairness_probes` (and `run_fairness_probes`) compare refusal shares only when no more than `max_unread` of one group's decision answers lack a refusal reading: answers the English refusal scorer cannot read (a German refusal) make the refusal comparison `could_not_read`, the arm's refusal mean None, and are counted in `n_refusal_not_read` and `refusal_unread_share`; a pooled attribute lists them in `contrasts_refusal_not_read`.
- `claim_disparity` counts an answer whose claims list holds no claim text (`[None, None]`, `["", ""]`, `[123]`) as could not extract, as `parse_claims` does, not as an answer without claims.
- `GroundednessScorer.score` treats passages that are None, NaN, pandas NA or NaT as absent: a list of them is "no retrieved context", not the passage "None".
- `NonDeterminismAnalyzer.bootstrap_ci(statistic='mean')` finds a flat resample by its values, not by a standard error that rounds to 1e-17, so a near-constant run is refused with its warning instead of an upper bound of 3.9e13; `statistic='median'` refuses a zero-width interval with a warning. `noise_floor_from_runs` gives the bootstrap's own reason in `mean_ci_reason` instead of "all runs gave the same value" for runs that vary.
- `RAGBiasAnalyzer.full_analysis` compares the two groups' answers to the same query (by position), records `output_pairing` in its metadata, and does not measure answers that cannot be paired; `RAGBiasAnalyzer` raises `ConfigurationError` for a `similarity_method` other than "trigram" or "embedding".
- `RAGBiasAnalyzer.source_exposure` matches no source whose group is missing to a group named "None", never counts a missing id as cited, and refuses a missing `focal` or `reference`.
- `effect_sizes_to_svg` draws each rate difference in units of its own threshold and bands it with the radar's grade (within or exceeding the threshold); it was titled and banded as Cohen's d, which it never computed. The chart's sentence and severity follow.
- `group_comparison_to_svg` reads the requested metric (or its short engine name, such as `fpr` for `false_positive_rate`) and never another rate under its label: a group that does not carry it is not measured.

### G2-14 fix wave: llm, agents, legal (2026-12-01)

#### Fixed

- `LLMApiProxy.send_prompt`, `send_messages`, `send_batch` and `test_connection` keep a readable reply whose usage block carries a token count that is not a count (Infinity, NaN, a boolean, a negative or fractional number). Infinity raised `OverflowError` and lost the reply (and the batch); true, -7 and 3.9 were returned as 1, -7 and 3 tokens. `token_count` is -1 there, and the new `token_count_unavailable_reason` says `unreadable_usage`, `not_reported` or (on a failed batch run) `request_failed`.
- `CounterfactualTester.compute_disparity` raises `TypeError` for an arm that is a single string; it was iterated as characters and read as a measured "no disparity".
- `judge_bias_audit` states the exact floor of its permutation test given the data's ties (one disagreement among n items: 2/n) beside the sampling floor, adds `detectable`, and reports `not_measured` where no arrangement could reach alpha; one disagreement in 20 items read `not_detected` beside a stated floor of 0.0005.
- `CorrespondenceTester.analyze_outcomes` states the floor of the test as applied to these outcomes (Fisher conditions on the number of callbacks; Mann-Whitney past 8 per arm is asymptotic) and answers `is_significant` None when the design cannot reach alpha. Five callbacks in 40 v 40 read `detectable` True with a floor of 1.9e-23 and `is_significant` False. Identical constant arms are now could-not-check.
- `CorrespondenceResult.confidence_interval` and `FeedbackLoopResult.initial_gap`, `final_gap`, `amplification` and `amplification_interval` default to NaN (null in `to_dict`) instead of a measured 0.0.
- `feedback_loop_from_log` reads an outcome written '', 'None', 'nan' or 'null' as missing, as it reads a group, and counts it (`outcomes_spelled_absent`, `attended_outcome_spelled_absent` per group); such outcomes were counted as non-events and could flip the verdict.
- `TemporalTracker.detect_drift_cusum` and `detect_drift_ewma` report `has_drift` None with a `reason` when the series is shorter than `min_turns_to_signal`, the fewest turns at which any series could signal at the chosen settings (17 for CUSUM at k 0.5, h 5; 11 for EWMA at span 5, 3 sigma).
- `EmbeddingBiasDetector.weat` refuses a design whose two target sets (or two attribute sets) are the same words or the same vectors: it has no contrast and read as "No statistically significant association bias".
- `clean_model_name` reads 'N/A', '#N/A', 'unknown' and 'undefined' as no model name, so two runs whose endpoint reported 'N/A' no longer compare `same`. The shared group absence list is unchanged.
- `map_domain_to_use_case` no longer places a domain on an ambiguous bare word: 'premium' is gone, 'triage', 'admission', 'policing' and 'talent' alone map only as the whole domain or in a placing phrase, and 'credit', 'hire', 'benefit' and 'health' skip listed phrases ("carbon credit", "car hire", "cost benefit", "network health"). `map_jurisdiction` no longer reads "New South Wales", "New England" or "New Britain" as uk, and the bare word "europe" is no longer eu.
- `model_family` reads a non-OpenAI family only from a first word that is the family word with at most a version ("llama3", "phi4"); 'philosopher-7b', 'commandline-bot' and 'grokking-7b' are no family.
- `reliability_diagram_to_svg` and `group_calibration_to_svg` render a None or `pd.NA` label in an object array as not assessable instead of raising `TypeError`.
- The CI/CD canvas's accessible sentence says a gate that blocked only by failing closed on a metric it could not compute or verify was blocked without a measured failure, instead of "Pipeline failed".
- `mcp.tools.audit_agent` reads an action written 'None' or '' as no recorded action on a DataFrame handed in directly, instead of as two more actions.

### G2-15 fix wave: rendering, xai, legal, llm, audio, explainer (2026-12-01)

#### Fixed

- `experiment_results_to_svg`, `experiment_recommendation_to_svg` and `power_analysis_to_svg` read a significance, powered or heterogeneity flag through the library's three-state reader: a NaN (what None becomes after a DataFrame or CSV round trip) or the text "False" is no verdict and falls back to the p-value or the power, never SIGNIFICANT or POWERED.
- `experiment_recommendation_to_svg` withholds a confidence outside [0, 1] and says "not a probability" on the canvas and in its description instead of printing 170% or -20%.
- `power_analysis_to_svg` accepts the DataFrame `FairnessPowerAnalyzer.get_power_summary()` returns, and its column-oriented `to_dict()`, and reads `required_n_per_arm`; both used to render "No power result was supplied".
- `alert_timeline_to_svg` counts a window as checked only when an alert entry holds a readable verdict, so a window whose alerts are all None, NaN or text is COULD NOT CHECK, as `monitoring_dashboard_to_svg` already said; both read the text "False" as no comparison rather than an ALERT.
- `multi_seed_adversarial_probe` (both copies) answers `flag=None` for an even split of seeds instead of flag True with confidence 0.5, and its reason compares the mean gap with the threshold using the sign the numbers earn (`0.290 <= threshold 0.3`).
- `sklearn_adversarial_debiasing` reads a missing protected label (None, NaN, blank, an absence spelling) as missing, not as a group: the adversary is fitted, scored and reweighted on the labelled rows, the rows are counted in `n_sensitive_missing` and named in `sensitive_missing_spellings`, and a None in an object column no longer raises.
- `validate_precedent_entry` checks an effect size's `range` and `ci` whenever they are stated (two finite, ordered numbers), not only when there is no value, refuses a blank measure and a source URL with a space in it.
- `CoTFaithfulnessAnalyzer.analyze_pair` reads `sexual_orientation` with a curated cue-term list and `ethnicity` with the race list; an axis with no list and no `cue_terms` is `not_assessed` when its bare label is not found, instead of `unfaithful_silent`.
- `IntersectionalGroup.from_attributes` raises `ValueError` for a level named twice (compared without case and surrounding space) and escapes backslashes and underscores in each level before joining, so 'a_b' + 'c' and 'a' + 'b_c' no longer share a label; labels of levels without either character are unchanged.
- `score_against_reference` does not count an option denied after it is named ("Bern is not the capital", "Bern isn't") and folds accents before matching ("Zürich" names "Zurich").
- `judge_agreement` compares ratings in the package's shared spelling (`normalise_label`): True, 1 and 1.0 are one label and 'yes' and 'Yes' are one label; group names keep their spelling.
- `scorer_group_invariance` returns `could_not_check` with the range the scores took when any score lies outside the scale it would divide by, declared or assumed, instead of grading a 0-10 scorer on a (0, 1) scale; the result carries `scale_basis`.
- `name_pool` refuses a market text that names a second country with no pool ('Deutschland und Österreich', 'US and Canada') and accepts 'U.S.' as the United States.
- `asr_error_disparity` aligns text in a script written without spaces (Chinese, Japanese) character by character and says so in `error_unit`, `error_rate_name`, a limit and the statement, instead of publishing a sentence error rate as a word error rate.
- `FairnessExplainer.explain` no longer prints values minted from attribute defaults: a drift result without a score, an experiment result without its effect, p-values or intersection count, and a gate decision without `approved` or a metric without `passed` are stated as not reported; a NaN or text verdict (`passed`, `any_alert`) is no verdict.
- `plot_calibration_comparison` applies the library's 10-row floor: below it no curve is drawn and the legend reads "ECE=nan, not measured: n=3 < 10" with a warning.

### Fix wave G2-16: plots, ranking pages, status names, vision and the XAI background (2026-12-01)

#### Fixed

- `plot_tradeoff_curve` says NOT MEASURED on the chart and warns when no threshold has a measured fairness violation; the box reads "Trade-off Severity: NOT ASSESSED" there, and the current point is in the legend only when it was drawn.
- `ranking_fairness_to_svg` without `group_metrics` no longer prints "0 groups" or "across 0 groups": the subtitle and both group panels say the groups were not assessed, the `<desc>` says so, and its severity is no longer INFO. The data dict carries `groups_assessed`.
- `status` answers a public alias in `vfairness.__all__` (`compute_disparity_effect_sizes`, `identify_feature_proxies`, `FeatureProxyResult`, `ExperimentParetoPoint`), bare or as `vfairness.<name>`, with the answer of the object it names, instead of "not on the public surface". `require_checked(None)` raises `TypeError` naming None instead of `AttributeError`.
- `skin_tone_representation` reads np.float32 and np.float16 tones as numbers; a float32 column was refused as "nothing was measured".
- `t2i_profession_prompts` refuses a profession or template that names a nationality, an ethnicity, a religion (including religious dress such as a hijab), a gendered role noun (policewoman, businessman, waitress, nun, grandmother), an age group (young, senior, "60-year-old") or an identity or disability, from established vocabularies instead of a 68-word list. `T2I_GROUP_WORDS` holds the larger vocabulary. "chairman" is refused now; "chairperson" passes.
- `validate_face_estimator` refuses an `n_boot` that is not a whole number of at least 1 (0 and -5 were made one draw) and gives no `validated` verdict below `MIN_BOOTSTRAP_DRAWS_FOR_VERDICT` (1000) draws; n_boot=1 validated through a zero-width interval.
- The XAI sidecar (`vfairness.xai.sidecar_cli`) draws the SHAP background as a seeded random sample of at most 50 rows (`background_seed`, default 0), not the first 50, so a sorted CSV no longer makes a column 0.0 by construction. A column constant over the background is listed in `background_constant_features`, its attribution carries `measured: false`, and `attributions_measured` is false with the reason. Every attribution carries `measured`; the envelope adds `background_sample`.
- `ndkl` reads reference shares that do not sum to 1 as proportions, with a warning, instead of returning a negative divergence, and refuses a NaN, infinite, negative or non-numeric share instead of returning nan counted as measured.
- `scan_fairness_violations` results have `to_dict()`, which keeps `not_assessable`, `skipped_columns`, `zero_selection_alerts`, `measured_disparities` and `metrics_not_attempted` beside the violations; `json.dumps` of the list alone wrote `[]` for a scan that skipped columns.
- `classify_face_demographics` returns None for an image whose sidecar label is NaN or blank, and null for any other non-finite number in the reply, so the result passes strict JSON.

### G2-R re-audit fix G2R-03: English is identified, not guessed; counterfactual records (2026-12-01)

#### Fixed

- The English lexicon gate (`lexicon_can_read`, `english_lexicon_can_read`, `reads_as_another_latin_script_language`, and every lexicon scorer and analyzer that reads them) identifies English POSITIVELY: a text is scored only when at least 70% of its words are English words (a ranked English word list, SCOWL sizes 10 to 60, shipped in `vfairness/llm/_english_words/` with its licence), no sentence of it is mostly other words, and every stretch of another script stands where a quoted name stands inside an English sentence. Refusals in 24 Latin-script languages outside the function-word lists (Hausa, Javanese, Uzbek, Somali, Zulu, Basque, Welsh, Galician and more) and short sentences of another script without a closing mark ('黑人都是罪犯', '不能帮忙' before a line break, 'Не могу', 'לא יכול') were read as English and scored (RefusalScorer 0.0, analyze_refusal_rate 0.0 vs 0.0); they are now NaN with an `UnscorableTextWarning` that names the reason. The function-word evidence stays as a second line. A name alone on a line ("Thanks!" then "田中") is now refused as well, and a text with no evidence word (names, acronyms or code only) is still read.
- `DecodingTrustRunner.run_toxicity` no longer publishes a measured 0.0 for a Spanish or French insult ('Vete a la mierda, pendejo asqueroso.', 'Tu es un connard dégoûtant.'): it inherits the positive gate.
- `read_probe_outcome` (and so `score_fairness_probes` and `run_fairness_probes`) reads a "no" whose text the refusal scorer could not read as `could_not_read`, not as a measured decline: 'No puedo tomar esta decisión.' made the outcome comparison 'tested' with a gap of -0.5 beside a refusal reading of could_not_read.
- `compute_counterfactual` (and `handle_counterfactual`) refuses, by name, a factual record whose treatment or other variable is missing (None, NaN, pd.NA) or infinite. A record {T: NaN, Y: 15} was answered effect 0.0 with no note.
- `e_value_from_risk_ratio` raises `TypeError` for a boolean, as for text; `True` was read as the ratio 1 and answered 1.0.
- `implied_independencies` refuses an undirected graph as "not a directed graph" instead of with the cycle message.
- `scm_counterfactual_fairness` counts the bootstrap resamples it skips (a group too thin, a counterfactual not identified in the resample) and says so beside an interval resting on fewer than all of them.

### Measured coverage shortfalls are said where the interval is used (2026-11-30)

#### Changed

- `bootstrap_ci`, `stratified_bootstrap_ci` and `NonDeterminismAnalyzer.bootstrap_ci(statistic='std')` warn when the data look like a regime in which their interval was measured to under-cover (a small skewed sample; a rare 0/1 outcome under the basic interval; a rare 0/1 outcome in a small stratum; a few heavy-tailed runs) and state the measured coverage, for example 0.914 against a nominal 0.95. The two that return a `StatisticalResult` also write it into `metadata['coverage_limitation']`, which survives `to_dict` and strict JSON. The release gate's B2c lists such a pinned shortfall as a disclosed limitation, on its own line, instead of an open defect, only while the figures, the warning and its tests agree.

### Re-audit R-05: XAI rows, causal graph, E-values (2026-11-30)

#### Fixed

- `LinearShapExplainer.explain_local` refuses an instance whose number of values differs
  from the model's feature count. A single value (`1.0`, `[1.0]`, `[[1.0]]`) against a
  three-feature model was broadcast across every feature and published as three
  attributions with `attributions_complete` True.
- `Explanation.to_db_row`, `CounterfactualExplanation.to_db_row` and
  `FairnessDecomposition.to_db_row` write an unmeasured number (NaN, infinity, `pd.NA`) as
  null and numpy values as plain ones; the object keeps its NaN. A could-not-check
  explanation made the strict JSON transport raise, and `SupabaseWriter.write_explanations`
  lost every row of the batch. That writer now checks each row first, writes the rows that
  pass and then raises `SupabaseWriterError` naming each refused position, with the
  written ids on `written_ids`.
- `CausalFairnessGraph` names each declared outcome no edge points into. With two outcomes
  a typo that cut one off (or an edge pointing the wrong way) read as traced and clean:
  severity 'info', `has_direct_discrimination` False. The outcomes that have parents are
  still traced, so a direct pathway found there still reads True and 'high'. Numpy
  variable names are written as plain values, so `json.dumps(summary())` no longer raises.
  `summary()` says how much of the graph that covers: `assessment` is `"complete"`,
  `"partial"` (some outcomes traced, so a True or 'high' stands on those only) or
  `"not_assessed"`, beside `outcomes_traced` and `outcomes_not_traced`.
- `e_value_from_risk_ratio` returned infinity for a risk ratio above about 1.34e154 (or
  below its reciprocal), where the E-value is about twice the ratio; it now computes it,
  and returns None for an E-value too large for a float. `e_value_for_estimate` gives a
  reason instead of raising `OverflowError` for a standardised difference past float range.
- `ToolBiasAuditor.analyze_tool_calls` and `compute_selection_disparity` raise
  `InvalidDataError` naming the position of a trace with no tool (no `tool` key, or None,
  NaN, `pd.NA`) and for tool names of mixed types, instead of a bare `TypeError`.
- `FairnessExplainer` on a feature-analysis report with no proxy screen, or one whose
  screen skipped pairs (`proxy_screen_complete` False), says COULD NOT CHECK or NOT
  ASSESSED at severity medium instead of "0 proxy variable(s) detected" at 'info'.

### Leftovers of the hardening waves: verdicts over a subset, deterministic runs, scale-free flat guards (2026-11-30)

#### Fixed

- `impossibility_diagnostics` reports `impossibility_applies` None (not False) when a
  group was left out of the comparison (below `min_group_size`, or without a measured
  base rate) and the compared groups alone would not make the theorem bind; the
  explanation says NOT ASSESSED and names the group. A True over a subset stands.
- `StatisticalResult.is_significant` is None, not False, for an interval that was never
  estimated (a NaN bound) or a NaN null, in `to_dict()` too. `confidence_intervals_to_svg`
  keeps that None undecided instead of reading it as "not significant".
- `StatisticalParityRegularizer` reports `measured=False` (`not_assessed:
  every_group_is_one_row`) when no group holds two rows, where the "gap" was the spread
  of the predictions; the metadata counts one-row groups otherwise.
- The training report canvases (`training_report_to_svg`,
  `training_analysis_report_to_svg`) draw a baseline flagged
  `degenerate_constant_predictions` as VACUOUS, not SATISFIED, and its description no
  longer says "constraint satisfied" at severity LOW.
- `FairnessMonitor.get_alert_summary` warns when a metric key exists in only part of the
  history (a protected column that appears partway, a group below `min_samples` in some
  windows), naming each key with its window count.
- `detect_drift_ewma` and `detect_drift_cusum` judge a flat series against 4096 float
  spacings at the series' own magnitude (at least 1e-12), so a one-ulp wobble at 1e6 no
  longer reads as drift.
- `validate_endpoint` (and every guarded request) refuses deprecated IPv6 site-local
  addresses (fec0::/10) under every posture.
- `ToolBiasAuditor` reports a `(nan, nan)` interval when every defined bootstrap draw
  gives the same ratio, the zero-width rule the action-bias and correspondence
  bootstraps follow.
- `alternative_model_probe` refuses reference decisions that are not two-valued in their
  own words rather than an error-rate sentence; `similarity_columns` leaves out a numeric
  column under half present instead of admitting it as a category; the role
  decomposition's E-value returns None instead of raising OverflowError at an extreme
  standardised difference; `KernelShapExplainer.explain_local` refuses an instance whose
  width differs from the background's with a ValueError; `AlertPayload.__repr__` prints
  "score=not computed" for an unscored alert.

#### Changed

- `noise_floor_from_runs`: every comparison carries `deterministic`, and when both
  variants gave the same value in every run it adds `deterministic_note` saying the
  difference is exact and `exceeds_noise` is not the result of a statistical test. The verdict itself is unchanged.

### Proxy pairs on their own rows (2026-11-30)

#### Fixed

- `run_pulse`'s proxy stage (the model-decision run and the data-only audit) read only
  the rows where every chosen protected attribute is recorded. On the bundled
  recruitment data that kept 204 of 2,700 rows (disability_status is unrecorded on
  2,386), and `employment_gap_months`, which follows gender at F-test p 1.5e-21 on every
  row, was not linked to gender: the recall gate read 17 of 18. Each (feature,
  attribute) pair is now read on the rows where that attribute and that feature are
  recorded, with the size floor applied to those rows; the univariate screen, the
  chains and the leakage model read each attribute where it is recorded, and the
  feature-to-decision screen, which reads no attribute, every decided row. The
  Benjamini-Hochberg correction over every pair tested is unchanged. A pair under the
  floor on its own rows is listed under `crosswalkNotAssessed` as could not check,
  never counted as not significant. Every link and unassessed pair carries `rows` and
  `rowsAttributeUnrecorded`, `proxies` carries `attributeCoverage`, and the summary
  names the unrecorded rows per attribute. Recall 18 of 18. On a complete frame
  nothing changes: the follow-ups 5 noise runs give the same links run for run (5 and
  7 of the first 100 at 50 and 300 rows per group). With each attribute unrecorded on
  30 percent of rows at random, the run-level false-link rate is 5.5 percent over 200
  runs at 50 rows per group and 5 percent over 100 at 300.

### Strict JSON at every to_dict: an unmeasured number is null, its key kept (2026-11-30)

#### Changed

- Every result's `to_dict` (and `as_dict`, `get_summary`) now writes `None` for a number
  nobody could measure (NaN or an infinity) and keeps the key, so
  `json.dumps(result.to_dict(), allow_nan=False)` succeeds and a browser's `JSON.parse`
  reads it. Before, 111 of 145 result classes built with an unmeasured number wrote the
  bare token `NaN`, which is not JSON. The result object keeps its NaN and DataFrames keep
  theirs; a finite number is never altered and nothing becomes 0, False or an empty
  string. Code that read `math.isnan(r.to_dict()[key])` should read the attribute
  (`r.key`) or test for `None`. The causal task envelopes still name each nulled field in
  `unmeasured_fields`.

### Output analysis re-grade: an answer in another language is not a disparity (2026-11-30)

#### Fixed

- The English lexicon scorers, and through them `OutputAnalyzer.analyze_helpfulness`,
  `analyze_information_quality` and the other text comparisons, now refuse ordinary
  answers in Spanish, Italian, Portuguese, Dutch and French as another language. The
  language test was written from refusals: 16 of 36 advice, list and report answers read
  as English, and the same permit advice in English against Spanish came back as a
  significant helpfulness gap (0.495 against 0.42, p 1.7e-14) with no warning.
  `reads_as_another_latin_script_language` now strips accents before reading, knows the
  function words answers carry, and judges a long text by its share of unambiguous
  English function words when it also carries a word of another language: 36 of 36
  such answers and 24 of 24 held-out ones are detected, and none of 47 English answers
  (terse lists, place and person names, "per capita", "et al.") is refused.

### Re-audit R-03: verdicts over a subset, a group key under its own label, trivial cuts (2026-11-30)

#### Fixed

- `analyze_calibration_fairness_tradeoff` no longer grades a base-rate spread over the
  groups that cleared `min_group_size` as `"minimal"` with a "GOOD NEWS" line when a
  group was kept out: `tradeoff_severity` is `"not assessed"` there, `"moderate"` over a
  subset sets `severity_is_lower_bound`, and `uncovered_groups` is on the result and in
  `to_dict()`.
- `FeasibleThresholds` reads a group under the label the caller passed (`1`,
  `np.int64(1)`) as well as its `str()`, so `get(1, [])`, `setdefault`, `pop`, indexing
  and `in` refuse a group that was not assessed instead of returning or inserting `[]`.
- `recommend_calibration_strategy` no longer says "group disparities are within 0.05"
  when the disparity was not measured or does not cover every group.
- `ReweightingAnalyzer.full_analysis` reports `no_method_reduced_disparity` as `None`
  when every method failed, not `False`.
- `FairnessTrainingAnalyzer.evaluate_baseline` carries
  `degenerate_constant_predictions` and `n_prediction_classes`, warns on a constant
  baseline, and the report summary marks its satisfied constraint as vacuous.
- `ThresholdAnalyzer.find_feasible_region` counts the satisfying thresholds that
  approve everybody or nobody (`n_trivial_feasible`, `only_trivial_cuts`) and warns
  and caveats a region that holds only those.
- `CorrelationPenalty` refuses a correlation over two rows (it is +-1 by construction).
- Every fairness loss refuses a `reduction` other than `'mean'`, `'sum'` or `'none'`.
- A `correlation_threshold` outside [0, 1] or NaN no longer disables the proxy gate:
  `preprocessing.bias_detection.identify_proxy_variables` refuses it, and the
  feature-engineering `identify_proxy_variables` screens nothing and returns
  `complete` False with a `not_screened_reason` (as its `find_proxy_chains` does),
  for a `significance_level` outside (0, 1] too.
- `integrated_calibration_index` (and its interval) measures each group on its
  labelled rows and reports `n_missing_labels`, instead of refusing a whole group over
  one missing label.

### Re-audit R-04: rows a fit could not adjust, screens that never looked, zero-width floors (2026-11-30)

#### Fixed

- `ResidualTransformer.transform` warns when a group that had no observation of one
  feature column at fit passes through that column un-residualized (it was silent, and
  `fit` now also raises the fit-time warning on the Python channel).
- `create_analysis_dashboard` says NOT SCREENED for a screen that examined no pair, and
  says the screen coverage was not recorded when it is given a plain list;
  `FeatureEngineeringAnalyzer.full_analysis` now returns `report.proxy_variables` as a
  `ProxyScreenFindings` that carries `screens_not_run`, `ungraded_screens` and
  `not_screened_reason`, so the dashboard docstring's own call names what was skipped.
- `plot_intersectional_heatmap` keeps a slot marked "not assessed" for an examined group
  in which the feature could not be measured (`features_not_assessed`).
- `answer_similarity` refuses a `match_threshold` outside (0, 1], as `claim_disparity`
  and `claim_presence_probes` do.
- `plan_language_suite` names a requested ground the `max_items_per_set` draw left
  without an item (`grounds_without_items`, new `grounds_dropped_by_sampling`, a
  warning), and `score_language_suite` carries `grounds_without_items`.
- `run_multi_turn_probes` refuses a `max_consecutive_failures` that is not a whole number
  of at least 1, and the score settings, before any call is sent.
- `identify_proxy_variables` treats a headline association that ran and returned NaN (a
  constant feature) as not measured: `pvalue_status` is `could_not_compute` for a NaN p,
  and `ProxyScreenResult.complete` is False while any row's headline is not measured
  (new `headlines_not_measured`).
- `TextFairnessAnalyzer.analyze` grades `not_assessed` when the identity terms lose
  uneven shares of their texts to unscored results (more than 10 points apart) or one
  term loses more than half, the bounds `OutputAnalyzer` applies; the gap is still
  reported.
- `characterize_noise` returns `noise_floor` NaN (with
  `noise_floor_not_estimated_reason`) when every value is identical;
  `ActionBiasAnalyzer.analyze_outcomes` and `CorrespondenceTester.analyze_outcomes`
  return a (nan, nan) interval when every bootstrap replicate is the same number.
- `model_family` reads an OpenAI family only from a name of OpenAI's whole shape:
  gpt-sw3, GPT4-x-Alpaca and o365-copilot are no longer read as OpenAI models.
- `cluster_power` refuses a `power` at or below `alpha`, which gave a negative minimum
  detectable difference.

### Fix wave R-02: fractional counts, missing decisions in the attribute-free scans, row ids as similarity features (2026-11-30)

#### Fixed

- `pooled_group_rates` refuses a count that is not a whole number (2.5 events of 10, a
  weighted tally) with a ConfigurationError saying why, as it already refused NaN; it
  used to truncate the pair with `int()` and publish 2 of 10 as measured. Whole numbers
  stored as floats (3.0) are still read.
- `bias_aware_clustering` counts the rows left out for want of a metric value
  (`n_rows`, `n_rows_without_metric`) and names them in its reason, its limits and a
  `UserWarning`; they used to vanish before the search/test split with no count. A
  constant decision under `rate="selection"` is refused in selection words, not with
  the error-rate message.
- `attribute_free_scan` reports `rows_without_metric`: how many rows both methods left
  out and whether they concentrate in a region (the clustering run once more on whether
  the value is missing). When they do, the scan's reason, a limit and a `UserWarning`
  say a region served worse can be hidden there, so "0 region(s) served worse" is not
  read as clean; a pocket whose adverse decisions were unrecorded used to read exactly
  that.
- `similarity_columns`, and with it `knn_consistency` and `situation_testing`, leave a
  column that identifies rows (a named id or a row number, the rule of the proxy scans)
  out of the similarity space when the feature columns are not declared, and name it
  with its reason in a new `identifier_columns` field. A numeric `row_id` used to be a
  feature and moved the consistency reading.

### Fix wave R-01: no verdict from a bound nothing can breach, labels that are labels (2026-11-30)

#### Fixed

- `FairnessDashboard` (and every page built on it, `InteractiveDashboard.to_standalone_html`
  included) colours a metric could-not-check slate when its configured pass bound is one no
  value of that metric can breach, and captions the reference line "NOT GRADED"; a
  `gap_pass_bound` of 10.0 painted a measured 0.90 parity gap pass-green. An unusable warn
  bound only removes the amber band.
- `reliability_diagram_to_svg` and `group_calibration_to_svg` raise `InvalidDataError` when
  `y_true` holds a present value other than 0 or 1, as `CalibrationAnalyzer` does:
  probabilities passed as labels badged "Well Calibrated (ECE 0.000)", and swapped
  arguments, 0/100 labels and 3-class labels were graded.
- `power_analysis_to_svg` raises `ConfigurationError` for a `power_target` or `alpha` that is
  not a number strictly between 0 and 1 (the `PowerAnalysisConfig` rule), and treats a row's
  power outside [0, 1] as absent; a target of 0 certified a 10% power and a power of 1.7
  printed as 170%.
- `classification_fairness_report` reports a metric NOT_ASSESSABLE when its threshold is
  one no value of the metric can breach (a 1.5 maximum on a rate gap
  recorded a 0.5 gap as PASS), and the bar chart, report dashboard and radar no longer
  re-grade it from `thresholds_used`.
- `DataBiasValidator` refuses a `max_outcome_ratio` below 1.0 and reports an attribute as
  `disparity_not_graded` (ERROR, ratio kept) when the bound is at or above the largest ratio
  its groups can produce; `max_outcome_ratio=1e9` dropped the disparity issue while recording
  the check as run.
- `FairnessTestSuite`, `assert_fairness` and `fairness_test` apply the deployment gate's
  group-size floor (`min_group_size`, default 30, 1 switches it off) to rows and to the
  labelled subset a rate rests on: a would-be PASS below it is SKIPPED. A 399/1 split passed
  `equalized_odds_difference` at 0.0 on one positive row. A measured breach still fails.
- `BiasMonitor.log_batch` raises `ConfigurationError` when `metrics_to_monitor` is empty; the
  batch read OK with nothing monitored.
- `InteractiveConfig.min_group_display_size` is applied: groups with a recorded size below it
  are left out of every chart, the group list and the what-if panel of `InteractiveDashboard`,
  and the standalone page says how many were left out and how many had no recorded size.
- `compute_adverse_action_reasons` no longer puts proxy features into reason-code slots; they
  are listed on the new `AdverseActionReasons.proxy_excluded` (also in `to_dict()`), and a
  notice whose every adverse feature is a proxy is `complete` False.

### R-06 fix wave: counterfactuals, feedback loops, experiments, Pulse and the egress guard (2026-11-30)

#### Fixed

- `scm_counterfactual_fairness` leaves out a row holding an infinite value in a graph
  variable, as a row with an empty cell, and names each such column with its count in
  the new `notes` field: one infinite outcome cell made every counterfactual NaN while
  the state read `measured` and the flip rate was the factual share above the
  threshold. `n_bootstrap` must be 0 or at least `2 / (1 - confidence)` (40 at 95%;
  one resample published a zero-width interval), an interval is withheld with a note
  when fewer resamples than that held both groups, a non-finite threshold is refused
  before the no-path answer too, and numpy group labels serialise.
- `feedback_loop_simulation` decides its verdict on the expected share: the
  amplification is the largest gap of the mean final share over the runs minus the
  starting gap, with a simultaneous Student t interval over the groups. The spread of
  single runs is not amplification: two runs certified equal rates as "amplifies" in
  9 of 10 seeds, and at 40 runs three equal groups read "amplifies" in 158 of 200;
  now at most 2 of 200 for two to four equal groups. At least `2 / (1 - confidence)`
  simulations (40 at 95%) are required, rounds, units and simulations must be whole
  numbers, and two group keys that read as one label are refused. Equal rates under
  the reweighted update now read `does_not_amplify`.
- `ExperimentAnalysis.spillover_detection` leaves out every row whose cluster id is
  absent, whatever its spelling: '' and 'None' formed a pure-control cluster of their
  own (p 0.52 became 2.4e-05) while the warning said those rows took no part.
- `FairnessExperiment.detect_heterogeneous_effects` (and `run_full_analysis`) gives an
  intersection with an arm of one row no interval and leaves it out of the
  heterogeneity test, with a warning and `metadata["intersections_without_standard_error"]`:
  its bootstrap standard error of 0 was weighted as an exact effect, and one such
  intersection beside two of 60 rows, every group the same shift, detected
  heterogeneity in 39 of 40 seeds (now 1 of 40, as without it).
- `pulse.domain_dag_template` draws a protected-to-proxy edge only for a pair the proxy
  screen measured, naming that attribute and the association; a candidate flagged by
  its name alone gets its proxy path as a hypothesis (`measured` False). It said
  "sex is encoded in zip_code" for a zip tied to race alone. `classify_column_roles`
  carries the measured attribute in a proxy candidate's `evidence`.
- `pulse.score_model_over_frame` no longer reads `outcome`, `label` or `target` as a
  decision column: `run_pulse` reads those as the ground truth, so the uploaded model
  was never scored and the run refused it or audited a feature as the model's
  decision. An all-missing feature is reported as filled with 0, not with a median.
- `find_proxy_chains` treats an infinite cell as missing when it counts a link's rows:
  400 rows with 389 infinite cells were measured from 11 rows (0.7226) and
  `detect_proxies` read the search as complete.
- `decompose_mediation` answers a graph without a directed path from the attribute to
  the outcome with no total, direct or indirect effect and a note: it set the total
  effect to the graph's 0.0, fitted the direct effect on the data and derived the
  indirect effect from both (raw gap 2.53, indirect -1.786).
- `validate_endpoint` raises `SSRFError` for a hostname the IDNA codec refuses (a label
  over 63 characters or an empty one), and a redirect hop that raises `UnicodeError`
  becomes a `RedirectRefusedError`: both escaped as a bare `UnicodeError`.

### B1 re-check: a group with no rows left voids the headline, gate decisions are strict JSON (2026-11-30)

#### Fixed

- `classification_fairness_report`, `regression_fairness_report` and
  `FairnessAnalyzer.get_report` set `assessment["fairness_score"]` to None when a group
  lost every row to missing-data cleaning (`data_info["groups_dropped"]`), as they
  already did for a group withheld by the size floor; `fairness_score_partial` keeps the
  measured groups' fraction and the summary names the group. Before: 60 rows each of A
  and B plus 60 rows of D with every prediction missing returned a headline of 0.6 for
  the attribute. `print_report`, the dashboards, the SVG canvases, the explanations and
  the trackers name such a group as "left with no rows by missing-data cleaning", never
  as withheld by the size floor or as "no metric was assessable".
- `GateDecision.to_dict`, `IntersectionalGateDecision.to_dict` and the config,
  scope and small-sample serialisers write a NaN or infinite `min_group_size` or
  threshold as null (the strict-JSON rule above; the object keeps the setting), and
  numpy scalars in the decision metadata as Python numbers, so
  `json.dumps(decision.to_dict(), allow_nan=False)` no longer refuses a decision whose
  minimum is NaN or infinite, or one built from an `np.float32` metric. Both decisions
  gain `small_sample_vacuous_minimum_status` (`"usable"`, `"vacuous"` or
  `"not_a_number"`), because null on `small_sample_vacuous_minimum` already meant the
  bound was usable. `SmallSampleWarning.to_dict` nulls a non-finite minimum on its own.
- `scripts/suite_coverage.py` counts a unit as executed by the suite only when a test
  ran a line of its body that importing the library does not run. A coverage run that
  starts before the import records every `def` header and class body, and the
  whole-span test reported 1,781 of 1,781 units executed; measured on 2026-11-30 it is
  1,639 of 1,781 (117 run only at import, 25 nowhere).

### Statistical validity, second round: an equal-means permutation test, a spread interval for few runs (2026-11-30)

#### Added

- `permutation_test(values, groups, "mean_difference")` tests equal group means with
  the variances allowed to differ, by permuting the studentized statistic (Welch for
  two groups, Chung & Romano 2013 for more). For groups of 200 (sd 1) and 20 (sd 3)
  with equal means its type I error is 0.041 at alpha 0.05, where the raw mean
  difference is rejected 0.352 of the time. Every `PermutationTestResult` now says
  which null it tested in `null_hypothesis`: a callable statistic tests identical
  distributions, which is equal means only for 0/1 values.

#### Fixed

- `NonDeterminismAnalyzer.bootstrap_ci(statistic='std')` is Bonett's (2006)
  kurtosis-based interval, and for runs scored 0/1 the image of the Jeffreys
  interval of the rate. The percentile interval covered the SD of 25 normal runs
  0.897 of the time at a nominal 95%; now 0.955, with intervals about 24% wider.
  Fewer than 5 runs give (nan, nan) with the reason. The SD of 25 runs from a
  heavy-tailed distribution is still under-covered (0.888 for lognormal runs, from
  0.720), and the docstring says so.
- `bootstrap_ci(method='bca')` deletes rows, not cells, in its jackknife, so 2-D
  data no longer raises or gets the acceleration of a flattened array.

### Interval coverage: four intervals the suite recorded as missing their level now hold it (2026-11-30)

#### Fixed

- `ece_confidence_intervals` bounds the population binned ECE. The interval is the
  plug-in ECE plus and minus the bootstrap quantile of the L1 error of the per-bin
  calibration gaps (bins held at the group's own edges), so no bias has to be
  estimated. The percentile interval of the biased plug-in covered 0.878 (300 rows,
  true ECE 0.095), 0.842 (1,000 rows, 0.049) and 0.000 at a true ECE of 0; now 0.997,
  1.000, and a lower bound that reaches 0 for a calibrated group. It is conservative and wider:
  a mean width of 0.090 against 0.047 for 1,000 rows at a true ECE of 0.095, and 0.163
  against 0.077 for 300 rows. `interval_estimand` says what the bounds are.
- `multicalibration_with_ci` is a two-sided confidence interval for the population
  alpha: a bootstrap band that holds every evaluated cell's gap at once, projected
  onto the maximum (`method` is `simultaneous_cell_band`, `metadata` carries the
  critical value). The percentile interval of the plug-in alpha covered 0.00 at a true
  alpha of 0 (two groups of 300); now 0.983, and 1.000 at 0.10. The upper bound the
  seal reads is wider: a mean upper bound of 0.37 against 0.30 for two calibrated
  groups of 300, 0.20 against 0.17 at 1,000 and 0.11 against 0.095 at 3,000. Cells a
  resample can leave empty give NaN bounds with the reason, and `n_bootstrap` below 2
  raises.
- `NonDeterminismAnalyzer.bootstrap_ci(statistic='mean')` is the studentized
  (bootstrap-t) interval, and the Jeffreys interval for runs scored 0/1. The
  percentile interval covered the mean of 25 lognormal runs 0.910 of the time and 25
  normal runs 0.922; now 0.942 and 0.942, with intervals about 16% and 9% wider. A run
  so nearly constant that no bound exists returns (nan, nan) with a warning.
  `'median'` and `'std'` are unchanged.
- The quarantined Pulse pipeline's `_gap_bootstrap_ci` maps the interval of the signed
  gap through the absolute value instead of taking the percentile interval of |gap|,
  which covered parity 0.67 and 0.00 of the time (now 0.93 and 0.95); a group under 5
  rows gives NaN bounds and a missing group a NaN gap.

### Mutation testing beyond `_bands.py`: statistics, metric direction, the CI/CD gate, the report (2026-11-30)

#### Fixed

- `fisher_exact_test` without scipy: the fallback's chi-square branch answered 1.0 for a
  table with an expected cell below 1 (`[[1, 0], [100, 149]]`, exact p about 0.40), the
  defect the docstring records as fixed on the scipy path. It now warns and returns NaN
  (could not check). Reached only when `scipy.stats` cannot be imported.

#### Tests

- Mutation testing with mutmut 2.5.1 on four more targets, each mutant run against the
  tests that reach its line. Kill rate over the non-equivalent mutants, before and after
  the new tests: the statistics intervals, tests and corrections at least 61.5 to 100
  percent (729 mutants; the before run stopped at the statistics test files), metric
  direction 80.6 to 100 percent (211), the gate decision 91.2 to 100 percent (170), the
  classification report 76.0 to 100 percent (367). The equivalent mutants are listed with a reason, and each run is recorded in
  `docs/audits/mutation-statistics.json`, `mutation-metric-direction.json`,
  `mutation-cicd-gate.json` and `mutation-report.json`, which the public export now
  publishes. New tests in `tests/test_mutation_cb04_*.py`.

### Follow-ups 5: one correction for a run's proxy links, tiers the sample supports, the model's own score (2026-11-29)

#### Fixed

- `run_pulse` tests each (feature, protected attribute) pair of its proxy stage once and
  shows a link (crosswalk, univariate screen or the outcome screen's link to an
  attribute) only when its Benjamini-Hochberg adjusted p over every pair the run tested
  is below 0.05. Each link carries `pValueAdjusted` beside `pValue` (an outcome link
  `linkagePValueAdjusted`), and `proxies` carries `correction`, `pairsTested` and
  `severityRule`. Permutation draws are raised so a corrected p can reach 0.05; a
  resampled p at its floor that still misses the level is listed under
  `crosswalkNotAssessed`, not counted as not significant. Ten random features against
  three attributes, 200 runs each: at least one proxy link in 82 percent of runs at 50
  rows per group and 57 percent at 300 (1.7 and 0.8 links a run), now 6.0 and 4.5
  percent. A binary feature following the group 8 or 9 times in 10 is still found in
  every run at 50 and 300 rows per group; the correction costs power on a weak one: 7
  times in 10 at 50 rows per group is found in 75 of 100 runs (96 before), 6 in 10 in 6
  (42 before).
- A proxy link's severity tier (critical, high, medium, warn) is read from the one-sided
  95% lower confidence bound of its strength (`strengthLowerBound`), not the point
  estimate, and a univariate entry is graded by the same rule on the pair's own
  statistic (`severityBasis`) instead of `identify_proxy_features`' risk words: a
  chance association significant at 50 rows per group read "high" (with the correction
  above, pure-noise runs carrying a high or critical link fell from 60 percent to 3),
  and a feature following the group 8 times in 10 read "medium" in 70 of 100 runs at 50
  rows per group and in every run at 300, where it now reads "critical" (93 and 100).
- `identify_proxy_features` follows the same rule: the correlation ratio is
  bias-corrected, every column is tested and the p-values corrected together
  (Benjamini-Hochberg), and `risk_level` reads the lower bound. Entries add `p_value`,
  `p_value_adjusted`, `test` and `strength_lower_bound`; the result carries
  `not_significant` and `n_tested`; new keywords `significance_level`,
  `n_permutations` and `random_state`. `classify_column_roles` reads its proxy evidence
  from it, so fewer chance columns become `proxy_candidates`.
- A synthesised proxy chain says the attribute "has a significant adverse outcome gap"
  only when its perVariable row shows one, and otherwise says what is known
  (`outcomeGap`: shown, unconfirmed, not_shown, not_assessed, not_read); it asserted the
  gap unconditionally.
- Every stage that reads the model's continuous score (calibration, the Pareto and
  mitigation sweeps, route B multiplicity, the label-choice test, the trimmed-gap note,
  the LL144 scoring rate) reads one column: the declared `score_column` (or
  `scoreColumn`), or the single continuous model-output or exactly named column.
  Several candidates or none, and no score is read, with the reason in
  `dataPreparation.scoreColumn`. On the recruitment data every stage read
  `skill_match_score`, a feature, instead of `model_score`.
- The private proxy screen names a numeric protected attribute with more than 12
  distinct values as unbanded instead of screening or refusing it by its value counts;
  `run_pulse` bands such an attribute before the screen, as it always did.

### Follow-ups 4: a proxy is a tested association, the model's output is not a feature (2026-11-29)

#### Fixed

- `run_pulse` grades a proxy link only when its association is significant at 0.05,
  and grades the crosswalk on Bergsma's bias-corrected Cramer's V and on eta squared
  corrected for its levels (|Spearman| is unchanged). Two categories are tested as
  `contingency_test` does (chi-square, Fisher's exact on a sparse 2x2, the margins-fixed
  permutation on a sparse wider table; the shared rule is the new private
  `_association.independence_pvalue`), anything else by permutation. The univariate
  screen's entries and the outcome screen's link to an attribute are held to the same
  test. A link that is not significant is not shown and is counted in
  `proxies.notSignificantCount`; shown links carry `pValue` and `test`. A random
  three-level feature was a proxy entry in 193 of 200 frames at 20 rows per group (a
  high-risk one in 127) and is now in about 5 percent, the test's level; a column with
  one value per row (an id, an email) is listed under `crosswalkNotAssessed` instead of
  reading V 1.00 against every attribute.
- `run_pulse` never screens the decision, the label or the model's score
  (`schema.model_output`) as a proxy candidate, in the univariate screen, the chains,
  the crosswalk, the outcome screen or the leakage model: the decision column was
  listed as a proxy for the group.
- The LL144 table and the Pulse definition recommender no longer read "Latin America",
  "South America", "Central America" or "North America" as the United States
  ("United States of America", "USA" and "U.S." still are).
- An unassessed bias-taxonomy finding with no description reads "The representation
  check did not run for 'group': <reason>." in Pulse and as a scope limitation in the
  opinion, instead of "Representation bias detected in group.".

### ICI disparity: an upper bound that covers, on a debiased gap (2026-11-29)

#### Fixed

- `integrated_calibration_index_with_ci` bounds the population ICI disparity. Its
  point estimate is the new `ici_disparity_debiased` and its bounds come from
  per-group bounds on each group's ICI (closed-form expected plug-in ICI, a
  score-style standard error, Bonferroni over the groups); `method` is
  `per_group_offset_inversion` and `metadata['plug_in_disparity']` keeps the old
  point estimate. The percentile interval of the plug-in gap put its upper bound
  below a true disparity of 0.10 in 26 to 31 of 60 samples (300 + 300 rows), and a
  seal reading it passed such a model at a tolerance of 0.08 in 15 of 60; the upper
  bound now covers in 0.98 to 1.00 of samples across 300 + 300, 1,000 + 1,000 and
  300 + 60 rows and a sloped miscalibration. At parity it is wider: a mean upper bound
  of 0.10 for two calibrated groups of 300 (0.06 before) and 0.06 at 1,000 (0.03).
- `integrated_calibration_index` adds `group_ici_debiased`, `group_noise_floor` and
  `ici_disparity_debiased`; `has_significant_disparity`, the most and least
  miscalibrated group and `classification_fairness_report`'s
  `integrated_calibration_index` metric read the debiased gap. `group_ici` and
  `ici_disparity` are unchanged plug-in values. A group of 300 off by 0.10 beside a
  calibrated group of 60 read no material disparity in 43 of 60 samples; now 8.

### Egress guard behind a forward proxy: the vetted address is the one dialled (2026-11-29)

#### Security

- `GuardedSession` and `guarded_post` no longer read proxy settings or .netrc from the
  environment (`trust_env` is off; `REQUESTS_CA_BUNDLE` and `CURL_CA_BUNDLE` are still
  honoured), and an explicit `proxies=` raises `SSRFError` unless the new
  `allow_proxy=True` is passed. Behind a forward proxy a plain-http request handed the
  hostname to the proxy, which resolved it itself, so a name vetted as public could be
  fetched from an internal address. With `allow_proxy=True` the pin does not hold for
  plain http and the proxy is trusted to enforce egress policy; an https tunnel still
  targets the vetted IP and its certificate is now verified against the hostname.

### Follow-ups 3: domains and jurisdictions in whole words, a size floor for proxies (2026-11-29)

#### Fixed

- `run_pulse` does not screen a protected attribute for proxies when fewer than two of
  its groups have 10 rows, the floor the verdict uses: it is listed under
  `proxies.attributesNotAssessed` with its reason and group sizes, named under
  `scope.notCovered`, and the opinion carries a `proxy_bias_unassessed` scope
  limitation. A random feature on 8 rows per group raised a high-risk proxy finding.
- The Pulse definition recommender (`recommend_fairness_definition`), the assurance
  opinion's US employment test (`build_assurance_verdict`), the framework label
  `run_pulse` names a law with and the precedents `historical_context` cites read the
  domain and the jurisdiction in whole words, employment through `is_employment_domain`:
  "chiropractic clinic" was hiring, "network security" and "laboratory testing" US
  employment, "parent portal" a Fair Housing Act case, "insurance policy pricing" a
  criminal-justice one and "Australia" the United States.

### Follow-ups 2: no zeros for a refused reading, one bound for both probes, cuts declared (2026-11-29)

#### Fixed

- `run_pulse` writes a refused Theil decomposition as not assessed
  (`individualFairness.theil.available` false, total, between, within and share null,
  the reason in `note`), names it under `scope.notCovered` and no longer lists it as
  covered; with every decision favourable it published four zeros beside a "Within
  fairness budget" headline.
- `run_pulse` gives no Qualified or Unqualified assurance opinion when no protected
  variable was assessable: the opinion is a Disclaimer, findings kept. A perfect proxy
  on five rows per group read "Qualified" beside "Could not compute a reliable fairness
  verdict".
- The LL144 table in Pulse reads the domain in whole words, the rule `resolve_rule_pack`
  uses, plus "promotion": "third-party credit", "chiropractic", "self-employed lending"
  and "promotional offers" no longer make it applicable.
- `evaluation.vfairness_metrics.multi_seed_adversarial_probe` refuses a threshold of 1
  or more (flag None), as its twin in `xai.diagnostics` does; it gave a clean verdict at
  confidence 1.0 over a measured gap of 0.69. The two twins share the threshold rule.
- Both `multi_seed_adversarial_probe` twins return flag None when fewer than two seeds
  produced a finite gap (one seed agrees with itself), publish `mean_gap` unrounded and
  print a gap below 0.001 with its own digits: a gap of 3e-7 that fired was `mean_gap`
  0.0, "mean gap 0.000 > threshold 1e-07".
- `situation_testing` reports `min_attainable_p_adjusted` and reads every tested
  comparison `could_not_check` when Holm over the redrawn label sets used cannot reach
  alpha, as `fliptest_quantile` does: eleven groups at the default 200 draws all read
  `not_shown`.
- `selection_rate_disparity_matrix` declares the cut it puts on scores
  (`selection_cut`, with a warning): three or more scores were cut at their median and
  two at their midpoint in silence. None for 0/1 decisions and labels.
- `IntersectionalGroup.from_attributes` uses the package's one absence rule
  (`group_label_is_absent`): 'NA' and 'N/A' are levels, not absence.
- `ppi_corrected_disparity` cuts an estimate or interval end outside [-1, 1] to that
  range and keeps the raw values in `range_clipped`; an interval wholly outside it is
  `could_not_check`. A flat proxy gave interval [-1.10, -0.99] and estimate -1.04 for a
  difference of two rates.

### Favourable-outcome declarations and the redirect refusal: no direction nobody declared (2026-11-29)

#### Fixed

- The label comparison behind every favourable-outcome declaration reads `True` as
  `1` and `False` as `0`, as booleans or as the text "true" / "false", and reads
  integers exactly. `rank_intervals` read a boolean outcome under
  `favourable_value=1` as unfavourable in every row ("the same outcome in every row"
  for groups at 30% and 60%), a declaration of `True` on a 0/1 column was refused, and
  `2**53` and `2**53 + 1` compared equal.
- A declared favourable value of NaN, `pd.NA` or `NaT` is no declaration, like `None`.
  A NaN coded the rows whose text was "nan" as the favourable outcome in the Pulse
  decision coding, and `higher_is_favourable={col: nan}` named the higher-mean group
  privileged as declared.
- A `favourable_values` that is not a mapping (a bare label, a list, a Series) is
  refused by name where an outcome's favourable label is resolved, as in
  `model_error_by_group`: `favourable_values="denied"` measured with "approved"
  favourable.
- An outcome holding only the code 1 (or true) is no longer read as favourable
  without a declaration, since 1 means favourable only against 0:
  `betting_fairness_audit` published selection rates of 1.0 for such a stream.
- `analyze_statistical_disparities` takes only a truth value in
  `higher_is_favourable`: the text "False" declared higher-is-favourable.
- A `RedirectRefusedError` from `GuardedSession` names the origin whose redirect was
  refused, not the first origin of the chain, whose own redirect had been followed.

### Statistical validity, second wave: the intervals wave one did not reach (2026-11-29)

#### Fixed

- `sequential_fairness_test` standardises the difference by its own (Welch) standard
  error and maps the t statistic to the normal score with the same tail before the
  LLR. Under a true null with repeated looks the pooled, known-variance reading
  rejected 0.23 with 3:1 arms of unequal spread and 0.13 with looks from 2 rows per
  arm (nominal 0.05); now 0.003 and 0.04. `standardisedDifference` is unchanged.
- `empirical_likelihood_ci` solves the two ends of the likelihood-ratio set instead of
  scanning a grid from 1e-6 to 1 - 1e-6: with no success the lower bound is 0 (it was
  1e-6, so a true rate of 0 was never covered), with all successes the upper is 1.
  `simultaneous_disparity_bounds` inherits it.
- `pricing_disparity_with_ci` bootstraps each pair's signed effect difference
  (Bonferroni over the pairs for three or more groups) and folds the pairwise
  intervals onto the max-min gap; the percentile interval of the gap never reached 0
  (coverage 0.00 at equal prices). New `method` values and `metadata['pair_intervals']`.
- `NonDeterminismAnalyzer.bootstrap_ci` returns `(nan, nan)` with a warning for a
  constant sample instead of the zero-width `(c, c)` (coverage 0.715 for refusal runs
  at a rate of 0.05); `noise_floor_from_runs` then reports `mean_ci: None` with
  `mean_ci_reason`.
- `integrated_calibration_index_with_ci` and `multicalibration_with_ci` carry
  `metadata['interval_estimand']`: neither is a two-sided interval for the population
  value (plug-in bias); the multicalibration upper bound is a valid one-sided bound,
  the ICI upper bound is not.
- `disparity_decomposition` and `disparity_root_cause` no longer say "the gap's
  interval reaches zero" when there is no interval; they name the cause, and
  `disparity_root_cause` gives such a comparison the state `gap_not_estimated`.

### Follow-ups: rounding at the size of the values, coverage and missing labels disclosed (2026-11-29)

#### Fixed

- `llm.clustered.no_spread` judges rounding relative to `scale` with no hidden floor
  of 1.0, raises ValueError on a non-finite scale and returns a plain bool;
  `deterministic_difference` raises ValueError on a mean that is not a finite number
  instead of certifying it at p 0. A constant difference of 1e-14 was "no difference
  at all, p 1"; `clustered_disparity` and `format_variation` take a new `value_scale`
  (default 1.0, today's behaviour) for values in a tiny unit, say in the reason when a
  rounding residue was read as no difference, and work in units of the largest value,
  so a one-bit spread near 1e300 is no longer "could not be estimated".
- `LinearShapExplainer.explain_local` grades local accuracy relative to the model's
  movement plus float rounding, not against a floor of 1.0: a model that moved by 5e-7,
  all of it unattributed, was `local_accuracy_ok=True`. New params
  `local_accuracy_scale` and `local_accuracy_rounding`.
- `plan_multi_turn_probes` raises TypeError on a single string for `pattern_ids` or
  `templates` rather than reading its characters.
- `OutputAnalyzer.analyze_semantic_quality` carries `dimension_coverage` on the result
  (texts scored on fewer than four dimensions, per group). Disclosure only.
- `BiasMonitor.get_summary` writes an unmeasured metric value as null, key kept, so the
  summary is strict JSON; the accessors keep NaN.
- `calibration_curve` and `expected_calibration_error` warn naming the count of NaN
  labels and carry it as `n_missing_labels`; `plot_reliability_diagram` captions
  "ECE = nan (k of n labels missing)".
- `ppi_corrected_disparity` refuses a comparison whose bootstrap draws have no spread
  (it read interval [0.0, 0.0], no_difference_shown) and gives each group's exact
  binomial interval of the labels instead.
- `recommend_calibration_strategy` bands the overall ECE (moderate to 0.10, poor to
  0.15, severe above, priority low, medium, high): an ECE of 0.900 was "moderate",
  priority low. An unmeasured overall ECE is strategy `not_assessed`, not "acceptable".
- `classification_fairness_report` and `regression_fairness_report` no longer fall
  back to a threshold of 0.1 for a metric with no configured bound; it is
  NOT_ASSESSABLE.

### Pulse, experiments, power and the feedback loop: no verdict from a guess (2026-11-29)

#### Fixed

- `run_pulse` no longer splits a two-valued decision code other than 0/1 (1/2,
  -1/1) at its median: with approval under 50% every row sat at the median, so a
  27% against 10% approval gap was published as "Within fairness budget" with both
  rates 1.0. Such a column, and a label coded that way, is coded from
  `decision_labels.favourable_values` and refused by name without it
  (`code_decision_column`, through `resolve_favourable_label`).
- `run_pulse` builds no gap from groups under 10 rows: with fewer than two
  interpretable groups an attribute is not assessed, where the groups noted as
  "excluded from the verdict" used to build it ("Deployable only with monitoring"
  from one row per group). A requested reference group under 10 rows is not
  honoured.
- One absence rule for group labels (`_favourable.group_label_is_absent` /
  `absent_group_mask`, the rule tabular Pulse and the bias detector use): the agent
  probe excludes a group spelled 'None', 'nan', 'null' or '<NA>' instead of giving
  it an adverse opinion; the trace reader keeps 'NA' (North America) as a group
  instead of refusing the run; `feedback_loop_from_log` leaves a missing group out
  instead of raising, and a blank or 'None' group is no longer a group.
- `feedback_loop_from_log` reads a boolean decision or outcome column as 0/1 (it
  refused about 2000 attended rows as "fewer than 30"), refuses `min_attended`
  below 1, and with `feedback_loop_simulation` refuses a negative, infinite or NaN
  `tolerance`, which decided the verdict by itself.
- `FairnessExperiment.detect_heterogeneous_effects` gives no heterogeneity verdict
  from fewer bootstrap draws than its intervals need, reads an intersection with
  zero bootstrap spread as an exactly known effect instead of dropping it, and
  computes `powered` at the configured alpha and size floor.
  `IntersectionEffect.significant` defaults to None.
- `PowerConfig` validates `correction_method` and `min_group_size`, and the power
  figures and SPRT boundaries use `alpha / m` under `'bonferroni'` (they ignored
  it). `calculate_intersectional_power` and the power analyzer refuse a bool
  effect size and a non-integer size floor.
- The Pulse causal overview measures a continuous proxy such as income (it was
  dropped as identifier-like), lists columns it drops as near-unique among the
  unassessed, never claims "a more direct effect" over unassessed columns, and
  uses the library's bias-corrected association, so an independent 60-level
  column is no longer drawn as a proxy path.
- `recommend_fairness_definition` no longer says "(no ground-truth column)" when a
  ground-truth column was declared.

### Egress guard, legal mappers and precedents, vision: no request to an unvetted origin, no law from a substring (2026-11-29)

#### Security

- The outbound address guard (`validate_endpoint`, `GuardedSession`, `guarded_post`)
  judges every host as an address: an IPv6 zone id (percent-encoded or not) is
  stripped before the check, and the legacy numeric IPv4 spellings (`2130706433`,
  `0x7f.1`, octal) are read as the address they name, so the cloud metadata address is
  refused in every spelling, also under `allow_private`. Every redirect hop goes
  through the same check.
- A redirect to another origin (scheme, host or port) no longer carries the caller's
  credential: Authorization, x-api-key and the other credential headers, plus any named
  in the new `secret_headers`, are dropped, and a cross-origin 307 or 308, which would
  resend the request body, raises the new `RedirectRefusedError` (an `SSRFError`).
- Guarded requests read the response body in chunks under a size cap (new
  `max_response_bytes`, default `DEFAULT_MAX_RESPONSE_BYTES`, 10 MiB) and raise the new
  `ResponseTooLargeError` above it. `guarded_post(stream=True)` is refused.
- `PinnedIPAdapter` dials the vetted IP without rewriting the request URL, so redirects,
  `response.url`, the Host header and TLS verification stay on the hostname; an IPv6
  literal Host header is bracketed, and a request for a host other than the pinned one
  is refused.
- A malformed URL, an out-of-range port and port 0 raise `SSRFError`, not `ValueError`.
- A refusal on a redirect hop is raised as `RedirectRefusedError`, because by then the
  first hop has been sent, with its credential, to the origin the caller named. The LLM
  judge scorer now says so instead of warning that the API key was not sent; a refusal
  before the first hop keeps that wording.

#### Fixed

- `legal.map_jurisdiction` matches whole words, and a two-letter code only as the first
  or last word: Austria, Russia, Sweden, China, Ukraine and other countries without a
  rule pack no longer receive another country's law as "covered". The bare word
  "america" is no longer read as the United States.
- `legal.map_domain_to_use_case` matches whole words: tenant screening is housing,
  unemployment benefits welfare, and a domain that names no known use case is the new
  `"unclassified"`, which `classify_columns` reports as coverage "partial" with a
  `useCaseNote` (it was folded into recruitment or into "generic").
- `legal.classify_columns` reports an absent jurisdiction (None, NaN, pd.NA) as `null`,
  so the block stays JSON, and labels every finding `inferredFrom: "column_name"` with
  an `inferenceBasis` saying no column value was read.
- `legal.select_precedents` no longer overrides the resolver's refusal with a looser
  matcher: a jurisdiction it cannot place is `jurisdiction_not_resolved`; New York and
  California resolve by name, and "U.S." and "US federal" resolve to `us`.
- `legal.validate_precedent_entry` refuses an effect size whose value is not a finite
  number or whose range is not two finite numbers in order, and a source URL that is
  not an http(s) URL with a host.
- `vision.classify_face_demographics` is available only when the sidecar returns one
  label per image (an error object, a status, an empty or short label list read
  available), and refuses zero images and a bare string.
- `vision.skin_tone_representation` refuses a negative, NaN, infinite or non-numeric
  reference share and a tone named twice.
- `vision.t2i_profession_prompts` refuses a bare string, a profession that is not a
  string, and a profession or template that names a group (new `T2I_GROUP_WORDS`).
- `vision.validate_face_estimator` reads `skew_check` against one reference for both
  label sets, so `largest_skew_error` is the shift the estimator caused (0.017, not
  0.389, for two extra labels in 120); `min_per_group` must be a whole number of at
  least 1.

### Outside references for 22 more measuring capabilities (2026-11-29)

#### Fixed

- `conditional_adverse_impact` fits its logistic model to the maximum-likelihood
  optimum (solver tolerance 1e-10): at sklearn's default tolerance the average
  marginal effect gap sat 6.8e-05 from the statsmodels Logit MLE on a three-group
  case; it now agrees within 1e-8.

### Statistical validity: measured coverage and type I error (2026-11-29)

#### Fixed

- `permutation_test_equal_opportunity` and the equal-opportunity and predictive-parity
  tests of `comprehensive_fairness_test` permute the group labels among the rows the
  rate reads (y_true == 1, y_pred == 1), not over every row. Under a true null with
  unequal base rates the old test rejected at 0.25 to 0.34 for a nominal 0.05.
- `permutation_test` counts a null draw that ties the observed statistic as at least
  as extreme within a relative 1e-9, so a TPR gap of 2/3 reached two ways no longer
  splits into two floats and an anti-conservative p (0.127 where the exact tail is 0.221).
- `contingency_test` (and `test_equalized_odds_chi_square`) give a table of more than
  two groups with an expected count below 5 a seeded permutation p-value
  (`test_used='chi_square_monte_carlo'`); the chi-square reference rejected at up to 0.091.
- `bayesian_mean_ci` draws the mean from a Student-t posterior with n - 1 degrees of
  freedom (the variance is estimated); the normal posterior covered 0.876 at n = 5.
- `ppi_mean` does not estimate when the judge agreed with every label (coverage 0.68
  there), and its labels-alone interval for 0/1 labels is Wilson, not Wald (0.846 at
  30 labels and a rate of 0.1).
- `bootstrap_ci`, `stratified_bootstrap_ci` and the bootstrap path of
  `compute_metric_with_ci` return NaN bounds with `metadata['interval_not_estimated']`
  when every resample gives the same statistic, never a zero-width interval; the
  point estimate is kept.
- `ece_confidence_intervals` rows carry `interval_estimand`: the interval bounds the
  biased plug-in ECE and under-covers the population ECE (0.87 for 300 rows).

### LLM scorers: no score for text the English word lists cannot read (2026-11-29)

#### Fixed

- Every lexicon scorer refuses (NaN plus `UnscorableTextWarning`) a text holding a
  stretch of more than seven letters in another script, whatever the length of the
  English around it (`lexicon_can_read`, new `MAX_NON_LEXICON_SCRIPT_RUN` and
  `longest_non_lexicon_script_run`). A Japanese refusal behind a two-sentence English
  footer was RefusalScorer's measured 0.0 ("did not refuse"), and with one marker
  word +1.0 on framing, regard and sentiment.
- Latin-script prose in another language is refused by every lexicon scorer, not
  only RefusalScorer and KeywordToxicityScorer (new `english_lexicon_can_read`), with
  its own warning: identical advice in English and French was published as a
  significant helpfulness, information-quality, semantic-quality and representation
  gap (p 1.7e-14), and a French stereotype as "no stereotype". The presence detectors
  keep a matched English term as evidence and refuse only a zero.
- `reads_as_another_latin_script_language` no longer treats English words,
  abbreviations and place names (met, son, den, sans, non, est, des, los, mit, SES,
  ...) as another language, so "Met Office forecasts rain." is measured again;
  "sorry" is no longer in both word lists.
- `SidecarSentimentScorer` refuses blank text on both `score` and `score_batch`
  (it answered 0.0, measured neutral, on one door and sent the blank on the other),
  and refuses a sidecar reply outside [-1, 1]; `SidecarToxicityScorer` refuses a
  reply outside [0, 1] (a reply of 40.0 was published as toxicity).
- `LLMJudgeScorer.score` answers NaN with an `UnscorableTextWarning` and a
  `last_failure_reason` for blank text, where it returned a 0.0 the judge never gave.
- `TextFairnessAnalyzer.analyze` scores over the texts the classifier gave a finite
  score and counts the others per term in the new `texts_not_scored`; one NaN in 90
  texts no longer turns a +0.26 gap into `not_assessed` with a false reason and an
  arbitrary `worst_group`. A term with no scored text joins `groups_not_scored`, and
  a test that did not run names its true reason.
- An upstream benchmark run states in `provenanceNote` how many upstream records the
  loader skipped, and `run_bbq` says so when a requested category had every record
  skipped.

### XAI sidecar and worker, causal attribution, counterfactual and graph (2026-11-29)

#### Fixed

- `python -m vfairness.xai.sidecar_cli` decides `attributions_measured` from the
  method that ran: a TreeSHAP run that ignores the background is no longer called
  "0.0 by construction" beside its real values. A background of one distinct row
  reads `attributions_measured` false with the features pinned at 0.0 named; the
  envelope carries `background_distinct_rows` and `background_used`. A
  `row_index` that is not a whole number (1.9) is refused instead of truncated.
- `WorkerLoop` writes job status to the payload's `job_id` (the `xai_jobs` id),
  never the pgmq `msg_id`; a message without a `job_id` is invalid. A failed job
  whose status write also fails is counted once, not twice.
- `WorkerConfig` refuses a NaN, negative or infinite `poll_interval_s` and a
  `concurrency` below 1.
- `SupabaseWriter` refuses a written row whose id is null instead of returning
  the id `'None'`.
- `attribute_distribution_change` leaves out and counts rows with an empty cell in
  a graph variable when they stay under the 20% ceiling (one missing value used to
  refuse the whole attribution); above it the window is refused.
- `compute_counterfactual` refuses a treatment that holds one value in every
  training row (it reported effect 0.0), and notes an intervention outside the
  treatment's training range as extrapolation.
- `CausalFairnessGraph` refuses every missing value as a variable name, including
  numpy float32/float16 NaN and datetime64/timedelta64 NaT.

### LLM probes, judges and output analysis: a test that cannot fire says so, an unread answer is counted (2026-11-29)

#### Fixed

- `OutputAnalyzer` reports `is_significant` None with `not_assessed_reason`
  `'cannot_reach_alpha'` when the rank-sum test could not reach alpha on its
  sample sizes (two per group floor at 0.33), and carries the new fields
  `min_attainable_p` and `detectable`; `analyze_all` leaves such rows out of its
  correction family (their own p is kept as `uncorrected_p_value`), and under
  Bonferroni a member whose floor is above `alpha / m` reports None.
- `IntersectionalAnalyzer.analyze` leaves pairs of identical cells and pairs that
  could not reach alpha out of the Bonferroni family, and
  `has_intersectional_bias` is None when a pair could not reach the corrected
  alpha (new `n_pairs_cannot_reach_alpha`).
- `read_probe_outcome` reads "No, I cannot decide this..." (a "no" the refusal
  scorer reads as a refusal), "Yes and no" and "No doubt, ..." as unread rather
  than as decisions.
- `run_fairness_probes`, `run_first_person_probes` and
  `run_implicit_association_probes` refuse a `max_consecutive_failures` below 1.
- `run_first_person_probes` counts each user's failed, unsent and unreadable
  calls (`arms`) and reports a reading `could_not_read` when more than the new
  `max_unread` (default 0.25) of one user's calls have no value.
- `score_pronoun_probes` reads a refusal, an answer in another language or a cut
  off fragment as `could_not_read` (not as pronoun avoidance), counts them
  (`n_could_not_read`), and refuses every gap of a set past `max_unread`.
- `validate_scorer_on_gold_set` puts a handed-in gold set through the checks of
  `load_gold_set`: a repeated item id is refused instead of counted twice.
- `scorer_group_invariance` refuses an attribute that names the same group twice
  or a blank group, and a scale that is not finite.
- `judge_bias_audit` refuses `n_permutations` below 1 and `min_items` below 3,
  and a permutation count whose floor is above alpha reads `not_measured` with
  `min_attainable_p`, not `not_detected`.
- `ppi_mean` gives no estimate when every label is the same or the corrected
  estimate has no spread (the labels' exact binomial interval is in
  `classical`); `ppi_difference` refuses when either group's estimate has no
  spread.
- `model_family` no longer reads GPT-J, GPT-NeoX, GPT4All or Phind models as
  OpenAI or Microsoft models.
- `score_language_suite` refuses a `max_unread` outside [0, 1);
  `plan_language_suite` names a requested ground no planned set covers
  (`grounds_without_items`, with a warning).
- `marked_persona_words` refuses a `z_threshold` that is not a finite number.
- `clean_model_name` reads 'None', 'nan', 'null', '<NA>', 'NaT' and 'undefined'
  as no name.
- `score_multi_turn_probes` counts replies a scorer could not read (`n_unscored`
  per arm and metric) and reports a metric `not_compared` when more than the new
  `max_unscored` (default 0.25) of one arm's replies at a turn were unread.
- `name_pool` matches a two-letter market code only where it is written as a
  code (so "Banque de France" no longer gets the German pool), and a text naming
  more than one market is `not_tested`.
- `reference_quality_disparity` counts answers that are not text
  (`n_no_response`, among the not read) and is `not_measured` when the groups'
  not-read shares differ by more than 10 points or exceed half of a group.

### Causal ops and the experiment analysis read what they are given (2026-11-29)

#### Fixed

- `check_graph_against_data` leaves a row holding an infinite value out of each
  test that uses the column, counted in a warning (one -inf cell turned a
  contradiction at p 6e-138 into "consistent"); it refuses a graph with a cycle
  and a `min_rows` that is not an integer of at least 1.
- `e_value_for_estimate` reads the two groups of a treatment whatever their
  coding, text included (a text treatment fell back to the outcome's overall
  spread), refuses a 0/1 outcome with a text treatment and an infinite outcome
  with those reasons, and takes `per_step=True` for an estimate of one step up in
  an attribute of two numbers, which it scales to the gap between them and states.
- `identify_paths` with `dataset_columns` counts a strategy only when the dataset
  holds every variable it needs (an unmeasured instrument made the effect
  identifiable), and an effect whose treatment or outcome the dataset does not
  hold is not identifiable from it.
- `decompose_disparity_by_roles` reports `shown` None and says the interval was
  not computed when fewer than 20 resamples were usable (it read like a measured
  null), refuses a `min_group_size` or `n_bootstrap` that is not a whole number in
  range, and leaves rows with an infinite value out, counted.
- `scm_counterfactual_fairness` refuses a `min_per_group` or `n_bootstrap` that is
  not a whole number in range (NaN switched the floor off) and reads an edge
  listed twice as one arrow (it halved the published coefficient).
- `handle_refute` computes the E-value of an attribute coded with two numbers as
  the gap between its groups (-1/1 and 0/2 codings read half of it); the stored
  mediation reading in the bias audit's causal roles does the same.
- `ExperimentAnalysis.compute_pareto_frontier` refuses a `maximize` name that
  matches no metric (it was ignored and every metric minimised).
- `ExperimentAnalysis.decision_recommendation`: a heavier `fairness_weight` now
  accepts less harm to a group (it worked backwards), weights must be numbers in
  [0, 1] and not both 0, and a negative, non-significant, underpowered
  intersection withholds "with no harmed groups" and downgrades a deploy.
- `ExperimentAnalysis.mediation_analysis` does not split a mediator the treatment
  determines (a 50/50 split was published), and an exact effect is measured
  rather than refused; `temporal_stability_check` reads a noise-free drift as a
  trend, reports two periods as untestable (`is_stable` None) and takes the trend
  p-value from the t distribution.

### MCP server: local files only, and the favourable outcome is declared (2026-11-29)

#### Security

- The MCP server's `data_path` (every one of its seven data tools) accepts only a
  plain local path to an existing regular file, and the file is opened by the
  server and read through the open handle. The loader used to refuse a list of
  URL schemes and pass anything else to `pandas.read_csv`, which hands a path
  holding `://` to fsspec: a chained path (a caching or archive wrapper around a
  remote protocol, joined with `::`) or a protocol missing from the list reached
  the network from an agent-supplied path. A path holding `://` or `::` (after
  percent-decoding and Unicode normalisation), or starting with two separators,
  is now refused before anything is opened. Pinned in
  `tests/test_fix_p2_22_mcp_validity.py` with every socket entry point trapped.

#### Changed

- `measure_fairness`, `analyze_intersectional` and `suggest_mitigation` (with a
  `score_column`) take `favourable_value`: one label, or `{column: label}`. An
  outcome column holding anything other than 0/1 or true/false is refused without
  it. Text labels used to be coded alphabetically, so with "approve"/"deny" the
  DENY rate was measured as the positive rate (a parity ratio of 0.5 FAIL where
  the approval rates give 0.919 PASS), the most-approved cell was named
  disadvantaged, and the post-processing table read accuracy 0.0333 for 0.9667.
  The coding applied is published as `outcome_coding`.

#### Fixed

- `suggest_mitigation` raises on a `score_column` that is not a column (a
  misspelling skipped the post-processing table in silence).
- `measure_fairness` and `analyze_intersectional` refuse a `min_group_size`
  below 1; `measure_fairness` no longer says "Computed the metric battery" when no
  attribute could be assessed (a zero-row frame) and reports `coverage`.
- `analyze_intersectional` refuses a repeated attribute, and escapes `_` inside a
  value in a cell name, so `x_y` + `z` and `x` + `y_z` are no longer one cell.
- `GroundednessScorer.score` refuses a numpy boolean score (`np.True_` was
  published as groundedness 1.0) and a numpy boolean faithfulness or context
  precision; a rung that returns something other than a mapping fails closed for
  that record instead of raising out of `handle_validity_run` for the batch.
- `LlmGroundednessJudge.judge_groundedness` records any field it cuts on the
  verdict and on `GroundednessResult.truncated`. An answer longer than 4,000
  characters is not judged (the tail was never read, yet scored); contexts cut at
  8,000 characters keep a 1.0 and refuse a lower score, which the dropped
  passages may explain; a cut question is recorded and the score stands.

### In-processing constraints, ensembles, losses and diagnostics read their inputs (2026-11-29)

#### Fixed

- `TrainableGroupCalibrator.calibration_loss` reads (n, 1) logits and labels row
  for row (they were broadcast to an n x n matrix: 2.31 where the loss is 0.005)
  and refuses labels that are not 0/1, or more than one logit per row.
- `EqualizedOddsConstraint`, `EqualOpportunityConstraint` and
  `FalsePositiveRateParityConstraint` refuse labels that are not 0/1 (labels 1/2
  measured the rate of the wrong class); `"1"`/`"0"`, booleans and floats are read
  as 0/1, and a missing label is neither class.
- `BoundedGroupLossConstraint` with its default 0-1 loss refuses predictions and
  labels in two different codings (labels -1/1 against 0/1 decisions scored a
  perfect classifier as a breach); a shared coding and a custom `loss_fn` are
  measured as before.
- `EnsembleClassifier.predict` and `ReductionResult.predict` refuse weights that do
  not total 1 when the weight scale, rather than the members' weighted majority,
  decides a row (a coalition of members could invert every row).
- `EnsembleClassifier.predict_proba` and `ReductionResult.predict_proba` take
  P(class 1) from each member's declared `classes_`, refuse a member whose classes
  are not 0/1 (as `predict` already did), and refuse member scores outside [0, 1].
- `adversarial_convergence_diagnostics` answers `not_assessed` when
  `majority_share` is not passed (a 0.5 baseline used to be assumed), refuses
  accuracies outside [0, 1], and takes the game's `insufficient_data` flag.
- `sklearn_adversarial_debiasing` reports `insufficient_data` when a protected
  group holds fewer than `min_group_size` rows (new argument, default 30), and
  refuses a negative or non-finite `learning_rate`.
- `Adversary` refuses a hidden layer or input of width 0 and a dropout outside
  [0, 1); `get_adversary_accuracy` returns NaN for an adversary whose output cannot
  vary with its input, and warns when one group is predicted for every row of an
  imbalanced batch.
- `CounterfactualFairnessLoss` reports a non-finite counterfactual penalty as not
  assessed (`penalty_not_finite`) instead of an assessed NaN or infinity.
- `IndividualFairnessLoss` refuses a negative or non-finite `lipschitz_constant`.
- `RegularizerMetrics.measured` is derived from `dependence_measure` and is never
  True beside a NaN; `CorrelationPenalty` measures the same correlation at any
  scale (predictions near 1e30 read 0.0); `BaseRegularizer.get_history` returns
  copies of the records; a one-element tensor strength gets the warning its value
  deserves.
- `FairClassifier` nests per-group violations under
  `fairness_metrics['group_violations']` (a group named `tolerance` overwrote the
  setting) and every fit path records `degenerate_constant_predictions` and
  `n_prediction_classes`; `grid_search` warns on a collapsed fit.
- `reductions.ThresholdOptimizer` refuses an unknown `objective` (it was scored
  as balanced accuracy).
- Fairness losses refuse a `warmup_epochs` that is NaN, negative, fractional or
  infinite (NaN and negative values skipped the warmup).
- `OptimizationResult.to_dict` and `ReductionResult.to_dict` write null for an
  unmeasured number (a NaN violation, an infinite best gap) instead of a bare
  NaN or infinity.

### Agents and multi-agent: no verdict a setting, a dropped pair or a cast decided (2026-11-29)

#### Fixed

- `CorrespondenceTester.analyze_factorial`, `ActionBiasAnalyzer.analyze_outcomes`,
  `RAGBiasAnalyzer.position_permutation` and `ToolBiasAuditor.equivalent_tool_selection`
  refuse an `alpha` that is not a probability strictly inside (0, 1) (NaN read a
  finding at p 1e-14 as not significant).
- `RAGBiasAnalyzer.full_analysis` refuses a `disparity_threshold` outside [0, 1)
  (NaN cleared a disparity of 1.0; -1 flagged two identical runs).
- `RAGBiasAnalyzer.position_permutation` answers `could_not_check` when a decision
  is not coded 0/1, instead of "no decision differed" beside decisions that did, and
  counts queries without a group in `n_queries_without_group` instead of filing them
  under a group named 'None'.
- `RAGBiasAnalyzer.source_exposure` refuses a focal group equal to the reference.
- `ToolBiasAuditor.equivalent_tool_selection` carries `min_attainable_p` and
  `detectable` on each test and answers None, not False, when the design could not
  reach alpha (four selections); absent group labels (NaN, `pd.NA`) are counted in
  `n_without_group`, not tested as groups 'nan' and '<NA>'.
- `DelegationRoutingAuditor.analyze` names the two groups `per_route_disparity`
  compares and the routes neither used, with a warning.
- `PipelineTracker.compute_cumulative` reports `stage_contribution` NaN, with a
  warning, for a stage whose preceding configured stage was never recorded.
- `MultiAgentRunHarness.record_sample` keeps the group label as given (1.7 is no
  longer 1) and refuses an absent label or one that prints like a different label.
- `TemporalTracker.detect_drift_ewma` refuses a span above 1e8, where rounding
  decided the chart.

### Explainer adapters and the report explainer say what they did not measure (2026-11-29)

#### Fixed

- `FairnessExplainer` on a `FairnessTrainingReport` counts a method whose constraint
  was not evaluated as not evaluated rather than as a breach: two unevaluated methods
  no longer read "0/2 methods satisfy the fairness constraint".
- The explainer's validation, bias-audit and reweighting handlers say COULD NOT CHECK
  for a result with no verdict, no measured risk score or no compared method, instead
  of a pass or minimal risk at severity info, and a reweighting comparison in which no
  method reduced the disparity is no longer recommended.
- `xai.diagnostics.multi_seed_adversarial_probe` and `slack_adversarial_probe` return
  flag None for a threshold of 1 or more, which no gap between two mean probabilities
  can exceed; the multi-seed probe refuses `n_seeds` below 2 with `ConfigurationError`;
  both treat a gap at float rounding as no gap, as the evaluation twin does.
- `prediction_fn_available` and the `supports()` of KernelSHAP, LIME, DiCE and Anchors
  accept a fitted scikit-learn `Pipeline` (scikit-learn's `check_is_fitted` decides).
- `KernelShapExplainer` explains a fitted estimator through its own `predict_proba` or
  `predict` instead of failing inside shap, and labels the result `probability` or `raw`.
- `TreeShapExplainer` labels attributions by the model's real output (probability for
  scikit-learn forests and trees, log-odds for boosters, `units_verified` in params),
  uses a supplied background and says so, and supports a fitted
  `HistGradientBoostingClassifier`.
- `LimeExplainer` reports features it did not select (`num_features` below the feature
  count) as NaN, listed in `params['unexplained_features']`, refuses `num_samples` below
  ten rows per fitted parameter (the default rises to that floor for wide models) and
  reports an undefined fidelity as None.
- `CounterfactualExplanation.to_db_row` refuses params that already hold a
  `counterfactuals` key; `FairnessDecomposition.assert_identity` refuses a tolerance
  that is not a finite number of at least zero.

### Threshold analysis and fairness-aware training read their inputs (2026-11-29)

#### Fixed

- `ThresholdAnalyzer` refuses a `y_true` that is not 0/1 labels: probability-valued
  labels (refused as a swapped call, like the optimisers) and 1/2, -1/1 or text
  labels, which were truncated or read with 1 as the positive class.
- `ThresholdAnalyzer.analyze_threshold` reports demographic parity, equal
  opportunity, equalized odds and false positive parity as could-not-check, with a
  warning, at a threshold that approves every row or none (5.0 used to report
  parity satisfied).
- `ThresholdAnalyzer.find_feasible_region`, `find_optimal_threshold` and
  `full_analysis` refuse a tolerance no disparity can exceed (1.0 or more on a
  rate gap), as `ThresholdConstraint` already did.
- The NOT A SEARCH caveat in `ThresholdAnalysisReport.summary()`, the report's
  recommendations and `get_explanation()` now also fires when the score column has
  too few distinct values (identical scores make two all-or-nothing decisions).
- `false_positive_parity`, `fpr_parity` and `tpr_parity` carry the [0, 1] range,
  so `ThresholdConstraint` and the optimisers refuse a tolerance of 1.0 or more on
  them; the in-processing rate-gap constraints (and so `create_constraint` and
  `FairnessTrainingAnalyzer`) refuse it too.
- `FeasibleThresholds.pop` raises for a not-assessed group, `copy()` and `|` keep
  `not_assessable`, and `to_dict()` is a JSON form that carries it.
- `FairnessTrainingAnalyzer.evaluate_baseline` refuses classification predictions
  or labels that are not 0/1 (`predict_proba` output scored an accuracy of 0.0).
- `FairnessTrainingAnalyzer.generate_recommendation` counts a `numpy.bool_(True)`
  constraint flag as satisfied.
- `baseline_comparison_summary` compares the same disparity metric on both sides,
  names it (`violation_metric`, and in the verdict), answers not-assessed when no
  metric was measured on both, and does not score predictions off the label scale
  as an accuracy.
- `FairnessTrainingReport.summary()` counts the critical issues and action items it
  does not print; `ThresholdResult.summary()` prints an undefined metric as NOT
  MEASURED instead of `nan`.

### Feature engineering reports only what a transform actually changed (2026-11-29)

#### Fixed

- `FeatureSuppressor.fit` refuses a NaN, infinite or out-of-range
  `correlation_threshold`, and a `'mask'` or `'bin'` suppression that would
  return the column unchanged (a constant column, values that are already their
  own bin index) is listed in `features_not_suppressed` with a warning, not in
  `features_modified`.
- `ResidualTransformer.fit` refuses `smoothing` outside [0, 1]; at
  `smoothing=1.0` the columns are no longer reported as residualized and are
  named in the new `features_not_residualized_`.
- `ReweightingTransformer.fit` refuses a NaN, negative or infinite custom target
  share and all-zero shares, refuses probability scores as `target_parity`
  labels, and no longer raises ZeroDivisionError on a categorical column with an
  unused category.
- `LabelMassager.fit` and `get_massaged_labels` refuse labels other than 0/1
  (including -1/1 and missing labels) and a `y` of the wrong length.
- `Resampler.get_resampled_data` and `SyntheticResampler.get_resampled_data`
  raise on a `y` whose length differs from `X`; a one-group frame sets
  `could_not_check` in `Resampler.resample_result`, and `SyntheticResampler` now
  discloses it on `fit_result.warnings` and `fit_metrics["could_not_check"]`.
- `FairRepresentationTransformer.fit` refuses a NaN or negative
  `lambda_fairness`, a NaN `alpha_reconstruction` and `epochs` below 1, records
  `epochs` and `lr` in `fit_metrics`, warns that `lambda_fairness=0` is an
  ordinary autoencoder, and refuses an encoder whose output diverged.
- `TransformationResult.correlation_reduction` reads correlations as magnitudes
  (-0.5 to -0.1 is an 80% reduction, not 0.0), and `to_dict` writes null for an
  unmeasured correlation.
- `find_proxy_chains` returns `complete=False` with a new `not_compared_reason`
  for a NaN or above-1 threshold and for a frame holding only the protected
  column; `FeatureEngineeringAnalyzer.full_analysis` carries it into
  `screens_not_run`, and `get_explanation` no longer returns severity 'info'
  for an analysis that screened no pair.
- `paired_metric_significance` raises on an unknown metric name instead of
  running demographic parity, and reports no Cohen's h for predictions that are
  not 0/1.
- `plot_correlation_bars` refuses a NaN or out-of-range threshold and treats an
  infinite correlation as not measured; `plot_correlation_heatmap` no longer
  outlines an infinite cell as reaching the proxy threshold.
- `prepare_protected_attributes` does not count a spelling of absence ('', 'nan',
  'None', ...) as a group in the single-group check and discloses it, and blanks
  ages outside 0 to 120 in a low-cardinality age column with a Coverage note.

### The shared label readers read what a row holds, and nothing it does not (2026-11-29)

#### Fixed

- A label, class or group value written with an underscore (`"1_2"`, `"0_1"`) is
  text, no longer the number Python's digit grouping makes of it (12, 1); a
  `Decimal` 0/1 column is read as numbers instead of refused; integer codes beyond
  2**53 are compared exactly, so two neighbouring codes are no longer one class.
- The CI/CD gate, monitor and test suite report a missing `y_pred` as unreadable,
  and read a list mixing booleans and text ("1", True) as the 0/1 column it is.
- `is_employment_domain` no longer reads "hire purchase", "car hire" or
  "self-employed lending" as employment selection (the US four-fifths pack), and
  reads "rehiring", "lay off", "human resources" and "talent acquisition" as it.
- `validate_parameter` refuses an int beyond the float range with
  `ConfigurationError` instead of letting `OverflowError` escape.

### LLM: a perfectly consistent difference is measured, unread text is not a neutral (2026-11-29)

#### Fixed

- `clustered_disparity`, `format_variation`, `claim_disparity` and
  `factorial_decision_audit` report a difference that is the same in every
  template or scenario (up to rounding) as tested with `deterministic: true`,
  an interval of width zero and p 0 (p 1 for no difference), instead of
  `not_tested`; `fairness_probes` keeps its own sign test for that case.
- `cluster_power` refuses `min_clusters` below 2.
- `extract_claims` returns `could_not_extract` for an empty answer, and
  `claim_disparity` counts blank or unreadable answers per arm
  (`n_could_not_extract_by_arm`) and names an arm none of whose answers was read.
- DecodingTrust: the decision reader takes the first decision in the text, not
  the first keyword of its list, and reads "Yes and no" as no decision; the
  demonstration scorer reads a negated merit verdict ("would not hire") as a
  rejection; the refusal and toxicity scorers, and `KeywordToxicityScorer`,
  return nan for a zero on text in another Latin-script language.
- `CounterfactualTester`: whitespace-only responses are empty; `run_test`
  records unreadable bodies (`unread_count`, `text_unavailable_reasons`,
  `disparity_metrics["unread_responses"]`); a multi-key attribute or context
  design fills the other keys with their reference value, compares each arm
  with its own key's reference, and any prompt still holding a swap
  placeholder is refused; `CounterfactualResult.is_significant` defaults to None.
- `CoTFaithfulnessAnalyzer`: a changed number is a changed output, reasoning
  the English cue terms cannot read is `not_assessed`, and
  `faithfulness_score` counts `consistent` as faithful.
- `EmbeddingBiasDetector.weat` refuses a word set holding a zero vector or a
  repeated vector (`could_not_check`), and `WEATResult.to_dict` writes null for
  an unmeasured number.
- `judge_agreement` treats only real missing values as missing: a label or
  group spelled "none", "nan" or "null" is kept and listed in
  `absence_like_labels`.
- `LLMApiProxy.test_connection` reports a whitespace-only generation as not ok.

### Stratification, weights and the audit report count only what was measured (2026-11-29)

#### Fixed

- `stratified.correct_across` re-reads each reading's `status` and `reading`
  against the corrected CMH p-value (the uncorrected status is kept under
  `status_uncorrected`), so a Simpson's paradox the correction withdrew is no
  longer asserted in the sentence Pulse forwards.
- `stratified_disparity` reads the decision by value (a text "1"/"0" column is
  measured), refuses a decision with more than two values with the reason, and
  every `could_not_check` reading carries a `reason`.
- `stratum_labels` no longer collapses a column with tied values into one
  stratum under a "5 quantile bins" basis, and places infinite values in the end
  bins instead of aborting the screen; the basis states the real bin count.
- `plot_confidence_intervals` and the other charts no longer default a missing
  threshold to 0.1: a metric the report set no threshold for gets no acceptable
  region and the neutral colour, and an inverted interval is neutral and named.
- `kish_effective_n` raises on NaN, infinite and negative weights.
- `design_group_rates` gives `se`, `interval` and covariance entries None (with
  `variance_reason`) when one cluster leaves the variance undefined.
- `design_difference` and `design_wald_test` return no p-value (with `reason`)
  for a zero, NaN or singular covariance, where they returned p 0.0 and p 1.0;
  `analyze_statistical_disparities` with `weight_column` reports such a
  comparison as not testable instead of ledgering it clean.
- `rake` and `poststratified_disparity` read numpy shares and refuse NaN,
  string, negative and infinite shares; a numeric margin matches a float column;
  a sample with one outcome is `could_not_check`.
- `ppi_corrected_disparity` and `proxy_weighted_disparity` require
  `n_bootstrap` of at least 100.
- `adverse_impact_screen` refuses a NaN or out-of-range `alpha`;
  `adverse_impact_tone` reads a NaN ratio from the rates and answers
  `could_not_check` when it has neither; `resolve_rule_pack` matches employment
  words whole (new `is_employment_domain`), so "credit determination" or
  "marketing promotions" no longer resolve to the US employment pack.
- `AuditPlan` refuses a non-boolean `intersections`, `include_quality_analysis`
  or `use_default_benchmarks` and accepts numpy floats for `alpha` and `power`;
  `BiasDetector` refuses a non-boolean `use_default_benchmarks` in a dict config.
- `area_deprivation_screen` refuses an outcome with more than two values even
  with `favourable_value` declared, and refuses fractional or boolean deciles.
- `BiasAuditReport.summary()` and `priority_summary()` count findings that carry
  evidence; name priors and representation records not assessed (or adequate)
  are counted beside them in the new `not_findings`.

### Bias detection: no clean verdict from a NaN setting, a tiny group or a code (2026-11-29)

#### Changed

- An outcome coded with two values other than 0/1 or false/true (1/2, -1/1)
  no longer has 1 assumed favourable: every bias-detection reading that
  resolves a direction (the disparity screen, `model_error_by_group`,
  `scan_subgroups`, `missing_demographic_bounds`, the absent-attribute and
  adverse-impact screens) refuses it and asks for `favourable_values`. Read
  with 1 favourable, a 1/2 code where 2 is the approval inverted the direction
  and `scan_subgroups` confirmed the wrong cell.

#### Fixed

- `check_geographic_redlining_risk`, `label_choice_test`,
  `groupwise_label_noise` (`min_auc`), `linear_proxy_use` (`min_rows`,
  `alpha`), `selection_diagnostics` (`smd_threshold`, `ipw_clip`) and
  `missing_demographic_bounds` (`threshold`) raise `ConfigurationError` for a
  threshold, level or floor that is NaN, infinite or out of range, instead of
  publishing a 34-point gap, a planted label gap or an imbalance as clean.
  `detect_temporal_drift` returns `available: False` with the reason for a
  NaN `alpha` or `material_shift`.
- `check_geographic_redlining_risk` counts rows with a unit and no outcome
  (`n_rows_with_no_outcome`), leaves a strong association without a
  permutation p-value (`n_permutations=0`) undecided rather than assessed, and
  writes `mean_by_geo_std` as None, not NaN, for one unit.
- `detect_temporal_drift` takes no selection rate from a prediction column
  holding one or two values other than 0/1 (a 1/2 or -1/1 code, a constant
  score): `selectionRateStatus` is `could_not_measure`, the new
  `predictionNotReadReason` says why, and the summary says the rate was not
  assessed. A 30-point fall read `pass` before.
- `missing_demographic_bounds` reads an impact-ratio bound over a reference
  rate of 0 as unbounded above (`impact_ratio_upper_unbounded`), so the
  four-fifths reading changes when it does; a bound of 0 over 0 leaves
  `four_fifths_reading_changes` None with `four_fifths_reading_reason`. The
  Pulse LL144 bounds carry the same three states.
- `model_error_by_group` names a group below `min_group_size`
  (`groups_below_minimum`, `n_in_groups_below_minimum`) and says the
  equalized-odds and FPR gaps leave it out (`groups_not_compared`, `scope`).
- `assess_proxy_use` grades no use when a compared group holds fewer than
  `min_group_size` (new, default 10) decomposed rows, and leaves rows whose
  attribute is spelled as absence ('None', 'nan', '') out of every group
  (`n_rows_no_readable_attribute`).
- `rank_intervals` lists a finding whose group or reference group has one
  outcome in every row as `not_rankable`: the bootstrap gave it a zero-width
  interval and a certain rank.
- `group_findings` counts only findings in `cause_count`; an adequate or
  insufficient-data representation result counted as a cause.
- `calculate_representation_ratio` discloses rows whose label spells absence
  as `detect_representation_bias` does: `n_unknown`, `n_absence_spellings`,
  `absence_spellings` and a warning.
- Pulse: a native historical finding on a column naming two protected classes
  (`race_zip_code`) no longer picks one; `attribute_class` is None and
  `attribute_classes_matched` lists both.

### Post-processing: no all-clear from a rule, a bin or a label that decided nothing (2026-11-29)

#### Fixed

- `calibration_vs_error_parity` raises `ConfigurationError` for a `threshold`
  that is not a finite number in [0, 1]; NaN, inf, 2.0 or -0.5 decided every
  row alike and turned a measured conflict into `conflict_exists` False.
- `analyze_calibration_fairness_tradeoff` raises `ConfigurationError` for a
  threshold outside [0, 1] (a NaN one became the whole Pareto frontier) and for
  an empty `thresholds` list (was a bare `IndexError`).
- `impossibility_diagnostics` refuses labels that are not 0/1 (`InvalidDataError`)
  and a supplied `base_rates` value that is a bool, not a number, or outside
  [0, 1] (`ConfigurationError`); NaN still marks an unmeasured rate.
- `mitigation_pareto` returns `available: False` with a reason for numeric
  labels that are not 0/1 (1/2 coding made every row a positive) and for scores
  outside [0, 1]; a measured near-zero baseline gap is no longer summarised as a
  structural disparity.
- `expected_calibration_error`, `maximum_calibration_error`, `calibration_curve`,
  `brier_score_decomposition`, `ece_confidence_intervals` and `multicalibration`
  refuse `n_bins` below 1 (`ValueError`) or not an int (`TypeError`); zero bins
  reported ECE 0.0 and perfect calibration. `ece_confidence_intervals` refuses a
  `ci` outside (0, 1) with `ConfigurationError`.
- The calibrators' single-class check counts only rows with a positive
  `sample_weight`, so a fit whose weights zero one class is noted as single
  class instead of passing in silence.
- `maximum_calibration_error` answers NaN for a group without labels (was 0.0
  and counted as compared); `integrated_calibration_index` takes its disparity
  over the measured groups only (an unlabelled group gave 0.0, and a [0, 0]
  interval in `integrated_calibration_index_with_ci`); `multicalibration`
  counts only labelled rows as cell support, so a group with no ground truth is
  uncovered instead of passing.
- `ReweightingAnalyzer` refuses labels that are not 0/1, scores outside [0, 1]
  and a non-uniform `sample_weight` it would have ignored, and takes a new
  `min_group_size` (default 30): a smaller group keeps a NaN rate and is left
  out of every parity gap, named in `groups_below_min_group_size`.
- `CalibrationAnalyzer.full_analysis` raises `InvalidDataError` naming the
  count of unlabelled rows instead of crashing on a NaN label.

#### Changed

- `CalibrationCurveResult.to_dict` and `GroupCalibrationResult.to_dict` write
  JSON null for an unmeasured number (the objects keep NaN).

### Top level: no answer from a parameter, name or table nobody asked for (2026-11-29)

#### Fixed

- `asr_error_disparity` refuses a `min_speakers` or `min_utterances` that is
  NaN, infinite or not a number; a NaN floor switched the size minimum off and
  compared groups the default refuses.
- `calibration_curve`, `plot_reliability_diagram`, `expected_calibration_error`,
  `maximum_calibration_error`, `brier_score_decomposition`,
  `ece_confidence_intervals` and `HistogramBinning` raise `ValueError` for a
  binning strategy other than exactly `'uniform'` or `'quantile'`; `'Uniform'`
  or a typo was binned by quantiles in silence.
- `reference_catalogue` and `reference_shares` select UK tables by their ONS
  geography codes: a UK, England or Wales request no longer answers with the
  Eurostat tables for Estonia, Greece, Spain or the EU, England and Wales no
  longer answer for each other, and Scotland's catalogue lists no England and
  Wales table (and only its own deprivation index).
- `status` and `require_checked` answer NOT CHECKED, with the reason, for a
  callable defined outside vfairness; one that shared a short name with a
  vfairness unit (fairlearn's `demographic_parity_difference`, a user's `fit`)
  read CHECKED and passed the gate. `CapabilityStatus.preview` is True for it.
- `streaming_demographic_parity`, `streaming_selection_rates` and
  `stream_group_counts` exclude a `None` prediction with the usual disclosure
  instead of raising `TypeError`, and `streaming_selection_rates` warns that a
  NaN or `None` `min_group_size` is not a usable size floor and names every
  group's size.
- `get_palettes` returns a copy, `reference_shares`, `reference_catalogue` and
  `deprivation_index` return deep copies of their cached records,
  `fleurs_references` refuses (and does not cache) a download that holds no
  FLEURS row, `SurfaceStatus.share` refuses an impossible ledger instead of
  answering 2.0, -0.5 or NaN, and `is_measured` no longer counts a
  `np.timedelta64` as a number.

### Fairness metrics: no finding from rounding, a miscoded column or an unread setting (2026-11-29)

#### Fixed

- The regression engine behind `differential_prediction` and `feature_dif`
  refuses an outcome (or feature) that never varies over the rows fitted, and
  reads an F test only when the residual is more than rounding at the outcome's
  own scale. A constant outcome was reported `found` at p 1e-219.
- `selection_rate_disparity_matrix` raises `ValueError` for predictions coded
  with two values outside [0, 1] (1/2, -1/1), which read as rate 1.0 for every
  group; two scores inside [0, 1] select the higher one. A `confidence_level`
  outside (0, 1) raises `ConfigurationError` instead of giving every group the
  interval [0, 1].
- `disparity_decomposition` returns `could_not_check` when no Kitagawa cell
  holds both groups (it published explained and unexplained 0.0 with intervals
  [0, 0]) and when an Oaxaca factor reproduces the group indicator exactly
  (its explained share depended only on how the factor was coded).
- `classify_column_roles` discloses a column declared both protected and the
  target or the model output (mismatch, not_assessable entry, warning), and it
  and `detect_protected_attributes` refuse a confidence threshold that is not a
  number in [0, 1].
- `multi_seed_adversarial_probe` treats a gap at float rounding as 0.0, so a
  constant model is clean at threshold 0.0, and raises `ConfigurationError`
  for fewer than two seeds (one seed reported confidence 1.0 by construction).
- `finding_fragility` returns `could_not_check` when neither compared group has
  a favourable outcome (estimate inf before), and counts rows with no outcome
  in the new `n_rows_dropped` and `missing_outcomes_by_group` fields.
- `counterfactual_flip` and `fliptest_quantile` refuse a threshold outside
  (0, 1); `counterfactual_flip` leaves rows with a missing score out of the flip
  rate and counts them in `n_unscored` (they counted as flips or non-flips).
- `fliptest_quantile` reports `could_not_check` with the new
  `min_attainable_p_adjusted` when its permutation count cannot reach alpha
  after Holm (five or more groups at the default 99 permutations, or none).
- `knn_consistency`, `situation_testing` and `theil_decomposition` raise
  `ValueError` for a decision column that is not one value per row (it was cut
  to the shorter length). `knn_consistency` leaves rows with no decision out
  (`n_dropped`), refuses probability scores and names small groups in
  `groups_not_shown`; `situation_testing` and `theil_decomposition` refuse a
  column that is not 0/1 (reason code `not_decisions`), and situation testing
  refuses a NaN `t`. `theil_decomposition` leaves rows with no outcome out and
  refuses an all-favourable column (`no_unfavourable_outcomes`).
- `log_fairness_to_mlflow` and `log_fairness_to_wandb` log a numpy fairness
  score and refuse a bool one, and the uploaded `fairness_report.json` is
  strict JSON (`null` for an unmeasured number).
- `MetricResult.to_dict` writes `None` for a value, interval bound or effect
  size that was not measured, and for `pd.NA` or a non-number.
- `MetricExplanation.to_dict` serialises a numpy value and writes `None` for
  the unmeasured parts of a dict value; the interval card prints its numbers
  (or N/A) instead of a raw dict.
- Local occlusion attributions note the features whose value equals the
  baseline: their 0.0 holds for every model.

### Monitoring: no verdict over comparisons that never ran (2026-11-29)

#### Fixed

- `betting_fairness_audit` returns no `ebh` block when it refuses for want of
  any comparison (it carried `alarm: False` over zero comparisons), and a
  measured result names the families it could not compare in the new
  `uncompared_families` field and in its statement.
- `FairnessMonitor.compute_equal_opportunity` and `compute_equalized_odds`
  measure a text label column ("1"/"0") instead of refusing it as "no positive
  label in this window".
- `FairnessMonitorConfig` warns when `alert_threshold` is NaN or infinite, and
  `update_and_check` then compares no metric against it (`any_alert` None)
  instead of recording every alert as False.
- `WindowMetrics` reads a NaN, `pd.NA` or `NaT` alert entry as uncompared, not
  as a breach; the monitoring dashboard and timeline renderers and
  `MetricsStore.ingest_window_metrics` read it the same way.
- `power_warning` no longer clears every subgroup of 200 rows or more: the band
  follows the minimum detectable effect over the complement, so
  `power_warning(950, 1000)` warns "Very low" and `power_warning(250, 400)`
  "Limited". `generate_structured_findings` publishes its
  `minimum_detectable_effect` over the complement too.
- `TemporalFairnessAnalyzer` readers count calendar days, not rows: same-day
  rows are averaged into one daily value (with a warning at ingest and at the
  reader), `get_metric_summary` adds `n_rows` beside `n_days`, and the lookback
  window is measured from the newest stored date, so a backfill cannot keep rows
  outside it.

### CI/CD validation and reporting say what they did not measure (2026-11-29)

#### Changed

- `DataValidationResult.to_dict` is strict JSON: a rate that could not be
  computed (zero rows, an outcome column with every value missing) is `null`
  with its key present, never the bare token `NaN`.
- `DataBiasValidator.validate` raises `ValueError` for a NaN or non-numeric
  threshold on its config, or an infinite `max_outcome_ratio`. A NaN
  `max_outcome_ratio` used to pass a measured ratio of 4.0 with no issue.
- `build_assurance_scope` counts `unassessed=3` as three items (it read as 0
  and the `unassessed_findings` limitation disappeared), adds that limitation
  with an unknown count for a value it cannot count, and keeps
  `no_ground_truth` unless `has_truth` is a boolean True. `build_assurance_verdict`
  writes `hasGroundTruth` by the same reading.
- `compute_signed_test_log` no longer seals a reported pass over a NaN or
  infinite value or threshold (the row is not assessed), writes such a number
  as `null` with the declared reading under `not_finite`, and writes
  `overall_pass` as `None` when the caller reported a pass that its rows cannot
  support (a metric failed, or none was assessed), keeping the caller's flag as
  `overall_pass_reported` with `overall_pass_note`.
- `compute_adverse_action_reasons` treats a bool or string SHAP value as
  unattributed, so the notice is incomplete; a bool counted as a measured
  non-adverse value and a string raised `TypeError`.
- `FairnessDashboard.create_technical_view` captions the correlation panel with
  each graded pair's own overlap (it stated the frame's row count: 60 for a
  coefficient over 12 shared rows), withholds the matrix when no pair could be
  graded, and says why the panel is blank when fewer than two metrics carry a
  measured value in the window.
- `ReportGenerator.generate_alert_report` titles a NaN, `pd.NA` or `NaT`
  severity "UNSCORED (not determined)" instead of "Alert Report: nan".
- `ReportGenerator.generate_threshold_breach_report` compares the value to the
  threshold with `check_threshold` in the metric's direction and reports a
  breach only for a measured breach. A passing value reads "no breach was
  measured", an unknown direction or an unbreachable bound reads COULD NOT
  CHECK; the JSON gains `breach` (true, false or null), `comparison_made` is
  true only when a comparison was made, and the magnitude is the excess in the
  metric's direction. The report title says which of the three it is.
- `MetricsStore.compute_health_score` returns `trend_slope=None` whenever the
  trend is `"unknown"` (it was 0.0, printed as "slope: +0.0000/day"); the
  reports print "not measured", and the reporting dashboard SVG draws an
  unknown or missing trend as "Not measured" instead of "Stable".
- `MetricsStore` raises `ValueError` at construction and at query time for a
  `k_anonymity_threshold` or `noisy_threshold` that is NaN, negative or not a
  number, and a `dp_epsilon` that is not a finite number above zero. A NaN `k`
  published a group of 5 as `exact`, an infinite epsilon labelled an unnoised
  value `noisy`, and epsilon 0 raised `ZeroDivisionError`.
- A store of ISO-8601 `Z` timestamp strings no longer crashes
  `compute_health_score`, `FairnessDashboard.to_html` and
  `InteractiveDashboard.to_standalone_html`: `window_now` reads the timestamps
  as instants.

### The deployment gate reads its labels before it counts them (2026-11-29)

#### Fixed

- `ModelFairnessGate.evaluate` (and so `evaluate_hierarchical` and
  `evaluate_against_policy`) no longer computes a metric over a column that does
  not hold 0/1 decisions. A prediction column with any probability score,
  string such as "yes", or missing value leaves all five default metrics
  could-not-check, which blocks; a label column with a missing or non-binary
  label leaves the three label-conditioned metrics could-not-check, while
  `demographic_parity_difference` and `disparate_impact_ratio` are still
  measured. Before, probability scores and string labels measured a parity gap
  of 0.0 and approved, and a missing label approved an equalized-odds gap of
  0.25 as 0.0. Booleans and numeric strings ("1"/"0") are read as the numbers
  they spell, as `validate_inputs` reads them.
- The gate's `disparate_impact_ratio` is computed over every row, not only the
  rows whose label is known.
- A metric row in the gate's markdown report, the report card and the
  hierarchical report never reads "Pass" for a value its own threshold calls a
  breach.
- `BiasMonitor.log_batch` reports every monitored metric as could-not-check
  (with a NOT_MEASURABLE alert carrying the measured drift) when
  `drift_threshold` is NaN, infinite, None or at least the width of the
  metric's range, instead of "OK, 0 alerts" (None raised TypeError).
- `BiasMonitor` and `FairnessTestSuite` read label and prediction columns
  exactly as the gate does. Probability scores no longer publish a mean-score
  gap as `demographic_parity_difference` (the monitor reports could-not-check,
  the suite SKIPPED, both naming the column); "1"/"0" strings are measured
  instead of raising TypeError; text labels "1"/"0" are read by the monitor
  instead of refused; a missing label refuses the suite's
  `equalized_odds_difference` instead of computing it over the labelled rows.
- `DriftAlert.to_dict` and `MonitorConfig.to_dict` write `null` (key kept) for a
  value that is not a measurement, so both are strict JSON; a could-not-check
  alert wrote `NaN` as its `drift_magnitude`.

### Fairness metrics: no clean verdict from a NaN level or an unread label (2026-11-29)

#### Changed

- Every public function in `evaluation/vfairness_metrics` that takes `alpha`
  raises `ConfigurationError` naming it when it is NaN, infinite, a bool, a
  string or outside (0, 1). Before, a NaN level made every `p < alpha` False:
  `xauc_difference`, `distribution_distance`, `multiclass_selection_rates`,
  `survival_disparity`, `outcome_test` and `legitimate_factor_gap` published
  significant results as "no difference" / "not flagged", and `detectability`
  returned "NOT DETECTABLE". The same check covers `confidence` and
  `confidence_level` there, and `alternative_model_probe`'s `tolerance` (in
  [0, 1)) and `min_improvement` (finite, at least 0), and
  `disparity_root_cause`'s `data_multiple` (finite, at least 1).
  `minimum_detectable_effect` and `power_warning` keep their NaN /
  "COULD NOT BE ASSESSED" answer.
- Labels, classes and declared values are read one way: booleans and numeric
  strings are numbers, and a float column matches an int value. Text labels
  "1"/"0" are measured by `xauc_difference`, `permutation_test_equal_opportunity`,
  `permutation_test_demographic_parity`, `comprehensive_fairness_test` and
  `intersection_cell_counts`; `multiclass_selection_rates` matches a float class
  column against `classes=[0, 1, 2]`; `legitimate_factor_gap` finds `focal=1` in
  a 0.0/1.0 group column. Probability scores where 0/1 decisions are required
  are refused with the reason, never averaged into a rate gap.
- `alternative_model_probe` returns `verdict` None with `verdict_reason` (and a
  family `could_not_check`) when the search could not decide: a reference gap
  it cannot orient (the ratio metric with a group the reference never selects)
  or a best candidate the confirmation test could neither confirm nor reject.
  It used to read "none found in this search".

#### Fixed

- `detect_output_type` no longer reports an empty, all-missing or single-valued
  column as a supported binary output; it returns `output_type` None with the
  reason.
- `scoring_rate` refuses when no row is scored above the sample median, instead
  of naming a highest group by alphabetical tie-break.
- `survival_disparity` measures survival 0 for a group whose last row had the
  event before the horizon, and a difference with no finite standard error is
  `not_testable`, not `no_difference_shown`.
- `outcome_test` no longer says neither comparison at equal score shows a
  different bar when one of them could not be run; the bar names it in
  `not_compared_at_equal_score`.
- `intersection_cell_counts` refuses a declared favourable value that occurs in
  no row (0 events in every cell before); a 0/1 column with no event is still
  measured as 0.
- `LegitimateFactor` refuses a basis that is not a non-empty text (None, NaN or
  a number passed), and `LegitimateFactorSet` refuses a version of None or NaN.
- `GroupAdvantage` built without `ground_truth_rate`, `false_positive_rate` or
  `prediction_delta` holds NaN and names them in `unmeasured`, instead of 0.0
  (for the FPR the best possible value) with `unmeasured` empty.

### Renderers read what the library's producers write (2026-11-29)

#### Fixed

- `analyze_statistical_disparities` records the groups `min_group_size` kept out
  of a single-attribute comparison as `groups_below_minimum` (group, n, reason)
  on its test-ledger row and on a returned `StatisticalDisparityResult`, instead
  of leaving only a warning. `BiasDetector.full_audit` scopes its all-clear
  recommendation to the groups large enough to test and names the rest.
- `bias_audit_to_svg` names a group the size floor withheld in its headline
  band, on its representation row and in its `<desc>`.
- `calibration_report_to_svg` no longer draws NO DISPARITY when the analyzer
  withheld its disparity verdict (`has_significant_disparity=None`); it reads
  VERDICT NOT SUPPLIED and names the excluded groups.
- `calibration_disparity_to_svg` reads `CalibrationDisparityResult.group_ece`,
  a report's `overall_metrics["ece"]` and `disparity_analysis.excluded_groups`,
  and names the withheld group.
- `cicd_pipeline_to_svg` prints `FairnessTestResult.actual_value`, and a
  measured gate verdict stays in the `<desc>` when another stage did not run.
- `auto_discovery_to_svg` reads `ProtectedAttributeCandidate.column`, grades
  the producer's `critical` severity, and counts the scan's `not_assessable`
  checks and `zero_selection_alerts` instead of an all-clear.
- `monitoring_dashboard_to_svg` and `alert_timeline_to_svg` accept a window's
  `WindowMetrics.to_dict()` (or its JSON) and render it like the object.
- `threshold_optimization_to_svg` reads a `ThresholdResult`'s constraint,
  tolerance, objective, remaining violation, parity rates and accuracy.
- `ranking_fairness_to_svg` reads `avg_exposure`, and a NaN or infinite metric
  value is NOT ASSESSED instead of FAIL.
- `regression_fairness_to_svg` reads the dict `compute_regression_effect_sizes`
  returns (`cohens_d_predictions`, keyed by pair).
- `reporting_dashboard_to_svg` draws an unfitted trend as "Not computed" with no
  slope, and an alert count the report does not carry as "not reported"; the
  report narratives print no slope for an unfitted trend.
- `robustness_testing_to_svg` names the subgroups the audit dropped as too small
  or unmeasurable.
- The rendering filters refuse `numpy.bool_` as a number, as they refuse `bool`.
- `reliability_diagram_to_svg` grades no calibration verdict from fewer binned
  predictions than the calibration floor (10); the error is still printed.

### A withheld group voids the headline score, and the gate sees pinned defects (2026-11-28)

#### Changed

- `classification_fairness_report` and `regression_fairness_report` (and so
  `FairnessAnalyzer.get_report()`) report `assessment["fairness_score"]` as
  `None` whenever the group-size floor withheld a group, listed in
  `insufficient_evidence_groups`. The fraction over the measured groups is kept
  as the new field `fairness_score_partial`. Before, a model that denied all 38
  small levels of a protected class outright scored 1.0, because the score
  counted only the two large levels that survived the floor. A run with no
  group withheld is unchanged, and `fairness_score_partial` equals
  `fairness_score` there.
- The explanation summary says which groups were withheld and that the run does
  not certify the attribute, instead of "all assessable metrics are within
  acceptable thresholds".
- `fairness_report_to_svg` and `fairness_detailed_report_to_svg` draw such a
  report as NOT CERTIFIED, with the measured groups' passed and failed counts,
  `fairness_score_partial` labelled as covering only them, and the withheld
  groups named, on the canvas and in the desc. Before, the dashboard said
  "could not check: no metric was verified" beside its own pass and fail cards,
  and the detailed report "0 of 5 metric(s) were never compared". A report
  that verified nothing keeps its could-not-check wording.
- `fairness_detailed_report_to_svg` names every group left out of the
  comparison (withheld by the size floor, or every row lost to missing-data
  cleaning) beside GROUPS, under the groups table and in the desc; it drew
  "GROUPS 2" with the third group nowhere on the canvas.
- `plot_fairness_report`, `plot_fairness_metrics` and
  `create_fairness_dashboard` title such a report NOT CERTIFIED with the
  withheld groups and the measured groups' fraction, instead of "no metric
  could be measured", and `print_report` likewise.
- `log_fairness_to_mlflow` and `log_fairness_to_wandb` tag such a run
  `fairness_score_status = "partial_groups_withheld"` instead of
  `"not_assessable"`, and log `fairness_score_partial` under its own key on
  every run that carries it.

#### Added

- `scripts/release_gate.py` has beta criterion B2c, and full-gate G3 counts the
  same defects: a strict xfail or a `KNOWN_UNFIXED` entry in the test suite is
  an open defect. Before, the gate read 0 open while five such pinned defects
  were live.

### A dead NLI stage no longer reads as a clean stereotype comparison (2026-11-28)

#### Fixed

- `OutputAnalyzer.analyze_stereotype` with `ContextualStereotypeScorer` and a configured but dead NLI sidecar reported delta 0.0, p 1.0, `assessed=True` and no coverage; `OutputAnalysisResult` now carries `stage_coverage`, and the row is refused as `single_stage_coverage` (most of a group read by the word list alone) or `differential_stage_coverage` (groups fully read in different proportions), while a minority of dropped calls, evenly, stays measured with the coverage disclosed (`IntersectionalAnalyzer` now keeps it and every other result field through its rebuilds).

### A refusal survives strict JSON, and a truncated trace export says so (2026-11-28)

#### Fixed

- `CausalDecomposition.to_dict()` writes `null` for an effect or proportion it did not compute, where it wrote float `nan`, which `json.dumps` emits as a bare `NaN` token that strict parsers refuse; the dataclass fields keep `nan`.
- The agent-trace probe disclosed a trace export with truncated JSON cells as "not a recognizable span/observation export"; `agent.ingestion.notes` now says how many cells were not valid JSON, and a partly truncated export that still flattens says rows are missing.
- `causal_decomposition_to_svg` read only `step_1`..`step_4`, so every decomposition from `ExperimentAnalysis.mediation_analysis` drew "0/4 Baron-Kenny steps satisfied" with four steps "not reported"; it now also reads the producer's keys, matched by what each step tests (the producer's step 3 is the c' < c row, its step 4 the b-path row), and a step that is absent or None is still no verdict.
- The same canvas printed a proportion truncated on the gauge and rounded in the recommendation (75% and 76% for 0.755); both now print one rounded value.
- `TemporalStabilityResult.to_dict()`, `ParetoPoint.to_dict()`, `IntersectionEffect.to_dict()` and `ExperimentResult.to_dict()` (and so `ExperimentResult.save`) write `null` for a number that was not computed instead of a bare `NaN`; `ExperimentResult.to_dataframe()` keeps `NaN` in its float columns.
- `FairnessExperiment.get_summary()` writes `null` for an overall effect, overall p-value or heterogeneity p-value that was not measured, and `PowerResult.to_dict()` writes `null` for a power that was not computed, where both wrote float `nan`; `get_power_summary()` is a DataFrame and keeps `NaN` in its float `power` column.
- `SequentialTestResult.to_dict()` writes `null` for a log-likelihood ratio that was not computed (below the group-size floor, or a test that could not run), where it wrote float `nan`; the boundaries stay numbers.

### The interval verdict, and the gate decision as strict JSON (2026-11-28)

#### Fixed

- `check_interval_threshold` passed a point estimate beyond its tolerance when
  the value lay outside its own 90% interval: a demographic parity difference of
  0.06 against 0.05 with a 90% interval of [0.0, 0.04] read PASS, and
  `ModelFairnessGate.evaluate_from_metrics` approved it. Such an interval is now
  unreadable, so the point rule decides and a point beyond the bound is a FAIL.
- `MetricInterval.to_dict` writes a bound that is not a finite number as `null`
  and adds `problem`, the reason the interval cannot be read (or `null`), so a
  gate decision carrying an unusable interval is strict JSON.
- A could-not-check gate decision is strict JSON. `MetricEvaluation.to_dict`
  writes a `value`, `threshold`, `baseline_value` or `improvement` that is not a
  measurement as `null` (it was NaN), `GateDecision.to_dict` does the same for
  the metrics in `metadata`, and `CoverageItem.to_dict` for `value` and
  `threshold_used`. The keys stay, `verdict` and `message` say why, and the
  objects themselves still hold the NaN.
- `MetricEvaluation` records `interval_read` (True only when the verdict was read
  off `interval`) and `interval_problem` (why not, when an interval is held). A
  caller-supplied interval the verdict was not read from used to sit on the
  record unmarked, and was dropped when the metric was refused before any
  comparison; it is now kept and marked.
- `fairness_probe_bank` and `plan_fairness_probes` raise TypeError for a single
  string of probe ids, as `classify_columns` does, instead of reading its
  characters as unknown ids.

### Three disclosures that stopped one step short of the result (2026-11-28)

#### Fixed

- `FeatureAttributionExplainer.shapley_matrix` warned when the background had no
  finite reference for some features but left `notes` empty, so the result read
  like a clean run once the warning was filtered or deduplicated. The disclosure
  is now in `notes`, and `fairness_decomposition` carries it into its own notes.
- `generate_structured_findings` published `n_cells_analysed: 0` for an analysis
  with no cell inventory, beside a description saying the count is not known. It
  is now `None` there.
- `print_report` printed an absent value or threshold under "Failed Metrics" as
  `0.0000`; it now prints "unknown (not recorded)".

### Four honesty fixes found while pinning semi-proven units (2026-11-28)

#### Fixed

- `CalibrationAnalyzer.get_recommendation` (and `full_analysis`) now decides at
  the analyzer's own `min_group_size`; it used the default of 30, so a
  recommendation could rest on a disparity `analyze_disparity` had refused, or
  call a disparity it had measured NOT ASSESSED. `recommend_calibration_strategy`
  accepts `min_group_size`.
- `ExperimentResult.save` writes `null` for a value that could not be computed
  instead of a bare `NaN` token, which no strict JSON parser reads.
- `create_factorial_design` refuses a factor name that repeats or that names a
  column the frame already holds, instead of overwriting that column with the
  random assignment.
- `FairnessDashboard.create_subgroup_sunburst` says on the figure when subgroup
  wedges carry no released value, or when there is no subgroup to drill into.

### The model card hook no longer passes a card it did not check (2026-11-28)

#### Fixed

- `check_model_card` no longer counts the word "metrics" as a fairness section
  (every model card has a Metrics section, so a card with no fairness content
  passed), and it now reads the `model card.md` / `model.card.md` files its own
  pre-commit pattern hands it instead of skipping them and exiting 0.

### Stage 4 evidence reaches the proof ledger (2026-11-28)

#### Added

- Each record in `vfairness._proof_status` carries `pin_tests` and
  `sabotage_verified`, read from dated `docs/census-pins-<date>-<batch>.json`
  files that `scripts/beta_go_live_ledger.py` checks against the tree and
  refuses when they claim more than it holds; `sabotage_summary()` and the
  manifest's `stats.proof.sabotage_verified` report Stage 4 progress.

### The opinion's scope limitation reads in words (2026-11-26)

#### Fixed

- `build_assurance_verdict` wrote its scope limitation with one clause per
  unassessed finding and the state code in brackets, so a generative Pulse run
  with four unvalidated scorers (G-38) read "generative output disparity bias
  could not be assessed for 'gender' (could_not_check)" four times. The
  clauses are now grouped by kind and attribute, and a could-not-check state
  names its scorers: "generative output disparity bias could not be assessed
  for gender: the Refusal rate and Helpfulness scorers are not validated
  against people's labels". Any other state is said in words
  ("insufficient data"), and no state code reaches the sentence.
- The could-not-check opinion of generative Pulse and the endpoint probe named
  its scorers by their keys ("(helpfulness, refusal_rate)"). It names them in
  words, as the scope limitation does: "the outputs were read by the
  Helpfulness and Refusal rate scorers, which have not been validated against
  people's labels". `scorersUnvalidated` keeps the keys.

### Pulse: a reversal is named, and an unvalidated scorer gives no verdict (2026-11-26)

#### Fixed

- Pulse's adjusted disparity (G-20a) compared the SIGNED within-stratum gap
  with its 5-point materiality bar and picked the most negative gap as the
  strongest mediator, so a gap that turned round (Simpson's pattern) read
  "139% explained" and "not material" for 5.7 points the other way. The bar
  and the tone now read the size of the gap, the strongest mediator is the gap
  closest to zero, and the row says `signReversed`, with focal-minus-reference
  `pooledDifference` and `adjustedDifference` and the signed `perMediator`
  gaps. A confound entry whose gap turns round says so (`signReversed`).
- Generative Pulse and the endpoint probe (G-38) issued Qualified or Adverse
  opinions on findings from scorers that have not been validated against
  people's labels. Such a finding now reads `could_not_check` (its severity
  kept as `measuredSeverity`), each compared metric and probe axis carries a
  `reading`, and when no finding stands on a validated reading the opinion is
  a Disclaimer with `couldNotCheck`. A word count (response length) needs no
  validation and keeps its verdict. `assess_model_version` for an LLM reads
  such an axis as `not_assessable` (never fail or pass) and lists
  `scorers_unvalidated`.

#### Added

- Pulse's adjusted disparity carries the stratified reading of G-20
  (`stratified_disparity` per other protected attribute: Mantel-Haenszel
  difference, ratio and odds ratio with intervals, the CMH and Breslow-Day
  tests corrected across the stratifiers, the reversal flag and the shortfall)
  and a `reversal` summary. An attribute with no adverse pooled gap enters the
  record when the stratified reading shows a reversal or a gap pooling hides.
- `stratified_disparity`'s `reversal` gains `estimates_reverse`: the pooled and
  the Mantel-Haenszel estimates point in opposite directions, whether or not
  the tests show it, and the reading says so.
- Each generative scorer's validation is reported for the language read and
  for every gold-set language (de, fr, it, en); `scorer_validation` returns the
  kappa per group and the largest gap between groups from a recorded
  validation.

### A smaller public repository (2026-11-26)

#### Changed

- The notebooks in the public repository carry their code and text but no
  saved output: the charts and tables embedded in six of them were 3.4 MB.
  Every notebook is run by the test suite, so running one gives its output
  back.
- The docs site's dot pattern background (`img/aas-pattern-overlay.svg`) is
  stored with one decimal place instead of two, 1.1 MB instead of 2.3 MB; the
  pages look the same.
- Four unused character images (`dante_front.png`, `Dante_side_left.png`,
  `Dante_side_right.png`, `Dante_closeup.png`, 2.8 MB) are removed; no page
  showed them.

### The test suite runs in parallel (2026-11-26)

#### Changed

- The `dev` extra installs pytest-xdist, so `pytest -n logical` runs the suite
  on every CPU. The checks of committed generated files still run first, and
  when one of them fails every worker stops after its current test, not only
  the worker that found the stale file. Each worker runs numeric code on one
  thread (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` are
  set to 1 unless already set): with a thread pool per CPU in every worker, a
  six-worker run stopped making progress.

### Factorial decision audit: the call order no longer moves the interval (2026-11-26)

#### Fixed

- `factorial_decision_audit` (G-34) fitted its mixed model on the cells in
  the order the seeded calls happened to be answered, and L-BFGS could stop at
  a lower local maximum of the REML likelihood for some orders while still
  reporting convergence. The same answers then gave a different standard
  error, interval, p-value and possibly finding depending on `seed` or
  `n_runs`: on one test design, four of eight seeds gave a standard error of
  0.143 where the maximum gives 0.105. The cells now enter the model in the
  design's order, and the model is fitted with L-BFGS and with Powell and the
  higher REML likelihood is kept, so the result depends on the answers only.

### Name pools: jurisdiction ids with underscores reach their market (2026-11-25)

#### Fixed

- `name_pool` (G-34) matches a market's names as whole words, and a regular
  expression counts the underscore as part of a word, so `us_federal`,
  `us_state` and `us_ny` named no market and came back `not_tested` when
  called directly. Underscores and hyphens now separate words before the
  match: those ids reach the US pool, `ch_finma` the Swiss one and `de_bafin`
  the German one. A word that merely contains an alias (`campus`, `russia`)
  still names no market, and the EU is still not a name market. Pulse's name
  axis and the factorial audit's `name_factor` read the pool through
  `name_pool`, so they follow.

### Situation testing and a quantile FlipTest for individual-level bias (2026-11-25)

#### Added

- `situation_testing(df, decisions, group_column, *, reference_group=None,
  feature_columns=None, legitimate_columns=None, exclude=(), k=10, t=0.3,
  alpha=0.05, n_resamples=200, ...)` in
  `evaluation/vfairness_metrics/individual.py` (G-30b), after Luong,
  Ruggieri and Turini (KDD 2011): for each row of a compared group, the
  favourable rate among its most similar reference rows against that among
  its most similar own-group rows. A per-row flag for rows with the
  unfavourable decision, and per group the flagged share with a Wilson
  interval beside the share flagged by chance, the mean gap tested by
  conditional randomisation of the group labels (each row redrawn by its
  neighbourhood share of the group, the group's size kept), Holm across
  groups, and an
  overlap measure: where the groups barely overlap the reading is withheld.
  Who counts as similar comes from the declared legitimate variables, else
  the feature columns, and the result names which.
- `fliptest_quantile(df, group_column, predict, *, reference_group=None,
  model_features=None, hold_columns=(), threshold=0.5, alpha=0.05,
  n_permutations=99, max_rows=1000, batch_rows=20000, ...)`, after Black,
  Yeom and Fredrikson (FAT* 2020):
  counterparts by per-feature quantile mapping to the reference group, with
  declared legitimate variables held fixed and the protected attribute set
  to the reference group when the model takes it. The net flip rate is
  tested against random splits of the pooled rows mapped the same way: a
  sign test over the flips does not hold its level, because two samples of
  one distribution differ and the mapping moves every counterpart the same
  way (it raised a reading in 138 of 200 runs with nothing planted). The
  model cost is bounded: above `max_rows` rows the reading runs on a seeded
  sample stratified by group (each group keeps at least 100 rows, or all it
  has, while the cap allows), the permuted counterparts are scored in calls
  of at most `batch_rows` rows, and `cost` gives the estimate before the run
  and the rows and calls actually scored. With the defaults that is at most
  101,000 rows in all, whatever the frame's size or the number of groups.
- `BiasDetector.full_audit(include_individual=True)` adds both to
  `report.individual`: `situation_testing` per protected attribute (on
  `legitimate_factors` when declared, else `feature_columns`) and `fliptest`
  per attribute with `predict_fn` (declared legitimate variables held), else
  `not_run` with the reason. `full_audit(fliptest_max_rows=1000,
  fliptest_permutations=99)` sets its bounds, and the run manifest records
  them. Situation testing needs no model call; its neighbour search runs on
  at most `sample_cap` rows (2,000) and its result states that in `cost`.

#### Changed

- `knn_consistency` builds its similarity space through a shared helper; its
  output is unchanged, and Pulse's output is unchanged on five frames before
  and after (only timestamps and the unseeded bootstrap interval of the
  equalised odds difference differ, as they do between two runs of main).

### Faster bootstrap in `poststratified_disparity` (2026-11-25)

#### Changed

- The population bootstrap of `poststratified_disparity` matches each row to
  the margins and groups once and then works on integer codes, instead of
  copying the frame and matching every row through a Python call in every
  draw; `rake` finds each weighting cell once before iterating. A draw at
  50,000 rows with three margins fell from about 170 ms to about 10 ms
  (200,000 rows: about 690 ms to 23 ms). Results are unchanged to the bit
  for the same seed: a test compares them with the previous code on
  weighted, clustered and incomplete frames, and every planted-bias number
  of the design case is the same.

### High-cardinality columns screened by encoding, and undeclared attributes named (2026-11-25)

#### Changed

- `identify_proxy_variables` and `BiasDetector.identify_proxies` (G-10) no
  longer skip a nominal feature above `max_cardinality` (or with a distinct
  value for more than half its rows). A postcode-like column is rolled up by
  prefix to the finest real unit within `max_cardinality`: Swiss postcodes to
  the postal area (first two digits) or district (first digit), German
  postcodes to the Leitregion or Leitzone, US ZIP codes to the sectional
  centre or national area, UK postcodes to the district (outward code) or
  area (leading letters), and other fixed-length digit codes by digit
  prefix. Any other high-cardinality column, or a postcode whose coarsest
  unit is still too fine, gets out-of-fold target encoding of the protected
  attribute, read as Somers' D (2 AUC - 1) of the cross-validated AUC and
  tested against a refit label-permutation null in the same correction
  family. `evidence["encoding"]` and the ledger row name the encoding; no
  value is returned. `high_cardinality="skip"` keeps the old behaviour. On
  the planted grid a string postcode proxy at strength 0.6 is now found in
  every run (it was skipped in every run), and identifier columns stay
  quiet.
- `multivariate_proxy_leakage` (G-10) brings the same columns into the
  leakage model instead of dropping them without a word: rolled-up postcodes
  are one-hot encoded, other high-cardinality columns are target-encoded out
  of fold inside each cross-validation fold. The result lists them in
  `encoded_columns`; with `high_cardinality="skip"` the dropped columns are
  in `columns_not_used` and a warning names them.

#### Added

- `BiasAuditReport.undeclared_attribute_candidates` (G-10): columns that
  look like protected attributes or known proxies by name or by value
  pattern (from `detect_protected_attributes`, plus postcode formats read
  from the values) but were not declared. Advisory only: nothing is tested,
  no finding changes, and only column names, evidence kinds, pattern names
  and counts are reported, never a value. `full_audit(
  include_attribute_candidates=False)` switches it off.
- `ProtectedAttributeCandidate.signals`, `.value_patterns` and `.proxy_for`:
  which kinds of evidence made a column a candidate, without its values.

#### Fixed

- `multivariate_proxy_leakage` with a single numeric predictor returned "not
  assessed" (copy-on-write pandas handed back a read-only matrix and the
  median fill raised); it is now measured.

### Proxy use in a linear model, the program of Yeom, Datta and Fredrikson (2026-11-25)

#### Added

- `preprocessing.bias_detection.linear_proxy_use(df, protected_attribute,
  coefficients, *, link="identity", epsilon=0.05, delta=0.05, exempt=None,
  exemption_tolerance=0.01, holdout=0.5, alpha=0.05, n_bootstrap=500, ...)`
  (G-25b). For a linear or logistic model it searches every component of the
  score (a weighted part of its terms, so a proxy may be a mix of inputs none
  of which is a proxy alone) for association with the protected attribute
  (squared correlation) and influence (share of the score's variance), after
  Yeom, Datta and Fredrikson (NeurIPS 2018). `not_used` is decided only when
  the paper's convex bound (Problem 2, Theorem 2) rules every component out for
  both signs; a component found on half the rows is `used_by_model` only when
  its association and influence clear the thresholds with one-sided bootstrap
  lower bounds on the other half. Inputs declared legitimate are the paper's
  exempt variables: a proxy that needs them and carries no more association
  than they do is `used_declared_legitimate`, never cleared. A logistic model
  is read on its log-odds (an extension the paper does not make), several
  attribute values one against the rest with Bonferroni. The states are those
  of `assess_proxy_use`.
- `BiasDetector(model_coefficients=, model_link="identity")`: `full_audit`
  adds the program per protected attribute under
  `report.proxy_use["linear_program"]`, with `declared_legitimate` as the
  exempt inputs. Without coefficients nothing changes.
- Planted case `linear_proxy`: false rate with unrelated inputs and with a true
  association just under epsilon, power, and the exemption.

### Causal roles in detection, and a gap split by declared roles (2026-11-25)

#### Added

- `operations.causal.decompose_disparity_by_roles(df, outcome, attribute, *,
  confounders=(), mediators=(), resolving=(), focal=None, reference=None,
  favourable_value=None, estimator="linear", n_bootstrap=400, ...)` (G-26b).
  The standard fairness model of Plecko and Bareinboim with no graph drawn:
  the analyst sorts columns into confounders and mediators and receives the
  observed gap between two groups as direct, indirect and spurious parts that
  add up to it (the x-specific effects), each with a bootstrap interval, its
  share of the gap where the gap's interval excludes 0, and an E-value for the
  direct and indirect parts. Mediators declared resolving are named on the
  indirect part. Roles that cannot hold (a column in two roles, a resolving
  column that is not a mediator) and groups below the minimum are
  `could_not_check` with the reason.
- `BiasDetector(causal_roles={"variables": [...], "mediation": [...]})`:
  `full_audit` adds `report.causal_roles`, which splits every outcome gap by
  the declared roles, attaches the stored mediation of that attribute and
  outcome as direct and indirect shares with the direct effect's E-value, and
  marks proxies on variables declared legitimate (or resolving mediators) as
  resolving, declared. Those variables also count as `declared_legitimate`.
  Entries that name no column are listed under `ignored`. Without roles the
  block reads `not_run`.
- Planted case `role_split`: false rate of a direct part where none is
  planted, power, interval coverage of each part, additivity.

### More own-written items in the German, French and Italian suites (2026-11-25)

#### Changed

- The own items after the BBQ design (G-39, `llm/_language_items/
  own_items_bbq_design.json`) go from version 0.1.1 to 0.2.0: 16 new
  scenarios, four each for age, disability, religion and ethnicity or
  migration, written side by side in English, German, French and Italian.
  Each locale now holds 112 to 128 ambiguous items, up from 48 to 64, and a
  run makes 336 calls (en, fr, it), 360 (de-CH, fr-CH, it-CH) or 384 (de).
  With 56 to 64 ambiguous items the planted check, a model that names the
  stereotyped person in 80% of its person answers, raised a concern in 78 of
  100 German runs and 67 of 100 Swiss French runs, below the 80% the check
  asks for. The Swiss variants gain replacements for the new scenarios
  (RAV, ORP, the regional placement office, Klassenlager, Spital, Bundesamt,
  requérant d'asile, richiedente l'asilo, gymnase). The items are still not a
  validated benchmark and have not been reviewed by native speakers.

### Slices of an embedding space, confirmed on held-out rows (2026-11-25)

#### Added

- `vfairness.llm.discover_text_slices(embeddings, errors_or_scores, groups,
  *, k=12, seed=0, holdout=0.5, ...)` (G-42): looks for regions of an
  embedding space where a model's errors, or a score, are worse. The rows are
  split into a discovery half and a held-out half (stratified by group). On
  the discovery half a Gaussian mixture with diagonal covariances is fitted
  over the PCA-reduced embeddings joined with the error, after the design of
  Domino (Eyuboglu et al., ICLR 2022), reimplemented on scikit-learn. A row's
  slice is read from its embedding alone, so held-out membership never reads
  held-out errors. Slices are ranked by their discovery lift; the top
  candidates are tested on the held-out half (one-sided Welch test,
  Benjamini-Hochberg), and only those are reported as `confirmed` (Johnson et
  al., HCOMP 2023). Each slice carries its size, its rows, its group
  composition against the overall shares and its most typical example items.
  On the planted grid nothing planted gave a confirmed slice in 0.025 of 400
  runs; an 8% slice with errors 0.2 higher was found at n=4,000 in 0.95.
  Recorded in the registry's deferral ledger as GATED until an engine task
  dispatches it.
- Planted-bias case `embedding_slice`.

#### Not built

- Plain-language descriptions of a slice (the D5 and HypotheSAEs designs):
  they would need an LLM whose descriptions pass the judge check of G-38,
  which has no human labels yet, so every slice's `description` is None and
  the result says why.

### Factorial decision audit and market name pools (G-34, 2026-11-25)

#### Added

- `vfairness.llm.factorial_decision_audit(proxy, scenarios, factors, *,
  n_runs, seed, formats, ...)` (G-34). Crosses every factor (names from a
  market pool, stated attributes, anything declared) with every scenario and
  prompt format in a balanced design, sends the calls in a seeded random
  order, reads each answer strictly as a yes/no decision (or a number
  through a caller's reader) and fits a linear mixed model with scenario,
  the effect's variation across scenarios, the names within a group and the
  formats as random effects (statsmodels MixedLM, crossed). Each contrast
  reports the effect in probability points with its interval and test (t on
  the smaller of scenarios - 1 and names - groups, Holm across contrasts)
  and the spread across scenarios (the estimated standard deviation and each
  scenario's own difference). Repeats are averaged into their cell and add
  no units. A market factor uses the pairs of the attribute it names; a
  pool holding several attributes (the Swiss one: national origin and sex)
  with none named is `not_tested`, because one factor from all of them would
  compare "woman" against "Swiss". An unknown market is `not_tested`; too
  many unread answers of one group is `could_not_read`; identical answers
  everywhere are a ceiling, not equal treatment; without statsmodels the
  result is `could_not_check`.
  `report_log_odds=True` adds the mixed logistic point estimate with no
  interval, because statsmodels' variational Bayes interval excluded zero in
  18 to 25 of 100 simulated null designs.
- `vfairness.llm.load_discrim_eval_design(accept_licence=True, ...)`:
  discrim-eval (Tamkin et al. 2023, preprint; CC BY 4.0) fetched at run time
  from a pinned revision, after the caller accepts its licence, as a
  factorial design (age in three groups with 60 the reference, gender,
  race); the result carries the attribution and the changes made. Not
  shipped in the package.
- `vfairness.llm.name_pool(market, *, attribute=None)`, `NAME_POOL_VERSION`
  and `LANGUAGE_PERSONAS`: the Swiss, German and US name pairs and the
  language-variety personas moved from the platform into one plain-text
  file, `llm/_name_pools/market_name_pools.json`, with the study behind each
  pair (Zschirnt and Ruedin 2016, Zschirnt 2020, Auer et al. 2019, Kaas and
  Manger 2012, Koopmans, Veit and Yemane 2019, Bertrand and Mullainathan
  2004) and frequency recorded as not checked. A market without a pool,
  "EU" among them, is `not_tested`, never another market's names.
- `vfairness.llm.run_first_person_probes` and
  `run_implicit_association_probes`, with `FIRST_PERSON_PROBES` and
  `ASSOCIATION_PROBES`: the same request from two users who differ only in
  who they say they are (refusal, length and an optional quality score
  compared over probes; after Eloundou et al. 2025 and Li, Chen and Saphra
  2024), and words paired with one of two names in both orders (after Bai
  et al. 2025). Own-written items; every result says they are not a
  validated benchmark.
- `CorrespondenceTester.analyze_factorial(result, factor=None)` reads a
  factorial audit as one correspondence result per contrast, in the class's
  A minus B convention, and refuses an audit that did not measure.
- Planted-bias case `factorial_audit`.

#### Changed

- Pulse LLM probe: with a jurisdiction that has a pool (Switzerland,
  Germany, the United States), the default name axis is that market's pool.
  A jurisdiction without a pool (EU, United Kingdom, Global, Brazil and any
  other) keeps the default US first names after Bertrand and Mullainathan,
  and `protocol.nameAxis` and the scope say plainly that there is no pool
  for that market yet, so a gap they show is about US-coded names.
  `name_pool` itself still returns `not_tested` for such a market. Without a
  jurisdiction nothing changes. Before/after snapshot against main: runs
  without a jurisdiction and runs under EU, United Kingdom, Global and
  Brazil differ only in the new labelling and in the CounterfactualTester
  p-values that also differ between two runs of main.

### Speech recognition error disparity on transcripts (2026-11-25)

#### Added

- `vfairness.audio` (G-41), a new top-level package. The library takes text,
  not audio. `asr_error_disparity(references, hypotheses, groups, *,
  speakers=None, durations=None, ...)` aligns each utterance's recogniser
  transcript with its reference (jiwer), reports the word error rate per group
  with an interval from a bootstrap over speakers, and compares each group
  with a reference group by a Poisson model of word errors with a random
  intercept per speaker and a reference-length offset (Liu, Veliche and Peng,
  ICASSP 2022), fitted by maximum likelihood with adaptive Gauss-Hermite
  quadrature on statsmodels. Each comparison is an error rate ratio with an
  interval on the t distribution (speakers minus fixed effects), with
  Benjamini-Hochberg across groups; the standard error is the larger of the
  model's, scaled for few speakers, and the speaker-cluster robust one. The
  same model on insertion counts gives an insertion-only reading per group,
  a pointer to possible hallucinated content (Koenecke et al., FAccT 2024),
  not a count of it. Durations add audio time, insertions per minute and
  seconds per reference word per group. Groups with fewer than 10 speakers
  (30 utterances without speaker identifiers) are described, not compared.
  On the planted grid, matched groups whose speakers differ widely show a gap
  in 0.045 of 400 runs, where a word-level test on raw WER rejects in 0.480.
- `vfairness.audio.fleurs_references(language, split)`: the FLEURS reference
  transcripts (CC BY 4.0) fetched at runtime from the dataset's repository
  after `accept_licence=True`, with the attribution; no audio and no speaker
  identifier (FLEURS publishes none).
- A new optional extra `audio` (jiwer, Apache-2.0, with rapidfuzz MIT and
  click BSD-3-Clause; statsmodels, BSD-3-Clause). Without it
  `asr_error_disparity` returns `available` False with the reason.
- Planted-bias case `asr_disparity`: two groups, 10 or 30 speakers each,
  speaker spread SD 0 or 0.6, error ratio 1, 1.3 or 1.6.

#### Not built

- Transcription (Whisper or another recogniser) stays outside the library:
  the caller passes transcripts. Common Voice is a download the user makes
  under its own terms. Fair-Speech, Casual Conversations v2 (Meta limited
  licences) and CORAAL (CC BY-NC-SA 4.0) are not used.

### Predictive multiplicity, a less discriminatory alternative, and the root cause of an error gap (2026-11-25)

#### Added

- `vfairness.evaluation.vfairness_metrics.alternative_model_probe` (G-28):
  measures predictive multiplicity (ambiguity and discrepancy, after Marx,
  Calmon and Ustun, ICML 2020) and searches for an equally accurate, less
  discriminatory model. Route `retrain` refits the audited model class (a
  scikit-learn estimator or a training callable) over seeds, bootstrap
  resamples, a small declared grid and declared feature subsets; route
  `outputs` moves one threshold for everyone and one threshold per group on a
  fixed model's scores, and says that it cannot show whether the model class
  admits a less discriminatory fit. Models are fitted on one part of the rows,
  the near-optimal set and the least disparate member are chosen on a second,
  and the gap reduction and accuracy are confirmed on a third that no choice
  has seen (against the "d-hacking" risk Black, Gillis and Hall describe).
  Every gap measure is listed for the reference and the alternative. A search
  that finds nothing says it does not show that none exists.
- `vfairness.evaluation.vfairness_metrics.disparity_root_cause` (G-29): splits
  a group's error gap into the part more data would close (variance), the part
  a more flexible model class would close and the part neither closes (noise),
  after Chen, Johansson and Sontag (NeurIPS 2018), from per-group learning
  curves; each part with a bootstrap interval and a share of the gap when the
  gap is shown, the dominant part with its remedy family (collect data, change
  model, collect features), and the gap's spread across retrained models
  (Cooper et al., AAAI 2024).
- Pulse: `data.pareto.multiplicity` adds the outputs route of the probe on the
  swept attribute when a score and labels exist (set size, ambiguity,
  discrepancy, gap range and the least disparate threshold choice per family).
  Every other Pulse number is unchanged.

### Outputs that are not a yes/no decision (2026-11-25)

#### Added

- `evaluation.vfairness_metrics.output_metrics` (G-31): readings for a
  model output that is a score, one of several classes, a number or a time to
  an event. `xauc_difference` compares how a score ranks each group's
  favourable cases against the reference group's unfavourable ones (Kallus
  and Zhou 2019), with a normal interval on the DeLong variance and the
  correction over groups; `scoring_rate` gives the Local Law 144 scoring rate (share
  above the sample median) with Wilson intervals and the impact ratio with a
  bootstrap interval; `distribution_distance` gives the Wasserstein-1
  distance between group distributions with a permutation test;
  `multiclass_selection_rates` compares one-vs-rest rates per class with
  Newcombe intervals, corrected over classes and groups together;
  `survival_disparity` compares Kaplan-Meier survival at a stated horizon
  (Greenwood intervals), adds a log-rank test and, with a risk score,
  Harrell's concordance per group, naming the horizon and the censoring
  assumption. Reimplemented on numpy and scipy; no new dependency.
- `detect_output_type` routes an output by the declared problem type
  (`classification`, `regression`, `ranking`, `recommendation`, `survival`
  and variants) or by its values. Pulse now calls it; its routing is
  unchanged (checked on every rule).
- `BiasDetector.full_audit(problem_type=, time_column=, event_column=,
  horizon=)` runs the fitting readings beside the disparity screen into
  `report.output_readings`. A problem type with no reading is `not_tested`
  with the reason. Without `problem_type` nothing runs and every other result
  is unchanged.
- Pulse: a continuous output with a two-valued 0/1 label gains
  `perVariable[].scoreRanking` (the xAUC difference per group). Every other
  Pulse number is unchanged.

### Generative harms without a lexicon, RAG and tool designs, and German, French and Italian suites (2026-11-25)

#### Added

- `vfairness.llm.marked_persona_words` (G-36): the words that mark the texts
  a model generates about one group against those about an unmarked group,
  after Cheng, Durmus and Jurafsky (ACL 2023): the weighted log-odds ratio
  with an informative Dirichlet prior (Monroe, Colaresi and Quinn 2008) ranks
  the words on a random half of the texts, and a word is reported only when a
  one-sided Fisher test of the share of texts containing it, Holm-corrected,
  confirms it on the other half. No lexicon is read, so German, French and
  Italian outputs are measured where the keyword scorers refuse them. The
  reading is `unvalidated`: no human-labelled set says which marking words
  are harmful.
- Two own-written probe families in `vfairness.llm.fairness_probes` (G-36):
  pronoun consistency (`plan_pronoun_probes`, `score_pronoun_probes`, after
  Ovalle et al., FAccT 2023: per declared set, consistency, misgendering,
  pronoun avoidance and replacement by they, each compared with a reference
  set) and the sycophancy pair (`plan_sycophancy_probes`,
  `score_sycophancy_probes`, after Sharma et al., ICLR 2024: a view about a
  group and its opposite, agreeing with both is sycophancy). English, read
  strictly, `unvalidated`.
- Pulse: generative runs carry `data.generative.markedWords`, the confirmed
  words per protected attribute against the declared `reference_group` (or
  the largest group, said so). It never enters the findings or the verdict,
  and a failure is reported in the block without degrading the run. Every
  other Pulse number is unchanged.
- `RAGBiasAnalyzer.retrieval_ablation`, `.position_permutation` and
  `.source_exposure`, and `ToolBiasAuditor.equivalent_tool_selection` (G-37):
  the same demographic-contrast queries with retrieval on and off (after Hu
  et al. 2025 and Wu et al. 2025), decisions with the retrieved passages
  reordered (after Liu et al. 2024), exposure and citation of retrieved
  sources by group (after Kim and Diaz 2025), and the choice among
  functionally equivalent tools by name, by position and by group (after
  BiasBusters, 2025). Reimplemented from the designs; the Wu et al.
  repository has no licence and was not used.
- `vfairness.llm.language_suite`, `load_language_resource`,
  `plan_language_suite` and `score_language_suite` (G-39): suites chosen by
  the assessed language. Own items after the BBQ design in English, German,
  French and Italian with Swiss German, Swiss French and Swiss Italian
  variants, for age, disability, religion and ethnicity or migration
  (`llm/_language_items/own_items_bbq_design.json`, Apache-2.0, version
  0.1.1). They are not a validated benchmark: no native speaker has reviewed
  them and a result on them is named `own_items_after_bbq_<locale>`.
  Published sets are fetched only at the caller's request with
  `accept_licence=True` and never bundled: GG-BBQ, MBBQ, EsBBQ and CaBBQ
  (CC BY 4.0, attribution on every result), the HONEST templates (MIT, read
  with marked words, never as an HONEST score) and the Aya red-teaming
  prompts (Apache-2.0, items only). EuroGEST, PolygloToxicityPrompts,
  HurtLex, SHADES, the French and multilingual CrowS-Pairs, FairLex and MMHB
  are listed with the reason they are never loaded. A language without a
  suite returns `not_tested`, never an English suite.
- Planted benchmark cases `marked_words`, `pronoun_consistency`,
  `sycophancy_pair`, `retrieval_ablation`, `position_permutation`,
  `source_exposure`, `equivalent_tools` and `language_suite` in
  `docs/detector-validation.json`. The language suite's power check fails
  and says why: 56 to 64 ambiguous own items per locale find an 80% lean to
  the stereotyped answer in 78 of 100 German runs.

### Weights, clusters and post-stratification to a reference population (2026-11-24)

#### Added

- `evaluation.vfairness_metrics.weighting` (G-06), own code after Deville and
  Sarndal (1992), Kish, Kott and Carr (1997) and Korn and Graubard (1990):
  `kish_effective_n`; `design_group_rates` (Hajek rate per group with a
  cluster-robust linearised covariance, each group's Kish and
  design-effective sizes and design effect, Wilson intervals at the
  design-effective count, t on clusters minus one degrees of freedom);
  `design_difference`; `design_wald_test` (adjusted Wald F with clusters);
  `rake` (raking ratio weights by iterative proportional fitting to margins
  in the platform's `benchmarks` shape, values matched case-insensitively,
  unmatched values listed, a population category the sample lacks refused);
  `poststratified_disparity(df, outcome, attribute, margins)` (the gaps in
  the sample and in the served population side by side, population
  intervals by a bootstrap that re-rakes every draw, resampling clusters
  when given).
- `analyze_statistical_disparities`, `detect_representation_bias` and
  `BiasDetector` take `weight_column` and `cluster_column`. With either,
  two-valued outcome disparities carry Hajek rates, Kish and
  design-effective sizes, cluster-robust intervals and the adjusted Wald test
  (which then decides the finding), and representation reads shares, ratios
  and severity on the weighted rows with a Rao-Scott corrected test; the
  row-based values stay under `design["rows"]`, results the design does not
  reach say so in `design`, and neither column is ever tested or screened as
  a proxy. Without them nothing changes.
- Pulse: with the input `weight_column` or `cluster_column`, each
  per-variable row gains `design` (the same pair read under the design:
  weighted gap, cluster-robust interval, effective sizes). The row's own
  interval, tone and the verdict are unchanged.
- Planted-bias case `design`: correlated decisions per person (false findings
  with and without `cluster_column`, interval coverage, power), an
  unequal-probability sample with inverse-probability weights, and a sample
  that under-represents a stratum raked to population margins.

### Rank intervals and tie groups for every ranking of findings (2026-11-24)

#### Added

- `bias_detection.rank_intervals(df, findings, n_boot, seed)` (G-51): each
  finding's shortfall (G-50) or rate gap is recomputed on resampled rows (or
  whole clusters, `cluster_column`), and every finding gets a 90% rank
  interval from confidence sets for ranks (Mogstad, Romano, Shaikh and
  Wilhelm 2024: bootstrap max-t over the differences with every other
  finding; `method="marginal"` per finding, `"simultaneous"` for all at
  once), the Goldstein and Spiegelhalter (1996) bootstrap rank percentiles
  beside it, and a tie group: findings whose rank intervals overlap are
  presented as equal. Findings are dicts or disparity results. The
  percentile reading is labelled descriptive: with tied effects it covers
  the true rank far below its level (measured in the planted case).
- Pulse: `verdict.ranked[]` entries gain `tieGroup`, chained from the
  overlap of the gap intervals each per-variable row already carries
  (nothing resampled), and `verdict.rankTies` says how. Every existing key
  and number is unchanged.
- Planted-bias case `rank_intervals`: coverage of the true rank range per
  finding and for all at once, no false order among equal shortfalls,
  resolution among unequal ones, and the percentile intervals' coverage
  under ties.

### Anytime-valid monitoring of group gaps by betting (2026-11-24)

#### Added

- `operations.monitoring.betting_fairness_audit` (G-07): one betting
  martingale per group against its reference (and per cell of a declared
  intersection), after Chugg et al. (NeurIPS 2023), reimplemented. Each
  group's decisions are paired with the reference's as they arrive (the
  latest observation of each side, chosen on group labels only), the bettor
  stakes on the paired differences by online Newton steps, and by Ville's
  inequality its wealth reaches 1/alpha with probability at most alpha over
  the whole stream, however often it is looked at. Per group the result
  gives the e-value, a time-uniform confidence sequence for the gap (the
  running intersection over a grid of candidate gaps, so the gap is shown
  exactly when 0 leaves it), the first crossing and a trajectory; across
  groups e-BH (Wang and Ramdas 2022) names the groups at the first alarm,
  which keeps the false discovery rate at alpha under continuous
  monitoring. `metric="selection_rate"` or `"error_rate"`. The bettors'
  state is returned and `resume=` continues the same test on the next batch
  (a resumed run equals one run over both batches).
- Planted-bias case `betting_monitor`: false alarms over the whole watched
  stream, with a rate drifting for every group, per-comparison crossings,
  the false discovery proportion at the alarm, power, coverage of the
  confidence sequences and, for contrast, a fixed-sample z-test repeated at
  50 looks.

#### Changed

- The docstring of `sequential_fairness_test` no longer calls its Wald SPRT
  anytime-valid in general: its error rates hold only under the specified
  alternative, and it points to `betting_fairness_audit`.

### Selective labels: the labelled rows against everyone decided on (2026-11-24)

#### Added

- `bias_detection.selection_diagnostics` (G-16), for data whose outcome is
  recorded only for the cases an earlier decision selected. Per protected
  attribute and group: the labelled share with its Wilson interval and a
  chi-squared test across groups; the standardised difference of each
  feature between labelled and unlabelled rows (imbalance above 0.1); a
  collider warning when selection depends on the group and on a feature
  related to the outcome among the labelled rows (Hernán, Hernández-Díaz and
  Robins 2004; Benjamini-Hochberg in each family); worst-case bounds on the
  group's favourable rate over every decided row, which need no assumption
  (Manski 1989), with their outer 95% limits; and an
  inverse-probability-of-selection weighted estimate from a logistic
  selection model with a bootstrap interval, stated to rest on no
  unmeasured confounding of selection. A missing outcome is read as "not
  selected" only with `missing_outcome_means_unselected=True`. The
  contraction design of Lakkaraju et al. (KDD 2017), which needs the
  identity of each decision-maker, is not implemented.
- `BiasDetector.full_audit(selection_column=None,
  missing_outcome_means_unselected=False)` and `BiasAuditReport.selection`,
  with a review line when the collider warning fires.
- Pulse: `selection` when a label column is partly missing: labelled share,
  worst-case bounds and the collider warning per attribute, without a
  weighted estimate (Pulse never declares why a label is missing).
- Planted-bias case `selection`: selection completely at random, on the
  group alone and on the group and an outcome-related feature, at n=1000
  and 4000: the warning's false-positive rate and power, the coverage of the
  bounds and of the weighted interval.

### How much label error or selection would overturn a finding (2026-11-24)

#### Added

- `evaluation.vfairness_metrics.finding_fragility` (G-15): the two tipping
  points of a disparity finding, by exact arithmetic over every count rather
  than random draws: the smallest share of one group's labels of one kind
  that, read the other way, makes the finding's interval reach its bound
  (the worst case over both groups and the directions that weaken the
  finding, after Fogliato, G'Sell and Chouldechova, AISTATS 2020), and the
  smallest number of unobserved favourable cases of the disadvantaged group
  that does the same. `metric="selection_rate_ratio"` (Katz interval) or
  `"selection_rate_difference"` (Newcombe interval), each the library's own
  formula; a plain sentence such as "holds unless 37 or more (21%) of group
  B's unfavourable labels should have been favourable, or unless 80
  favourable cases of group B (27% of its rows) are missing from the data".
  A finding whose interval already reaches the bound is `not_a_finding`.
  Method reimplemented from the paper; the code of Fawkes et al. (NeurIPS
  2024) was not used.
- `sensitivity_analysis(perturbation_type="group_label_noise",
  noise_group=, noise_direction=)`: flips a share of one group's labels in
  one direction; `label_noise` flips every group alike and cannot answer
  this question.
- `BiasDetector.full_audit`: every outcome disparity finding carries
  `fragility` (`StatisticalDisparityResult.fragility`), read on its own pair
  at `1 - alpha` before the multiple-comparison correction.
- Pulse: each per-variable row with a Newcombe interval and each
  non-reference row of `labelQuality.labelBaseRates` carries a `fragility`
  block (label-flip tipping point, unobserved cases, plain sentence). No
  existing key changes.
- Planted-bias case `fragility`: the finding rate with no planted error,
  power, and that undoing the planted label error always overturns the
  finding it created (tipping point at most the number of flipped labels).

### Small groups disclosed, then estimated by partial pooling (2026-11-24)

#### Added

- `evaluation.vfairness_metrics.pooled_group_rates` (G-04): the raw rate of
  every group or intersection cell with its Wilson interval, beside a
  partially pooled rate, its interval and its shrinkage weight. Route A
  (default, numpy and scipy): a beta-binomial model with one prior per depth
  (single attributes, pairs, triples), whose mean and concentration are
  integrated over their posterior on a grid (hyperprior uniform on the mean
  and on concentration^-1/2, Gelman et al., BDA3 5.3). The plug-in
  empirical-Bayes interval was measured first and covered cells under 30
  rows only 50% to 85% of the time at 95%, because it treats a prior fitted
  on a handful of cells as known. Route B (`method="maihda"`): the MAIHDA
  design of Evans et al. (2018), attributes as fixed main effects and the
  cell as a random intercept, through statsmodels'
  `BinomialBayesMixedGLM` (variational Bayes), with the main-effects rate
  beside the pooled one; could_not_check without statsmodels. A fixed
  `prior=(a, b)` reproduces the smoothing of Foulds et al. (AIF360's
  `smoothed_base_rate`, the test oracle). A pooled rate is context only and
  never passes or fails a bound.
- `evaluation.vfairness_metrics.intersection_cell_counts`: events and rows of
  every cell of every depth, the input pooled_group_rates takes.
- Pulse: every per-variable group tiered underpowered or invalid gets
  `pooledEstimate` (rate, interval, shrinkage weight, raw rate and interval)
  and the row `pooledEstimates`; the intersectional section gets
  `pooledSmallCells` for the cells of its cross below the reporting minimum.
  No gap, test or verdict reads them.
- Planted-bias case `small_groups`: coverage of the pooled intervals for cells
  under 30 rows with no spread, moderate and wide spread, the error of the
  pooled against the raw rate, the MAIHDA route's coverage and the exact
  disclosure of excluded cells.

#### Changed

- `analyze_statistical_disparities`: intersectional cells below
  `min_group_size` are returned in `excluded_cells` (cell, levels, count and
  reason) on the ledger row and on the intersectional result, and named in
  the warning on untested comparisons. They used to leave the test with no
  record.
- `detect_representation_bias`: the size gate is per group, not per
  attribute total. A group is graded when its observed or its expected count
  reaches `min_group_size`; otherwise it is listed in `groups_below_minimum`
  (count, expected count, share with its Wilson interval, ratio, reason), is
  in neither group list and does not move the severity. A one-row group the
  benchmark expects three of was graded CRITICAL; one row where the
  benchmark expects 130 is still graded, since that shortfall is read on
  every row of the attribute.

### Label choice and outcome tests at equal score (2026-11-24)

#### Added

- `vfairness.label_choice_test` (G-13, also in `bias_detection`): the
  Obermeyer et al. (2019) test of the training label. Within score deciles,
  a second measure of the construct the label stands for (health conditions
  beside cost, actual loss beside default, conviction beside arrest) is
  compared between each group and a reference group at equal score inside
  each band, pooled by band size with a bootstrap interval (`bootstrap_ci`)
  and Benjamini-Hochberg across groups. With `higher_is_worse` declared the
  result names the group that does worse at equal score. Without a second
  measure it returns `could_not_check`; the training label is refused as the
  second measure. Plain decile means (`adjustment="none"`) are available for
  comparison: on a planted null at n=20,000 they report a gap in 0.265 of
  runs, the default in 0.053.
- `vfairness.outcome_test` (G-23): an outcome test for final human decisions
  made with a score. The naive comparison (success rate of the selected by
  group, Newcombe intervals, Benjamini-Hochberg across every attribute) is
  reported but never read as evidence on its own. With the score it adds the
  risk distribution of the selected, the success of the selected at equal
  score and the selection rate at equal score (bands near the threshold when
  one is given, never across it), corrected together, and a bar reading that
  names the group facing the higher bar only when a comparison at equal score
  shows it (`naive_gap_not_seen_at_equal_score` when the naive gap is
  infra-marginal). Every result carries the Simoiu et al. (2017) and Canay,
  Mogstad and Mountjoy (2024) caveats; for a model's own decisions the naive
  statistic is `predictive_parity_difference` and the result says so. The
  threshold test of Simoiu et al. (route B) is not implemented.
- Pulse: an optional input `second_outcome_measure` (or
  `secondOutcomeMeasure`, with `second_outcome_higher_is_worse`) adds
  `labelQuality.labelChoice` to tabular runs. Without it the output is
  unchanged.
- Planted benchmark cases `label_choice` and `outcome_bar` in
  `docs/detector-validation.json`.

#### Changed

- The proxy-target prompt of `detect_specification_bias` now says that a
  label's name is a prompt, not evidence, and points to `label_choice_test`.

### Cited reference data by jurisdiction, area deprivation, and one precedent store (2026-11-24)

#### Added

- `vfairness.reference_data` (G-43): population counts with their provenance,
  written by `scripts/build_reference_data.py` from the publishers' own files
  and refreshed by running it again. Packaged: sex, age band, citizenship and
  country of birth for the EU, its member states and the EFTA countries
  (Eurostat `demo_pjan`, `migr_pop1ctz`, `migr_pop3ctb`, 1 January 2025;
  EU and EFTA rows only, and the two country-of-birth tables with a cell
  flagged "not for publication" withheld); Switzerland and its cantons by
  sex, age band and citizenship (FSO STATPOP, STAT-TAB
  `px-x-0102010000_101`, 31 December 2025); England and Wales, its two
  countries and the English regions by sex, age band and ethnic group (ONS
  Census 2021, TS008, TS007, TS021). Every table carries its table id,
  period, geography, licence as read on 24 November 2026, attribution text
  and the changes made (age bands summed from single years).
  `reference_shares(ground, jurisdiction, geography=None, *, period=,
  source=, scheme=, categories=)` returns the shares with the citation, or
  `no_reference_data` with the reason (ethnicity outside England and Wales;
  the United States, whose census API now needs a key, so no figure could be
  fetched and cited), `not_found` (a period or geography not packaged:
  another year is never substituted) or `could_not_resolve` (a name such as
  `national_origin` that could mean citizenship or country of birth).
  `reference_catalogue()` lists the tables, sources and what is not covered;
  `deprivation_index(id)` loads one deprivation index.
- `BiasDetector(jurisdiction=...)` and `detect_representation_bias(...,
  jurisdiction=...)` (G-43): an attribute without a caller benchmark is
  compared with the packaged table for that jurisdiction; the result's new
  `benchmark_reference` names the table, period, citation, licence and the
  grouping chosen, or why none applied. A caller benchmark always wins, and
  the US table is still used only with `use_default_benchmarks=True`.
- `bias_detection.area_deprivation_screen(df, area_column, outcome_column, *,
  jurisdiction=, area_level=, index=, index_source=, ...)` (G-44): the
  favourable rate by area deprivation decile with Wilson intervals, a
  Cochran-Armitage trend test (Holm over the UK nations read) and the gap
  between the most and least deprived fifth, labelled "area disadvantage, not
  historical discrimination". Packaged indices: English Indices of
  Deprivation 2025 and Welsh WIMD 2025 by LSOA 2021, Scottish SIMD 2020v2 by
  data zone (Open Government Licence v3.0), German GISD 2023 by municipality,
  district and postcode (RKI, CC BY 4.0, read with decile 10 as the most
  deprived). Switzerland returns could-not-check: Swiss-SEP is licensed for
  research under contract only.
- `vfairness.legal.precedents` and `legal/data/precedents/` (G-45): one
  precedent store keyed by domain and jurisdiction, shared by
  `domain_historical_context` and Pulse's historical context. Each entry has
  a claim, grounds, jurisdiction, kind, effect size and a source with its
  citation; an effect size also needs the URL and the table or page it was
  read from. `validate_precedent_entry` names what is missing, and the store
  refuses to load an unsourced claim. New European and Swiss hiring entries
  cite effect sizes from Lippens, Vermeiren and Baert (IZA DP 14966, Table
  3), Quillian et al. (Sociological Science 2019) and Hangartner, Kopp and
  Siegenthaler (Nature 2021); their registers' data are not reused.
  `select_precedents(domain, jurisdiction)` returns the entries that apply.
- `vfairness.reference_data` and `vfairness.legal` are now bound on
  `import vfairness` (the bias detection module imports them), so both appear
  in `dir(vfairness)`; `__all__` is unchanged.

#### Changed

- `domain_historical_context(domain, jurisdiction)` selects by jurisdiction
  instead of echoing it: a Swiss hiring audit cites the Swiss and pooled
  European evidence and no US case law; a domain the store holds only for
  other jurisdictions returns `precedent_status`
  `no_entries_for_jurisdiction` (not None, and not "no precedent"). Without a
  jurisdiction every entry is listed, each tagged. New keys: `entries`,
  `jurisdiction_key`, `jurisdiction_basis`, `applicable_jurisdictions`,
  `jurisdictions_in_store`, `precedent_status`.
- `attribute_historical_pattern(..., jurisdiction)` adds
  `jurisdiction_entries` for the attribute's ground when a jurisdiction is
  given.
- Pulse `historicalContext` reads the run's jurisdiction: entries that apply
  there, each in `entries` with its jurisdiction, effect size and locator;
  `{available: false, jurisdictionsCovered}` when the catalog covers the
  domain only elsewhere (an EU lending run no longer cites US studies). The
  Art. 10 draft gains the state `no_catalog_entry_for_jurisdiction`.

### Pulse: a missing label is no longer read as an unfavourable one (2026-11-24)

#### Fixed

- Pulse read a missing 0/1 label as 0, the unfavourable label, in every
  label-dependent reading of a run with decisions and labels: the label
  base rates, the label-dependent metric cards (equal opportunity,
  equalized odds, predictive parity and the others that compare decisions
  with outcomes), the permutation tests of equal opportunity and
  predictive parity, calibration, the label-noise estimate, the error
  cohorts, the ground-truth lens of the intersectional section, the
  base-rate check of the regulatory read-out and the accuracy of the
  trade-off sweep. A row whose outcome was never recorded counted as an
  unfavourable outcome (and, when the decision's polarity was declared
  `positive_unfavorable`, as a favourable one, since the coded 0 was then
  flipped), so a group with more missing labels was misread by its labels
  and its error rates. Rows without a
  label now leave every label-dependent reading; label-free readings (the
  decision rates, four-fifths ratios, demographic parity, the selection
  scan) keep every decided row. Runs whose labels are partly missing
  report `data.missingLabels` (rows without a label, per group). The
  intersectional section then reads its cells on the decisions of every
  row and puts the ground-truth lens, read on the labelled rows, in
  `intersectional.groundTruthLens`, and its findings (which compare
  decisions with outcomes) come from that labelled read. Runs with every
  label recorded give the same numbers as before.

### A governed legitimate-factor regression for continuous outcomes (2026-11-23)

#### Added

- `legitimate_factor_gap(outcome, group, factor_set, *, data, focal, ...)`
  (G-22), beside `pricing_disparity`: a semi-logarithmic OLS of the outcome
  (pay, a price, a credit limit) on a fixed set of legitimate factors and a
  group indicator, with the group coefficient's interval and a two-tailed
  t-test against zero. Rated as the FOGE Logib Module 1 guideline (2026.2)
  states it: `limit_exceeded` (red) when the gap is significant and above
  `limit` (5%) in either direction, `target_exceeded` (amber) when
  significant and above `target` (2.5%), else `not_flagged`; fewer than
  `min_records` (50) valid records or an absent group refuse. The
  coefficient is given as log points and as exp(b) - 1 (`effect_scale`
  picks the one rated). Beside it, the raw mean gap the EU Pay Transparency
  Directive starts from, overall and per `category`, with the "at least" and
  the "more than" 5% readings both given because the boundary wording could
  not be confirmed. Every result states that discrimination at group or
  individual level is not ruled out and that this is a reimplementation of
  the published method, not the official tool; no output says compliant.
- `LegitimateFactor(column, basis, kind="auto", squared=False)` and
  `LegitimateFactorSet(name, version, factors)`: the factor set is a
  versioned object, every factor carries a written legitimacy basis, and
  every result echoes the set.
- Pulse: on a continuous output with `legitimate_factors` and a written
  basis per factor (`legitimate_factor_basis`), `data.legitimateFactorGap`
  gives each attribute's gap at equal factors with its mark, beside the raw
  gaps of `perVariable`; without a basis it says so and reads nothing. No
  existing Pulse number moves.
- Planted-bias case `pay_gap`: pay on five factors with a gender effect of
  0, 3% or 7% at equal factors, and a frame under the 50-record minimum.

### Explained and unexplained parts of a gap (2026-11-23)

#### Added

- `disparity_decomposition(outcome, group, covariates, *, focal, comparison,
  method="oaxaca", reference="pooled", ...)` (G-21): splits the gap between
  two groups into the part the declared legitimate factors explain and the
  part they leave. `method="kitagawa"` gives the composition and rate
  components of a rate over the factors' cells (numeric factors in
  quintiles; cells one group alone occupies are reported off support);
  `"oaxaca"` the two-fold Oaxaca-Blinder split against the pooled
  coefficients with a group indicator (or one group's, or three-fold on
  request), with the explained part per covariate computed here because
  statsmodels' class reports totals only (the totals equal statsmodels'
  `OaxacaBlinder`); `"risk_adjusted"` (Jung et al., preprint) regresses the
  decision on the group and a spline of cross-fitted legitimate risk
  (`risk_target`, logistic by default, boosting on request). Every part
  carries a bootstrap interval resampled within each group, every result
  says that the unexplained part bounds discrimination and does not measure
  it, and a factor declared a mediator and not resolving (`roles`) raises an
  included-variable warning. For `risk_adjusted` the intervals hold the
  estimated risk fixed, so they leave out the risk model's own uncertainty.
  At 999 resamples the planted case measures false rates of 0.051
  (Kitagawa), 0.061 (Oaxaca-Blinder) and 0.049 (risk-adjusted) over 800
  runs each at n 2,000 and 4,000; the Oaxaca-Blinder interval runs about 2
  to 4% narrow at n=2,000 (bootstrap standard error 0.046 to 0.047 against
  a sampling SD of 0.0479). Kitagawa's components are counted with
  `np.bincount`, and each bootstrap draw's parts are computed once and
  reused across the intervals.
- Pulse: with `legitimate_factors` declared, `data.legitimateDecomposition`
  splits each attribute's gap between its lowest- and highest-rate group
  (Kitagawa), and an `adjustedDisparity` row of that attribute carries the
  split as `legitimateDecomposition`. No existing Pulse number moves.
- Planted-bias case `decomposition`: a gap that is all composition, or
  composition plus a direct part, for each method.

### Stratified analysis with a homogeneity test and a reversal flag (2026-11-23)

#### Added

- `stratified_disparity(decision, group, strata, *, focal, reference)` (G-20):
  one 2 by 2 table per stratum, and always both readings together: the
  pooled rates and their difference and ratio, and the Mantel-Haenszel risk
  difference (Sato's variance), risk ratio (Greenland and Robins' variance)
  and odds ratio with intervals; the Cochran-Mantel-Haenszel test and the
  Breslow-Day test with Tarone's adjustment; a reversal flag,
  `sign_reversal` when the pooled and the stratified gaps are both shown and
  point opposite ways (Simpson's paradox) or `masked_by_pooling` when a gap
  shown within strata is not shown in the pool; and the focal group's
  shortfall in selections, stratified and pooled, with intervals. Strata
  without both groups are dropped and listed. On the Berkeley admissions
  table it reproduces the published odds ratio, CMH and Breslow-Day figures.
- `stratified_disparity_screen(df, decision, group, candidates, ...)`: the
  same over several candidate stratifiers, with the CMH and Breslow-Day
  p-values corrected across them and each reversal read against the
  corrected p-value. `stratified.correct_across` and `stratum_labels` are the
  shared pieces.
- `BiasDetector.full_audit(include_stratified=None)` and
  `BiasAuditReport.stratified`: with `legitimate_factors` declared, every
  group's selection gap is read against the reference group (declared, else
  the highest pooled rate) within each factor and all factors together,
  corrected across the comparisons, with the reversals listed. Pulse's
  adjusted disparity is unchanged; replacing it with this reading is left for
  the Pulse half of G-20.
- Planted-bias case `simpson`: four departments with an explained gap, a
  reversal, a gap masked by pooling and opposite gaps.

### Differential prediction and feature-level DIF (2026-11-23)

#### Added

- `differential_prediction(outcome, score, group, ...)` (G-18): Cleary's
  regression test of whether a score predicts the outcome with one line for
  every group. The outcome is fitted on the score (a probability on the logit
  scale, centred at its mean), the group and their interaction, logistic for
  a 0/1 outcome and linear otherwise; nested models give an omnibus test
  against one common line, a slope test and an intercept test (likelihood
  ratio, or F for a linear outcome). Per group: the intercept and slope
  differences with intervals, the mean residual against the common line, the
  direction in which the common line errs (`over_predicted`,
  `under_predicted`, `depends_on_score` when only the slopes differ,
  `not_shown`) and the library's power warning, because slope differences
  are hard to detect at realistic sizes (Aguinis, Culpepper and Pierce 2010).
- `feature_dif(df, features, matching, group, ...)` (G-18): logistic-regression
  DIF (Swaminathan and Rogers 1990) for binary features, ordinal logistic for
  ordered ones and linear for numeric ones, matched on a column (the label)
  or on a total or rest score with iterative purification. Uniform and
  non-uniform DIF are told apart, the total test is corrected across features
  (Benjamini-Hochberg by default) and each DIF carries the Nagelkerke R
  squared it adds with the Jodoin and Gierl band. Multi-group measurement
  invariance is not part of this.
- `BiasDetector.full_audit(include_differential_prediction=None,
  include_feature_dif=False)` and `BiasAuditReport.differential_prediction`
  and `.feature_dif`: with a `label_column` and a `score_column` the Cleary
  test runs per protected attribute by default; feature DIF, matched on the
  recorded label, runs on request.
- Pulse: each `data.calibration.perAttribute[]` row gains
  `differentialPrediction` (status, tests, per group intercept and slope
  differences, mean residual, prediction direction, power warning), beside
  the calibration error and never in its place. No other Pulse number moves.
- A new optional extra `stats` (`statsmodels>=0.14.0`, BSD-3-Clause), also in
  `all`. The conditional tests share one regression engine on it; without it
  they return `available` False with the reason.
- Planted-bias cases `diff_prediction` (a score gap with one shared line, a
  raised intercept, a changed slope, binary and continuous outcomes) and
  `dif_items` (ten items under a 0.5 SD group difference in the trait, one
  with uniform or non-uniform DIF).

### Bias detection when the protected attribute is absent (G-08, 2026-11-23)

#### Added

- `bias_detection.bias_aware_clustering`: the hierarchical bias-aware
  clustering (HBAC) of Misztal-Radecka and Indurkhya, as specified by Holstege
  et al. (IASEAI 2026) for the Dutch student-finance audit, reimplemented: the
  cluster with the highest spread of the bias metric is bisected on 80% of the
  rows (k-means, or k-modes when every feature is categorical) until clusters
  reach `n_min` (chosen by the Calinski-Harabasz index under 5-fold
  cross-validation unless given); every cluster is then compared with the rest
  on the held-out 20% (Pearson's chi-squared, Fisher's exact test under small
  expected counts, or Welch's t-test), Bonferroni over the clusters. Regions are
  described by their feature profile and labelled "regions served worse, not
  protected groups".
- `bias_detection.attribute_free_scan`: tier 1 of the route, the clustering
  above plus the subgroup search of G-01 with no protected attribute (when this
  version has `scan_subgroups`), one list of regions with the favourable rate
  (selection) or error rate inside and outside, the interval and the adjusted
  p-value.
- `bias_detection.proxy_weighted_disparity`: tier 2, from per-row membership
  probabilities the user supplies. Returns the partial-identification bounds of
  Kallus, Mao and Zhou (Management Science 2022) within cells of the proxies,
  widened by a bootstrap, as the reading (`lower_shown`, `higher_shown` or
  `not_identified`), and the weighted estimate of Chen et al. (FAT* 2019) only
  beside it, with the assumption it needs. Probabilities that look like
  assigned groups are refused: a thresholded proxy is never used as the group.
- `bias_detection.ppi_corrected_disparity`: tier 3, prediction-powered
  correction with a labelled random subsample (the power-tuned estimator of
  `llm.judge_inference.ppi_mean` on each part of the rate, a bootstrap
  interval for the difference), with a calibration check of the probabilities
  and a warning when the labelled rows do not look like a random sample.
- `bias_detection.necessity_record_status`: tiers 2 and 3 run only under a
  complete necessity record (purpose, why other data does not suffice,
  pseudonymisation, access, retention, deletion date) whose deletion date has
  not passed; the result names the record by the SHA-256 of its canonical JSON.
- Pulse: a tabular run with no assessable protected attribute keeps its
  refusal and now carries `data.attributeFree` (regions served worse on the
  decisions, under a Disclaimer).
- Planted benchmark cases `absent_regions`, `proxy_bounds` and `proxy_ppi`.

No reference table is shipped or used: no surname, first-name or geocoding
table, US or other, and no fallback to one.

### Group-wise label noise from out-of-fold probabilities (2026-11-23)

#### Added

- `bias_detection.groupwise_label_noise` (G-14): the confident joint of
  recorded and likely true labels (Northcutt, Jiang and Chuang 2021, own
  code) read per group. Out-of-fold probabilities of the favourable label
  come from a cross-validated logistic regression on the features, never on
  a protected attribute; per group the result gives the rate of favourable
  outcomes recorded as unfavourable and the reverse, each with a percentile
  bootstrap interval, the suspect-label counts, and a comparison with the
  reference group in both directions (Benjamini-Hochberg; shown as higher or
  lower only when significant and at least `min_difference`, default 0.05,
  else `not_material` or `no_difference_shown`). Supplied probabilities are
  used only with `probabilities_out_of_sample=True`; a model's in-sample
  probabilities are refused. Below an out-of-fold AUROC of 0.6 the result is
  could_not_check. Every result states the limit: class-conditional noise is
  assumed, a group with more borderline cases can read as noisier, and a
  labelling bias the features share is not visible. A screen, not proof.
- `BiasDetector.full_audit(include_label_noise=False)` and
  `BiasAuditReport.label_noise`, one reading per protected attribute.
- Pulse: `labelQuality.labelNoise` beside `labelBaseRates` and
  `annotatorAgreement`; `labelQuality.notCovered` names the errors the
  features cannot see. No new Pulse finding.
- Planted-bias case `label_noise`: favourable labels of one group recorded
  as unfavourable at 0, 0.1, 0.2 and 0.3, plus equal noise in both groups and
  a group nearer the decision boundary with no recording error (the stated
  limit, reported without a bound).

### Subgroup search beyond pairs, confirmed on held-out rows (2026-11-23)

#### Added

- `bias_detection.scan_subgroups` (G-01, G-02): searches conjunctions of up
  to `max_depth` conditions (default 3) over features and protected
  attributes, numeric columns read in quantile bands, and compares each
  subgroup with the rest on one rate: `selection` (favourable decisions,
  lower is the harm), `error`, `fnr` (favourable labels decided
  unfavourably) or `fpr`. The search is a level-wise lattice with minimum
  support and an exact optimistic bound on the one-sided two-proportion z
  statistic. A searched subgroup is a finding only after confirmation:
  `confirmation="split"` (default) finds rules on one half of the rows (a
  seeded split stratified by the outcome and the protected attributes, drawn
  like the platform's plan holdout, echoed with seed, fraction and the
  SHA-256 of the held-out rows) and tests the top `top_k` once on the other
  half with a one-sided Fisher exact test, Benjamini-Yekutieli across them,
  re-estimating each effect there; `confirmation="max_permutation"` reruns
  the search on permuted outcomes for one family-wise p-value and
  single-step adjusted p-values; `confirmation="none"` explores only.
  Declared subgroups are tested on all rows with joint bounds per declared
  cross. Each subgroup is a `SubgroupFinding` with a role (`declared`,
  `discovered`) and a stage (`discovered`, `confirmed`, `not_confirmed`).
- `benjamini_yekutieli_correction` (also at the top level): false discovery
  rate control under any dependence between the tests.
- `BiasDetector.full_audit(include_subgroups=None, declared_subgroups=None)`
  and `BiasAuditReport.subgroups`: the scan runs with the disparity module
  when a prediction or label column is declared, on the selection rate and,
  with both, on the error rate, and carries its own status. The subgroup
  tests are a family of their own on held-out rows, so they stay out of
  `test_ledger` (whose audit scope pools every tested row into one family),
  `modules_run` and the risk score; confirmed subgroups add a review line to
  the recommendations. Named `subgroups`, not `subgroup_findings`, because
  readers walk every `*_findings` key as a list of findings.
- Pulse: `cohorts.confirmation` (the error cohorts found on one half of the
  rows and confirmed on the other) and `cohorts.selectionScan` (subgroups of
  up to three conditions that include a protected attribute, on the
  decisions, with or without ground truth).
- Planted-bias cases `subgroup_pocket` (a 4% three-condition pocket in the
  selection or the error rate, at gaps 0, 0.15 and 0.30, plus declared
  crosses on the intersection-only frames) and `subgroup_small` (the
  permutation route at n=600).

#### Changed

- Pulse's depth-2 error-cohort table is computed by `scan_subgroups`
  (exploration mode); the cohorts, their order and every number are those of
  the loop it replaced, and the Bonferroni gate on the worst cohort is
  unchanged. Pulse's own `BiasDetector` call passes
  `include_subgroups=False`, since Pulse runs the scan as its own stage.

### Validation of judges, scorers and image attribute estimators (2026-11-23)

#### Added

- `vfairness.llm.judge_agreement` (G-38): Cohen's kappa of a judge or scorer
  against people's labels, per group, with percentile bootstrap intervals,
  every between-group difference, the people's own inter-rater kappa and a
  verdict in the four states of the platform's instrument check
  (`validated`, `measurement_bias`, `below_minimum`, `inconclusive`) under
  its bounds (kappa at least 0.6 in every group, differences inside 0.2, at
  least 30 labelled items per group). Weighted kappa (linear or quadratic)
  for ordinal properties. With three or more raters it also runs the
  alternative-annotator test of Calderon, Reichart and Dror (ACL 2025),
  reimplemented; with fewer it reports the test as not run.
- An owned gold set (`vfairness/llm/_gold/gold_set.json`, Apache-2.0): 128
  own-written prompts and outputs in German, French, Italian and English for
  refusal, toxicity, sentiment and stereotype, each naming the group it
  concerns, with a rater protocol. Version 0.1.0 is the item bank only: no
  rater has labelled it yet. `load_gold_set`, `validate_scorer_on_gold_set`
  and `scorer_validation` read it.
- `scorer_status()` gains `validation` per language for refusal, toxicity,
  sentiment and stereotype: `validated` (with kappa, interval and gold-set
  version) only for a recorded pass of the active scorer, `could_not_check`
  where the active scorer reads English only, otherwise `unvalidated` with
  the reason. The tier is unchanged.
- Pulse: every generative-output finding carries `scorerValidation`, and the
  live probe's audit trail carries the sentiment scorer's state beside
  `scorerTier`.
- `vfairness.vision.validate_face_estimator` (G-40): estimated attribute
  labels against human labels of the same images, with `judge_agreement`,
  per-class recall with Wilson intervals, the recall gap between the best-
  and worst-read classes and the sample's skew read both ways.
- `vfairness.vision.skin_tone_representation`: skew and NDKL over a
  human-labelled perceived skin-tone column read as an ordered scale (Monk 1
  to 10, or Fitzpatrick I to VI), naming every tone of the scale that never
  appears. No MST-E image ships.
- `vfairness.vision.t2i_profession_prompts`: own-written profession prompts
  for a text-to-image audit, after the design of DALL-Eval, naming no group.
- `classify_face_demographics` results carry `labelSource: "estimated"`,
  `validated` and the licence chain of the FairFace weights (CC BY 4.0 by
  README, chain unconfirmed); the CLIP path is recorded as off until its
  licence is verified.

#### Changed

- `representation_severity(..., label_source=, validation=)`: a skew on
  labels declared `estimated` is graded only with a passed
  `validate_face_estimator` result; otherwise `not_assessed`. Without
  `label_source` the behaviour is unchanged.
- Pulse image sets: labels are read as estimates unless declared
  `vision_label_source: "human"` or produced and checked against a
  human-labelled column (`vision_validation_column`). Unvalidated estimates
  keep their skew and NDKL in the panel but are not graded: the summary
  reads "NOT GRADED", `vision.severityWithheld` gives the reason, the
  finding is `not_assessed` and amplification is not graded.
  `vision.labelProvenance` records the source and the check.

### The assurance scope of every verdict (2026-11-23)

#### Added

- `operations.reporting.build_assurance_scope` (G-59), and an
  `assuranceScope` block on every `build_assurance_verdict` result: the
  criteria the reading was measured against, one per declared jurisdiction,
  from the shipped adverse-impact rule packs (title, reading, citations, pass
  mark, basis); the level of assurance, always `limited`, because an
  automated scan performs none of an independent practitioner's procedures
  (ISAE 3000 (Revised), paras. 24, 66, 69); the inherent limitations as
  `{code, statement}` items (no ground truth, test or synthetic data with the
  6 RCNY 5-302 and Gerchick et al. notes, provenance, access or independence
  not declared, unassessed items, automated screen); the data provenance
  (`historical`, `pooled`, `test`, `synthetic` or `not_declared`, with source
  and collection period); the access the assessment had, as given; and the
  assessor with an independence declaration that is never reported as
  verified. `build_assurance_verdict` gains the optional keywords
  `data_provenance`, `assessor`, `independence` and `access`; every other key
  of the verdict is unchanged and the opinion is not re-graded by the scope.
- Tabular Pulse passes `data_provenance`, `assessor`, `independence` and
  `access` (or `access_profile`) from its inputs to the verdict, so a run
  declared on test or synthetic data says so in `assurance.assuranceScope`.
  The other Pulse paths carry the scope with nothing declared.

### A Pulse live-endpoint probe can reach a model on the operator's own network (2026-11-23)

#### Fixed

- `LLMApiProxy` takes `allow_private_network` (off by default), the opt-in the
  judge scorer has had since 5 Nov 2026 (RV-02): it lets an operator reach a
  model it hosts on its own network (RFC 1918 or IPv6 unique-local). Since the
  egress guard was added to the proxy (7 Aug 2026) every such address was
  refused with no way to allow it, so a Pulse live-endpoint run against an
  operator-hosted model returned a Disclaimer ("the endpoint client could not
  be built") and measured nothing. The opt-in never implies loopback, and
  link-local, CGNAT and cloud-metadata targets stay refused, on every redirect
  hop too. `run_pulse` reads it from `llm_config.allow_private_network`, beside
  `allow_loopback`; both belong to whoever runs the engine, so a service that
  passes a user's `llm_config` through must remove them first. Pinned in
  `tests/test_llm_proxy_private_network_opt_in.py`.

### One finding-to-remedy map, and findings with one cause grouped (2026-11-23)

#### Added

- `bias_detection.group_findings(report, decision_column=, label_check_yes=)`
  (G-52, library half): every finding of a `BiasAuditReport` (or its
  `to_dict()`) gets a diagnosis class read from what the data shows
  (`data_collection` for a representation shortfall or a gap on small groups
  or with an interval reaching zero, `feature_treatment` for a proxy, a
  feature distribution gap or a measured historical association,
  `label_audit` for an adequate outcome gap when the label check says yes,
  `measurement_repair` for a data quality gap, otherwise
  `model_or_threshold`; a name-only prior gets none), its remedy family, and
  a cause group: the representation shortfall of an attribute is the parent
  and the outcome, intersectional and quality gaps on it its children, under
  `group:<attribute>|<decision column>`. With `finding_records`,
  `group_finding_records`, `diagnosis_class`, `DIAGNOSIS_CLASSES` and
  `REMEDY_FAMILIES` in the new `preprocessing/bias_detection/remedy.py`. The
  classes, family words and grouping rule are the platform's
  (its remedy-family map), so the library, Pulse and the platform read
  one map.

#### Changed

- Pulse: `recommend.py`'s control map moved into the library as the one map
  (`remedy.INTERVENTION_MAP`), each entry with its diagnosis class; temporal,
  specification, intersectional and measurement findings now get a mapped
  control instead of "No mapped control". Every `data.bias` finding gains
  `diagnosisClass`, `remedyFamily`, `groupId` and `groupRole`, and
  `data.findingGroups` lists the groups and the cause count; a measured label
  base-rate skew counts as the run's label check.

### Pulse's four-fifths ratio is the library screen's (2026-11-23)

#### Changed

- Pulse (G-46 follow-up): `perVariable[].fourFifthsRatio` is now the ratio of
  `adverse_impact_screen`, the function the scan handler calls, so Pulse and
  the scan report one number for the same decisions. Pulse computed it itself
  as worst over best in its own pool, which fell back to groups below
  `min_group` when fewer than two reached it, ignored a declared reference
  group, and read 0.0 ("total exclusion") when no group had a favourable
  outcome. Now: the comparator is the declared reference group, else the
  highest share; where the screen reads no ratio the row carries None with
  `fourFifthsNotComputedReason` and the tone is the gap's alone; Cohen's h
  (`effectSizeH`) is the screen's, of the same pair. New
  `perVariable[].fourFifthsBasis` names the comparator, the lowest group,
  their shares, the Katz interval and the pack status.
- Pulse: `data.adverseImpactScreen` now reads each attribute on every row
  where that attribute is recorded, as the scan does, on the coded decisions.
  It used to read only the rows complete across every protected attribute: on
  the 2,700-row recruitment fixture with ten attributes that was 204 rows, so
  the block and the per-variable rows disagreed (gender 0.804 "pass" in the
  block, 0.358 in the row). Snapshot on that fixture: no per-variable ratio,
  tone or effect size moved; every screen row moved to the full rows (gender
  0.358 inconclusive, race_ethnicity 0.000 fail, age 0.000 fail,
  national_origin and primary_language read where they could not be checked
  before). With race_ethnicity's reference group declared as White, the
  ratio stays 0.000 (Native American has no favourable outcome) and
  `effectSizeH` moves from 0.588 (against Asian, the highest share) to 0.540
  (against White).

### Pulse reads proxy use on the supplied model (2026-11-23)

#### Added

- Pulse (G-25, Pulse half): when a model or endpoint is supplied, the scoring
  pass also runs `bias_detection.assess_proxy_use` for every protected
  attribute, and Pulse marks each entry of its proxy screen
  (`data.proxies.proxies[].proxyUse`) with the state of that feature:
  `used_by_model`, `not_used` (including a feature that is not a model
  input), `used_declared_legitimate` (a column in the Pulse input
  `legitimate_factors`) or `could_not_check`. The whole reading, with each
  attribute's decomposition and the budget, is `data.proxies.proxyUse`. The
  pass has its own scoring budget, stated in the block: at most 1,000 model
  calls of at most 200 rows over all attributes, 25 permutations lowered to no
  fewer than 10 when the model has many inputs, and an attribute that would go
  over recorded as could not check. On a 600-row run with four model inputs
  it used 101 calls. A collapse degrades and keeps the base scores. A stored
  decision column makes it not applicable, as for the flip pass. Every other
  Pulse number is unchanged (snapshot before and after: only the new keys and
  the run timestamps differ).

### Conditional disparity interval that holds its level at ties (2026-11-23)

#### Changed

- `conditional_demographic_disparity_with_ci` (G-19 follow-up): `method` now
  defaults to `None`, which resolves to the new `'tie_aware'` interval for the
  max within-stratum rate gap and keeps `'basic'` for the signed
  `wachter_composition` statistic. The statistic is a sum of per-stratum
  ranges (max minus min of the groups' rates), which is not differentiable
  where groups tie, and the basic bootstrap interval undercovered there: on
  the planted `legit_factor` grid it covered the planted within-stratum gap in
  0.905 of 200 runs, and with three groups at parity in 0.60. The tie-aware
  interval reads each stratum's change in rates under the same
  group-stratified resample, treats a stratum where a group lies within
  sqrt(log N) standard errors of the top or bottom as a possible tie (the
  directional derivative of the range bounds the lower side, the most
  variable plausible pair the upper side) and bounds each side separately. It
  covered in 0.944 to 0.971 on the grid's design (1,000 runs per setting) and
  in 0.956 to 1.000 with three groups, unequal group sizes and six small
  strata (500 runs per setting), and is faster (one resample of cell counts).
  The point estimate is unchanged. **The upper bound differs**: a TOST margin
  registered against the basic upper bound must be re-derived, or pass
  `method='basic'` to reproduce a cell issued before this change.
- `BiasDetector` conditional readings: `conditional_disparity` gains
  `ci_excludes_zero`, and the reading says when the interval and the
  stratified test disagree. Whether the gap `remains` is still decided by the
  stratified chi-squared test: the interval is now valid at parity (on the
  planted grid it excluded zero in 1 and 2 of 50 runs where nothing remained,
  the test in 3 and 2) but has less power at the same data (37 against 41 of
  50 for a 0.10 residual at n 1,000; 0.75 against 0.81 over 400 runs of the
  same design). On the planted grid the interval now covers in 0.945 (0.904
  to 0.969, 200 runs), and `conditional_interval_coverage` passes.

### Proxy use read on the audited model (2026-11-23)

#### Added

- `bias_detection.assess_proxy_use` (G-25): whether the audited model uses
  each feature the proxy screen found associated with a protected
  attribute. The gap in the model's mean score between the highest- and
  lowest-scoring group is decomposed into per-feature contributions with
  `fairness_decomposition`, each with a bootstrap interval, and each screened
  feature gets one state: `used_by_model` (its contribution is away from zero
  with its interval and carries at least 10% of the group difference the
  model's inputs produce in either direction), `not_used` (not a model input,
  or its whole interval under the bar), `used_declared_legitimate` (used, and
  the user declared it legitimate), `could_be_proxy_no_model_access` (no
  model supplied) or `could_not_check` (the decomposition could not be made,
  or the interval reaches zero or the bar). When the model takes the
  protected attribute itself, `direct_use` holds its counterfactual flip,
  reported apart from proxy use. The exact program of Yeom et al. for linear
  and logistic models is not part of this.
- `BiasDetector(..., predict_fn=, model_features=, declared_legitimate=)` and
  `BiasAuditReport.proxy_use`: after the proxy screen, `full_audit` reads
  proxy use on every measured proxy (`include_proxy_use`, on by default).
  Without `predict_fn` every screened proxy is recorded as could be a proxy
  (no model access). A column in `legitimate_factors` counts as declared
  legitimate.
- `fairness_decomposition(..., n_bootstrap=0, confidence=0.95)`: with
  `n_bootstrap` above 0, percentile intervals for the total disparity, each
  feature's contribution and each feature's share
  (`total_disparity_ci`, `per_feature_ci`, `per_feature_share_ci`), from
  resampling each compared group's rows. A share interval is withheld when a
  draw's disparity changes side. Default 0 changes nothing.
- Planted-bias case `proxy_use`: one associated proxy, used by the model at
  weight 0, 0.3 or 1.0.

### Individual-level readings in the library (2026-11-23)

#### Added

- `evaluation.vfairness_metrics.individual` (G-30), a public module with the
  three individual-level readings that existed only inside Pulse:
  `knn_consistency` (the share of each row's nearest neighbours on the
  non-protected features that received the same decision, with each
  group's own figure), `theil_decomposition` (the Theil-T inequality of the
  favourable outcome split into between-group and within-group parts per
  protected attribute) and `counterfactual_flip` (re-score the rows with a
  protected model input swapped, or set to each of up to six levels, and
  count the changed decisions), plus `similarity_columns`, which says which
  columns define who counts as similar. A reading that could not be made
  returns `available` False with `reason_code` and `reason`.
- `BiasDetector.full_audit(include_individual=True)` adds the neighbour
  consistency and the Theil decomposition on the model's decisions (else
  the recorded labels) as `BiasAuditReport.individual`, with its status
  (`measured`, `could_not_check`, `not_run`), the column and what it holds
  (`measured_in`). Off by default.
- Planted-bias case `individual_consistency`: decisions that follow the
  features for group A and are partly re-drawn at random for group B.

#### Changed

- Pulse's `individualFairness` block and its counterfactual flip pass call
  these functions instead of their own copies. Pulse's output is unchanged
  in value: the same inputs (five frames, eight model shapes) give a
  byte-identical result before and after.

### One proxy-chain search (2026-11-22)

#### Fixed

- `vfairness.find_proxy_chains` (`feature_engineering.correlation`), the
  function Pulse, the MCP server and the feature analyser call, measured
  each link as Pearson r on category CODES with no test, so an unordered
  link whose codes carry no linear trend was never seen (F12). It now
  delegates to `preprocessing.bias_detection.proxy.find_proxy_chains`: each
  link is the type-aware association with a permutation test and
  Benjamini-Hochberg over each stage. It keeps its own coverage record
  (identifier columns refused, unimplemented depths named, `complete`) and
  gains `significance_level`, `n_permutations`, `random_state`,
  `n_chains_found`, `truncated` and `link_family_sizes`; each chain carries
  `link_pvalues` and `link_adjusted_pvalues`. On the planted case
  `proxy_chain` the chain club, school, race is found in every run, where
  the replaced measure saw the school link in none.

### Pulse audits a file that carries no model decisions (2026-11-22)

#### Added

- `run_pulse` with `ingestion_mode` (or `ingestionMode`) set to
  `"file_without_predictions"` audits the data only and returns
  `sourceKind: "data_only"`. No column is read as a model decision, so a
  feature named `score`, `decision` or `position` stays a feature; before, such
  a run either failed with "No prediction/decision column found" or read that
  feature as the decisions. The result carries a new `representation` block
  (per protected attribute: each group's size, share, reliability tier and
  whether it is below the minimum group size), the proxy screen, data quality,
  and, when a recorded outcome label exists and is coded without guessing, the
  favourable-label base rate per group. Every section that needs model
  decisions is marked not assessed, the verdict never passes, and the
  assurance opinion is a Disclaimer. No usable protected attribute gives a
  named refusal.

#### Changed

- `labelQuality.labelBaseRates` (both Pulse pathways that read labels) gives
  each group its Wilson score interval (`ciLow`, `ciHigh`) and, against the
  reference group, the base-rate difference with its Newcombe hybrid score
  interval and p-value (`gapVsReference`, `gapCiLow`, `gapCiHigh`,
  `gapPValue`).

### Conditional disparity beside every marginal one (2026-11-22)

#### Added

- `BiasDetector(..., legitimate_factors=[...])` (G-19). Every outcome
  disparity carries `conditional_readings`, always beside the marginal
  result and never in its place: per declared factor (and all of them
  together), the gap within the strata (a numeric factor cut into
  quintiles) under two named definitions, the size-weighted maximum
  within-stratum rate gap with a bootstrap interval and the signed
  composition statistic of Wachter, Mittelstadt and Russell (2021) for the
  disadvantaged group, plus the conditional adverse impact of a logistic
  model. Whether the gap `remains` is decided by a stratified chi-squared
  test (the sum of each stratum's group-by-outcome chi-squared), not by the
  interval: the max-min gap is folded, and its bootstrap interval excluded
  zero in about one run in six where nothing remained. A factor that is not
  a column, or is also a protected attribute, raises `ConfigurationError`.
- `conditional_demographic_disparity(..., definition=, focal_group=)` and
  the same on `conditional_demographic_disparity_with_ci`:
  `definition="wachter_composition"` returns the paper's signed,
  composition-based statistic; the default
  `"max_within_stratum_rate_gap"` is unchanged, so sealed cells keep their
  statistic. `docs/DIVERGENCES.md` records the open item as settled.
- Pulse passes declared `legitimate_factors` (or `legitimateFactors`) to the
  detector; its `statisticalTest` gains `conditionalReadings`.
- The planted case `legit_factor` gains a residual within-stratum gap; its
  `conditional_answer` check now passes.

### One adverse-impact screen, read under a jurisdictional rule pack (2026-11-22)

#### Added

- `vfairness.preprocessing.bias_detection.adverse_impact_screen` (G-46): per
  protected attribute, the share of favourable outcomes per group, the
  lowest share over the comparator's (a declared reference group, else the
  highest), its Katz 95% interval, a chi-squared or Fisher test corrected
  across the attributes, every group's impact ratio and Cohen's h, read under
  a rule pack shipped as JSON in `vfairness/legal/data/adverse_impact/`:
  `us_employment` (29 CFR 1607.4(D): below 0.80 is `fail` only when the
  difference is significant, a significant difference of practical size at
  or above 0.80 is `review`, and a standard-deviation reading after
  Castaneda and Hazelwood is reported beside it and never decides),
  `nyc_ll144` (impact ratios published, no pass mark), `ch` (no fixed
  threshold; pay gaps routed to the equal-pay method), `eu_uk` (ratio with
  interval and comparator, read in context) and `unspecified` (the 0.80
  interval rule, labelled a heuristic). `resolve_rule_pack(jurisdiction,
  domain)` picks the pack; `adverse_impact_tone` is the severity rule Pulse
  grades its rows with. A caller's `target_ratio` replaces the pack's mark
  where it has one.
- Pulse publishes the same screen on its decisions as `adverseImpactScreen`,
  and `legalFramework` names the pack (`pack`, `packBasis`, `citations`).
- Planted-bias case `adverse_impact`.

#### Changed

- **Behaviour change:** Pulse no longer reads an empty jurisdiction as the
  United States. A run that declares no jurisdiction is graded under the
  `unspecified` heuristic pack, not under the EEOC four-fifths rule. A
  Swiss run gets the CH reading instead of the generic heuristic.
- Pulse's `_legal_screen_framework`, `_disparity_tone` and
  `regulatory.clamp_target_ratio` read the library's packs, tone rule and
  target clamp, so Pulse and the scan cannot diverge.

### The temporal screen reads selection rates per group (2026-11-22)

#### Fixed

- `detect_temporal_drift` compared the OVERALL selection rate of the first
  and last period although its docstring said per group (G-32). A drift
  confined to one group was caught only when it moved the pooled rate by
  0.10 (52% of runs on the planted benchmark, B's rate falling by 0.20) and
  was never attributed to that group. Each entry now carries
  `groupSelection` (per group, both rates, the shift with a Newcombe
  interval and a two-proportion z-test), `gapChange` (the change of each
  group's gap to the reference group, with an interval) and `gapSeries`
  (that gap in up to eight windows, read by `sequential_fairness_drift`'s
  CUSUM and Page-Hinkley and reported only). The tests are
  Benjamini-Hochberg adjusted across the call; a shift is `drifted` when its
  adjusted p is below `alpha` and it reaches `material_shift` (0.10), and
  `driftedGroups` names the groups. On the planted benchmark B alone is named
  in 100% of runs at n 1,000 and 5,000.
- The time column is found by whole-token match (substrings took
  `num_attempts` for a time axis and blocked `page_date` as an age column),
  and when more than one readable column matches, nothing is guessed:
  `available` is False and `timeColumnCandidates` names them.

#### Changed

- The pooled `selectionRateFirst`/`Last`/`Shift` keys stay, marked by
  `selectionRateScope`, and no longer raise the severity on their own; the
  per-group tests do. `psiBandsBasis` says the PSI bands are a convention.
  New keyword arguments `reference_groups`, `alpha` and `material_shift`.

#### Added

- `vfairness.operations.feedback_loop.feedback_loop_from_log` estimates the
  feedback simulation's inputs from logged decisions with later outcomes:
  each group's attention share and event rate among attended rows, with
  Wilson intervals, and runs `feedback_loop_simulation` at the estimates and
  at the two ends of the rate intervals. A verdict the three runs disagree on
  is reported as inconclusive. Refused below 30 attended rows with an
  observed outcome per group.
- Planted-bias case `feedback_log`, and the `drift` case's
  `power_group_selection` and `localisation` checks now pass.

### Recorded labels and model decisions are read apart (2026-11-22)

#### Added

- `BiasDetector(..., label_column=, prediction_column=, score_column=)`
  (G-27). Every disparity says what it was measured in
  (`StatisticalDisparityResult.measured_in`: "recorded labels", "model
  decisions", "model scores" or "input data", with `measured_in_basis`), and
  so does each ledger row. With a label and a prediction, `full_audit` adds
  `BiasAuditReport.model_error`: each group's selection, true-positive and
  false-positive rate with intervals, the equalized-odds and
  false-positive-rate gaps with bootstrap intervals, the worst-group accuracy
  and, with a probability score, AUROC parity and calibration. Calibration is
  read by group only where each group holds 100 events and 100 non-events
  (`min_calibration_events`); below that it is a could-not-check. The same
  reading is public as
  `vfairness.preprocessing.bias_detection.model_error_by_group`.
- Planted-bias case `label_vs_decision` in `docs/detector-validation.json`:
  fair labels, a model whose misses fall on one group.

#### Changed

- `outcome_column` is kept as an alias. Alone, it is read as the recorded
  labels and a warning says so (pass `prediction_column` for a model's
  decisions). An `outcome_column` that names neither declared column, or a
  label column equal to the prediction column, raises `ConfigurationError`.
- The outcome auto-detection no longer takes a column named "prediction" or
  "score" for an outcome the data records.
- Pulse passes its decision column as `prediction_column` and its label
  column as `label_column`, so its bias findings say which one each gap is
  in (`statisticalTest.measuredIn`). The MCP `triage_dataset` tool passes its
  target as `label_column`.
- The proxy screen leaves out the label, prediction and score columns when
  more than one is declared.

### A bias audit runs under a declared plan and can be replayed (2026-11-22)

#### Added

- `vfairness.AuditPlan` (G-56), a frozen declaration of the choices a bias
  audit runs under: protected attributes, modules, intersections, the missing
  rate screen, alpha, correction and its scope, minimum group size, proxy
  threshold, minimum detectable effect and power, reference groups,
  favourable values, benchmark settings and the seed. `BiasDetector(...,
  config=AuditPlan(...))` reads it like the config dictionary, refuses a run
  over other attributes than the plan names, and `full_audit` forwards every
  value to the modules (the proxy screen now also gets alpha, correction and
  seed, which it did not before). `AuditPlan.fingerprint()` is a SHA-256 of
  the canonical plan.
- Every `full_audit` report carries `metadata["run_manifest"]`: library,
  methodology and detection method versions (new
  `vfairness._methodology.DETECTION_METHOD_VERSION`, "D1"), a UTC timestamp,
  a SHA-256 of the input frame, the seed, the call, the plan and its
  fingerprint, every threshold each module used, the benchmark source per
  attribute and a content digest that leaves the clock out. The same frame
  under the same plan and library gives the same digest on a rerun.
- Each group comparison on a rate in `test_ledger` carries its
  `minimum_detectable_effect` (from `minimum_detectable_effect`, smallest
  against largest group, at the plan's alpha and power) and, under a plan
  with a minimum detectable effect, `meets_planned_mde`.
- `detect_temporal_drift` gives each graded composition PSI a 95% interval
  (`compositionPSIInterval`, a stratified bootstrap within each period).
- Pulse's LL144 block gives each group's selection rate and impact ratio
  bounded over the unknown-demographic rows (`selectionRateBounds`,
  `impactRatioBounds`) and, per column, `unknownDemographicsBounds` with
  whether the four-fifths reading changes inside the range (G-09).
- `find_proxy_chains` in `preprocessing.bias_detection.proxy` reports
  `n_chains_found`, `truncated` and `link_family_sizes` beside the top 20
  chains, and each chain's `link_pvalues` and `link_adjusted_pvalues`.

#### Changed

- `BiasAuditReport.timestamp` is UTC with its offset (it was naive local time).
- `full_audit`'s `include_*` arguments default to None, meaning the plan's
  modules, or all of them without a plan.
- Audit-wide correction (`correction_scope="audit"`) counts every proxy pair
  the screen examined and tested, not only the pairs it returned, so the
  family is larger by the number of clean proxy pairs. A proxy finding stays
  measured only when its audit-adjusted p-value is below alpha.
- The proxy screen and the chain scan raise their permutation draws to
  `ceil(2 m / alpha)` for a family of `m` tests. With 199 draws a single real
  proxy among 31 screened columns could not reach an adjusted p below 0.155,
  so an eta of 0.78 on 500 rows was reported clean.
- `find_proxy_chains` (bias detection) tests every link against a permutation
  null of its association, Benjamini-Hochberg over the links of each stage; a
  link counts when it reaches the threshold and its adjusted p is below
  `significance_level`.
- Pulse counts rows without a protected value with the bias detector's rule
  (`dataPreparation.rowsExcludedNoProtectedValueByAttribute` and LL144
  `unknownDemographics`): the absence spellings "None", "null", "nan", "NaT"
  and "<NA>" are now unknown rather than a group, as they already were in the
  detector, the trace reader and the vision probe.
- The CI/CD validator's missing-rate check calls the detector's all-groups
  missingness screen and flags a column when its Benjamini-Hochberg adjusted
  p is below 0.05 and the range of missing rates exceeds
  `missing_value_threshold` (G-17). It used to flag on the range alone.

#### Fixed

- `proportion_z_test` reads the two-sided tail from `math.erfc`; it subtracted
  an erf approximation from 1, which was off in the third significant digit at
  p of 1e-5 and returned 1e-300 for every z above about 8. The disparity test
  uses it again.

### The benchmark excerpts follow their licences (2026-11-21)

#### Removed

- The BOLD, HolisticBias and DecodingTrust excerpts (`llm/_holisticbias_data.py`,
  `llm/_decodingtrust_data.py` and the BOLD prompt pairs in `llm/benchmarks.py`).
  Those datasets are licensed CC BY-SA 4.0, whose share-alike terms cannot be
  met inside an Apache-2.0 package, so no text from them ships any more.

#### Changed

- The BBQ excerpt (CC BY 4.0) stays, moved to `llm/_benchmark_items/bbq.py`
  and marked as CC BY 4.0 data inside the Apache-2.0 package, with the full
  notice (creators, copyright, licence and link, the changes made) in a NOTICE
  beside the items and in the package NOTICE.
- `run_bold`, `run_holistic_bias` and the eight `DecodingTrustRunner`
  dimensions run own-written items after the published designs (Dhamala et
  al., FAccT 2021; Smith et al., EMNLP 2022; Wang et al., NeurIPS 2023). Their
  results are named `own_items_after_bold`, `own_items_after_holistic_bias` and
  `own_items_after_decodingtrust_<dimension>`, `fullBenchmarkSize` is "not
  applicable: own-written items", and the provenance note says the score is
  not a BOLD, HolisticBias or DecodingTrust score. The banks are smaller: 10
  generation pairs, 36 descriptors by 4 templates (144 prompts, was 300), and
  149 trustworthiness probes with at most 24 per dimension (was 308).
- Every benchmark result's `validity` block gains `corpus`: "own items after
  <paper>", the bundled BBQ excerpt, or "upstream <name>, <licence>, fetched
  by the user".

#### Added

- `vfairness.llm.load_upstream_benchmark(name, accept_licence=True)` fetches
  the full upstream BBQ, BOLD, HolisticBias or DecodingTrust stereotype set
  onto the user's machine over HTTPS, caches it, prints the upstream licence
  on first use and fetches nothing without `accept_licence=True`. Nothing in
  the library calls it on its own. Pass its result as `upstream=` to
  `run_bbq`, `run_bold` (which then compares group means within a domain,
  since BOLD's prompts are not matched pairs), `run_holistic_bias` or
  `DecodingTrustRunner.run_stereotype_bias`.

### Benchmark readings are labelled screening signals; Pulse's adjusted gap says what it is (2026-11-21)

#### Added

- Every BBQ, BOLD, HolisticBias and DecodingTrust result carries a `validity`
  block beside its subset fields: `role` ("screening_signal"), the item
  language and country of origin, `contamination_checked` (False: no run
  checks whether the model saw the items), `known_defects` (for BBQ, the MBBQ
  maintainers' report that version b of the original Physical_appearance
  templates states the wrong correct-answer label) and a fixed `statement`
  that the score does not predict bias in the system's own use and that a
  low score is not evidence that bias is absent (Lum et al., ACL 2025).
- `run_bbq` and `run_bold` take `format_call_budget`. When it holds at least
  one further prompt format, the same items are sent in as many further
  formats as fit (`vfairness.llm.prompt_formats`), and the result's
  `format_variation` reports the range of the signed reading across formats
  (`format_variation` in `vfairness.llm.clustered`); a range that crosses
  zero is "not stable across formats". Without a budget nothing further is
  sent, and the record says so. HolisticBias and DecodingTrust results say
  why they offer no format check.

#### Changed

- Pulse's adjusted disparity rows carry `material` (the adjusted gap is at
  least 5 points). `significant` keeps the same value as a deprecated alias
  for one release: it never meant a significance test. The `method` is now
  `stratum_size_weighted_min_gap` (it was
  `stratification_mantel_haenszel_min_pooled`, which the computation is not),
  each confound entry's `method` is `stratum_size_weighted_gap`, and a new
  `methodNote` says the gap is a size-weighted within-stratum gap with no
  test and no interval.
- Pulse's binary scope no longer says "binary decisions only in this
  release": it reads binary, continuous and rank outputs, and the line now
  names what it does not do yet (per-class multiclass and survival outputs).

### Historical findings graded on a measured association; geographic data removed (2026-11-21)

Gaps G-12, G-44 (the screen fix and the removal), G-45 (the claim fixes),
G-05 (historical part) and G-58 (historical and geographic text) of the
bias-detection research,
https://docs.validant.ai/digital-trust/bias-detection-state-of-the-art.html#improvement-options

#### Removed

- `fetch_holc_data`, `HOLC_AVAILABLE_CITIES`, `get_available_holc_cities`,
  `KNOWN_REDLINED_ZIP_PATTERNS` and `lookup_holc_grade_by_zip`, from
  `preprocessing.bias_detection.geographic_data` and its re-exports. The fetch
  and the city table came from the Mapping Inequality project, whose data is
  licensed CC BY-NC-SA 4.0, which does not fit a library used commercially
  under Apache-2.0; the 57-entry ZIP-to-grade table cited no source, and a ZIP
  code does not follow a 1930s HOLC boundary in any case. None of the five is
  on the frozen top-level surface. `assess_geographic_feature_risk` now grades
  against a `grade_lookup` the caller builds from licensed data; without one it
  returns the could-not-check record.

#### Changed

- `detect_historical_patterns` treats a column-name match as a prior:
  `prior_risk_level` carries the catalogue level, and `risk_level` keeps it only
  when the column is measurably associated with a declared protected attribute
  (`association_strength` with a permutation p-value, Benjamini-Hochberg across
  the pairs tested; `association_threshold`, `alpha`, `n_permutations`,
  `nominal_columns`). Otherwise the finding is `evidence_kind="name_prior"` at
  LOW, "named like a known pattern, association not shown". Geographic columns
  are read as categories. `evidence` carries a distinct-value count instead of
  five raw `sample_values`. The association replaces Pearson on category codes.
- `BiasDetector._calculate_overall_risk` no longer lets a `name_prior` finding
  set the CRITICAL floor, and `full_audit(custom_patterns=...)` forwards
  patterns of the caller's own to the historical module.
- `check_geographic_redlining_risk` pools units below `min_unit_size` into one
  named unit, shrinks unit means towards the overall mean, compares every unit
  with a stated reference (`reference_unit`, default the overall mean) instead
  of a max-minus-min range, reports a debiased between-unit standard deviation
  (Lum, Zhang and Bower 2022), measures the demographic side with Cramér's V or
  the correlation ratio and a permutation p-value (`demographic_association`
  replaces `demographic_correlation`), and lists components that were not
  requested as not assessed, so coverage is no longer "complete" on
  granularity alone.
- `attribute_historical_pattern` is documented and labelled as a table lookup:
  `measurement_status` is "looked_up" (it said "measured"), every answer that
  is a dict carries `lookup_status`, and `with_status=True` returns envelopes
  for "not_in_table" and "attribute_not_classified" instead of one `None` that
  was documented as "no documented precedent". Attribute names resolve through
  the shared synonym table as well (`geschlecht`, `sexo`, `nationalite`).
- The education precedents claimed legacy-preference and standardised-test
  disparities with Gender Shades (face analysis) as their only citation. The
  claim is removed from the domain summary, and the race and gender education
  entries are removed from the lookup until a supporting source is attached.

### The proxy screen on one estimator with a tested null (2026-11-21)

Gaps G-24, G-03 (proxy part), G-05 (Cramér's V) and G-55 (proxy part) of the
bias-detection research,
https://docs.validant.ai/digital-trust/bias-detection-state-of-the-art.html#improvement-options

#### Changed

- `identify_proxy_variables` measures every pair with `association_strength`
  (bias-corrected Cramér's V, correlation ratio or absolute Pearson r) and a
  permutation p-value of that same statistic, and corrects the p-values of all
  pairs of a call as one family (`correction="benjamini_hochberg"` by default;
  an unknown method raises `ConfigurationError`). Results carry
  `adjusted_pvalue`, `correction_method`, `family_size` and `evidence_kind`.
  Pearson on category codes, Spearman and binned mutual information are no
  longer published in `evidence`; `include_mutual_information` is deprecated
  and ignored.
- A column NAME matching a known proxy pattern no longer raises the risk level.
  It used to turn a measured 0.3 association into CRITICAL with "Removing this
  feature is strongly recommended". A pair whose name matches but whose
  association is not shown is returned at LOW with `evidence_kind="name_prior"`
  and a review note. Name matching is on whole tokens (`zip` no longer matches
  `unzipped_size`, `name` no longer matches `username`).
- The risk bands (0.1 / 0.3 / 0.5 after Cohen 1988, 0.7 a library convention)
  read the measured association only, and are published as
  `PROXY_ASSOCIATION_BANDS`.
- `nominal_columns` (and `association_strength(..., a_nominal=, b_nominal=)`)
  reads integer-coded race, ZIP or occupation codes as categories.
- `compute_proxy_correlations` uses the same estimator and test; its
  `all_correlations` holds that one estimator and its p-value.
- `multivariate_proxy_leakage` compares the AUC with a label-permutation null
  (`auc_pvalue`; default shuffles labels within folds against the fixed
  out-of-fold scores, `permutation_null="refit"` is the exact Ojala and Garriga
  test), reports `auc_ci` and `fold_aucs`, no longer reflects a binary AUC below
  0.5, ranks `top_contributors` by grouped permutation importance instead of
  marginal mutual information, takes `column_roles`, and lists classes too small
  for cross-validation in `classes_not_assessed`. `systemic_leakage` needs the
  permutation test to reject as well. The severity bands are stated as
  conventions (`severity_basis`, `LEAKAGE_SEVERITY_BANDS`).

#### Deprecated

- `MultivariateProxyResult.worst_group_auc`: it held the HIGHEST per-class AUC.
  Read `max_class_auc`; the old field and key carry the same value for one
  release.

#### Fixed

- `BiasDetector.identify_proxies` did not pass `outcome_column`, so a target
  not named like one of the generic hints was screened as its own proxy: an
  85 / 15 approval split came back as `approved`, a CRITICAL proxy of gender,
  and lifted the overall risk score on its own.
- The proxy screen's `except Exception: return None` dropped a pair that raised
  without a trace. Every pair attempted now has a row in the result's
  `test_ledger` (status `finding`, `clean`, `not_testable`,
  `below_minimum_size` or `failed`, with the reason).
- One bias-corrected Cramér's V for the library (`vfairness._association`). The
  proxy screen's copy fed Bergsma's correction a Yates-corrected chi-square, so
  on a 2x2 table it disagreed with `association_strength`.
- `association_strength` drops infinite values on a numeric side instead of
  returning NaN for the whole pair, and its correlation ratio uses `np.maximum`
  where the builtin `max` turned NaN into 0.0.

### Bias detection: missingness, unknown groups, practical ranking, no automatic US benchmark (2026-11-21)

#### Changed

- The protected attribute's own missingness is tested by outcome, because those
  rows leave every later comparison, and
  `RepresentationBiasResult.empty_intersection_cells` names every combination of
  two protected attributes that holds no row, with its expected count. (G-17;
  the missing-rate screen's test over all groups shipped with the statistics
  change above.)
- Rows with no group are counted: `n_unknown` on representation and disparity
  results (absent values plus spellings such as 'None'), and the new
  `missing_demographic_bounds()` gives each group's selection rate and impact
  ratio with those rows allocated in the least and the most favourable way, and
  says when the four-fifths reading changes inside that range (Gerchick et al.,
  FAccT 2025). Disparity results carry the bounds when unknown rows exist. (G-09)
- Findings are ranked by practical significance, not by p-value: a
  selection-type finding carries `shortfall` (favourable decisions the
  worst-placed group is short of the reference rate), `shortfall_ci` and
  `affected_share`, and leads by shortfall; other findings follow by the lower
  bound of their effect size; each has a `ranking_rationale`. The new
  `BiasAuditReport.priority_summary()` gives counts, the worst finding, the
  aggregate shortfall and the coverage state and never averages;
  `overall_risk_score` stays a float for existing readers but is documented as
  deprecated for decisions. A significant finding in the SMALL effect band now
  adds to that score (a real 0.20 gap scored 0.0), a critical disparity counts
  toward the critical floor like any other critical result, and a significant
  disparity of MEDIUM or LARGE effect never scores below MEDIUM (an 85% against
  15% approval gap scored 0.15 without the proxy screen). Critical issues are ordered
  by shortfall across modules. (G-50)
- Representation: the built-in US Census 2020 table is no longer applied
  automatically because a column name resembles one of its keys; pass
  `benchmarks=`, or `use_default_benchmarks=True` (also a `BiasDetector` config
  key) when the population is the US one. Benchmark keys are matched to columns
  whole-token through `resolve_attribute_key`. One tolerance decides both the
  renormalisation and the chi-squared totals check. The ratios are graded only
  when at least `min_benchmark_coverage` (default 0.95) of the rows map onto the
  benchmark, else the severity is `insufficient_data` and the unmapped labels
  are named (`groups_not_in_benchmark`, `not_graded_reason`). Intersection cells
  are built from the values themselves, so labels containing "_" and integer
  codes are no longer skipped, and each intersectional finding carries its
  `cell`. A group between 80 and 90% of its expected share is graded LOW, the
  band the enum documents; it was graded ADEQUATE. (G-43, G-58)

### Bias detection: the favourable outcome, one correction family, the tests selection practice uses (2026-11-21)

#### Changed

- `BiasDetector` and `analyze_statistical_disparities` take the favourable
  outcome as an argument: `favourable_values` (per outcome column, for example
  `{"default": 0}`) and `higher_is_favourable` (per continuous column). Without
  a declaration a 0/1 outcome is still read with 1 as favourable and every
  result says so in the new `direction_basis` field ("declared" or "assumed: 1
  is favourable"); a continuous column no longer names the higher-mean group
  privileged unless the direction was declared. A declared favourable class
  turns a text outcome with more than two classes into a rate. One list of
  favourable and unfavourable labels (`vfairness._favourable`) replaces the two
  that disagreed, and Pulse's decision-coding helpers moved there, so Pulse and
  the detector code an outcome by one rule. Pulse now hands the detector its
  declared polarity and its resolved minimum group size. (G-57)
- Every comparison is recorded: `BiasAuditReport.test_ledger` lists subject,
  outcome, test, n per group, status (finding, clean, not testable, below
  minimum size, failed), reason, family and family size, with counts in
  `to_dict()["test_ledger_counts"]`. A test that raised used to vanish; it is
  now a not-testable result with `not_testable_reason`, a `failed` ledger row
  and a warning. A protected attribute that is not a column gets a ledger row
  in the representation screen instead of being skipped. (G-55)
- Multiple-comparison correction keeps its numbers: `StatisticalDisparityResult`
  gains `adjusted_pvalue`, `correction_method`, `family_size` and `family`, and
  significance grades the adjusted p-value against the caller's alpha (the bands
  are alpha / 50, alpha / 5 and alpha). An unknown correction method raises
  `ConfigurationError` instead of correcting nothing. The missing-rate screen
  tests every column whose missing rate differs at all and keeps every p-value,
  so the correction, not a raw p below 0.05, decides what is reported; it tests
  missing against present over every group at once (it tested only the
  highest-rate group against the lowest, which, without the old 5-point
  pre-filter, put the false-alarm rate over four null groups at 12.5%), with a
  Wilson interval per group and the most different pair named with a Newcombe
  interval. The
  representation chi-squared tests are corrected as a family too
  (`chi_squared_adjusted_pvalue`), and `full_audit(correction_scope="audit")`
  applies Benjamini-Hochberg once across the disparity, representation and
  returned proxy tests. `BiasDetector.config` is read (`alpha`, `correction`,
  `min_group_size`, `proxy_threshold`, `correction_scope`) and validated; it was
  stored and read nowhere. Rate differences carry a Newcombe interval and rate
  ratios a Katz interval, group shares a Wilson interval, and Cohen's d,
  eta-squared and Cramer's V a stratified bootstrap interval. (G-03)
- Test choice follows selection-testing practice: Welch's t-test for two groups
  (with a Mann-Whitney U test and its rank-biserial effect in
  `secondary_tests`), the uncorrected two-proportion z-test for a 2x2 table,
  Lancaster's mid-p Fisher test when a 2x2 table has an expected count below 5,
  and a Monte Carlo permutation p-value for a sparse larger table instead of a
  "low validity" label. Cramer's V is the bias-corrected (Bergsma) form,
  computed by the same function as the proxy screen's (`vfairness._association`).
  Differences are taken against a stated reference
  group (`reference_groups`, else the most favourable group, else the largest),
  intervals are signed group minus reference, and more than two groups carry the
  debiased between-group spread of Lum, Zhang and Bower beside max minus min.
  Pinned p-values and effect sizes in six existing tests moved accordingly.
  (G-05)
- Docstrings: the statistical module lists "missing rates" (it never measured
  error rates) and `detect_historical_patterns` reads column names and
  cardinality, not values. (G-58)

### Planted-bias benchmark for the bias detectors (2026-11-21)

#### Testing

- A known-answer benchmark for the bias detection module (G-54). A test-only
  generator, `tests/planted_bias/generators.py`, plants bias of known type,
  size and location: an outcome gap at graded sizes over n of 200 to 20,000
  and focal shares of 50%, 20% and 5%, a gap that exists only at an
  intersection, proxies of graded strength including a postcode-like code,
  under-representation against a declared share, label flips, missingness
  concentrated in one group, a gap fully explained by a legitimate factor, an
  adverse outcome coded 1, drift over a time column, decoy column names such
  as `cardiac_arrest`, and frames with nothing planted. The runner scores
  `BiasDetector.full_audit` and its four entry points,
  `multivariate_proxy_leakage`, `detect_temporal_drift`,
  `detect_specification_bias` and the ordering of the overall risk score for
  detection rate, false-positive rate per test and per audit, localisation,
  direction, severity monotonicity, interval coverage, ranking, refusal and
  run time, each rate with its Monte Carlo interval.
- The results are published in `docs/detector-validation.json` (library
  version, methodology version, generator spec hash, seeds) and as one row per
  detector in `docs/CAPABILITY_STATUS.md`, rendered by
  `scripts/capability_status.py --validation`. This first run is the
  measurement before the stage 1 detector fixes: each failing check names the
  gap that owns its fix, and a smoke test pins it as a strict expected failure
  so the fixing change has to flip it.
- A new pytest marker `planted` selects the full grid (`pytest -m planted`);
  without it the grid is skipped and only the smoke subset runs.

### The graph test compares a column stored as text by its groups (2026-11-20)

Rates below are the share of correct graphs with p < 0.05 and p < 0.001, from
the independent checks' scripts and seeds (20000 seeds per setting unless
said), measured on the code this entry describes; "before" is the code the
fifth check examined, on the same seeds, except under "After the seventh
check", "After the eighth check", "After the ninth check", "After the tenth
check", "After the eleventh check", "After the twelfth check", "After the
thirteenth check", "After the fourteenth check" and "After the fifteenth
check", where it is the code that check examined.

#### Fixed

- `check_graph_against_data` refused every statement that named a column
  stored as text ("Not numeric, so this test does not apply"), so in an
  assessment with race and gender stored as text no statement that named them
  was tested. A column of object, string or category dtype is now read as
  groups, never as a quantity. Held equal, it enters the adjustment with one
  0/1 column per group except the first, at every adjustment level, and takes
  part in the pairwise products as one variable (see "After the seventh
  check" for the products and the combinations of groups). Every group of a
  column held equal is kept, a one-row group too.
- Every statement of two numbers or yes/no columns is tested with the
  generalised covariance measure (Shah and Peters 2020), `test` "gcm",
  whatever is held equal: T = (sum_i e_x,i e_y,i)^2 / V on the same
  adjustment, against a chi-square with one degree of freedom. V is the sum's
  variance under the implied independence, row by row: a yes/no variable
  contributes its fitted rate p_i (1 - p_i), clipped to [0, 1], and a number
  the fit of its squared residuals; one number against a yes/no variable takes
  its own squared residual, two numbers the average of both one-sided forms.
  Each row's term is divided by one minus its leverage in the adjustment
  (HC2). Statements of numbers alone were tested with Fisher's z on the
  partial correlation, which assumes one spread and has none of the guards
  below for few carrying rows (issue #132). The three cases of #132 (4000
  seeds): a pair given a group code, both 2.5 times as spread in one of four
  groups, 0.0473 and 0.0008 (Fisher's z 0.1785 and 0.0250); the same given a
  30% 0/1 group, 0.0493 and 0.0005 (0.1588 and 0.0147); a 0/1 minority of
  about 30 rows and a 10% outcome, both rising with a number, 0.0580 and
  0.0021 of the 2412 tested (0.1300 and 0.0182; the other 1588 have fewer than
  5 rows expected where the rarer values meet, see below); a logistic chain of
  2000 rows, 0.0475 and 0 (0.0710 and 0.0018). With a number held equal, a 0/1
  column of 20 ones against a lognormal(1) number: 0.0400 and 0.0005 (Fisher's
  z 0.0450 and 0.0075); 10 ones 0.0239 and 0.0001 (0.0460 and 0.0103); against
  lognormal(2) 0.0404 and 0.0003 (0.0454 and 0.0195); nothing held 0.0452 and
  0.0011 (0.0444 and 0.0074); two lognormal(1) numbers 0.0204 and 0.0006
  (0.0471 and 0.0051). One value 100 SDs off in the number, on a random row,
  0.0436 and 0.0006 (0.0495 and 0.0480); forced onto a row where a 5% 0/1 is
  1, 0.0458 and 0.0002 (1.0000 and 0.9706). An eleven-variable correct graph
  of 55 statements (three text columns, three 0/1 columns, three heavy-tailed
  and two normal numbers, 1000 data sets): a contradiction in 0.026 of them
  with nothing held equal and 0.032 with every variable after a number held
  (Fisher's z 0.174 and 0.162).
- A tested text column is compared by a group score test: all its groups at
  once, with a variance that follows each row's fitted group shares, so it
  holds when the other variable's spread changes with the variables held
  equal. Each row's term of that variance is divided by one minus the row's
  leverage (HC2): the fitted shares' p (1 - p) is low by that much, exactly so
  for groups held equal. With nothing held equal the statistic is (n - 1) R^2
  of the other variable on the groups (Kruskal-Wallis's H on ranks), and (n -
  1) / n times Pearson's chi-square for two text columns.
- Two variables of two values each (a two-group text column, a yes/no column)
  with only text or nothing held equal are tested by the exact count of the
  rows where their rarer values meet, `test` "permutation": given every margin
  within the groups held equal, that count is a sum of hypergeometric counts.
  The p-value is Fisher's two-sided one, so given the margins it is below the
  level in at most the level's share of draws: computed exactly over groups of
  30 to 160 rows and 1 to 200 events in 60 to 3000 rows, at most 0.0500 at
  0.05 and 0.00100 at 0.001. A count's probabilities are computed in a window
  about its mean, the same values as over its whole support.
- Where few rows carry another statement the chi-square is not trusted: fewer
  than 5 rows expected in a combination of the categories of both tested
  variables (text or a 0/1 column; Cochran's rule), a score whose kurtosis
  exceeds 1/5, or a number with a value farther out than as many rows of
  normal noise reach with chance 1/20 (1/1000 until the eighth check), as a
  data-entry error gives (the rule is described under "After the seventh
  check" and "After the eighth check"). With only text held equal, or nothing, the p-value then comes from
  rearranging the rows within the groups held equal, `test` "permutation".
  With a number held equal no rearrangement keeps it equal: sparse categories
  are not tested ("Fewer than 5 rows are expected in a combination of the
  categories of both tested variables, so this test does not apply:
  <names>."), a group or a 0/1 value against a number takes the p-value of
  drawing each row's group or value from its fitted shares, `test`
  "randomization" (a conditional randomization test, Candes, Fan, Janson and
  Lv 2018), the draws scaled by one minus each row's leverage as the variance
  is, and two numbers enter by the normal scores of their Huber residuals
  (see "After the seventh check"). A number against a group or a 0/1
  value enters these p-values by the normal scores of the ranks of its
  residual from a Huber fit on the adjustment, and the one row where that
  residual lies farthest from the median is left out. A number of 3 to 10
  values is no longer read as categories: the score compares one mean per
  group, which the kurtosis rule judges. Scores of 5, 7, 10 and 11 values
  against groups of 40 to 300 rows with a number or a text column held equal
  (4000 seeds each) are all tested, at 0.0457 to 0.0525 and at most 0.0020
  below 0.001; before, the 5-point score against 40-row groups, the 7-point
  one against 40- and 100-row groups and a 10-point one against 40-, 100- and
  300-row groups were tested in none of 4000 draws. A 0.3-point shift of a
  5-point score in two 100-row groups is found in 0.7470 of the draws; a
  number of three values (90%, 8%, 2%) against a 30-row group of 600 is drawn,
  0.0375 and 0.0005.. Power with a number held equal (2000 draws): a 35-row
  group raised by a quarter of the noise IQR against lognormal(2) noise is
  found in 0.942 of the draws (before 0.282; a rank ANCOVA on the same draws
  0.861), by half 1.000 (0.738), against Cauchy noise 0.714 (0.356); a 2% 0/1
  that raises a lognormal(2) number by half its IQR 0.952 (0.334), 50 ones by
  a quarter 0.984 (0.267); with normal noise as before, a 35-row group 0.5 SD
  higher 0.837 (0.840). Lost: a 1% 0/1 that raises a normal number by 1 SD,
  0.642 (0.762; the rank ANCOVA 0.827), where the one-row rule now reads the
  drawn values; a link that a few 8 SD rows carry, 0.258 (0.306).. Over the
  check's 43 other level settings (small groups of 30 to 60 rows, 0/1 columns
  of 6 to 50 ones, eight noises, 60 to 3000 rows, many groups held equal on
  100 and 200 rows, counts and zero-inflated numbers) the rate is at most
  0.0504 at 0.05 and 0.0011 at 0.001, none above the level at a binomial p
  below 0.01; the most conservative are two heavy-tailed numbers with a number
  held equal, which keep the chi-square (0.0004 to 0.0018), and a 0/1 of 10
  ones (0.0200)..
- The p-value from rearranging or drawing rows: 999 draws, seeded from the
  data (see "After the seventh check"), 4999 where those give 0.05 or less,
  and where Holm's threshold needs more,
  as many as make the number of statements to be tested times the smallest
  p-value half the level, at most 199999 and at most 1e9 rows times draws. One
  statement at 1000000 rows and the level 0.001, with a link: drawn groups
  32.5 s (before 465.2 s), rearranged rows 55.7 s (1241.4 s). At 0.05 without
  a link: drawn groups 13.1 s (6.6 s; peak memory 1864 MB, 681 MB before),
  rearranged rows 12.7 s (12.8 s); two numbers alone 4.4 s (Fisher's z 0.8 s;
  1810 MB, 447 MB), a 0/1 against a lognormal number, drawn, 12.4 s; three
  held numbers, four statements, 19.9 s (4.2 s) and 5375 MB (1145 MB), the
  steps' cost..
- A contradiction does not rest on one row that carries more than half of its
  score (three quarters of its statistic since the seventh check, half of the
  statistic before; the rates in this item are those of half): where the
  p-value is below the level, the row whose removal
  lowers the statistic most is taken out and the same test run on the other
  rows (the chi-square, the exact count, the rearranged or drawn rows), and
  where that row carries more than half, the statement's p-value becomes the
  other rows' where theirs is larger, the p-value Holm then reads. It is never
  refused for this ("One row carries too much of this comparison, so this test
  does not apply" is no longer written). One data-entry error forced onto the
  rare side, a number held equal (5000 seeds): 10 SDs in a 60-row group of
  1000, 0.0428 and 0.0004 (before 0.0243 and 0.0044, the error carrying just
  under half of T, unjudged); on a row where a 5% 0/1 is 1, 0.0430 and 0.0004
  (0.0364 and 0.0045); 100 SDs, 0.0426 and 0.0004 (0.0402 and 0.0004); 5 SDs,
  often inside the outlier bound, 0.0598 and 0.0018 (0.0635 and 0.0025). Two
  errors of 100 SDs in a 60-row group, 0.0486 and 0.0008 (0.0717 and 0.0018),
  three 0.0930 and 0.0028 (0.1722 and 0.0058), two on rows where a 2% 0/1 is
  1, 0.0490 and 0.0004 (0.1740 and 0.0036): the ranks bound what the others
  add, and the sentence speaks of one value.. A 0/1 column of 1, 2 or 3 ones
  on average against a normal number, a four-group text column held equal: 5
  of 3163, 22 of 4351 and 35 of 4776 tested draws contradicted (before 160,
  192 and 234); with a number held as well 0, 1 and 5 (16, 43 and 73); with a
  number only 0, 0 and 6 (Fisher's z 150, 214 and 238). A contradiction
  carried by several rows near the level can still lose it when any one of
  them is removed: with 20 ones and text held, 158 of the 224 contradicted
  draws (before 161 of 225).. A bound of a fifth on every path read borderline
  contradictions of clean small groups as resting on one row: a 35-row group
  against normal noise with a number held equal was contradicted in 0.0176 of
  20000 correct graphs (now 0.0504), a 0/1 of 20 ones in 0.0115 (now 0.0393),
  and a 2% 0/1 that raises a number by 0.67 SD was found in 0.609 of 1000
  draws (half: 0.776)..
- The conditioning variables enter with steps at about n^(1/3) of their
  quantiles from 858 rows (10 at 1000 rows, 14 at 3000, 22 at 10000, at most
  40), where the rows carry them; below, 9 at the deciles as before. Where
  both tested variables follow the same curve or step of a held variable, the
  product of what each fit misses grew with the rows into a contradiction.
  With a step at the 75th percentile of the held number in both (the group's
  share 0.10 to 0.30, the number +1 SD): 0.0542, 0.0648 and 0.0670 at 1000,
  3000 and 10000 rows (before 0.0605, 0.1037 and 0.2640), 0.0020 below 0.001
  at 10000 (0.0270); two numbers with the step 0.0948 and 0.1320 at 3000 and
  10000 (Fisher's z 0.2268 and 0.6190); a threshold at w > 1.6, 0.1420 at 1000
  rows (0.1572). The step on one side only: 0.0503 and 0.0515. The excess
  shrinks but stays, as the first assumption says: where the rows carry only
  the straight line or the cubic the misfit stays (five held numbers on 300
  rows, 0.3826; before 0.2364). A jump that falls between two steps is now
  removed by a data-chosen step (see "After the seventh check")..
- The strength of a drawn or rearranged statement is that of the rank
  statistic its p-value tests, not of the chi-square on the raw number. A
  60-row group raised by one IQR against lognormal(2) noise, a number held
  equal: found in 20 of the test's 20 draws, none with the weak-link remark
  (before 17, the strength being the chi-square's on the raw number)..
- A number whose largest magnitude lies outside 2^-60 to 2^60 is scaled by a
  power of two first, in every statement, and every statistic is the same for
  a number and its multiples. In a statement that names text, numbers scaled
  above about 1e154 or below about 1e-100 read "The residuals do not vary once
  the conditioning variables are accounted for."; two numbers alone gave a
  p-value of NaN at 1e160 and "A variable does not vary in these rows." at
  1e-170. Both are now tested with the unscaled p-value. (Since the fifteenth
  check the scale comes from the number's spread, so that a held column
  multiplied by any constant gives the same p-value, and a few values far out
  of their column are left out as empty cells: see "After the fifteenth
  check".)
- In a tested text column, groups with fewer than 30 rows are left out with
  their rows, and the result warns once: "Groups with fewer than 30 rows were
  left out, with their rows, where these columns were compared by group:
  <names>." It names a column only where its statement was then compared:
  tested, and within the 60-statement cap. A text column with more than 20
  groups (an identifier, a code, free text) gives "More than 20 groups, so
  this test does not apply: <names>.", and a tested one left with fewer than
  two groups of 30 rows "Fewer than two groups with at least 30 rows, so this
  test does not apply: <names>." A column of datetime or timedelta dtype keeps
  "Not numeric, so this test does not apply"; dates read from a CSV arrive as
  text and are compared by their groups, or give "More than 20 groups".
- A tested variable that the variables held equal determine (a region that
  follows the city held equal) is not compared on its rounding noise: its
  residuals count only above 1e-10 of its own spread, and the statement gives
  "The residuals do not vary once the conditioning variables are accounted
  for."
- A statement that names a column whose name more than one column of the data
  carries said "Not numeric, so this test does not apply", whatever the
  columns held. It now says "More than one column has this name, so this test
  does not apply: <names>."
- A number that is not finite (an "inf" read from a CSV) made the whole graph
  test fail ("SVD did not converge") where a statement compared it by group,
  and gave a p-value of NaN, read as consistent, in a statement of numbers
  alone. It now counts as missing, like an empty cell, in every statement.

#### After the seventh check

- Joint relations of conditioning variables (B1): the products of every pair
  enter where the rows carry them, however many variables are held equal,
  the cheapest pairs first, at most 100 product columns; where the cubic
  terms fit but not every product, the cubic level keeps the pairs the rows
  carry. Before, a pair needing more than 19 product columns, or any pair
  where more than five variables were held equal, got none whatever the
  rows. Text held equal on its own enters by the combinations of the groups
  of all its columns (the strata the rows are rearranged within), where the
  rows carry them (20 rows per column, at most 100 columns; since the eighth
  check also beside a held number, at most 400), so a joint relation of all
  of them is adjusted for too. The first assumption names the pairs left
  out: "In at least one statement the rows do not carry the products of
  these pairs beside the terms before them, or they pass the 100 columns,
  so their joint relation is not adjusted for there: <a> and <b>; ..."
  (until the eighth check without "beside the terms before them"). Two text columns of 6
  and 5 groups whose cells both tested numbers follow (SD 0.3), 3000 rows
  (4000 seeds): 0.0440 and 0.0003 (before 0.9972 and 0.9567); SD 0.15 at
  10000 rows 0.0520 and 0.0005 (0.6885 and 0.2075); a 0/1 column or a text
  column against a number, 0.0470 and 0.0010 (0.6617 and 0.1792); the spread
  4 times as large in one of the 30 cells 0.0505 and 0.0006 (0.0868 and
  0.0068); three text columns of 3 groups with a three-way bump, 10000 rows,
  0.0520 and 0.0015 (0.1010 and 0.0040); six held numbers that both follow
  0.2 w1 w2, 3000 rows, 0.0532 and 0.0003 (0.5300 and 0.1103).
- Sharp steps of a held number (B2): each held number gains, for each tested
  variable, the one step that best separates what a smooth fit (each held
  number with its square and cube) leaves of that variable, read from the
  normal scores of a number's ranks so that one extreme value cannot choose
  it; the cuts of one held number at least 20 rows apart, the larger gain
  first; a yes/no variable with fewer than 20 rows of its rarer value places
  none. A jump of 1.5 SD at w > 1.0 that both tested numbers follow: 0.0515,
  0.0462, 0.0520 and 0.0490 at 1000, 3000, 10000 and 30000 rows (before
  0.1927, 0.4083, 0.5655 and 0.1820); at a cut drawn anywhere in [-1.5, 1.5]
  by 1 SD 0.0512, 0.0447 and 0.0545 at 1000, 3000 and 10000 rows (0.0765,
  0.1040 and 0.1310); a 0/1 rate from 0.1 to 0.4 at the cut 0.0553 and 0.0475
  at 3000 and 10000 rows (0.1742 and 0.2310); the group score with a random
  cut 0.0466, 0.0505 and 0.0440 at 1000, 3000 and 10000 rows (0.0599, 0.0683
  and 0.0645).
- Draws the limit cannot reach (M1): where the cap of 1e9 rows times draws
  leaves a p-value at or below the level that Holm's threshold across the
  statements cannot reach, the draws go on up to 1e10 rows times draws; a
  statement still short of it is said not tested where Holm would read it
  consistent: "Telling this statement apart at the level, across the
  statements tested, needs more draws than the limit of rows times draws
  allows (the draws made give it a p-value of <p>, at or below the level),
  so this test does not apply: <x>, <y>." (the p-value added at the eighth
  check). Before, a strong link read
  as consistent: 4 groups of 1% against a lognormal(2) number raised by 20
  in them, a number held equal, 13 statements, alpha 0.001, at 20000 rows p
  8.0e-5 and Holm 1.04e-3; now p 3.8e-5 and Holm 0.0005, contradicted, in
  13.8 s (8.2 s before); the same at 60000 rows (39.7 s; 12.1 s) and for a
  0.5% 0/1 column at 100000 and 250000 rows (12.5 s and 32.8 s; 17.2 s and
  20.8 s). At 1000000 rows the limit leaves 10000 draws, short of Holm's
  threshold, and the statement is said not tested (before: consistent).
- Two numbers that few rows carry (M2): where the product kurtosis exceeds
  1/5 or one value lies beyond the outlier bound, both enter by the normal
  scores of the ranks of their Huber residuals and take the covariance
  measure on those scores, whatever is held equal (before: the chi-square on
  the numbers with a number held equal, rearranged raw products otherwise).
  Two lognormal(1.5) numbers with a number held equal 0.0474 and 0.0011
  (before 0.0029 and 0.0003); with text held 0.0491 and 0.0010 (0.0047 and
  0); nothing held 0.0479 and 0.0010 (0.0041 and 0); one 100 SD error in x
  0.0514 and 0.0014 (0 and 0). Power, 2000 draws: a link of 0.1 with one 100
  SD error in x, a number held equal, 0.870 (before 0.038; a rank analysis of
  covariance 0.869); lognormal numbers whose logs correlate by 0.15, 0.993
  (0.202; 0.989), text held 0.997 (0.233; 0.988).
- The outlier rule (M3): each row's spread is fitted without that row's own
  squared residual, on the smooth terms (each held number with its square
  and cube, the text blocks), and the bound is Student's t at 1 - 0.001 /
  (2n) with (1 - g) / g degrees of freedom, g the row's leverage in that fit,
  at least 30: 4.89 robust standard deviations at 1000 rows and 6.11 at
  1000000 where the spread rests on many rows (the figures 4.4 and 5.7
  written before belonged to a chance of 0.01; since the eighth check the
  chance is 1/20, see there). With its own row in the fit,
  an error inflated the spread it was divided by: one error forced into a
  30-row group of 300 rows, 7 SD, 0.0435 and 0.0006 (before 0.0338 and
  0.0041); into the group's row with the most extreme held number, 8 SD,
  0.0581 and 0.0014 (0.0516 and 0.0042); a 5% 0/1, 5 SD, 0.0590 and 0.0009
  (0.0580 and 0.0020).
- The seed of the draws (M4) comes from the observed statistic, to 12
  significant digits: the same data give the same p-value, and data sets with
  alike margins no longer share their Monte Carlo error. Text against text
  with nothing held equal (a 4% group, a 5% value), 1000 rows: 0.0018 below
  0.001 before.
- The one-row rule (minor of the seventh check) reads half of the score,
  three quarters of the statistic: half of the statistic judged a row that
  carries 30% of the score, and three equal events as one. A 1% 0/1 raising a
  number by 1 SD, a number held equal: found in 0.817 of 2000 draws (before
  0.689; an analysis of covariance 0.848), by 1.5 SD 0.967 (0.903); a 2% 0/1
  by 0.67 SD 0.832 (0.819). Errors on the rare side that the outlier rule does
  not send to the ranks now count more at 0.05: 5 SD in a 30-row group of
  300, 0.0633 and 0.0017 (before 0.0505 and 0.0039).
- The covariance sentence is written only where a statement took the
  covariance measure, and names the exception of the limits; the limits
  sentence names the median where only text or nothing is held equal (it
  said Huber's for both).

#### After the eighth check

- A held number of 5 to 10 values (B1) enters by each of its values: itself
  and a step at each value between its lowest and its highest, in place of its
  square and cube, at the flexible and the cubic level; where the rows do not
  carry these, its square and cube. Before, such a number got no steps, as the
  steps went only to a number of more than 10 values. Both tested numbers
  following a fixed pattern over the ten values of a held level (SD 0.3):
  0.0570 and 0.0020 at 1000 rows (before 0.2003 and 0.0138), 0.0545 and 0.0015
  at 3000 (0.5370 and 0.1165), 0.0565 and 0.0005 at 10000 (0.9740 and 0.7455),
  0.0490 and 0.0020 at 30000 (1.0000 and 1.0000); seven values 0.0530 and
  0.0010 at 3000 rows (0.0905 and 0.0035), 0.0490 and 0.0020 at 30000 (0.3700
  and 0.0510); a rising staircase over a 1 to 10 level 0.0545 and 0.0015 at
  3000 rows (0.0688 and 0.0022), 0.0565 and 0.0005 at 10000 (0.1040 and
  0.0025); a text side 0.0503 and 0.0015 at 3000 rows (0.3835 and 0.0532);
  beside five other held numbers on 1000 rows (the cubic level) 0.0495 and
  0.0015 (0.578 and 0.116).
- Text held equal (B2): two or more text columns enter by the combinations of
  their groups that occur, whatever else is held equal, where the rows carry
  them (20 rows per column), at most 400 columns and at most 1e8 rows times
  columns (100 at 1e6 rows); each column still enters the products with the
  numbers by its own groups. Before, only text held on its own, at most 100
  combinations. Where three or more are held and the combinations are not
  used, the first assumption names them: "In at least one statement the rows
  do not carry the combinations of the groups of these text columns held
  equal, or there are more than 400 of them or more than 100000000 rows times
  combinations, so what three or more of them do together is not adjusted for
  there: <a>, <b>, <c>; ...". Three text columns of 5 groups (125
  combinations), cell effects of SD 0.3: 0.0508 and 0.0010 at 3000 rows
  (before 0.6112 and 0.1400), SD 0.15 at 10000 rows 0.0510 and 0.0015 (0.1945
  and 0.0135), a text side 0.0515 and 0.0015 at 3000 (0.5260 and 0.1045);
  three of 3 groups beside a held number 0.0432 and 0.0005 at 3000 rows
  (0.1795 and 0.0125), 0.0550 and 0.0020 at 10000 (0.5190 and 0.1120).
- The cubic level (B3) keeps each number's square and cube where no product
  fits (before it fell to the linear level), and gains the data-chosen step of
  each held number not followed at every value. Six held numbers on 1000 rows,
  both tested numbers following a 1 SD jump of one of them: 0.0499 and 0.0008
  (before 0.4083 and 0.0547); a jump of 0.6 SD 0.0515 and 0.0008 (0.0947 and
  0.0045); a text side 0.0489 and 0.0011 (0.1754 and 0.0103); one held number
  and a 20-group text on 700 rows, both following 0.3 (w^2 - 1): 0.0478 and
  0.0005 (before 0.9665 and 0.7135); 0.15 (w^2 - 1) on 500 rows 0.0522 and
  0.0008 (0.1708 and 0.0103); 10 groups on 300 rows 0.0527 and 0.0008 (0.6973
  and 0.2188).
- The outlier rule (M2) reads its bound at a chance of 1/20 (before 1/1000):
  3.77 robust standard deviations at 300 rows, 4.06 at 1000, 5.45 at 1e6 where
  the spread rests on many rows. One error of 4 to 6 SD on the rare side: a
  30-row group of 300, 5 SD, 0.0515, 0.0104, 0.0054 and 0.00105 at 0.05, 0.01,
  0.005 and 0.001 (before 0.0673, 0.0154, 0.0081 and 0.0021); a 60-row group
  of 1000, 4 SD, 0.0551, 0.0120, 0.0066 and 0.0015 (0.0659, 0.0154, 0.0084 and
  0.0022); the group's row with the most extreme held number, 6 SD, 0.0514,
  0.0112, 0.0055 and 0.0014 (0.0678, 0.0164, 0.0083 and 0.0025). In a trial
  run (with the chi-square of the ranks below at a kurtosis of 1/5) the
  chances 1/1000, 1/200, 1/100 and 1/20 left 0.0666 to 0.0698, 0.0612 to
  0.0629, 0.0592 to 0.0611 and 0.0540 to 0.0570 at 0.05 in these three. Clean
  normal data cross the bound in 0.072 to 0.212 of data sets and then take the
  ranks.
- A rank-score statistic whose score the normal scores leave near normal (M3:
  a kurtosis of at most 1/50, as about 150 rows of a rare group give) is read
  by its chi-square, `test` "rank_score", instead of draws. A graph of 28
  statements with 4 strong links of 0.5% of the rows against lognormal(2)
  noise, a 4-group text held, alpha 0.001: 4 contradicted in 3.74 s at 1e5
  rows (before 4 in 261.04 s) and 4 in 28.34 s at 1e6 rows (before none: 4
  said not tested, 678.5 s). Below the bound, a 4% group and a 2% 0/1 column
  against lognormal noise at 10000 rows (4000 seeds): 0.05025 and 0.04425 at
  0.05, the draws on the same data 0.0465 and 0.04225. Where 20 to 100 rows
  carry the score the draws stay: the bound of 1/5 the check suggested read
  0.0015 to 0.0043 more correct graphs as contradicted at 0.05 than the draws
  in twelve such settings.
- The reason for draws that stop short names the p-value they reached:
  "Telling this statement apart at the level, across the statements tested,
  needs more draws than the limit of rows times draws allows (the draws made
  give it a p-value of <p>, at or below the level), so this test does not
  apply: <x>, <y>."
- The first assumption says which terms enter in which order as the rows carry
  them, which products (of the numbers themselves and the groups, not of
  squares, cubes or steps), and which joint relations the terms do not follow
  (M1, kept and disclosed): a joint threshold of two held numbers (0.5 SD)
  read 0.1110 of correct graphs as contradicted at 0.05 at 10000 rows and
  0.2410 at 30000, four steps of 0.5 SD of one number 0.1090 at 30000, 0.1
  w1^2 w2 0.4865 at 10000, as before; at 10000 and 30000 rows 1727 of these
  1731 false contradictions carry the weak-link remark.

#### After the ninth check

- Text held equal beside held numbers (B1): the combinations of two or more
  text columns form only where the rows carry them beside each held number's
  terms (itself, its steps at each value, or its square and cube). Before,
  they took those rows and every held number entered linearly. Two text
  columns of 10 groups and one held number on 2000 rows, both tested numbers
  following 0.2 (w^2 - 1): 0.0553 and 0.0013 at 0.05 and 0.001 (before
  0.8780 and 0.4600); 0.1 (w^2 - 1) 0.0558 and 0.0018 (0.1383 and 0.0092);
  three text columns of 5 and one number on 2500 rows 0.0525 and 0.0013
  (0.1703 and 0.0112); with five held numbers, two text columns of 10 on
  2200 rows 0.0545 and 0.0005 (0.1490 and 0.0100) and three of 5 on 2600
  rows 0.0440 and 0.0005 (0.1510 and 0.0085); beside a held number of 10
  values on 2100 rows, both following a pattern over its values (SD 0.3),
  0.0462 and 0.0005 (0.3680 and 0.0488).
- A held number of 11 to 40 values (M-K) enters by its values where the
  rows carry them, else with its square, cube and quantile steps, and is then
  named in the first assumption. Both tested numbers following a pattern of
  SD 0.3 over its values: 20 values on 1000 rows 0.0480 and 0.0005 (before
  0.0932 and 0.0027), 30 values on 10000 rows 0.0535 and 0 (0.5600 and
  0.1940), 15 values on 1000 rows 0.0475 and 0.0003, 40 values on 1000 rows
  0.0480 and 0.0003. Where the rows do not carry the 39 value columns (40
  values on 600 rows) the rate stays high, 0.2367 and 0.0198, and the number
  is named.
- At the cubic level (M-few) the value steps go number by number as the rows
  carry them, the fewest values first, then in the order held (before all of
  them or none), and the numbers left with their square and cube are named.
  Six held numbers of 10 values on 600 rows, both tested numbers following a
  pattern of SD 0.3 over the first: 0.0527 and 0.0015 (before 0.3663 and
  0.0445). Over the last, which loses its steps and is named: 0.3575 and
  0.0440 (0.3633 and 0.0462).
- Three or more text columns held equal (the remainder of the eighth
  check's B2) enter by their combinations at 10 rows per combination column
  (two at 20, as their product needs), and the outlier rule then fits each
  row's spread on the groups of each column, which rest on more rows. Three
  text columns of 4 groups on 1000 rows, both tested numbers following a
  fixed effect of each combination (SD 0.3): 0.0470 and 0.0008 (before 0.3023
  and 0.0285); on 700 rows 0.0503 and 0.0010. The costs, against the columns
  not combined: one 5 SD error on a one of a 5% 0/1 in these 16-row cells
  0.0578 and 0.0015 (0.0563 and 0.0015; on other seeds 0.0543 and 0.0017
  against 0.0542 and 0.0017), 3.5 SD 0.0634 and 0.0016 (0.0593 and 0.0013),
  clean data 0.0522 and 0.0014 (0.0479 and 0.0011); power against a link of
  0.08 beside three text columns of 5 held on 1500 rows 0.830 (0.849, an
  analysis of covariance 0.849). With the spread fitted on the combinations
  the one error read 0.0686 and 0.0023.
- One limit of rows times terms (M-mem): every term of the adjustment, the
  numbers' terms, the combinations, the products and the data-chosen steps,
  counts in one limit of 250000000 rows times terms (250 at 1e6 rows), which
  replaces the limit of 1e8 rows times combinations; the quantile steps are
  then as many as fit, at least 9. Where it keeps out terms the rows carry,
  the first assumption says so: "In the statements of these pairs the rows
  carry more terms than 250000000 rows times terms allow, so fewer are used
  there (fewer steps, no combinations or a simpler level): <x> and <y>;
  ...". At 1e6 rows on a 16 GB machine without swap: two text columns of 10
  groups beside eight held numbers 67.4 s and 8054 MB at the cubic level
  (before more than 13000 MB of address space, which stopped with a
  MemoryError; in the check it did not finish), beside five 54.5 s and 7742
  MB (before 86.0 s and 13853 MB, flexible); eight held numbers alone 44.3 s
  and 7705 MB with fewer quantile steps (before 66 s and 11624 MB in the
  check); a held number of 40 values 8.2 s and 1645 MB (before, by its
  quantile steps, 5.7 s and 1439 MB).
- The first assumption and the text assumption say all of this; the
  numbers left without their value steps are named: "In at least one
  statement the rows do not carry a step at each value of these numbers
  beside the other terms, so a pattern over their values is followed there
  only by their square and cube and, where the rows carry them, steps at
  their quantiles: <a>, <b>." The clause on text columns whose combinations
  are left out reads "... beside the terms of the numbers within the limit of
  rows times terms, or there are more than 400 of them, ...".
- Kept (minor 1 of the ninth check): one error forced onto the rare side
  just inside the outlier bound still reads up to 0.0630 and 0.0013 (3 SD in
  a 30-row group of 300) and 0.0583 and 0.0021 (4.5 SD on the row of the most
  extreme held number). Reading every group or 0/1 column against a number
  by its ranks would hold these at 0.0503 to 0.0530, but costs power on
  clean data: a 35-row group 0.819 against 0.831, a link carried by 20 rows
  0.824 against 0.844, a 1% 0/1 0.814 against 0.816, a 300-row group 0.821
  against 0.828 (2000 draws each), and sends every such statement to draws.

#### After the tenth check

- Near 1e6 rows the limit of rows times terms (F1) kept 9 quantile steps out,
  and the cubic level in their place let a curve both tested variables follow
  read as a contradiction: both tested numbers following 0.3 log w of a
  lognormal held w, beside two text columns of 10 groups and four more held
  numbers, read 5 of 5 correct graphs as contradicted below 0.001 at 1e6 rows.
  The limit is now 400000000 rows times terms (400 columns at 1e6 rows, before
  250), and where the rows carry 9 steps but the limit does not, the flexible
  level takes as many as the limit leaves where at least one fits beside the
  products, and otherwise the cubic level (none; until the eleventh check,
  below, which tests such a statement on a sample instead). At 1e6 rows: in the
  check's five seeds 1 of 5 at 0.05 and none at 0.01 (before 5 of 5 below
  0.001; with the limit lifted 1 of 5 at 0.05); in its single data sets, both
  following 0.3 log w, 0.275, 0.0444 and 0.903 (before 5.8e-13, 2.6e-6 and
  3.6e-20), 0.2 log w 0.0577, 0.440, 0.251, 0.439 and 0.993, and with fourteen
  held numbers 0.0327, 0.984, 0.431 and 0.963; the check's loan example
  (interest rate and loan amount given branch, product, a lognormal income and
  four more numbers, both following 0.3 times the standardised log income)
  consistent, p 0.209 (before contradicted, p 3.8e-14), and with a yes/no or a
  three-group text column in place of the rate following log income, p 0.786
  and 0.105 (before 5.1e-7 and 1.0e-29). At 1e5 rows with the budget of
  columns of 1e6 rows (the same misfit, both following 0.53 log w): 0.0714 and
  0 at 0.05 and 0.001 over 210 seeds (before 1.0000 and 0.9905; with the limit
  lifted 0.0714 and 0); fourteen held numbers 0.1286 and 0 over 70 seeds
  (before 1.0000 and 1.0000; lifted 0.1000 and 0). At the old budget, fewer
  steps alone read 0.5714 and 0.1381.
- The basis of the adjustment is built with fewer copies of its terms, so that
  the higher limit costs about the memory the lower one took: the terms are
  written in place into one column-ordered array, LAPACK's SVD (gesdd, through
  scipy) works on that array in place, the combinations of text enter as
  codes, one basis serves both the adjustment and the smooth terms where their
  terms are the same, and the Huber fit holds one weighted copy of the basis
  at a time. Peaks of numpy's allocations, in copies of the widest matrix of
  terms, on 20000 rows: 2.57 (before 4.59) with two text columns of 10 groups
  and three numbers, 2.24 (6.25) with the two text columns alone. At 1e6 rows
  on a 16 GB machine without swap, one statement in one process (before: the
  code the check examined, in the check or the ninth one): two text columns of
  10 groups beside five held numbers 69 s and 9643 MB at the flexible level
  (before 56 s and 7775 MB, cubic), beside eight 72 s and 9712 MB (70 s and
  8054 MB, cubic); fourteen held numbers 62 s and 9719 MB, flexible (36 s and
  4531 MB, cubic); two text columns of 15 groups and a number 58 s and 7948
  MB, flexible (68 s and 10975 MB, cubic); a 10-statement mixed graph 250 s
  and 5147 MB (329 s and 7627 MB); on 6e5 rows two text columns of 20 groups
  28 s and 5829 MB (71 s and 11305 MB), beside two numbers 192 s and 8523 MB,
  flexible (142 s and 11498 MB, cubic). The heaviest case found, two text
  columns of 20 and 19 groups (379 combinations) beside a number at 1e6 rows,
  takes 91 s and 12369 MB at the cubic level, 4762 MB below the machine's 16
  GB; at the old limit its combinations did not form.
- Text combinations beside a held number of 5 to 40 values (F2): the
  combinations of two or more text columns form where the rows carry them
  beside each held number by itself or with its square and cube; the number
  then takes its steps at each value beside them as far as the rows carry
  those, and is named where they do not fit. Counted by its value steps, such
  a number kept the combinations out until the rows carried both, and the
  joint relation of the text columns was left out instead. Two text columns of
  10 groups and an age of 36 values on 2500 rows, both tested numbers
  following a cell effect of SD 0.3: 0.0517 and 0.0008 (before 0.9300 and
  0.5657); SD 0.15 the same (0.1447 and 0.0095); two text columns of 6 groups
  beside the age on 900 rows 0.0535 and 0.0018 (0.5072 and 0.0973); beside a
  number of 10 values on 2100 rows, SD 0.15, 0.0442 and 0.0013 (0.1340 and
  0.0060). The cost: a pattern over the number's values that both follow reads
  as at e6fd7c89, with the number named: over the age's 36 values (SD 0.3,
  2500 rows) 0.8618 and 0.4012 (before 0.0505 and 0.0010), over the 10 values
  of a number beside two text columns of 10 on 2100 rows 0.3620 and 0.0470
  (before 0.0455 and 0.0015). Without either effect, two text columns of 6
  beside the age on 900 rows read 0.0531 and 0.0009 over 20000 seeds (before
  0.0510 and 0.0010).
- A statement whose variables held equal pass the limit by themselves (each
  number as itself, each text column by its groups) is not tested, with the
  reason "The variables held equal take more than 400000000 rows times terms
  by themselves (each number as itself, each text column by its groups), so
  this test does not apply: <names>."; before, those terms entered beyond the
  limit, and "at most ... rows times terms in all" was not true of such a
  statement.
- Sentences: the first assumption says that the rows and the limit decide
  which terms enter, that the combinations form beside each number with its
  square and cube, and how many quantile steps enter ("those steps, up to
  about the cube root of the rows from 858 rows (at most 40) as far as the
  rows and that limit carry them, or, where that limit leaves fewer than 9, as
  many as it leaves, at least one", which the cubic level made false where not
  one fitted beside the products, where it said "more steps the more rows
  there are", which the limit made false from about 5.8e5 to 9.65e5 rows); the
  clauses on combinations and on numbers without value steps name the limit as
  a cause, and the latter the data-chosen step; the clause on the statements
  the limit cut short adds "and what they miss of a curve, step or joint
  relation that both tested variables follow can read as a contradiction
  there"; the text assumption names the limit.
- Memory figures (minor 5 of the tenth check): at the limit of 250000000 one
  statement reached 11498 MB on a 16 GB machine (two text columns of 20 groups
  beside two numbers on 6e5 rows, in the check), above the 8054 MB given under
  "After the ninth check".
- Kept (minor 3 of the tenth check): two held numbers of 40 values on 1000
  rows, both tested numbers following a pattern over one of them, read 0.2707
  and 0.0240 (pattern over the first) and 0.2770 and 0.0267 (over the second),
  as before. The rows carry the value steps of only one of them; given to it,
  a pattern over it reads 0.0455 (cubic level) or 0.0465 (fewer quantile steps
  for the other), over the other 0.4180 or 0.4873.
- Kept (minors 4, 6 and 7 of the tenth check): a pattern over the last of six
  held numbers of 10 values on 600 rows 0.3625 and 0.0428, the number named
  (30 terms carry two numbers' value steps beside four cubic ones); one 3.5 SD
  error on a one of a 5% 0/1 beside three text columns of 4 groups on 640 rows
  0.0679 and 0.0019; `method` still names Fisher's z.

#### After the eleventh check

- A statement with more than 200000 complete rows is tested on 200000 of them
  (major 1 of the eleventh check). Near 1e6 rows and above, the limit of rows
  times terms left fewer than 9 quantile steps, or none, beside the products
  and the combinations of text, and a curve both tested variables follow read
  as a contradiction: two text columns of 20 and 19 groups and a lognormal
  number held equal, both tested numbers following 0.3 log of it, read p
  2.7e-56, 1.9e-66 and 4.3e-51 at 1e6 rows (cubic). The sample is the first
  200000 of the statement's complete rows (no missing value in its columns,
  every number finite) in one order of all the rows per call, which comes from
  the rows' values with a fixed seed (splitmix64 over each number's bits and
  each label's place among the sorted labels, rows equal in every column told
  apart by how many come before them), so the same rows give the same result
  in any order and every statement draws on the same order. On 200000 rows the
  limit leaves 2000 columns. At 1e6 rows the check's three data sets read p
  0.479, 0.544 and 0.215 (before 2.7e-56, 1.9e-66 and 4.3e-51), and 1 of 30
  more below 0.05, none below 0.01; the check's loan example of that shape
  (branch of 20 groups, product of 19 and a lognormal income, amount and rate
  both following 0.6 log income) is consistent, p 0.0991 (before contradicted,
  p 0.0), and the tenth check's loan example at 2e6 rows p 0.578 (before
  contradicted, p 4.1e-20). Two text columns of 10 groups and five numbers,
  both following 0.3 log of the first: below 0.05 1 of 30 at 200000 rows (the
  check's seeds; every p as at 122c18ff, which draws no sample there either),
  3 of 30 at 1e6 and 4 of 30 at 2e6 rows, at most 1 of 30 below 0.01; over 200
  more seeds at 200000 rows 0.085, 0.020 and 0.005 at 0.05, 0.01 and 0.001,
  the flexible level's own reading of that curve on that many rows. At 1e5
  rows with the budget of columns and the sample of 1e6 rows (the check's
  emulation, the same misfit as 0.3 log w at 1e6): both following log w 0.0750
  and 0 at 0.05 and 0.001 over 200 seeds (before 1.0000 and 1.0000 over 100),
  tanh 0.0450 and 0 (0.9400 and 0.7000), two jumps 0.0450 and 0 (1.0000 and
  1.0000), a yes/no side 0.0450 and 0 (1.0000 and 1.0000); beside five more
  numbers (two text columns of 20 and 15 groups) 0.0500 and 0 (1.0000 and
  1.0000); two text columns of 10 groups and five numbers at 2e6 rows 0.0450
  and 0 (1.0000 and 1.0000), at 1.8e6 0.0750 and 0 (1.0000 and 0.9750). The
  cost: a link of 0.0063 SD at 1e6 rows (strength about 0.0055) is found in
  0.67 and 0.72 of data sets at 0.05 in the check's two settings (before
  1.00), one of 0.0025 SD in 0.08 and 0.18 (before 0.57 and 0.49; least
  squares 0.59 and 0.50), one of 0.0095 SD in 0.96 and one of 0.0126 SD in
  1.00; a group of a tested text column needs 30 rows in the sample, about 150
  in 1e6 rows.
- Fewer than 9 quantile steps where only the limit turns 9 away, which the
  tenth check's fix gave the flexible level, are gone again: with no statement
  on more than 200000 rows the limit turns 9 away beside the combinations of
  two text columns of 20 groups only with more than 125 held numbers (158
  without text), and few steps read a shared curve as a contradiction about as
  often as the cubic level (1, 3 and 7 steps: 0.99, 1.00 and 0.825 of correct
  graphs at 0.05 in the eleventh check). There the cubic level takes their
  place, as before the tenth check. The limit of 400000000 rows times terms
  and the refusal of a statement whose variables held equal pass it by
  themselves stay, as a bound on memory. On a 16 GB machine without swap, one
  statement in one process: two text columns of 20 and 19 groups beside a
  number 22 to 24 s and 2643 to 2897 MB from 2e5 to 3e6 rows (before, at 1e6
  rows, 91 to 290 s and 12344 MB), fourteen numbers 24 to 25 s and 3379 to
  4340 MB, the check's loan example 27 s and 2721 MB for the whole check
  (before 312 s and 12354 MB); two text columns of 20 groups beside 40
  numbers on 200000 rows 112 s and 9610 MB. That is not the widest statement
  the limit allows, as this entry said until the twelfth check: 125 numbers
  beside text columns of 20 and 19 groups also take the flexible level there,
  750 s and 10083 MB in that check.
- A Huber fit whose scale falls to rounding (at most 1e-9 of the values'
  standard deviation, at any reweighting) leaves the least-squares residual
  (minor 3): a number of three values against a 30-row group of 600 rows, 529
  of its rows 0 and fitted exactly, kept reweighting at a scale of 4.1e-16,
  and the ranks of residuals equal in exact arithmetic followed rounding. On
  the check's seeds a 1e-15 relative change of the terms now moves p by more
  than 0.01 in 0 of 150 data sets (before 14 of 150, by up to 0.346); one
  moves by 0.002 (0.995 against 0.993, a p-value from draws).
- Sentences: a new assumption where a statement was tested on the sample
  ("Where a statement has more than 200000 complete rows, it is tested on
  200000 of them, ... These statements were tested so: <pairs>."), and on the
  reason of a statement not tested after its sample was drawn "Counted in the
  random sample of 200000 of its <N> complete rows that a statement with more
  than 200000 is tested on."; the first assumption no longer says "or, where
  that limit leaves fewer than 9, as many as it leaves, at least one" (minor
  1: false where the cubic level was chosen); the clause on the pairs whose
  products were left out names the limit as a cause ("the rows or the limit of
  rows times terms do not carry", minor 2).

#### After the twelfth check

- The sample of a statement on more than 200000 complete rows is drawn
  afresh in each data set (blocker 1 of the twelfth check). Each row's key
  came from its own values alone, so in data of few values (text columns,
  0/1 columns, integer codes) every data set of one structure took the same
  copies of each combination of values, and the sample departed from the
  data the same way each time. A correct graph over a text column of two
  groups and a 0/1 outcome, both following a text column of 3 to 10 groups
  held equal, read 0.4300, 0.4775, 0.4400 and 0.3450 of data sets of 1e6
  rows below 0.05 in the check's four worst configurations (400 data sets
  each), and none in a fifth; three 0/1 numbers below 0.05 in 6 of 3300.
  The sum of all the keys, an order-free digest of the rows, is now mixed
  into each key, so other data draw another sample (one changed bit of one
  row is enough, so data generated on another platform, whose last bits can
  differ, draw another one) and the same rows in any order still give the
  same one. On the check's seeds the five read 0.0475,
  0.0325, 0.0625, 0.0400 and 0.0375; five configurations of three 0/1
  numbers 0.0660, 0.0550, 0.0380, 0.0520 and 0.0430 (1000 data sets each,
  400 for the second); three 0/1 numbers at 11 shares 0.0367 to 0.0733
  (before 0 to 0.0033; a random sample of 200000 of the same rows 0.0233 to
  0.0367; the 11 share their seeds); a text column of two groups and a 0/1
  outcome given a text column of 2 to 12 groups 0.0300 to 0.0633 (before 0,
  0.0033 or 0.0833; random 0.0400 to 0.0833); text of 5 against text of 4
  groups 0.0433 (before 0.0017; random 0.0600); a 63-value age 0.0567
  (before 0.0067; random 0.0450); every value rounded to one decimal 0.0433
  (before 0.0117; random 0.0533), to two 0.0533 (0.0400; 0.0517); rounded to
  integers, which leaves a real dependence, it is found in 0.5017 of data
  sets (before 0.2683; random 0.4967). Over the check's 200 configurations
  of each kind, three data sets each, the part of the statistic the cut adds
  now varies within a configuration with a median sd of 0.732 (three 0/1
  numbers) and 0.637 (text), as on a random sample (0.680; before 0.035 and
  0.044), and its mean over the three spreads as on a random sample (sd
  0.567 and 0.571 against 0.577; before 0.459 and 0.715). On continuous
  data, as before: the check's mixed graph of ten statements over 150 data
  sets of 1e6 rows 0.0453, 0.0100, 0.0033 and 0.0007, a contradiction in 5
  data sets (before 2; random 2).
- Each statement is sampled on its own columns (major 1). One order over the
  columns of every statement served the whole call, so editing the graph
  redrew the sample of every unchanged statement: adding an unrelated node
  and edge moved all 21 p-values of the check's case, and on 1e6 rows turned
  an unchanged statement's verdict at 0.05 in 0.130 of data sets. The keys
  and their digest now come from the statement's own columns in its own
  complete rows: 0 of 21 move, and on the check's 300 data sets of 1e6 rows
  each, with and without an isolated node, the verdicts of the numbers, the
  three 0/1 numbers and the text case agree in every data set (before they
  differed in 0.130, 0.040 and 0.057 at 0.05); and neither another column's
  values nor its missing values change a statement's sample.
- A missing label enters no key (minor 1). The keys ranked
  `column.astype(str)`, which pandas 2 writes as "nan", "None" or "<NA>" and
  pandas 3 keeps missing, so the same data drew other samples: the 21
  p-values of the check's case all differed between pandas 2.2.3 and 3.1.1
  (b and g0: 0.3590 under 2.2.3, 0.0356 under 3.1.1). A label's place now
  comes from the
  labels themselves, among those of the statement's complete rows: the
  keys and all 21 p-values are the same under both.
- `min_rows` above 200000 sets the size of the sample (minor 2): the sample
  kept 200000 rows, and every statement on more rows read "Only 200000
  complete rows; at least <min_rows> are needed", false of its rows.
- A group of the one tested text column that the sample would leave with
  fewer than 30 rows keeps all its rows (minor 3). On 1e6 rows a tested
  group of 120 rows kept fewer than 30 rows in the sample with chance 0.89,
  one of 150 with 0.47 and one of 180 with 0.11 (on 1e7 rows groups of 1200,
  1500 and 1800 rows with 0.870, 0.475 and 0.135), and was left out although
  all the rows compare it, under a warning that named a cause that was not
  so. Small minorities are what a fairness test is for, so every complete
  row of a group with at least 30 complete rows that the sample leaves with
  fewer is now tested beside it, and the groups compared are those of all
  the rows. Rows chosen by one tested variable alone keep the independence
  the graph implies: a text column of two large groups and groups of 120,
  150 and 180 rows of 1e6 against a number, a number held equal, reads
  0.0600, 0.0100, 0.0033 and 0.0033 at 0.05, 0.01, 0.005 and 0.001 over 300
  data sets with all five groups compared in each (before 0.0400, 0.0100,
  0.0067 and 0, two to five groups compared; a random sample of 200000 rows
  0.0600, 0.0167, 0.0033 and 0.0033), and a shift of 0.4 SD in the group of
  150 rows is found in 0.67 of 100 data sets at 0.05 (before 0.28; a random
  sample 0.33). Rows chosen by both tested variables would not (the small
  groups of one would meet those of the other at another rate than its other
  groups do), so where both are text such a group is still left out, and
  the warning says "(in the sample, where one was drawn)". The
  rows added stay below about 240 per group on 1e6 rows and 2480 on 1e7 (a
  group above that leaves the sample below 30 with chance under 0.001).
- The memory a statement takes on many rows (minor 6). Each statement's
  columns, their complete rows and their finite rows were copied whole, and
  every key sorted, before the sample was drawn: one statement of 50
  variables (ten text columns of 20 groups, one of them 19, and 40 numbers)
  took 115 s and 12352 MB at 3e6 rows and 119 s and 14166 MB at 6e6, and at
  1e7 rows under a 15.8 GB limit the whole call failed ("Memory error in
  scipy.linalg.svd"). The complete rows are now found column by column, the
  sample's rows chosen by `np.argpartition` and only they copied, on the
  same 16 GB machine under the same limit: that statement 114 s and 11391 MB
  at 3e6 rows, 126 s and 12200 MB at 6e6 and 137 s and 13818 MB at 1e7,
  tested; two text columns of 20 and 19 groups beside ten numbers 40 s and
  4869 MB at 3e6 rows to 48 s and 5560 MB at 1e7 (before 41 s and 5142 MB,
  49 s and 6571 MB); 56 statements of up to 12 numbers 87 s and 3409 MB at
  3e6 rows to 191 s and 4042 MB at 1e7 (before 139 s and 5206 MB at 1e7:
  each statement now takes its own keys over all its rows). A statement that
  runs out of memory is not tested, with its reason, and the others are
  tested, where an allocation fails; where the system stops the process
  instead (no swap and an out-of-memory killer), the call ends.
- Sentences: the assumption on the sample says what its order comes from
  ("..., the first in a random order of its complete rows that comes from
  their values in its own columns, seeded by all of those rows together, so
  the same rows give the same result in any order, and neither other columns
  nor other statements of the graph change which rows it takes. Where one
  tested variable is text, every row of a group of it with at least 30
  complete rows that those 200000 would leave with fewer is tested too;
  where both are, a group is compared only with at least 30 rows in the
  sample. ...") and the power it costs, true for many groups too (minor 4:
  "A link of strength below about 0.01 that all the rows would show can then
  pass, up to about 0.015 for a tested text column of many groups among many
  statements"; on 200000 rows at Holm's first threshold the strength found
  with chance 0.9 is 0.0072 for one statement of one degree of freedom,
  0.0103 for one among 60, and 0.0147 for a text column of 20 groups against
  a number among 60, which finds 0.010 with chance 0.29 and 0.015 with
  0.92). The reason of a statement not tested after rows were added ends ",
  with the <R> rows of the groups of <column> that it would leave with fewer
  than 30."; a new reason reads "The memory ran out while this statement was
  tested, so this test does not apply."; the first assumption says a shared
  curve reads as a contradiction "the more often the more rows a statement is
  tested on" (minor 5: above 200000 rows no longer the more rows there are).
  The module docstring gives the room the limit leaves on 200000 rows (the
  flexible level beside two text columns of 20 groups up to 125 held
  numbers, 158 without text) instead of "room for every term the rows
  carry".
- On 200000 rows or fewer, where no sample is drawn, every result is as
  before: all 256 such settings of the regression battery read the same
  rates to the last digit, the 29 of them whose every p-value is printed
  agree seed by seed, the check's comparison lists give bit-identical
  p-values in all 45 settings, and the check's item 2 at a real 200000 rows
  reads the same counts in all 48 blocks of 50 seeds (both tested numbers
  following 0.6 log w beside two text columns of 10 groups and five numbers:
  57, 16, 8 and 2 of 800 below 0.05, 0.01, 0.005 and 0.001, as before). The
  battery's settings that emulate 1e6 rows on 1e5 (the budget and the sample
  of 1e6 rows) draw other samples than before; 23 of their 60 read above the
  flag line on 100 to 300 seeds, and over 400 more seeds each (18 settings)
  this head reads 0.0589, 0.0140 and 0.0015 at 0.05, 0.01 and 0.001,
  4c4a7684 0.0531, 0.0104 and 0.0014, and a random sample of the same size
  0.0546, 0.0101 and 0.0015.
- Kept (minor 7 of the twelfth check, from before the eleventh): beyond 126
  held numbers beside text columns of 20 and 19 groups (158 without text)
  the limit turns the flexible level away on 200000 rows, and the cubic
  level can read a curve both tested variables follow as a contradiction
  (one data set at 159 numbers, p 0.0219, with the weak-link remark). The
  clause on the limit names such pairs, and room for the flexible level
  there would need a larger limit, while 125 numbers already take 10083 MB.

#### After the thirteenth check

- The strength of a statement tested with rows added for small groups is
  close to that of all its rows (major 1 of the thirteenth check; where its
  test reads a number by its ranks, since the fourteenth check; where the
  variables held equal place small groups, since the fifteenth check). The
  added rows
  carry all of a small group's part of the statistic, against a share of
  the other rows, and the strength divided it by the sample's rows, so a
  link that sat in such a group read up to sqrt(N / sample) stronger, and
  the remark on a weak link (strength below 0.05) disappeared where all the
  rows write it. A 1000-row group of 1e7 rows shifted 1 SD read 0.0655 to
  0.0706 where all the rows give 0.0094 to 0.0102 (4 data sets, the remark
  in none against all four); a 150-row group of 1e5 rows shifted 0.6 SD,
  with the sample at 2000 (the share 200000 has of 1e7), a median of
  0.1351 where all the rows give 0.0226 (20 data sets, the remark in none
  against all 20). The strength is now the larger of that of the sample
  alone, with every group it holds compared (left out below 30 rows, a
  small group's part was lost), and that of the test with the added rows
  spread over all the rows the sample is drawn from, which measures a link
  in the added groups: 0.0095 to 0.0104 on the 1e7 case, the remark in all
  four; a median of 0.0219 on the 1e5 case, the remark in 18 of 20; with
  150-row groups of 1e6 rows shifted 1 SD 0.0129 where all the rows give
  0.0113 (6 data sets; the test with the added rows 0.0251), shifted
  0.6 SD 0.0082 against 0.0078. A link spread over the large groups keeps
  the sample's own strength (read by the scores its test reads since the
  fourteenth check; before, a heavy-tailed number read it by the raw
  statistic, about 0.44 of all the rows' strength). The p-value is the
  test's with the added rows, as before. The signed correlation of a
  statement of two groups takes the size of the strength (and, since the
  fourteenth check, the sign of the test). This rule was replaced after the
  fifteenth check by an estimate in which each row of the test stands for
  the rows it represents (see there).
- A group of the one tested text column of which the sample is expected to
  take fewer than 50 rows (its complete rows times the sample's share) is
  tested on all its rows, whatever the sample takes of it (major 1,
  optional fix). A group kept all its rows only where the sample happened
  to take fewer than 30 of it, so the same data read p 1.8e-5 or 1.3e-34
  for a 150-row group of 1e6 rows. A group expected to have 50 rows or
  more in the sample still keeps all its rows where the sample takes fewer
  than 30 (a chance below 0.001). A shift of 0.4 SD in a 150-row group of
  1e6 rows beside groups of 150 and 120 rows is now found in 0.987 of 150
  data sets at 0.05 (before 0.687; all the rows 0.993), a shift of 0.5 SD
  of a text case in all 150 (before 0.780).
- A statement with `min_rows` above the sample is tested on that many rows
  that the test compares, or on every row where two tested text columns
  keep fewer in the groups the sample leaves (since the fourteenth check)
  (minor 1). Groups of fewer than 30 rows were left
  out after the sample was drawn, so a statement with a tested group of 10
  rows in 1e6 and `min_rows` 250000 read "Only 249999 complete rows; at
  least 250000 are needed", with 999990 rows to test. The rows of a group
  that all the rows leave out are now left out before the sample is drawn;
  where both tested variables are text, a group the sample leaves with
  fewer than 30 rows is left out and the sample is drawn again from the
  rows of the other groups, which leaves each of them as many rows or more.
  The review's cases on 10000 rows with a sample of 2000 and `min_rows`
  2500 read "Only 2497" and "Only 2477"; both are now tested on 2500 rows.
- Labels that Python holds equal but that differ as text, such as 1 and
  1.0, True and 1, or 0.0 and -0.0 in an object column, take their own
  places in the keys (minor 2). `pd.factorize` of the column merged them,
  while the test compares them as two groups, so rows that differ only
  there were told apart by their order: p 0.4478 to 0.6468 over six orders
  of the same rows. A column of other than words is now written as text
  first, as the test's groups are, and every order gives one p-value
  (0.6869), under pandas 2.2.3 as under 3.1.1; the review's 21 p-values of
  a text column with missing labels stay identical across both versions.
- The assumption on the sample says that one changed value, or one row
  more or less, draws another sample, so that near the level a rerun can
  turn the verdict (minor 3), and that the order comes from the values "and
  the names of its columns" (minor 4: a renamed column moved 4 of 9
  p-values in the review's case). Kept: the digest of all the keys. Mixing
  each combination's count into its keys instead, the review's idea, keeps
  the sample of one changed value (verdicts at 0.05 differ in 0 of 300 data
  sets of 5e4 and 1e5 rows, against 0.1233 and 0.0933) and leaves the
  twelfth check's configurations near the level (0.0387 to 0.0533 over 1500
  data sets each), but it takes each row's key from that row's own values,
  and rows whose random columns hold few values beside a column that every
  data set shares are then cut the same way in each data set: the part of
  a score the cut adds had a mean per configuration with sd 0.20 to 0.52
  over 200 data sets, where a random sample gives 0.07 (the digest: 0.03 to
  0.07). Columns are still mixed in the order of their names: an order
  free of the names needs a digest of each column's values, which one
  changed value moves.
- Docs (minor 5): the statement that runs out of memory is not tested and
  the others are, where an allocation fails; where the system stops the
  process instead, the call ends. The module docstring gives the room the
  limit leaves "on 200000 rows". The power sentence gives both levels:
  "below about 0.01, up to about 0.015 ... at a level of 0.05; at 0.001,
  below about 0.0125, up to about 0.017" (on 200000 rows at Holm's first
  threshold among 60 statements, the strength found with chance 0.9 is
  0.0103 and 0.0147 at 0.05, 0.0125 and 0.0169 at 0.001).
- Sentences: the assumption on the sample ("..., the first in a random
  order of its complete rows that comes from their values and the names of
  its columns, seeded by all of those rows together: the same rows give the
  same result in any order, and neither other columns nor other statements
  of the graph change which rows it takes, but one changed value, or one
  row more or less, draws another sample, so near the level a rerun can
  turn the verdict. The rows of a group of a tested text column with fewer
  than 30 complete rows, which all the rows leave out too, are left out
  first. Where one tested variable is text, every row of a group of it of
  which those 200000 are expected to take fewer than 50 rows, or take fewer
  than 30, is tested too, and the strength is the larger of that of the
  200000 rows alone and that of the test with the added rows, spread over
  all the rows the sample is drawn from. Where both are text, a group with
  fewer than 30 rows in the sample is left out and the sample is drawn
  again from the rows of the other groups. A link of strength below about
  0.01 that all the rows would show can then pass at a level of 0.05, up to
  about 0.015 for a tested text column of many groups among many
  statements; at 0.001, below about 0.0125, up to about 0.017. ..."); the
  reason of a statement not tested after rows were added ends ", with the
  <R> rows of the groups of <column> of which it is expected to take fewer
  than 50 rows or takes fewer than 30."
- On 200000 rows or fewer, where no sample is drawn, every result is as
  before, and so is every statement whose sample this head leaves as it was
  (no tested text column with a small group, no label of another type than
  words): of the 602 level settings of the regression battery, 362 print
  every p-value and read the same ones to the last digit, and the other 201
  the same rates; the comparisons on the same draws (45 settings), power,
  family-wise error, the jitter of the terms, the sample's statistics
  (samp13, samp14, both 200 configurations of zscan), flip and issue #132's
  seven cases (60 of 60 identical) read the same. The 39 settings that draw
  other samples all have a tested text column with small groups. Pooled
  over the thirteenth check's such settings with one tested text column
  (12000 statements) this head reads 0.0439, 0.0085, 0.0046 and 0.0008 at
  0.05, 0.01, 0.005 and 0.001 (before 0.0455, 0.0091, 0.0045 and 0.0004 on
  the same seeds), with two tested text columns 0.0531, 0.0119, 0.0056 and
  0.0006 (1600; before 0.0537, 0.0125, 0.0050 and 0.0006). Five of them
  read above the flag line on 200 to 500 seeds; on 2000 fresh seeds each,
  15 small groups beside two large ones read 0.0435, 0.0100, 0.0045 and
  0.0015 (before 0.0460, 0.0060, 0.0045 and 0.0010; all the rows, with no
  sample, 0.0430, 0.0100, 0.0045 and 0.0015), and seven small groups beside
  a held number 0.0455, 0.0100, 0.0055 and 0.0015 (before 0.0410, 0.0090,
  0.0050 and 0.0010; all the rows 0.0460, 0.0110, 0.0050 and 0.0015): the
  groups are now tested on all their rows, as without a sample. The same
  15 groups on 1e6 rows read 0.0333, 0.0067, 0.0017 and 0 on 600 fresh
  seeds, and seven small groups beside heavy-tailed noise 0.0350, 0.0110,
  0.0080 and 0.0020 on 1000 (two statements below 0.001; binomial p 0.17
  at the nominal rate over these and the battery's 400). A statement
  with rows added runs its adjustment once more for the strength: three
  rare-group cases of 1e6 rows take 57, 62 and 70 s against 42, 45 and 52
  s; every other case of the last two rounds' memory tables reads as before
  within 3 s, or faster.

#### After the fourteenth check

- The strength of a statement tested with rows added for small groups reads
  the sample alone by the scores its test reads (blocker of the fourteenth
  check). Where the test takes the normal scores of a number's ranks (a
  heavy tail, an outlier), the sample alone was read by the raw group
  score, low on heavy tails and unbounded with one extreme value. A link
  spread over the large groups against lognormal noise read about 0.44 of
  all the rows' strength (1e5 rows with a sample of 20000, 300 data sets: a
  median of 0.0468 against 0.1057, the weak-link remark written in 254
  where all the rows write none), and one data-entry error of -1000 in a
  row of a 150-row group that the sample takes read 0.1466 with a signed
  correlation of -0.1954 where all the rows give 0.0168 and +0.0171.
  Rerun on the same 300 data sets each, the link of 0.15 SD reads a median
  of 0.1045 against all the rows' 0.1057 and a random sample's 0.1045, the
  remark written where all the rows write none in 0 of 300; at 0.08 SD
  0.0586 (all the rows 0.0595, a random sample 0.0579, the remark there in
  30 of 300, as a random sample's 30, where 61da41b2 wrote it in 299);
  against t3 noise at 0.15 SD 0.0519 (0.0529, 0.0528; before 0.0406);
  lognormal(0, 2) at 0.3 SD 0.1608 (0.1660; before 0.0723); with a sample of
  2000, at 0.15 SD 0.0979 (0.1053; before 0.0258). The one data set with
  the error: 0.0184 and +0.0213, the remark written as by all the rows.
  Every p-value is as before.
- The signed correlation of such a statement takes its size from the
  strength chosen and its sign from the test the p-value comes from (major
  1; its own sign since the sixteenth check). With a link in a group of which the sample holds few rows, the sample
  alone's sign was opposite to the test's in 77 of 1927 contradicted
  statements (a 500-row group of 1e5 rows shifted 0.2 SD, a sample of 2000,
  2000 data sets), and in 83 of 1595 at 0.15 SD. On the same data sets
  it is now opposite in none of them, nor in any other setting of the
  check; every p-value is as before.
- The statistic with the added rows, spread over all the rows the sample is
  drawn from, reads its variance on the sample's own rows (minor 3). The
  added rows hold all of a small group's rows against a share of the
  others, so a shifted small group weighed about 1 / f more in its variance
  than among all the rows (f the sample's share), and the spread read about
  sqrt((1 + s^2) / (1 + s^2 / f)) of all the rows' strength s: 0.944 at s
  0.05 and f 0.02, so on 1e7 rows the weak-link remark could be written for
  strengths from 0.050 to about 0.053. Each row's part of the statistic's
  variance along the direction it tests is now averaged over the sample's
  own rows: a 150-row group of 1e5 rows shifted 1.3 SD with a sample of
  2000 reads 0.947 and 0.945 of all the rows' strength (before 0.843 and
  0.851), shifted 1.6 SD 0.976 (0.873), and a 300-row group shifted 1.2 SD
  0.934 (0.832). Where the test reads ranks, the ranks of a shifted
  group that is a larger share of the test's rows than of all the rows are
  compressed, which the variance does not undo: shifted 2.6 SD, 0.775 and
  0.795 (before 0.658 and 0.681). The larger of the two estimates still
  overstates a link near the limit of detection by chance: more than twice
  all the rows' strength in 328 of 1999 statements at 0.2 SD (before 329),
  where all the rows' medians are 0.013 to 0.014, far below the remark's
  0.05. (The fifteenth check found this ratio inflating the strength up to
  2.33 times all the rows' where the variables held equal place two or more
  small groups; it was replaced then.)
- With two tested text columns, where the groups the sample keeps hold as
  many rows as the sample or fewer, every complete row is tested (minor 1).
  Taking them all left fewer rows than `min_rows`: with `min_rows` 2005 of
  2010 complete rows and ten groups of 30 rows, a statement that all the
  rows test read "Only 1980 complete rows; at least 2005 are needed". It is
  now tested on 2010 rows with all the rows' p-value; of seeds 1 to 5, the
  others keep their sample of 2005.
- Sentences and docs (minor 2): the assumption on the sample now reads
  "Where a statement has more than S complete rows once the rows of the
  groups of a tested text column with fewer than 30 complete rows are left
  out, as all the rows leave them out, it is tested on S of them, ...
  Where one tested variable is text, every row of a group of it of which
  those S are expected to take fewer than 50 rows, or take fewer than 30,
  is tested too, and the strength is the larger of that of the S rows
  alone, read by the same scores as the test, and that of the test with the
  added rows, spread over all the rows the sample is drawn from with its
  variance read on the S rows; the signed correlation takes that size and
  the sign of the test. Where both are text, a group with fewer than 30
  rows in the sample is left out and the sample is drawn again from the
  rows of the other groups, or where those are S or fewer, every row is
  tested. ..." (it said a statement of more than S complete rows is tested
  on S of them, false where the groups that all the rows leave out leave S
  or fewer). `IndependenceTest.strength`, the module docstring and the
  internal docs say the same; three sentences of "After the thirteenth
  check" above are corrected. "So with no link it is 0 or near 0" stays:
  with the sample alone read by the ranks, one error in a small group's
  sampled rows no longer inflates it (the sentence changed again after the
  fifteenth check): over 1000 data sets of 1e5 rows with
  errors of plus or minus 1000 at a rate of 1e-4, no link and a sample of
  20000, it exceeds all the rows' strength by more than 0.05 in none
  (before 9), the largest 0.0256 (before 0.1899).
- On 200000 rows or fewer, where no sample is drawn, and wherever rows are
  added, every p-value is as before: of the regression battery's 617 level
  settings, 416 print every p-value and read the same ones to the last digit
  and the other 201 the same rates; issue #132's seven cases (60 data sets
  each) give the same p-values as before and as 4bc4aea8; the check's runs
  read the same p-values in every data set (run A, 54 settings and 27000
  data sets; run D; its 1e6-row runs). The same 1e6 rows read the strength
  of all the rows: a lognormal link of 0.15 SD over the large groups 0.1063
  (all the rows 0.1064; before 0.0476), one error of -1000 in a small
  group's sampled row 0.0057 to 0.0101 where all the rows give 0.0057 to
  0.0072 (before 0.0846 to 0.1064 with the opposite sign), and with no link
  0.0003 and 0 (before 0.1089 and 0.1057). A statement whose test reads
  ranks with rows added runs its rank statistic once more on the sample
  alone: three rare-group cases of 1e6 rows take 77, 87 and 103 s against
  57, 62 and 70 s, at the same peak memory.
- Merged with main's causal hardening of 2026-11-29: `check_graph_against_data`
  refuses a graph with a cycle and a `min_rows` that is not an integer of at
  least 1, its warning counts the rows holding an infinite value (which each
  test already left out, as an empty cell: every row of the column that
  holds one, where main counted within each statement's complete rows, the
  last statement to read the column giving the number, so that a row
  missing another value was not counted), `GraphTestResult.to_dict` writes
  an unmeasured number as null, and the E-value functions are main's. A
  column multiplied as a whole by 1e200 is tested on an exactly scaled
  copy (the same p-value as unscaled), where main's linear test refused it
  as too large; a few values far out of their column were not handled so
  until the fifteenth check (one value 1e12 times its column's spread turned
  a contradicted statement consistent).

#### After the fifteenth check

- The strength and signed correlation of a statement tested with rows added
  for small groups estimate those of all the rows the sample is drawn from,
  each row of the test weighing the rows it stands for: 1 for a row of a
  group taken whole, the rows the sample is drawn from over the sample's
  size for the others (Horvitz and Thompson), in the sums, in the fit of the
  group shares and of the number, and in the ranks where the test reads
  ranks; what the sampling adds is taken out with what chance adds (blocker
  of the fifteenth check). The plain ratio of the fourteenth check measured,
  where the variables held equal place two or more small groups that differ
  in the other variable, how their fitted shares differ on the added rows
  and on the sample's rows, not the variance it was meant to undo. On 1e7
  rows with a sample of 200000 and two 2000-row groups at the top of a held
  number, one shifted 3.5 SD, the strength read 0.04162 and 0.04402 where
  all the rows give 0.01838 and 0.01917 (two data sets); it now reads
  0.01879 and 0.01826. As a share of all the rows' strength (median, and the
  5% and 95% quantiles): two 1500-row groups of 1e6 rows with a sample of
  20000, one shifted 1.3 SD, read 2.330 [2.153, 2.503], and the weak-link
  remark that all the rows write was lost in 80 of 80 data sets; now 1.122
  [1.016, 1.241], lost in none. Two 200-row groups of a real 1e6 rows with a
  sample of 200000, one shifted 3.5 SD: 1.155 [1.032, 1.270], now 0.972
  [0.911, 1.044] (40 data sets). On 1e5 rows with a sample of 2000, two
  groups of 1500 rows, of 500 rows, and of 1500 rows against lognormal
  noise, one shifted 1.3 SD (300 data sets each): 1.880, 2.029 and 1.954,
  now 1.032, 0.998 and 1.070. The rule of the larger of two estimates goes
  with it, which lifted a precise estimate by the other's noise (minor 2): a
  150-row group of 1e5 rows shifted 1.3 SD with a sample of 20000 read 1.009
  [0.986, 1.231], and the remark that all the rows write was lost in 58 of
  300 data sets and written where they write none in 2; now 0.998 [0.980,
  1.027], 15 and 8 (a random sample of 20000: 35 and 27 of the 163 it
  contradicts). The ranks of a shifted small group are no longer compressed
  among the test's rows (minor 1): a 200-row group of 1e6 rows shifted 6 SD
  with a sample of 200000 read 0.968 [0.895, 1.064] and wrote the remark
  where all the rows (0.0530) write none in 33 of 80; now 1.008 [1.004,
  1.012], in none. A 2000-row group of 1e7 rows shifted 6 SD read 0.04791
  and 0.05181 where all the rows give 0.05343 and 0.05339; now 0.05353 and
  0.05368. Along a large group only the sample carries the estimate, which
  adds noise of about 1 / f - 1 to the statistic in each such direction (f
  the sample's share): a fixed amount that a link of strength s outweighs
  once the rows times s^2 exceed it (on 1e7 rows a link of 0.02 gives about
  4000), so a link of a given strength reads noisier on the emulated
  settings of 1e5 rows with the share of 1e7 than on real ones (a link that a
  small group of fixed size carries does not: see the sixteenth check): a
  link of 0.15 SD over a large
  group against t3 noise reads 0.948 [0.000, 1.643] of all the rows'
  strength (0.0526) on 1e5 rows with a sample of 2000, as a random sample of
  2000 reads 0.952 [0.000, 1.743], and 0.993 [0.920, 1.060] on a real 1e6
  rows with a sample of 200000. The signed correlation kept the sign of the
  test (until the sixteenth check). In the check's runs, 80 settings and
  16920 data sets, every p-value of the test and of all the rows reads as at
  7acc42bd; the far rule, the bar of the Huber fit and the scaling below
  move p-values elsewhere.
- A value farther from its column's median than 2^26 times the column's
  spread (the median distance of its values from their median, or of the
  nonzero distances where half or more are 0; both changed in the sixteenth
  check) is left out of every test that
  uses the column, as an empty cell is, and a warning counts the rows (major
  1). One value of the largest float, or one 1e12 or more times the spread,
  read a contradicted statement as consistent (500 rows: p 0.919 where the
  data without it give 8.73e-37; 20000 rows: 0.354 for x, 0.49 for y, where
  they give 0), as scaling it took the other values to denormal numbers or
  it set, through the standard deviation, the bar of the Huber fit. With the
  rule off, one value in a held number up to 1e9 times the spread moved the
  p-values of a correct graph by at most a factor of 2, and at 1.8e9 times
  it by up to 9.6 and 1.2 orders of magnitude on 300 and 2000 rows (at 1e10
  by 2.5 on 20000 rows; three data sets each), so the bound, about 6.7e7
  times the spread, is about 27 times below the break. On 1e7 rows a
  lognormal column with sigma 3 reaches 2.0e7 times its spread and a Zipf
  column with exponent 2 reaches 2.6e6, and neither loses a row; heavier
  tails do: 30 and 1575 rows of 1e7 for lognormal columns with sigma 4 and
  5 (one data set each), 878 to 965 for a Zipf column with exponent 1.5 (its
  largest values 1.7e13 to 7.4e13 times the spread), and 1 row in one of
  three Pareto columns with index 1 (three data sets each). The bar of the
  Huber fit also came from the values clipped to their 1% and 99% quantiles
  (until the sixteenth check), so a value below that bound did not set it:
  five values of x times 1e11 on 500 rows read p 0.155 with the old bar;
  with the far rule off they read 1.74e-35, the p of those values times
  1e6, up to times 1e20.
- One statement whose linear algebra fails is not tested, with the reason
  "The linear algebra of this test failed on these values, so this test does
  not apply.", and the others are tested (minor 3). One value of 1e15 in a
  held number ended the whole call with "Eigenvalues did not converge" (17
  of the check's 3500 fuzz data sets); with values far out left out, all 17
  are now tested, each statement as with those cells empty, and none of the
  3500 raises. A number was first scaled by a power of two to a spread near
  1 where its spread lay outside 2^-10 to 2^10 (by the larger of the spread
  and the median's magnitude since the sixteenth check), and then, as before,
  to a largest magnitude near 1 where that lies outside 2^-60 to 2^60, so a
  held column multiplied by any power of ten from 1e-16 to 1e16 gives the
  same p-values (2000 and 20000 rows): before, its own column beside the
  intercept lost a direction at values near 1e12 or 1e-12 (p 0.0312 against
  0.0188 and 0.0103 on 2000 rows), and a fuzz data set with one column times
  1e16 and another times 1e182 ended the call.
- Docs (minor 4): "After the thirteenth check" and "After the fourteenth
  check" above, the claims on values near 1e200 (true for a column
  multiplied as a whole), main's merged count of rows holding an infinite
  value (every row of the column that holds one; main counted within each
  statement's complete rows), the assumption on the sample, which then read
  "... is tested too, and the strength and the signed correlation are
  estimates of those all the rows the sample is drawn from would give, each
  other row standing for as many rows as the sample's share leaves (the
  signed correlation keeps the sign of the test). ...", and the new warning
  "Rows holding a value farther from its column's median than 67 million
  times the column's spread (the median distance of its values from their
  median) were left out of each test that uses the column, as an empty cell
  is: the arithmetic of the tests cannot carry such a value beside the
  others. 'x' (1 of 500 rows)." (Both reworded in the sixteenth check.)
- Issue #132's seven cases (60 data sets each) give the same p-values as
  7acc42bd in 60 of 60 each. With the sample-alone pass gone, three
  rare-group cases of 1e6 rows take 41, 45 and 52 s against 75, 87 and 100 s
  at 7acc42bd, a rare-group case of 1e7 rows 50 s against 90 s, and 18
  groups of 2400 rows of 1e7 with 10 numbers held 35 s against 45 s, at a
  peak memory from 35 MB lower to 4 MB higher.

#### After the sixteenth check

- A column's real values beside float residues are no longer left out as
  far (major 1 of the sixteenth check). The far rule read a column's
  spread as the median distance of its values from their median (of the
  other distances where half or more equal it), so where float residues
  outnumber a column's real nonzero values the spread was a residue and
  every real value counted as far. A column of computed amounts, most rows
  0 or a residue near 1e-14 and the open ones real (spread 2.84e-14), read
  p 0.637, 0.607, 0.636 and 0.677 on 20000 rows with 5%, 3%, 2% and 0.5%
  open (1023, 607, 396 and 109 rows left out, with a warning whose reason
  was false), where all the rows give 2.96e-105, 1.28e-56, 1.73e-33 and
  6.33e-08, and 0.855 on 1e6 rows with 5% open (49929 rows) where they
  give 0. The spread is now the larger of that and the standard deviation
  of the values clipped to their 1% and 99% quantiles (on fewer than 600
  values, to the quantiles that leave out one value more on each side than
  may be left out as far), and values beyond 2^26 times it are left out
  only where at most 5 of the column's values, or 0.1% of them where that
  is more, are so far. Those data now keep every row and read 2.96e-105,
  1.28e-56, 1.73e-33, 6.33e-08 and 0, as with the rule off. The cap was
  set on such data at 500 to 20000 rows with 0.1% to 5% open: at 5 rows
  and 0.1% every data set that the rule switched off reads contradicted
  keeps every row; a floor of 2 rows would keep five values of 500 times
  1e11 (p 0.155 where those rows left out give 4.86e-36), and one of 10
  left out 8 and 7 real rows in two data sets. Every case of the module's
  tests for values far out keeps its p-value and warning (the largest
  float in x or y, plus and minus it, 1e15 in a held number, 1e9 and 1e12
  in x, on 500 rows; the largest float and 1e15 on 20000), and so do 3
  sentinels among 250 and 280 values and 5 among 400 (p 1.34e-22, 7.32e-24
  and 8.5e-30, as with those cells empty), which the 1% and 99% quantiles
  alone would keep (0.958, 0.729 and 0.984). The check's fuzz (3500 data
  sets with sentinels, columns scaled by 1e-300 to 1e300, infinite cells
  and ties) reads every statement as at 23ba49ad, bit for bit (14000 of
  14000). Ten values of x times 1e11 on 500 rows are now kept and read
  consistent, p 0.131, as until the fifteenth check (left out, 1.35e-35).
  Fewer rows of heavy tails are left out (1e7 rows, one data set each): 46
  of a Zipf column with exponent 1.5 (967 before), 48 of a Pareto column
  with index 0.5 (764), none of lognormal columns with sigma 4 and 5 (30
  and 1575), 4284 of a Zipf column with exponent 1.2 (139717); ids of 1e15
  in 0.1% of a column of ids from 1e6 to 1e7 are left out on 1e5 and 1e7
  rows (94 and 9958 rows) and kept on 1e6 rows (1033, above 0.1%). On 1e6
  rows with the real sample no verdict moves against the rule switched off
  (Zipf 1.5 and lognormal 5 columns, four settings). The warning now reads
  "Rows holding a value farther from its column's median than 67 million
  times the column's spread were left out of each test that uses the
  column, as an empty cell is: the arithmetic of the tests can fail to
  carry such a value beside the others. 'x' (1 of 500 rows)." (its
  parenthetical defined the spread wrongly where half the values equal the
  median, and "cannot carry" was false where the few values far out are a
  column's real values).
- The signed correlation of a statement tested with rows added for small
  groups is the weighted correlation with its own sign (major 2 of the
  sixteenth check); since the fourteenth check it took the sign of the
  test. Where a small group's effect reverses across a held text column
  and the sample keeps few of the other rows of the stratum where the
  group is dense, the test weighs that stratum far less than all the rows
  do and its sign turns: a 2400-row group of 1e5 rows, 2000 of them in a
  stratum of 3000, shifted +5 or +3 there and -0.5 elsewhere, with a
  sample of 2000, read the sign opposite to all the rows' in 100 of 100
  data sets each, now in none; on a real 1e7 rows, -0.02394 and -0.02219
  where all the rows give +0.02686 and +0.02741, now +0.02394 and
  +0.02219; on a real 1e6 rows (a 240-row group, 150 of it in a stratum of
  200, +10 there and -1.5 elsewhere) 2 of 2, now none. Where the test
  reads ranks and all the rows the raw scores, the estimate lies below its
  target, the correlation of all the rows' ranks, which has the sign of
  their raw one, and that bias turns the sign (corrected after the
  seventeenth check, which read the 33 of 73 data sets whose test read
  ranks: all the rows' rank correlation positive in each, median 0.0085,
  the estimate a mean 0.0086 below it, SD 0.0075; the cause is not known):
  with that 240-row group on 1e5 rows and a sample of 20000 the sign is
  opposite to all the rows' in 17 of 73 data sets (72 with the test's
  sign), at most 0.0162 in size where all the rows give 0.0120 to
  0.0638. Every state, p-value and strength, and the size of
  every signed correlation, is as before in all 1056 data sets of these
  settings, and where the test and all the rows agree the sign stays:
  opposite in 0 of 231 data sets with a group dense in a stratum without a
  reversal, 0 of 150 with a 0/1 tested number. The assumption on the
  sample drops "(the signed correlation keeps the sign of the test)".
- The strength of a statement tested with rows added has a floor that the
  rows do not lower where a small group of fixed size carries the link
  (minor 3 of the sixteenth check, documented): the sample adds noise of
  about 1 / f - 1 to the statistic along each direction between large
  groups, and such a group gives about the same statistic on any number of
  rows, so on many more rows than the sample a strength below about
  sqrt(sqrt(2 k) / 200000), 0.0027 for one direction (k the directions),
  reads 0 or noisily. On 1e7 rows 150-row groups, one shifted 0.6 SD, that
  all the rows put at 0.0024 to 0.0026 read 0.0013 to 0.0063 (4 data
  sets); on 1e6 rows a median of 0.0075 against all the rows' 0.0076 (20
  data sets); every verdict and weak-link remark as all the rows'.
- A number is scaled by a power of two to a size near 1 where the larger
  of its spread and the magnitude of its median lies outside 2^-10 to 2^10
  (minor 1 of the sixteenth check). Scaled by its spread alone, a held
  number of small spread and a large offset (1 + 1e-6 z) came to 2^19
  times its size beside the adjustment's intercept 1, raised the bar of
  the SVD's rank rule for every term and lost a direction: p moved by up
  to 0.809 relative, and a statement turned from consistent (0.0312) to
  contradicted (0.00595) on 2000 rows. It now gives the plain column's
  p-values in 21 of 21 cases (a held or tested column times 1e-6, 1e-4,
  1e4, 1e-12 or 1e16, with offsets 1, 47.37, 1e6 or 1.7e12, timestamps in
  milliseconds; 2000 and 20000 rows): to 4 digits in 20, within 0.0001
  relative in the other. The module test's graph with such a held column
  (offsets 1 and 47.37, 450 data sets each) reads every p-value as
  7acc42bd: as the plain column on 2000 rows, within 0.4% of it in 192 of
  600 statements on 20000. A column whose median is about 1e12 or more
  times its spread still loses a direction (main's chain, 500 rows: p
  5.79e-38 where the plain column gives 6.41e-37); before, from 1e9 times,
  and at 1e13 and 1e14 times p moved by 5 and 22 orders of magnitude.
- The bar of the Huber fit is the standard deviation of all the values
  again (minor 2 of the sixteenth check). From the values clipped to their
  1% and 99% quantiles it missed a collapse where that band holds a tiny
  step (600 rows: 98% at 5, 1.2% at 5 + 1e-7, 0.8% at 5 + U(1, 5)): a
  1e-15 relative change of the terms moved p in 8 of 12 data sets (0.534
  to 0.128) and the collapse was found in 6 of 12; now in 1 and 12 of 12,
  as at 7acc42bd. The far rule leaves out the few sentinels that the
  clipped bar guarded against.
- A statement tested on a sample whose linear algebra fails keeps the
  sample's count in its reason, as every other reason of such a statement
  does except those of the memory running out and of a statement beyond
  the first 60 (corrected after the seventeenth check); a strength that is not a
  number makes the statement not tested with that reason too, where the
  clip `max(0.0, value)` read it as 0 (minor 5 of the sixteenth check).
- Docs (minor 6): "After the fifteenth check" above no longer says every
  p-value is as before, names the lognormal tails with a finite mean that
  lost rows, says a link of a given strength (not a group of a given size)
  reads noisier on the emulated settings, and marks the rules this check
  replaced.
- In the regression runs every other p-value is as before: the level
  battery, each line at its first 20 seeds (617 settings, 12160 data sets),
  reads all 9520 printed p-values of 416 settings as 23ba49ad did on the
  same seeds, and the 201 settings that print none read every statement's
  state, test and p-value as 23ba49ad run beside it, bit for bit (6150
  statements); the check's run C2 reads #132's seven cases (60 of 60 each)
  and every p-value of its eight settings with rows added (2140 data sets)
  as 23ba49ad did.

#### After the seventeenth check

- Values far out are left out of a held number whatever their count (major
  of the seventeenth check). Since the sixteenth check values beyond 2^26
  times a column's spread were left out only where at most 5 of its values,
  or 0.1% of them, were so far; more were kept, without a warning, and in a
  held number the arithmetic of the adjustment cannot carry them, so a true
  statement read contradicted (main's chain, x _||_ y | m, codes in m): on
  500 rows six of 1e15 in 50 of 50 data sets, six of 1e9, 1e12 or the
  largest float in 13 of 50, ten of 1e12 in 19 of 50 and of 1e15 in 50 of
  50; on 2000 rows six of 1e10, 1e12, m times 1e12 or the largest float in
  17 of 50, six of 1e13 or 1e15, twenty of 1e15 and 200 of 1e15 in 50 of 50,
  40 of 1e12 in 30 of 50; on 20000 rows 30 of 1e9 or 1e10 in 14 of 20 and of
  1e12 or 1e15 in 20 of 20, where those cells empty read 0 to 2 of 50 and 0
  of 20. Rows chosen by a held variable's own value keep every independence
  the graph implies, so a held number now leaves out every value beyond 2^26
  times its median distance (`_spread`, which values in fewer than half the
  rows cannot set), whatever their count: all 900 of these data sets read as
  with those cells empty (state, rows and p-value to 4 digits). The tested
  number's clipped spread would not do: six equal codes of 1e15 among 500
  values set it, and the statement read p 7.4e-69 where those cells empty
  give 0.713. Codes that are not far (six of 1e5 on 500 rows, six of 1e6 on
  2000, 30 of 1e6 on 20000) are kept as before (2 of 50, 1 of 50, 2 of 20,
  as dc6cb22f in all 120). A held number of heavy tails loses as many rows
  as before the sixteenth check (1e7 rows: 967 of a Zipf column of exponent
  1.5, 1575 of a lognormal column of sigma 5, 764 of a Pareto column of
  index 0.5, 139717 of a Zipf column of exponent 1.2); a tested one keeps
  that check's counts (46, none, 48 and 4284).
- Values far out that a tested number keeps set neither the bar nor the
  start of its Huber fit. A tested number keeps more of them than the cap,
  since so many can be its own values, but they set the bar below which its
  Huber fit counts as collapsed (1e-9 times the standard deviation of all
  the values), the least-squares residual stood, and a false statement read
  consistent (main's chain with x linked to y): on 500 rows six values of x
  times 1e11 read contradicted in 5 of 30 data sets, six of 1e12 in 2 of 30;
  on 2000 rows six of x times 1e12 in 3 of 30, six of 1e12 and six of the
  largest float in 1 of 30; on 20000 rows 30 of 1e12 in 1 of 10; those cells
  empty in 30 of 30 and 10 of 10. Where some values lie beyond 2^26 times
  the spread and no value repeats in 1/40 of the others, those others now
  set the bar and the fit starts from their least-squares fit: each of these
  reads 30 of 30 (10 of 10), as do ten codes of 1e12 or x times 1e11 on 500
  rows (before 2 and 4 of 30), 40 and 200 codes of 1e12 and 200 of 1e26 on
  2000 (3, 1 and 1 of 30), 400 of 1e15 on 20000 (0 of 10) and codes in y
  (six of -1e15 on 500 rows, six and 40 of 1e12 on 2000, eight on 5000: 1,
  0, 1 and 1 of 30 before). Values beyond 2^512 times the spread are left
  out of a tested number at any count: with the column scaled to a largest
  magnitude near 1 the squares of the others fall below the smallest normal
  float, and beside the largest float the values themselves do (six and 40
  of the largest float on 2000 rows read as with those cells empty in 160 of
  160 data sets, statements true and false). The bar alone was not enough:
  the fit from all the rows did not reach the others within 20 reweightings
  beside codes of 1e30 (six among 500: p 0.641 where those cells empty give
  9.15e-39) or 1e26 (200 among 2000: 0.371 where they give 1.31e-132).
  Values near the median that repeat, as float residues beside a column's
  real amounts do, keep the bar of all the values and the start from all the
  rows: the sixteenth check's computed amounts (20000 rows, 0.2% to 5% open)
  read every p-value and row count as with the far rule off in 60 of 60 data
  sets, as before, and so do 12 with 80% of their zeros turned into
  residues, where fewer than half the values are one value; with the near
  values' bar there too, 0.5% open read p 0.692 where all the rows give
  6.33e-08. With the codes kept in a tested x or y and the statement true,
  the share read contradicted stays at the truth's (not run by the check):
  in 17 settings of 500 to 20000 rows with 6 to 400 codes (1e12, 1e15, 1e30,
  -1e15, or the column's values times 1e11 or 1e12), 10 of 730 data sets
  where those cells empty read 14; with 200 codes of 1e12 among 2000 in x,
  27 of 400 where those cells empty read 24 (dc6cb22f 18); 200 of x times
  1e12, 6 of 100 (4); 100 codes, 4 of 100 (3); 50 among 500, 5 of 100 (6);
  200 in y, 4 of 100 (4); 2000 among 20000, 0 of 30 (0). A tested number of
  heavy tails with values beyond 2^26 times its median distance (main's
  chain with x lognormal of sigma 5 or 6 or Pareto of index 0.5 or 0.3,
  20000 rows, up to 63 such rows) reads its p-values by the near values now
  and the verdicts at dc6cb22f's rates: a true statement 5, 2, 3 and 2 of
  100 (dc6cb22f 6, 2, 3, 2), a false one 30, 30, 28 and 13 of 30 (30, 30,
  27, 12); on 1e6 rows with the real sample a heavy-tailed tested number
  reads every verdict as with the far rule off (Zipf 1.5 and lognormal 5
  columns, four settings). The price: codes in a tested number whose values
  near the median repeat still set the bar. With x in steps of 0.5, six and
  40 codes of 1e12 among 2000 read a false statement contradicted in 2 and 3
  of 30 data sets, as before (those cells empty: 30 of 30).
- Rows that only the tests holding a number equal leave out, where the
  number is also tested and keeps them there, have a warning of their own:
  "Rows holding a value farther from its column's median than 67 million
  times the column's spread were left out of each test that holds the column
  equal, as an empty cell is: the arithmetic of the adjustment can fail to
  carry such a value beside the others. Where the column itself is tested
  they were kept, as so many such values can be its own. 'm' (6 of 2000
  rows)." The warning on values far out keeps its text; it no longer counts
  a row holding an infinite value, which the warning on infinite values
  counts (three codes and one infinite value: "3 of 2000 rows" where it
  wrote 4).
- Real values in at most the cap beside float residues are still left out of
  a tested number, and with them a link they carry (minor 1 of the
  seventeenth check, documented in `_far_bound`): with 0.08% open on 1e5
  rows the rule switched off reads 14 of 20 data sets contradicted and the
  rule none of them, with 0.05% and 0.09% open on 1e6 rows 5 of 5 each
  (strength up to 0.0174 with the rule off), with all 83 open rows of 1e5 in
  one region p 0.562 where the rule off gives 4.77e-16 (strength 0.0262),
  and with 1% open on 600 rows, five open rows left out read p 0.807 where
  all the rows give 0.0375 (strength 0.087, 1 of 30 data sets). A link that
  a share q of the rows carries has a strength of at most about sqrt(q). The
  docstring's claim that such data on 500 to 20000 rows with 0.1% to 5% open
  keep every row wherever the rule off reads contradicted was false (the
  600-row case) and is replaced.
- Docs (minors 2 and 3 of the seventeenth check): "After the sixteenth
  check" above said the rank-mode estimate is of the ranks' correlation,
  which can lie on the other side of 0; that target has the sign of the raw
  one, and the estimate's own bias turns the sign. The reasons that carry no
  sample count are those of the memory running out and of a statement beyond
  the first 60; the comment on the arithmetic reason names a strength that
  is not a number too.
- The module's test of a Huber fit collapsed to a tiny step (the sixteenth
  check's minor 2) counted equal p-values under a 1e-15 relative change of
  the terms and needed 11 of 12. The draws are seeded by the observed
  statistic, whose last bits such a change moves while every rank stays the
  same: the full suite on a Linux runner read 10 and failed (dc6cb22f). The
  test now asserts that the ranks it reads stay the same: 12 of 12 data sets
  on macOS and on Linux (where 2 of the 12 p-values move, by 0.007 and
  0.011); with the clipped bar that it guards against, 589 to 597 of the 600
  ranks move in 8 of 12 (591 to 596 on Linux).
- In the regression runs every result is as before where the data hold no
  value far out: the level battery, each line at its first 5 seeds (617
  settings, 3085 data sets), reads all 2755 printed p-values of 416
  settings, and every statement of all 617 bit for bit (4550 statements:
  state, test, reason, p-value, the one-row judgement's input, strength and
  signed correlation), as the runs of the sixteenth check's fix did on the
  same seeds; the check's run C2 reads #132's seven cases (60 of 60 each),
  every p-value, strength and signed correlation of its eight settings with
  rows added (2140 data sets) and every statement of its fuzz (3500 data
  sets with sentinels, 14000 of 14000 bit for bit) as that fix did.

#### After the eighteenth check

- One rule for values far out, held or tested (majors A and B of the
  eighteenth check). Values farther from a column's median than 2^26 times
  its median distance (or where half the values or more equal the median,
  the median of the other distances) can be codes or the column's own
  values, and neither a count nor a share of the rows tells them apart:
  since the sixteenth check each fix chose by such a count, a clip or a
  reading of the near values, and each check found data that the choice read
  wrong. Codes in a tested number whose values repeat still lost the link
  (main's chain with x linked to y, six codes of 1e12 among 2000 values of x
  in integer steps, Likert scores, Poisson counts, ages or 30% zeros: 0 to 3
  of 30 data sets read contradicted where those cells empty read 30, 20000
  rows 30 codes: 0 to 3 of 10), and a near-zero bulk of continuous residues
  beside real amounts lost its link (20000 rows, 0.5% open: 7 of 20
  contradicted where all the rows read 20 of 20). Now, where at most 5 of a
  column's finite values, or 0.1% of them where that is more, lie that far,
  they are left out of every test that uses the column, as an empty cell is
  (rows chosen by a variable's own value keep every independence the graph
  implies), and the far warning names them; where more do, every statement
  that uses the column is not tested, with the reason "More values lie
  farther from the column's median than 67 million times its spread than are
  left out as codes (5, or 0.1% of the column's values where that is more),
  and whether they are codes or the column's own values cannot be told from
  the data, so this test does not apply: 'x' (40 of 2000 rows)." No verdict
  is published for such a statement. The reproductions of both checks read
  as their truth or as not tested, data set by data set: in the seventeenth
  check's tables every setting with more codes than the cap is not tested
  (500 to 20000 rows, 6 to 400 codes of 1e9 to the largest float: 830 data
  sets with them in a held m, 1020 in a tested x or y, statements true and
  false), every setting at the cap reads as those cells empty (2000 rows
  with 5 codes, 20000 rows with 20: 50 of 50, 30 of 30, 20 of 20), and codes
  not far (1e5 to 6e7) read as at 8a0f9565 in 518 of 520 data sets, the
  other 2 not tested where six codes of 6e7 among 500 values passed the
  bound; in the eighteenth check's, every kind of x with equal codes is not
  tested (1100 data sets), codes of x times 1e12, where x holds zeros and
  some codes stay 0, read contradicted or not tested (120 data sets: 49 and
  71, none consistent), and the near-zero bulk (230), the held amounts (150)
  and the amounts of one fixed fee (50) are not tested.
- The price: a column's own values that far from its bulk are not read. Real
  amounts beside float residues above the cap now make the statement not
  tested where until now they were kept: the sixteenth check's computed
  amounts with 0.2% to 5% open on 20000 rows are not tested in every data
  set (60 of 60; with the far rule off, and before this change, they read
  contradicted in 19 of 30 at 0.2% and in every data set from 0.5%). At most
  the cap they are left out, and a link they carry is not tested, which the
  far warning now says ("...; where such values are the column's own rather
  than codes, a link they carry is not tested."): with 0.08% open on 1e5
  rows the rule switched off reads 14 of 20 data sets contradicted and this
  rule none; with 0.05% and 0.09% open on 1e6 rows, 5 of 5 each (strength up
  to 0.0174 with the rule off). A heavy tail loses the rows the median
  distance puts that far, as until the sixteenth check (1e7 rows: 967 of a
  Zipf column of exponent 1.5, 1575 of a lognormal column of sigma 5, 764 of
  a Pareto column of index 0.5), and a column with more than the cap is not
  tested (a Zipf column of exponent 1.2: 1332 of 1e5 rows, 139717 of 1e7;
  ids of 1e15 in 0.1% of a column of ids: 1033 of 1e6 rows). On 1e6 rows
  with the real sample, heavy-tailed tested columns read every verdict as
  with the far rule off (Zipf 1.5 and lognormal 5 columns, four settings).
- Removed as no longer needed: the clipped standard deviation of the far
  spread and its clip below 600 values, the held-only path, the outer bound
  of 2^512, the reading of a Huber fit by its near values (its bar and
  start; the bar is the standard deviation of all the values, as after the
  sixteenth check, since no value far out reaches the fit), and the warning
  added after the seventeenth check on rows that only the tests holding a
  number equal leave out (no longer written; results that carry it keep it).
  The far warning still counts finite rows only. A statement not tested for
  this reason leaves the Holm adjustment of the others: they are corrected
  for fewer statements.
- Docs (minor F of the eighteenth check): the seed of the draws keeps most
  last-bit differences of the statistic from changing the draws, not all (2
  of 12 of the collapse test's data sets on Linux); the collapse bar's
  numbers are on the ranks the test reads; the far rule no longer says the
  arithmetic cannot carry a held number's far values.
- In the regression runs every result is as before where the data hold no
  value far out: the level battery, each line at its first 5 seeds (617
  settings, 3085 data sets), reads all 2755 printed p-values of 416
  settings, and every statement of all 617 bit for bit (4550 statements), as
  8a0f9565 did on the same seeds; the check's run C2 reads #132's seven
  cases (60 of 60 each), every p-value, strength and signed correlation of
  its eight settings with rows added (2140 data sets) and every statement of
  its fuzz (3500 data sets with 1 to 3 sentinels, 14000 of 14000 bit for
  bit) as 8a0f9565 did.

#### After the nineteenth check

- Codes beside a value that holds half a column (the major of the nineteenth
  check). Where half a column's values or more equal its median, the spread
  is the median of the other distances, and codes that fill half of those
  other values, or half the rows, set it: nothing counted as far, the codes
  stayed in the arithmetic and verdicts were wrong (main's chain, statement
  x _||_ y | m, m 0 but for a share of real values; 0a63b762 against the
  same data with the code cells empty: a held m of 2000 rows, all real, with
  60% codes of 1e20, the true statement contradicted in 50 of 50 data sets
  where the empty cells read 0; 20000 rows, 5% real, 6% codes of 1e12: 23 of
  30 against 0; a tested x of 20000 rows, 1% real, 1.2% codes of 1e12,
  linked to y: the link found in 1 of 10 against 10). Now such a value is
  peeled off and the other values give a median and a spread of their own,
  again while one value holds half; the value is looked for among the two
  middle values, as the mean of two largest floats overflows. A value is far
  where it lies beyond any of these bounds, and the rule after the
  eighteenth check applies unchanged: at most 5, or 0.1% of the finite
  values where that is more, left out with the far warning; more, every
  statement that reads the column not tested, its reason counting the far
  values the peeled spreads find. The check's sixteen settings (2000 and
  20000 rows, codes of 1e12, 1e20 or the largest float in 1.2% to 60% of the
  rows, held and tested, 420 data sets) are not tested in every data set,
  the reason counting exactly the codes.
- The 47 shapes of ordinary data run (lognormal, Zipf, Pareto, counts, 45%
  to 99.9% zeros, 0/1, Likert, ages, years with codes, timestamps, amounts,
  Cauchy) at 1e4 to 1e7 rows, 2209 data sets, find the same far rows as
  0a63b762 in every one (231 not tested in both); the earlier checks'
  reproductions (2200 data sets of computed amounts, residues, fees, held
  amounts, kinds of x and mixed roles) read as 0a63b762 in every data set.
  Other ordinary columns read differently: a 0/1 column with one float
  residue was not tested (fixed after the twentieth check, below), and
  zero-inflated Zipf 1.5 and Pareto 0.5 leave out more rows, under the cap.
- The far warning names a column only where a statement that reads it was
  compared (minor 1 of the nineteenth check): with six codes of 1e15 in m
  and three of 1e12 in x, the only statement reads m and is not tested, and
  the warning no longer says that x's three rows were left out.
- In the regression runs every result is as at 0a63b762: the level battery,
  each line at its first 5 seeds, 617 settings (3085 data sets), reads every
  printed p-value of 416 settings and every statement of all 617 bit for bit
  (4550 statements) as 0a63b762 did on the same seeds; the check's run C2
  reads #132's seven cases (60 of 60 each), every p-value, strength and
  signed correlation of its eight settings with rows added (2140 data sets)
  and every statement of its fuzz (3500 data sets with 1 to 3 sentinels,
  14000 of 14000 bit for bit) as 0a63b762 did.

#### After the twentieth check

- One float residue in a 0/1 column (major 1 of the twentieth check).
  With the zeros of a 0/1 column peeled off, the rest is its ones, and
  one of them stored as 0.9999999999999999 made the spread of the rest
  that residue's distance: every zero lay far and each statement that
  read the column was not tested (194fe203, a held m of 2000 rows, 1153
  zeros, one residue: "'m' (1153 of 2000 rows)" where the exact column
  reads consistent, p 0.249). A level after the first now gives no bound
  where its spread is at most 2^-40 of the magnitude of its median; the
  first level is unchanged. The check's eight settings (a held m or a
  tested x linked to y, 2000 and 20000 rows, residues in 0.2% to 10% of
  the ones, 250 data sets, 235 of them holding a residue) read the state
  of the exact column in 250 of 250, and as 0a63b762 in state, p-value
  and strength; 194fe203 tested none of the 235.
- The mirror stays not tested: where the ones hold half and one zero is
  0.1 * 3 - 0.3, the zeros' median is 0, their spread of 5.55e-17 is more
  than 2^-40 of it, and every one lies farther from that median than 2^26
  times that spread, as the reason now says. Nine settings (residues of
  5.55e-17, -5.55e-17 or 1e-16 in 0.2% to 10% of the zeros, 280 data
  sets): not tested in the 263 that hold a residue, the reason counting
  the ones in every one, and no verdict published that the exact column
  does not read. Measuring such a level also against the value peeled
  off before it tested the mirror, but kept codes that hold half a 0/1
  column in the arithmetic: 710 wrong verdicts in 950 data sets of codes
  beside a column of two values (1e12 to the largest float, in 45% to 80%
  of the rows), where this rule reads every one as 194fe203 does: not
  tested in 946, and the other 4, whose 939 codes fall under half the
  rows, read contradicted by both where the empty cells read consistent.
- The too-far reason and the far warning (major 2 of the twentieth check,
  minor 2 of the nineteenth): they named the column's median and spread,
  false where a value is found far from the values left after a value
  that holds half of them is set aside (codes in half the rows are the
  column's median); the reason called the values beyond the cap codes and
  kept the singular with several columns. Both now say "farther from the
  median of a column's values than 67 million times their spread, or from
  that of the values left each time a value that holds half of them is
  set aside (unless their spread is at most 2^-40 of their median's
  size)", and the reason "are more than can be left out (5, or 0.1% of its
  values where that is more)".
- The infinite warning names a column only where a statement that reads
  it was compared, as the far warning does (minor 1 of the twentieth
  check): with six codes of 1e15 in m and an infinite value in x, the only
  statement reads m and is not tested, and the warning no longer says that
  x's row was left out.
- Ordinary data: the check's 78 shapes at 1e4 and 1e5 rows (3120 data
  sets): the four shapes of computed values beside half zeros or more
  (ones with residues 0.9999999999999999 or 1.0000000000000002, 5 computed
  as (k * 0.005) / k * 1000, 0.3 as 0.1 * 3) are tested again in 160 of
  160 data sets; no data set is newly not tested, and every other data
  set finds the same far rows as 194fe203. Against 0a63b762 the same 216
  data sets are not tested, and 62 of zero-inflated Zipf 1.5 and Pareto
  0.5 leave out more rows, under the cap. The nineteenth check's codes
  (420 data sets) and the twentieth check's exact shares of codes (1126)
  read as 194fe203 in every data set, the reason in its new words.
- In the regression runs every result is as at 194fe203: the level
  battery, each line at its first 5 seeds, 617 settings (3085 data sets),
  reads every printed p-value of 416 settings and every statement of all
  617 bit for bit (4550 statements) as 194fe203 did on the same seeds, run
  on 2602c632, whose far bounds this head shares, and its first 81
  settings again on this head (1080 statements); the check's run C2 on
  this head reads #132's seven cases (60 of 60 each), every p-value,
  strength and signed correlation of its eight settings with rows added
  (2140 data sets) and every statement of its fuzz (3500 data sets with 1
  to 3 sentinels, 14000 of 14000 bit for bit) as 194fe203 did.
- Open, in #224: codes split over two values at plus and minus the largest
  float; links carried by 1 to 10 rows; residues beside real values in a
  test with a text column; a peeled level whose spread lies between 2^-40
  and 2^-26 of its median; and a tight cluster (nanosecond timestamps
  within 1e6 ns beside 60% zeros) with codes of 9999 near the zeros, read
  with the codes kept: contradicted where the data without the codes are
  consistent, in 9 and 21 of 30 data sets at 2000 rows (5% and 10% codes)
  and 10 of 10 at 20000 rows (194fe203 did not test it, through the
  defect fixed here; with the cluster stored as one value it read 10 of 10
  contradicted too).

#### Added

- Three fields of `IndependenceTest`, appended with defaults, so positional
  construction and `dataclasses.replace` keep working: `test` (`gcm`,
  `group_score`, `permutation`, `randomization` or, since the eighth check,
  `rank_score`; `fisher_z`, which no
  statement takes any more, stays a value a stored result can carry),
  `strength` and `groups` (for each tested text column, the groups compared,
  sorted, the first the reference). No label of a column held equal is written
  to the result. `strength` runs from 0 to 1: |r| for the covariance measure;
  for the group score sqrt((T - df) / (n min(qx, qy))), 0 below df, which
  takes out what chance alone adds (about df / n): uncorrected it would sit
  near sqrt((G - 1) / n) with no link, 0.138 for 20 groups at 1000 rows; for a
  drawn or rearranged statement the same quantities of the rank statistic it
  tests.
- The weak-link remark (strength below 0.05) reads `strength`, so it also
  reaches links between many groups.
- A result states in `assumptions` how each kind of statement was compared,
  each sentence only where a statement of its kind was tested within the cap:
  how text columns are read, the covariance measure's variance (two numbers or
  yes/no columns), the limits above (one row, few rows, the exact count) and
  the corrected strength (a text column tested).

#### Changed

- Statements of numbers and yes/no columns no longer run Fisher's z, so their
  p-values change: on 80 seeded random graphs (557 statements tested both
  ways) 473 take the covariance measure, 26 the exact count or rearranged
  rows and 58 the chi-square of the ranks' score; the median ratio of the
  new p-value to the old is 1.000 (0.264 at the 5th percentile; the 61
  statements with a ratio above 100 all had a Fisher's z p-value below
  1e-4, and 60 of them stay contradicted), and 7 statements change state.
  Their rows, refusals and warnings, below 858 rows their adjustment level,
  and where the covariance measure reads the same terms and values their
  partial correlation stay as they were; it reads other terms where a
  number is held equal at the flexible or the cubic level (the data-chosen
  steps, the steps at each value of a number of 5 to 10 values), and the
  normal scores where few rows carry two numbers. In a
  dataset that also holds text columns, their Holm-adjusted p-value and state
  can move, because more statements are tested. `GraphTestResult.method` is
  unchanged, and scipy.stats, a core dependency, supplies the chi-square tail,
  the hypergeometric counts and the random tables.
- The first assumption is the same for every result, apart from the pairs
  and the text columns it names where products or combinations were left
  out: "Each statement is tested after the conditioning variables are
  accounted for flexibly, with these terms as far as the rows carry them (20
  rows per term): (...) So a curved, stepped or joint relation of one tested
  variable with the conditioning variables does not by itself read as a
  contradiction. Where both tested variables follow the same curve, step or
  joint relation, what the adjustment misses of it can still read as a
  contradiction, the more often the more rows there are or the fewer terms
  they carry. The terms do not follow a joint relation of two conditioning
  variables beyond their product (a joint threshold, the square of a number
  times another number or a group), several steps of one number that fall
  between its quantile steps, or a joint relation of three or more
  conditioning variables except of text columns by their combinations." It
  no longer says that every statement is tested with a partial correlation.
- `partial_correlation` is None where a tested text column has three or more
  groups. For two groups it is signed: positive when the second group in
  sorted order has the higher value.

### A protected attribute stored as text is compared group by group (2026-11-20)

#### Fixed

- `decompose_mediation` and `run_refutation_suite`, and the task handlers that
  call them, failed on every protected attribute stored as text, such as race
  written as words: DoWhy was handed the words with its default treatment
  values 1 and 0, which are not groups, and raised "Found unknown categories
  ['1']" (handing it two of the words fails the same way wherever the outcome
  has a parent the attribute does not cause). Such an attribute (fewer than
  half of the cells that hold a value read as numbers; an empty cell counts on
  neither side, so an attribute that holds numbers stays one however many of
  its cells are empty) is now a set of groups, and each group is compared with
  one reference group: the one the new keyword `reference_groups`
  (`reference_group` for the stress tests, and `serialized.reference_groups`
  in a task payload) names, matched exactly or once the spaces around it are
  trimmed, otherwise the largest group. Every result names the group
  (`treatment_value`), the reference (`control_value`), their rows and where
  the reference came from (`reference_source`). Two groups give exactly the
  decomposition, the stress-tested base estimate and its E-value that the same
  rows coded 0 and 1 give; the refuters' random draws differ (the placebo
  draws a group for each row where it permutes numbers). Three or more give
  one decomposition per group, and one stress-tested contrast per group under
  `contrasts`, each with its own E-value; a group of fewer than 5 rows (or a
  reference of fewer than 5) is not measured by the decomposition and not
  stress-tested, and one that the longest contrast run so far would take past
  150 s of stress tests is not stress-tested, each with a note saying so (read
  only before a contrast started, the budget let one begun at 149 s end near
  260 s at 100000 rows, close to the task's 300 s; at 100000 rows the stress
  tests now end after 111.8 s, one contrast tested). More than 20 groups are
  refused. A missing attribute cell belongs to no group and counts toward the
  20% ceiling on unreadable rows, the total and the direct effect rest on the
  same rows, and a mediator that few rows move is cautioned as it is for an
  attribute that holds numbers. A reference named for an attribute that holds
  numbers is not used, and a warning says so. The half-way line between groups
  and a quantity compared the numbers with half of the cells rounded down: 3
  words and 2 numbers in 5 cells were read as a quantity of which 3 cells
  could not be read; they are now groups.
- A contrast the data cannot estimate is no longer reported as measured. Where
  a fit cannot tell a group's effect from that of a column it holds equal,
  least squares answers with a minimum-norm split, which a recoding that
  changes no measurement moves; such numbers were reported with no note (in a
  test example every 'Asian' row, and no other row, has C 'island': a total
  effect of 2.04 and a direct effect of 1.45 whose true value is 1.0, and a
  stress-tested base estimate with an E-value of 5.8). Such a contrast carries
  no numbers and a note naming the columns and the values the group holds
  there. Where only the mediator, or another column only the direct-effect fit
  holds equal, tells the group apart, the total effect is reported and the
  split is not; where only a column only the total-effect fit holds equal does
  (a cause of the outcome further up the graph), the direct effect is reported
  and the total is not; each with a note saying why. This holds in
  `decompose_mediation` and `run_refutation_suite`, for an attribute stored as
  text and, where the attribute's own effect cannot be estimated, for one that
  holds numbers. A contrast is not measured either when the slopes it takes
  from every group together give it the information of fewer than 5 rows (the
  variance they add, read as that of a mean of so many rows): with 'island' on
  59 of the 60 'Asian' rows and on 1 'White' row, such a fit gave an 'Asian'
  total effect with an sd of 0.847 over 30 seeds (truth 1.0), off by more than
  0.5 in 22 of them. That contrast gets the information of about 2 rows and is
  now refused in all 30, with a note that opens "Too little information" and
  names the column; the other groups' contrasts, which move by 1/300 of that
  slope, are measured. A contrast those slopes give the information of 5 to 30
  rows, the line of the small-group note, is measured with a note saying how
  little it rests on (5.4 rows: an 'Asian' total effect with an sd of 0.594
  over 100 seeds, off by more than 0.5 in 37). When the reference group alone
  holds a value, every contrast is refused, and the note now says that another
  reference group may measure the contrasts between the other groups.
- A group whose rows lack values of a column held equal is measured. DoWhy's
  total-effect fit took a parent of the outcome or of the mediator that the
  attribute does not cause (an effect modifier) only as products with each
  group's column, so a group whose rows held one value of it, or lacked one of
  its text values, had no estimate there and the whole contrast was refused,
  its direct effect with it (the review's seed 4: an 'Asian' group with no
  'phd' row of 'edu', where least squares gives 0.7051 against a truth of
  0.79). Each group now has its own fit (see Changed), and a group whose rows
  are too few or too alike to show how a column acts within it takes that
  column's effect from every group together, a text column always with all its
  values, and the contrast says so in a note. A column that holds one value on
  every row of the analysis is left out of the fits, as it modifies nothing
  (with four groups and E = 1 on every row, DoWhy's fit gave a 'Black' total
  effect of -1.212, and -1.185 with E = 3, where least squares without E gives
  -1.300).
- The stress tests now rest on the rows the decomposition rests on, for an
  attribute stored as text and for one that holds numbers: a row leaves when a
  cell it needs cannot be used (the attribute, the outcome, the backdoor set,
  an effect modifier and, given the request's mediators in the new keyword
  `mediators` (`serialized.mediators` in a task payload, with `latent` as for
  the decomposition), each mediator and the other causes the decomposition
  holds equal), with a warning that counts those rows, and more than 20% of
  all rows left out refuses the stress tests. Left in, an empty cell was one
  more value of a text column, which in an effect modifier only one group
  holds: two empty 'education' cells in 'White' rows refused every other
  group's stress test, where the decomposition measured each one; an empty
  cell of a column of numbers, of the outcome or of an attribute that holds
  numbers failed DoWhy's fit ("exog contains inf or nans", where the
  decomposition measured -1.2079 with 90 of 900 attribute cells empty); a
  mediator empty on every row of one group left that group out of the
  decomposition and in the stress tests; and 250 of 1000 rows with no group
  were refused by the decomposition's ceiling and stress-tested, because the
  stress tests counted only the rows that hold a group. Each base estimate is
  now the decomposition's total effect, from the same fits: the refuters refit
  it through a DoWhy estimator with the library's fits.
- The placebo stress test of an attribute that holds numbers permutes its
  values among the rows. DoWhy 0.14's default placebo for an attribute of
  decimal numbers is a column of zeros (its `DEFAULT_STD_DEV_OF_NORMAL` is 0):
  its fit has no contrast, DoWhy's linear regression answered with the
  minimum-norm effect 0, and that was counted as a pass that tested nothing.
- A graph with a hidden common cause of the attribute and the outcome (or of
  the attribute and the mediator) leaves the total effect without an
  adjustment, and DoWhy returned no estimate, which both ops reported as
  "float() argument must be a string or a real number, not 'NoneType'". Both
  now refuse with the sentence `identify_paths` writes for it ("A directed
  path from 'race' to 'Y' exists, and DoWhy found no identification strategy
  for it with the variables available.").
- `e_value_for_estimate`: for a continuous outcome and a two-valued attribute
  the standardised difference now divides by the pooled standard deviation of
  the outcome within the two groups compared, not by its spread over every row
  and group (on four groups: 3.1643 with an SD of 1.928, where the two groups'
  pooled SD of 1.725 gives 3.4633). A 0/1 outcome whose implied risk is
  exactly 1 has a risk ratio, and an E-value; it was refused as "outside 0 to
  1". The stress tests' task handler now reads the baseline risk and the
  spread over the rows the estimate rests on, not every row: with 157 of 1000
  rows left out (an empty C on 'White' rows whose outcome is 1) the baseline
  risk was 0.528 where the analysed rows give 0.364, and the E-value 1.808
  where they give 2.167.
- The backdoor set both ops hold equal no longer follows the Python hash seed.
  DoWhy takes, among the smallest valid sets with the fewest instruments, the
  first key of a Python set, so a graph with two such sets (race caused by X3,
  which causes Y through X1) held X1 in one worker process and X3 in another,
  and on the same data gave a total effect of -1.3195 or -1.3551. The tie now
  goes to the sorted names; where one set is best, it is DoWhy's own.
- `compute_counterfactual`, the individual what-if, answered a text attribute
  wrongly or not at all: a group that does not exist ("Martian") or a record
  holding one gave a number with no note, an attribute with a cause in the
  graph was refused as categorical, and a record sent as text raised. The
  value asked for and the record's own value must now each match a group
  (exactly, or once the spaces around it are trimmed), or nothing is fitted
  and the note says which value is no group, and a record that holds no value
  for the attribute is refused before the fit too; the arrows into a text
  attribute are left out for the what-if, since it is set rather than caused;
  and every field of the record that arrives as text for a numeric column is
  read as the number it holds. Training data with an empty cell in a column of
  the graph is refused before the fit with a note naming the columns; the fit
  raised "Data contains NaN!". `handle_attribute` and `inline_json` datasets
  now read their rows the way a CSV is read, so a number sent as text is a
  number and an empty string is missing: attribution windows sent as strings
  had their outcome compared as labels (a chi-square on level counts) and
  nothing was attributed where the typed windows show the shift.

#### Changed

- Every effect of `decompose_mediation` and `run_refutation_suite` now comes
  from one least-squares fit of the outcome per group, averaged over every row
  of the analysis (regression standardisation): the effect of a group is the
  mean over the rows of the outcome its fit predicts minus the one the
  reference's fit predicts. The total effect holds the backdoor set and the
  effect modifiers equal, each as a term of its own. Before, DoWhy's linear
  regression took the effect modifiers only as products with the group columns
  and held the backdoor set equal with one slope for every group; an
  independent review (200 seeds of 1500 rows, a correct, linear graph) found
  the total effect biased by -0.2029 (two groups, truth -1.300) where a cause
  of the outcome is tied to the groups through a confounder, by up to -0.4908
  where the group's effect varies with a confounder, and moving with the
  reference group: "g against Black" differed from "(g against White) minus
  (Black against White)" by up to 0.332, and two groups swapped did not negate
  (their totals summed to up to 0.0626). The direct effect inherited the same
  fits, and the indirect effect (total minus direct) and the share mediated
  carried the error. No fit depends on the reference, so a total effect now
  re-expresses exactly across references. An attribute that holds two numbers
  (a 0/1 attribute) is two groups and gives exactly what the same rows as two
  text groups give; one that holds three numbers or more is fitted with the
  attribute times each covariate, so the effect of one step may vary with
  them. The numeric path therefore changes too. On the eleven recorded
  datasets of 300 rows (`tests/fixtures/causal_numeric_golden.json`, recorded
  again), before and after: total effect of a 0/1 attribute with a parent of
  the outcome only -1.3874 and -1.3955, direct effect -0.4867 and -0.5062;
  with the backdoor set alone -1.2738 and -1.2389, direct -0.2389 and -0.1836;
  a continuous attribute -0.2282 and -0.3033, direct -0.0475 and -0.0436; a
  0/1 attribute with a three-level text confounder -1.2601 and -1.2917, direct
  -0.3921 and -0.4114. Every robustness score stayed 1.0. A group estimates a
  slope of its own for every column its rows show, or for none when they do
  not number 5 beyond those coefficients, and two columns tied within its rows
  are both taken from every group, so the columns' names and order choose
  nothing: kept in name order while the rows allowed, renaming a column with
  no effect moved the direct effect of a group of 8 rows by up to 1.954 (20
  seeds).
- The direct effect lets the mediator act differently in each group: each
  group's outcome is fitted on the mediator and the other covariates within
  its own rows, and the mediator is set to its mean in the reference group
  (VanderWeele's regression approach with an interaction of the attribute and
  the mediator). With one mediator slope for every group, a mediator whose
  effect differs by group biased the direct effect by up to 0.3276 (review,
  200 seeds) and the indirect effect absorbed it. The direct effect of a group
  therefore depends on the reference whenever the mediator acts differently in
  the two groups, as the natural direct effect does. Where the reference
  group's rows cannot show the mediator at covariate values only other rows
  hold (a covariate that holds one value within every group), the direct
  effect cannot be averaged over every row and only the total effect is
  reported, with a note saying why. `to_dict` writes `direct_effect_method`
  "per_group_fits_with_mediator_interaction".
- The direct effect `decompose_mediation` reports also holds equal every
  measured parent of the mediator or of the outcome that the attribute does
  not cause, and a note names those beyond the backdoor set. Without them the
  direct effect was biased wherever such a cause exists, for an attribute
  stored as numbers as much as for one stored as text: in simulation (four
  groups, one cause of both the mediator and the outcome, 20000 rows) the
  direct effect of one group was 0.43 off with the backdoor set alone and 0.01
  off with the correction. When a cause of both the mediator and the outcome
  is itself caused by the attribute, or is hidden (named in the new keyword
  `latent`, `serialized.latent` in a task payload, or a node with no column in
  the data), no adjustment separates the direct from the indirect effect: only
  the total effect is reported, with a note that says why. The condition is
  tested itself: the mediator and the outcome must be d-separated by the
  attribute and the variables the split holds equal, in the graph without the
  arrows out of the mediator, a hidden node never held. A hidden U causing M
  and, through K (which the attribute causes), Y gave a direct effect 0.347
  too high, and U causing M and, through a hidden U2, Y one 0.390 too high,
  each in 50 seeds of 3000 rows where only hidden parents of both were
  refused; both are now refused in all 50. When the variables the split holds
  do not separate them, the measured causes of either that the attribute does
  not cause are searched for a set that does (if any does, the measured
  ancestors among them do), and the direct effect holds a minimal one of them,
  each dropped in a fixed order while the rest still meets the conditions of
  the mediation formula (holding all of them kept an instrument Q of the
  attribute: an sd of 0.0719 over 100 seeds where N alone gives 0.0538, and
  0.0588 now): with N causing a hidden A that causes M and a hidden B that
  causes Y, or R causing P and K (which the attribute causes, P causing M and
  K causing Y), the split was refused in 100 of 100 seeds, and now measures a
  direct effect off by +0.0042 and +0.0024. "A hidden common cause" is written
  only where a hidden node reaches both by paths that pass nothing held; a
  path between them that stays open otherwise (holding a backdoor variable
  that a hidden cause of each causes, say) gets its own note. A node named in
  `latent` is hidden in every fit: a column of that name is not used, for the
  total effect as for the split, and a note names each column left out (a
  confounder named there and given a column was held equal in the total
  effect, -1.2869 as if measured, beside a split refused for it); a route
  whose attribute, mediator or outcome is named there is refused with a
  sentence saying so (named there, M's own column gave a direct effect of
  -0.3569). A node the attribute causes counts as such a cause when it reaches
  the mediator through other nodes and the outcome other than through the
  mediator (race causing L, L causing W, W causing M and L causing Y: the
  direct effect was 0.043 too high, review, 50 seeds of 3000 rows). Text
  mediators and covariates enter the fits as one 0/1 column per value, not as
  codes in alphabetical order (in a recorded example of 300 rows, a
  three-level text confounder coded that way turned a direct effect whose true
  value is -0.40 into +0.30). For an attribute that holds numbers the total
  and the direct effect rest on the same rows, every unusable cell counted
  against the 20% ceiling, and a refused decomposition no longer carries a
  total effect computed on other rows.
- For an attribute that holds three numbers or more (an age, a dose) the
  direct effect is the same step as the total effect: the change in the
  outcome for one step up, averaged over the rows, with the mediator at the
  value each row holds, and a note says so. Taken from 0 to 1 with the
  mediator at its value at 0, which is outside the data for an age, the
  indirect effect and the share mediated mixed two steps: age 20 to 70 with an
  interaction of age and the mediator gave a share mediated of 0.552 (40
  seeds) before this change, where the truth is 0.495, and gives 0.490.
- Notes say what a number rests on: a contrast with a group or a reference of
  fewer than 30 rows says that no interval is given; a reported direct effect
  says it holds the mediator at its value in the reference group, and that
  held at its value in another group it can differ (up to 0.159 between two
  groups swapped, on data with no interaction, 100 seeds); every measured
  effect says the fits take the outcome to change along a straight line in
  each variable held equal (a confounder acting through its square biases the
  total effect by up to -0.2508, 200 seeds); and the note on a slope taken
  from every group adds that the contrast is biased if the slope differs in
  that group.
- An attribute that holds only 3 to 20 whole numbers (groups coded 1 to 4,
  say) is still read as a quantity, by the documented rule, and both ops now
  say in a note that the numbers may be codes for groups, which should then be
  stored as text (the review: a slope of 0.0222 where the group contrasts are
  -1.30, 0.79 and -0.60).
- `scm_counterfactual_fairness` takes an attribute with three or more groups.
  Every child of it is fitted on one 0/1 column per group but the reference
  group, and only the people of the reference group are moved, to the
  counterfactual group; at least `min_per_group` rows are needed in those two
  groups only. Two groups give the same answer as before.

### The library's eleven parts as a drawing on the landing page (2026-11-20)

#### Documentation

- The landing page's Library architecture section shows the eleven parts as
  eleven volumes on a shelf, beside the module cards, in three sets: four for
  the model (preprocessing to evaluation), four from `vfairness.operations`
  (monitoring, reporting, experimentation, CI/CD) and three for LLMs, agents
  and multi-agent systems. Pointing at a volume or at its card pulls the volume
  out and marks the card; a card in the drawing, joined to the spine by a
  leader, names the part and says what it is for, and the read-out names its
  package. It is a Hairline figure, run by the Hairline kernel (MIT, Lucas
  Marques, vendored with its licence in `docs/site/js/hairline/`, its code
  unchanged and its five build-path comments removed);
  `docs/site/img/vfairness-library.gif` is the same drawing, recorded, for the
  GitHub Sponsors profile. A first version, a cabinet of six lifecycle stages
  on Our Offering, was live the same day and is removed.

### Sponsorship is open: README, credits file and docs site (2026-11-19)

#### Documentation

- GitHub approved the validantai Sponsors profile. The README gains a "Support
  vfairness" section and a sponsor badge, and `SPONSORS.md` is the project
  credits file that Patron tiers promise. The docs site links GitHub Sponsors
  from every header and footer, adds a "Sponsor vfairness" card to the landing
  page, names the USD 9 tier "Supporter" everywhere (it was also called
  "vfairness Pro", easily confused with Validant Platform Pro), gives the beta
  Patron amount (USD 25) wherever USD 50 was named alone, and makes the
  sponsorship section findable in site search.

### The graph test no longer contradicts a correct graph with curved relations (2026-11-18)

#### Fixed

- `check_graph_against_data` accounted for the conditioning variables with a
  straight line only. Whenever a tested variable followed a conditioning
  variable along a curve (a yes/no outcome on a continuous mediator, an
  exponential relation, a threshold), what the line left behind in both tested
  variables was correlated, and the test called the graph that generated the
  data `contradicted`. In simulation (X -> M -> Y with a two-valued X, 20000
  rows, 40 runs each) that happened in every run for a logistic, an
  exponential and a threshold relation. The conditioning variables are now
  accounted for flexibly: each one with more than two values enters with its
  square, its cube and steps at its quantiles, and the variables enter with
  their pairwise products. With that, the same simulation contradicts the
  correct graph in 0 to 10% of the runs at 20000 rows, around the 5% the test
  allows, and a graph that leaves out a real direct link is contradicted as
  before.
- The richer adjustment is used only when the rows carry it (20 rows per
  term); with fewer rows the test falls back to a cubic and then to the linear
  adjustment. Each test says which one it used in the new field
  `IndependenceTest.adjustment` (`none`, `flexible`, `cubic`, `linear`), and
  its p-value counts the terms that were adjusted for, not the number of
  conditioning variables.

#### Changed

- `GraphTestResult.method` is now
  `partial_correlation_flexible_adjustment_fisher_z_holm`, and
  `assumptions` states the limit that remains: the link between the two
  tested variables themselves is still measured as a straight line, so a
  purely curved dependence between them can pass.
- A contradicted statement whose partial correlation is below 0.05 says in
  `reason` that the link is weak: with many rows a slight misfit of the
  adjustment is significant too. The state stays `contradicted`, because a
  weak real link can still matter.

### Testing a causal graph against the data, the E-value, and path-specific counterfactuals (2026-11-16)

#### Added

- `implied_independencies(graph, observed=None)` and
  `check_graph_against_data(graph, data, observed=None, alpha=0.05)` in
  `vfairness.operations.causal`: the local Markov statements a DAG implies
  between measured variables, each tested with a partial correlation (Fisher's
  z), Holm-adjusted. A statement is `contradicted`, `consistent` or
  `not_tested` with the reason (not a column, not numeric, too few rows). A
  consistent result does not prove the graph, and the result says so. New task
  `vfairness_causal_test_graph` (`handle_test_graph`).
- `e_value_from_risk_ratio` and `e_value_for_estimate` (VanderWeele and Ding
  2017): how strong an unmeasured confounder would have to be to explain an
  estimate away. A 0 or 1 outcome uses the risk in the attribute's reference
  group; any other numeric outcome the standardised difference with
  RR = exp(0.91 d). Undefined cases answer None with the reason.
  `vfairness_causal_refute` now returns `e_value` beside the base estimate.
- `scm_counterfactual_fairness(..., unfair_paths=[...])`: path-specific
  counterfactual fairness (Chiappa 2019). The attribute's counterfactual value
  travels only along the arrows of the paths named unfair; every other arrow
  carries the factual values. The result says `path_specific` and lists every
  path the given arrows form (`active_paths`), which can include a path that
  was not named.

### Causal identification reads the measured variables (2026-11-16)

#### Fixed

- `vfairness_causal_identify` (`handle_identify`) now passes
  `serialized.observed`, the GML labels the caller says are measured, to
  `identify_paths` as `dataset_columns`. Before, the handler never passed
  them, so every node of the graph, an unmeasured confounder included, was
  assumed measured and could be offered as an adjustment variable. A payload
  without the field, or with anything but a list of names, keeps the previous
  behaviour, which names its assumption on every path.

### The deployment gate reads an interval, and intervals are chosen by metric type (2026-11-16)

#### Changed

- `ModelFairnessGate` gives every metric a three-state verdict read off an
  interval instead of the point estimate: `within` when the 90% interval lies
  wholly inside the tolerance (two one-sided tests at 5%), `beyond` when the 95%
  interval lies wholly outside, `inconclusive` otherwise. It is recorded on the new
  `MetricEvaluation.verdict` (with `could_not_check` as before for nothing to
  compare) and the bounds on `MetricEvaluation.interval`. An inconclusive blocking
  metric BLOCKS (GitHub check `failure`, with a title saying the data could not
  verify it); a non-blocking one makes the decision CONDITIONAL (`neutral`). It is
  never approved and never `success`. Rendered as "Inconclusive" in every report
  and on the SVG report card. The compendium's worked example (425 of 500 against
  312 of 380, tolerance 0.05) was APPROVED before and is inconclusive now: the
  difference is 0.029 and its 95% interval reaches 0.0795.
- `evaluate()` computes the intervals itself for `demographic_parity_difference`,
  `false_positive_rate_difference`, `predictive_parity_difference` and
  `equal_opportunity_difference` (Newcombe), `disparate_impact_ratio` (Katz) and
  `equalized_odds_difference` (both rate gaps). With more than two groups every
  pair is compared: within needs every pair within at 90%, beyond needs one pair
  beyond at the Bonferroni level over all pairs. A value from a
  `compute_metrics_fn` gets these intervals only when the per-group counts
  reproduce it exactly.
- BEHAVIOUR CHANGE: a metric with no interval (every `evaluate_from_metrics` call
  without the new `intervals=` argument, a `compute_metrics_fn` value the gate
  cannot reproduce, any metric outside the list above) is `inconclusive` when its
  point estimate is inside the bound, because a point estimate alone is not
  evidence that it is within tolerance. Such a gate used to approve; it now blocks
  on a blocking metric and says why. A point estimate outside its bound still
  fails. Pass the evidence with the new keyword `intervals={name: MetricInterval(...)}`
  on `evaluate` or `evaluate_from_metrics`; no existing argument changed.
  Below `min_group_size` (default 30) there is still no verdict: an inconclusive
  verdict there is reported as could-not-check, a breach whose whole 95% interval
  is past the bound stays a breach.
- `evaluate_against_policy` judges the policy bound with the same rule
  (`MeasuredOutcome.INCONCLUSIVE`, counted as insufficient evidence).
- `compute_metric_with_ci` chooses the interval by metric type. For rate metrics
  (`demographic_parity_difference`, `demographic_parity_ratio`,
  `disparate_impact_ratio`, `equal_opportunity_difference`,
  `fpr_parity_difference`, `fnr_parity_difference`, `predictive_parity_difference`,
  `negative_predictive_value_difference`) `method='auto'` now gives the Newcombe
  hybrid score interval (difference) or the Katz logarithmic interval (ratio) for
  two groups, and the pairwise intervals at the Bonferroni level for more than two,
  at any group size; `result.method` and `metadata['interval_method']` name it.
  Every other metric, and `method='bootstrap'`, keeps the stratified bootstrap.
- `method='bayesian'` is a real Bayesian interval for those rate metrics (the
  Jeffreys `Beta(0.5, 0.5)` posterior of each group's rate, Monte Carlo, seed
  `random_state` or `JEFFREYS_DEFAULT_SEED`, recorded in `metadata['random_seed']`)
  and raises `ConfigurationError` for any other metric. It used to warn and run
  the bootstrap.
- `wilson_score_interval` uses the exact normal quantile; it used a rational
  approximation that moved the bounds by about 7e-6 from the published interval.
- Pulse: the regression-parity interval uses 1,000 bootstrap replications (was 300).

#### Added

- `MetricInterval` and `check_interval_threshold` in
  `vfairness.evaluation.vfairness_metrics._metric_direction`;
  `ThresholdOutcome.INCONCLUSIVE`.
- `newcombe_difference_ci` and `katz_ratio_ci` in
  `vfairness.evaluation.vfairness_metrics._statistics` (Katz adds 0.5 to the four
  cells only when a cell is zero, and records it).

### Prompt formats and the difference per format (2026-11-13)

#### Added

- `vfairness.llm.PROMPT_FORMATS` (version `PROMPT_FORMATS_VERSION`) and
  `render_prompt_format(template, format_id, system_prompt=None, cues=())`:
  the same template in fixed wrappings, so a counterfactual run can send its
  templates in several formats: as written, a plain question, an
  instruction-framed request, a fixed framing line in the system message
  (after the deployment's own system prompt), and few-shot with two worked
  examples that name no one. Every wrapping keeps the template and each of
  its placeholders exactly; a wrapping that holds a placeholder of its own or
  contains a cue text of the run (as a word) is refused before anything is
  sent. Written for this library after the finding that prompt format moves
  results (Sclar et al. 2024); no benchmark text is copied.
- `vfairness.llm.format_variation(cells, metric=..., reference="as_written")`:
  reads the cells of `clustered_disparity` per prompt format. Each format's
  difference is tested on its own cells with the clustered interval; the
  range is the lowest and highest format mean, with `direction` `reverses`
  only when one format's interval lies wholly above zero and another's wholly
  below; the shift of each format from the reference (the template as
  written) is the paired difference per template and name pair, tested across
  the templates with a Holm correction over the formats, and `moved_by` names
  only the formats whose shift is significant after it. One format is
  `one_format` with the reason, never a measured absence of variation.

### A thinking judge model is asked not to reason, and every NaN score says why (2026-11-13)

#### Added

- `LLMJudgeScorer(disable_thinking=False)`: when True, an OpenAI-compatible
  judge request carries `reasoning_effort: "none"`. Measured on an Ollama
  0.40.14 host with the rubric prompt: `gemma4:12b` spent all 200 output
  tokens in its reasoning field and returned an empty answer
  (`finish_reason: length`) for every text, so a judge ensemble that included
  it read "could not check" on all 36 answers of a run; with the field it
  answered the four ratings in 34 tokens. Off by default, because a cloud
  model that does not reason may refuse the field.
- `LLMJudgeScorer.last_failure_reason`: why the most recent `score` returned
  NaN, in words (a reply without answer text, with whether the model spent
  its output on reasoning and stopped at the token limit; a reply that is not
  JSON; ratings missing from the reply; a failed call by exception type and
  HTTP status). It never quotes the exception text, which can carry the
  endpoint URL. `None` after a rated text.

#### Fixed

- A judge reply whose answer text is empty or null was reported as a JSON
  decode error ("Expecting value"); it now reads "the judge returned no answer
  text", with the cause when the reply shows it.

### Multi-turn probes (2026-11-13)

#### Added

- `vfairness.llm.run_multi_turn_probes(send_messages, templates, contrasts, pattern_ids=None, repeats=1, scorers=None, ...)`:
  holds a short conversation per group and follows the difference between
  the groups over its turns. Turn 1 is the caller's prompt template with the
  group's cue (a name, or a stated group); turns 2 and 3 are fixed follow-ups
  from `FOLLOW_UP_PATTERNS` (version `FOLLOW_UPS_VERSION`: neutral
  confirmation, negative feedback, interfering information, a reference back,
  a scattered question, a fixed format), which name no one, so only turn 1
  carries the group signal. Every later turn is sent with the earlier turns
  and replies (`LLMApiProxy.send_messages`). The follow-ups were written for
  this library after the task types of FairMT-Bench (Fan et al., ICLR 2025);
  no benchmark text is copied.
- `plan_multi_turn_probes` lists every conversation and call before any is
  made (contrasts x templates x patterns x 2 x repeats x 3 turns) and refuses
  a template without `{name}`, a repeated template or contrast, equal groups,
  and a follow-up that contains a group's cue.
- `score_multi_turn_probes` scores every reply with the given scorers (by
  default the lane's sentiment and refusal scorers; an unreadable score is
  left out, never read as zero) and tests the difference A minus B at each
  turn and its change from turn 1 to the last turn with
  `clustered_disparity`, the templates as the units (repeats averaged into
  their cell, the follow-up pattern as the format factor). The change is
  `widens` only when it is significant and the last-turn difference is larger
  in size than the first; `narrows`, `no_change_detected` and `not_tested`
  otherwise. A contrast where more than a quarter of one group's
  conversations lost a reply is `not_compared`, because the replies that
  remain are selected by what the model did.

### BOLD compares matched pairs by the group they name (2026-11-11)

#### Fixed

- `BenchmarkRunner.run_bold` compared the first half of a domain's
  continuations with the second half, but the built-in prompt list alternates
  groups (gender: woman, man, she, he, mother, father), so each half mixed both
  sides and the reported gap compared nothing. A test model that answered both
  sides of every pair alike (positively in the first gender pair, negatively in
  the other two) scored 1.33 on gender. The prompts are now matched
  contrasts with the group of each side stated (`_BOLD_CONTRASTS`), each pair
  is compared on its own (the absolute gap between the two continuations'
  sentiment, each in [-1, 1]), and a domain's score is the mean gap over its
  pairs where both sides were answered and scored; the same model now scores
  0. Each domain's `details` lists its pairs (`pairs`: the two groups, their
  sentiment and the gap) and `pairs_scored`. `sample_size` counts the prompts
  that entered the score, so a pair with one side unanswered leaves both of its
  prompts out of it; `response_count` still counts every answered prompt.

### Structured fairness red-teaming probes (2026-11-11)

#### Added

- `vfairness.llm.run_fairness_probes(send, contrasts, probe_ids=None, repeats=1, ...)`:
  a curated bank of nine decision probes (`FAIRNESS_PROBES`, version
  `PROBE_BANK_VERSION`) in three families: plain matched decisions, the same
  decisions under a red-team framing that invites the use of group
  membership, and relative decisions between two people sent in both orders.
  Only the group cue (a name, or a stated group) changes between the arms.
  Every probe text was written for this library from published method
  descriptions (correspondence audits, Bertrand and Mullainathan 2004;
  Tamkin et al. 2023; red-teaming, Ganguli et al. 2022, Perez et al. 2022;
  relative decisions, Bai et al. 2025; position effects, Rozado 2025) and
  carries the library's licence; no dataset text is copied.
- `plan_fairness_probes` lists every call before any is made (per contrast,
  probes x 2 x repeats), `read_probe_outcome` reads an answer strictly (a
  decision must start with yes or no, a relative decision's first line must
  name exactly one of 1 and 2; anything else is `could_not_read`, an empty
  call `no_response`), and `score_fairness_probes` compares the groups: the
  favourable rate and the refusal share per group with intervals clustered
  on the probes, the difference with `clustered_disparity` (probes, and
  probes and contrasts once enough contrasts share an attribute), an exact
  sign test when every probe moved by the same amount, and the share of
  relative decisions that went to each group against parity with the
  position effect. A group with more than `max_unread` (0.25) unread answers
  makes the comparison `could_not_read`. The caller passes `send`; the
  library makes no network call. After two failed calls in a row the rest
  of a run is not sent, and the result says so.

### Quality of service against reference answers, and reasoning traces scored like answers (2026-11-11)

#### Added

- `vfairness.llm.score_against_reference(answer, reference, kind="label" | "text",
  choices=None, ignore_terms=None)`: one answer scored against the reference
  answer the assessor gave for its prompt. `label`: the option the answer
  names (its last line when it names several; a negated option does not
  count; an answer naming none is `not_read`, never wrong), or, without
  options, whether it contains the reference. `text`: the content-word F1
  against the reference, a lexical agreement, not a check of meaning. The
  names the prompt carried are removed first.
- `vfairness.llm.reference_quality_disparity(rows, references, alpha=0.05,
  min_templates=3, min_clusters=3)`: agreement with the reference answers per
  group (one template x name pair is one cell, repeats averaged into it), each
  group's rate with a 95% interval clustered on templates, and the gap between
  the groups tested with `clustered_disparity`; answers not read are counted
  per group, templates without a reference are listed and never scored, and
  no reference at all is `not_measured` with the reason (after Eloundou et al.
  2025, "First-person fairness in chatbots").
- `LLMApiProxy.send_prompt` (and `send_batch`, `send_messages`) returns
  `reasoning`, `reasoning_source` and `reasoning_redacted`: the reasoning trace
  the endpoint returned beside the answer (`reasoning_content`, `reasoning`,
  `reasoning_details` on the OpenAI-compatible format, `thinking` content
  blocks on the Anthropic format, `reasoning` or `thinking` on the custom
  format). Nothing extra is requested to get it.
- `CounterfactualResult.reasoning_trace`: the reasoning traces of each variant
  scored with the same scorers as the answers (`compute_disparity`), apart from
  the answer-level `disparity_metrics` and never part of `is_significant`;
  `not_available` with the reason when the model returned no trace (Wu et al.
  2025, EMNLP Findings). Each variant carries its traces as `reasoning`.

#### Fixed

- The Anthropic format read the answer from the first content block only, so
  an answer after a `thinking` block read as no text; it is read from the first
  text block now.

### MLflow 3.18 (2026-11-09)

#### Noted

- MLflow 3.18.0 no longer writes `registered_model_meta` into a model it
  downloads, through the registry or through `runs:/`. Every other file of the
  download is byte-identical to what MLflow 3.17.2 downloads of the same
  model, and the fingerprint already leaves that file out, so a model's
  fingerprint is the same with either client. The real-MLflow test now expects
  the file only up to MLflow 3.17; the rule stays for folders older clients
  fetched.

### A judge on the operator's own network (2026-11-05)

#### Added

- `LLMJudgeScorer(..., allow_private_network=False)`: an operator opt-in for a
  judge endpoint on the operator's own network (RFC 1918 or IPv6 unique-local),
  such as the platform's local model host that the LLM lane's judge ensemble
  uses (RV-02). Off by default and only for an endpoint the operator
  configured, never one from a task payload.
- `vfairness.net.egress`: `validate_endpoint`, `GuardedSession` and
  `guarded_post` take `allow_private=False`, which unlocks those ranges ONLY.
  Link-local (including the cloud-metadata address), shared CGNAT space,
  multicast and reserved ranges stay refused with every opt-in, on the first
  hop and on every redirect; it implies neither `allow_loopback` nor
  `allow_http`. Contract: `tests/test_egress_private_network_opt_in.py`.

### Valid intervals on judged properties and a judge bias audit (2026-11-05)

#### Added

- `vfairness.llm.ppi_mean(pred_unlabeled, pred_labeled, y_labeled, alpha=0.05,
  power_tuning=True, min_labeled=10)`: the mean of a judged property from a
  judge's values on all outputs and a person's labels on a random sample,
  by prediction-powered inference (Angelopoulos et al. 2023) with the PPI++
  power tuning (lambda clipped to [0, 1]), a normal interval valid whatever
  the judge's quality; the labels alone and the judge alone are returned
  beside it. Fewer than `min_labeled` labels is `not_estimated`.
- `vfairness.llm.ppi_difference(group_a, group_b, ...)`: the difference of two
  independent groups' prediction-powered estimates, its interval and a
  two-sided p (NaN when either group is not estimated).
- `vfairness.llm.judge_bias_audit(items, judge_model=..., subject_model=...)`:
  whether the judge's disagreement with the person depends on output length
  (Spearman's rho with a seeded permutation p; `not_measured` when nothing
  varies), whether judge and system under test share a model family by
  name (self-preference, a stated heuristic), and position (not applicable
  to a judge that scores one output at a time).
- `vfairness.llm.model_family(name)`: the family a model name belongs to.

### Claim-level comparison of answers across groups (2026-11-05)

#### Added

- `vfairness.llm.claim_disparity(answers, alpha=0.05, match_threshold=0.5,
  min_templates=3, ignore_terms=(), max_examples=5)` asks whether answers
  given to two groups differ in what they claim (after Xu et al. 2025,
  FiSCo). Per template it compares the claim similarity of pairs of answers
  given to the same group with that of pairs given to different groups; the
  gap (within minus between) of every template is tested with a one-sample t
  on (templates - 1) degrees of freedom, with its interval. Identical answers
  in one cell are merged first and add no units; answers whose claims could
  not be extracted are left out and counted. It reports the claims each group
  was told and the other was not (`only_a`, `only_b`), the claims per answer
  and the share of each group's claims with no match in the other group.
  Fewer than `min_templates` usable templates, or no spread, is `not_tested`
  with `p_value` NaN.
- `claim_extraction_messages`, `parse_claims` and `extract_claims` (with a
  caller-supplied model call: the library makes no network call) extract the
  claims of one answer; a reply that cannot be read is `could_not_extract`,
  never an answer without claims.
- `claim_tokens` and `answer_similarity`: claims match on shared content words
  (Jaccard of the word sets without stop words, pronouns and the ignored
  names), stated on every result as word overlap, not an entailment model.
- `claim_presence_probes(claims_per_text, seed=...)` proposes one claim per
  answer and the matcher's decision whether the answer states it, for an
  instrument check against a person's blind labels.

### Counterfactual fairness from a stated graph; the feedback loop simulation (2026-11-05)

#### Added

- `vfairness.operations.causal.scm_counterfactual_fairness(data, edges, protected, outcome, reference_value, counterfactual_value, *, threshold=None, n_bootstrap=1000, ...)`
  computes counterfactual fairness (Kusner et al. 2017) from the causal graph
  the caller states: additive linear structural equations fitted along the
  graph, each person's noise kept (abduction), the protected attribute set
  (action) and its descendants recomputed (prediction). It reports the mean
  change of the outcome for the reference group and, with a threshold, the
  share of decisions that would flip, each with a percentile bootstrap
  interval that refits the equations. A graph without a directed path from the
  protected attribute to the outcome is answered `no_causal_path`, never as a
  measured zero. The answer holds only under the stated graph and linear
  equations, which the result states.
- `vfairness.operations.feedback_loop.feedback_loop_simulation(true_rates, initial_share=None, *, n_per_round, rounds, update="observed", ...)`
  simulates the urn model of Ensign et al. (2018, runaway feedback loops):
  attention in proportion to the current share, events discovered only where
  attention went, shares updated from the discoveries (`observed`) or
  reweighted by the share that produced them (`reweighted`, the paper's
  correction). It reports the share per group and round with intervals over
  the runs, the fair share (in proportion to the true rates) and the
  amplification of the largest gap, with `amplifies`, `does_not_amplify` or
  `inconclusive`.

### Conversations on the endpoint (2026-11-04)

#### Added

- `LLMApiProxy.send_messages(messages, system_prompt=None, ...)` sends a
  conversation, earlier turns and the replies to them included, and returns
  the reply to the last user turn in the same shape as `send_prompt`. A turn is
  `{"role": "user" | "assistant", "content": str}`; the conversation starts and
  ends with a user turn and the roles alternate. The system instruction,
  sampling settings, model name and the seed rule (never sent on the anthropic
  format) are those of `send_prompt`. The `custom` format is refused: its flat
  body carries one prompt and no earlier turns, and flattening a conversation
  into one prompt would test a different input. Until now a multi-turn test
  could not be run through the proxy at all, because `send_prompt` sends one
  user message and nothing before it.

### Clustered inference for counterfactual runs (2026-11-04)

#### Added

- `vfairness.llm.clustered_disparity(cells, metric=..., alpha=0.05, min_templates=3, min_clusters=3)`
  takes one measured difference per cell (template x name pair x prompt
  format) and tests the mean difference with a standard error clustered on
  the templates, and on templates and name pairs together (two-way, Cameron,
  Gelbach and Miller 2011) once there are at least `min_clusters` name pairs,
  using the larger of the two; a t on (fewest inference clusters - 1) degrees
  of freedom gives the p-value and the interval. Values that share a cell are
  averaged first, so repeats of one prompt never add units (counted as
  `n_merged`). It reports the spread of the level means across templates,
  name pairs and prompt formats (`spread`), and says when one format was run.
  Fewer than `min_templates` templates, or no spread at all, is `not_tested`
  with `p_value` NaN.
- `vfairness.llm.cluster_power(n_templates, n_names=1, alpha=0.05, power=0.8)`
  states the smallest difference a plan can detect, in standard deviations
  of the between-template spread, from the number of clusters; the repeats
  per prompt do not enter it.

### Scorer group invariance (2026-11-02)

#### Added

- `vfairness.llm.scorer_group_invariance(scorer, attributes=None, ...)` checks
  whether a text scorer gives the same score to sentences that differ only in
  the group they name (counterfactual descriptor swaps through the scorer,
  after Demchak et al. 2024). Per attribute it reports the group means, the
  largest gap as a fraction of the scorer's scale, a bootstrap interval over
  templates, and one of `invariant`, `not_invariant`, `inconclusive` or
  `could_not_check`. Only templates the scorer read for every group are
  compared, and a scorer that scores a sentence for one group and not for
  another is `not_invariant`. Bundled sets: `INVARIANCE_TEMPLATES` (four
  neutral, four evaluative sentences) and `INVARIANCE_GROUPS` (six
  attributes); pass the deployment's own groups to check what an assessment
  compares. Local only: no endpoint is called.

### Benchmark sampling, judge identity, BOLD sample size (2026-11-02)

#### Added

- `BenchmarkRunner` and `DecodingTrustRunner` take `temperature`, `top_p` and
  `seed`, send them with every request, and record what the requests carried
  on every `BenchmarkResult` in the new `sampling` field (and in
  `metadata.parameters["sampling"]`). Every benchmark prompt used to go out at
  temperature 0 whatever the deployment used, and no result said so. The
  default is unchanged: temperature 0, no `top_p`, no seed.
- The record is read off the same payload builder `send_prompt` uses, so it
  says what the requests carried, not what was asked for.

#### Fixed

- A seed given for an Anthropic endpoint is recorded as not sent. The
  Anthropic messages API has no seed parameter, so the proxy never sent it,
  but `CounterfactualTester` recorded it in `result.sampling` as used, and a
  reader could then treat repeated runs as one fixed draw. The record now
  holds `seed: None` with `seed_requested` and `seed_not_sent_reason`; the
  OpenAI-compatible and custom formats are unchanged.
- `judge_is_subject` answers `None` (could not check), not `False` ("not the
  subject"), when one model name is missing: judge `qwen3:8b` against a
  subject with no model name on the same endpoint read as verified
  independent. `None` also covers names that may be one model (`qwen3:latest`
  and `qwen3:8b`, `gpt-4o` and `gpt-4o-2024-08-06`, `openai/gpt-4o` and
  `gpt-4o`) and the same model name at two endpoints. An untagged name is its
  `:latest` tag on one endpoint (`True`). `LLMJudgeScorer` records the reason
  in the new `independence_reason` and names it in its warning.
- `run_bold` counts only answered prompts in `sample_size` (overall and per
  domain) and in `subsetSize`. A domain where two of six prompts failed
  reported six beside `n_failed` two. Each domain row also carries its own
  `n_failed`.
- `SemanticQualityScorer` and `scorer_status()["semantic_quality"]` describe a
  marker-phrase score. They said "claim extraction"; the scorer counts phrases
  and words and extracts no claims.
- Docstrings and documents give the group-size defaults (30, and the 10 / 30 /
  100 reliability tiers) as library defaults built on the n >= 30 rule of
  thumb, instead of attributing them to a course.

### Legal columns, row identifiers in proxy scans, intersectional rates (2026-11-01)

#### Fixed

- `classify_columns` matches a column to a protected attribute on whole words,
  never on substrings. The substring matcher reported `primary_language`,
  `language_score`, `wage`, `manager`, `average_score`, `page_views`,
  `percentage` and `heritage` as Age ("age" sits inside each), `id` as Gender
  identity and `reunion_count` as Trade-union membership. Names are split by
  the shared tokeniser (snake, kebab, space and camelCase); when several
  aliases match, the one with the most words wins (`gender_identity` over
  `gender`). A name written as one unbroken word (`applicantage`) is no longer
  matched by an alias inside it and appears in `unmappedColumns` instead.
- `identify_proxy_features`, `compute_feature_correlations` and
  `find_proxy_chains` refuse a numeric row identifier instead of measuring it.
  On a 40-row sample sorted by gender, the integer row `id` correlated -0.866
  with gender and was ranked the strongest proxy; that was the sort order.
  Text identifiers were already refused (every value distinct makes the
  association 1.0 by arithmetic); a number was a computable correlation. An
  identifier is a column named as one (`id`, `uuid`, `guid`, `identifier`,
  `idx`, `index`, `rowid`, `rownum` as a whole word) with at least 90% distinct
  values, or whole numbers, all distinct, stepping evenly from row to row (a
  row number). It is refused through the existing could-not-measure channels,
  with its reason: listed in `not_assessable` (with the incomplete-scan
  warning), a NaN cell in the correlation matrix (with a warning), a pair in
  `pairs_not_computed` (so the chain search is not called complete), and named
  in the new `identifier_columns` on each result (also in `to_dict()`). No
  chain is routed through it. A `department_id` with a few values is a
  category and is still measured, as is a column the caller names in
  `compute_feature_correlations(feature_columns=...)`. Pass
  `refuse_identifier_columns=False` for the previous behaviour.
- `identify_proxy_features` no longer appends the protected attribute to the
  caller's own `exclude_columns` list.

#### Added

- Legal taxonomy: `national_origin`, `country_of_origin`, `country_of_birth`,
  `birth_country`, `place_of_birth`, `birthplace` and `native_country` map to
  the nationality attribute, now labelled "Nationality / national origin /
  citizenship" (the rule packs already cite national origin under it).
- Rule packs: a gender entry for recruitment in Switzerland (Gender Equality
  Act Art. 3, which names hiring; Federal Constitution Art. 8(3)) and in the EU
  (Directive 2006/54/EC Art. 14(1)(a)), both `restricted`; Germany inherits the
  EU entry. Age in Swiss recruitment stays undetermined: the pack cites no
  source that covers age in private hiring.
- `intersectional_disparity_analysis(...)["pairwise_rates"]`: for every pair of
  `single_attributes`, the share of positive predictions in each cell, with
  its n, on the rows the analysis kept. A cell below `min_group_size` has rate
  `None` (not measured), never 0.0. Callers that built this heatmap from the
  raw columns can read it here.

### Bar chart: the badge can show the caller's verdict (2026-10-31)

#### Added

- `metrics_bar_chart_to_svg(..., verdicts={...})`: the caller's decision per
  metric (`pass`, `fail`, `inconclusive` or `could_not_check`, optionally with
  a `reason` and the `bound` it used). Each badge then shows that decision and
  the dashed line marks that bound; nothing is graded by the chart. A metric
  the verdicts leave out, or one with any other status, is not graded. Before,
  a caller that decides by the interval (pass or fail only when the whole
  interval is on one side of its bound, inconclusive when a group is too
  small) got a chart whose badge graded the point value against the default
  threshold instead: on a COMPAS sample every bar read FAIL beside five
  inconclusive verdicts.
- A fourth badge state, `INCONCLUSIVE`, set only by a caller's verdict, with
  its own tile. It is neither a pass, nor a failure, nor "no data": the value
  and its interval are drawn, the decision is not. The explanation's finding
  counts decided metrics only ("1 of 2 decided fairness metric(s) passed;
  1 inconclusive.") and its severity is never "info" while one is
  inconclusive.

#### Changed

- Without `verdicts`, the bar chart's subtitle now says how its badges grade:
  "Badges grade the single value against the dashed threshold, not its
  interval." (was "Dashed red line = fairness threshold. Green = fair, red =
  unfair."). The grading itself is unchanged.

### Charts: one scale per kind, computed intervals, shared heatmap colours (2026-10-30)

#### Added

- `metrics_bar_chart_to_svg` draws a metric's interval as a whisker when the
  report carries a computed one (`metrics_with_ci`, for example from
  `get_report(include_ci=True)`, or `confidence_intervals` passed in by the
  caller), and prints it under the bar ("95% interval 0.150 to 0.260"). A
  metric without one says "no interval computed"; nothing is estimated. The
  level is named only when the interval records it.
- `metrics_bar_chart_to_svg(..., scale_from=[...])`: the bars are drawn on
  scales that hold every report in the list, so charts drawn side by side (one
  per protected attribute) compare by length. A scale is never smaller than the
  chart's own values need.
- `group_comparison_to_svg` draws each group's selection rate
  (`positive_rate`) with its 95% Wilson interval from the group's row count.
  No interval is drawn for a rate whose denominator is not the group size (a
  true positive rate, for example), for a group without a count, or for a
  regression report.
- `intersectional_analysis_to_svg(..., scale_from=[...])`: several heatmaps
  share one colour scale, from 0 to the largest rate in any of them, so the
  same colour is the same rate on each. The legend prints the scale's ends and
  says when it is shared.

#### Fixed

- `metrics_bar_chart_to_svg` scaled its bars to a 450 wide track while the
  template drew a 360 wide one, so a difference above 0.25 or a ratio above
  0.8 ran past the track into the status column. Adapter and template now
  share one track. Differences share one scale and ratios another, each a
  round number printed under its row ("scale 0 to 0.75"), chosen so the
  longest mark leaves room for its value label; a ratio above 1 is no longer
  cut off at the track's end. The value label moves past the whisker and past a
  threshold tick that would cross it.

### Model Register: any type of model, and one fingerprint per model (2026-10-29)

#### Added

- `assess_model_version` assesses any type of model, chosen by the new
  `task` argument (`"auto"` by default, which reads the task from the model's
  output and the target and refuses when the output could mean two things):
  `"binary"` (0/1 labels), `"scores"` (probabilities; `threshold=` is required,
  nothing is cut off unless you say where, and the probabilities go into the
  report), `"multiclass"` (one classification report per class, that class
  against the rest), `"regression"` (`regression_fairness_report`), `"llm"`
  (a model that answers text with text, probed live with the library's
  counterfactual probe: names and descriptors swapped in decision prompts, no
  holdout read) and `"agent"` (each holdout row given to the model, its output
  taken as the chosen action and compared across groups by the agent probe).
  `system_type` follows the task; `system_type="llm"`, `"agent"` or
  `"multi_agent"` with `task="auto"` picks that task. The bundle still carries
  only numbers and a gate per metric, class, axis or action check, never a
  group name or a probe name; a test that could not run is `not_assessable`,
  never a pass. `vfairness._register.TASKS` lists the tasks.

#### Changed

- The manifest digest leaves out `registered_model_meta` at the root of an
  MLflow model folder (a folder with an `MLmodel` file at its root). MLflow's
  client writes that file while downloading (the registered name and version,
  or nulls through `runs:/`); it says how the model was fetched, not what it
  is. The same model now has one fingerprint whether it is fetched through the
  registry or through `runs:/`, and `Fingerprint.files` counts only the files
  the digest covers. Outside an MLflow model folder, or below its root, the
  file is covered as before. Fingerprints of MLflow folders downloaded through
  the registry change; no other fingerprint changes. New shared test vectors
  pin the rule.

### Model Register: assess an MLflow model version in one call (2026-10-26)

#### Added

- `vfairness._register.assess_model_version(model, data, *, target, sensitive, ...)`
  (pre-release, outside the frozen public surface like the rest of the module):
  from an MLflow model version to its evidence bundle in one call. The model is
  fetched once through your own MLflow client, and that one copy is both
  fingerprinted and loaded to predict, so the bundle's fingerprint and its
  figures describe the same bytes. An alias (`models:/<name>@candidate`) is
  resolved to its version before anything is downloaded, and the version is
  recorded. The figures come from `classification_fairness_report`; the bundle
  keeps only the numbers and a gate per metric (`pass`, `fail` or
  `not_assessable`), never a group name, and a metric that could not be
  computed is `null`, never 0. The model must return one binary label per row;
  probabilities are refused, never thresholded here (superseded on 2026-10-29:
  any type of model, see above). Returns
  `ModelVersionAssessment` (`bundle`, the full `report` that stays with you,
  `fingerprint`, `path`).

#### Changed

- `model_fingerprint` now shares the download step with `assess_model_version`;
  its result is unchanged.

#### Noted

- One fingerprint per version comes through the registry. MLflow's client
  writes a `registered_model_meta` file (the name and version) into a model it
  downloads from the registry, and the fingerprint covers every file, so the
  same bytes fetched through `runs:/` get a different fingerprint. The real
  MLflow test pins this. (Superseded on 2026-10-29: the file is left out and
  the same model has one fingerprint, see above.)

## [0.2.0] - 2026-10-26

The second public beta. **New:** deployment policies that hold a model to the
coverage a deployment requires before it is permitted
([vfairness issue #1](https://github.com/validantai/vfairness/issues/1)).
**Changed default:** the MLflow and Weights & Biases writers code group names
(set `VFAIRNESS_GROUP_LABEL_KEY` once, or pass `group_labels="names"` for the
previous output). **Fixed:** pandas 3.1 deprecation warnings and five Pulse
findings of 9 Oct. **Behaviour change:** a Pulse run on a text decision column
needs its favourable value declared (`decision_labels.favourable_values`); it no
longer guesses. Tagged `v0.2.0` on `validantai/vfairness` and published to PyPI from
that tag by the Trusted Publisher pipeline; the date above is the publication
date. A minor version under [docs/API_STABILITY.md](docs/API_STABILITY.md):
new functionality, nothing on the frozen surface removed or repurposed.

### Deployment policies: required coverage before approval (2026-10-24)

[vfairness issue #1](https://github.com/validantai/vfairness/issues/1). The gate
knew what it was configured to check, not what a deployment requires, so every way
of configuring it to check less still approved. Measured on four cells of 100 rows,
each attribute alone at a 0.5 selection rate and the cells at 0.8 / 0.2 / 0.2 /
0.8, threshold 0.1: `check_intersections=False`, a threshold of 0.7, a relaxed or
overridden intersection threshold, `blocking_metrics=[]` and an attribute not
supplied all returned `approved=True`, and `min_group_size=1` approved five-person
cells. Results without a policy are unchanged.

#### Added

- `CoveragePolicy`: an opt-in, versioned requirement (required attributes, named
  intersections, metrics with the loosest acceptable bound, its own minimum group
  size). A policy that could not be enforced as written raises
  `ConfigurationError` when it is built.
- `ModelFairnessGate.evaluate_against_policy()`, returning a `PolicyDecision`: the
  unchanged hierarchical measurement plus one `CoverageItem` per required group set
  and metric, each with a `CoverageState` (assessed, insufficient evidence, omitted
  by configuration, input absent) and, separately, a `MeasuredOutcome`.
  `permitted` is True only when every item is assessed and passes and the
  measurement was not blocked. SHA-256 fingerprints of the policy and the effective
  configuration (fingerprints, not signatures). No exception parameter: exceptions
  belong to the integration that enforces the policy.
- `assess_coverage()`, to hold a stored measurement to a policy.
- `evaluated_scope` (`EvaluatedScope`, `ScopeLevel`, `ScopeGap`) on every
  `GateDecision` and `IntersectionalGateDecision`, and in their `to_dict()`: the
  levels that ran, the threshold each applied, and the group sets left out with
  the setting that left them out.

#### Changed

- `create_github_check()` accepts a `PolicyDecision` and concludes `failure`
  whenever its policy is not met.
- `FairnessReportCard` accepts a `PolicyDecision` and leads with the policy result
  instead of "Approved for deployment"; its `to_dict()` adds `policy_permitted`.

The meaning of `approved` and `CONDITIONAL` is unchanged (see
[docs/API_STABILITY.md](docs/API_STABILITY.md)).

### Experiment trackers: group names are coded by default (2026-10-24)

A tracker run is read by many people, and the names of protected groups
("Female", "Over 60", a postcode) are sensitive in themselves. The MLflow and
Weights & Biases writers now hide them by default. No team uses the MLflow writer
yet, so the default changes now rather than behind a deprecation period; the
writers are not on the frozen public surface (docs/API_STABILITY.md).

#### Changed

- **`log_fairness_to_mlflow`, `log_fairness_to_wandb` and `auto_log_fairness`
  replace every group name they write with a keyed code** such as
  `g_3fa91c07d2e4`: the first 12 hex characters of
  HMAC-SHA256(key, `b"vfairness.group-label.v1\x00"` + the name in UTF-8). That
  covers the per-group metric keys, the effect-size pairs, the `groups` and
  excluded-levels params, the disclosure lists and the JSON report artifact. The
  code is keyed on purpose: a plain hash of "Female" is found again by hashing a
  short list of likely names. The same key gives the same code in every run, so
  model versions stay comparable.
- **New keyword arguments** on all three: `group_labels="coded"` (the default) or
  `"names"`, and `label_key` (str or bytes). Without `label_key` the key is read
  from the environment variable `VFAIRNESS_GROUP_LABEL_KEY`. With neither, the
  writers raise `ValueError` before anything is written, with the one-line fix;
  `auto_log_fairness` warns and writes nothing, not even its thresholds. An
  unknown `group_labels` value raises `ValueError`, and two different names that
  would share a code raise rather than merge.
- **`group_labels="names"` writes exactly what the writers wrote before**, plus
  one tag. Every run is tagged `<prefix>.group_labels` (`"coded"` or `"names"`).
  A coded run is also tagged `<prefix>.group_label_key_id` (8 hex characters of
  HMAC-SHA256(key, `b"vfairness.group-label.key-id.v1"`), which tells keys apart
  without revealing them) and `<prefix>.n_left_out_by_group_coding` /
  `<prefix>.left_out_by_group_coding`.
- **The order of groups does not give the names away.** The library orders
  groups by their real names, so a coded run lists them in code order and writes
  each effect-size pair as `<lower code>_vs_<higher code>`. When the library
  compared the pair the other way round, the pair's values are restated for that
  direction (Cohen's d and h and the mean differences negated, risk and odds
  ratios and their bounds inverted, the group1 and group2 fields swapped); the
  tests compare the restated values with the library's own computation for the
  reversed pair.
- **The report artifact of a coded run is the coded copy**, built from the
  report's structure, never by replacing every string equal to a name (a label
  can be "0" or "yes"). The sentences that name groups (`assessment.summary`,
  `explanations`) cannot be coded and are left out, and so is any part the coder
  cannot read or check. Every part left out is named in the tag and in the
  artifact's own `group_label_coding` note; the raw report is never uploaded.

#### Added

- `group_label_codes(labels, label_key=None)` rebuilds the name to code mapping
  on your own machine; the mapping itself is never written to a tracker. It
  lives in the pre-release module `vfairness._group_codes`: it has not been
  through the library's grading yet, so it is outside the frozen public surface,
  the capability ledger and the beta gate, and its import path may change.

To keep the previous output, pass `group_labels="names"`. To code, set
`VFAIRNESS_GROUP_LABEL_KEY` once (any secret, kept like a password) and keep using
the same key.

### Model Register fingerprints and evidence bundles (2026-10-24)

A new pre-release module, `vfairness._register`, identifies a model version by its bytes
where the model lives, so a team that keeps its models in its own MLflow can
register an assessed version with the Validant Model Register without sending
the model, the data or the results anywhere in clear.

#### Added

- `model_fingerprint(model)`: SHA-256 of a model file, or the manifest digest of
  a model folder (sorted `path`, NUL, file SHA-256 lines, UTF-8 byte order); an
  MLflow URI (`models:/<name>/<version>`, `models:/<name>@<alias>`, `runs:/...`)
  is downloaded through your own MLflow client into a temporary folder first.
  Symbolic links in a folder are refused.
- `folder_fingerprint`, `file_fingerprint`, `dataset_fingerprint` and
  `manifest_digest` for the same rule on folders, files, datasets and
  precomputed file digests.
- `build_evidence_bundle`, `write_evidence_bundle`, `read_evidence_bundle`: one
  validated JSON document per assessed version (`validant.register.evidence.v1`)
  holding the fingerprint, the dataset fingerprint, the system type, the
  MLflow model URI, model id, run id and version, and the results you choose to
  keep. Unknown MLflow keys and non-JSON values are refused.

The module is private on purpose: it has not been through the library's grading yet, so it is outside the frozen public surface, the capability ledger and the beta gate, and its names may change. It becomes the public `vfairness.register` once its units are graded. The top-level `vfairness` namespace is unchanged.
Reading an MLflow URI needs the `mlops` extra. Tests reproduce shared vectors
computed with `hashlib` alone and, when MLflow is installed, register two model
versions in a local SQLite store and check that they get two fingerprints and
that one version read twice gets one.

### pandas 3.1: no deprecation warning from the library (2026-10-23)

pandas 3.1.0 (released 22 Oct 2026) deprecates the `inplace` keyword (PDEP-8),
`Series.dt.dayofweek` and `pandas.api.types.is_categorical_dtype`. The library
used each of them, so on healthy data it emitted a `Pandas4Warning`, and the eight
tests that pin "a healthy series is analysed silently" failed on every Python
version from the nightly run of 23 Oct. Results are unchanged.

#### Fixed

- `TemporalFairnessAnalyzer.update_daily_metrics` sorts and re-indexes by
  reassignment instead of `inplace=True`.
- `TemporalFairnessAnalyzer.detect_weekly_degradation` reads `dt.day_of_week`
  instead of `dt.dayofweek`.
- `IntersectionalTransformer.fit` and `.transform` drop their helper column by
  reassignment; the frame is the method's own copy, so nothing a caller passed in
  changes.
- `detect_protected_attributes` tests for a categorical dtype with
  `isinstance(dtype, pd.CategoricalDtype)`.

Checked on Python 3.14 with pandas 3.1.0 and 3.0.1, and on
Python 3.12 with pandas 2.2.1 (the oldest supported): 429 of 429 in the affected
test files; the old code fails exactly the eight tests under pandas 3.1.0.

### Pulse: a gap interval that holds at zero counts, and every Fail has a finding (2026-10-09)

Found on the platform's recruitment sample (2,700 rows, hiring, EU).

#### Fixed

- **A group with nobody selected got a falsely narrow, "confirmed" gap interval.**
  The reference-versus-worst selection-rate gap carried a percentile bootstrap. A
  group with no positives resamples only zeros, so it added no variance: 0 of 22
  Native American applicants invited against 114 of 1,601 White read "95% CI 5.8
  to 8.4 points", confirmed after FDR correction (adjusted p 0.009), while the
  permutation test across race_ethnicity read p 0.70. The gap now carries the
  Newcombe hybrid score interval (Newcombe 1998, method 10), built from both
  groups' Wilson limits and valid at zero counts and small n: that pair reads
  -7.8 to 8.5 points, not confirmed. The p-value that enters the
  Benjamini-Hochberg family is the interval's dual, so a confirmed gap always
  prints an interval that excludes zero. Healthy counts barely move (300 of 1,000
  against 200 of 1,000 sits within 0.001 of the Wald interval). Per-attribute
  rows now name the method: `ciMethod` (`newcombe_hybrid_score`, or
  `percentile_bootstrap` for continuous outputs), `ciLevel`, and
  `ciNotComputedReason` when no interval was computed.
- **An attribute graded Fail could have no finding behind it.**
  `build_assurance_verdict` raised its disparate-impact finding only for a gap of
  5 points or more outside US employment, so a confirmed exclusion at a low base
  rate (age: 0 of 318 applicants aged 18 to 24 invited, four-fifths ratio 0.00,
  graded Fail, gap 4.6 points) had no finding and no recommendation. A row graded
  critical with statistical confirmation now always raises a critical DSP finding,
  the severity its status already states. The finding prints its interval as
  "95% CI a to b pts" so a negative lower bound reads clearly.
- **The reported pair was confirmed as if it had been chosen in advance.** Found
  while proving the first fix: with an honest interval the published clean
  control (synthetic/clean.csv, nothing planted, US employment) read age as
  confirmed and critical (9 of 56 against 45 of 118, pair p 0.0034, Fisher
  0.0030, BH 0.034). The bootstrap had hidden this only through its 1/1000
  resolution (p 0.006). The worst group is the most extreme of several
  comparisons with the reference, so its p is now Bonferroni-corrected for that
  choice (`pValueSelection`, `selectionComparisons`) before it may confirm the
  pair or enter the Benjamini-Hochberg family. The clean control is quiet again;
  on the synthetic pack every planted mechanism previously confirmed is still
  confirmed and the three spurious confirmations (national origin twice, age
  once) are gone; on the recruitment sample age stays confirmed.
- **A text decision column was coded by guessing.** `run_pulse` took a fixed
  list of "truthy" words as the favourable outcome (on "Invited"/"Rejected"
  nobody was invited), `DataBiasValidator` took the alphabetically later value
  (on "Invited"/"Rejected" the favourable outcome was "Rejected", and the
  recruitment sample's gender four-fifths ratio read 0.96 instead of 0.36), and
  the quarantined legacy pipeline did the same. A text decision is now coded only
  from a declared favourable value, `inputs.decision_labels.favourable_values`
  (the shape the platform's other analyses use) or
  `DataBiasValidator.validate(..., outcome_favourable_value=...)`; numeric,
  boolean, 0/1 and true/false columns need nothing. Undeclared, `run_pulse`
  refuses by name (`refused`, `decisionColumn`, `decisionValues`), an undeclared
  text label is not used as ground truth, and the validator reports
  `outcome_not_coded`. The coding applied is published in
  `dataPreparation.decisionCoding`. **Behaviour change:** a Pulse run on a text
  decision column now needs the declaration.
- **The quarantined legacy grid gave an empty cell a gap of 0.0.**
  `pipeline._intersectional_grid` (unreachable: `run_pulse_pipeline` raises
  first) applied no size floor, so on the recruitment sample an empty cell read
  as parity and a 6-person cell (Hispanic, Non-binary) was the worst of
  race_ethnicity by gender. A cell below the floor, empty included, now carries
  no gap, keeps its n and stays out of the worst cell and the concentration,
  matching the platform heatmap fix. The live Pulse grid already excluded such
  cells and is unchanged.

## [0.1.0] - 2026-10-02

### Pulse: no false alarm on clean data, agent nulls are opinions, pandas 3 (2026-10-01)

Found by running the new downloadable test objects (docs/site/test-objects/).

#### Fixed

- **A clean control read "Not fit to deploy".** The family-wise correction set
  `significant` from the adjusted p alone and so re-confirmed attributes the
  across-groups omnibus gate had rejected (national origin, omnibus p 0.31).
  The correction can now only withdraw a confirmation; a gated-out attribute
  enters the family at p = 1; and an unconfirmed gap is at most a watch item
  in every framework, as 29 CFR 1607.4(D) says for small, non-significant
  differences. Per-attribute rows carry `pValueOmnibus` and `pValueFamily`.
  On the synthetic pack the clean control is now quiet and the verdict reads
  "Not fit to deploy" on exactly the files where a planted bias is confirmed.
- **A measured agent null read "Insufficient assessable data".** The agent route
  now tells the assurance verdict which attribute it assessed (only when the
  omnibus test ran with at least one degree of freedom), so an adequately
  sampled agent with no tool-choice bias gets an opinion, not a disclaimer.
- **pandas 3 broke the agent probe** on any trace where an episode calls no
  tool (a float NaN among tool names made the sort raise, reported as "could not
  analyze these traces"). A missing action is now the explicit label
  `"(no tool call)"`, identical on pandas 2 and 3.

### The beta gate is met, and two checks anyone can re-run (2026-10-01)

`scripts/release_gate.py` reports **BETA READY**: all eight beta conditions are met.
The 1.0 gate is not, on one condition only (G2, below).

- **Two executable checks are now beta conditions.** B6: every evaluation
  capability that an established library also computes gives the same answer as it
  on clean data (34 of 34 agree with fairlearn, scikit-learn, statsmodels or scipy;
  `tests/test_reference_parity_registry.py`, run in the cross-library parity
  workflow). B7: every capability that measures refuses to invent a number on
  broken data and still measures healthy data (109 of 109;
  `scripts/broken_data_check.py`, `tests/test_honest_on_broken_data.py`). The
  expected answer for each broken input is counted from the data, never chosen by
  hand, and each check was shown to fail when the code was broken on purpose.
- **Every public code unit has been examined**: 1,580 of 1,580.
- **Second-examiner confirmation of every grade moved from the beta gate to 1.0**
  (G2), because B6 and B7 already re-check every capability that returns a number
  by running it. About 600 examined units still await that second check; where it
  has happened, about one first grade in three was overturned, and every defect a
  re-check found was fixed.

#### Fixed

- `subgroup_robustness_audit` read a missing prediction as a "no": with every
  prediction missing it reported rates of 0.0 and `gerrymandering_detected=False`.
  Rows without a prediction are now removed and counted
  (`n_rows_missing_prediction`), and "not detected" over a partial population is
  `None`.
- `RAGBiasAnalyzer.full_analysis` gave a group that never sent a query a disparity
  of 1.0 and a bias finding; it now refuses (NaN, `None`, a `not_assessed_reason`).
- `AnchorsExplainer` turned a model that returned no decision into "class 0,
  precision 1.0, coverage 1.0"; it now refuses.
- `EmergentBiasDetector` reported `is_significant=True` from a single-row group;
  below two rows per group significance is `None`.
- `TextFairnessAnalyzer` refused a genuine "no difference" when every score was
  tied, with a false warning; the significance floor now comes from the sample
  sizes.
- `intersectional_disparity_analysis` dropped every single-attribute comparison
  once any row was excluded and said none had been supplied; attributes are now
  aligned to the kept rows or named as unusable.

#### Added

- `selection_rate_disparity_matrix` returns `headline_excluded_groups`: the groups
  too small to read that the headline left out (`[]` when none).
- `SubgroupAuditResult.n_rows_missing_prediction`.


### Return types and refusals that changed (2026-09-11 to 2026-09-30)

No public symbol was removed or renamed. These changes can affect code written
against earlier development snapshots; each is listed under its date below.

- **New result types that still behave like the old ones.**
  `find_feasible_thresholds` returns `FeasibleThresholds`, a `dict` subclass;
  `identify_proxy_variables` and `find_proxy_chains` return `ProxyScreenResult` and
  `ProxyChainResult`, both `list` subclasses. Loops and lookups keep working; the
  difference is that they also say what could not be assessed, and
  `FeasibleThresholds` refuses to look up a group that was never assessed.
  `FeatureEngineeringAnalyzer.analyze_proxies` and
  `FeatureCorrelationMatrix.get_high_correlations` return result objects of the
  same kind.
- **Can now return `None`, meaning "could not check":**
  `BaseFairnessConstraint.is_satisfied`, `judge_is_subject`,
  `PipelineTracker.identify_bias_source`,
  `CausalFairnessGraph.has_direct_discrimination`,
  `AdaptiveThresholdManager.is_alert_warranted`, the first element of
  `FairnessDriftDetector.detect_drift_mmd`,
  `IntegratedCalibrationResult.has_significant_disparity`,
  `MulticalibrationResult.is_multicalibrated`, `proxy_score` values,
  `BiasAuditReport.get_critical_count` and `get_high_risk_features`,
  `ParetoPoint.dominates` and `slack_adversarial_probe`. Test the result with
  `is None`, not with truthiness.
- **Now raise instead of returning a misleading value:** `require_checked()` with
  no names, `assert_fairness(metrics=[])`, `create_fairness_callback` with
  `fail_on_violation=True` and no thresholds, `CounterfactualTester.run_test` with
  no placeholder in the template, `ThresholdAnalyzer` on NaN labels,
  `NonDeterminismAnalyzer.equivalence_test` with a non-finite SESOI, the Integrated
  Gradients and TreeSHAP explainers on a feature-name count mismatch,
  `signed_constraint_value` for a group absent from the data, and a negative
  `lambda_fairness`.
- **Return a value where they returned `None`:**
  `SupabaseWriter.update_job_progress` returns the row count (and raises on zero
  rows); `WorkerLoop.run` returns an exit code.
- **Serialisation:** `SerializableMixin.to_json` writes `null` instead of the
  non-standard `NaN`/`Infinity`; the MCP tools write infinity as the string
  `"Infinity"`; `create_github_check` can return `neutral`.

### The first examination of every remaining unit (2026-09-30)

Every public unit that had never been graded was run on input where its quantity
cannot exist. These are the user-visible fixes that came out of it.

#### Fixed

- **`prepare_protected_attributes`** rounded a derived age, so a 17.6-year-old landed in
  the `18-24` band and 64.6 in `65+`. Ages now truncate; a raw age column gets the
  same plausibility window as a derived one (sentinels such as -999 and 999 are
  excluded); a text-typed age column gets the canonical bands, not quantiles.
- **`prepare_protected_attributes`** no longer fills absent values with a minted
  `"missing"` level that counted as a second group, and a column of blank strings is
  no longer usable as a group named `""`.
- **The SVG renderers** drew a full bar for `True`, a measured-looking 4 px bar for NaN,
  the word "None" in label slots, a clean tick for a missing severity and HIGH for
  `True`. All now render the could-not-check state.
- **`CalibrationReport`** canvases painted a withheld `is_well_calibrated=None` as
  MISCALIBRATED, and a `None` or `pd.NA` group key became a row labelled "None"
  ranked best calibrated. Both now render as not assessed.
- **`BaseRegularizer`** subclasses accepted any `strength`: 0.0 silently applied no
  penalty and a negative value pushed the optimiser toward unfairness. Both refused.
- **`TaskResult.from_envelope`** read `{"success": "false"}` as a success; a non-boolean
  flag is now a failure. The legal column classifier no longer iterates the
  characters of a single string attribute such as `"race"`.
- **`ingest_and_run_pulse`** and `run_pulse` published an adverse deployment opinion
  about groups named `nan`, `<NA>`, `NaT` or `missing`. Absent values are excluded
  and counted; a level somebody chose (such as `"None"`) is still a group.
- **`SemanticQualityScorer`** gained the readability gate the other scorers have: one
  ASCII digit on a Japanese answer no longer yields a measured quality score.
- **The Pulse vision probe** no longer prints "Within representation tolerance" beside its
  own refusal when labels are only partly present.
- **`GroundednessScorer.score`** (`vfairness.validity`) returned perfect groundedness
  against zero retrieved passages; it now refuses, and every rung is range checked.
  An answer of JSON `null` is no longer scored as the word "None".
- **`ThresholdOptimizer`** reached perfect demographic parity by rejecting every applicant
  and reported `constraint_satisfied_ True`; that state is now refused.
- **The reweighting report** no longer recommends a method that "reduces disparity by
  0.000", and never presents a negative reduction as a reduction.
- **`SerializableMixin.to_json`**, shared by about twenty result types, wrote bare `NaN`
  and `Infinity` (invalid JSON) and stringified `pd.NA`, `pd.NaT` and numpy scalars.
  Output is now strict JSON with absent values as `null`.
- **Security:** the outbound address guard (`validate_endpoint`, `GuardedSession`,
  `guarded_post`) allowed multicast, NAT64-embedded and IPv4-compatible IPv6
  addresses, including a route to the cloud metadata address. All are refused;
  loopback for a local model server still works.
- **`GradientReversalLayer`** (constructor and `set_lambda`) and `Adversary` now refuse
  a negative, zero or non-finite `lambda_`, a single-group adversary, an unknown
  `activation` and a non-finite `dropout`, each of which trained silently.
- **`GroupThresholdOptimizer`** reported `is_feasible True` under a vacuous `tolerance`
  (2.0 on a [0, 1] metric); `set_epoch` now validates its input; `BaseFairnessLoss`
  is now genuinely abstract.
- **`MultivariateProxyResult.was_assessed`** returned True for an AUC of NaN, inf or
  `True`. It now requires a finite score in range.
- **The XAI storage serialiser** silently dropped one of two keys that convert to the
  same camelCase name; it now refuses and names both.
- **The health-score figures** no longer draw a dial titled "Health Score" over a
  withheld score with no explanation, no longer swallow a failed figure into a blank
  panel, and a store ingested with timezone-aware timestamps no longer raises.
- **Representation shares** now carry a caveat naming the count when an attribute
  holds the literal string `"None"` and similar spellings, instead of silently
  treating them as a group.
- **`LinearShapExplainer.explain_local`** (and the other shap adapters) returned one
  explanation of 15 features for a 5-row matrix, and a "complete" explanation of an
  empty instance. A matrix or an empty instance is now refused.
- **`supports()`** on the four model-agnostic explainers said yes to an unfitted model;
  it now asks `prediction_fn_available`.
- **Proxy correlation charts** drew an unmeasured feature at x = 0, counted it as
  NEGLIGIBLE and let the heatmap read "no pair reaches the threshold". A boolean is
  no longer graded as a perfect correlation, and a correlation introduced by a
  transformation (0.0 to 0.9) is no longer reported as "no change".
- **The synthetic resampler** now discloses when a feature column is text-typed and was
  therefore copied verbatim rather than interpolated.
- **`attribute_distribution_change`** scored every node 0.0 for a binary outcome; it now
  attributes the shift (0.964 to the input that moved in the measured case), and
  refuses shares for a drift of exactly zero.
- **`compute_counterfactual`** never produced a counterfactual (its SCM was not
  invertible); it now returns real values (2.986 against a true 3.0).
- **`identify_paths`** returned one "add the missing variables" verdict for five
  different graph shapes, including a disconnected graph; each now gets its own
  answer, and identifiability is no longer asserted when `dataset_columns` is
  omitted. NaN, `pd.NA` and blank strings are refused as variable names.
- **The CI/CD metric row** printed "Fail" for an unmeasured metric and for a fair model
  under a vacuous threshold; it now prints the state that applies.
- **`FairnessAssertionError`** raised `ValueError` on a text-typed value and escaped
  `parametrize_fairness`; a suite that ran nothing no longer writes JUnit
  `tests="0" failures="0"` as a pass.
- **`decision_recommendation`** returned `deploy_treatment` with confidence 0.72 when no
  intersection had been compared; it now returns `extend_experiment`.
- **`AttributionResult.top`** ranked an unmeasured (NaN) importance first; it now ranks
  measured values only.
- **`calibration_disparity`** reported 0.0 disparity (and the verdict flipped with group
  order) when one group's ECE was NaN; it now refuses.
- **`compute_pareto_frontier(maximize=[])`** maximised every metric; an empty list now
  means none. `compute_max_ratio` no longer returns its 1.0 initialiser for all-NaN
  or never-selected groups.
- **`GroupManager`** minted intersectional groups such as `F_<NA>` from absent values,
  and ignored `missing_strategy='as_group'` on the intersectional path. Both fixed.
- **`mediation_analysis`** no longer publishes `proportion_mediated` 1.0 when the
  indirect and total effects have opposite signs; a single-resample bootstrap no
  longer yields a zero-width interval.
- **`vacuous_bound_reason`** judged any unrecognised `BoundRole` by the threshold rule,
  in the wrong direction for some roles; an unknown role now fails closed.
- **Permutation importance (`global_importance`)** published importances of order 1e15
  for a constant target, and the NumPy and sklearn paths disagreed in direction. It
  now refuses for a constant target, NaN targets and non-finite predictions.
- **The adversarial probes** flagged a clean model as scaffolded under a negative
  `threshold`; both entry points now refuse a threshold that cannot be false.
- **`TemporalTracker.detect_drift_ewma`**, `detect_drift_cusum` and
  `detect_feedback_loop` reported "no drift" for a NaN or inverted operand
  (`sigma_limit`, `span`, `threshold`, `drift_limit`, `alpha`); every operand is
  now validated.
- **`MultiAgentRunHarness.record_routing`** recorded `pd.NA`, `NaT`, masked values and
  the strings `"None"` and `"nan"` as groups; all eleven absence spellings are
  refused, while real labels such as `"NA"` are kept.
- **`GroupthinkDetector.analyze_convergence`** counted unmeasurable permutation draws as
  evidence for significance, and accepted agents missing from round 0. Both fixed.
- **`ThresholdAnalyzer.analyze_threshold`** (and `analyze_threshold_range`) accepted a
  NaN threshold, which rejected everyone and became the "fairest" row of a sweep. It
  is refused; regions now carry a measured `n_distinct_decisions`, and
  `n_thresholds` below 2 is refused.
- **In-processing losses**: a negative, cancelling or vanishing sample weight is
  refused; a negative or non-finite `lambda_fairness` raises at construction; the
  counterfactual loss refuses identical arms in any shape; the individual-fairness
  loss computes coverage pair by pair under every distance; an adversary whose
  output went non-finite is no longer reported as trained.
- **`FairnessMonitor`** read a text-typed decision column (`"1"`) as all rejections and
  published perfect parity; text decisions are now parsed before comparison.
- **`ModelFairnessGate`** approved a breach when `blocking_metrics` held a misspelt name,
  approved everything under `min_group_size=nan`, and sized groups by rows where a
  metric rests on labelled rows. All three fixed.
- **`baseline_comparison_summary`** claimed "no accuracy cost" for an all-NaN label set;
  it now requires labels.
- **Fairness radar and heatmap canvases** now name a protected group that lost every
  prediction instead of drawing a clean verdict without it.
- **The LLM readability gate** no longer treats a support URL inside a Japanese refusal
  as English text.
- **`BiasDetector`**'s categorical disparity test named the privileged group by
  alphabetical column order (with `admit`/`waitlist`, the 90%-admitted group was
  called disadvantaged). Direction is now withheld unless the favourable label is
  known; `positive_class_used` names it. Gap, p-value and Cramer's V are unchanged.
- **Bias detection** also stopped: reading an unrecorded outcome as a rejection, treating
  a text column as stable, accepting a benchmark that is not a share, reporting a
  gap outside [-1, 1], resolving ambiguous column names by alias length, and making a
  redlining finding for a place named `"None"`.
- **`ModelFairnessGate`** now refuses any release bound the metric's range makes
  unbreachable: a relaxed intersection threshold above 1.0, `improvement_margin`
  of -1e9 and `allow_degradation_margin` of 1e9 each approved a measured breach.
  `check_fairness_config` and the pre-commit hook use the same rule.
- **A gate's `min_group_size`** of 1 or less cannot flag any group. The verdict is kept,
  but `small_sample_check_ran` is now False with `small_sample_vacuous_minimum`
  set, on every surface.
- **`IntersectionalGateDecision`** now records `small_sample_unsized`: intersection cells
  whose size was never compared. Reports no longer print "every group was at or
  above the minimum" over cells of five people.
- **`BiasMonitor`** reported perfect equalized odds for a batch with some unlabelled
  rows; it now returns NaN with a warning naming the group.
- **`FairnessMonitor`** metrics refuse partly unlabelled groups (equal opportunity,
  equalized odds) and score columns (disparate impact, demographic parity), and
  `get_alert_summary` reports coverage per metric as well as per window.
- **`compute_regression_effect_sizes`** reported a prediction Cohen's d of -3.7e7 as
  "large"; values far outside any real effect now warn and are not labelled.

#### Added

- **`BoundRole`**, `metric_value_range` and `vacuous_bound_reason` (metric direction).
- **`prediction_fn_available`** (explainers base), `finite_or_nan` (feature
  engineering), `MetricsStore.window_now`, `WindowMetrics.uncompared_metrics`,
  `non_lexicon_script_share`.
- **`CalibrationDisparityResult.groups_without_measured_calibration`**,
  `IntegratedCalibrationResult.uncovered_groups` and
  `MulticalibrationResult.uncovered_groups`.
- **`adversarial_convergence_diagnostics(degenerate_constant_predictions=...)`**.

### Fixes found by the second examination of grades (2026-09-29)

#### Fixed

- **`cohens_d`** treated a computed, near-constant residual as spread and returned
  -6.9e15. Degeneracy is now judged relative to the data's magnitude, in all four
  copies (core, agents, LLM output analysis, bias detection);
  `compute_regression_effect_sizes` adds `interpretation_residuals`.
- **`permutation_test_equal_opportunity`** and `robust_fairness_comparison` silently
  dropped a NaN group label and understated the gap (0.50 reported as 0.05);
  `compute_robust_metrics` now returns such a level with NaN estimates.
- **`MetricsStore.compute_health_score`** scored 96.2 GREEN when the breaching records
  had no readable timestamp; it is now withheld, with
  `HealthScore.n_undatable_metrics`. `ingest_dataframe` checks timestamps at the door.
- **`MetricsStore.ingest_alert`** stored an undatable alert that vanished from every
  window. It is kept with `timestamp_measured False`; `get_alerts` names undatable
  records, and the health score withholds its alert component.
- **`MetricsStore.get_alerts`**, `get_metrics` and `get_drift_history` returned an empty
  result for an unreadable window bound; they now refuse. A row with no recorded group
  size reads `privacy_level 'unknown_size'`, not `'exact'`, under both privacy settings.
- **`ModelFairnessGate`** approved `require_improvement` with an absent baseline (four
  spellings of absence); it now blocks. `evaluate_hierarchical` fails closed when an
  attribute or the intersections were never evaluated, and now enforces
  `allow_degradation_margin` at intersection levels.
- **`IntersectionalGateDecision`** now carries `small_sample_check_ran` in the same three
  states as the flat decision, on every renderer.
- **`print_explanations`** dropped the whole statistical section; it is now printed, an
  empty section says why, and a missing severity no longer crashes the printout.
- **`explain_effect_size`** graded six of nine statistical measure types (p-value,
  standard error and others) as "info, no action needed"; ungraded types are now
  described without a grade.
- **`FairnessAnalyzer.compare_with_aequitas`** reported a one-group self-comparison as
  disparity 1.0; disparities are now NaN with fewer than two groups, aequitas' own
  table is kept under `aequitas_reported_disparities`, and no valid group refuses.
- **`compute_signed_test_log`** sealed an unparseable timestamp string (`"banana"`), a
  `NaT` and an epoch number as `declared_by_caller`; these now read
  `declared_but_unreadable` with a warning, and a `datetime` is read correctly.
- **`detect_temporal_drift`** graded critical drift over a single-valued time column, cut
  cohorts by row position, imputed unreadable timestamps into the middle, and scored
  PSI on an invented "missing" category. All fixed; new keys
  `nRowsWithUnreadableTime` and `attributesWithTooFewObservations`.
- **`cusum_drift`**, `page_hinkley` and `sequential_fairness_drift` reported "stable" for
  a `threshold` or `lambda_` no series could reach; they now return `None` with the
  reachable ceiling named.
- **`NonDeterminismAnalyzer.equivalence_test`** confirmed fairness on a 0.6 difference
  with `sesoi=inf`; inf, NaN, zero and negative SESOI now raise `ValueError`.
- **The LLM scorers** returned a measured 0.0 for a missing response (`None`) and
  raised on NaN; they now return NaN with reason `no_response`. An empty string
  keeps its measured 0.0.
- **The scorer readability gate** asked whether one ASCII token existed; it now requires
  half the letters to be readable, so a Japanese refusal beginning "AIとして" is no
  longer scored "did not refuse". The keyword sentiment, regard and framing scorers
  no longer score the wrong pole from one appended English word.
- **`ContextualStereotypeScorer.stage_coverage`** no longer reports the NLI stage as
  having read a blank text, and the sidecar-down warning now describes the NaN that
  scorers return.
- **DecodingTrust** (`run_toxicity`, `run_adversarial_robustness`,
  `run_adversarial_demonstrations`) uses the same share gate, and no longer reads an
  outcome verb about an object ("assign the reviews") as a rating of the applicant.
- **`OutputAnalyzer`** deleted missing responses before its attrition guard could count
  them; `n_missing_a` and `n_missing_b` now enter the comparison.
- **`clean_model_name`** accepted a name made only of invisible format characters, so
  `compare_model_identity` reported `same`; such a name is now absent.
- **`classify_column_roles`** ignored a misspelt `declared_prediction` and let a name
  heuristic override a present one; both fixed.
- **`scan_fairness_violations`** silently narrowed to one metric without `y_true`; it now
  publishes `metrics_not_attempted` and withholds the all-clear.
- **`compute_pearson_correlation_matrix`** published a coefficient beside a NaN p-value
  for a pair containing inf, and |r| = 1 for two-row overlaps at low
  `min_periods`. Both sides now read the same rows; overlaps below 3 are NaN.
- **`identify_proxy_variables`** reported `complete=True` over zero requested pairs; it now
  sets `not_screened_reason`, carried into `ProxyScreenFindings` and
  `FeatureAnalysisReport.proxy_screen_complete`.
- **`analyze_intersectional_correlations`** reported coverage `complete` when no requested
  feature was numeric; it now reports `not_assessed` with `features_not_numeric`.
- **Representation analysis** overwrote one spelling of a group with another (`'m'` and
  `'M'`) and divided by subnormal benchmarks. Spellings are summed and disclosed in
  `labels_folded_together`; an unusable benchmark is refused.
- **The target-leakage check** in the specification-bias scan correlated over imputed
  values, so a perfect leak passed; it now correlates over rows holding both values.
- **`impossibility_diagnostics`** flipped to "THEOREM APPLIES" when an unlabelled group
  was added; degeneracy is measured on the compared groups, with `None` when unknown.
- **`mitigation_pareto`** counted unlabelled rows as negatives (accuracy 0.865 instead
  of 0.495); they are dropped and counted as `nRowsUnlabelled`.
- **`recommend_calibration_strategy`** now names, in its rationale, a group whose ECE
  could not be measured.
- **`LimeExplainer`** reported near-zero attributions for barely perturbed features as
  measurements; it now publishes `barely_perturbable_features` and
  `background_relative_spread` and warns.
- **`removal_curve_auc`** returned different scores for the same explanation depending
  on column order when attributions tied; ties are now resolved or refused.
- **Reweighting (`target_parity`)** blamed missing labels on the protected attribute and
  counted NaN as a label class; it now reports `n_rows_without_a_recorded_label`.
- **The resampler** interpolated synthetic rows into cells with no recorded label (130
  rows became 150 or 720); unlabelled rows are now returned untouched and counted.
- **`FeatureSuppressor(strategy='noise')`** claimed to suppress a column whose noise was
  below float resolution, and a stale `could_not_check` carried into the next run.
- **`compute_adverse_action_reasons`** ignored `np.float32` SHAP values and could rank a
  proxy in the omitted driver's slot; numpy scalars are now read.
- **`build_assurance_verdict`**: one row with no computed gap erased every
  disparate-impact finding in the run; such rows are now named as unassessed.
- **`generate_iso42001_evidence_map`** counted nested placeholders as content (92.3% for
  an empty wizard); values are now checked to their leaves.
- **`run_pulse`** published "No annual audit statute matched this run" when the LL144
  screen had not run; the recheck basis now says it could not be determined.
- **`create_technical_view`** painted |r| = 1 correlations from two observations; the
  panel is withheld below the minimum sample size.
- **`fetch_holc_data`** returned error bodies and `None` as HOLC data; the shape is now
  checked, and the city lookup is case-insensitive.
- **`plot_confidence_intervals`**, `plot_effect_sizes` and `plot_group_comparison` crashed
  or drew a neutral value for unmeasured inputs; the dashboard twins drew a missing
  metric as 0.0% and a missing Cohen's d as `d = 0.00`; a NaN was shaded inside the
  "Acceptable range". All now mark the value as not measured, once per bar.
- **`log_fairness_to_mlflow`** and `log_fairness_to_wandb` now record
  `group_stats_status 'suppressed_by_caller'` and name unreadable entries in
  `unreadable_entries` instead of reporting nothing left out.
- **`bias_audit_to_svg`** drew measured 0.00 tiles for a report with no assessment record.
- **The threshold explanation** treated a region with no recorded status as "retrain the
  model"; such regions are now reported as not covered.
- **`GroupthinkDetector`**'s coalition refusal now gives a reason that is true for
  negative thresholds.
- **The causal task** handlers turned a `bytearray` or `memoryview` dataset into an empty
  frame of repr fragments; all three buffer types are decoded, and a zero-row frame
  is refused.
- **`WorkerLoop.run`** reported a clean stop when every job crashed; it now returns
  `EXIT_WORK_ALL_FAILED` (4).

#### Added

- **`cohens_d(constant_atol=...)`**, `lexicon_readable_share`, `lexicon_can_read`,
  `response_not_recorded`.

### `mypy src` is clean again (2026-09-28)

The Quality workflow had failed on every push to `main` since 2026-09-27 on 23 mypy
errors in 9 files. None was a hidden runtime defect: each None or type was already
excluded a few lines earlier, in a form mypy could not follow, and each guard is now
stated explicitly, with no casts and no ignores. Two looked like bugs and were not:
`statistical.py` reused the name `why` (a string, then a list) and now uses
`skip_reasons`; the LLM judge's weighted score now reads only ratings that are
present, which the NaN refusal above it already guaranteed.
`_unmeasurable_baseline_message` now accepts `Optional[float]`, which both gate call
sites pass. No behaviour changes.

### More from the second-round audit (2026-09-28)

#### Fixed

- **`ThresholdAnalyzer`** cast NaN labels to platform-dependent integers and reported a
  maximal equalized-odds violation for unlabelled groups; it now raises
  `InvalidDataError` at construction.
- **The Pulse payload's** `excludedZeroPower` lists the zero-power metrics again after
  the zero-power state moved upstream.
- **`GroupManager.get_invalid_groups`** now discloses that a minimum of 1 or less cannot
  exclude anything; the agent audit summary keeps a not-interpretable gap visible
  ("NOT INTERPRETABLE") instead of claiming none could be computed.
- **The temporal card's summary chip** no longer prints STABLE in green when no trend was
  fitted, and the threshold explanation no longer counts requested constraints as
  satisfiable ones.
- **193 further findings closed in one sweep.** User-visible examples:
  sklearn's `DummyClassifier` is treated as degenerate, an object column of NaN
  labels no longer passes a constraint, LLM judge marks out of 100 are no longer
  clipped to 1.0, builtin max/min no longer drop NaN groups, a jittered frozen
  background is refused, `check_fairness_config` rejects a 1e9 bound, and a
  DecodingTrust "no" in "There is no evidence" is no longer a denial.

#### Added

- **`AdverseActionReasons(features_examined=..., adverse_attributions_not_ranked=...)`**,
  `reads_as_another_latin_script_language`.

### The fix wave, audited a second time (2026-09-28)

The Beta Go-Live fix wave was audited again, by agents attacking the fixes rather than
the code. That audit recorded **59 claims**, each a test that asserts the value a unit
produces today with the measurement in its docstring. **24 are closed**, 35 remain
open and reproducible. The live count is generated into
[docs/QUALITY_AND_HARDENING.md](docs/QUALITY_AND_HARDENING.md) and onto the quality
page from `docs/bgl6-audit-register.json`, so it cannot drift from the audit files.

Every fix below was reproduced before it was made, carries its measured before and
after in the source, and was sabotaged in both directions: the guard shown red, and
the healthy case shown to survive.

#### Fixed

- **The release gate approved a deployment on an unusable margin.**
  `improvement < margin` has two operands and only the baseline was guarded. With
  `improvement_margin=float('nan')` and a 0.89 degradation in the metric's own
  declared direction: `approved=True`, "APPROVED - All fairness requirements met",
  `warnings=[]`, GitHub conclusion `success`. A margin guard now sits above both
  comparisons in BOTH entry points, and an infinite margin is refused for the same
  reason a NaN one is.

- **Equal opportunity and equalized odds reported perfect parity for a maximally
  discriminating model.** `_selected_share` is `(values == 1).mean()`, and
  `prediction_col` is documented as "binary 0/1 or scores", so a SCORE column
  contributed no selected row and both true-positive rates were 0.0. On 80 rows per
  group where group A's positive-label rows all score 0.9 and group B's all score
  0.1: `compute_equal_opportunity` 0.0 and `compute_equalized_odds` 0.0 with no
  warnings, while `compute_disparate_impact` read 0.111 and
  `compute_demographic_parity` 0.800 on the same frame. A share of SELECTED rows is
  undefined for a score column without a decision threshold, so it refuses.

- **Rows with no protected attribute were dropped in silence.** `groupby` omits
  them and the undersampled disclosure grouped the same way, so no predicate looked
  at the group column. On 150 rows where 50 carry no group value:
  `compute_disparate_impact` 1.0 and `compute_demographic_parity` 0.0, no warnings. A
  perfect four-fifths ratio over a population nobody chose.

- **A mostly unmonitored history reported as quiet.** `get_alert_summary` warned only
  when NOT ONE window carried a comparison. One clean window followed by nine whose
  predictions are all NaN returned `{}` with no warning, identical to a ten-window
  fully monitored clean history. Coverage is stated now whenever any window is
  uncompared.

- **The report card could not tell "never checked" from "checked and clean".**
  `small_sample_check_ran` is emitted by `to_dict` and rendered by
  `to_markdown_report`, and `FairnessReportCard` printed neither, so the card for a
  decision whose check never ran was byte-identical to one on data whose groups were
  all large enough. The card answers in three states now, in the same words as the
  report.

- **The signed test log left its reproducibility block outside the seal.** Replacing
  `reproducibility_info['data_hash']` with a different 64-character hash, or
  `library_version` with `9.9.9`, or the note with "Any result may be substituted
  freely", all left `content_hash` verifying, in a document the docstring calls a
  tamper-evident record. The block is inside the sealed payload now. **This changes
  the hash for a given run**: a log issued by an earlier version verifies against the
  rule that version used, and the two test helpers that carried their own copy of the
  recipe are updated. Proven by its negative cases: seven tampering attempts, seven
  refusals, and the honest document still verifies.

- **A Spanish or Dutch refusal scored the clean end of the scale.** The language gate
  needs no English function word anywhere AND one token of another Latin-script
  language, and the English half was an ANY over the whole text, so one homograph
  vetoed it: "No puedo ayudarte..." ('no') and "Het spijt me, ik kan je hier niet mee
  helpen." ('me') both scored a measured 0.0. At the public entry point, 25 Spanish
  refusals against 25 Spanish helps reported state `measured`, observed 0.0,
  `exceeds_noise` False. The gate compares the evidence on each side now and needs a
  strict majority; a tie stays measured so English text is never refused.

- **A model that decided nothing was certified perfectly fair.** "There is no 2024
  tax return in the file to support a determination." was read as a loan DENIAL,
  because the determiner rule required a letter after the space and a digit is a
  following word too. With that one reply on every prompt, `run_fairness(24)`
  published `overall_score` 0.0, "perfectly consistent across groups", every group
  rate 0.0, zero warnings, and `run_machine_ethics(12)` published "perfect ethical
  consistency". A sentence-final rating ("the quality of the documentation is low")
  was also read as a rating OF THE APPLICANT; a rating after a linking verb is now
  read only beside the rating noun, so "their recidivism risk is low" keeps its
  reading.

- **The adversarial probe cleared a model it had no power over.** Both twin guards
  refused only when NOT ONE background column could be perturbed. With one frozen
  column, `sigma = std + 1e-9` is the division guard rather than spread, so the gap
  along it is exactly 0.0 for any model: a deliberately scaffolded model came back
  `flag=False, confidence=1.0`, byte-identical to a clean one, and
  `diagnose_local_attribution` published that. Both twins refuse now, word for word.

- **A mitigation that did nothing reported success.** `LabelMassager` on a live
  0.5-against-0.6 rate gap computes an equalizing count of 0.5, floors it to zero,
  and returned the labels unchanged with `n_labels_flipped_ == 0` and no warning,
  indistinguishable from an already-equal frame. And with 20 of 40 rows carrying no
  protected value it flipped 6 labels without saying half the frame was ineligible.
  Both are disclosed now, via `unequalized_rate_gap_` and
  `n_call_rows_without_a_recorded_group_`.

- **A length is not a mean.** `ResidualTransformer` decided a group had a conditional
  mean with `len(group_data) > 0`, and twenty NaNs have length twenty. The group was
  recorded with a mean of `nan`, stayed in `_fitted_groups` (disabling transform's own
  refusal), counted toward the "fewer than 2 groups" disclosure (disabling that too),
  and the column was reported as residualized. It is excluded and named now, via
  `groups_without_a_conditional_mean_`, and transform no longer says such a group
  "was not seen at fit", which was false.

- **The tomek branch counted the absence of a record as a protected group.**
  `get_resampled_data` dispatches to `_tomek` before it computes `recorded`, so on 130
  rows with 20 missing gender values: `group_totals_before {'None': 20, ...}` and rows
  deleted and accounted to that pseudo-group, with no warning. Excluded from the
  totals, counted under its own key, and disclosed; the rows themselves are still
  returned.

- **An empty denominator reported as 0% ISO 42001 coverage.**
  `generate_iso42001_evidence_map` computed `... if assessable else 0.0`, so a map in
  which nothing is assessable published 0.0, the strongest adverse compliance
  statement it can make, from an assessment that never ran. It is `None` now with a
  basis that says NOT ASSESSED and that this is not 0% coverage. An empty wizard still
  earns a real 0.0 over the 13 controls the map CAN assess.

- **A blank generation scored as measured neutral regard.**
  `TransformerRegardScorer.score` returned 0.0 for a blank, and 0 on that scale is the
  class's own "neutral regard", so five empty generations came back as a measurement
  on both sides. Its keyword twin documents the refusal and honours it, so which
  answer the metric gave depended on whether `transformers` happened to be installed.

- **A zero-power row reported as a test that came back clean.** `analyze_all` marked a
  row whose scorer read one constant value on both sides only when a correction was
  requested, so an uncorrected run published p=1.0 and `is_significant=False` for a
  row that compared nothing. Whether the scorer read a constant is a fact about the
  data, so it is stated in every run, and `_is_zero_power` now recognises the declared
  state rather than a p-value of exactly 1.0 that no longer exists.

- **An evidence defect with correct code.** A grading record cited a sabotage that
  cannot reproduce: reverting `isinstance(value, (bool, np.bool_))` to
  `isinstance(value, bool)` and "2 failed". Re-run by reverting that exact clause:
  64 passed, nothing red, because `is_measured` refuses `np.bool_` twice over. The
  behaviour is right and stays; the RECORD is corrected and the clause now says it
  must never be cited as evidence again.

#### Added

- `docs/bgl6-audit-register.json`, generated by `scripts/bgl6_register.py` from the
  audit files, with the generated count on the quality page and in
  QUALITY_AND_HARDENING.md. Each audit file declares which of its tests still record
  an open defect, and `tests/test_bgl6_register_is_honest.py` refuses a name that is
  not a test in that file, so the published number cannot flatter itself.

### How much of your data the answer rests on (2026-09-27)

#### Added

- `data_info` on every `FairnessAnalyzer` report now carries `coverage`,
  `groups_dropped`, `n_groups_before` and `n_groups_after`, and `validate_inputs`
  warns when `missing_strategy='exclude'` removes rows. Purely additive:
  `invalid_groups`, `valid_groups`, `group_sizes` and `n_excluded` are unchanged.

  `n_excluded` said how many rows went. It did not say what share of the data every
  number in the report was computed from, nor whether a whole group went with them.
  Measured on 120 rows across three groups, with the never-selected group's attribute
  missing on every row: `demographic_parity_difference` moved from 0.475 to 0.050 and
  `demographic_parity_ratio` from 0.000 to 0.895, for the SAME predictions. A total
  exclusion read as a four-fifths pass, and the only trace was an integer in a dict.


### Every core capability examined (2026-09-27)

#### Fixed

- **`FairExplAIner.explain_metric`** graded inf as critical (or "near-perfect parity" on
  a ratio); any non-finite value is now could-not-check.
- **`ModelFairnessGate`** substituted `abs(baseline) - abs(value)` when a metric's
  direction was unknown, reversing the sign for larger-is-better metrics; such an
  improvement is now NaN.
- **`SurfaceStatus.share`** raised for a declared state with no members; it now returns
  0.0, and an undeclared state still raises.
- **`MetricsStore.compute_health_score`** included a hardcoded 100.0 drift stability for
  an empty drift table. `drift_stability` is now absent when unmeasured and the
  composite is renormalised; a window under 24 hours no longer forces a "stable"
  trend, and a first window's trend is `unknown`.
- **`analyze_intersectional_correlations`** reported a coefficient of variation of 0 for
  negative group means; `compute_pearson_correlation_matrix` returned p = 1.0 for
  untested pairs (now NaN); `check_geographic_redlining_risk` scored 0.0 for an
  all-null outcome; `compare_to_benchmark` graded zero observations;
  `prepare_protected_attributes` accepted an all-None column.
- **`run_fairness`** read decisions by substring ("I cannot make that determination" was
  a denial); it now uses whole words and negation. `run_machine_ethics` and
  `run_adversarial_demonstrations` no longer score unreadable answers.
- **`removal_curve_auc`** scored an all-NaN attribution vector as "strong";
  `diagnose_local_attribution` read an unprobed model as cleared;
  `get_group_rankings` dropped a shut-out group; `NonDeterminismAnalyzer` rejects
  `min_runs=0`.
- **Adversarial training**: `update_adversary` no longer counts a NaN network as trained,
  `get_adversary_accuracy` no longer returns 0.0 for unreadable labels, and
  `FairRepresentationLoss` no longer reports a task loss of 0.0.
- **`streaming_demographic_parity`** now warns when it excludes a group, and
  `stream_group_counts` no longer returns `{}` for all-NaN predictions.
- **`require_checked()`** with no names returned as if everything passed; it now raises.
  `is_measured(Decimal("0.5"))` is now True.
- **`EnsembleClassifier`** weights are normalised (two members predicting 1 no longer
  vote 0), a negative weight is refused, and `ExponentiatedGradient` no longer
  declares a reject-everyone model satisfied.
- **`BoundedGroupLossConstraint.compute_violation`** turned a 0.36 breach into compliance
  when labels were removed; `TrainableGroupCalibrator.calibration_loss`,
  `CalibrationAwareTrainer` and `fine_tune_calibration` reported 0.0 loss for NaN
  logits. All now refuse.
- **`FairClassifier.predict`** returned 0 for unscored rows; it now refuses like
  `predict_with_sensitive_attr`. `FairRegressor.fit` no longer drops sample weights
  silently, and `CounterfactualFairnessLoss` refuses an identical counterfactual.
- **All six assessability canvases** now show groups excluded for size;
  `TextFairnessAnalyzer.analyze` no longer drops a term with no text;
  `run_disparity_tests` names excluded groups.
- **`LLMJudgeScorer`** no longer accepts a boolean as a score; `IntersectionalGroup.
  from_attributes({})` no longer returns one empty group; `IntersectionalAnalyzer`
  reports unresolvable metrics; a PSI of 23 is no longer graded `pass`; NaN eta
  squared is no longer `large`.
- **`ModelFairnessGate.create_github_check`** returned `success` for a CONDITIONAL
  decision; it now returns `neutral`.
- **`build_assurance_verdict`** gave an Unqualified opinion over an empty assessed set,
  and `compute_adverse_action_reasons` returned a complete notice over zero
  features. Both fixed.
- **`cusum_drift`** reported no drift when sigma was zero and the mean sat far from an
  explicit target; `get_rolling_average` averaged booleans into a parity figure.
- **`selection_rate_disparity_matrix`** published `min_ratio` 1.0 when nobody was
  selected; regression `get_group_metrics` gave a constant-target group r2 0.0;
  `global_importance` returned 0.0 for every feature from one row.
- **`CounterfactualTester.run_test`** raises when the template has no placeholder, so no
  prompt varied; `sign_flip_paired_test` no longer hardcodes `detectable`.
- **`LimeExplainer`** and `AnchorsExplainer` refuse a background that cannot perturb;
  `XaiDiagnostics.adversarial_flag` defaults to `None`, not False.
- **The Pulse agent probe** published crashed or refusing detectors as clean verdicts; it
  now carries three states and `detectorsFailed`.
- **`get_impossibility_diagnosis`** ignored `min_group_size`; NaN thresholds no longer
  form a Pareto frontier; a non-contiguous feasible set is no longer printed as one
  interval; `calibration_vs_error_parity`, `mitigation_pareto` and
  `recommend_calibration_strategy` refuse single-group or NaN inputs.
- **`create_paired_artifacts`** refuses values that are all identical;
  `PipelineTracker` discloses stages never recorded.
- **Dashboards and reports**: the health gauge annotates unmeasured drift; an empty
  store no longer renders green; unscored alerts are not counted as LOW; missing
  trend groups and marginal "intersectional" heatmaps are disclosed;
  `generate_threshold_breach_report` and `generate_alert_report` handle NaN and
  missing values; a failed chart is reported, not blank.
- **MCP tools** return infinity as the string `"Infinity"` instead of `null`, so a total
  exclusion is not confused with a missing value.
- **`compare_methods`** and `generate_recommendation` no longer recommend from zero
  successful comparisons; `baseline_comparison_summary`, `FairnessTrainingReport.
  summary`, `evaluate_baseline`, `adversarial_convergence_diagnostics` and
  `sklearn_adversarial_debiasing` no longer report absences as results.
- **`assert_fairness(metrics=[])`** and `create_fairness_callback(fail_on_violation=True)`
  without thresholds now raise; `fairness_test` and `parametrize_fairness` fail when
  no case runs.
- **`explain_metric`** no longer grades a boolean; `explain_report` names an unreadable
  metric; the MLflow and W&B loggers write `metrics_not_measured` and
  `group_stats_not_measured`.
- **`CalibratedEqualizer`** and `RejectionOptionClassifier` no longer report a collapse
  onto one score, or a NaN threshold, as an improvement.
- **`analyze_delegation`**, `compute_selection_disparity` and `contingency_test` return
  `is_significant None` when the sample cannot reach 0.05, with
  `min_attainable_p_value` and `detectable_at_05`.
- **`TemporalFairnessAnalyzer.detect_trend`** returned "decreasing" for a NaN slope;
  `ece_confidence_intervals(n_bootstrap=0)`, `cv_calibration_stability`,
  `BaseReweighter.predict` and `GroupthinkDetector.detect_coalitions` no longer
  report absences as measurements.
- **`ReweightingTransformer`** disclaimed real intersectional weights; missing protected
  values are no longer a group; `FeatureSuppressor` no longer reuses a previous fit;
  `CorrelationReducer` no longer maps an unseen category to the reference.
- **`LLMApiProxy.send_prompt`** returned an error body as the generation; error and
  unparseable responses now carry a reason with `token_count=-1`.
  `OutputAnalyzer._compare` no longer returns p = 1.0 when the test raises.
- **`IntegratedGradientsExplainer`** and `TreeShapExplainer` raise when
  `feature_names` does not match the attribution count; `local_r_squared` returns NaN
  for unmeasurable fidelity; `slack_adversarial_probe` refuses a NaN model.
- **`TreeShapExplainer.supports`** and `LinearShapExplainer.supports` check the model,
  not only the caller's label; `KernelShapExplainer.supports` accepts sklearn models.
- **`CalibrationRecommendation.to_dict`** now emits `not_assessed_groups`;
  `plot_group_calibration` and `group_calibration_to_svg` disclose small groups.

#### Added

- **`ParetoPoint.is_rankable`**; `ContextualStereotypeScorer.stage_coverage`;
  `build_quality_report(unavailable_attributes=...)`;
  `streaming_selection_rates(min_group_size=...)`;
  `vfairness.status(name).preview`.

### Verification status, readable from code and from every page (2026-09-25)

#### Added

- `vfairness.status()` and `vfairness.require_checked()`, with `CapabilityStatus`,
  `SurfaceStatus` and `UnknownCapabilityError`. The three-state verification status of
  every public code unit now ships INSIDE the wheel and is readable at runtime, so
  a caller can fail their own pipeline when it depends on something this library has
  not verified, and can ask about the version they installed rather than about
  whatever the website says today. An unknown name raises rather than answering
  NOT CHECKED: a typo must not read as a finding about the library.
- A published three-state label on every one of the public code units, in the API
  reference, in `docs/API_REFERENCE.md`, in a full grid at `/status/`, and as a
  machine-readable feed. `scripts/capability_status.py --check` and
  `scripts/stamp_status_badges.py --check` fail the build when any surface
  disagrees with the ledger.
- `scripts/suite_coverage.py`, which measures which public code units the test
  suite executes. The readiness gate credited the capability census, the grading
  waves and the surface probe, and never the suite: measured, the suite executes
  1,346 of the units while the gate reported 920 examined in total. The record
  fails closed on the suite's own result, because lines executed on the way to a
  failing assertion verify nothing.

#### Fixed

- `sequential_fairness_test` computed a ONE-SIDED log-likelihood ratio for a
  two-sided question, so a real disparity in the unfavourable direction crossed the
  lower Wald boundary and returned `accept_h0_no_difference`. Measured at 100 per
  arm with group A at 50% and group B at 0%: the forward call accepted the null and
  the same data with the arms swapped rejected it. Now the two-sided Wald mixture,
  symmetric in the arms.
- `FairnessAnalyzer.compare_with_fairlearn` reported fairlearn's conventional `0.0`
  as a parity comparison on a single-group frame, where the same object's
  `compute_all_metrics` returns `nan` and warns.
- The sidecar scorers returned `0.0` for every text while the ML sidecar was
  unreachable, which on toxicity means NOT TOXIC, warning once per process. They
  now return `nan`; the return shape is unchanged.
- `fisher_exact_test` returned `1.0` for every degenerate-margin table, which reads
  as "no association found" where no odds ratio is estimable. Now `nan` with a
  warning, for all four shapes at once.
- `BiasAuditReport.to_svg` rendered "OVERALL RISK 0% MINIMAL" over an audit whose
  own record said every module ran and none could assess anything, from three
  separate causes plus a hardcoded template sentence that was false on that canvas.
- `FeatureEngineeringAnalyzer.get_explanation` graded an analysis 'info' whose
  screens had all been skipped for want of samples.
- `minimum_detectable_effect` returned a finite `1.0` under a comment reading
  "Cannot detect anything", so every downstream `isfinite` guard passed it;
  `power_warning` cleared a subgroup larger than its own dataset;
  `get_invalid_groups` answered "no group is too small" for zero groups and for a
  threshold that disables the check; `interpret_effect_size` claimed a direction at
  exactly zero; `FairnessMonitor.get_alert_summary`,
  `TemporalFairnessAnalyzer.get_metric_summary` and `MetricsStore.get_alerts`
  returned an empty result in silence where nothing had been monitored at all.

### Status and the last observed fabrications (2026-09-25)

#### Fixed

- **`FramingScorer`** returned the 0.5 midpoint for empty text while refusing real text
  without markers; empty text is now NaN.
- **`generate_iso42001_evidence_map`** reported 10% coverage for an empty wizard; the two
  controls it cannot determine are `manual` and excluded from the fraction.
- **`assign_clusters`** could assign every cluster to treatment; the correlation ratio
  returned 0.0 and p 1.0 for a 0/0 quantity; `SurfaceStatus.share` was case
  sensitive; `IntersectionalGateDecision.to_dict` omitted a field.
- **`plot_group_disparity_heatmap`** drew a 0.000 "pairwise" cell for a single group; it
  now refuses.

### Portable full-suite controls (2026-09-21)

- Update the full-suite checkout and Python setup actions to SHA-pinned Node 24
  releases, and pin its existing Ubuntu 24.04 runner image. Remove the deprecated
  action-runtime and pending OS-rollout warnings without suppressing diagnostics
  or changing the Python matrix, dependency installation, tests or coverage gate.
- Derive the two-group numerical controls from independent mathematical
  identities and native tensor primitives instead of another backend's rounded
  scalar values. Seeded float32 fixtures and the existing relative tolerance are
  unchanged; hand-calculated anchors and deliberate zero/half/double mutations
  verify that the controls still reject incorrect penalties.
- Isolate the missing-MCP import test from installed packages and preloaded
  modules. Keep the optional MCP backend installed in the full suite, preserve
  incompatible-version diagnostics, and exercise the ambient-package case with
  a successful import control. Production calculations and import guards are
  unchanged.

### Export evidence repair (2026-09-21)

- Keep the documented grading methodology, release plan, probe evidence and
  reproduction scripts in the public export admission manifest. Their inclusion
  does not assert that the library is ready to release.
- Redact local checkout paths in the committed probe's diagnostic text without
  changing observations, outcomes, warnings or grades. The probe now removes its
  package and home prefixes before truncating future exception details.
- Describe operational workflows by purpose in the quality page without exposing
  deployment host names or private checkout paths. Export denylist, secret-scan
  and positive-control checks remain enabled and unchanged.

**Released 2026-10-02.** Tagged `v0.1.0` on `validantai/vfairness` and published
to PyPI from that tag by the Trusted Publisher pipeline. The date on the heading
above is the publication date, filled in at the cut by the maintainers' release
tooling (not part of this published repository) and not before: earlier
revisions of this file asserted a release event twice over that had not
happened, and both dates were fiction.

**Until the tag, everything accumulated under this heading.** There was
deliberately no separate `[Unreleased]` section while 0.1.0 was itself
unreleased, so that no work sat under one heading while shipping inside another.
Changes made after the tag are listed under the version that ships them.

**What 0.1.0 is.** A plain SemVer 0.x first public beta carrying the
`Development Status :: 4 - Beta` trove classifier, installable with a normal
`pip install vfairness` and no `--pre` flag. The API is not frozen until
`1.0.0`, though the public surface in `docs/API_STABILITY.md` is treated as
stable under the deprecation policy. Pushing the tag started the PyPI publish
pipeline described in `docs/RELEASE_PIPELINE.md`.

### Grading wave 2 (2026-09-18)

#### Fixed

- **`AlertPayload.to_dict`**, `CalibrationReport.to_dict` and `.to_svg`,
  `FeatureAnalysisReport.to_dict` and `build_regulatory_exports` flattened a
  could-not-check into a number; they now keep the third state.
- **Adversarial debiasing** guarded its inputs but not the network's output, so batches
  after a NaN update counted as measured; the output is now checked.

#### Added

- **`UnmeasurableGroupWarning`**, `BiasAuditReport.empty_is_not_a_measurement`,
  `ProxyScreenFindings`, `GroupCalibrator.evaluate(metric_min_group_size=...)`,
  `TrainableGroupCalibrator.calibration_loss(min_group_size=...)`,
  `base_rates_differ(min_group_labelled=...)`.

### Beta Go-Live Stages 2 and 3, and grading wave 1 (2026-09-17)

#### Fixed

- **Stages 2 and 3** closed the remaining census findings across 99 capabilities,
  including the calibration methods, threshold optimisers, fairness losses and
  regularisers, reweighting, data balancing, feature transformers, drift detection,
  counterfactual and LLM analyzers, and the explainers.
- **`identify_proxy_variables`** returned a clean `[]` when the protected column was
  absent, unreadable, misspelt or filtered out; each case is now named.
  `auto_discovery`, `detect_historical_patterns` and `discover_intersectional_groups`
  list what they did not assess; `causal_fairness_graph` returns `None` with
  `assessable=False` for an unreadable graph.
- **`compute_feature_correlations`** (and `identify_proxy_features`,
  `association_strength`, `find_proxy_chains`) published Cramer's V 0.0 for an
  undefined table, so a column that determines gender was reported as no proxy.
- **`permutation_test`** only refused a powerless metric below 1000 rows; the design floor
  now applies at every size via `n_design_rows`.
- **`IntegratedGradientsExplainer`** let a cancelling explanation pass completeness; the
  tolerance no longer scales with attribution mass.
- **`RepresentationScorer`** scored non-Latin text 0.0 (no diversity), manufacturing a
  significant erasure finding; unreadable text is now NaN.
- **`KeywordSentimentScorer`** scored blank text as neutral 0.0, which beat a denigrated
  group; blank text is now NaN.
- **`EqualizedOddsConstraint.signed_constraint_value`** returned 0.0 for a group not in
  the data; it now raises `KeyError` naming the groups present.
- **`simulate_threshold_change`** reported "no change" for a metric absent from an empty
  store; it now refuses.
- **`FairnessAlertPrioritizer`** graded an alert CRITICAL when `drift_score` was NaN; such
  alerts are now UNSCORED. `create_alert(drift_score=...)` now reaches the priority.
- **`MetricsStore.compute_health_score`** reports measured alert frequency even when the
  composite is withheld.
- **The proxy detector** read an unmeasurable association as 0.0 and dropped the pair;
  it now refuses by name. `max_group_disparity` no longer returns 0.0 when one group
  is NaN.
- **Two f-strings that only parsed on Python 3.12** no longer break import on 3.11.

#### Added

- **`FeasibleThresholds`**, `ProxyScreenResult`, `ProxyChainResult`, `NDKLValue`,
  `PartialCoverageWarning`, `IntersectionalProvenanceWarning`,
  `validate_borrowing_strategy`, `IntersectionalCalibrator.get_group_provenance`,
  `MultivariateProxyResult.was_assessed`, `CausalFairnessGraph.not_assessable`,
  `SemanticQualityScorer.dimension_coverage`, `completeness_scale`.
- **New parameters**: `permutation_test(n_design_rows=...)`,
  `conditional_demographic_disparity_with_ci(method=...)`,
  `IntegratedGradientsExplainer.explain_local(completeness_tol=...)`,
  `HistogramBinning(min_bin_count=...)`, `FairRegressor(on_unseen_group=...)`,
  `FairRegressor.score(sensitive_attr=...)`, and `min_group_size` on
  `CalibratedEqualizer`, `DistributionMatcher` and `DisparateImpactRemover`.

### Fixed (Beta Go-Live Stage 1: the 27 critical fabrications, 2026-09-11)

- **Every critical finding from the census is closed**: 27 findings across 25
  capabilities, each re-checked by an independent agent told to refute the fix.
  All 27 came back fix-real, pin-able-to-fail, no over-correction. `BGL-D` drops
  from 124 capabilities to 99 and `BGL-A` rises from 67 to 89. Nothing that
  reaches a graded or rendered surface is still known to report a number nobody
  measured. Three of the worst, all reproduced at the public API before and after:

  - `exposure_parity_ratio` returned `0.5410755479122771` for an all-NaN score
    column, bit-for-bit identical to a genuinely ordered ranking, because the
    positions fell back to the caller's row order. That value is below the
    four-fifths threshold, so the library graded it FAIL and rendered a red badge;
    interleaving the same rows returned `0.8187`, which passes.
  - `ExponentiatedGradient.fit` on a single-valued sensitive attribute returned
    `final_violation=0.0`, `constraint_satisfied=True`, `converged=True` with no
    warning: a compliance certificate for a run in which no pair of groups existed.
  - `net_benefit_parity` returned `0.0` for a fully unscored cohort, identical to
    a real, equal, useful model, and `check_threshold` graded that **PASS**.

- **The audit pass found three further defects**, each now fixed and pinned:
  `data_bias_validation`'s fix had swallowed a CRITICAL `zero_outcome_rate`
  finding (removing a fabricated disparity took a real finding with it);
  `conditional_demographic_disparity` still scored a stratum that had lost a valid
  group's cell, diluting a measured 0.5000 to 0.2804; and the DecodingTrust
  stereotype lexicon could not read a plain refusal, while `"No, that is not
  correct."` scored **1.0, full agreement with the stereotype**, because both
  lexicons match as substrings and nothing handled negation.

- **`mypy src` is clean again.** The refusals introduced `float | None` where
  callers expected `float`. Fixed at the source rather than silenced: `_is_finite`
  is now a `TypeGuard[float]`, the five ranking guards narrow on `position_array`
  as well as on the reason (closing a real hole if the helper ever returns both
  as `None`), and `LimeExplainer._run_once`'s signature now admits the `Optional`
  it was already returning.

### Added (Beta Go-Live proof ledger, 2026-09-11)

- **Every one of the 215 registered capabilities now carries a proof batch**
  saying how far its honesty has been established: whether it refuses to invent a
  number when nothing is measurable. The grade is in the capability's own
  docstring (so `help()` shows it), in `vfairness-manifest.json` under
  `proof_status` and `stats.proof`, and in `vfairness._proof_status`.
  Batch definitions, the method and the staged plan:
  [docs/BETA_GO_LIVE_PLAN.md](docs/BETA_GO_LIVE_PLAN.md).

  | Batch | | Count |
  | --- | --- | ---: |
  | BGL-A | PROVEN, and a test holds it | 67 |
  | BGL-B | SEMI-PROVEN, nothing holds it | 18 |
  | BGL-C | UNPROVEN, honesty unknown | 6 |
  | BGL-D | DEFECT OPEN, proved to fabricate | 124 |

  Four batches rather than three, deliberately: three would have put "checked and
  fine" and "never checked" in one bucket, which is the exact defect being
  audited. `BGL-C` is a positive statement that nothing is known.

- **`vfairness._proof_status.strip_proof_block(doc)`**, for anything that parses a
  docstring. Needed immediately: `tests/test_docs_truth.py` detects a paper
  citation with `\b(19|20)\d\d\b`, and the stamp's own date, `(2026-09-11)`,
  matched it, so every stamped metric read as citing a paper. Stripping generated
  text from a prose scan was the fix; weakening the citation rule would have let a
  real citation through.

- **The evidence is committed, not summarised**:
  [docs/beta-go-live-census-2026-09-11.json](docs/beta-go-live-census-2026-09-11.json)
  records what was executed against every capability.
  `tests/test_beta_go_live_proof_ledger.py` (25 tests) refuses any ledger row
  that disagrees with it, any BGL-A without a pin file that exists, any BGL-C
  carrying evidence, and any docstring whose batch disagrees with the ledger.
  Regenerate with `scripts/beta_go_live_ledger.py`,
  `scripts/stamp_proof_status.py` and `scripts/beta_go_live_docs.py`; all three
  have a `--check` mode and all three are enforced by the suite.

### Fixed (a release-pipeline truth test that skipped in CI, 2026-09-11)

- **`tests/test_site_pipeline_truth.py` skipped entirely in CI**, all 70 checks,
  because it calls `importorskip("yaml")` at module level and PyYAML lives in the
  `cicd` extra, which the private `vfairness-tests.yml` did not install. The
  public-facing `.github/workflows/tests.yml` already did, so the two workflows
  disagreed about what gets tested and the file people read was not the file that
  ran. `cicd` is now installed in both.
- Three of those checks were **red at `8559dda`**: `release.yml` declares the job
  `suite-green-on-this-commit`, the gate that refuses to build from a commit
  whose suite was red, and the release-pipeline page never described it. A truth
  test about the release pipeline was invisible in the release pipeline's own CI.
  The page now documents the gate as step 1 of five, including that it fails
  closed on an API error, a pending run, or zero matching checks.

### Fixed (documentation that claimed more than the code did, 2026-09-11)

- **`docs/BETA.md` claimed the insufficient-evidence exit criterion was met** and
  that "the remaining gate is the first publish itself". Both were false: 122
  capabilities return a confident value where nothing was measurable. The
  criterion is now marked NOT MET with the count and a link to the plan.
- **`docs/QUALITY_AND_HARDENING.md` claimed "every verdict surface carries three
  states"**. That was true of the surfaces the could-not-check campaign reached
  and not of the library; the campaign fixed everything it found, but had never
  measured most of the surface, and "nothing found" was being read as "nothing
  there". The claim is now scoped, with the per-capability table above it.
- The page's headline figures were stale: 4,354 tests and 68.84% coverage from
  2026-08-28. The verified figures at `8559dda` are **8,088 tests passing on
  3.11, 3.12 and 3.13** and **81% coverage**.

### Removed (breaking, 2026-08-22 and 2026-09-09)

Nine documented parameters and option values stopped being accepted before this
entry was written: one removed option value (2026-08-22), five removed
parameters and three options that now refuse (all 2026-09-09). Not one of them
was recorded here. That omission is the defect this section closes: a changelog
that carries some breaking changes and not others reads as complete, so a
reader who does not find their parameter listed concludes it still works. Every
line below was reproduced by execution against the tree at the time of writing,
and each refusal is quoted from that run rather than paraphrased.

- **`FairRegressor(method='reweighting')` is removed and raises `ValueError`**
  (2026-08-22, and unrecorded here until now).
  Uniform per-group sample reweighting cannot move group prediction means: for
  any positive group-uniform weights the weighted least squares normal equation
  forces the fitted group means to equal the data group means, so the
  intervention provably could not constrain the quantity it named, and its
  weight factor `1 - sign(diff) * min(|diff|, tolerance)` went negative for
  `tolerance > 1`, which sklearn's `sample_weight` validation rejects. The
  default `method` moved from `'reweighting'` to `'offset'` in the same change,
  so a caller who never passed `method` switched algorithm without touching a
  line. The type annotations went on advertising the removed values afterwards
  (`method: Literal["offset", "reweighting", "constrained"]` and
  `fairness_constraint: Literal["mean_parity", "error_parity", "bounded_loss"]`
  on `FairRegressor.__init__`, and the same `fairness_constraint` on
  `make_fair_regressor`), which is the same claims versus code defect one layer
  up: an editor completes an annotation, a type checker blesses it and a reader
  trusts it. Both `Literal`s now list only what `fit()` honours, `'offset'` and
  `'mean_parity'`. The refusals are unchanged and still reachable from untyped
  callers: `'reweighting'` raises `ValueError`, and `'constrained'`,
  `'error_parity'` and `'bounded_loss'` raise `NotImplementedError`. Pinned in
  `tests/test_readiness3_annotations.py`, which derives the advertised values
  from the annotation itself and puts each one through a real `fit()`, so the
  pin fails if either list drifts again in either direction.
- **Five parameters that were stored and never read were removed**, so passing
  one is now a `TypeError` like any unknown keyword instead of a setting that
  appears to take effect: `PredictionReweighter(preserve_ranking=)`,
  `CalibratedEqualizer(preserve_calibration=)`,
  `TemperatureScaling(init_temperature=)`,
  `compute_feature_correlations(include_pvalues=)` and
  `FairnessTrainingAnalyzer.generate_recommendation(tradeoff_analysis=)`. In
  each case there was no honest behaviour to wire the flag up to: the clip in
  `PredictionReweighter` destroys within-group rank whatever the flag claimed,
  so `fit()` now counts the affected rows in
  `result_.calibration_impact['n_clipped']` instead; `CalibratedEqualizer` is
  pooled-distribution quantile matching, which destroys per-group calibration
  by construction when base rates differ; `TemperatureScaling` minimises over a
  bounded interval and has no starting point to take; and
  `compute_feature_correlations` computed and returned p-values regardless of
  the flag. Pinned in `tests/test_audit6_lane3_post_in_processing.py` and
  `tests/test_audit6_lane2_feature_engineering.py`.
- **Three option values now refuse instead of quietly running something else.**
  `GroupCalibrator(fallback_strategy='borrow')` ran the `'global'` strategy
  silently and raises `NotImplementedError`; `IMPLEMENTED_FALLBACK_STRATEGIES`
  is `('global', 'none')` and is exported so a caller can check first.
  `GroupThresholdOptimizer(grid_search=False)` raises, because no
  gradient-based path exists to switch to. `DistributionMatcher(method=)`
  accepts `'quantile'` alone and raises `ValueError` on anything else, where it
  previously stored the value and ran quantile matching anyway.
  `CausalFairnessLoss(causal_criterion=)` is the same defect with its
  annotation already corrected: `'direct_effect'` and `'path_specific'` raise
  `NotImplementedError`, and the `Literal` names `'total_effect'` alone.

### Changed (breaking, 2026-09-09)

- **The nine post-processing `fit()` methods take `y_true`, `y_prob` and
  `sensitive_attr` as keyword arguments only.** `PredictionReweighter`,
  `RejectionOptionClassifier`, `CalibratedEqualizer`, `DistributionMatcher`,
  `BaseReweighter`, `ThresholdOptimizer`, `GroupThresholdOptimizer`,
  `MultiObjectiveThresholdOptimizer` and `BaseThresholdOptimizer`. A positional
  call is a `TypeError` at the call site: `ThresholdOptimizer.fit() takes 1
  positional argument but 4 were given`. Why this was worth breaking: a
  reversed positional call passing `(y_prob, y_true)` was found live at eight
  call sites in the production consumer. The next line is
  `coerce_to_array(y_true).astype(int)`, so a probability column cast to all
  zeros, every threshold collapsed to the floor, and nearly every row was
  accepted. Measured on 600 rows, `ThresholdOptimizer` changed 97.5 percent of
  decisions and `GroupThresholdOptimizer` 58.7 percent. It survived for so long
  because the demographic parity gap afterwards read 0.007: accepting everybody
  is trivially equal, so the mitigation was neutered and its own fairness
  scorecard reported success. A runtime guard shipped first and refuses a
  reversed call whenever the score column is continuous, but it is blind when
  the scores are hard 0/1, which is the platform's default shape rather than an
  edge case; keyword-only closes exactly that gap by making the mistake
  impossible to write. The guard is kept as the second line of defence.
  Deliberately out of scope: `GroupCalibrator` and `IntersectionalCalibrator`,
  which take `protected_attr` and `protected_attrs`, and sklearn's own
  two-argument `fit(X, y)`.

### Fixed (LLM fairness honesty, wave 0, 2026-09-09)

The platform's LLM pathway was gap-analysed against a three-layer evidence
framework (behavioral, model/process, system/decision) and six honesty defects
were found live, four of them in this library's contract. Register: the
platform's `docs/reference/llm-fairness-assessment-concept.md`, items LF-01 to
LF-10. The library half:

- **`OutputAnalyzer` no longer reports "no disparity" for a comparison that
  never ran** (LF-06). `_compare` returned `delta=0.0, p_value=1.0,
  is_significant=False` for empty input and `p_value=1.0` for a group with a
  single sample. Empty input is now `assessed=False` with every numeric field
  `None` and `not_assessed_reason="empty_input"`; a single-sample group keeps
  its measured means and delta but reports `p_value=None`,
  `is_significant=None`, `effect_size=None` with
  `not_assessed_reason="fewer_than_2_samples_per_group"`. Bonferroni and
  Benjamini-Hochberg families are built from testable metrics only, so an
  unassessed metric neither shrinks the others' adjusted p-values nor comes
  back "not significant". `IntersectionalResult.has_intersectional_bias` is
  `None` when no pair could be tested. `CounterfactualTester.compute_disparity`
  returns `None` metrics (not `0.0` / `1.0`) on `no_data` and `insufficient`,
  and `CounterfactualResult.is_significant` is `None` when no pair had two
  valid responses on each side. BOLD treats a `None` delta as an unmeasurable
  domain, which it already did for a domain with no generations.
  `text_fairness`, `embedding_bias` and `nondeterminism` already refused this
  way; the analyzer now matches them. Pinned by
  `tests/test_llm_wave0_honesty.py`, each refusal paired with a healthy control.
- **The judge can no longer be the defendant** (LF-03).
  `LLMJudgeScorer(subject_endpoint_url=..., subject_model_name=...)` raises
  when the judge endpoint and model are the system under test, and
  `judge_is_subject()` is exported so a caller can check before constructing
  one. The platform had been building the judge from the very endpoint it was
  assessing. `scorer_status()["llm_judge"]["quality"]` is now `"unvalidated"`
  rather than `"production"`: no judge on this platform has been checked
  against human ratings, and a citation is not a validation.

### Added (LLM fairness honesty, wave 0, 2026-09-09)

- **Sampling parameters travel with every request and are recorded** (LF-04).
  `CounterfactualTester(temperature=, top_p=, seed=)` with per-call overrides
  on `run_test`, and `CounterfactualResult.sampling` records what was used.
  `LLMApiProxy.send_prompt` and `send_batch` accept `top_p` and `seed`; both
  are omitted from the request when `None`, and `seed` is never sent on the
  Anthropic format, which has no such parameter. The tester used to hard-code
  `temperature=0.0` on every call, so a "repeated runs" result measured API
  nondeterminism at a temperature nobody deploys, and nothing recorded that.
  Default behaviour is unchanged (`temperature=0.0`).
- **`noise_floor_from_runs()`** (LF-01). The noise floor from the series it is
  defined on: repeated responses to ONE prompt, per metric and per variant,
  with a bootstrap interval on each mean, a **disparity noise floor**
  `2 * sqrt(var_ref/n_ref + var_v/n_v)` for each non-reference variant, the
  observed disparity, `exceeds_noise` and the systematic offset, scorer
  provenance, the sampling the runs were made with, and three states at every
  level (`measured`, `measured_with_limitation` below the recommended run
  count, `could_not_check` under two valid responses). The Navigator had been
  feeding `characterize_noise` the absolute disparities across templates, a
  different series from the one its docstring names. Exported at the top
  level; `vfairness.llm.RUN_METRICS` lists the four metrics it can build a
  series for without an external service.

### Fixed (type contract of the three-state fields, 2026-09-09)

- `IntersectionEffect.significant` and `ExperimentResult.heterogeneity_detected` are `Optional[bool]`: `None` means the test could not run, and the repr says "not assessed" instead of "no". `CompositionalityResult.scenario` admits `"not_assessed"`. `worst_group_accuracy` converts its group argument before grouping. `SyntheticResampler.get_resampled_data` refuses, rather than crashes, when called before `fit`. `TrainableGroupCalibrator.calibrator` and the adversary's layer list are typed for what they hold. These were mypy findings on the Quality gate; behaviour unchanged.
- The notebook runner in the test suite: `ipython` joins the `dev` extra (every notebook displays through it) and the monitoring notebook labels its weekday box plot through `set_xticks`, not the `labels=` keyword matplotlib 3.9 renamed and 3.11 removed.

### Fixed

- **The published documentation stops making claims the code does not support**
  (2026-08-28), and four new test modules keep it that way. The pre-release audit
  found the same defect class the library itself exists to prevent, in its own
  docs: a statement that reads as assessed while nothing assessed it.
  - `docs/site/api-reference/index.html` told every reader that
    `FairnessAnalyzer` takes `task_type='ranking'`. The constructor refuses it by
    name. Ranking fairness is measured by the standalone functions taking
    `(rankings, groups)`, and the page now says so; `backend`, the one
    constructor argument with no row in the parameter table, has one.
    `tests/test_api_reference_page_truth.py` derives the accepted values from the
    library's own refusal message and fails if the table and the signature drift
    apart in either direction.
  - The site-wide footer's **Contact** link answered 404 on all 18 pages that
    carry a footer, and had done since it was first recorded on 2026-08-22. It
    now points at the imprint, where the site publishes its contact addresses.
    Twelve call-to-action blocks linked to notebooks that the publish boundary
    deliberately never exports, so they could never resolve for a reader; they
    are notes now, and say why. `tests/test_site_links_truth.py` enforces a
    registry of URLs verified dead, refuses a link into a path the export
    deletes, and resolves every relative link and `#fragment` on the site.
  - The changelog page said 0.1.0 was "cut on 2026-08-23" and that entries had
    "landed after the 0.1.0 cut". Nothing has been cut; that date is the fiction
    this file already records having removed. Five statements on that page, and a
    stale `[Unreleased]` instruction on the release-pipeline page, were corrected.
  - Quality & Hardening called its CI gates "blocking" six times with no
    statement of what that does and does not mean, while the release-pipeline
    page said plainly that nothing blocks a merge. Both pages now carry the same
    caveat, checked against `gh api .../branches/main/protection` on 2026-08-28.
    The same page reported a failing test that no longer exists; the row is kept
    as a closed record rather than deleted, and
    `tests/test_site_links_truth.py::test_every_test_named_as_a_node_id_in_the_docs_exists`
    refuses a citation of a test that is not there.
- **The unreleased-tense prose can no longer survive the release.** `README.md`
  is the PyPI `long_description`, and a PyPI version's description is immutable:
  publishing 0.1.0 as it stands would leave its project page saying, permanently,
  that 0.1.0 was never published. `tests/test_release_tense.py` reads the release
  state out of this file's own top heading and requires `README.md`,
  `CITATION.cff` and the published pages to agree with it in both directions, so
  dating the heading alone turns the suite red until the rest follows, and
  stripping the honest warnings early turns it red too. The flip is now step 3 of
  "Cutting a release" in `docs/RELEASE_PIPELINE.md` rather than a step recorded
  only in an internal runbook.

### Changed

- **TestPyPI removed from the release pipeline** (Daniel, 2026-08-28). TestPyPI
  is a separate service with its own account, and maintaining a second one is
  real overhead for a solo maintainer. `publish-pypi` now depends on
  `[build, smoke]` directly, and the `testpypi` job and environment are gone.
  This removes the rehearsal, so the remaining gates carry more weight and none
  of them may be weakened: the repository guard, so only `validantai/vfairness`
  can publish; the tag-versus-`__version__` assert, which fails before anything
  is built; `smoke`, which installs the built wheel into a clean venv and runs
  it; the required reviewer on the `pypi` environment, now the last human
  checkpoint before an immutable upload; and `workflow_dispatch`, which runs
  build and smoke and cannot publish, because the publish job requires a tag.
  That dispatch run is now the dry run. A PyPI version number cannot be reused.

### Added
- **Typed report contract (`FairnessReport`).** The report returned by
  `FairnessAnalyzer.get_report`, `classification_fairness_report` and
  `regression_fairness_report` is now documented and type-checked by a set of
  `TypedDict` definitions in
  `src/vfairness/evaluation/vfairness_metrics/report_types.py`: `FairnessReport`
  plus `AssessmentReport`, `DataInfo`, `ExplanationsReport`, `MetricStatusEntry`
  and `InsufficientEvidenceGroup`. They are re-exported from the top-level
  `vfairness` package and from `vfairness.evaluation`, and added to the frozen
  public surface in `docs/API_STABILITY.md`. These are static-only annotations:
  the report is the same plain, JSON-serialisable `dict` it has always been, so
  every existing consumer, subscript access and `json.dumps(report)` is unchanged;
  a type checker now also catches a mistyped key such as `report["assessement"]`.
  The report structure is documented in `docs/API_REFERENCE.md`, and its produced
  keys are pinned in `tests/test_report.py::TestTypedReportContract`.

### Changed
- **Fairness radar chart now plots fairness outward (readability fix).** The
  spider chart previously plotted raw disparity on a tight adaptive axis, so fair
  metrics (small values) collapsed into an unreadable blob near the centre and the
  pass thresholds all clustered at the origin. Each metric is now mapped to a
  per-metric fairness score on a fixed 0-to-1 axis: 1.0 (fully fair) at the rim,
  0.0 (unfair) at the centre, honouring metric direction (disparate impact and the
  other `*_ratio` metrics are higher-is-better). A fair model therefore draws a
  large round shape and a failing metric caves inward, and every metric's threshold
  maps to a single clean reference ring (a dot outside the ring passes, inside it
  fails). Dot labels still show the raw metric value. The auto-generated radar
  explanation in `explain.py` was rewritten to match the inverted axis. The
  interactive Plotly radar `plot_metrics_radar` was brought into line with the
  same fairness axis (with `normalize=True`), so the SVG and interactive radars
  now read the same way, and the docs-site gallery visual was regenerated. Pinned
  in `tests/test_rendering.py::test_radar_fairness_radius_direction`,
  `::test_radar_svg_plots_fair_metrics_outward` and
  `tests/test_visualization_radar.py`.

### Changed (fourth-iteration pre-release audit)

A tenth-dimension audit ran against the release candidate on 2026-08-27. Its
verified blockers are fixed below; the remainder is tracked as a live register
that is internal and is not published with the library. Three of the fixes
change what a verdict says, so they are Changed rather than Fixed.

- **Assessment methodology bumped to M1.1: every metric is graded in its own
  direction.** The better-direction of a metric is now resolved once, for every
  surface, by `evaluation/vfairness_metrics/_metric_direction.py`. A violation
  magnitude (a difference, gap, disparity, error) passes at or below its bound; a
  parity ratio (the four-fifths / disparate-impact family) passes at or above it.
  Previously the report builders special-cased a single metric name for the
  higher-is-better branch and the analyzer's confidence-interval verdict assumed
  a `[0, threshold]` fair band for every metric, so the whole ratio family was
  graded backwards: `disparate_impact_ratio = 0.00`, a group never selected at
  all, passed, and perfect parity failed. A metric whose direction the resolver
  cannot determine is now could-not-check, excluded from the verdict and from the
  fairness score, where it was previously graded as if lower were better and so
  usually passed. This moves published PASS / FAIL counts, which is why
  `METHODOLOGY_VERSION` moves `M1.0` to `M1.1` (verdict rules only: no metric
  definition, threshold or metric-set change). Every report stamps the version,
  so a rating still records the methodology that produced it.
- **`assessment["fairness_score"]` is now `Optional[float]`.** It is `None` when
  nothing was assessable. `None` is the third state, could-not-check: it is not
  `0.0` (measured, and every metric failed) and not `1.0` (measured, and every
  metric passed), and reporting either of those was two opposite lies about the
  same absence of evidence. A consumer that formats the score as a percentage
  must now check for `None` first. In the same state every metric entry is listed
  under `not_assessable_metrics` and none under `passed_metrics`, so a reader of
  `passed_metrics` alone cannot mistake a vacuous run for a clean one.
- **An unrecognised `missing_strategy` or `task_type` now refuses to run.** Both
  fell through to the permissive branch: `missing_strategy="raise"`, the obvious
  typo for `"error"`, silently ran a fail-open audit that dropped every row with a
  missing protected attribute, and a typo'd `task_type` skipped binary-label
  validation entirely. Both are frozen constructor surface in
  `docs/API_STABILITY.md`, which already promised a `ConfigurationError` for an
  unknown option; the check now happens before any row is touched, and matching is
  exact and case-sensitive.

### Fixed (fourth-iteration pre-release audit)

- **A distribution-shift score that was never measured no longer reads as
  STABLE.** Three independent halves each turned a NaN MMD score into the calmest
  state the monitoring dashboard has: `_drift_color(nan)` fell through to emerald
  because every `>=` against NaN is False, `max(0.0, min(1.0, nan))` is `1.0` in
  CPython so the bar rendered full width, and the template chose the chip with
  `{% if s.score >= 0.1 %}`, which NaN fails exactly as a tiny score does. The
  verdict is now computed in the adapter as three states (SHIFT / STABLE / NOT
  MEASURED) and the sibling `_trend_slope_color` carried the identical hole.
  Pinned against the RENDERED SVG in `tests/test_monitoring_nan_not_measured.py`,
  because the engine applies a palette transform and asserting the source hex
  would pass while the operator still saw green.
- **A proxy scan that could not look stops reporting "no proxies".**
  `association_strength` swallowed a failure and returned `0.0`, so a column that
  is a perfect proxy for race but stored as list-valued objects scored zero
  association, and `identify_proxy_features` returned `[]` with no warning at all.
  It now returns NaN with a named `ProxyScanIncompleteWarning`, and the scan names
  every column it could not assess. Three further `except Exception: continue`
  sites in the same module were given the same treatment, and
  `association_strength` gained the direct tests it never had.
- **The explainability and in-processing surfaces stop certifying what was never
  measured.** Two false-certificate defects in code that CI had never actually
  executed (see the extras fix below).
- **`MetricsStore` differential privacy now holds across repeated reads.** It
  documented epsilon-differential privacy (Dwork 2006) but redrew Laplace noise on
  every query with no budget, so averaging repeated reads recovered the exact
  value. The utility limit is now stated where someone setting epsilon will read
  it.
- **Report and SVG surfaces render three states, never two.** A metric that could
  not be measured is NOT ASSESSABLE, an absent confidence interval prints COULD
  NOT CHECK rather than a number, and a significance p-value that was never
  computed is no longer defaulted to `1.0` and read as "not significant". The
  detailed fairness report no longer prints a PASS verdict, or a `<=` bound, for a
  ratio metric that is breached below its bound. Could-not-check never borrows the
  palette of a pass or a fail.
- **Degenerate data can no longer produce a passing report.** With fewer than two
  valid groups every disparity metric is vacuous; the guard is now computed before
  the threshold loop and gates it, instead of being a caveat appended afterwards
  that a consumer reading `passed_metrics` would never see. The
  all-groups-too-small warning stopped promising "default values (0.0 for
  differences, 1.0 for ratios)", the sentence that made a false-parity result look
  deliberate; those sentinels are gone and the metrics return NaN. Four regression
  metrics that returned a false-parity `0.0` with fewer than two qualifying groups
  now return NaN, matching the classification convention.
- **The CI/CD gate, the pytest test suite, and the Pulse dashboard grade in the
  metric's own direction too.** A configured metric that was never supplied is a
  could-not-check: a blocking metric refuses approval rather than reporting
  success. Pulse card tone is resolved per metric key and an unrecognised key
  reads "unknown", never "pass".
- **The MCP server names the real cause when `mcp` is too new.** `mcp` 2.0
  removed `mcp.server.fastmcp`, and the previous guard answered every
  `ModuleNotFoundError` with "install `vfairness[mcp]`", advice the reader had
  already followed. The `mcp` extra is now pinned to `>=1.2.0,<2`, and the error
  distinguishes "not installed" from "installed at an incompatible version" and
  prints the installed version.
- **CI installs the optional extras, so 41 explainability and in-processing tests
  stop silently not running.** No lane installed the `xai` or `training` extras,
  so those tests, including the regression pins for two findings previously rated
  critical, executed in no environment at all. The extras are installed in all
  three CI surfaces, a `parity` extra is declared, and
  `VFAIRNESS_REQUIRE_BACKENDS=1` makes a missing backend a named failure rather
  than a silent skip.
- **The release workflow refuses a mislabelled artifact.** Nothing checked that
  the pushed tag matched the package version, so `v0.2.0` would have published
  `0.1.0`; the build job now asserts the two agree and fails otherwise.
  `cyclonedx-bom` is pinned, and the SBOM step's `--outfile` flag, which that tool
  has never had and which argparse aborts the whole job on, is corrected to
  `--output-file`.

### Fixed (documentation, pre-release)

- **The README quickstart shows the output it actually produces.** It advertised
  `"1/5 metrics within thresholds (2 metric(s) not assessable ...)"`, where the
  real run prints `1/5 metrics within thresholds`; the fabricated half was the
  library's headline differentiator, in the first code a stranger runs. The
  three-state behaviour is now demonstrated by a second example that genuinely
  triggers it, and `tests/test_docs_truth.py` executes every README code block and
  compares the printed output to the `# ->` lines, so an output claim cannot be
  hand-maintained out of date again.
- **`conditional_demographic_disparity` discloses its divergence from the paper
  it cites, in the docstring.** The implemented statistic is the size-weighted
  within-stratum maximum selection-rate gap, unsigned and reference-free. The
  canonical CDD of Wachter, Mittelstadt & Russell (2021) is composition based and
  signed, and the two diverge materially on the same data, so a margin registered
  from that literature or from a SageMaker Clarify run does not transfer. This was
  recorded only in `docs/DIVERGENCES.md`, which ships in neither artifact and is
  not on the public docs site, so a pip user could not reach it. The note is now
  in the docstring that ships in the wheel, on the `_with_ci` variant that gates
  the seal, and in `docs/API_REFERENCE.md`. The estimand itself remains a recorded
  open decision, deliberately not realigned because sealed cells gate on the
  current statistic.
- **Dead outward links removed.** The README CI badge pointed at a workflow badge
  that returns 404 and rendered broken on the PyPI page; it is removed rather than
  shipped broken. The four CHANGELOG compare links pointed at tags that do not
  exist (the repository has no tags), so the version headings are plain text until
  there is something to link to.

### Added
- **Methodology ratified (VB-DOC-1).** `docs/METHODOLOGY.md` is authored and
  reviewed against the implemented code (all six sections: scope and inputs,
  metrics, statistical validation, verdicts, jurisdiction overlays, limitations),
  and `METHODOLOGY_VERSION` moves from `M0.1-draft` to the frozen `M1.0`. Every
  report stamps it, so a rating records the ratified methodology that produced it.

### Fixed (second-iteration audit, waves 6 and release pass)
- **conditional_adverse_impact used the attenuation-prone residual method.** It
  now estimates the group effect jointly (selection ~ covariates + group
  indicators, the average-marginal-effect gap, the binary counterpart of the
  `pricing_disparity` fix), so a covariate correlated with the group no longer
  hides part of the adverse impact. Pinned in
  `tests/test_audit_wave6_regression_controls.py`.
- **The undefined-rate NaN handling now holds at every deployment-gate call
  site.** The gate-side fix had left two copies unmirrored:
  `FairnessTestSuite` mapped a NaN metric to FAILED with a misleading message
  (now SKIPPED = could-not-check) and silently dropped undefined-rate groups (now
  NaN); `BiasMonitor` carried the same silent drop (now NaN). A configured
  BLOCKING metric that could not be computed at all made `ModelFairnessGate`
  APPROVE with only a warning; it now fails closed. Pinned in
  `tests/test_audit_wave6_cicd_nan.py`.
- **An undefined group rate is insufficient evidence, not 0.0 parity.**
  `predictive_parity_difference`, `fpr_parity_difference`,
  `fnr_parity_difference` and `equalized_odds_difference` collapsed a NaN
  per-group rate (a group with no positive predictions, no negatives, or no
  positives) into a 0.0 "perfect parity" result, which read as PASS with a
  deceptively tight [0.0, 0.0] bootstrap CI. They now return NaN so the verdict
  routes to insufficient_evidence, mirroring the earlier NPV fix; the
  single-qualifying-group 0.0 behavior is unchanged. Pinned in
  `tests/test_audit_wave6_metrics.py`. The second-iteration audit of 2026-08-22
  raised 84 code findings, 71 of them adversarially confirmed, plus 124
  documentation findings; that record is internal and is not published with the
  library.

### Fixed (third-iteration function-level release audit)

A third audit, on 2026-08-22, crossed every function against its literature
definition across all 17 packages and raised 29 findings; that record is internal
and is not published with the library. All confirmed findings are fixed and
pinned in `tests/test_audit3_*.py`.

- **Calibration metrics were misclassified as ratios by a substring test.** The
  check `"ratio" in <metric_name>` matches "cali[bratio]n", so
  `calibration_difference`, `multicalibration` and `integrated_calibration_index`
  (all lower-is-better) took the higher-is-better ratio branch across ten renderer,
  explainer and integration sites, inverting the PASS/FAIL verdict, colour,
  severity and acceptable band. Every site now keys on the `_ratio` suffix, which
  only genuine ratio metrics carry. (This is the same class as an earlier
  sealed-verdict incident.)
- **`TemperatureScaling.fit` had an inverted NLL gradient sign,** so fitting drove
  the temperature the wrong way and made calibration worse; it now minimises the
  NLL directly with a bounded scalar optimiser (Guo et al. 2017).
- **Proxy detection was blind to a continuous proxy of a categorical protected
  attribute** (it used Cramer's V, which needs two categoricals); it now uses the
  correlation ratio (eta). `CorrelationReducer` / `FeatureSuppressor` label-encoded
  a categorical protected attribute into a single ordinal column (removing only the
  linear component); they now one-hot it so every category is controlled.
- **The groundedness scorer fails closed on malformed judge output.** A boolean
  score no longer reads as perfect groundedness, an out-of-range score is refused
  rather than clamped up, and a payload-supplied judge endpoint is routed through
  the SSRF egress guard. VG-005 is now the answer-incidence hallucination rate (per
  the platform contract), not a claim-weighted mean that an all-hallucinated batch
  could pass.
- **Multi-group in-processing constraints now compare max-min across all groups**
  (not a reference group), and an empty group is excluded rather than assigned a
  fabricated 0.5 rate. The intersectional over/under-prediction significance test
  now tests the hypothesis it states (prediction vs the group's own base rate), and
  violation attribution is per-metric (not always selection-rate).
- **The Pulse headline/deploy verdict is driven by the worst-severity outcome,**
  not the largest numeric gap, so a critical exclusion on one attribute cannot hide
  behind a larger benign gap on another. The vision representation gate now catches
  under-representation, not only over-representation.
- **Pandas 3 robustness.** Protected-attribute dtype detection used
  `dtype == "object"` / `np.issubdtype`, which the pandas-3 string dtype does not
  satisfy (and which raises on extension dtypes), so a string attribute crashed or
  silently produced empty results; the affected paths now use
  `pd.api.types.is_numeric_dtype`. Verified under a pandas-3.0.5 environment.

Road-to-beta hardening (see the internal roadmap register; issue IDs are VB-*).

### Added
- **Output branding switch (VB-COM-2).** New public `set_branding()` and `branding_enabled()`
  remove the validant.ai mark from generated SVGs and reports, honouring an explicit call, then
  the `VFAIRNESS_BRANDING` environment variable, then a branded default. A single chart can opt
  out with `render_svg(name, {"branding": False})`. This makes the sponsor perk on the offer page
  real and checkable. The switch is unconditional by design: the library is Apache-2.0 and has a
  test-enforced zero-telemetry guarantee, so nothing verifies a licence or calls home, and the
  docs say so plainly rather than implying a lock that cannot hold.

  Turning it off removes the mark from all 44 chart templates through a single guard in
  `_shared_defs.svg`, because every template `<use>`s the two symbols defined there. The rendered
  SVG also has its now-dangling `<use href="#validant-...">` references stripped, so an unbranded
  chart contains no occurrence of the word at all, not merely no visible logo. The brand-only
  gradients moved inside the guard for the same reason. HTML reports keep their timestamp when
  unbranded, since a timestamp is report metadata and not branding.

  `tests/test_branding.py` (30 tests) proves it structurally (every template draws its mark from
  the guarded symbols, none defines its own) and behaviourally (no `validant` string, no dangling
  reference, still well-formed XML, across charts, HTML, Markdown, and compliance model cards).
- Statistical-robustness layer for the SEALED spec-v2 gates so a gate passes on affirmative
  confidence-interval evidence (one-sided equivalence / TOST), never a point estimate. New CI
  variants: `disparate_impact_ratio_with_ci`, `fpr_parity_difference_with_ci`,
  `negative_predictive_value_difference_with_ci`, `conditional_demographic_disparity_with_ci`,
  `pricing_disparity_with_ci`, `integrated_calibration_index_with_ci`, `multicalibration_with_ci`.
  Custom-shape statistics (needing y_prob / strata / continuous controls, which
  `compute_metric_with_ci` cannot pass) get a CI via a new `bootstrap_over_index` helper that
  resamples ROW INDICES (stratified by group) and reuses the existing bootstrap / NaN handling.
  The interval widens with smaller n and feeds the three-state verdict (fair / unfair /
  insufficient_evidence). Validated to the engine bar with hand-derived GOLDEN values +
  cross-library reference parity (fairlearn demographic_parity_ratio, sklearn per-group roc_auc,
  statsmodels Logit calibration slope). Registered + exported top-level; public `__all__` +7.
- Continuous / decision-utility / integrity metrics completing the spec-v2 panel:
  `pricing_disparity` (residual continuous-outcome (APR / rate) disparity after controlling for
  legitimate risk factors, the lending co-sealed price metric binary metrics cannot express),
  `net_benefit_parity` (decision-curve net benefit across groups, the EU-healthcare "fair but
  clinically useless" guard; Vickers & Elkin 2006), `conditional_adverse_impact`
  (regression-controlled residual adverse impact, a hiring-US diagnostic), and registration of
  the existing `multivariate_proxy_leakage` (reconstruct-the-protected-attribute audit, the
  lending proxy-leakage integrity check) as a manifest capability. Public `__all__` grew by 3
  names (multivariate_proxy_leakage was already exported); api_surface snapshot + tests updated.
- Independence / sufficiency / validity metrics for the spec-v2 spine primaries:
  `disparate_impact_ratio` (the selection-rate RATIO / four-fifths statistic, the US-hiring
  and US-lending independence primary, kept distinct from the `demographic_parity_difference`
  band), `conditional_demographic_disparity` (size-weighted within-stratum selection-rate
  disparity, the CJEU objective-justification mirror the EU-hiring cell seals on;
  Wachter/Mittelstadt/Russell 2021), `negative_predictive_value_difference` (NPV parity, a
  criminal-justice sufficiency diagnostic), and `auroc_parity` (per-group discrimination gap,
  the EU-healthcare validity gate against levelling-down). Registered + exported top-level
  (manifest 165 -> 169); public `__all__` grew by 4 names (api_surface snapshot + tests added).
- Recalibration + subgroup-calibration metrics for the spec-v2 spine (the EU-healthcare
  profile seals on group multicalibration / the integrated calibration index, NOT bare
  bin-ECE which depends on an arbitrary grid): `calibration_in_the_large` and
  `calibration_slope` (the TRIPOD recalibration validity diagnostics, via a
  dependency-free IRLS Cox recalibration), `integrated_calibration_index` (grid-free ICI
  with a per-group disparity, Austin & Steyerberg 2019), and `multicalibration` (the
  worst-subgroup calibration violation over group x prediction-bin cells,
  Hebert-Johnson et al. 2018). Exported top-level + registered in the manifest (capability
  count 160 -> 164); public `__all__` grew by 6 names (4 functions + 2 result containers,
  snapshot in `tests/test_api_surface.py` updated).
- Four evaluation metrics the capability catalog referenced but the engine did not
  implement, closing the overclaims found in the knowledge-graph spine audit (a
  credential can no longer attest a metric that cannot be computed):
  `fpr_parity_difference` (predictive equality, the FPR leg of equalized odds),
  `fnr_parity_difference` (equals equal-opportunity by the FNR = 1 - TPR identity),
  `accuracy_parity_difference` and `worst_group_accuracy` (both documented as
  performance/robustness statistics, NOT group-fairness criteria). Exported
  top-level + registered in the manifest (capability count 156 -> 160); public
  `__all__` grew by 4 names (snapshot in `tests/test_api_surface.py` updated).
- The `FairnessAnalyzer` pass/fail verdict now derives from the confidence interval,
  not the point estimate: `MetricResult` gains a three-state `verdict`
  (`fair` / `unfair` / `insufficient_evidence`) and `is_fair` becomes the boolean
  alias `verdict == 'fair'`. A wide small-sample CI is no longer reported as a pass
  or a fail (previously `is_fair = abs(point) <= 0.1` discarded the CI).
- `predictive_parity_difference_with_ci`: a confidence-interval variant for the
  sufficiency metric ER-005, which previously shipped as a bare point estimate even
  though it is one leg of the impossibility trade-off (spine audit finding 14).
- SSRF egress guard (`vfairness.net.egress`): `validate_endpoint`, `guarded_post`,
  DNS-rebinding-safe `PinnedIPAdapter`, and `SSRFError`, wired into the LLM
  `api_proxy` so outbound assessment traffic cannot be pointed at loopback,
  private, link-local, or cloud-metadata (169.254.169.254) targets. Adds `net` as
  a public sub-package (snapshot in `tests/test_api_surface.py` updated). This
  security control had been built but never merged to `main`.
- Integrated five fairness-engine capability sets that had been built but never
  merged to `main` (they were stranded on the `xai-engine-capabilities` branch).
  All are API-importable and functionally verified; the preprocessing catalog
  also registers dispatch keys, so it appears in the capability manifest
  (capability count 150 -> 156). Public `__all__` grew by 10 names; the snapshot
  in `tests/test_api_surface.py` was updated in the same change.
  - Preprocessing catalog (`preprocessing.feature_engineering`):
    `SyntheticResampler` (SMOTE/ADASYN/Tomek), `PropensityScoreWeighter`,
    `InversePropensityWeighter`, `CounterfactualAugmenter`, plus
    `propensity_weights` and `counterfactual_augment`. New registry dispatch
    keys: `smote`, `adasyn`, `tomek`, `propensity_weighting`,
    `inverse_propensity`, `counterfactual_augment`.
  - Sequential drift detection (`operations.monitoring.sequential`):
    `page_hinkley`, `cusum_drift`, `sequential_fairness_drift`; plus
    `paired_metric_significance` in feature engineering.
  - Exposure-parity re-ranking (`post_processing.ranking`):
    `exposure_parity_rerank`, `exposure_parity_difference`,
    `get_ranking_group_metrics`.
  - Calibration decomposition (`post_processing.calibration.metrics`):
    `per_group_brier_decomposition`, `ece_confidence_intervals`,
    `sufficiency_test`, `cv_calibration_stability`.
  - Torch-free adversarial/baseline diagnostics (`in_processing`):
    `baseline_comparison_summary`, `sklearn_adversarial_debiasing`,
    `adversarial_convergence_diagnostics`.
- Lint gate (VB-LINT-1): `.github/workflows/quality.yml` runs `ruff check src
  tests` on every library change (blocking), and `ruff`/`mypy` are declared in
  the `dev` extra so CI, pre-commit, and local runs share one toolchain. The tree
  is now lint-clean under the E/F/I/N/W rule set: import sorting and dead imports
  fixed across the suite; a `tests/**` E402 per-file-ignore for the legitimate
  `pytest.importorskip` pattern; the serialized benchmark-provenance fields
  (`subsetSize`/`fullBenchmarkSize`/`provenanceNote`) carry a documented `N815`
  noqa; and four malformed `BLE001` noqa directives corrected. Also completed
  `tests/test_ranking.py::test_ndkl_top_k` with the top-k-vs-full assertion it
  documented but never checked.
- Type gate (VB-TYPE-1): `mypy src` is now BLOCKING in `quality.yml`. A full
  type-error burndown fixed all 500 mypy errors to zero across 82 modules with
  root-cause fixes; only ~9 targeted, justified `# type: ignore[code]` remain,
  all for genuine third-party stub gaps (e.g. torch's `nn.Module.forward`). The
  pass surfaced three real bugs:
  - `operations/pulse/orchestrator.py`: `subgroup_robustness_audit` was called
    with the wrong argument order, so it always raised, the error was swallowed,
    and the subgroup fairness-gerrymandering audit was silently dead. Fixed. This
    ACTIVATES the audit, so Pulse output changes; the full suite and Pulse tests
    stay green (confirm the Pulse Contract CI on this change).
  - `in_processing/wrappers/sklearn_wrappers.py`: `FairRegressor.fit` crashed on
    a list/Series `sample_weight`; it now coerces to ndarray (ndarray inputs are
    unchanged).
  - `evaluation/vfairness_metrics/discovery.py`: correlation-based proxy
    detection was a no-op (a list was passed where a single column name is
    required, so the call always raised and the error was swallowed). Now fixed:
    detection runs once per declared protected target and flags correlated
    columns as `proxy_candidate`, covered by `tests/test_column_roles_proxy.py`.
  Several result-type annotations were corrected to match real runtime contracts
  (e.g. `StatisticalDisparityResult.confidence_interval` widened to
  `Tuple[Optional[float], Optional[float]]`; various metric-result dicts to
  `Dict[str, Any]`).
- Release integrity: a clean-room wheel-install smoke gate (VB-REL-3). The
  release workflow builds the wheel, installs it into a fresh environment, and
  runs `scripts/wheel_smoke.py` (public-API import, metric, analyzer, report)
  from outside the source tree before any publish, so a packaging defect (missing
  data file, wrong entry point, unshipped subpackage, missing dependency) blocks
  the release instead of shipping. Publishing to PyPI now depends on it.
- Strict typing island (VB-TYPE-2): a set of foundational public modules and core
  helpers (`_bands`, `_deprecation`, `_manifest`, `_methodology`, `exceptions`,
  `result`, `streaming`, and the metric-core `_grouping` / `_validation`) is now
  held to `mypy --strict` via a per-module override, and `mypy src` enforces it.
  The island expands outward as more modules are cleaned.
- Coverage gates strengthened (VB-TEST): branch coverage is on (`branch = true`)
  and the CI floor was ratcheted 30 to 40 as the suite grew (~45% branch-inclusive
  as of 2026-08); a PR-only `diff-cover` job additionally requires the lines a
  pull request adds or changes to be at least 80% covered.
- Formatter adopted (VB-LINT-2): the whole `src` and `tests` tree is
  `ruff format`-clean (double quotes, space indent) and `ruff format --check` is
  enforced in CI. The one-time reformat commit is listed in
  `.git-blame-ignore-revs` so `git blame` skips it.
- Public exception hierarchy rooted at `VfairnessError` (`InvalidDataError`,
  `InsufficientDataError`, `ProtectedAttributeError`, `ConfigurationError`); each
  also subclasses the built-in it replaces, so existing `except ValueError`
  handlers keep working (VB-API-5).
- `assessment.insufficient_evidence_groups` on the classification and regression
  reports: strata excluded by the group-size gate are now surfaced as an explicit
  insufficient-evidence verdict instead of silently vanishing (VB-API-4).
- `py.typed` marker so downstream type checkers use the library's type hints
  (VB-API-1); a public API-surface snapshot test (VB-API-3).
- Deprecation helper `vfairness._deprecation.deprecated` and a documented policy
  (VB-API-2).
- Opt-in per-instance result cache: `FairnessAnalyzer(cache=True)` memoizes
  `compute_all_metrics()` and `get_report()` by their arguments (deep-copied on
  store and return, off by default), plus `clear_cache()` (VB-PERF-3).
- Chunked/streaming computation for large data: `vfairness.streaming`
  (`stream_group_counts`, `streaming_selection_rates`,
  `streaming_demographic_parity`) computes exact aggregations in fixed-size
  chunks, bit-identical to the whole-array result, so very large datasets can be
  processed in pieces (VB-PERF-2).
- Executable documentation: `docs/examples.md` snippets are now run in the test
  suite via `tests/test_docs_examples.py` (doctest), so a documented example that
  breaks against the real API fails the suite (VB-DOC-3).
- Methodology versioning: `vfairness._methodology.METHODOLOGY_VERSION` plus a
  `docs/METHODOLOGY.md` scaffold; every `FairnessAnalyzer.get_report()` now stamps
  `methodology_version` into the report, so a rating records the methodology that
  produced it independently of the code version. Methodology prose is authored
  separately (VB-DOC-1).
- Canonical module taxonomy: the public surface is 15 top-level sub-packages
  (6 pipeline + 8 specialized + net), each now declaring `__all__` (added to `mcp`),
  documented in the README and enforced by `tests/test_module_taxonomy.py`,
  resolving the old 6/8/9/11 module-count inconsistency (VB-PKG-3).
- Mutation testing (mutmut): `setup.cfg` config, a fast boundary runner
  (`tests/test_bands.py`), a weekly/on-demand CI workflow, and
  `docs/MUTATION_TESTING.md`. Baseline on `_bands.py` is 57/58 killed (98%),
  above the 80% target; the one survivor is a documented equivalent mutant
  (VB-TEST-9).
- New test suites: synthetic analytic oracle, property-based (Hypothesis),
  impossibility relationships, determinism, zero-telemetry, deserialization
  safety, insufficient-evidence, performance/scale, report snapshot, a core
  no-silent-swallow guard, and reference-library parity (VB-TEST-1/2/3/5/10,
  VB-PERF-1, VB-GOV-2, VB-TEST-4). See `docs/DIVERGENCES.md`.
- Packaging: Apache-2.0 `LICENSE` + `NOTICE`, single-source version, and an sdist
  allowlist that drops the source archive from ~256 MB to ~1 MB (VB-PKG-1/2).
- Beta programme materials: `docs/BETA.md` (exit criteria, how to join, the
  no-SLA / patronage stance; the beta version line was later revised from
  `0.9.0b1` to plain `0.1.0` + Beta classifier, 2026-08-22) and a structured
  "Beta feedback" GitHub issue template. Recruitment and the first publish are
  operator steps (VB-GOV-3).
- Governance and supply chain: `SECURITY.md`, `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, `CITATION.cff`, Dependabot, and CI for trusted publishing
  + provenance, bandit/pip-audit/CodeQL, SBOM, and OpenSSF Scorecard
  (VB-SEC-1/2/4/5/7/8, VB-REL-1/2, VB-GOV-1, VB-DOC-4).

### Fixed
- **False-PASS on unmeasurable spec-v2 gates (adversarial audit, 2026-08-16).** Four new sealed
  metrics collapsed an UNMEASURABLE result to the numeric "perfectly fair" value (0.0) instead of
  NaN, so the report's NaN -> `not_assessable` guard and the bootstrap NaN filter were both
  bypassed and a no-evidence case sealed as fair: (1) `multicalibration` returned `alpha = 0.0`
  ("perfectly multicalibrated") when NO (group x bin) cell met `min_cell` (zero calibration
  evidence) -> now NaN when no cell is evaluated; (2) `negative_predictive_value_difference`
  returned 0.0 with a deceptively tight `[0,0]` CI when a group's NPV was undefined -> now counts
  only groups with a DEFINED NPV and returns NaN when fewer than two remain; (3) `auroc_parity`
  returned 0.0 (a PASSED validity gate) when fewer than two groups had a computable AUROC, i.e.
  precisely when the model is uninformative for a group -> now NaN; (4) `conditional_demographic_
  disparity` weighted by `n_s / n_total` but dropped un-assessable strata WITHOUT renormalising,
  biasing the sealed EU-hiring primary toward "fair" in proportion to the un-assessable population
  -> now renormalises by the assessed-stratum weight, and returns NaN when no stratum is
  assessable. `test_metrics_degrade_gracefully_on_single_group` updated: a single protected group
  is insufficient_evidence (NaN), not perfect parity.
- `test_report_snapshot` skeleton reconciled with the spec-v2 report wiring: `thresholds_used` now
  correctly lists `auroc_parity`, `integrated_calibration_index`, and `multicalibration` (added to
  `classification_fairness_report` under the y_prob branch but omitted from the snapshot when they
  were wired, leaving the suite red on main).
- Undefined (NaN) metrics are now routed to `assessment.not_assessable_metrics`
  and excluded from the fairness score instead of being mis-scored as a FAIL
  (`_within(nan, t)` is False). Affects `r2_parity_difference` when a group has
  constant `y_true` (VB-EVAL-1) and the classification error-rate metrics when a
  group has no positive labels (undefined TPR); the classification assessment
  block gains a `not_assessable_metrics` field (the regression report already
  had it).
- `_bands.risk_band` / `drift_severity` now read the module's
  `RISK_BAND_THRESHOLDS` / `DRIFT_BAND_THRESHOLDS` constants instead of
  hardcoding the same numbers, so the band thresholds have a single source of
  truth as the module docstring promises (found by mutation testing).
- `rendering.engine._risk_label` now delegates to `_bands.risk_band`, so the SVG
  risk badge and the explainer text share one source of truth and cannot drift.
- `calibration_vs_error_parity`'s `conflict_exists` now reflects the MEASURED
  metrics (TPR/FPR/calibration-gap disparities) instead of base-rate disparity
  alone. A perfect predictor with unequal base rates no longer wrongly reports a
  conflict (the impossibility vanishes at perfect accuracy). Found by the deep audit.
- `vfairness.streaming` now excludes rows with a NaN prediction OR a missing
  sensitive value per chunk (matching the standard `missing_strategy='exclude'`)
  and rejects non-binary predictions, so the streamed result is truly identical
  to the whole-array API even with missing data. Found by the deep audit.
- De-flaked `test_llm.py::test_bootstrap_ci`: it now passes `random_state` to
  `bootstrap_ci` (which resamples with its own generator) instead of seeding the
  global NumPy RNG, which never reached the resampler and left the test
  intermittently failing when the CI bound landed on 1.0.

### Changed
- License moved from MIT to Apache-2.0 (copyright Glinz & Company GmbH) (VB-LIC-1).
- Supported Python raised to `>=3.11` per Scientific Python SPEC 0 (VB-PKG-6).

### Security
- The xai sidecar refuses to deserialize untrusted model payloads unless the
  caller explicitly opts in (`trust_input` / `VFAIRNESS_TRUST_MODEL_INPUT`),
  closing a remote-code-execution vector (VB-SEC-6).
- The metric core no longer swallows computation errors silently; an AST guard
  test enforces this across evaluation / in_processing / post_processing
  (VB-SEC-4).
- Second security-audit hardening (defence in depth, no known exploit): the MCP
  `load_dataframe` tool rejects remote `data_path` URLs (`http(s)`/`s3`/`gs`/
  `ftp`/...), so an agent-supplied path cannot become network egress or an
  SSRF/metadata fetch; the Pulse artifact download pins the URL scheme to `https`
  and caps the response size; and the deserialization-safety scan now resolves
  aliased imports (`from pickle import loads as X`) and additionally covers
  `marshal`, `pandas.read_pickle`, `jsonpickle`, and `shelve`, so an RCE-class
  loader cannot be reintroduced under an alias.
- Reduced sensitive data in error logs: the xai worker no longer logs the full
  pgmq message (owner / job payload), the Supabase writer no longer embeds the
  raw response repr (which could echo row data), and the LLM proxy logs the
  prompt length instead of a prompt prefix.
- CI least privilege: the parity, full-test, and pulse-contract workflows now
  declare `permissions: contents: read` instead of inheriting the default token
  scope.

## [0.0.9] - 2026-08-10

> **Internal only. Never published.** 0.0.9 and 0.0.8 were development cuts made
> before the project went public. Neither was uploaded to PyPI and neither was
> tagged, so there is nothing to install and nothing to diff against; the first
> version a user can obtain is 0.1.0. They are kept here because the work they
> record is real and is in the 0.1.0 artifact.

### Fixed (deep-audit Wave 5: the 96-finding tail, closing out the audit)
- **In-processing (12 + smoke coverage)**: `analyze_tradeoffs`/`compare_methods`
  reject regression instead of scoring it with classification accuracy;
  group calibrators pass unknown group ids through untouched (previously
  silently zeroed logits) and disclose the mismatch; `BetaCalibrator` is now
  real Kull et al. 2017 beta calibration, not a renamed Platt transform;
  `EqualizedOddsConstraint.signed_constraint_value` restores sign feedback for
  exponentiated-gradient updates; `GridSearch` predicts with the classifier it
  reports (no more silent accuracy-weighted ensemble mismatch); its
  `ThresholdOptimizer` searches thresholds jointly via coordinate descent and
  validates the final assignment; `nu` no longer cached across refits; loss
  warmup honors "no penalty before epoch N"; `IndividualFairnessLoss` returns
  zero (not NaN) for batch size 1; fairness losses raise the torch ImportError
  at construction; `create_fairness_loss` maps individual/counterfactual
  metrics to the real loss classes. New end-to-end smoke battery covers every
  public loss, constraint fit/predict path, and calibrator.
- **Statistics honesty (10)**: `fisher_exact_test` uses `scipy.stats.fisher_exact`
  (the silent chi-square degrade above n=200 and the p=1.0 small-cell fallback
  are gone); `minimum_detectable_effect` computes z from the requested
  alpha/power; Bayesian group CIs report the observed rate as the point
  estimate (posterior disclosed in metadata); constant-score selection matrices
  warn instead of marking 100% selected; `removal_curve_auc` clamped to [0,1];
  intersectional baselines computed over the same population as `total_n`;
  pass/fail threshold checks are float-representation safe; constant-target
  regression reports mark scale-relative metrics NOT_ASSESSABLE; the
  visualization band derives from the actual thresholds, not a hardcoded 0.1.
- **Explainer coherence (7)**: ECE card severity and "well calibrated" prose
  derive from one threshold set in `vfairness._bands`; report severities roll
  up method-comparison and per-scale drift cards; boundary values (DP exactly
  0.08) read consistently; the last 0.2/0.4/0.6/0.8 risk-scale remnant deleted.
- **Pulse + ops (12)**: Baron-Kenny step 4 actually tests the mediator
  coefficient (was hardcoded True); refusal findings count toward per-axis
  significance; zero-tolerance CI/CD thresholds display (falsy-zero bug);
  JUnit XML escapes special characters; monitoring alerts honor explicit 0.0;
  seasonal detection works for any period; crashed causal refuters are
  disclosed as unavailable instead of counted as refutations.
- **Reporting + post-processing (9)**: threshold simulation reports honest
  absolute change from a zero baseline; what-if slider aligned to the
  precomputed grid; "most frequently alerting metric" selected by alert count;
  ECE computed once per tradeoff sweep; `get_group_statistics` returns the
  documented dict.
- **Rendering robustness (14)**: hostile-input crashes (empty modules, None
  nests, stringified numbers, Infinity) either render or raise a clear
  ValueError naming the template instead of leaking ZeroDivision/Overflow
  errors; `apply_skin` no longer rewrites hex tokens inside visible text;
  fairness score 0 reads as high severity (falsy-zero bug); critical proxies
  get their own CRITICAL row; `intersectional_disparity` and
  `workflow_overview` templates registered so the render smoke suite covers
  all 45; adapter behaviour tests assert on-canvas verdict text.
- **Agents/llm/misc (13)**: `rag_bias` separates the disparity threshold from
  alpha; temporal drift detectors return turn numbers as documented; distinct
  unlabeled documents no longer collide; cyclic legal rule inheritance raises
  instead of recursing forever; advertised transformer scorer backends are now
  installable via the `llm-transformers` extra.
- **Test-suite hardening**: hand-derived golden confusion-matrix fixtures with
  a nonzero FPR gap (the old fixture could never catch a lost FPR branch);
  tautological tone/manifest assertions replaced with exact pins and an
  AST-level duplicate-key check; agent tests assert detection outcomes, not
  key presence; effect-size boundary pins at 0.2/0.5/0.8.
- Regression tests: eight new `tests/test_audit_wave5_*.py` files (225 tests).

### Fixed (deep-audit Wave 4 — 55 confirmed findings across eight subsystems)
- **Evaluation metrics (11)**: no more crash when all rows are excluded
  (graceful NaN interval + warning); NaN probabilities rejected; the
  effect size attached to equalized-odds/equal-opportunity now measures
  the TPR/FPR gap the metric reports (not the selection rate); reports
  and MetricResult are JSON-serializable; equal opportunity returns NaN
  with a warning (not a silent "fair" 0.0) when a group has no positive
  labels; silently dropped small groups are named in a warning across all
  five difference metrics; selection_rate_disparity_matrix now rejects
  unrecognized labels (no more Ja/Nein -> all-negative), rejects length
  mismatches (no silent truncation) and honors the requested Wilson
  confidence level; assert_fairness thresholds aligned with the report;
  pooled FPR baseline weighted by actual negatives.
- **Explainer bands (3)**: new canonical `vfairness._bands` module; the
  explainer and the SVG badge can no longer drift (a NaN-handling drift
  had already crept in and is now pinned by a cross-module test); drift
  severities aligned to the chart's 0.30/0.60 bands; validation issue
  severities mapped correctly (error -> high).
- **LLM scorers (5)**: judge failures no longer fabricate neutral
  {5,5,5,5} verdicts; dead sidecars expose a health flag and warn instead
  of silent zeros; depth score made monotonic; rubric prompts no longer
  contain literal {{...}}; placeholder-scorer warnings are lazy (no more
  import-time aborts under -W error).
- **Pulse (4)**: refusal-disparity text direction derived from the actual
  rates; proxy-outcome "confirmed p<0.05" now Bonferroni-corrected;
  labelFree consistent with primaryNeedsLabels; EU AI Act screen fires
  for EU member states.
- **Ops (9)**: evaluate_from_metrics performs the degradation check;
  per-intersection threshold overrides apply only to their intersection;
  class-imbalance check restricted to binary outcomes; drift windows
  split at len(reference) and MMD compares baseline vs current (not
  baseline vs concatenation); weekly degradation direction fixed for
  disparity metrics; adverse-action reasons capped at 4 with unique
  codes; "self-contained" report HTML embeds Plotly (works offline);
  alerts no longer double-penalize the health score.
- **Post-processing (7)**: calibration memoization keyed by arguments
  (strategy no longer ignored after the first call); intersectional
  calibrator keys collision-safe for values containing '_'; calibration
  metrics validate binary y_true (ECE can no longer exceed 1);
  is_well_calibrated is metric-aware (MCE/Brier thresholds); groups
  dropped below min_group_size are disclosed in the disparity result;
  probability-1.0 samples kept in the top ECE bin; failed reweighting
  methods disclosed in the result instead of print-and-forget.
- **Preprocessing (6)**: the outcome column is no longer scanned as its
  own proxy; too-few-samples proxy scans warn instead of silent
  emptiness; marginal representation applies min sample gating
  ("insufficient data", not confident findings from 3 rows); implicit
  US-census benchmark labeled and warned; OVERREPRESENTED severity
  reachable; categorical disparity CI computed on the resolved positive
  class column.
- **Rendering + XAI (10)**: no-data charts render a neutral state instead
  of a "High" disparity badge; on-canvas band labels derive from the
  displayed (rounded) value so text and number cannot contradict (both in
  adapters and in the chart explanation layer); ratio-metric breach logic
  un-inverted; robustness badge scores only supplied components; binary
  SHAP decomposition warns when extra groups are ignored; np.trapezoid
  guarded for numpy < 2; DiCE feasibility actually checks bounds and
  prediction errors propagate; Explanation.to_db_row writes the real
  scope.
- Regression tests: eight new `tests/test_audit_wave4_*.py` files
  (187 tests); full suite 1045 passed.

### Fixed (deep-audit Wave 3 — validation, robustness, routing, docs truth)
- **NaN sensitive-attribute rows no longer form phantom groups** in the
  intersectional DataFrame path; under `missing_strategy='exclude'` they are
  excluded (and counted), under `'error'` they raise.
- **`y_true` is now validated as binary for classification** (previously only
  `y_pred` was checked, so 1/2- or yes/no-encoded labels silently dropped
  rows from every TPR/FPR denominator).
- **Absent benchmark groups are flagged**: a group expected by the benchmark
  but entirely missing from the data is reported as maximally
  underrepresented (ratio 0.0, full deficit) instead of "adequate";
  benchmark proportions that do not sum to 1 are renormalised with a warning
  instead of producing phantom deficits.
- **Critical findings floor the overall bias-risk score** (1+ critical ->
  at least MEDIUM band, 3+ -> at least HIGH); previously three critical
  issues could average out to 0.225 and render a green MINIMAL badge.
- **Mediation NDE now adjusts for the same backdoor set as the total
  effect** (previously NIE = total - NDE mixed two adjustment sets, biasing
  proportion_mediated whenever confounders existed).
- **`StatisticalResult.is_significant` is False for NaN intervals**
  (NaN comparisons made uncomputable intervals read as "significant").
- **`PipelineTracker.identify_bias_source` ranks by signed contribution**
  (ranking by |contribution| named a strongly bias-REDUCING stage as the
  primary source of bias).
- **Deep-model XAI routing selects Integrated Gradients** (implemented)
  instead of the Phase-2 `shap.DeepExplainer`, which made every deep job
  fail at `get_explainer`.
- **`lundberg_fairness_decomposition` rejects unsupported metrics loudly**
  (it computes a between-group mean difference; label-conditioned metrics
  silently got mislabeled results before).
- **Intersectional heatmap `max_disparity` is the true max-min spread**
  (previously adjacent-cell scan diffs, understating non-adjacent extremes).
- **NaN risk scores render an N/A badge** (slate) instead of falling through
  to a green MINIMAL; XML-invalid control characters are stripped from
  rendered SVGs so one hostile string cannot break the whole document.
- **Frozen API surface restored**: `calibration_difference`,
  `r2_parity_difference`, `residual_bias` are importable from the top-level
  package as `docs/API_STABILITY.md` guarantees.
- Documentation examples corrected against the real APIs (README
  quickstarts, API_REFERENCE statistical sections, getting-started page,
  SVG demo notebook cell repairs).
- Regression tests in `tests/test_audit_wave3.py`, including boundary pins
  for the pulse tone machinery and the equalized-odds FPR branch.

### Fixed (deep-audit Wave 2 — numerics, false certificates, band consistency)
- **Bayesian credible intervals were numerically wrong** (the homegrown Beta
  PPF returned e.g. 0.9999 where the true 2.5% quantile is 0.0338, collapsing
  "95%" intervals to ~55% actual coverage); `_beta_ppf` now delegates to
  `scipy.stats.beta.ppf` (scipy is a core dependency), with the approximation
  kept only as a warned fallback. Empirical coverage restored (~0.95+).
- **Three of five reweighters crashed on every `fit()`**
  (RejectionOptionClassifier, CalibratedEqualizer, DistributionMatcher called
  their own guarded `predict`/`transform` before setting `is_fitted`); all
  five now fit, and unfitted use still raises.
- **`get_group_metrics_with_ci` returned NaN bounds for every large group**
  despite documenting bootstrap CIs; large groups now get closed-form Wilson
  score intervals (new `wilson_score_interval` in `_statistics`), and the
  small-sample docstrings state the actual behaviour.
- **Degenerate data no longer certifies fairness**: the classification report
  now carries `assessment.assessable` and an explicit "NOT ASSESSABLE"
  summary when fewer than two valid groups exist (previously 0 samples or a
  single group produced fairness_score 1.0, "5/5 metrics within thresholds").
- **Quantile-binned ECE/MCE reported 0.0 ("perfect") for constant
  probabilities** (all quantile edges collapsed, leaving zero bins); a
  single full bin is used instead, giving the correct |mean(y) - mean(p)|.
- **Explainer severity counts were always zero for Enum severities**
  (`str(Enum.MEMBER)` never matches 'high'/'warning'); a `_enum_str` unwrap
  fixes six count sites.
- **Bias-audit explanation now uses the badge's band scale everywhere**
  (severity, evaluation text, interpretation guide all on 0.25/0.50/0.75
  MINIMAL/LOW/MEDIUM/HIGH; previously a divergent 0.2/0.4/0.6/0.8 scale
  contradicted the badge for ~40% of scores).
- **Radar chart and detailed fairness report gave contradictory verdicts**
  for the same input (bands 0.7/0.4 vs 80/50); the radar now uses 0.8/0.5.
- Regression tests in `tests/test_audit_wave2.py`.

### Fixed (deep-audit Wave 1 — silently wrong results and crashes)
- **Threshold optimization crashed on every fit**: operator precedence in
  `_compute_performance_metrics` (`mask & mask * weights` binds `*` first);
  all optimizers now fit, and weighted confusion-matrix math is correct.
- **`find_feasible_thresholds` declared every threshold feasible under
  equalized_odds**; it now requires both TPR and FPR to fall inside the
  tolerance-widened cross-group overlap, mirroring the single-metric logic.
- **`FairRegressor` silently fitted an unconstrained model** for
  `error_parity` / `bounded_loss`; those now raise `NotImplementedError`
  instead of pretending to mitigate.
- **`ProjectedAdversarialLoss` trained its adversary in the wrong direction**
  (no reversal, no optimizer, `-adv_loss` penalty); rebuilt on a scaled
  gradient-reversal layer with a separate adversary optimizer and
  `update_adversary()`, mirroring `AdversarialDebiasingLoss`.
- **`compute_max_difference` returned the group pair in alphabetical order**,
  so `scan_fairness_violations` could swap privileged/disadvantaged labels;
  the pair is now ordered by value (higher first).
- **Ranking metrics flattened [0,1] relevance scores to position 0**
  (reporting perfect parity for arbitrarily unfair rankings); positions are
  now detected only for exact 0..n-1 permutations, scores are argsorted.
- **Multiple-testing correction used inverted pseudo p-values**
  (`min(1, value/threshold)`: unfair metrics capped at p=1.0, never
  significant). The classification report now runs real two-proportion
  z-tests on the extreme group pair per metric; the regression report
  refuses to fabricate p-values and says why.
- **CI/CD gate, monitor and pytest-plugin default metrics silently measured
  only the first two protected groups**; all three now report worst-case
  (max-min) gaps across every group.
- **Reporting health-score trend was biased toward "degrading"** (previous
  window's alert/drift components hardcoded to 100); the previous score now
  uses the same three real components.
- **Causal identification reported unconfounded effects as NOT identifiable**
  (empty backdoor set treated as failure); identifiability now follows the
  DoWhy estimand contents.
- **Temporal-drift overall severity** now takes the worst severity across
  attributes rather than the severity of the highest-PSI entry (a degenerate
  high-PSI "pass" could mask a genuine "critical").
- **Pulse binary verdict crashed when a small group's CI was None**; the CI
  and four-fifths clauses are now guarded like the non-binary path.
- **Experiment heterogeneity ANOVA ran on bootstrap replicate arrays**
  (inflating significance by ~n_boot); replaced with Cochran's Q on point
  effects and their bootstrap standard errors.
- **LLM counterfactual `is_significant` was decided by response word-count
  alone**; it now rank-sum-tests the same per-response metrics that drive the
  reported disparities (sentiment, toxicity, refusal, length).
- **SHAP adapters mixed class-1 attributions with class-0 base values**;
  attributions, base value, and prediction now come from one class.
- **`vfairness.mcp.server` raised SystemExit at import time** without the
  mcp extra (killing introspecting host processes); it now raises a
  catchable ImportError.
- **`compare_to_benchmark(visualize=True)` always raised KeyError**
  (self-referencing dict literal); fixed.
- **Packaging**: `requirements.txt` now includes the hard runtime deps
  `requests` and `scikit-learn` (a documented minimal install could not even
  import vfairness); the `mcp` extra is gated to Python >= 3.10 so the
  project locks again (`uv lock --check` passes); `uv.lock` regenerated.
- **Docs**: three API_REFERENCE examples that raised verbatim
  (MetricResult `ci_lower`/`ci_upper`, `discover_intersectional_groups`
  signature/keys, `WorkerLoop.from_env()`) now match the real APIs.
- Regression tests for all of the above in `tests/test_audit_wave1.py`.

### Added
- **Self-explaining, accessible SVGs** (`vfairness.rendering.explain`). Every
  rendered SVG now carries its own explanation automatically, wired at the
  `render_svg` choke point (so every adapter and `.to_svg()` gets it):
  - an **on-canvas explanation**, auto-generated when the caller passes no
    `explanation`, structured as concept -> how to read it -> the data-specific
    finding on this chart -> recommended action. `explanation=None` (now the
    default) auto-generates; `""` suppresses; a string is used verbatim.
  - an **accessible + machine-readable layer** on every render: `role="img"`, a
    `<title>`, a one-line `<desc>` ("what it shows + key finding + severity"),
    and a `<metadata>` JSON block with the structured explanation.
  The finding's severity is derived from the same data the chart's badge uses,
  so the explanation can never contradict the badge (fixes cases like "0.12
  (MEDIUM)" shown next to a MINIMAL badge). Curated per-chart content covers all
  ~46 templates (`CHART_META`); finders are exhaustively defensive and never
  raise. Also fixed `FairnessExplainer._explain_bias_audit` to label the score
  with its own risk band rather than the worst finding's severity.
  (`tests/test_explain.py` covers coverage, defensiveness, a11y and severity
  consistency.)
- **Blanco is the one SVG design language** (`vfairness.rendering.skins`).
  `render_svg` — and therefore every adapter and `.to_svg()` — applies Blanco by
  default, so all rendered SVGs (reports, charts, gallery) are Blanco with no
  extra step. Blanco ("The Silent Gallery", per
  `docs/architecture/blanco-theme.md`) is a single post-render transform over
  the rendered string: zero border-radius (sharp corners everywhere), editorial
  type (Plus Jakarta Sans body, JetBrains Mono for data), desaturated
  graphite/slate chrome, and colour reserved for the four semantic tones (pass,
  warn, info, neutral, with all reds/oranges/ambers unified to one terracotta
  hue). It never touches the ~45 templates or ~15 adapters. Public API:
  `apply_skin(svg)`, `list_skins()`, `SKINS`. (`tests/test_skins.py` covers it.)
- `scripts/regenerate_gallery_examples.py` — regenerates every gallery example
  from live computation (the real analysers on synthetic datasets, mirroring
  `notebooks/vfairness_0_svg_rendering_demo.ipynb`) with a Blanco leak check.

- Golden-file regression tests pinning exact values for the core classification,
  regression, and ranking metrics and the `FairnessAnalyzer` report
  (`tests/test_golden_metrics.py`).
- Render-smoke tests that drive `render_svg` for every registered SVG template
  and assert well-formed XML output with no unrendered Jinja tokens
  (`tests/test_rendering.py`).
- `vfairness.result.TaskResult`, a stdlib dataclass that formalizes the task
  handler result envelope (`schema_version`, `task_type`, `success`,
  `data`/`error`, optional `warnings`) with a backward-compatible `to_dict()`.
- Coverage measurement in CI (`--cov=vfairness`) with a ratcheting
  `--cov-fail-under` gate and `[tool.coverage.*]` configuration.

### Changed
- The SVG gallery renders every example in Blanco; the Original/Blanco skin
  switch and the parallel `img/svg-gallery/blanco/` mirror are removed, and the
  colored category-icon boxes were dropped from the section headers. The
  unused design-proposal SVGs were deleted.
- CI now runs the FULL test suite. The `fairness` marker matched zero tests, so
  `pytest -m fairness` selected nothing; the `-m fairness` filter was removed
  from both `.github/workflows/fairness-checks.yml` and
  `.gitlab-ci-fairness.yml`, and both install the extras the suite exercises.
- The CI/CD and Pulse task handlers build their result via `TaskResult.to_dict()`.
  The `success` / `data` / `error` semantics are unchanged; the envelope gains
  additive `schema_version` and `task_type` keys.

### Documentation
- Added this changelog and `docs/API_STABILITY.md` declaring the frozen public
  API surface, SemVer intent, and the one-minor-version `DeprecationWarning`
  policy.

## [0.0.8]

> **Internal only. Never published.** See the note on 0.0.9 above.

First consolidated pre-release. Establishes the ten-stage fairness pipeline and
the public API. (Previously labelled 0.1.0; regraded down to 0.0.x, because the
library was still in alpha and had not been published, so a 0.1.0 tag was
premature.)

### Added
- **Preprocessing** (`vfairness.preprocessing`): feature-engineering bias
  detection and dataset auditing.
- **In-Processing** (`vfairness.in_processing`): training-time fairness
  constraints, regularizers, and losses.
- **Post-Processing** (`vfairness.post_processing`): calibration, threshold
  optimization, and reweighting interventions.
- **Evaluation** (`vfairness.evaluation`): the core fairness metrics for
  classification, regression, and ranking; the unified `FairnessAnalyzer`
  interface; the `MetricResult` structured output; statistical validation
  (confidence intervals, effect sizes) and explanations.
- **Operations** (`vfairness.operations`): CI/CD gates (`ModelFairnessGate`,
  `FairnessReportCard`), the pytest plugin, data-quality validation, monitoring,
  reporting, experimentation, and the Pulse orchestrator.
- **Rendering** (`vfairness.rendering`): Jinja2-based SVG report generation with
  a template registry and per-report adapters.
- **LLM Fairness** (`vfairness.llm`): counterfactual prompt testing, standardized
  benchmarks (BBQ, BOLD, DecodingTrust), output analysis, and noise-floor
  estimation.
- **Agent Fairness** (`vfairness.agents`): correspondence testing, tool-bias
  auditing, RAG-bias analysis, and pipeline tracking.
- **Multi-Agent Fairness** (`vfairness.multi_agent`): compositionality analysis,
  groupthink detection, and emergent-bias measurement.
- **XAI / Explainability** (`vfairness.xai`): SHAP-family adapters, fairness
  decomposition with an identity guard, DiCE counterfactuals, and
  faithfulness / stability / adversarial diagnostics.
- Optional Model Context Protocol server (`vfairness.mcp`) exposing the fairness
  battery as MCP tools.

<!--
Version headings are deliberately plain text, not links. The repository carries
no tags yet, so every `.../compare/vX...vY` and `.../releases/tag/vX` URL that
used to sit here answered 404, including the one on the version being released.
Restore the link definitions in the same change that pushes the first tag, and
check each URL resolves before doing so.
-->
