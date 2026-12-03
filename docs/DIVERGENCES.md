# Intentional metric divergences from reference libraries

vfairness is corroborated against the established fairness libraries (fairlearn,
AIF360, Aequitas). Where a metric shares a definition, the numbers agree within
tolerance and this is checked in CI (`tests/test_reference_parity.py` and
`scripts/emit_parity_evidence.py`). Where definitions legitimately differ, the
difference is documented here and each metric is tested against its own intended
definition, never blindly against another library.

## Demographic parity difference

- fairlearn `demographic_parity_difference` is the difference between the largest
  and the smallest group selection rate across all groups (a max minus min
  spread, always non-negative).
- AIF360 `statistical_parity_difference` is `P(Y_hat=1 | unprivileged) - P(Y_hat=1 | privileged)`
  (a signed difference against a chosen reference group).
- vfairness `demographic_parity_difference` reports the max minus min spread, so
  it aligns with fairlearn. For exactly two groups all three coincide in
  magnitude; the parity test uses a two-group case where they must agree.

## Reference group choice

Some AIF360 metrics require a designated privileged group and report a signed
value relative to it. vfairness prefers reference-free spreads (max minus min)
by default, and offers explicit privileged/disadvantaged identification
separately (`identify_privileged_groups`). A signed, reference-relative value
and a reference-free spread are different questions; both are valid.

## Ratio vs difference

Several metrics exist in both a difference form (0 is fair) and a ratio form
(1 is fair, or the four-fifths 0.8 threshold in the US employment overlay).
vfairness exposes both where applicable and does not silently convert one to the
other. The four-fifths rule is applied only in the US employment legal overlay,
never baked into the jurisdiction-neutral metric.

## Small groups

vfairness returns an explicit insufficient-evidence verdict for groups below the
reliability threshold rather than silently dropping them or emitting a point
estimate; reference libraries generally return a number regardless of group size.
Compare like for like: exclude such groups before a direct numeric comparison.

## Conditional demographic disparity (CDD)

- The canonical CDD of Wachter, Mittelstadt and Russell (2021), as
  operationalized for example in AWS SageMaker Clarify, is composition based
  and signed: within each stratum it compares the protected group's share of
  the REJECTED pool to its share of the ACCEPTED pool
  (`DD_k = P(group=d | rejected, k) - P(group=d | accepted, k)`), then
  size-weights across strata, so the sign names which group is disadvantaged.
- vfairness `conditional_demographic_disparity` currently reports the
  size-weighted within-stratum maximum SELECTION-RATE gap across protected
  groups: an unsigned, reference-free spread measured within the same strata.
  The two statistics answer related but different questions and can diverge
  materially on the same data (a 50 percent relative difference was measured in
  the 2026-08-22 audit), so a margin calibrated on the CDD literature or a
  Clarify run does not transfer to this statistic one to one.
- STATUS (2026-08-22): recorded as an open definition decision, not silently
  aligned, because sealed assessment cells gate on the current statistic and a
  formula change alters sealed verdicts. Until it is resolved, treat the
  vfairness value as a within-stratum selection-rate spread, and do not compare
  it numerically against composition-based CDD implementations. The comparison
  that produced the 50 percent figure above was executed on 2026-08-22; that
  audit record is internal and is not published with the library.
- SETTLED (2026-11-22, G-19) by offering both under their own names rather than
  by changing the default: `conditional_demographic_disparity(...,
  definition="wachter_composition", focal_group=...)` returns the signed,
  composition-based statistic of the paper, and the default
  `definition="max_within_stratum_rate_gap"` keeps the statistic sealed cells
  gate on. `BiasDetector(legitimate_factors=...)` reports both, each labelled
  with its definition.
- WORKED EXAMPLE against aif360 (2026-11-29, pinned in
  `tests/test_hand_computed_oracles.py`). aif360 0.6.1 ships
  `aif360.sklearn.metrics.conditional_demographic_disparity`, and it is a third
  statistic, not the paper's: it takes the dataset-wide accepted and rejected
  pools, computes each group's share difference against them, and averages those
  over the groups weighted by group size. It names no focal group and does not
  condition within a stratum. On this table:

  | stratum | group | rows | selected |
  |---------|-------|------|----------|
  | k1      | A     | 4    | 3        |
  | k1      | B     | 4    | 1        |
  | k2      | A     | 2    | 2        |
  | k2      | B     | 6    | 3        |

  - vfairness default: within k1 the rate gap is 3/4 - 1/4 = 0.5, within k2
    2/2 - 3/6 = 0.5, pooled by stratum size: **0.5**.
  - vfairness `wachter_composition`, focal group B: k1 gives 3/4 - 1/4 = 0.5,
    k2 gives 3/3 - 3/5 = 0.4, pooled: **0.45** (and -0.45 for focal group A).
  - aif360, `prot_attr="g"`: DD_A = 1/7 - 5/9 and DD_B = 6/7 - 4/9 against the
    global pools (7 rejected, 9 accepted), (6 DD_A + 10 DD_B) / 16 = **0.1032**.
  - aif360, `prot_attr=["g", "k"]`: the four (group, stratum) cells against the
    same global pools, size-weighted: **0.0397**.

  Four numbers from four definitions on one table. Compare a vfairness CDD with
  an aif360 CDD only after checking which definition each side computes.

## Integrated Calibration Index (ICI)

- Austin and Steyerberg (2019) define ICI as the mean absolute difference between
  each prediction and a smoothed observed event rate, and estimate the smooth with
  loess.
- vfairness `integrated_calibration_index` estimates it with a Nadaraya-Watson
  Gaussian kernel (Silverman bandwidth, floored at 0.02), evaluated on a 101-point
  grid and interpolated back to each prediction. Against statsmodels `KernelReg`
  (local constant, Gaussian, same bandwidth, evaluated exactly at every
  prediction) it agrees within 1e-4, which is the grid; that comparison is a beta
  check B6 row in `tests/test_reference_parity_registry.py`.
- WORKED EXAMPLE, the two-group fixture of that file (1000 rows): vfairness
  0.13006, statsmodels Nadaraya-Watson 0.13010, a loess smooth (statsmodels
  `lowess`, frac 2/3, no robustness iterations) 0.11821. On the three-group
  fixture: 0.12621, 0.12625 and 0.11002. The smoother is part of the definition,
  so an ICI computed with loess and one computed here differ by about 0.01 on the
  same predictions and must not be compared numerically.
- The plug-in ICI above (`overall_ici`, `group_ici`, `ici_disparity`) is what the
  reference comparison checks. The between-group DISPARITY vfairness seals on is a
  different estimand that no reference library computes: `ici_disparity_debiased`,
  the gap of per-group ICIs with the smoother's noise removed (the calibration
  offset whose expected plug-in ICI, in closed form from the scores, equals the
  observed one). `integrated_calibration_index_with_ci` reports that debiased gap as
  its point estimate and bounds it; the plug-in gap travels in
  `metadata['plug_in_disparity']`, and that is the value the beta check B6 row
  compares. The two differ because a calibrated group's plug-in ICI is about 0.04 at
  300 rows and 0.09 at 60, so on the same predictions the plug-in gap can be far
  from the calibration gap. On the two-group fixture of the parity file (600 and
  400 rows) the plug-in group ICIs are 0.1238 and 0.1402, the noise floors 0.0285
  and 0.0344, the debiased ICIs 0.1203 and 0.1397, so the plug-in gap is 0.0164
  and the debiased gap 0.0195: the smaller group's larger noise floor had hidden
  part of the gap.

## Explainer adapters: settings that differ from the library's own defaults

The SHAP, LIME, Integrated Gradients, DiCE and Anchors adapters return exactly what
the wrapped library returns when it is called with the settings below (beta check
B6 rows, `tests/test_reference_parity_registry.py`). Called with its own defaults,
the library can give different numbers.

- Integrated Gradients: the baseline is the MEAN of the supplied background
  (captum's default is all zeros, used here only when no background is given).
  Worked example, the two-group fixture, a seeded 3-8-1 tanh network, instance
  `[0.412, 1.461, 1.0]`, background mean `[0.395, -0.029, 0.4]`: attributions
  `[0.0013, -0.0078, 0.1748]` with the mean baseline, `[0.0414, -0.0001, 0.3117]`
  with captum's zero baseline. Both are complete with respect to their own
  baseline; they answer "relative to what" differently.
- LIME: the explained label is the class the model PREDICTS for the instance, the
  neighbourhood seed is 7 (`seed=`), `discretize_continuous=True`, 1000 samples.
  For a binary model the weights toward class 0 are the negation of those toward
  class 1: on the same fixture, a row with predicted probability 0.301 has class 0
  weights `[-0.0104, -0.0236, 0.0033]` and class 1 weights `[0.0104, 0.0236,
  -0.0033]`. Read the sign against the label the explanation states.
- KernelSHAP: an estimator is explained through `predict_proba`, positive class,
  so the attributions are in probability units.
- TreeSHAP: without a background the tree's own path-dependent baseline; with one,
  shap's interventional mode over that background.
- LinearSHAP: the attributions are in the model's margin (log-odds) space.
- Anchors: anchor-exp draws from numpy's global random generator and takes no
  seed, so the same call can return a different coverage, precision or rule
  unless the caller seeds numpy first (measured on the three-group fixture: the
  rule `a <= 0.51` with coverage 0.7464 to 0.7636 across numpy seeds 0 to 5).
- DiCE: the `random` method, seed 7, four counterfactuals, `desired_class`
  `"opposite"`.
- Permutation importance (`FeatureAttributionExplainer.global_importance`):
  `importance` is the MAGNITUDE of the mean R^2 drop and `signed_value` the drop
  itself; sklearn's `importances_mean` is the signed drop.
