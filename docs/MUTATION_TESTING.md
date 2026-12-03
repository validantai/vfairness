# Mutation testing (VB-TEST-9)

Line and branch coverage tell you which code ran, not whether a test would
notice a wrong answer. For a fairness library, where a subtly wrong metric is
the worst failure, that distinction matters. Mutation testing deliberately
introduces small bugs (mutants) into the code and checks that the tests fail
(kill the mutant). A surviving mutant means a real test gap or an equivalent
mutant that cannot change behaviour.

We use [mutmut](https://mutmut.readthedocs.io/). Configuration is in
`setup.cfg` under `[mutmut]`.

## Running it

```bash
pip install "mutmut>=2,<3"
mutmut run          # mutate the configured scope, run the fast runner per mutant
mutmut results      # list survivors
mutmut show <id>    # see a specific surviving mutant
```

The configured scope is a small, pure module (`src/vfairness/_bands.py`) with a
fast, boundary-exhaustive runner (`tests/test_bands.py`) so a run finishes in
about a minute. Widen `paths_to_mutate` to cover more of the metric core, or
pass `--paths-to-mutate <path>`. Broader runs are slow: CI
(`.github/workflows/mutation.yml`) runs the configured scope weekly and a wider
path only when started by hand with one, never as a blocking gate.

## Baseline (2026-08-10)

Scope `src/vfairness/_bands.py`: **57 of 58 mutants killed (98%)**, above the
80% target for the metric core.

The single survivor is an equivalent mutant: the `except Exception: return True`
guard in `_is_nan` (an unreachable defensive fallback for objects whose `!=`
raises). It cannot be killed by a behaviour test without contriving such an
object, so it is documented rather than chased.

Mutation testing also surfaced a real issue while establishing this baseline:
`risk_band` and `drift_severity` hardcoded their thresholds instead of using the
module's `RISK_BAND_THRESHOLDS` / `DRIFT_BAND_THRESHOLDS` constants, so mutating
those "single source of truth" constants changed nothing. The functions now read
the constants, which both removes the dead-constant smell and kills those mutants.

## Beyond `_bands.py` (2026-11-30)

Four more modules were mutated on 2026-11-30 with mutmut 2.5.1's own operators,
restricted to the functions in each record's scope. The kill rate is over the
non-equivalent mutants, before and after the tests written against the survivors.

| Module | Non-equivalent mutants | Killed before | Killed after | Equivalent |
|---|---|---|---|---|
| `evaluation/vfairness_metrics/_statistics.py` | 729 | at least 61.5% | 100% | 36 |
| `evaluation/vfairness_metrics/_metric_direction.py` | 211 | 80.6% | 100% | 5 |
| `operations/cicd/gate.py` | 170 | 91.2% | 100% | 8 |
| `evaluation/vfairness_metrics/report.py` | 367 | 76.0% | 100% | 16 |

Each run is recorded, mutant by mutant, in `docs/audits/mutation-statistics.json`,
`mutation-metric-direction.json`, `mutation-cicd-gate.json` and
`mutation-report.json`, with every equivalent mutant and the reason it cannot
change behaviour. The new tests are `tests/test_mutation_cb04_*.py`.

- **`_statistics.py`: the before figure is a lower bound.** The before run stopped
  at the test files named for statistics; a mutant those did not kill was recorded
  as survived without trying the module's slower end-to-end tests. 730 mutants
  were non-equivalent before; one was removed by the fix below, leaving 729.
- **One defect found and fixed.** `fisher_exact_test`, in the fallback used when
  `scipy.stats` cannot be imported, answered 1.0 for a table with an expected cell
  below 1 (`[[1, 0], [100, 149]]`, exact p about 0.40). It now warns and returns NaN
  (could not check). A working installation never takes that path, because scipy is
  a hard dependency.
- **Mutants that only rewrite message text are not counted** (mutmut wraps a string
  in `XX..XX`); they are listed in each record under `prose_mutants_not_run`.

### What was not mutated

- `_statistics.py` (5,568 lines): the bootstrap and Bayesian intervals,
  `compute_metric_with_ci`, the rate-disparity interval builders, `cohens_d`,
  `cohens_h`, `risk_ratio`, `odds_ratio`, the power and detectability helpers,
  `sequential_fairness_test`, `empirical_likelihood_ci`,
  `simultaneous_disparity_bounds` and the beta and gamma special functions.
- `gate.py`: `ModelFairnessGate.evaluate` (about 780 lines, the data path that
  computes metrics and intervals before the same decision rules),
  `evaluate_hierarchical`, `evaluate_against_policy`, the markdown renderers and
  `FairnessReportCard`. The decision of `evaluate_from_metrics` and its helpers was
  mutated.
- `report.py`: `regression_fairness_report` and the console renderers
  (`print_report`, `_print_explanations_section`, `_wrap_text`).
  `classification_fairness_report` and every helper it grades through was mutated.
- `_metric_direction.py`: the enum and dataclass declarations and `BoundRole`,
  whose members a test pins.
- Everything else in the library outside these five modules.

### How it runs

The scheduled workflow (`.github/workflows/mutation.yml` in the development
repository: weekly, and on demand) still mutates only the `setup.cfg` scope,
`_bands.py`, and it never blocks: its step carries `continue-on-error`. The four
runs above were made once, outside that workflow, each mutant run against the
tests whose per-test coverage reaches its line; nothing re-measures them on a
schedule. The tests they added run with the suite on every change, so the
mutants they kill stay killed, but a later change to those modules is not
re-measured unless someone runs mutation testing on them again.

## Target

Ratchet toward >=80% mutation score on the core metric functions
(`evaluation`, `in_processing`, `post_processing`), the same way coverage
ratchets up. Triage each survivor: document equivalent mutants, add a test for
any real gap.
