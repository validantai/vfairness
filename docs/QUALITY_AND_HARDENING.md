# Quality and Hardening

## Where we are

<!-- BGL:readiness:start -->
**READY TO CUT A BETA.** 9 of 9 beta criteria pass; 0 block it. _Generated 2026-12-03 from `scripts/release_gate.py`._

| | Criterion | Measured now | Closes when |
| --- | --- | --- | --- |
| PASS | `B1` Every public code unit has been EXECUTED and its result recorded | 1788 of 1788 executed and recorded |  |
| PASS | `B1b` Every public code unit's examination state is PUBLISHED where it is described | 1788 of 1788 carry a published state |  |
| PASS | `B2` No open defect in code that returns a fairness number or verdict | 0 open (0 measuring, 0 unclassified) |  |
| PASS | `B2b` No open defect recorded by the second-round audit | 0 open of 59 recorded claims |  |
| PASS | `B2c` No defect recorded as still live by the test suite | 0 pinned open; 3 disclosed limitations, coverage measured and stated against a nominal 0.95, each with its assessed severity: bootstrap_ci.small_skewed_sample 0.893 to 0.917 (medium), bootstrap_ci.basic_rare_binary 0.892 (low), stratified_bootstrap_ci.rare_outcome_small_stratum 0.901 to 0.919 (medium), NonDeterminismAnalyzer.bootstrap_ci.heavy_tailed_spread 0.888 (medium) |  |
| PASS | `B3` Every remaining open defect carries an assessed severity | 0 non-measuring open, severity unassessed |  |
| PASS | `B5` Capability census complete and clear | see G5 |  |
| PASS | `B6` Same answer as an established library, where one exists | 56 of 56 agree; 54 have no outside reference |  |
| PASS | `B7` No invented number on broken data | 109 of 109 measuring capabilities pass; 0 fabricate, 0 over-refuse, 0 not covered |  |

<!-- BGL:readiness:end -->

How vfairness is tested, audited, secured, and hardened for its first public beta.

Two kinds of work go into that.

**Most of it is ordinary testing**, and there is a lot of it: over twenty thousand
tests across the metric, mitigation, LLM, XAI, monitoring, Pulse and rendering
paths. They check that the library does what it says.

**The rest is a hunt for one particular bug**, and it is the reason this page is
long. The bug happens when the library cannot work something out, quietly puts a
harmless-looking number in its place, and then presents that number as a result.
A `0.0` that reads as "no bias found", when what really happened is that nothing
could be measured at all.

Around those two sit a static type-checking burndown, a supply-chain and security
posture built into CI, and packaging and release-integrity checks. This page
inventories every measure, and each carries its internal issue id (`VB-*`) so it
maps back to the changelog. Both kinds of work are reported here with equal
weight, and so is everything still open.

The beta exit criteria are computed by `scripts/release_gate.py`. [BETA.md](BETA.md)
reports that gate rather than defining the bar. This page
is the detailed companion to both, and it is an inventory of what was built, not
a readiness verdict.

The guiding principle is honesty over optimism: the library should never
silently pass, silently drop a small group, or report a number it did not
actually compute.

## How a release happens

This page is the one place the whole picture lives: where the library stands, what
is still open, and how a version reaches a user. The step-by-step a maintainer
follows is in [Release Pipeline](RELEASE_PIPELINE.md); everything a reader needs to
judge the release is here.

**Nothing is uploaded from a laptop.** The only upload path is
`.github/workflows/release.yml`, triggered by pushing a `vX.Y.Z` tag, and it
publishes to PyPI only after a required human approval on the `pypi` environment.
There is no TestPyPI rehearsal: it was removed on 2026-08-28, so the gates below are
the only things standing between a tag and an immutable upload.

**Releases are cut only from the public repository `validantai/vfairness`**, and that
is enforced rather than documented. Every publishing job requires all three of a
pushed ref, a `v`-prefixed tag and that exact repository, so the copy of the workflow
in the private monorepo is structurally incapable of publishing. The event clause is
not redundant with the tag clause: a manual run can be aimed at a tag ref, and on the
ref clause alone it would reach the upload.

**Before the tag: the readiness gate.** `python scripts/release_gate.py` exits
non-zero while anything is open, and the table at the top of this page is generated
from it. It is not the test suite, and a failing criterion is not a failing test: the
suite passes. The gate measures how much of the surface has been adversarially
audited and how much nobody has examined. A release cut while it is red is a
decision, and it has to be a stated one.

**At release time, on the exact artifact:** the tag-versus-`__version__` assert,
`twine check`, `check-wheel-contents`, a CycloneDX SBOM of the built wheel and its
scope check, and a clean-room install smoke test. Build provenance attestations are
attached to the upload, requested explicitly on the publish step rather than left to
a default. The SBOM is published on the GitHub Release beside the wheel, so a
consumer can fetch it. Trusted Publishing (OIDC) means no long-lived PyPI token
exists to leak. `workflow_dispatch` is the dry run: it builds and smokes and cannot
publish, because both publishing jobs require a pushed tag.

**On every change, in the public repository:** `tests.yml` runs the full suite on
Python 3.11, 3.12 and 3.13 with the optional extras installed, branch coverage behind
an 88% floor, and `VFAIRNESS_REQUIRE_BACKENDS=1` so a missing backend fails by name
instead of skipping silently. `quality.yml` runs ruff and mypy blocking, plus
`diff-cover` at 80% on the lines a pull request changes. `security.yml` runs Bandit,
`pip-audit --strict` and CodeQL, which genuinely runs there because the repository is
public: its newest analysis of `main` is dated 2026-11-23, and on 2026-11-30 code
scanning listed 5 open alerts (four in test files, one in `operations/pulse/scoring.py`). `fairness-checks.yml` runs the suite with every extra and then exercises the
library's own `ModelFairnessGate` on synthetic data, which demonstrates the gate and
is not an assessment of the library; its second job resolves the lowest declared
dependency versions so a wrong floor fails there rather than on a user's machine.
`secret-scan.yml` runs gitleaks over the full history from a pinned binary, and
carries a positive control: it plants a secret the ruleset may not allowlist and fails
if gitleaks misses it, because a clean result from a broken scanner looks exactly like
a clean result from a working one. Verified 2026-11-30 with
`gh api repos/validantai/vfairness/actions/workflows`: the public repository runs exactly
those five plus `release.yml`, beside GitHub's own CodeQL default setup and dependency
graph. There is no OpenSSF Scorecard workflow there.

**None of them blocks a merge in the public repository.** Checked 2026-11-30 with
`gh api repos/validantai/vfairness/branches/main`: `main` there is not protected, it
requires no status checks, and `gh api repos/validantai/vfairness/rules/branches/main`
returns no rulesets. Code reaches it through the export from the development
repository, whose `main` is protected (see "Continuous enforcement" below).

## Why hardening this library costs more than building it

A Python function has to return something. There is no natural way to say "I do not
know" where a number is expected, `0.0` is the easiest thing to type, and it stops the
program crashing. Every neutral value this programme has removed was written by
somebody trying to be helpful.

![A cutaway technical plate of a ceiling smoke alarm. Smoke rises through the louvres
and into the sensing chamber, the alarm horn is silent, and the only saturated element
in the drawing is the pair of empty battery contacts. A small figure stands below,
unaware.](site/img/silent-failure-smoke-detector.png)

*Smoke in the chamber, a horn that will not sound, and nothing about the outside of the
device to tell you which of the two you have.*

**Think of a smoke detector.** Building one that beeps when you press the test button is
easy. The hard part is proving it beeps when there is real smoke, and that it does not
sit there silently when its battery is flat.

A fairness tool has the same shape. When it cannot measure bias and returns `0.0`, that
reads as "no bias found". So:

- the failure is **silent**: nothing crashes, and no error appears
- the failure always points the **reassuring** way
- **nobody reports it**, because a customer told "your AI is fine" is a happy customer

That combination is why these defects survived so long. A bug that produces a wrong
chart is reported in a day. A bug that produces a clean bill of health is never reported
at all.

### One function is one step to write and five to check

Writing a function is one step: make it work.

Checking one honestly is five:

1. **Build the situation where it cannot measure.** Often harder than the function
   itself, because it needs a fitted model, a report object, or a populated store.
2. **Run it** and look at what actually comes back.
3. **Judge whether that answer is honest.** This is the expensive step, and a machine
   cannot do it.
4. **Write a test** that locks the honest behaviour in.
5. **Deliberately break the code** to prove the test notices. A test that cannot fail
   looks exactly like a test that passed.

Multiplied across the public surface, that ratio is the whole of this page.

**Released as a beta.** `0.1.0` was published to PyPI on 2026-10-02, `0.2.0`
on 2026-10-26 and `0.3.0` on 2026-12-04, each from its tag on
`validantai/vfairness` by the release pipeline below. Each passed the beta gate;
none is the stable 1.0.

**And 1.0 is not ready yet.** The verdict below is generated on every docs build
rather than typed, because this is the paragraph a reader consults to decide whether
to publish, and it is the worst place in the repository for a stale number. The
previous version said "Run on 2026-09-25 ... four of the six beta criteria pass ...
B2, open defects: 63 ... B4: 215 grades". Within two days B2 had reached 0 and gone
back up on an audit, B4 had passed 500 and come back down, and B1 had failed and
passed again.

<!-- BGL:gate:start -->
_Generated 2026-12-03 by `scripts/release_gate.py`._

**Beta bar: READY.** 9 of 9 criteria pass.

| | Criterion | Measured | Verdict |
| --- | --- | --- | --- |
| B1 | Every public code unit has been EXECUTED and its result recorded | 1788 of 1788 executed and recorded | passes |
| B1b | Every public code unit's examination state is PUBLISHED where it is described | 1788 of 1788 carry a published state | passes |
| B2 | No open defect in code that returns a fairness number or verdict | 0 open (0 measuring, 0 unclassified) | passes |
| B2b | No open defect recorded by the second-round audit | 0 open of 59 recorded claims | passes |
| B2c | No defect recorded as still live by the test suite | 0 pinned open; 3 disclosed limitations, coverage measured and stated against a nominal 0.95, each with its assessed severity: bootstrap_ci.small_skewed_sample 0.893 to 0.917 (medium), bootstrap_ci.basic_rare_binary 0.892 (low), stratified_bootstrap_ci.rare_outcome_small_stratum 0.901 to 0.919 (medium), NonDeterminismAnalyzer.bootstrap_ci.heavy_tailed_spread 0.888 (medium) | passes |
| B3 | Every remaining open defect carries an assessed severity | 0 non-measuring open, severity unassessed | passes |
| B5 | Capability census complete and clear | see G5 | passes |
| B6 | Same answer as an established library, where one exists | 56 of 56 agree; 54 have no outside reference | passes |
| B7 | No invented number on broken data | 109 of 109 measuring capabilities pass; 0 fabricate, 0 over-refuse, 0 not covered | passes |

**Full release bar: NOT READY.** 4 of 5 criteria pass.

| | Criterion | Measured | Verdict |
| --- | --- | --- | --- |
| G1 | Every public code unit carries a grade | 1788 of 1788 | passes |
| G2 | Every grade was confirmed by an independent check | 146 unaudited | **fails** |
| G3 | No open defect anywhere in the public surface | 0 open; 3 disclosed limitations, coverage measured and stated against a nominal 0.95, each with its assessed severity: bootstrap_ci.small_skewed_sample 0.893 to 0.917 (medium), bootstrap_ci.basic_rare_binary 0.892 (low), stratified_bootstrap_ci.rare_outcome_small_stratum 0.901 to 0.919 (medium), NonDeterminismAnalyzer.bootstrap_ci.heavy_tailed_spread 0.888 (medium) | passes |
| G4 | Every open defect has an assessed severity | 0 unassessed; the 3 disclosed pins carry one for each limitation named: bootstrap_ci.small_skewed_sample medium, bootstrap_ci.basic_rare_binary low, stratified_bootstrap_ci.rare_outcome_small_stratum medium, NonDeterminismAnalyzer.bootstrap_ci.heavy_tailed_spread medium | passes |
| G5 | Capability census complete and clear | 0 open, 0 unproven | passes |

Reproduce with `python scripts/release_gate.py`. Every figure above is read from the recorded evidence, so a criterion cannot pass by assertion.
<!-- BGL:gate:end -->

## The second-round audit

<!-- BGL:second_round:start -->
The BGL5 fix wave was audited a **second time**, and that audit recorded **59 claims**. **59 are closed** and **0 are still open** (100% closed, as of 2026-12-03).

A claim is CLOSED when its defect is fixed and its test has been inverted into a pin, in the same commit. OPEN means the test still records the defective value the unit produces today, with the measurement in its docstring, so every open row below is reproducible rather than suspected.

| Batch | Subject | Recorded | Closed | Open |
| --- | --- | --- | --- | --- |
| `f01` | refusal scoring and the explainer's root predicate | 4 | 4 | 0 |
| `f02` | mitigation (label massager, residual transformer, suppressor, resampler, reweighting) and the DecodingTrust runners | 12 | 12 | 0 |
| `f03` | the CI/CD release gate and the fairness monitor | 8 | 8 | 0 |
| `f04` | XAI adversarial probes, threshold analysis and calibration | 13 | 13 | 0 |
| `f06` | compliance mapping, the signed test log and the report canvas | 11 | 11 | 0 |
| `f12` | data balancing, benchmark comparison, LIME and the task worker | 11 | 11 | 0 |
| **total** | | **59** | **59** | **0** |

The register is `docs/bgl6-audit-register.json`, generated by `scripts/bgl6_register.py` from the audit files, so this table cannot drift from them: each file declares which of its tests still record an open defect, and a name that is not a test in that file is refused.
<!-- BGL:second_round:end -->

**How to read B2 and B4 in particular.** B2 counts open defects in code that returns
a fairness number, a result, or a value nobody has classified. A defect counted there
is not necessarily a unit anybody has watched fabricate: the count also holds evidence
gaps, fixes an independent audit declined to certify, and units where the pins do not
cover enough input to call them proven. Those are different claims and the register in
`docs/audits/` says which each one is.

B4 counts grades that no independent examiner has attacked. **It rises when the
library gets better**, and that is the honest direction rather than a regression:
closing a defect produces a fix nobody has argued with, and reaching a unit for the
first time produces a grade nobody has argued with. The gate reports that instead of
netting it off against the progress, because a claim nobody checked is not a
measurement. The measured reason it matters is in the grading block further down: a
large minority of the grades that HAVE been attacked did not survive it.

**Every public code unit has been executed and its result recorded**, which is
criterion B1, and the count it compared is in the gate table above. That total is the
library's own size and it grows, so the claim is re-measured rather than restated:
reproduce it with `python scripts/release_gate.py`.

**How a unit counts as examined.** The gate takes the union of four sources, the
capability census, the grading waves, the three probes and the test suite, and names
any unit missing from it. It is a subset test, not a count: the sources are keyed by
qualified name and some of those names are re-export spellings the surface walk does
not count as units, so the union overshoots the total and a count comparison could
report PASS with real units unexamined.

**The evidence fails closed on the suite's own result.** The coverage record carries
the run's pass and fail counts and contributes nothing from a run that was not green,
because lines executed on the way to a failing assertion verified nothing.

**Line coverage cannot see every kind of unit, so the gap is measured.** A class body
runs once when its module is imported, before `pytest-cov` starts measuring, so no
assertion can put an enum's lines into a coverage report. That split is measured
separately, in a subprocess that starts coverage before the library is imported, and
recorded in `docs/suite-coverage.json` under `untouched_split`. It is deliberately
**not** fed to B1: running a class body is not recording a result. Of the units
coverage calls untouched, 132 as measured on 2026-09-25 and falling as the suite
grows, 43 execute nowhere and 89 are class bodies. The split lands exactly on the
class/function boundary, which is what makes it credible.

**The evidence behind each badge is checked, not taken on trust.** Every graded row
names a test file, and `scripts/verify_grade_attribution.py` runs each named file
under coverage and looks for the unit's body lines, because a row naming a test that
never executes the unit is a claim with nothing behind it. Across 415 graded rows it
confirms 348 by line coverage and reports 40 as blind, each with its reason: class
bodies, and bodies excluded by configuration. It reports zero rows whose named test
does not reach them.

**B1b is new, and it passes.** The beta tier's own definition has four clauses:
"nothing on the public surface is UNEXAMINED, nothing that can hand a user a false
clean bill is left open, everything still open is disclosed with a severity, and
**the documentation says which is which**". The fourth had no criterion until
2026-09-25, because until then there was no way to record a result for a unit
nobody had run. There is now, and every unit carries one, with guards that fail the
build if any published surface disagrees with the ledger. **The bar was not lowered
to achieve this**: B1 kept its strict verdict, and it failed until every unit had
actually been run.

Everything below describes measures that exist; this section is what the
measurement says about them.

**Read the unaudited count the right way: it went UP, from 39 to 112, on a day
when the library got better**, and it has gone up and down several times since, which
is why the live figure is generated rather than restated here. Every defect closed
adds a grade nobody has argued with yet, and every unit the probes reached for the
first time adds another. More evidence means more claims owing an independent check.
The gate reports that instead of netting it off against the progress, because a claim
nobody checked is not a measurement.

## Can I use this capability? One question, answered for every code unit

Everything else on this page is about what was BUILT to harden the library.
This section is the part a user acts on, and it is the only place that answers
the question per capability rather than per programme.

Every public function, class and method carries one of three states, and the
badge appears wherever the capability is described: in the API reference, in the
markdown API reference, in its own docstring, and in the full grid at
[/status/](https://vfairness.validant.ai/status/).

<!-- STATUS:summary:start -->
| State | Whole public surface | Share | Core |
| --- | ---: | ---: | ---: |
| **CHECKED** | 1788 | 100.0% | 1574 |
| **FIX PENDING** | 0 | 0.0% | 0 |
| **NOT CHECKED** | 0 | 0.0% | 0 |
| | **1788** | 100% | **1574** |

Assembled by `scripts/capability_status.py` from evidence dated 2026-09-11, 2026-09-18, 2026-09-25, 2026-09-27, 2026-09-29, 2026-09-30, 2026-10-01, 2026-10-24, 2026-11-02, 2026-11-04, 2026-11-05, 2026-11-11, 2026-11-13, 2026-11-16, 2026-11-20, 2026-11-21, 2026-11-22, 2026-11-23, 2026-11-24, 2026-11-25, 2026-11-28, 2026-11-29, 2026-11-30, 2026-12-01, 2026-12-03; the newest rows are 2026-12-03. **Core** is what the beta promises: every area this project publishes a guide or a product page for, plus the top-level namespace, which is Agent fairness testing, Bias detection, CI/CD gates, Explainability (XAI), Fairness metrics, In-processing mitigation, LLM fairness testing, Monitoring, Post-processing mitigation, Preprocessing mitigation, Report rendering, Reporting and Top level (1574 code units). The rest is preview: documented and usable, and not covered by the beta bar.
<!-- STATUS:summary:end -->

- **CHECKED** means graded and assessed: it was executed on healthy input and on
  input where the thing it measures does not exist, and if it was found inventing
  a value that was fixed. It is **not** a correctness certificate for the number
  it returns. Each row states its strength: held by a test, verified once today
  with no test, or producing no verdict that could be fabricated.
- **FIX PENDING** means graded and assessed, and a defect is still open. Do not
  rely on it in the beta. Each row says which of three kinds it is, and those
  cost very different things to close: a fabrication still open, a fix an
  independent audit refused, or evidence too narrow to call it proven.
- **NOT CHECKED** means nobody has established anything either way. It is the
  absence of a measurement, not a failed one, and each row says why: never
  executed, unreachable without a hand-built fixture, called in a way that told
  us nothing, or executed with the evidence still unjudged.

## What the beta covers, and what it does not

**The rule is what we told you to use.** If a page on this site walks a reader
into a capability, that capability is part of what the beta promises and has to be
examined before the beta calls itself ready. It is not a judgement about which
parts matter most; it is a reading of what has been advertised. The rule cuts both
ways: anything we are not prepared to examine has to stop being presented as ready.

<!-- BGL:scope_table:start -->
| Scope | Units | Checked | Fix pending | Not checked |
| --- | ---: | ---: | ---: | ---: |
| **Core**, what the beta promises | 1,574 | 1,574 | 0 | **0** |
| **Preview**, documented but not certified | 214 | 214 | 0 | **0** |
| _total_ | 1,788 | 1,788 | 0 | 0 |
<!-- BGL:scope_table:end -->

**In core:** the assessment path itself (fairness metrics, bias detection,
explainability); everything that hands a user a verdict (report rendering,
reporting, CI/CD gates, monitoring); every surface with a product page of its own
(LLM testing, agent testing, and the pre-processing, in-processing and
post-processing mitigation families); and the top-level namespace.

**In preview, each for a stated reason:** the validity axis, deliberately
unfinished until its reference set exists; the MCP tools, reached through another
program rather than by writing vfairness code; the experimentation, causal and
pulse operations; and the vision, networking and legal helpers, which are plumbing
with no user-facing entry point. Preview means documented and usable, and not
covered by the beta bar. It does not mean broken.

**What it takes to ship** is the core row of the table above: the units still
marked fix pending or not checked are the beta's remaining work and the honest size
of it. Every one is listed by name in the grid filtered to core. This sentence used to
type the figure (498 on 2026-09-25) and it went stale within days.

This boundary used to be three areas. It was drawn by functional area rather than
by what reaches a reader, and two things fell through it: report rendering, which
draws the verdict a user looks at and is the worst-covered area in the library,
and CI/CD gates, which write a pass or a fail into a pipeline. Both are advertised
on the getting-started and sample-assessment pages, and neither was core.

**Inside core sits the assessment path itself: fairness metrics, bias detection
and explainability.** In the ledger dated 2026-11-29 (`docs/capability-status.json`)
every unit on it has been examined and none carries an open defect. On 2026-09-25 the
same paragraph read 390 units, 251 examined and 139 never examined.

**Read that the right way.** Zero open defects in the core does not mean the core is
verified. It means that of the units somebody examined, none was found reporting a
value it had not measured, and a grade nobody independent has checked is still a
claim (see the grading block below). Each unit says which state it is in, and the
core path can be listed on its own at [status/?area=core](site/status/index.html).

That zero is the bar this beta was held to, and it is a scoped claim: the
mitigation families, the LLM and agent testing surfaces and the operations
tooling still carry open defects, every one of them disclosed in the grid.

The full contract, the matrix by area, and what still has to change:
[CAPABILITY_STATUS.md](CAPABILITY_STATUS.md). The ledger itself is
`docs/capability-status.json`, regenerated by `scripts/capability_status.py`,
and `--check` fails the build when any published surface disagrees with it.

## Beta Go-Live: capability proof status

**Read this before anything else on this page, and read its scope with it.**
Everything below describes what was *built* to harden the library. This section
says how much of it has been *proved*, capability by capability.

It covers the 215 registered capabilities, which resolve to 222 of the code units
on the public surface. Within that scope it is complete and clear. It is
**not** the number to trust for the library as a whole, and it was published as
though it were: for two days the status given for this library was "publishable,
the 215 capabilities have zero open defects", which was true and omitted the 95
open defects measured elsewhere on the surface. A claim scoped to the flattering
subset and presented as the whole is the defect this library exists to catch.

Every one of the 215 registered capabilities carries a Beta Go-Live batch saying
how far its honesty has actually been established: not whether it computes a
number, but whether it refuses to invent one when nothing is measurable.

<!-- BGL:summary:start -->
| Batch | Status | Capabilities | Share | What it means |
| --- | --- | ---: | ---: | --- |
| **BGL-A** | PROVEN | 215 | 100% | Refuses honestly when nothing is measurable, and a test holds it there. |
| **BGL-B** | SEMI-PROVEN | 0 | 0% | Refuses honestly today. Nothing stops that regressing. |
| **BGL-C** | UNPROVEN | 0 | 0% | Never executed on degenerate input. Honesty unknown. |
| **BGL-D** | DEFECT OPEN | 0 | 0% | Proved to report a number nobody measured. Fix pending. |
| | **Total** | **215** | 100% | |

The census of 2026-09-11 (commit `8559dda`) reproduced **157 defects** at the public API across the capabilities in the census. **As of 2026-11-29, 0 remain open** across 0 capabilities. Estimated remediation **0 engineer-hours**. Every count on this page is the state at 2026-11-29, not at the census.

**Stage 1 closed on 2026-09-11**: 27 critical findings fixed across 25 capabilities, every one re-checked by an independent agent told to refute it (fix real, pin able to fail, no over-correction). The audit itself found 3 further defects, which are fixed too. The counts above already reflect that.

**Stage 2 closed on 2026-09-17**: 100 findings fixed, of which 86 held under an independent audit told to refute them, clearing 86 capabilities. Suite 9154 passed, 0 failed. The fixes the audit REJECTED are still counted as open defects above, including several since repaired by hand: an unaudited fix is a claim, and this page counts measurements. The number understates progress on purpose.
<!-- BGL:summary:end -->

<!-- BGL:scope:start -->
**Scope of the 215.** The table above grades the 215 rows of the
capability census, which is not the whole exported surface. Measured at
render time:

| Exported callables | Count | Graded |
| --- | ---: | --- |
| Carry a proof batch | 215 | yes, one of BGL-A/B/C/D above |
| Plain functions with no batch | 99 | **no grade at all** |
| Classes with no batch | 123 | no grade; mostly result containers, configs and exceptions |

Those **99 functions were never executed on degenerate input by this
census**. They are NOT BGL-C: BGL-C is a measured statement about a capability
that was in scope and not reached, whereas these were never in scope. Nothing
on this page says anything about whether they refuse honestly, and a reader
who took the 100% above as covering the library would have been misled.

Grading them is the next census wave, not part of this one.

<details><summary>The ungraded exported functions</summary>

- `analyze_calibration_fairness_tradeoff`
- `analyze_intersectional_correlations`
- `apply_multiple_testing_correction`
- `assert_fairness`
- `assign_clusters`
- `attribute_historical_pattern`
- `auto_log_fairness`
- `bayesian_difference_ci`
- `bayesian_mean_ci`
- `benjamini_yekutieli_correction`
- `branding_enabled`
- `calibration_vs_error_parity`
- `check_fairness_config`
- `classify_column_roles`
- `cohens_d`
- `compare_to_benchmark`
- `compute_constraint_violation`
- `compute_disparity_effect_sizes`
- `compute_pareto_frontier`
- `compute_proxy_correlations`
- `compute_regression_effect_sizes`
- `compute_robust_metrics`
- `contingency_test`
- `create_calibration_dashboard`
- `create_factorial_design`
- `create_fairness_callback`
- `create_fairness_dashboard`
- `detect_specification_bias`
- `detect_temporal_drift`
- `differential_prediction`
- `disparity_decomposition`
- `domain_historical_context`
- `empirical_likelihood_ci`
- `explain_fairness_report`
- `exposure_parity_rerank`
- `fairness_test`
- `feature_dif`
- `get_available_styles`
- `get_group_metrics_with_ci`
- `get_group_rankings`
- `get_palettes`
- `get_ranking_group_metrics`
- `group_reliability`
- `identify_feature_proxies`
- `identify_proxy_features`
- `impossibility_diagnostics`
- `interpret_effect_size`
- `label_choice_test`
- `legitimate_factor_gap`
- `log_fairness_to_mlflow`
- `log_fairness_to_wandb`
- `mae_parity_difference_with_ci`
- `make_fair_classifier`
- `make_fair_regressor`
- `mean_prediction_difference_with_ci`
- `mitigation_pareto`
- `mmd_gaussian`
- `odds_ratio`
- `outcome_test`
- `parametrize_fairness`
- `permutation_test_demographic_parity`
- `permutation_test_equal_opportunity`
- `plot_calibration_comparison`
- `plot_calibration_disparity`
- `plot_confidence_intervals`
- `plot_effect_sizes`
- `plot_fairness_metrics`
- `plot_fairness_report`
- `plot_group_calibration`
- `plot_group_comparison`
- `plot_group_disparity_heatmap`
- `plot_metrics_radar`
- `plot_reliability_diagram`
- `plot_tradeoff_curve`
- `preview_palette`
- `print_explanations`
- `print_report`
- `propensity_weights`
- `rank_fairness_issues`
- `recommend_calibration_strategy`
- `regression_fairness_report`
- `reliability_tier`
- `require_checked`
- `risk_ratio`
- `rmse_parity_difference_with_ci`
- `robust_fairness_comparison`
- `run_disparity_tests`
- `save_fairness_plots`
- `select_method`
- `selection_rate_disparity_matrix`
- `sequential_fairness_test`
- `set_branding`
- `simulate_threshold_change`
- `simultaneous_disparity_bounds`
- `status`
- `stratified_bootstrap_ci`
- `stratified_disparity`
- `stratified_disparity_screen`
- `test_equalized_odds_chi_square`

</details>
<!-- BGL:scope:end -->

**What has happened to that scope since.** The generated block above describes
the census as it stood: the functions and classes it lists were outside its scope,
not cleared by it. They have not been left there. A separate
surface-grading campaign has graded a large part of the remainder under a
five-state method, and `scripts/surface_probe.py` has mechanically executed the
rest on nine input worlds. Neither belongs to this census and neither is added to
its totals, because they measure different things by different methods. The
current state of that campaign is generated below rather than typed here.

The figures in this paragraph used to be typed by hand and they rotted: the file
said "420 code units", "95 defect open" and "124 of 410 audited grades
overturned" for nine days and four waves after each of those stopped being true,
in a document whose subject is values that read as measurements and are not. The
dated sentences that follow are kept as history, which is what a date is for; the
live numbers are in the generated block. As of 2026-09-18 the campaign held 209
proven, 22 semi-proven, 94 not-a-measurement and 95 defect open, with 124 of 410
audited grades overturned when an independent agent was told to refute them. As
of 2026-09-25 it stood at 64 defect open, none of them an observed fabrication.
The 100% above is 100% of the 215.

<!-- BGL:grading:start -->
_Generated from the grading evidence. Newest wave: 2026-12-03._

| State | Count |
| --- | --: |
| Proven | 1345 |
| Semi-Proven | 2 |
| Not A Measurement | 271 |
| Defect Open | 0 |
| Unproven | 0 |
| **Graded, total** | **1618** |

| How settled the grades are | Count |
| --- | --: |
| Current grade independently checked | 1472 |
| **No independent check yet** | **146** |
| Overturned on audit, ever | 672 |
| ... of which the row was later re-graded | 630 |
| Caught fabricating, by execution | 673 |
| A fix recorded against the unit | 835 |

Every wave, unmerged, so the least-checked wave is visible rather than
averaged away. A unit graded twice appears in both rows, which is why
these do not sum to the totals above:

| Wave | Date | Graded | Caught fabricating | Fixed | Pin sabotaged | Audited | Overturned |
| --- | --- | --: | --: | --: | --: | --: | --: |
| wave1, wave2 | 2026-09-18 | 419 | 138 | 156 | 1 | 409 of 419 | 123 |
| wave3 | 2026-09-25 | 73 | 19 | 20 | 73 | **none** | not checked |
| wave4 | 2026-09-25 | 95 | 6 | 6 | 53 | **none** | not checked |
| wave5 | 2026-09-25 | 26 | 1 | 1 | 26 | **none** | not checked |
| bgl3 | 2026-09-27 | 341 | 178 | 183 | 341 | **none** | not checked |
| bgl4 | 2026-09-27 | 551 | 200 | 115 | 321 | 514 of 551 | 179 |
| bgl5 | 2026-09-27 | 192 | 192 | 192 | 192 | 1 of 192 | 1 |
| bgl4 | 2026-09-29 | 60 | 60 | 43 | 43 | 60 of 60 | 23 |
| bgl5 | 2026-09-29 | 19 | 19 | 19 | 19 | **none** | not checked |
| bgl4 | 2026-09-29 | 65 | 41 | 23 | 23 | 65 of 65 | 35 |
| bgl5 | 2026-09-29 | 27 | 27 | 27 | 27 | **none** | not checked |
| bgl4 | 2026-09-30 | 83 | 83 | 24 | 24 | 83 of 83 | 65 |
| bgl5 | 2026-09-30 | 76 | 76 | 76 | 76 | **none** | not checked |
| bgl5 | 2026-09-30 | 1 | 0 | 1 | 1 | **none** | not checked |
| grade-1 | 2026-09-30 | 481 | 0 | 0 | 481 | **none** | not checked |
| grade-1 | 2026-10-01 | 6 | 0 | 0 | 6 | **none** | not checked |
| grade-1 | 2026-10-24 | 19 | 0 | 0 | 19 | **none** | not checked |
| grade-1 | 2026-11-02 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-04 | 2 | 0 | 0 | 2 | **none** | not checked |
| grade-1 | 2026-11-04 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-04 | 7 | 0 | 0 | 7 | **none** | not checked |
| grade-1 | 2026-11-05 | 6 | 0 | 0 | 6 | **none** | not checked |
| grade-1 | 2026-11-05 | 4 | 0 | 0 | 4 | **none** | not checked |
| grade-1 | 2026-11-11 | 4 | 0 | 0 | 4 | **none** | not checked |
| grade-1 | 2026-11-11 | 2 | 0 | 0 | 2 | **none** | not checked |
| grade-1 | 2026-11-13 | 3 | 0 | 0 | 3 | **none** | not checked |
| grade-1 | 2026-11-13 | 3 | 0 | 0 | 3 | **none** | not checked |
| grade-1 | 2026-11-16 | 9 | 0 | 0 | 9 | **none** | not checked |
| grade-1 | 2026-11-20 | 3 | 0 | 0 | 3 | **none** | not checked |
| grade-1 | 2026-11-21 | 3 | 0 | 0 | 3 | **none** | not checked |
| grade-1 | 2026-11-22 | 3 | 0 | 0 | 3 | **none** | not checked |
| grade-1 | 2026-11-22 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-22 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-22 | 3 | 0 | 0 | 3 | **none** | not checked |
| grade-1 | 2026-11-23 | 5 | 0 | 0 | 5 | **none** | not checked |
| grade-1 | 2026-11-23 | 7 | 0 | 0 | 7 | **none** | not checked |
| grade-1 | 2026-11-23 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-23 | 4 | 0 | 0 | 4 | **none** | not checked |
| grade-1 | 2026-11-23 | 7 | 0 | 0 | 7 | **none** | not checked |
| grade-1 | 2026-11-23 | 4 | 0 | 0 | 4 | **none** | not checked |
| grade-1 | 2026-11-23 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-23 | 4 | 0 | 0 | 4 | **none** | not checked |
| grade-1 | 2026-11-23 | 4 | 0 | 0 | 4 | **none** | not checked |
| grade-1 | 2026-11-23 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-23 | 4 | 0 | 0 | 4 | **none** | not checked |
| grade-1 | 2026-11-23 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-24 | 2 | 0 | 0 | 2 | **none** | not checked |
| grade-1 | 2026-11-24 | 6 | 0 | 0 | 6 | **none** | not checked |
| grade-1 | 2026-11-24 | 2 | 0 | 0 | 2 | **none** | not checked |
| grade-1 | 2026-11-24 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-24 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-24 | 6 | 0 | 0 | 6 | **none** | not checked |
| grade-1 | 2026-11-24 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-24 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-25 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-25 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-25 | 2 | 0 | 0 | 2 | **none** | not checked |
| grade-1 | 2026-11-25 | 6 | 0 | 0 | 6 | **none** | not checked |
| grade-1 | 2026-11-25 | 6 | 0 | 0 | 6 | **none** | not checked |
| grade-1 | 2026-11-25 | 13 | 0 | 0 | 13 | **none** | not checked |
| grade-1 | 2026-11-25 | 2 | 0 | 0 | 2 | **none** | not checked |
| grade-1 | 2026-11-25 | 1 | 0 | 0 | 1 | **none** | not checked |
| grade-1 | 2026-11-25 | 2 | 0 | 0 | 2 | **none** | not checked |
| grade-1 | 2026-11-28 | 5 | 0 | 0 | 5 | **none** | not checked |
| grade-1 | 2026-11-28 | 33 | 3 | 3 | 33 | **none** | not checked |
| p3-s2 | 2026-11-28 | 32 | 4 | 4 | 32 | **none** | not checked |
| bgl4 | 2026-11-29 | 201 | 101 | 8 | 95 | 201 of 201 | 168 |
| bgl4 | 2026-11-29 | 203 | 141 | 3 | 44 | 203 of 203 | 180 |
| fix-1 | 2026-11-29 | 7 | 0 | 6 | 7 | **none** | not checked |
| fix-1 | 2026-11-29 | 16 | 3 | 5 | 16 | **none** | not checked |
| fix-1 | 2026-11-29 | 13 | 9 | 10 | 13 | **none** | not checked |
| fix-1 | 2026-11-29 | 16 | 16 | 16 | 16 | **none** | not checked |
| fix-1 | 2026-11-29 | 7 | 5 | 7 | 7 | **none** | not checked |
| fix-1 | 2026-11-29 | 37 | 16 | 20 | 37 | **none** | not checked |
| fix-1 | 2026-11-29 | 32 | 13 | 15 | 32 | **none** | not checked |
| fix-1 | 2026-11-29 | 20 | 20 | 20 | 20 | **none** | not checked |
| fix-1 | 2026-11-29 | 13 | 11 | 12 | 13 | **none** | not checked |
| fix-1 | 2026-11-29 | 10 | 7 | 10 | 10 | **none** | not checked |
| fix-1 | 2026-11-29 | 17 | 12 | 15 | 17 | **none** | not checked |
| fix-1 | 2026-11-29 | 13 | 11 | 11 | 13 | **none** | not checked |
| fix-1 | 2026-11-29 | 26 | 21 | 26 | 26 | **none** | not checked |
| fix-1 | 2026-11-29 | 16 | 15 | 16 | 16 | **none** | not checked |
| fix-1 | 2026-11-29 | 24 | 17 | 23 | 24 | **none** | not checked |
| fix-1 | 2026-11-29 | 26 | 17 | 20 | 26 | **none** | not checked |
| fix-1 | 2026-11-29 | 21 | 19 | 19 | 21 | **none** | not checked |
| fix-1 | 2026-11-29 | 10 | 9 | 10 | 10 | **none** | not checked |
| fix-1 | 2026-11-29 | 14 | 9 | 14 | 14 | **none** | not checked |
| fix-1 | 2026-11-29 | 17 | 7 | 9 | 17 | **none** | not checked |
| fix-1 | 2026-11-29 | 12 | 10 | 12 | 12 | **none** | not checked |
| fix-1 | 2026-11-29 | 15 | 8 | 11 | 15 | **none** | not checked |
| fix-1 | 2026-11-29 | 12 | 7 | 12 | 12 | **none** | not checked |
| fix-1 | 2026-11-29 | 13 | 8 | 13 | 13 | **none** | not checked |
| fix-1 | 2026-11-29 | 14 | 7 | 14 | 14 | **none** | not checked |
| fix-1 | 2026-11-29 | 9 | 7 | 9 | 9 | **none** | not checked |
| fix-1 | 2026-11-29 | 4 | 4 | 4 | 4 | **none** | not checked |
| fix-1 | 2026-11-29 | 4 | 4 | 4 | 4 | **none** | not checked |
| fix-1 | 2026-11-29 | 2 | 2 | 2 | 2 | **none** | not checked |
| grade-1 | 2026-11-29 | 12 | 0 | 0 | 12 | **none** | not checked |
| ici-bound | 2026-11-29 | 4 | 0 | 4 | 4 | **none** | not checked |
| grade-1 | 2026-11-29 | 10 | 3 | 4 | 10 | **none** | not checked |
| p4-references | 2026-11-29 | 1 | 0 | 1 | 1 | **none** | not checked |
| p4-validity-2 | 2026-11-29 | 11 | 4 | 9 | 11 | **none** | not checked |
| p4-validity | 2026-11-29 | 10 | 4 | 10 | 10 | **none** | not checked |
| b1-recheck | 2026-11-30 | 43 | 16 | 16 | 43 | 37 of 43 | 10 |
| b2c-round2 | 2026-11-30 | 3 | 0 | 3 | 3 | **none** | not checked |
| b2c | 2026-11-30 | 3 | 1 | 3 | 3 | **none** | not checked |
| fix-1 | 2026-11-30 | 19 | 16 | 17 | 19 | **none** | not checked |
| fix-1 | 2026-11-30 | 5 | 3 | 4 | 5 | **none** | not checked |
| fix-1 | 2026-11-30 | 19 | 10 | 13 | 19 | **none** | not checked |
| fix-1 | 2026-11-30 | 14 | 14 | 14 | 14 | **none** | not checked |
| fix-1 | 2026-11-30 | 13 | 7 | 13 | 13 | **none** | not checked |
| fix-1 | 2026-11-30 | 13 | 8 | 10 | 13 | **none** | not checked |
| fix-1 | 2026-11-30 | 20 | 11 | 17 | 20 | **none** | not checked |
| fix-1 | 2026-11-30 | 3 | 3 | 3 | 3 | **none** | not checked |
| G2 | 2026-12-01 | 57 | 10 | 16 | 44 | 57 of 57 | 13 |
| G2 | 2026-12-01 | 55 | 10 | 11 | 39 | 55 of 55 | 16 |
| G2 | 2026-12-01 | 24 | 4 | 6 | 12 | 24 of 24 | 12 |
| G2 | 2026-12-01 | 56 | 5 | 12 | 47 | 56 of 56 | 9 |
| G2 | 2026-12-01 | 36 | 5 | 6 | 22 | 36 of 36 | 14 |
| G2 | 2026-12-01 | 39 | 9 | 10 | 22 | 39 of 39 | 17 |
| G2 | 2026-12-01 | 40 | 2 | 8 | 26 | 40 of 40 | 14 |
| G2 | 2026-12-01 | 61 | 27 | 28 | 54 | 61 of 61 | 7 |
| G2 | 2026-12-01 | 47 | 9 | 8 | 23 | 47 of 47 | 24 |
| G2 | 2026-12-01 | 60 | 5 | 6 | 25 | 60 of 60 | 35 |
| G2 | 2026-12-01 | 65 | 8 | 16 | 57 | 65 of 65 | 8 |
| G2 | 2026-12-01 | 61 | 19 | 29 | 53 | 61 of 61 | 8 |
| G2 | 2026-12-01 | 66 | 28 | 31 | 54 | 66 of 66 | 13 |
| G2 | 2026-12-01 | 68 | 43 | 36 | 54 | 68 of 68 | 14 |
| G2 | 2026-12-01 | 70 | 37 | 25 | 54 | 70 of 70 | 16 |
| G2 | 2026-12-01 | 23 | 8 | 11 | 16 | 23 of 23 | 7 |
| G2-fix | 2026-12-01 | 16 | 14 | 14 | 16 | **none** | not checked |
| G2-fix | 2026-12-01 | 21 | 15 | 21 | 21 | **none** | not checked |
| G2-fix | 2026-12-01 | 16 | 15 | 16 | 16 | **none** | not checked |
| G2-fix | 2026-12-01 | 15 | 8 | 15 | 15 | **none** | not checked |
| G2-fix | 2026-12-01 | 1 | 1 | 1 | 1 | **none** | not checked |
| G2-fix | 2026-12-01 | 15 | 7 | 9 | 15 | 3 of 15 | 0 |
| G2-fix | 2026-12-01 | 21 | 15 | 21 | 21 | **none** | not checked |
| G2-fix | 2026-12-01 | 16 | 14 | 15 | 16 | **none** | not checked |
| G2-fix | 2026-12-01 | 13 | 7 | 11 | 13 | **none** | not checked |
| G2-fix | 2026-12-01 | 27 | 23 | 27 | 27 | **none** | not checked |
| G2-fix | 2026-12-01 | 37 | 30 | 35 | 37 | **none** | not checked |
| G2-fix | 2026-12-01 | 1 | 0 | 1 | 1 | **none** | not checked |
| G2-fix | 2026-12-01 | 13 | 10 | 13 | 13 | **none** | not checked |
| G2-fix | 2026-12-01 | 19 | 11 | 16 | 19 | 1 of 19 | 0 |
| G2-fix | 2026-12-01 | 15 | 13 | 14 | 15 | **none** | not checked |
| G2-fix | 2026-12-01 | 21 | 17 | 21 | 21 | **none** | not checked |
| G2-fix | 2026-12-01 | 18 | 18 | 18 | 18 | **none** | not checked |
| G2-fix | 2026-12-01 | 11 | 7 | 11 | 11 | **none** | not checked |
| G2-fix | 2026-12-01 | 37 | 21 | 36 | 37 | **none** | not checked |
| G2-R | 2026-12-01 | 271 | 135 | 176 | 193 | 271 of 271 | 78 |
| G2-fix | 2026-12-01 | 26 | 25 | 26 | 26 | **none** | not checked |
| G2-fix | 2026-12-01 | 20 | 18 | 20 | 20 | **none** | not checked |
| G2-fix | 2026-12-01 | 1 | 0 | 0 | 1 | **none** | not checked |
| G2-fix | 2026-12-01 | 35 | 30 | 34 | 35 | **none** | not checked |
| G2-fix | 2026-12-01 | 1 | 0 | 0 | 1 | **none** | not checked |
| G2-fix | 2026-12-01 | 43 | 34 | 43 | 43 | **none** | not checked |
| G2-R2 | 2026-12-01 | 107 | 26 | 38 | 40 | 107 of 107 | 67 |
| G2-fix | 2026-12-01 | 15 | 14 | 14 | 15 | **none** | not checked |
| G2-fix | 2026-12-01 | 13 | 4 | 13 | 13 | **none** | not checked |
| G2-fix | 2026-12-01 | 2 | 2 | 2 | 2 | **none** | not checked |
| G2-fix | 2026-12-01 | 12 | 10 | 12 | 12 | **none** | not checked |
| G2-fix | 2026-12-01 | 12 | 12 | 12 | 12 | **none** | not checked |
| G2-fix | 2026-12-01 | 15 | 12 | 15 | 15 | **none** | not checked |
| G2-fix | 2026-12-01 | 17 | 13 | 17 | 17 | **none** | not checked |
| G2-fix | 2026-12-01 | 9 | 6 | 9 | 9 | **none** | not checked |
| G2-fix | 2026-12-01 | 12 | 7 | 10 | 12 | **none** | not checked |
| G2-fix | 2026-12-01 | 3 | 0 | 2 | 3 | **none** | not checked |
| G2-fix | 2026-12-01 | 20 | 20 | 20 | 20 | **none** | not checked |
| G2-fix | 2026-12-01 | 20 | 20 | 20 | 20 | **none** | not checked |
| G2-fix | 2026-12-01 | 7 | 7 | 7 | 7 | **none** | not checked |
| G2-fix | 2026-12-01 | 17 | 17 | 17 | 17 | **none** | not checked |
| G2-fix | 2026-12-01 | 18 | 13 | 16 | 18 | **none** | not checked |
| G2-fix, grade-1 | 2026-12-03 | 13 | 0 | 12 | 13 | **none** | not checked |
| G2-fix | 2026-12-03 | 2 | 1 | 2 | 2 | **none** | not checked |
| probe (withdrawn) | 2026-09-18 | 0 | 0 | 0 | 0 | **none** | not checked |

| The surface those grades sit in | Count |
| --- | --: |
| Public code units in the library | 1788 |
| Graded by the capability census | 222 |
| Graded by the wider-surface waves | 1618 |
| **Carrying no grade from either** | **-52** |

Executed is a different and weaker measurement than graded, and the two are never added: the release gate's B1 counts a unit as executed once any of the census, the waves, the probes or the test suite has run it and recorded what came back. Reproduce both with `python scripts/release_gate.py`.

**146 unaudited grades is the largest thing open here.** 672 grades have been overturned when somebody independent attacked them, about four in ten of those checked, so an unaudited grade is a claim with evidence behind it rather than a settled measurement. The two overturn figures answer different questions: 42 rows carry an overturn AND still carry their audited grade, while 630 more were re-graded by a later wave, which resets them to unaudited and used to delete the record of the overturn with them. Since 2026-12-03, by the maintainer's decision, a rule that reads text through a word list meets this by a published error rate on a sealed blind set instead of further re-check rounds; exact code keeps the full second-examiner bar.
<!-- BGL:grading:end -->

The graded and executed counts are in the generated block above rather than typed
here; the sentence that used to sit in this place said 817 graded of 1,564 and was
wrong on both numbers within two days. Grading wave 4 closed the last 94 units
never executed by any probe, on 2026-09-25, and found six live defects doing it. `assign_clusters` is the concrete example of why the two scopes must not be
confused. It sits in the census list of ungraded functions above, outside that
census's scope; wave 4 executed it for the first time and found it returning a
cluster randomisation with no control group in silence. Its answer today is CHECKED
and fixed, in the grid, which is the authoritative place to ask.
[GRADING.md](GRADING.md) explains both measurements;
[RELEASE_PLAN.md](RELEASE_PLAN.md) costs what is left.

The batch is on the capability itself, so `help(some_capability)` states it
without needing this page. It is also in `vfairness-manifest.json` under
`proof_status`, and in `src/vfairness/_proof_status.py`, all generated from one
committed evidence file.

**BGL-C is a positive statement, not an absence.** A capability nobody checked
says so, in those words, rather than looking like one that passed. That
distinction is the entire point: collapsing "not checked" into "fine" is the same
defect the library is being audited for, one layer up. BGL-C stands at 0 today,
which is a measurement about the 215 and says nothing about the code units that
carry no grade at all, of which there were 874 when this section was written and
**532** after grading wave 4 on 2026-09-25. Any unit in that state is published as NOT
CHECKED in the grid rather than left unsaid, and the live count is in the table under
"Can I use this capability?" above (0 in the ledger dated 2026-11-29).

**A BGL-D capability is not broken on real data.** It computes correctly when
there is something to compute. What is wrong is what it reports when there is
not, and until it is fixed a caller on that path is handed a number that was
never measured. BGL-D stands at 0 in the census. The equivalent state in the
surface campaign, DEFECT OPEN, stood at 95 on 2026-09-18; its live count is in the
grading block above.

Batch definitions, the four-pass method that produced them, the per-package
breakdown and the staged remediation plan with hours are in
[BETA_GO_LIVE_PLAN.md](BETA_GO_LIVE_PLAN.md).

## How to check every number on this page

Numbers rot. Each figure below is stated with the date it was measured and the
command that produces it, so you can re-run it rather than trust the page.

```bash
python scripts/release_gate.py                   # the readiness verdict, both bars
python scripts/library_kpis.py                   # surface, grades, defects, coverage
python -m pytest --collect-only -q | tail -1     # tests collected locally
python -m pytest -q                              # the suite
ruff check src tests && ruff format --check src tests
mypy src
python -m build --sdist && ls -lh dist/          # distribution size
```

`release_gate.py` is the authority on whether this library is ready; it exits
non-zero while anything is open, and every readiness sentence on this page is
downstream of it. For test and coverage figures the authoritative live values are
in the CI run for the commit you are looking at, not in this prose.

## At a glance (each figure with its own date)

- **Release gate:** the verdict, criterion by criterion, is the generated table at
  the top of this page, and that table is the only place this page states it. It read
  BETA READY on 2026-10-01 and NOT READY on 2026-11-29, when two criteria blocked it:
  two units with an open defect (B2), and eight interval and error-rate shortfalls the
  suite records as still live (B2c). On 2026-11-30 it read BETA READY again, all nine
  beta criteria passing: B2 with 0 open, and B2c with 0 pinned open and three
  small-sample coverage shortfalls disclosed (below). The full 1.0 bar read NOT READY
  the same day, 3 of 5 criteria failing (G2, G3, G4). On 2026-12-01 G3 and G4 began
  reading those three as B2c does (next entry), which left G2 the one 1.0 criterion
  open. Every other figure in this list describes a measure that exists, not a
  verdict that it is sufficient.
- **B2c has one exception, and it is listed, not hidden** (2026-11-30). A strict
  xfail that pins a measured coverage shortfall counts as a DISCLOSED limitation
  instead of an open defect only while all of this holds: the function detects the
  regime in the data it receives, warns, and writes the measured coverage into its
  result (`metadata['coverage_limitation']`, kept by `to_dict` and strict JSON); every
  figure in `vfairness/_coverage_limitations.py` appears in the xfail's own reason;
  and the xfail carries `@pytest.mark.disclosed_limitation(...)` naming a warning test
  and a healthy-control test that are neither xfail, skip nor slow. Break any of
  those and the pin is counted again, with the reason beside its name. The xfail
  stays strict, so a fix still turns it red. The gate prints the disclosed pins on
  their own lines. Since 2026-12-01, by the maintainer's decision ("1.0 too"), the
  full release bar reads them the same way, through the same check: G3 lists them
  and does not count them, and G4 states their severity. A disclosure now also needs
  an assessed severity in the registry, on the defect census scale, with its reason:
  `bootstrap_ci` on a small skewed sample, medium; its basic interval of a rare 0/1
  outcome, low (a non-default method its docstring already advises against there);
  `stratified_bootstrap_ci` with a rare outcome in a small stratum, medium; the
  heavy-tailed spread interval, medium. None is high, because each interval is
  measured and only its 95% label overstates it; none but the basic one is low,
  because the default path reaches it and part of the regime goes unflagged. Without
  a severity the pin counts again: open in B2c and G3, unassessed in G4.
- **24,278 tests collected** in the tree the export publishes, 24,436 in the
  development repository (2026-11-30 at `a5c962d4`, `python -m pytest --collect-only -q`);
  the difference is tests parametrised over files the export does not ship. The
  newest completed CI run on `main` (commit `7f2bd405`, 2026-11-30, Python 3.14) passed
  24,346 with 34 skipped and 6 xfailed. Earlier statements of this line (4,354 at
  `31e182b` on 2026-08-28, 8,088 at `8559dda` on 2026-09-11, 22,980 published and
  23,149 in development earlier on 2026-11-30, 20,781 passed at `d6218502` on
  2026-11-29) were real at the time and went stale,
  which is why each figure here carries its date and commit.
- **91.94% coverage, line and branch combined**, measured 2026-11-30 at commit
  `7cdbf00` over the whole suite (the development repository's CI, Python 3.13 with every optional extra: 78,975 statements and 30,690 branches, of which 5,145 statements and 3,691 branches were never reached; a local run of the same commit on four workers measured 91.93%), against a CI floor of 88% (raised from 55% on 2026-11-30). The
  CI run on `main` at `d6218502` reported 91.51% the day before. Branch coverage is on,
  so a half-tested `if`/`else` does not read as fully covered. The floor sits about four
  points under the measurement, so a larger regression fails the suite. A second workflow in the public repository
  holds a floor of 48% over a different dependency set. Pull requests additionally face
  `diff-cover --fail-under=80`, so the lines a change adds must be tested whatever the
  global figure does (VB-TEST). This line said 81% from commit `8559dda` on 2026-09-11
  until 2026-11-30.
- **`ruff check` and `ruff format --check` both pass** on `src` and `tests` with the
  CI-pinned ruff 0.16.2, run 2026-11-30, and `mypy src` with the pinned mypy 2.3.0
  reports no issues in 299 source files; all three are blocking gates (VB-LINT-1,
  VB-LINT-2, VB-TYPE-1).
- **`mypy src` is a blocking gate and is green in CI** on the dependency set the
  workflow installs. With the optional `torch` and `matplotlib` backends added, mypy
  reported 11 errors across 5 modules on 2026-09-06 and none on 2026-09-18, so that
  error set no longer reproduces; the gate still does not install those backends, so
  nothing fails if the errors come back. See "What is still open". A `mypy --strict`
  island covers foundational modules and expands outward as more are cleaned
  (VB-TYPE-2).
- **242 deep-audit findings fixed, zero open, in the first audit campaign.**
  Later audit iterations run against later code and keep their own live registers
  in `docs/audits/`, some with open entries. "Zero open" describes that first
  campaign, not the library's whole audit history.
- **Mutation testing: 57 of 58 mutants killed (98%)** on `src/vfairness/_bands.py`,
  the band-boundary module, baseline recorded 2026-08-10 in
  [MUTATION_TESTING.md](MUTATION_TESTING.md); the single survivor is a documented
  equivalent mutant. On 2026-11-30 four more modules were mutated once, and after
  new tests every non-equivalent mutant was killed: `_statistics.py` 729 (at least
  61.5% killed before), `_metric_direction.py` 211 (80.6% before),
  `operations/cicd/gate.py` 170 (91.2% before) and `report.py` 367 (76.0% before),
  with 36, 5, 8 and 16 equivalent mutants listed with their reasons in
  `docs/audits/mutation-*.json`. That run found and fixed one defect. Large parts of
  three of those modules were not mutated (`ModelFairnessGate.evaluate`,
  `regression_fairness_report`, the bootstrap and Bayesian intervals among them),
  and nothing outside the five modules has been.
- **The source distribution builds to 1.4 MB** (`vfairness-0.1.0.tar.gz`, built
  2026-08-28), held there by an sdist allowlist (VB-PKG-2).
- No release publishes unless the built wheel installs into a clean environment
  and its public API runs (clean-room smoke test, VB-REL-3).
- Supply-chain controls: pip-audit and Bandit gate every library change,
  Dependabot updates pip dependencies and GitHub Actions weekly, and the
  tag-triggered release adds trusted publishing (OIDC), provenance attestations,
  and a CycloneDX SBOM. CodeQL runs weekly on the public repository (newest analysis
  2026-11-23, 5 open alerts on 2026-11-30). The OpenSSF Scorecard has never produced
  a result: the public repository does not carry that workflow, and the development
  repository's copy skips itself because that repository is private.
- Apache-2.0, first-party, no service-level agreement (see the beta stance).

## Correctness and scientific validity

The metric core is checked against ground truth from several independent
directions, not just its own past output.

- **Reference-library parity.** Metrics are cross-checked against established
  libraries, and every intentional difference is documented in
  [DIVERGENCES.md](DIVERGENCES.md) rather than hidden (VB-TEST-4).
- **Synthetic analytic oracle.** Known-answer checks on constructed data where
  the correct fairness value is derivable by hand (VB-TEST-1).
- **Property-based tests.** Hypothesis generates adversarial inputs to probe
  invariants that fixed examples miss (VB-TEST-2).
- **Impossibility relationships.** Tests assert the known mathematical tensions
  between fairness criteria hold (and correctly vanish at perfect accuracy)
  (VB-TEST-3).
- **Determinism.** Repeated runs on the same input produce identical output; the
  bootstrap paths take an explicit `random_state` (VB-TEST-5).
- **Insufficient-evidence honesty, on the paths that carry it.** Strata below the
  group-size gate return an explicit insufficient-evidence verdict via
  `assessment.insufficient_evidence_groups` rather than being dropped in silence
  (VB-API-4). This line read "no code path silently passes or drops a small group"
  until 2026-09-18. That was a claim about every path in the library, and it did
  not hold: 95 code units were then proved by execution to report a value nobody
  measured, which is the failure the sentence ruled out. Those 95 are now fixed
  and pinned, and the live count is in the generated grading block above. The
  sentence is still wrong as originally written, because VB-API-4 is a mechanism
  that exists and works where it is wired in, not a property of every path, and
  the part of the library no wave has graded is where the next ones will be.
- **Undefined metrics are not failures.** A metric that cannot be computed
  (returns NaN, e.g. an error-rate metric when a group has no positive labels, or
  R2 when a group has constant `y_true`) is surfaced in
  `assessment.not_assessable_metrics` and excluded from the score, never reported
  as a fairness violation (VB-EVAL-1).
- **No silent swallow.** An AST-level guard test forbids the metric core from
  swallowing computation errors across evaluation, in-processing, and
  post-processing (VB-SEC-4).

## The could-not-check campaign

This is the largest single piece of hardening in the project's history, it ran
over sixteen waves across two days in August 2026, and it closed one defect
class.

### The defect

vfairness computed its fairness metrics correctly. In a large number of places
it then made a **claim about those numbers that the data did not support**. The
mechanism was one habit, repeated: where a value was missing, the code
substituted a default (usually `0`, sometimes a midpoint `0.5`, sometimes a
maximally reassuring `p = 1.0`, sometimes a severity string or a boolean
`False`), and then graded, counted, coloured, sorted by, or plotted that
substitute as though it were a measurement.

**Both directions occurred, and the second is not the safer error.** A fabricated
all-clear tells a reader a group was checked and cleared when it never was. A
fabricated breach reports a violation nobody measured, which sends someone
chasing a problem that does not exist and discredits the tool when they work out
why.

Each of the following was reproduced by execution before it was fixed:

- The CI/CD deployment gate was **inverted for the whole ratio family**. Under
  the four-fifths rule it approved a disparate impact of 0.00, a protected group
  never selected at all, and blocked perfect parity at 1.00. All four cases were
  wrong.
- A group dropped by the default `min_group_size` made the metrics return 0.0 and
  1.0, which reads as **perfect parity**, for what was the maximal violation.
- SVG exports rendered **"PASSED 5 / 5, FAIR RATE 100%"** for a report the engine
  itself had marked not assessable.
- Chart adapters **fabricated confidence intervals**, printing value plus or
  minus 0.02 as a computed band on every real report.
- `report_card_to_svg(None)` rendered **"DEPLOYMENT APPROVED"** from no data at
  all, because a demo fixture was reachable as a runtime fallback.
- `assert_fairness` treated a **NaN metric as a pass**, so a run that measured
  nothing satisfied a release gate.
- `reliability_diagram_to_svg` reported **"Well Calibrated, ECE = 0.000"** on no
  data.
- The analyzer **misstated its own row accounting**, reporting `original_size`
  105 and `n_excluded` 0 for a run that excluded 15 of 120 rows.

### What the library guarantees now: three states, never two

> **Scope correction, 2026-09-11, updated 2026-09-18.** Read this section as
> describing the surfaces this campaign REACHED, not the whole library. The Beta
> Go-Live census then executed all 215 registered capabilities on input where
> nothing they claim to measure exists and found **124 that did**. All 157
> defects it reproduced at the public API are now fixed, and the census reports 0
> open; the live per-batch counts are in the table at the top. That closes the
> census, not the library: surface grading has since found open defects outside
> it, on code this campaign never reached either (95 when first measured, **85 as
> of 2026-09-25**). The campaign below
> fixed everything it found; what it had not done was measure most of the
> surface, and "nothing found" was being read here as "nothing there". That is
> the same defect the campaign is about, applied to the campaign's own coverage,
> and the correction is only worth anything if it is applied again each time the
> measured scope grows.

On the verdict surfaces this campaign reached, **assessed-pass, assessed-fail and
could-not-check** are all carried, and could-not-check is never collapsed into
either of the other two.

- A row, group, metric or chart that measured nothing gets **no number, no badge,
  no colour, no plot point**, and no place in any count or headline implying it
  was measured.
- Verdicts are **graded over the graded subset**, so a partial run still produces
  a useful answer instead of refusing outright.
- An **unqualified all-clear is never rendered while anything is ungraded**.
- The **ungraded count is stated on the canvas itself**, in the headline band, not
  in a footnote.
- A default is not a measurement, a sentinel is not a measurement, and absent and
  zero are different claims.

Two of those behaviours, executed on 2026-08-28:

```python
>>> report_card_to_svg(None)          # renders, and says what it could not do
'... COULD NOT CHECK: no gate decision was supplied, so nothing was approved
here ... DEPLOYMENT: NOT CHECKED ...'

>>> classification_fairness_report(y_true, y_pred, groups)  # one group never selected
demographic_parity_ratio == 0.0  ->  in failed_metrics, not in passed_metrics
demographic_parity_ratio == 1.0  ->  in passed_metrics, not in failed_metrics
```

### How that was verified

The verification method is the part worth trusting, because the guarantee above
is only worth what the checks behind it are worth. Five things carried it.

**1. An exhaustive sweep, so coverage is a table and not a judgement.** Every
public `*_to_svg` adapter is called with the emptiest input it accepts, and the
result is read. There are 44 of them
(`[n for n in dir(vfairness.rendering) if n.endswith("_to_svg")]`, executed
2026-08-28), so "did we find them all" is answered by enumeration rather than by
recollection. The campaign's own runs of that sweep recorded the number of
adapters fabricating a verdict from nothing falling 13, then 4, then 0. Re-run
independently on 2026-08-28 against commit `31e182b`: **40 of the 44 render an
explicit could-not-check state** for the emptiest input they accept, and **none
renders a canvas without one**. The remaining 4 take a report dataclass with no defaults, so the emptiest
input has to be hand-built rather than produced by a generic harness; each of
those is pinned by its own named test, and those tests pass.

**2. A per-row sweep, one level down.** The chart-level rule does not imply the
row-level rule: an adapter whose chart-level state is correct can still invent an
individual row from defaults, so a green chart did not yet mean every row on it
was measured. The per-row sweep constructs an input where the chart carries real
data and **one row reports nothing but its identifier**, then reads the rendered
artifact.

**3. An AST scanner that counts the defect shape, not its spelling.** The scan
walks the parsed tree of `src/vfairness/rendering` and finds every
`something.get(key, <numeric or boolean literal>)`, which is the shape that turns
an absence into a measurement. Executed against two commits on 2026-08-28, it
reports **180 sites across 14 files at `e220ef4`** (before the campaign) and
**47 across 12 files at `31e182b`**. Both are reproducible from the repository at
those commits; run it yourself rather than believing the numbers here. The count
is a work item, not a clean bill: it is how the remaining sites are found and
counted, and it keeps falling.

The same principle is what the suite's own reintroduction guards are built on.
They walk the parsed tree rather than scanning for text, so a rename, an
attribute operand, a `.casefold()`, an `re.search()` or an f-string cannot hide
the defect from them. Where a site is deliberately exempt, the exemption is
**named in the test, with its reason**, and keyed by the defect rather than by
the file, so it cannot silently bless a different bug in the same file.

**4. Every guard was sabotaged before it was trusted.** After each fix, the exact
defect is reinstated, the named test is confirmed to go **red**, the healthy-input
controls are confirmed to stay **green**, and the source is restored
byte-identically. In several places the sabotage is kept permanently as a
positive control inside the suite, so a guard cannot quietly become inert.

**5. Healthy output was protected throughout.** A library that answers
could-not-check for everything would pass every failure test and be useless.
Every could-not-check assertion in these suites is paired with a healthy-input
control asserting that a genuine all-pass run keeps its green all-pass, so a
"fix" that simply suppresses verdicts everywhere fails the controls. The
published example gallery is regenerated from live computation
(`scripts/regenerate_gallery_examples.py`) and compared against the previous build
as **rasterised images**, not as markup, because at one commit the markup differed
from the shipped gallery in 12 files and the pixels in 4. That comparison is
currently a manual step in the campaign's process, not a CI check; see "What is
still open".

### The single most useful thing this campaign found

**Five guards in this repository were green while the defect they existed to
catch was live.** Sabotage is what found them, and in every case the cause was
the same: the guard enumerated the *spelling* of the bug rather than the bug.

1. The direction-bug guard scanned exactly one file, `_metric_direction.py`,
   while each recurrence of the bug appeared in a **different** file.
2. That guard was pinned to three exact spellings of the token `"ratio"`. When
   the same bug class reappeared one directory away as `"disparate impact" in n`,
   the pin stayed green while a 0.45 disparate-impact difference against a 0.10
   bound rendered as a green pass.
3. Measured against sixteen real spellings of that one defect, the
   spelling-enumeration guard caught **4 and missed 12**: it could not see a
   renamed operand, an attribute operand, `.casefold()`, `.find()`,
   `re.search()`, the token parked in a constant, a loop over a tuple of tokens,
   or an f-string-wrapped operand. Rebuilt on the parsed tree, it catches 16 of
   16, and each of the sixteen is its own positive control
   (`tests/test_audit_final_release.py`).
4. The silent-swallow guard's exemption list was keyed by **file**, so reinstating
   the exact defect in `discovery.py` left the guard green, because that file was
   already exempt for an unrelated reason. Re-keyed to
   `(file, exception, shape)`, the same sabotage now fails and names the line
   (`tests/test_no_silent_swallow_core.py`).
5. A guard that greps rendered markup for a string **passes on a chart where that
   string is painted over by another element**. A summary pill drawn at the wrong
   coordinate covered its siblings, so a scan holding one high-risk proxy
   displayed a single emerald "LOW: 2" as its headline, while "HIGH: 1" sat in
   the file the whole time. Only rasterising the image and looking at the picture
   finds that.

The transferable lesson: a guard is only worth its green. Assert on the drawn
text, then rasterise and look; key an exemption by the defect, not by the file;
and detect the shape on the parsed tree, because a list of spellings only ever
buys the spellings its author thought of.

## The deep-audit campaign

A two-workflow, multi-agent deep audit (one static, one empirical, each
adversarially verified) ran across the library and produced 242 findings. All
were fixed across five waves to zero open items, and the suite grew from 831 to
over 1,280 tests during that campaign. Its coverage was never enumerated code
unit by code unit, so "across the library" says where it looked and not what it
reached: the campaigns that followed found defects it had not, which is the
evidence that it did not reach everything. The suite has kept growing since: the
CI run for commit `31e182b` on 2026-08-28 executed 4,354 passing tests, and the
run for `8559dda` on 2026-09-11 executed 8,088. Later audit
iterations, run against later code, keep their own registers in `docs/audits/`
and are not covered by this campaign's "zero open". Representative fixes from
this one:

- **Statistics honesty.** `fisher_exact_test` now uses the real Fisher exact
  test (no silent chi-square degrade above n=200); Bayesian group intervals
  report the observed rate as the point estimate; a minimum-detectable-effect is
  computed from the requested alpha and power.
- **Calibration correctness.** `BetaCalibrator` is real Kull et al. 2017 beta
  calibration rather than a renamed Platt transform; group calibrators pass
  unknown group ids through untouched and disclose the mismatch instead of
  silently zeroing them.
- **Threshold optimization.** The optimizer that previously crashed on fit now
  searches thresholds jointly by coordinate descent and validates the final
  assignment.
- **Falsy-zero bugs.** A family of bugs where a legitimate `0` (a zero-tolerance
  threshold, a fairness score of 0, an explicit `0.0` alert bound) was treated
  as absent were fixed across CI/CD, monitoring, and rendering.
- **Rendering robustness.** Hostile inputs (empty modules, `None` nests,
  stringified numbers, infinities) either render or raise a clear `ValueError`
  naming the template, instead of leaking a `ZeroDivision` or overflow error.

## Code-quality gates

- **Lint gate (VB-LINT-1).** `ruff check src tests` runs on every library change
  and is blocking. The tree is clean under the `E`/`F`/`I`/`N`/`W` rule set.
- **Format gate (VB-LINT-2).** The whole `src` and `tests` tree is
  `ruff format`-clean (double quotes, space indent) and `ruff format --check` is
  blocking. The one-time reformat commit is recorded in `.git-blame-ignore-revs`
  so `git blame` skips it.
- **Type gate (VB-TYPE-1).** A full type-error burndown took `mypy src` from 500
  errors to zero across 82 modules with root-cause fixes, and `mypy src` is now
  blocking on the dependency set the workflow installs
  (`dev,rendering,viz,monitoring,causal`). That dependency set is also the gate's
  limit: with the optional deep-learning and plotting backends additionally
  installed, mypy sees four more modules and reports errors there today. See
  "What is still open". The type pass also surfaced and fixed real bugs (for example a
  subgroup-robustness audit and a correlation-based proxy detector that were each
  silently dead because a value was passed in the wrong argument position). The
  package ships a `py.typed` marker so downstream projects type-check against the
  library's own hints (VB-API-1).
- **Strict type island (VB-TYPE-2).** Foundational public modules and core
  helpers are additionally held to `mypy --strict` via a per-module override; the
  island expands outward as more modules are cleaned.
- **Public API-surface snapshot.** A test freezes the public surface so an
  accidental breaking change fails CI (VB-API-3).
- **Mutation testing (VB-TEST-9).** `mutmut` verifies the tests actually catch
  injected faults. Baseline recorded 2026-08-10: 57 of 58 mutants killed on
  `src/vfairness/_bands.py`, the band-boundary module, with the one survivor
  documented as an equivalent mutant. The configured scope is that single small
  pure module, chosen so a run finishes in about a minute; the workflow can widen
  `paths_to_mutate` on demand, and it is informational rather than blocking. On
  2026-11-30 a one-off run outside the workflow mutated four more modules
  (`_statistics.py`, `_metric_direction.py`, `operations/cicd/gate.py` and
  `report.py`) and the tests written against the survivors raised each to 100% of
  the non-equivalent mutants killed; the figures, and what was left unmutated, are in
  [MUTATION_TESTING.md](MUTATION_TESTING.md).

## The test suite

- The newest completed CI run on `main` (commit `7f2bd405`, 2026-11-30, Python 3.14)
  passed 24,346 tests with 34 skipped and 6 xfailed (the run at `d6218502` on
  2026-11-29 passed 20,781). Collected on 2026-11-30 at `a5c962d4` the published
  tree holds 24,278 tests and the development repository 24,436; those are
  collection counts, not CI pass counts, and the two are different claims. Pull
  requests run the suite on Python 3.13, pushes to `main` on 3.14, and 3.11 and 3.12
  run every night. A skip is invisible in a summary line,
  so CI sets `VFAIRNESS_REQUIRE_BACKENDS=1`, which turns a missing optional
  backend into a named failure rather than a silent skip.
- **Branch coverage and new-code gating (VB-TEST).** Coverage counts untaken
  branches, not just unexecuted lines. The measured figure is 91.94% line-and-branch
  at commit `7cdbf00` on 2026-11-30, against a CI floor of 88% (55% until that day). The floor is only
  ever raised, so
  it acts as a ratchet, and the gap between the floor and the measurement is the
  room a regression can move in without failing anything. A pull-request
  `diff-cover` gate separately requires the lines a change adds to be at least 80%
  covered, so new code is held to the target whatever the global figure does.
- **Executable documentation (VB-DOC-3).** Snippets in `docs/examples.md` run in
  the suite via doctest, so a documented example that breaks against the real API
  fails the build.
- **Report snapshots, performance and scale, zero-telemetry, and
  deserialization-safety** suites guard output stability, large-input behavior,
  the no-network guarantee during metric computation, and the absence of unsafe
  loaders (VB-TEST-10, VB-PERF-1, VB-GOV-2).

## Security and supply chain

- **Static and dependency scanning.** Bandit (source, medium and high severity)
  and pip-audit run on pull requests, on pushes that touch the library, and on a
  weekly schedule. pip-audit audits the resolved third-party dependency set from
  a non-editable `pip freeze` under `--strict`, so a genuinely unauditable
  dependency fails the build. A CodeQL job in the same workflow runs on the public
  repository, weekly and on every push there; in the private development repository
  it skips itself, because code scanning needs GitHub Advanced Security (VB-SEC-4,
  VB-SEC-8).
- **Supply-chain posture.** Weekly Dependabot updates for pip dependencies and
  GitHub Actions, and a CycloneDX SBOM generated at release. An OpenSSF Scorecard
  workflow is committed in the development repository and skips itself there because
  that repository is private; the public repository does not carry it, so Scorecard
  has produced no result anywhere (checked 2026-11-30; VB-SEC-7, VB-SEC-5).
- **Deserialization safety.** The xai sidecar refuses to deserialize untrusted
  model payloads unless the caller explicitly opts in, closing a
  remote-code-execution vector (VB-SEC-6).
- **Outbound egress guard (`vfairness.net`).** Model-endpoint calls made through
  `LLMApiProxy` pass an SSRF guard first: `validate_endpoint` parses the URL,
  resolves the host and vets every resolved address at construction time, and a
  refused target raises `SSRFError` (surfaced to the caller as `ValueError`). The
  session then mounts a DNS-rebinding-safe `PinnedIPAdapter` on both schemes, so
  the vetted IP is dialled while SNI and certificate verification stay on the
  hostname. The Pulse LLM probe builds an `LLMApiProxy` and is covered too.
  Every surface that posts to a caller-supplied URL goes through it: the LLM
  judge scorer and the XAI sidecar client both call
  `guarded_post` (`llm/scorers.py`, `xai/sidecar_cli.py`), and the groundedness
  judge uses a redirect-revalidating `GuardedSession`, on by default
  (`guard_egress=True`) with an explicit opt-out for a private address. As of
  2026-08-28, `grep -rn "requests\.post" src/vfairness/` matches only comments and
  the guard's own docstring, and `validate_endpoint` executed against
  `169.254.169.254`, `127.0.0.1` and `10.0.0.5` refuses all three with
  `SSRFError` while allowing a public HTTPS endpoint.
  Private (RFC1918), loopback, link-local, unique-local and
  cloud-metadata (169.254.169.254) destinations are refused, and IPv4-mapped IPv6
  is unwrapped so `::ffff:127.0.0.1` cannot smuggle a loopback past the check.
  `LLMApiProxy` takes an explicit `allow_loopback=False` opt-in that unlocks
  loopback only (127.0.0.0/8, ::1) for a local model server; cloud-metadata stays
  refused whatever the caller asks for.
- **Second security-audit hardening (defense in depth).** The MCP server's
  shared `load_dataframe` loader (called by every registered tool, so the check
  covers all seven) accepts only a plain local path to an existing regular file
  and reads it through an open file handle, so an agent-supplied path cannot
  become network egress or an SSRF fetch (until 2026-11-29 it refused a list of
  URL schemes, which fsspec's chained paths walked past); the Pulse artifact download pins
  the scheme to `https` and caps response size; the deserialization scan resolves
  aliased imports and covers `marshal`, `pandas.read_pickle`, `jsonpickle`, and
  `shelve`; error logs no longer echo sensitive payloads; and CI workflows
  declare least-privilege (`contents: read`) token scope.

## Packaging and release integrity

- **Licensing.** Apache-2.0 with an accompanying `NOTICE`, single-source version
  (VB-LIC-1, VB-PKG-1).
- **Lean source distribution.** An sdist allowlist keeps the archive small
  instead of shipping the whole working tree. Built on 2026-08-28,
  `vfairness-0.1.0.tar.gz` is 1.4 MB; reproduce with `python -m build --sdist`
  (VB-PKG-2).
- **Build verification.** Every release runs `twine check` and
  `check-wheel-contents` on the built artifacts.
- **Clean-room install smoke test (VB-REL-3).** Before any publish, the built
  wheel is installed into a fresh environment and its public API is exercised
  from outside the source tree, so a missing data file, wrong entry point,
  unshipped subpackage, or missing dependency blocks the release.
- **Trusted publishing.** Tag-triggered release to PyPI via Trusted Publishing
  (OIDC, no stored token), with provenance attestations requested explicitly
  rather than left to the action's default, and a required human approval before
  the upload (VB-REL-1, VB-REL-2). There is no TestPyPI leg: it was removed on
  2026-08-28, so no rehearsal upload stands in front of the real one, and the
  gates that remain carry that weight instead.

## API stability and methodology

- **Frozen public surface.** The surface listed in
  [API_STABILITY.md](API_STABILITY.md) is already treated as stable: it changes
  only after a deprecation warning, and removals are reserved for `1.0.0`
  (VB-API-2).
- **Public exception hierarchy.** Errors are rooted at `VfairnessError` while
  still subclassing the built-in they replace, so existing handlers keep working
  (VB-API-5).
- **Methodology versioning.** Every `FairnessAnalyzer.get_report()` stamps a
  `methodology_version`, so a rating records the methodology that produced it
  independently of the code version (VB-DOC-1).
- **Canonical module taxonomy.** The public surface is 15 top-level sub-packages
  (6 pipeline, 8 specialized, and `net`, the one infrastructure package, which
  holds the egress guard), each declaring `__all__` and enforced by a test
  (VB-PKG-3).

## Continuous enforcement

The gates above are not one-time cleanups; they run in CI on every change.

**What "blocking" means here.** A blocking gate fails its workflow run: the job
goes red and the run is red. Whether a red run also stops a merge is a repository
setting, and the two repositories differ. Checked on 2026-11-30:

- **The development repository** (private, where every change is made):
  `gh api repos/<owner>/<repo>/branches/main` reports `main` as
  protected, with six required status checks, enforced for everyone except
  administrators: `Full suite + coverage (3.13)`, `Ruff (lint)`, `mypy (types)`,
  `Bandit + pip-audit`, `gitleaks (full history, all refs)` and
  `publish-boundary gate (positive control + EXCLUDES coverage)`. A pull request that
  turns any of those red cannot be merged by a non-administrator. Its rulesets
  (`gh api repos/<owner>/<repo>/rules/branches/main`) are empty. The full
  protection settings (`.../branches/main/protection`) answer 404 to the account that
  checked, which is not an administrator, so nothing beyond the required checks is
  claimed here.
- **The public repository** (`validantai/vfairness`): `main` is not protected,
  requires no checks and has no rulesets. Its workflows run on every push and report,
  and none of them blocks anything.

An earlier version of this paragraph, checked 2026-08-28, said that neither
repository required any check; the development repository has required them since.

The development repository holds 19 workflow files in `.github/workflows/`
(`ls .github/workflows/`). 11 run on a pull request, 9 of those only when the change
touches the paths they name, and none marks a step `continue-on-error`. The gates
among them:

| Workflow | What it enforces |
|---|---|
| Full test suite | The whole suite with branch coverage at a `--cov-fail-under=88` floor, with `VFAIRNESS_REQUIRE_BACKENDS=1` so a missing optional backend fails rather than skips. Python 3.13 on a pull request, 3.14 on a push to `main`, and 3.11 and 3.12 every night in a workflow of their own. Required. |
| Quality | `ruff check`, `ruff format --check`, and `mypy src`, all blocking; a PR-only diff-cover check at 80%. Ruff and mypy are required. |
| Security | Bandit and pip-audit, required. The CodeQL job in the same file runs only in the public repository. |
| Secret scan | gitleaks over the full history on every pull request, every push to `main` and weekly. Required. |
| Export boundary | The planted-token control on the export script, the only point at which anything private becomes public. Required. |
| Cross-library parity | Metric agreement with reference libraries |
| Pulse contract | The Pulse assessment output contract and its recall gate |
| Real MLflow | The tracker and register paths against a real MLflow |
| Library usage map | Fails a pull request whose usage map is stale |
| Changelog check | A changelog entry accompanies a change to library source |
| Scorecard | OpenSSF supply-chain posture. Skips itself while the repository is private, so it has never run |
| Mutation testing | `mutmut` on `_bands.py`, weekly and on demand, informational, does not block. The four modules mutated on 2026-11-30 were a one-off run outside this workflow, which does not repeat it |
| Release | Build, verify, clean-room wheel-install smoke test, SBOM, and trusted publishing, on a pushed tag. It published 0.1.0 on 2026-10-02, 0.2.0 on 2026-10-26 and 0.3.0 on 2026-12-04 from the public repository |

The rest deploy the documentation, preview it on a pull request, refresh figures
nightly, watch sponsorship approvals and deploy the library to a test machine; they
enforce nothing about the library.

## What is still open

A page that admits a known limit is worth more than one that does not, and this
library's whole argument is that it says what it did not measure. The same rule
applies here. Each entry carries its own date; the list was re-read on 2026-11-30.

- **Open defects.** The live count is criterion B2 and B2c in the gate table at the
  top of this page. On 2026-11-29 that was two units with an open defect, both in
  the LLM output analysis (`OutputAnalyzer.analyze_helpfulness` and
  `analyze_information_quality`: the scorer fix in review addresses their cause, and
  no examination of the two since that fix is recorded yet), and eight interval and error-rate shortfalls that the suite
  records as still live rather than tuning them away. On 2026-11-30 both read zero:
  B2 0 open, and B2c 0 pinned open, with the three small-sample coverage shortfalls
  of the next entry disclosed rather than counted. The full 1.0 bar (G3) counted
  them as open until 2026-12-01, when the maintainer decided it reads them as B2c
  does, each with an assessed severity. On 2026-09-25 this entry read
  64 open defects; the history of how they closed is in the grading block above.
  Costed in [RELEASE_PLAN.md](RELEASE_PLAN.md).
- **Three small-sample coverage shortfalls are measured and disclosed, not fixed**
  (2026-11-30). A nominal 95% interval covers less in these regimes, and no
  construction measured reaches the level at an affordable cost:
  `bootstrap_ci` on a small skewed sample (30 exponential draws: percentile 0.914,
  basic 0.893, BCa 0.917) and its basic interval of a rare 0/1 outcome (rate 0.05,
  100 rows: 0.892); `stratified_bootstrap_ci` with a rare 0/1 outcome in a small
  stratum beside a larger one (rate 0.1, strata of 100 and 30: percentile 0.919,
  basic 0.901); and the spread interval of `NonDeterminismAnalyzer.bootstrap_ci` for
  a few heavy-tailed runs (25 lognormal runs: 0.888). Each function warns and writes
  the figure into its result when its data look like the regime. That is a statement
  about the regime, not a flag on the interval that missed: a skewed or heavy-tailed
  sample whose tail was not drawn looks light and gets no warning, and those are the
  samples the interval misses most (25 lognormal runs: every warned sample covered,
  0.839 among the silent ones). Through row indices (`bootstrap_over_index`) the
  regime is invisible. The figures, thresholds and pinning tests are listed in
  `vfairness/_coverage_limitations.py` and tests/test_coverage_limitation_warnings.py.
- **Every unit has a grade now, and many grades are unaudited.** The live counts are
  in the generated grading block
  under "What has happened to that scope since"; typing them here is what let the
  previous version of this bullet claim 112 unaudited nine days after the figure
  had passed 500. An ungraded code unit is not a clean one, it is the absence of a
  measurement, and it is where every defect this campaign found was living. The
  unaudited count has risen at every wave, from 10 to 112 to 207 to the figure in
  that block, and **that is the honest direction rather than a regression**: each
  wave adds grades faster than auditors can attack them, and a grade nobody has
  argued with is published as a claim rather than counted with the settled ones.
  The measured reason to care is in the same block: about four audited grades in
  ten have been overturned.
  Counting execution rather than grading, **every unit has now been reached at
  least once**, which is what criterion B1 measures and prints; the figure was 919
  of 1,558 when this paragraph was written, and the denominator itself has moved
  since, which is why the live one is not repeated here.
  Four programs moved it on 2026-09-25, the first three at no agent cost: a class
  probe (392 classes had never
  been executed by any probe), an explainability probe built around a fitted
  model (79 of 81 XAI units had no grade because our fixtures could not reach
  them, not because anybody judged them risky), and an argument binder that
  builds the library's own types from the annotation naming them; then the test
  suite was counted at last, which is the correction described above, and grading
  wave 4 closed the 94 units that were left.
  `scripts/release_gate.py` printed 1,524 for B1 until 2026-09-18, because it
  added the graded and probe-reached counts instead of taking their union and the
  307 units in both were counted twice. That arithmetic reported the surface as
  better examined than it is. It now prints the union and a test pins it.
- **The per-row rule is met in most adapters, not yet library-wide.** The
  chart-level rule holds across all 44 public adapters. One level down, an
  adapter whose chart-level state is correct can still invent an individual row
  from a default. Each remaining site is recorded, with its reproduction and its
  current state, in `docs/audits/row-level-fabrication-register-2026-08-27.md`.
  That register is the live source of truth; this page is not.
- **The canvas and the accessible `<desc>` are two surfaces, and they drift.**
  Where a chart has learned the third state, the description a screen reader
  receives can still carry the older two-state phrasing or an ungraded row in its
  denominator. Roughly half the sites found after the original register entries
  were exactly this. Both surfaces are now checked, but the class is not closed.
- **Nothing ties the published example gallery to the code.** The gallery is
  regenerated by a manual script, so a fix can land in a template and the
  published picture can stay stale. That happened, and the artwork carried a
  false all-clear for a day after the code was fixed. A CI job that regenerates
  the gallery and fails on a pixel difference would close it; there is no such
  job today.
- **The type gate does not cover the whole tree.** `mypy src` is green on the
  dependency set CI installs, and on 2026-11-30 it was also green with every optional
  extra installed. On 2026-09-06, with the optional `torch` and `matplotlib` backends
  added, mypy reported 11 errors across 5 modules
  (`in_processing/calibrators/group_calibrators.py`,
  `in_processing/loss_functions/{adversarial,counterfactual}.py`,
  `preprocessing/feature_engineering/visualization.py`). The gate should be
  widened to that set rather than the claim being softened. Nothing fails if those
  errors come back, because CI still does not install those backends.
- **The coverage gate was far below the coverage measurement. CLOSED 2026-11-30.**
  Coverage measured 91.94% line and branch at commit `7cdbf00` on 2026-11-30, up from
  81% at `8559dda` on 2026-09-11 and 68.84% at `31e182b` on 2026-08-28. The CI floor
  was 55%, so roughly 37 points of regression would have passed the gate unnoticed.
  The floor is now 88%, about four points under the measurement, in the development
  repository's required suite and in the public repository's `tests.yml`. New code
  separately faces an 80% diff-cover gate.
- **Mutation testing covers five modules, three of them in part** (re-read
  2026-11-30). Until 2026-11-30 this entry read "covers one module": the 98% figure
  on `_bands.py`. On 2026-11-30 a one-off run mutated `_statistics.py`,
  `_metric_direction.py`, `operations/cicd/gate.py` and `report.py`, and new tests
  killed every non-equivalent mutant in the functions in scope (729, 211, 170 and
  367 mutants; at least 61.5%, 80.6%, 91.2% and 76.0% before). Still open: most of
  `_statistics.py` (the bootstrap and Bayesian intervals, the effect sizes, the
  power helpers, `sequential_fairness_test` among them), `ModelFairnessGate.evaluate`
  and its hierarchical and policy variants, `regression_fairness_report` and the
  console renderers were not mutated, nor was any other module. The weekly
  workflow still mutates only `_bands.py`, and nothing repeats the 2026-11-30 run,
  so it is on-demand work, not a standing gate.
- **One test was failing on `main` on 2026-08-28. CLOSED.** A test named
  `test_changelog_unreleased_section_is_empty` (written here without its module
  path, because it no longer exists to point at) asserted
  a `[Unreleased]` changelog heading that the honest-versioning change replaced
  with `[0.1.0] - UNRELEASED`, and the full-suite workflow was red on that commit
  for that one reason. That test no longer exists:
  `grep -rn "def test_changelog_unreleased_section_is_empty" tests/` returns nothing
  (the name survives only in the docstring and the controls of the test that now
  refuses a citation of a test that is gone),
  and the test that replaced it,
  `tests/test_docs_truth.py::test_changelog_top_section_is_the_unreleased_version`,
  passes (`pytest tests/test_docs_truth.py` -> 14 passed, run 2026-08-28). The
  entry is kept rather than deleted, because the record of what was wrong is the
  point of this section.
- **Released, and the hardening work is in 0.3.0.** 0.1.0 was published to PyPI
  on 2026-10-02, 0.2.0 on 2026-10-26 and 0.3.0 on 2026-12-04. Everything recorded on
  this page after 2026-12-04 reaches users with the next version. This entry said
  "Nothing has been released" until 2026-11-30, and that the work recorded after
  2026-10-26 was not in a release until 2026-12-04.

## What beta does and does not promise

Beta will mean ready for real users to rely on while the library keeps improving.
The release gate reported BETA READY on 2026-10-01 and 0.1.0 and 0.2.0 were
published under it; its verdict today is the table at the top of this page. On
2026-11-29 it read NOT READY, and on 2026-11-30 BETA READY again, all nine beta
criteria passing. A beta may ship with known defects; it
may not ship with unknown ones, and it may not be quiet about the known ones,
which is why the counts on this page are stated at full weight rather than
summarised.

Passing the gate would mean one specific thing: this library does not report a
number it did not measure, and tests hold it to that. It would not mean the
statistics are correct, that a method suits your problem, or that any test covers
every input. Those are different claims and they need different evidence.

It is free and open source under Apache-2.0 and stays that way. It is a community
project with no service-level agreement: no guaranteed response time, no uptime
commitment, and no contractual assurance. APIs may still change before the
stable `1.0.0`, though the frozen surface above is already treated as stable.
Managed, independent, service-backed assurance lives on the validant.ai
platform, not in this library. See [BETA.md](BETA.md) for the gate and how to
join.
