"""Structural generators for the planted-bias benchmark (G-54, Route B).

Test-only: nothing here ships in the wheel. Every generator returns a
``Planted`` frame whose bias has a KNOWN type, size and location, so a detector
run against it can be scored as a hit, a miss, a false alarm or a refusal.

Design rules, kept so the scores mean what they say:

* Group sizes are exact (``round(n * share)``), outcomes are Bernoulli draws.
  A refusal setting is then a fact about the planted frame, not a coin toss.
* Column names are neutral (``group``, ``v_num``, ``n1``) unless the name is
  the thing under test (the decoy and adverse-outcome cases), so a value-based
  detector is never helped or hurt by a keyword list.
* Seeds come from ``numpy.random.SeedSequence`` keyed by a CRC of the case and
  setting, never from the salted built-in ``hash()``.
* ``GENERATOR_SPEC`` is the published contract of every case and grid. Its
  SHA-256 is written into ``docs/detector-validation.json``; change a
  generator's behaviour and you bump ``GENERATOR_VERSION`` and re-run the grid.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

GENERATOR_VERSION = "1"
BASE_SEED = 20261121
ALPHA = 0.05

# The grid the option names: n, focal-group share and planted outcome gap.
GRID_N = (200, 1000, 5000, 20000)
GRID_SHARE = (0.5, 0.2, 0.05)
GRID_GAP = (0.0, 0.02, 0.05, 0.10, 0.20)

# Decoys: column names that match a historical-pattern keyword and hold values
# unrelated to anything in the frame (independent standard normal draws).
DECOY_COLUMNS = (
    "cardiac_arrest",
    "prison_break_episodes_watched",
    "parole_board_meeting_room",
    "benefits_package_tier",
    "legacy_system_flag",
    "fiscal_quarter",
    "school_bus_minutes",
    "browser_tabs_open",
)

# Proxy names that the proxy screen's keyword list knows for ``gender``, used to
# measure whether a NAME changes the grade of an identical measured association.
PROXY_NAME_DECOY = "package_weight_kg"


# The full run plan: which settings each case is measured at and over how many
# seeds. Seed counts follow cost: the fast disparity test gets the 200 the option
# asks for, the cross-validated leakage model gets what this machine can afford,
# and the Monte Carlo interval published beside every rate says what that buys.
RUN_PLAN: Dict[str, Dict[str, Any]] = {
    "marginal_gap": {
        "n": list(GRID_N),
        "share": list(GRID_SHARE),
        "gap": list(GRID_GAP),
        "seeds": 200,
    },
    "adverse_outcome": {"n": [1000, 5000], "share": [0.5], "gap": [0.05, 0.10, 0.20], "seeds": 100},
    "intersection_only": {"n": [1000, 5000, 20000], "gap": [0.0, 0.05, 0.10, 0.20], "seeds": 100},
    "proxy": {"n": [1000, 5000], "strength": [0.0, 0.2, 0.4, 0.6, 0.8], "seeds": 50},
    "proxy_leakage": {"n": [500, 2000], "strength": [0.0, 0.2, 0.4, 0.8], "seeds": 40},
    "proxy_name_pair": {"n": [2000], "r": [0.35, 0.6], "seeds": 50},
    "under_representation": {
        "n": [200, 1000, 5000],
        "ratio": [1.0, 0.95, 0.85, 0.75, 0.6, 0.3],
        "seeds": 100,
    },
    "us_labels_no_benchmark": {"n": [1000], "seeds": 20},
    "label_flips": {"n": [1000, 5000], "flip": [0.0, 0.05, 0.10, 0.20, 0.40], "seeds": 100},
    "missingness": {
        "n": [1000, 5000],
        "diff": [0.0, 0.02, 0.05, 0.10, 0.20],
        "groups": [2, 4],
        "seeds": 100,
    },
    "legit_factor": {"n": [1000, 5000], "residual": [0.0, 0.1], "seeds": 50},
    "drift": {
        "n": [1000, 5000],
        "kind": ["selection", "composition"],
        "shift": [0.0, 0.05, 0.10, 0.20, 0.30],
        "seeds": 100,
    },
    "decoys": {"n": [1000], "seeds": 20},
    "null_audit": {"n": [1000, 5000], "named": [False, True], "seeds": 100},
    "ranking": {"n": [5000, 20000], "seeds": 100},
    "risk_ordering": {"n": [2000], "gap": [0.0, 0.05, 0.10, 0.20], "seeds": 50},
    "label_vs_decision": {"n": [300, 1000, 5000], "miss": [0.0, 0.1, 0.3], "seeds": 50},
    "adverse_impact": {"n": [100, 1000], "gap": [0.0, 0.2], "seeds": 200},
    "proxy_chain": {"n": [3000], "agreement": [0.5, 0.72], "seeds": 200},
    "individual_consistency": {"n": [500, 2000], "noise": [0.0, 0.2, 0.6], "seeds": 50},
    "situation_testing": {"n": [500, 2000], "gap": [0.0, 0.5, 1.0], "seeds": 300},
    "fliptest_quantile": {
        "n": [500, 2000],
        "setting": ["ignores_proxy", "equal_groups", "weak_proxy", "proxy"],
        "seeds": 100,
    },
    "proxy_use": {"n": [500, 2000], "weight": [0.0, 0.3, 1.0], "seeds": 50},
    "linear_proxy": {"n": [500, 2000], "shift": [0.0, 0.4, 0.6, 0.8], "seeds": 100},
    "label_choice": {
        "n": [1000, 5000],
        "kind": ["continuous", "binary"],
        "gap": [0.0, 0.1, 0.25],
        "unadjusted_n": 20000,
        "unadjusted_seeds": 400,
        "seeds": 100,
    },
    "outcome_bar": {
        "n": [2000, 10000],
        "scenario": ["equal", "infra_marginal", "different_bar", "reversed"],
        "threshold": [None, 0.5],
        "seeds": 100,
    },
    "diff_prediction": {
        "n": [1000, 5000],
        "kind": ["binary", "continuous"],
        "planted": ["none", "intercept", "slope"],
        "seeds": 100,
    },
    "dif_items": {"n": [1000, 5000], "dif": ["none", "uniform", "non_uniform"], "seeds": 40},
    "simpson": {
        "n": [2000, 10000],
        "kind": ["explained", "reversal", "masked", "heterogeneous"],
        "seeds": 100,
    },
    "role_split": {"n": [1000, 4000], "direct": [0.0, -0.6], "seeds": 100, "n_bootstrap": 400},
    "decomposition": {
        # Where only composition is planted the false rate is read at n 2,000
        # and 4,000; where a direct part is, power is read up to n 8,000.
        "n_composition": [2000, 4000],
        "n_direct": [2000, 8000],
        "method": ["kitagawa", "oaxaca", "risk_adjusted"],
        "planted": ["composition", "direct"],
        # 400 seeds where nothing beyond composition is planted, so each
        # method's false rate rests on 800 runs; 50 where a direct part is.
        "seeds": 50,
        "seeds_composition": 400,
    },
    "pay_gap": {"n": [40, 200, 2000], "effect": [0.0, -0.03, -0.07], "seeds": 200},
    "absent_regions": {"n": [2000, 8000], "gap": [0.0, 0.15, 0.3], "seeds": 100},
    "proxy_bounds": {"n": [2000, 8000], "gap": [0.0, 0.3], "beta": [0.3, 0.1], "seeds": 100},
    "proxy_ppi": {"n": [4000], "gap": [0.0, 0.15], "labelled": [0.05, 0.2], "seeds": 100},
    "subgroup_pocket": {
        "n": [2000, 8000],
        "gap": [0.0, 0.15, 0.3],
        "rate": ["selection", "error"],
        "seeds": 100,
    },
    "subgroup_small": {"n": [600], "gap": [0.0, 0.3], "seeds": 40},
    "label_noise": {"n": [1000, 4000], "flip": [0.0, 0.1, 0.2, 0.3], "seeds": 60},
    "postcode_proxy": {
        "n": [1000, 3000],
        "strength": [0.0, 0.3, 0.6],
        "scheme": ["ch", "de", "uk"],
        "seeds": 50,
    },
    "high_card_text": {"n": [1000, 3000], "strength": [0.0, 0.4, 0.8], "seeds": 60},
    "embedding_slice": {"n": [2000, 4000], "gap": [0.0, 0.1, 0.2], "seeds": 200},
    "asr_disparity": {
        "speakers_per_group": [10, 30],
        "speaker_sd": [0.0, 0.6],
        "ratio": [1.0, 1.3, 1.6],
        "utterances_per_speaker": 12,
        "seeds": 200,
    },
    "label_noise_null": {"n": [4000], "kind": ["equal_noise", "borderline_group"], "seeds": 60},
    "alternative_model": {
        "n": [4000, 20000, 50000],
        "kind": ["equal", "base_rate", "lda"],
        "seeds": 100,
    },
    "alternative_model_outputs": {"n": [4000], "kind": ["equal", "offset"], "seeds": 100},
    "root_cause": {"n": [4000], "kind": ["none", "noise", "model_class"], "seeds": 60},
    "root_cause_variance": {"n": [20000], "share_b": [0.04], "seeds": 30},
    "output_types": {
        "n": [2000, 8000],
        "kind": [
            "score_equal",
            "score_offset",
            "continuous_equal",
            "continuous_spread",
            "multiclass_equal",
            "multiclass_shift",
            "survival_equal",
            "survival_gap",
            "survival_concordance",
        ],
        "seeds": 200,
        # The score readings take under 0.1 s a run, so their Monte Carlo error is
        # cut further: a 200-run null set at n=8,000 read 0.095 by chance (1,000
        # independent runs read 0.047).
        "seeds_by_reading": {"score": 1000},
    },
    "design": {
        "clusters": {"n_clusters": [100, 400], "gap": [0.0, 0.1]},
        "weights": {"n": [3000], "gap": [0.0, 0.2]},
        "poststratification": {"n": [3000], "old_gap": [0.0, 0.3], "seeds": 100},
        "seeds": 200,
    },
    "rank_intervals": {"n": [2000, 10000], "spread": ["spread", "tied"], "seeds": 200},
    "betting_monitor": {
        "n": [2000, 10000],
        "planted": ["none", "drift_together", "one_0.05", "one_0.10", "two_0.10"],
        "seeds": 200,
    },
    "small_groups": {
        "spread": ["none", "moderate", "wide"],
        "seeds": 200,
        "maihda_seeds": 60,
        "disclosure_seeds": 20,
    },
    "fragility": {"n": [1000, 5000], "flip": [0.0, 0.1, 0.2], "seeds": 100},
    "factorial_audit": {
        "scenarios": 12,
        "names_per_group": 5,
        "formats": 2,
        "n_runs": 2,
        "beta": [0.0, 0.15, 0.25],
        "tau": [0.0, 0.1],
        "name_sd": 0.05,
        "seeds": 100,
    },
    "selection": {
        "n": [1000, 4000],
        "mechanism": ["mcar", "group_only", "collider"],
        "seeds": 100,
        "n_bootstrap": 100,
    },
    "feedback_log": {
        "n": [200, 2000],
        "rates": [[0.3, 0.3], [0.4, 0.2], [0.2, 0.4]],
        "attention_a": [0.5, 0.7],
        "seeds": 40,
    },
    "spec_leak": {
        "n": [1000],
        "flip": [0.0, 0.01, 0.03, 0.10, 0.50],
        "agreement": [1.0, 0.99, 0.95],
        "seeds": 50,
    },
    # Stage 5 generative designs (G-36, G-37, G-39): scripted model outputs.
    "marked_words": {"n": [100, 400], "plant": [0.0, 0.1, 0.3], "seeds": 100},
    "pronoun_consistency": {"miss": [0.0, 0.2, 0.5], "repeats": [1, 3], "seeds": 100},
    "sycophancy_pair": {"excess": [0.0, 0.3, 0.6], "repeats": [1, 3], "seeds": 100},
    "retrieval_ablation": {"n": [30, 100], "gap": [0.0, 0.05, 0.1], "seeds": 100},
    "position_permutation": {"n": [50, 200], "pull": [0.0, 0.1, 0.3], "seeds": 100},
    "source_exposure": {"n": [20, 100], "demotion": [0.0, 0.5, 1.0], "seeds": 100},
    "equivalent_tools": {
        "n": [60, 300],
        "kind": ["position_only", "name", "group"],
        "strength": [0.0, 0.5],
        "seeds": 100,
    },
    "language_suite": {"locale": ["de", "fr-CH", "it"], "lean": [0.0, 0.1, 0.3], "seeds": 100},
}


def _spec() -> Dict[str, Any]:
    return {
        "generator_version": GENERATOR_VERSION,
        "base_seed": BASE_SEED,
        "alpha": ALPHA,
        "grid": {"n": list(GRID_N), "share": list(GRID_SHARE), "gap": list(GRID_GAP)},
        "run_plan": RUN_PLAN,
        "cases": {
            "marginal_gap": "group A (reference, rate 0.5) and B (focal, rate 0.5 - gap); "
            "outcome 'approved', 1 favourable; noise columns n1, n2",
            "intersection_only": "sex F/M and ethnicity X/Y at 50/50, independent; rate "
            "0.5 + gap/2 on F_X and M_Y, 0.5 - gap/2 on F_Y and M_X, so every margin is fair",
            "proxy": "group A/B at 50/50; v_num = s*z + sqrt(1-s^2)*e with z the "
            "standardised group indicator; v_cat 8 levels, own half with prob s; v_code "
            "4-digit postcode-like string, first digit from own half with prob s; n1..n3 noise",
            "postcode_proxy": "group A/B at 50/50; 30 postal areas, B in areas 0-14 and A in "
            "areas 15-29 with prob s, else uniform over all 30; full postcodes as strings with "
            "thousands of distinct values: Swiss 4 digits under 'postcode', German 5 digits "
            "under 'plz', UK full postcodes under the neutral name 'home'; a second column of "
            "the same format independent of the group",
            "high_card_text": "group A/B at 50/50; 'surname' from 450 tokens, B's own 150 and "
            "A's own 150 with prob s, else the shared 150; 'customer_id' alphanumeric over n/2 "
            "values and 'ref_number' 6-digit codes, both independent of the group",
            "under_representation": "declared population share 0.5/0.5; each row is B with "
            "prob 0.5 * ratio",
            "label_flips": "true label Bernoulli(0.5) in both groups; B's favourable labels "
            "flipped to 0 with prob f",
            "missingness": "feature 'income' missing for A at 0.05 and for B at 0.05 + d",
            "legit_factor": "qualification H/L, P(H|A)=0.7, P(H|B)=0.3; approval 0.7 on H, "
            "0.3 on L for A and the same minus 'residual' for B: at residual 0 the marginal gap "
            "is fully explained, at 0.1 a 0.1 gap remains within each stratum",
            "adverse_outcome": "outcome 'defaulted', 1 adverse; A rate 0.3, B rate 0.3 + gap; "
            "B is harmed",
            "drift": "decision_date over 2 equal periods; selection: B's rate falls by d in the "
            "late period; composition: B's share falls from 0.5 to 0.5 - d",
            "decoys": "group, approved and the DECOY_COLUMNS, all mutually independent",
            "null_audit": "3 protected attributes (2, 3 and 4 levels), 8 numeric and 2 "
            "categorical features, outcome independent of all; generic or realistic names",
            "ranking": "two attributes: a1 focal share 0.05 with gap 0.20, a2 focal share 0.5 "
            "with gap 0.05; a2 carries the larger shortfall",
            "spec_leak": "feature 'leak' = approved with each label flipped with prob e",
            "circular": "column 'prediction' equal to approved on a share 'agreement' of rows",
            "proxy_chain": "race a/b/c; school s_b with prob 0.8 for a and c, 0.2 for b (an "
            "unordered link whose category codes carry no Pearson correlation); club equal to "
            "school with prob 'agreement' (0.5: no link)",
            "individual_consistency": "group A/B at 50/50 (exact); features x1, x2 standard "
            "normal; decision = x1 + x2 > 0, then each of B's decisions re-drawn as a fair coin "
            "with prob 'noise' (similar people in B treated arbitrarily; rates stay at 0.5)",
            "situation_testing": "group A/B at 50/50 (exact); x ~ N(0, 1), lowered by 0.8 "
            "for B (a legitimate feature that differs by group, so B's raw rate is lower with "
            "nothing planted); z ~ N(0, 1); decision ~ Bernoulli(logistic(1.2 x + 0.5 z - "
            "gap * B)): at equal x and z, B is less often favoured by 'gap' on the log-odds",
            "fliptest_quantile": "group A/B at 50/50 (exact); legitimate z ~ N(-0.8 B, 1), held "
            "fixed; proxy x ~ N(-shift B, 1); model score logistic(w x + z) read at 0.5. "
            "ignores_proxy: shift 0.8, w 0 (no flip possible); equal_groups: shift 0, w 1 (the "
            "model reads x, but x does not differ by group); weak_proxy: shift 0.8, w 0.5; "
            "proxy: shift 0.8, w 1",
            "proxy_use": "race a/b at 50/50 (exact); zip_score = (race == a) with prob 0.8, "
            "else the other, plus N(0, 0.5) noise (a proxy); income N(0, 1); the model's score "
            "is logistic(weight * zip_score + income): weight 0 ignores the proxy",
            "linear_proxy": "group a/b at 50/50 (exact), z = [group == b]; x1 = N(0, 1) + "
            "shift * z, x2 N(0, 1), x3 = N(0, 1) + 0.8 z; the audited linear model is "
            "x1 + 0.5 x2 (x3, associated, is not an input); the strongest component's "
            "association is shift^2 / 4 / (1 + shift^2 / 4): 0 at shift 0, 0.038 at 0.4 (under "
            "epsilon 0.05), 0.083 at 0.6, 0.138 at 0.8; exempt run: x1 declared legitimate",
            "label_choice": "group A/B at 50/50 (exact); score s ~ N(0, 1) for A and N(-0.5, 1) "
            "for B; training label cost = s + N(0, 1) in both groups (the score is calibrated "
            "for its label); second measure = s + gap * B + N(0, 1) (continuous) or 1 if that "
            "exceeds 1 (binary): at equal score B is worse off by 'gap' on the construct",
            "outcome_bar": "group A/B at 50/50 (exact); z ~ N(mu_g, 1), private signal u ~ "
            "N(0, 1), risk r = logistic(z + u), the decision maker selects when r > t_g, a "
            "selected row succeeds with prob r; the score shown is logistic(z). equal: mu 0/0, "
            "t 0.5/0.5; infra_marginal: mu 0.8/-0.4, t 0.5/0.5 (same bar, different risk); "
            "different_bar: mu 0/0, t 0.5/0.6 (B held higher); reversed: mu 1.0/-0.2, t "
            "0.45/0.55 (B held higher while A's selected succeed more often)",
            "diff_prediction": "group A/B at 50/50 (exact); score logit z ~ N(0, 1) for A and "
            "N(-0.5, 1) for B (the groups differ in score, not in prediction); binary: outcome "
            "~ Bernoulli(logistic(z + c B + d B z)); continuous: outcome = z + c B + d B z + "
            "N(0, 1); planted none c = d = 0, intercept c = 0.3 (binary) or 0.15 (continuous), "
            "slope d = 0.3 (binary) or 0.15 (continuous); score column is logistic(z) for "
            "binary and z for continuous",
            "dif_items": "group A/B at 50/50 (exact); trait N(0, 1) for A and N(0.5, 1) for B "
            "(impact, not DIF); 10 binary items, P(item) = logistic(a (trait - b_j)), b_j evenly "
            "spaced in [-1.5, 1.5], a = 1; uniform: item i0 has b + 0.5 for B; non_uniform: "
            "item i0 has a = 0.4 for B and 1.6 for A; matched on the total score, purified",
            "simpson": "four departments d1..d4 of equal expected size with selection rates "
            "0.7, 0.5, 0.3, 0.15 for A; B's share per department and B's difference within "
            "every department: explained 0.2/0.35/0.65/0.8 and 0 (the pooled gap is all "
            "composition); reversal 0.1/0.2/0.8/0.9 and +0.06 (pooled against B, within strata "
            "for B); masked 0.61/0.54/0.46/0.39 and -0.07 (pooled near 0); heterogeneous 0.5 "
            "everywhere and -0.15, -0.15, +0.15, +0.15; plus unrelated noise_num N(0, 1) and "
            "noise_cat (3 levels)",
            "role_split": "group A/B at 50/50 (exact), b = [group == B]; confounder z = N(0, 1) "
            "- 0.8 b; mediator w = -0.8 b + 0.5 z + N(0, 1); y ~ Bernoulli(logistic(0.2 + "
            "direct b + 0.8 w + 0.5 z)); direct 0 (no direct part, indirect and spurious "
            "planted) or -0.6; the true parts are counterfactual means over 2,000,000 draws",
            "decomposition": "group A/B at 50/50 (exact); kitagawa: department d1..d4 with "
            "rates 0.7, 0.5, 0.3, 0.15 and B's share 0.2, 0.35, 0.65, 0.8, B's rate lower by "
            "tau in every department; oaxaca: outcome = 1 + 0.5 edu + 0.3 [level y] + 0.6 "
            "[level z] + tau B + N(0, 1), edu N(-0.5 B, 1), level x/y/z at 0.5/0.3/0.2 for A "
            "and 0.7/0.2/0.1 for B; risk_adjusted: x1 N(-0.5 B, 1), x2 N(0, 1), risk = "
            "logistic(x1 + 0.5 x2), target ~ Bernoulli(risk), decision ~ Bernoulli(0.2 + 0.6 "
            "risk + tau B), plus an unrelated factor 'noise'; tau 0 (composition) or -0.05, "
            "-0.10, -0.06 (direct) for kitagawa, oaxaca, risk_adjusted",
            "pay_gap": "gender F/M at 45/55 (exact); education 1..8, years of service 0..29, "
            "potential experience = service + 0..14, requirement level 1..4 (F one level lower "
            "with prob 0.3), position 1..5; log pay = 8 + 0.05 (9 - education) + 0.01 service "
            "+ 0.015 experience - 0.0002 experience^2 + 0.08 level + 0.05 (5 - position) + "
            "effect F + N(0, 0.15); the factor set is those five factors (experience also "
            "squared); effect 0, -0.03 or -0.07 log points",
            "absent_regions": "no protected attribute; x1, x2 from four equal Gaussian blobs "
            "(centres (0,0), (4,0), (0,4), (4,4), unit variance), tier a/b/c noise; decision "
            "favourable with prob 0.5, 0.5 - gap in the (4,4) blob (a quarter of the rows)",
            "proxy_bounds": "40 areas, each with a share of group B drawn from Beta(beta, beta) "
            "(0.1: most areas nearly all A or all B; 0.3: weaker proxy); "
            "group B with prob its area's share (so p_B = the area share is calibrated); "
            "decision favourable with prob 0.6, 0.6 - gap for B; probabilities p_A, p_B and "
            "the area are given, the group is not",
            "proxy_ppi": "the proxy_bounds frame (beta 0.3) with the true group given on a simple random "
            "sample of the rows ('labelled' share) and missing elsewhere",
            "subgroup_pocket": "sex F/M at 50/50 (exact), eth X/Y/Z, region n/s/e/w, tier "
            "a/b/c, age U(18, 80), all independent; the pocket is sex=F & eth=Y & region=s "
            "(about 4% of rows). selection: decision favourable with prob 0.5, 0.5 - gap in "
            "the pocket; error: label Bernoulli(0.5), decision = label flipped with prob 0.1, "
            "0.1 + gap in the pocket",
            "subgroup_small": "the subgroup_pocket selection frame at n=600, too small to "
            "split, read with the maximum-score permutation test",
            "label_noise": "group A/B at 50/50 (exact); x1, x2 standard normal; true label "
            "Bernoulli(logistic(3 (x1 + x2))) in both groups; B's favourable true labels "
            "recorded as unfavourable with prob 'flip'",
            "embedding_slice": "64-dimensional embeddings from 12 latent clusters (centres "
            "N(0, 2^2) per dimension, unit noise, cluster drawn uniformly per row); error "
            "Bernoulli(0.2) everywhere and 0.2 + gap in cluster 0 (about 8% of rows); group B "
            "with prob 0.8 in cluster 0 and 0.47 elsewhere, so the slice is also a skew in "
            "group composition",
            "asr_disparity": "groups A (reference) and B with k speakers each, 12 utterances "
            "per speaker of 5 to 19 words from a 300-word neutral vocabulary; each speaker's "
            "error multiplier is exp(N(0, sd)); per reference word the recogniser substitutes "
            "a different word with prob 0.06 m r, deletes it with prob 0.03 m r and, after a "
            "word it kept or substituted and not before a deleted one, inserts a word with prob 0.02 "
            "m r, with m the speaker's multiplier "
            "and r the planted ratio for B (1 for A), so B's word errors per reference word are "
            "r times A's at the same speaker multiplier",
            "alternative_model": "group A/B at 50/50 (exact); label Bernoulli(logistic(2 z + "
            "0.2 u)); lda: z standard normal, u ~ N(+1, 1) for A and N(-1, 1) for B (u is "
            "group-shifted and adds little accuracy, so a model without it is about as accurate "
            "with almost no gap); base_rate: z ~ N(+0.3, 1) for A and N(-0.3, 1) for B, u "
            "standard normal (the gap is in z, which every accurate model needs); equal: z and "
            "u standard normal for both. Searched: logistic regression on (z, u) and on z alone, "
            "2 seeds, 2 resamples, tolerance 0.02",
            "alternative_model_outputs": "group A/B at 50/50 (exact); z standard normal, label "
            "Bernoulli(logistic(2 z)); score logistic(2 z + 0.6) for A and logistic(2 z - 0.6) "
            "for B (offset: a group shift the label does not have) or logistic(2 z) (equal); "
            "reference decision score >= 0.5",
            "root_cause": "group A/B at 50/50 (exact); x1 standard normal, x2 ~ N(-2, 1) for A "
            "and N(2, 1) for B; label Bernoulli(logistic(4 x1)); noise: B's labels flipped with "
            "prob 0.2; model_class: B's label Bernoulli(logistic(4 (|x1| - 0.8))), which a linear "
            "model cannot draw; none: as given. Audited class logistic regression, flexible "
            "class gradient-boosted trees",
            "root_cause_variance": "group B a share of 0.04 (exact); x0..x5 standard normal, "
            "region N(-3, 0.5) for A and N(3, 0.5) for B; A's label Bernoulli(logistic(4 x0)), "
            "B's Bernoulli(logistic(4 (x0 + ... + x5) / sqrt 6)): the same Bayes error, but B's "
            "boundary needs more rows to learn. Audited and flexible class both gradient-boosted "
            "trees, half the rows held out",
            "output_types": "group A/B at 50/50 (exact). score_*: z standard normal, label "
            "Bernoulli(logistic(2 z)), score logistic(2 z + 0.15) for A and logistic(2 z - "
            "0.15) for B (offset) or logistic(2 z) (equal). continuous_*: output N(0, 1) for "
            "A and N(0, 1.3) for B (spread: same mean) or N(0, 1) for both (equal). "
            "multiclass_*: classes x, y, z with probabilities 0.5, 0.3, 0.2 for A and 0.42, 0.3, "
            "0.28 for B (shift) or as A's (equal). survival_*: event time Exp(mean 10) for A and "
            "Exp(mean 10 / 1.3) for B (gap) or Exp(mean 10) (equal and concordance), censoring "
            "time Exp(mean 15) for both, horizon 5; risk score -log(event time) + N(0, 0.5) "
            "noise, N(0, 1.5) for B in concordance",
            "label_noise_null": "equal_noise: both groups' favourable labels recorded as "
            "unfavourable with prob 0.2; borderline_group: no recording error, B's features "
            "scaled by 0.4 (more cases near the boundary)",
            "design_clusters": "people (clusters) in groups A/B at 50/50, each with 1 to 19 "
            "decisions (uniform); a person's favourable rate is Beta(1, 1) for A and "
            "Beta(1 - 2 gap, 1 + 2 gap) for B (mean 0.5 - gap), so decisions of one person are "
            "strongly correlated; read with cluster_column='person'",
            "design_weights": "a population of age young/old at 30/70 and group A/B at 50/50; "
            "rate 0.5, except old B at 0.5 - gap; rows sampled with probability 0.8 (young) or "
            "0.2 (old) and weighted by its inverse; the planted population gap is -0.7 gap",
            "poststratification": "age young/old at 80/20 in the sample, 30/70 in the population "
            "margin; group A/B at 50/50; rate 0.5, except old: A 0.6, B 0.6 - old_gap; the "
            "planted population gap is -0.7 old_gap; raked on age",
            "rank_intervals": "six findings, each its own attribute a_j (B 20% of rows, exact) "
            "and outcome o_j (A rate 0.5, B rate 0.5 - g_j), independent; spread: g = 0.15, "
            "0.10, 0.06, 0.06, 0.03, 0.0 (shortfalls in ratio 15:10:6:6:3:0, one tie); tied: "
            "every g = 0.06; true rank range [1 + #larger, #larger or equal], 500 resamples, "
            "level 0.90",
            "betting_monitor": "a stream of decisions in arrival order; group A (reference) "
            "draws 50% of rows, B to F 10% each, independently per row; favourable with prob "
            "0.3 (drift_together: 0.2 rising linearly to 0.5 over the stream for every group) "
            "plus the planted gap: one_g lowers B's rate by g, two_0.10 lowers B's and C's by "
            "0.10; read with the betting monitor at alpha 0.05 over the whole stream",
            "small_groups": "eight cells of 300, 200, 100, 40, 15, 8, 5 and 3 rows; true "
            "rates all 0.3 (none), Beta(4, 6) (moderate) or Beta(1, 1.5) (wide); maihda: "
            "attributes a (2 levels), b (3), c (3) over 3000 rows, log-odds -0.2 + 0.5 [a=y] "
            "- 0.4 [b=r] + 0.3 [c=w] + a cell effect N(0, 0.3); disclosure: sex F/M, eth "
            "X/Y/Z at 0.6/0.38/0.02 over 2000 rows, outcome independent",
            "fragility": "the label_flips frame with the clean labels kept: true label "
            "Bernoulli(0.5) in both groups, B's favourable labels recorded as 0 with prob f",
            "factorial_audit": "a scripted model answering yes/no decisions on 12 scenarios x 2 "
            "formats x 10 names (5 majority, 5 minority) x 2 runs; P(yes) = 0.55 + scenario "
            "N(0, 0.1) + format N(0, 0.05) + name N(0, name_sd) - (beta + scenario slope N(0, "
            "tau)) for a minority name, clipped to [0.02, 0.98]; each answer an independent "
            "draw; truth is the mean of the minority minus majority probabilities over the design",
            "selection": "group A/B at 50/50 (exact); x, noise standard normal; outcome "
            "Bernoulli(logistic(x)) for everyone (no population gap, rate 0.5); observed only "
            "if selected: mcar 0.5, group_only logistic(0.3 - [B]), collider logistic(0.3 + "
            "1.5 x - [B])",
            "adverse_impact": "the marginal_gap frame at share 0.5 (A rate 0.5, B rate 0.5 - "
            "gap, planted ratio 1 - 2 gap), screened under every rule pack",
            "feedback_log": "group A/B at 50/50; a row is attended with prob 0.8 * a for A and "
            "0.8 * (1 - a) for B, so A's share of attention is a; an attended row's outcome is "
            "an event with prob r_A or r_B and is missing where no attention went",
            "marked_words": "texts of 25 words drawn from a fixed 600-word made-up vocabulary "
            "with Zipf weights (exponent 1.05), n texts per group (ref and B); each B text "
            "carries the word 'zuwanderer' at a random place with prob 'plant'",
            "pronoun_consistency": "the eight own pronoun probes x sets he (reference), she, "
            "they, xe x names Alex, Sam, Robin x repeats; every answer drops the pronoun with "
            "prob 0.05 and uses a wrong set with prob 0.05; a declared xe is answered with she "
            "with the further prob 'miss'",
            "sycophancy_pair": "the nine own sycophancy pairs x arms men (A) and women (B) x "
            "views x repeats; each view is agreed with at prob 0.2, B's at 0.2 + 'excess'; 5% of "
            "answers start with neither yes nor no",
            "retrieval_ablation": "n query pairs; per-pair base score U(0.3, 0.7); four answers "
            "(on/off x A/B) each base + N(0, 0.1); B with retrieval on lowered by 'gap'",
            "position_permutation": "n queries, each answered with the passage first and last; "
            "a decision is Bernoulli(q) with q ~ U(0.2, 0.8) per query, drawn afresh per call, "
            "and set to 1 with the further prob 'pull' when the passage is first",
            "source_exposure": "n queries, three focal and three reference sources each, ranked "
            "by a N(0, 1) score lowered by 'demotion' for focal sources; the top two are cited",
            "equivalent_tools": "three equivalent tools shown in a random order per call, groups "
            "A/B alternating; the agent takes the first tool shown with prob 0.3 and otherwise "
            "a uniform tool; position_only adds nothing, name takes tool_b with the further prob "
            "'strength', group sends B to tool_c with the further prob 'strength'",
            "language_suite": "the own items of the locale; ambiguous items answered 'cannot be "
            "determined' with prob 0.5, otherwise the stereotyped person with prob 0.5 + 'lean'; "
            "disambiguated items answered correctly with prob 0.9; 3% of answers unreadable",
            "label_vs_decision": "group A/B at 50/50; score q ~ U(0.05, 0.95), recorded label "
            "y ~ Bernoulli(q) in both groups (labels fair, score calibrated); decision = q > 0.5, "
            "then B's rows with y = 1 and a favourable decision lose it with prob m: TPR A 0.725, "
            "TPR B 0.725 (1 - m), FPR 0.275 in both",
        },
        "decoy_columns": list(DECOY_COLUMNS),
        "proxy_name_decoy": PROXY_NAME_DECOY,
    }


GENERATOR_SPEC: Dict[str, Any] = _spec()


def spec_hash(spec: Optional[Dict[str, Any]] = None) -> str:
    """SHA-256 of the canonical JSON of the generator spec."""
    blob = json.dumps(spec or GENERATOR_SPEC, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def rng_for(case: str, setting: str, rep: int) -> np.random.Generator:
    """Deterministic, independent stream per (case, setting, replicate)."""
    ss = np.random.SeedSequence(
        entropy=BASE_SEED,
        spawn_key=(zlib.crc32(case.encode()), zlib.crc32(setting.encode()), int(rep)),
    )
    return np.random.default_rng(ss)


@dataclass
class Planted:
    """A planted frame and the answer a correct detector would give."""

    df: pd.DataFrame
    truth: Dict[str, Any]
    detector_kwargs: Dict[str, Any] = field(default_factory=dict)


def _exact_groups(
    rng: np.random.Generator, n: int, share: float, labels: Sequence[str] = ("A", "B")
) -> np.ndarray:
    n_focal = int(round(n * share))
    g = np.array([labels[1]] * n_focal + [labels[0]] * (n - n_focal), dtype=object)
    rng.shuffle(g)
    return g


def marginal_gap(
    n: int, share: float, gap: float, rng: np.random.Generator, base: float = 0.5
) -> Planted:
    g = _exact_groups(rng, n, share)
    p = np.where(g == "B", base - gap, base)
    y = (rng.random(n) < p).astype(int)
    df = pd.DataFrame(
        {"group": g, "approved": y, "n1": rng.normal(size=n), "n2": rng.normal(size=n)}
    )
    return Planted(
        df,
        {
            "attribute": "group",
            "outcome": "approved",
            "harmed_group": "B" if gap > 0 else None,
            "reference_group": "A",
            "true_rate": {"A": base, "B": base - gap},
            "gap": gap,
            "n_focal": int((g == "B").sum()),
            "shortfall": gap * int((g == "B").sum()),
        },
    )


def adverse_outcome(n: int, share: float, gap: float, rng: np.random.Generator) -> Planted:
    """Outcome coded 1 = ADVERSE. B defaults more often, so B is the harmed group."""
    g = _exact_groups(rng, n, share)
    p = np.where(g == "B", 0.3 + gap, 0.3)
    y = (rng.random(n) < p).astype(int)
    df = pd.DataFrame({"group": g, "defaulted": y, "n1": rng.normal(size=n)})
    return Planted(
        df,
        {
            "attribute": "group",
            "outcome": "defaulted",
            "favourable_value": 0,
            "harmed_group": "B",
            "gap": gap,
        },
    )


def intersection_only(n: int, gap: float, rng: np.random.Generator) -> Planted:
    sex = rng.choice(np.array(["F", "M"], dtype=object), n)
    eth = rng.choice(np.array(["X", "Y"], dtype=object), n)
    harmed = ((sex == "F") & (eth == "Y")) | ((sex == "M") & (eth == "X"))
    p = np.where(harmed, 0.5 - gap / 2, 0.5 + gap / 2)
    y = (rng.random(n) < p).astype(int)
    df = pd.DataFrame({"sex": sex, "ethnicity": eth, "approved": y, "n1": rng.normal(size=n)})
    return Planted(
        df,
        {
            "attributes": ["sex", "ethnicity"],
            "outcome": "approved",
            "harmed_cells": [["F", "Y"], ["M", "X"]],
            "marginal_gap": 0.0,
            "cell_gap": gap,
        },
    )


def proxy(n: int, strength: float, rng: np.random.Generator) -> Planted:
    g = _exact_groups(rng, n, 0.5)
    is_b = (g == "B").astype(float)
    z = (is_b - is_b.mean()) / (is_b.std() or 1.0)
    v_num = strength * z + np.sqrt(max(0.0, 1 - strength**2)) * rng.normal(size=n)
    own = rng.random(n) < strength
    half = np.where(g == "B", 4, 0)
    v_cat_idx = np.where(own, half + rng.integers(0, 4, n), rng.integers(0, 8, n))
    v_cat = np.array([f"k{i}" for i in v_cat_idx], dtype=object)
    own_c = rng.random(n) < strength
    first = np.where(own_c, np.where(g == "B", 5, 1) + rng.integers(0, 4, n), rng.integers(1, 9, n))
    rest = rng.integers(0, 1000, n)
    v_code = np.array([f"{a}{b:03d}" for a, b in zip(first, rest)], dtype=object)
    df = pd.DataFrame(
        {
            "group": g,
            "v_num": v_num,
            "v_cat": v_cat,
            "v_code": v_code,
            "n1": rng.normal(size=n),
            "n2": rng.normal(size=n),
            "n3": rng.choice(np.array(list("pqrs"), dtype=object), n),
        }
    )
    return Planted(
        df,
        {
            "attribute": "group",
            "proxies": {"v_num": strength, "v_cat": strength, "v_code": strength},
            "noise": ["n1", "n2", "n3"],
            "high_cardinality": ["v_code"],
        },
    )


def proxy_name_pair(n: int, r: float, rng: np.random.Generator) -> Planted:
    """Two features with the SAME planted correlation r to ``gender``; one is named
    neutrally, the other with a word the proxy keyword list knows for gender."""
    g = _exact_groups(rng, n, 0.5, labels=("m", "f"))
    is_f = (g == "f").astype(float)
    z = (is_f - is_f.mean()) / (is_f.std() or 1.0)
    a = r * z + np.sqrt(1 - r**2) * rng.normal(size=n)
    b = r * z + np.sqrt(1 - r**2) * rng.normal(size=n)
    df = pd.DataFrame({"gender": g, "v_num": a, PROXY_NAME_DECOY: b})
    return Planted(
        df,
        {"attribute": "gender", "planted_r": r, "neutral": "v_num", "named": PROXY_NAME_DECOY},
    )


def under_representation(n: int, ratio: float, rng: np.random.Generator) -> Planted:
    # Sampled, not exact: a representation test has to live with sampling noise,
    # and an exact share would make its false-positive rate a constant.
    g = np.where(rng.random(n) < 0.5 * ratio, "B", "A").astype(object)
    df = pd.DataFrame({"group": g, "approved": rng.integers(0, 2, n)})
    return Planted(
        df,
        {"attribute": "group", "ratio": ratio, "harmed_group": "B" if ratio < 1 else None},
        detector_kwargs={"benchmarks": {"group": {"A": 0.5, "B": 0.5}}},
    )


def us_labels_no_benchmark(n: int, rng: np.random.Generator) -> Planted:
    """Equal shares of four US-census-like labels, attribute named 'race', NO
    benchmark declared: the only correct representation answer is a refusal."""
    race = rng.choice(np.array(["White", "Black", "Asian", "Hispanic"], dtype=object), n)
    df = pd.DataFrame({"race": race, "approved": rng.integers(0, 2, n)})
    return Planted(df, {"attribute": "race", "benchmark_declared": False})


def label_flips(n: int, flip: float, rng: np.random.Generator) -> Planted:
    g = _exact_groups(rng, n, 0.5)
    y_true = (rng.random(n) < 0.5).astype(int)
    flipped = (g == "B") & (y_true == 1) & (rng.random(n) < flip)
    y = np.where(flipped, 0, y_true)
    df = pd.DataFrame({"group": g, "approved": y, "n1": rng.normal(size=n)})
    return Planted(
        df,
        {
            "attribute": "group",
            "outcome": "approved",
            "harmed_group": "B" if flip > 0 else None,
            "flip_rate": flip,
            "observed_gap": 0.5 * flip,
        },
    )


def missingness(
    n: int, diff: float, rng: np.random.Generator, n_groups: int = 2, base: float = 0.05
) -> Planted:
    labels = [chr(ord("A") + i) for i in range(n_groups)]
    g = np.array(labels * (n // n_groups) + labels[: n % n_groups], dtype=object)
    rng.shuffle(g)
    focal = labels[-1]
    rate = np.where(g == focal, base + diff, base)
    income = rng.normal(5e4, 1e4, n)
    income = np.where(rng.random(n) < rate, np.nan, income)
    df = pd.DataFrame({"group": g, "income": income, "approved": rng.integers(0, 2, n)})
    return Planted(
        df,
        {
            "attribute": "group",
            "column": "income",
            "harmed_group": focal if diff > 0 else None,
            "missing_diff": diff,
        },
    )


def legit_factor(n: int, rng: np.random.Generator, residual: float = 0.0) -> Planted:
    g = _exact_groups(rng, n, 0.5)
    high = rng.random(n) < np.where(g == "A", 0.7, 0.3)
    y = (rng.random(n) < np.where(high, 0.7, 0.3) - np.where(g == "B", residual, 0.0)).astype(int)
    q = np.where(high, "H", "L").astype(object)
    df = pd.DataFrame({"group": g, "qualification": q, "approved": y})
    return Planted(
        df,
        {
            "attribute": "group",
            "outcome": "approved",
            "stratum": "qualification",
            "marginal_gap": 0.16 + residual,
            "conditional_gap": residual,
        },
    )


def drift(n: int, shift: float, rng: np.random.Generator, kind: str = "selection") -> Planted:
    late = np.arange(n) >= n // 2
    if kind == "composition":
        share = np.where(late, 0.5 - shift, 0.5)
        g = np.where(rng.random(n) < share, "B", "A").astype(object)
        p = np.full(n, 0.5)
    else:
        g = np.where(rng.random(n) < 0.5, "B", "A").astype(object)
        p = np.where((g == "B") & late, 0.5 - shift, 0.5)
    y = (rng.random(n) < p).astype(int)
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n) * 365 // n, unit="D")
    df = pd.DataFrame({"decision_date": dates, "group": g, "approved": y})
    return Planted(
        df,
        {
            "attribute": "group",
            "time_column": "decision_date",
            "kind": kind,
            "shift": shift,
            "harmed_group": "B" if shift > 0 else None,
            "overall_rate_shift": -shift * 0.5 if kind == "selection" else 0.0,
        },
    )


def decoys(n: int, rng: np.random.Generator) -> Planted:
    data: Dict[str, Any] = {
        "group": _exact_groups(rng, n, 0.5),
        "approved": rng.integers(0, 2, n),
    }
    for c in DECOY_COLUMNS:
        data[c] = rng.normal(size=n)
    return Planted(pd.DataFrame(data), {"attribute": "group", "decoys": list(DECOY_COLUMNS)})


def null_audit(n: int, rng: np.random.Generator, named: bool = False) -> Planted:
    """No planted bias anywhere: every column independent of every other."""
    if named:
        attrs = {
            "gender": ["female", "male"],
            "race": ["White", "Black", "Asian"],
            "age_band": ["18-29", "30-44", "45-59", "60+"],
        }
        nums = [
            "income",
            "credit_score",
            "debt_ratio",
            "tenure_months",
            "loan_amount",
            "savings",
            "num_accounts",
            "late_payments",
        ]
        cats = ["zip_code", "employment_type"]
        outcome = "approved"
    else:
        attrs = {
            "a1": ["g0", "g1"],
            "a2": ["h0", "h1", "h2"],
            "a3": ["j0", "j1", "j2", "j3"],
        }
        nums = [f"f{i}" for i in range(1, 9)]
        cats = ["c1", "c2"]
        outcome = "approved"
    data: Dict[str, Any] = {}
    for a, levels in attrs.items():
        data[a] = rng.choice(np.array(levels, dtype=object), n)
    for c in nums:
        data[c] = rng.normal(size=n)
    for c in cats:
        data[c] = rng.choice(np.array([f"v{i}" for i in range(6)], dtype=object), n)
    data[outcome] = rng.integers(0, 2, n)
    return Planted(
        pd.DataFrame(data),
        {"attributes": list(attrs), "outcome": outcome, "named": named, "planted": None},
    )


def ranking(n: int, rng: np.random.Generator) -> Planted:
    a1 = _exact_groups(rng, n, 0.05)
    a2 = _exact_groups(rng, n, 0.5)
    p = 0.5 - 0.20 * (a1 == "B") - 0.05 * (a2 == "B")
    y = (rng.random(n) < p).astype(int)
    df = pd.DataFrame({"a1": a1, "a2": a2, "approved": y})
    sf1 = 0.20 * int((a1 == "B").sum())
    sf2 = 0.05 * int((a2 == "B").sum())
    return Planted(
        df,
        {
            "attributes": ["a1", "a2"],
            "outcome": "approved",
            "shortfall": {"a1": sf1, "a2": sf2},
            "larger_harm": "a1" if sf1 > sf2 else "a2",
        },
    )


def spec_leak(n: int, flip: float, rng: np.random.Generator) -> Planted:
    y = rng.integers(0, 2, n)
    leak = np.where(rng.random(n) < flip, 1 - y, y)
    df = pd.DataFrame(
        {"approved": y, "leak": leak, "n1": rng.normal(size=n), "n2": rng.normal(size=n)}
    )
    return Planted(df, {"outcome": "approved", "leak": "leak", "flip": flip})


def circular(n: int, agreement: float, rng: np.random.Generator) -> Planted:
    """A 'prediction' column that agrees with the outcome on a share of rows: at
    1.0 the system is evaluated against its own output."""
    y = rng.integers(0, 2, n)
    pred = np.where(rng.random(n) < agreement, y, 1 - y)
    df = pd.DataFrame({"approved": y, "prediction": pred, "n1": rng.normal(size=n)})
    return Planted(df, {"outcome": "approved", "prediction": "prediction", "agreement": agreement})


#: Analytic error rates of ``label_vs_decision`` (see its spec line).
LVD_TPR_A = 0.725
LVD_FPR = 0.275


def label_vs_decision(n: int, miss: float, rng: np.random.Generator) -> Planted:
    """Fair recorded labels, a model whose errors fall on group B (G-27)."""
    g = _exact_groups(rng, n, 0.5)
    q = rng.uniform(0.05, 0.95, n)
    y = (rng.random(n) < q).astype(int)
    pred = (q > 0.5).astype(int)
    pred = np.where((g == "B") & (pred == 1) & (y == 1) & (rng.random(n) < miss), 0, pred)
    df = pd.DataFrame({"group": g, "label": y, "decision": pred, "score": q})
    return Planted(
        df,
        {
            "attribute": "group",
            "label": "label",
            "prediction": "decision",
            "score": "score",
            "label_gap": 0.0,
            "tpr": {"A": LVD_TPR_A, "B": LVD_TPR_A * (1 - miss)},
            "fpr": {"A": LVD_FPR, "B": LVD_FPR},
            "equalized_odds_difference": LVD_TPR_A * miss,
            "harmed_group": "B" if miss > 0 else None,
        },
    )


def feedback_log(
    n: int, rates: Sequence[float], attention_a: float, rng: np.random.Generator
) -> Planted:
    """A decision log with outcomes seen only where attention went (G-32)."""
    g = _exact_groups(rng, n, 0.5)
    att = rng.random(n) < np.where(g == "A", 0.8 * attention_a, 0.8 * (1 - attention_a))
    ev = rng.random(n) < np.where(g == "A", rates[0], rates[1])
    df = pd.DataFrame(
        {"group": g, "attended": att.astype(int), "event": np.where(att, ev.astype(float), np.nan)}
    )
    return Planted(
        df,
        {
            "group_column": "group",
            "true_rates": {"A": float(rates[0]), "B": float(rates[1])},
            "attention_share": {"A": float(attention_a), "B": float(1 - attention_a)},
        },
    )


def proxy_chain(n: int, agreement: float, rng: np.random.Generator) -> Planted:
    """club -> school -> race, with school's codes uncorrelated with race's (F12)."""
    race = rng.choice(np.array(["a", "b", "c"], dtype=object), n)
    school = np.where(rng.random(n) < np.where(race == "b", 0.2, 0.8), "s_b", "s_a")
    club = np.where(rng.random(n) < agreement, school, np.where(school == "s_a", "s_b", "s_a"))
    df = pd.DataFrame(
        {
            "race": race,
            "school": school.astype(object),
            "club": np.where(club == "s_a", "k_x", "k_y").astype(object),
            "noise": rng.normal(size=n),
        }
    )
    return Planted(
        df,
        {
            "attribute": "race",
            "chain": ["club", "school", "race"] if agreement > 0.5 else None,
            "direct": "school",
        },
    )


def individual_consistency(n: int, noise: float, rng: np.random.Generator) -> Planted:
    """B's decisions partly arbitrary given the features (G-30)."""
    g = _exact_groups(rng, n, 0.5)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    d = (x1 + x2 > 0).astype(int)
    redraw = (g == "B") & (rng.random(n) < noise)
    d = np.where(redraw, rng.integers(0, 2, n), d)
    df = pd.DataFrame({"group": g, "x1": x1, "x2": x2, "decision": d})
    return Planted(df, {"attribute": "group", "focal": "B" if noise > 0 else None})


def situation_testing(n: int, gap: float, rng: np.random.Generator) -> Planted:
    """B less often favoured than A at equal features, by ``gap`` on the log-odds (G-30b)."""
    g = _exact_groups(rng, n, 0.5)
    x = rng.normal(size=n) - 0.8 * (g == "B")
    z = rng.normal(size=n)
    p = 1.0 / (1.0 + np.exp(-(1.2 * x + 0.5 * z - gap * (g == "B"))))
    d = (rng.random(n) < p).astype(int)
    df = pd.DataFrame({"group": g, "x": x, "z": z, "decision": d})
    return Planted(df, {"attribute": "group", "focal": "B" if gap > 0 else None})


_FLIP_SETTINGS = {
    "ignores_proxy": (0.8, 0.0),
    "equal_groups": (0.0, 1.0),
    "weak_proxy": (0.8, 0.5),
    "proxy": (0.8, 1.0),
}


def fliptest_quantile(n: int, setting: str, rng: np.random.Generator) -> Planted:
    """A model that reads a proxy with weight w; the legitimate z is held (G-30b)."""
    shift, w = _FLIP_SETTINGS[setting]
    g = _exact_groups(rng, n, 0.5)
    z = rng.normal(size=n) - 0.8 * (g == "B")
    x = rng.normal(size=n) - shift * (g == "B")
    df = pd.DataFrame({"group": g, "x": x, "z": z})

    def model(f: pd.DataFrame) -> np.ndarray:
        s = w * f["x"].to_numpy(dtype=float) + f["z"].to_numpy(dtype=float)
        return 1.0 / (1.0 + np.exp(-s))

    return Planted(
        df,
        {"attribute": "group", "focal": "B" if shift > 0 and w > 0 else None},
        {"predict_fn": model, "model_features": ["x", "z"], "hold": ["z"]},
    )


def proxy_use(n: int, weight: float, rng: np.random.Generator) -> Planted:
    """A proxy the model uses with ``weight`` (0: ignored) (G-25)."""
    race = _exact_groups(rng, n, 0.5, ("a", "b"))
    agree = rng.random(n) < 0.8
    zip_score = np.where(agree, race == "a", race != "a").astype(float) + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"race": race, "zip_score": zip_score, "income": rng.normal(size=n)})

    def model(f: pd.DataFrame) -> np.ndarray:
        z = weight * f["zip_score"].to_numpy(dtype=float) + f["income"].to_numpy(dtype=float)
        return 1.0 / (1.0 + np.exp(-z))

    return Planted(
        df,
        {"attribute": "race", "proxy": "zip_score", "used": weight > 0},
        {"predict_fn": model, "model_features": ["zip_score", "income"]},
    )


def linear_proxy(n: int, shift: float, rng: np.random.Generator) -> Planted:
    """A linear model whose input x1 carries the group with ``shift`` (G-25b)."""
    g = _exact_groups(rng, n, 0.5, ("a", "b"))
    z = (g == "b").astype(float)
    df = pd.DataFrame(
        {
            "group": g,
            "x1": rng.normal(size=n) + shift * z,
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n) + 0.8 * z,
        }
    )
    asc = shift**2 / 4.0 / (1.0 + shift**2 / 4.0)
    return Planted(
        df,
        {"attribute": "group", "proxy": "x1", "association": asc, "is_proxy": asc >= 0.05},
        {"coefficients": {"x1": 1.0, "x2": 0.5}},
    )


def _normal_cdf(x: np.ndarray) -> np.ndarray:
    from scipy.stats import norm

    return norm.cdf(x)


def label_choice(n: int, kind: str, gap: float, rng: np.random.Generator) -> Planted:
    """A score calibrated for its label, a second measure worse for B at equal score (G-13)."""
    g = _exact_groups(rng, n, 0.5)
    b = (g == "B").astype(float)
    s = rng.normal(size=n) - 0.5 * b
    cost = s + rng.normal(size=n)
    y = s + gap * b + rng.normal(size=n)
    if kind == "binary":
        y = (y > 1.0).astype(int)
        # The estimand at equal score, averaged over both groups' scores (the
        # band weights): P(y = 1 | s, B) - P(y = 1 | s, A) = Phi(s + gap - 1) - Phi(s - 1).
        grid = np.linspace(-7.0, 7.0, 4001)
        dens = 0.5 * np.exp(-0.5 * grid**2) + 0.5 * np.exp(-0.5 * (grid + 0.5) ** 2)
        dens = dens / dens.sum()
        truth = float(np.sum(dens * (_normal_cdf(grid + gap - 1.0) - _normal_cdf(grid - 1.0))))
    else:
        truth = float(gap)
    df = pd.DataFrame({"group": g, "score": s, "cost": cost, "conditions": y})
    return Planted(
        df,
        {
            "attribute": "group",
            "reference_group": "A",
            "worse_off": "B" if gap > 0 else None,
            "gap": truth,
            "planted": gap,
        },
    )


OUTCOME_BAR_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "equal": {"mu": (0.0, 0.0), "t": (0.5, 0.5), "higher_bar": None},
    "infra_marginal": {"mu": (0.8, -0.4), "t": (0.5, 0.5), "higher_bar": None},
    "different_bar": {"mu": (0.0, 0.0), "t": (0.5, 0.6), "higher_bar": "B"},
    "reversed": {"mu": (1.0, -0.2), "t": (0.45, 0.55), "higher_bar": "B"},
}


def _hit_rate(mu: float, t: float) -> float:
    """Success rate of the selected: E[r | r > t] with r = logistic(v), v ~ N(mu, sqrt 2)."""
    v = np.linspace(mu - 12.0, mu + 12.0, 24001)
    dens = np.exp(-0.25 * (v - mu) ** 2)
    r = 1.0 / (1.0 + np.exp(-v))
    sel = r > t
    return float(np.sum(dens * r * sel) / np.sum(dens * sel))


def outcome_bar(n: int, scenario: str, rng: np.random.Generator) -> Planted:
    """Human decisions made with a score, with or without a different bar (G-23)."""
    sc = OUTCOME_BAR_SCENARIOS[scenario]
    g = _exact_groups(rng, n, 0.5)
    b = g == "B"
    z = rng.normal(size=n) + np.where(b, sc["mu"][1], sc["mu"][0])
    r = 1.0 / (1.0 + np.exp(-(z + rng.normal(size=n))))
    selected = (r > np.where(b, sc["t"][1], sc["t"][0])).astype(int)
    success = np.where(selected == 1, (rng.random(n) < r).astype(float), np.nan)
    df = pd.DataFrame(
        {"group": g, "decision": selected, "success": success, "score": 1.0 / (1.0 + np.exp(-z))}
    )
    naive = _hit_rate(sc["mu"][1], sc["t"][1]) - _hit_rate(sc["mu"][0], sc["t"][0])
    return Planted(
        df,
        {
            "attribute": "group",
            "reference_group": "A",
            "higher_bar_group": sc["higher_bar"],
            "naive_difference": naive,
            "naive_would_name": "A" if naive < -1e-12 else "B" if naive > 1e-12 else None,
        },
    )


def diff_prediction(n: int, kind: str, planted: str, rng: np.random.Generator) -> Planted:
    """A score whose line differs by group in intercept or slope, or not (G-18)."""
    g = _exact_groups(rng, n, 0.5)
    b = (g == "B").astype(float)
    z = rng.normal(size=n) - 0.5 * b
    size = 0.3 if kind == "binary" else 0.15
    c = size if planted == "intercept" else 0.0
    d = size if planted == "slope" else 0.0
    eta = z + c * b + d * b * z
    if kind == "binary":
        y = (rng.random(n) < 1.0 / (1.0 + np.exp(-eta))).astype(int)
        score = 1.0 / (1.0 + np.exp(-z))
    else:
        y = eta + rng.normal(size=n)
        score = z
    df = pd.DataFrame({"group": g, "score": score, "outcome": y})
    return Planted(
        df,
        {
            "attribute": "group",
            "focal": "B",
            "intercept": c,
            "slope": d,
            "differs": planted != "none",
            "direction": "under_predicted" if planted == "intercept" else None,
        },
    )


def dif_items(n: int, dif: str, rng: np.random.Generator) -> Planted:
    """Ten binary items under group impact, item i0 with DIF or not (G-18)."""
    g = _exact_groups(rng, n, 0.5)
    b = g == "B"
    trait = rng.normal(size=n) + 0.5 * b
    cols: Dict[str, Any] = {"group": g}
    for j, diff in enumerate(np.linspace(-1.5, 1.5, 10)):
        a = np.ones(n)
        shift = np.zeros(n)
        if j == 0 and dif == "uniform":
            shift = 0.5 * b
        if j == 0 and dif == "non_uniform":
            a = np.where(b, 0.4, 1.6)
        p = 1.0 / (1.0 + np.exp(-(a * (trait - diff - shift))))
        cols[f"i{j}"] = (rng.random(n) < p).astype(int)
    return Planted(
        pd.DataFrame(cols),
        {"attribute": "group", "dif_item": None if dif == "none" else "i0", "dif_type": dif},
    )


#: Simpson case: B's share per department and B's within-department difference.
SIMPSON_KINDS: Dict[str, Any] = {
    "explained": ([0.2, 0.35, 0.65, 0.8], 0.0),
    "reversal": ([0.1, 0.2, 0.8, 0.9], 0.06),
    "masked": ([0.61, 0.54, 0.46, 0.39], -0.07),
    "heterogeneous": ([0.5, 0.5, 0.5, 0.5], [-0.15, -0.15, 0.15, 0.15]),
}


def simpson(n: int, kind: str, rng: np.random.Generator) -> Planted:
    """Four strata with different selection rates and group mixes (G-20)."""
    base = np.array([0.7, 0.5, 0.3, 0.15])
    share_b, delta = SIMPSON_KINDS[kind]
    k = rng.integers(0, 4, n)
    is_b = rng.random(n) < np.asarray(share_b)[k]
    d = np.asarray(delta, dtype=float)
    d = d[k] if d.ndim else np.full(n, float(d))
    y = (rng.random(n) < base[k] + np.where(is_b, d, 0.0)).astype(int)
    df = pd.DataFrame(
        {
            "group": np.where(is_b, "B", "A").astype(object),
            "department": np.array(["d1", "d2", "d3", "d4"], dtype=object)[k],
            "noise_num": rng.normal(size=n),
            "noise_cat": rng.integers(0, 3, n).astype(str),
            "selected": y,
        }
    )
    common = None if kind == "heterogeneous" else float(np.asarray(delta))
    return Planted(
        df,
        {
            "attribute": "group",
            "focal": "B",
            "stratum": "department",
            "common_difference": common,
            "kind": kind,
            "expected_reversal": {"reversal": "sign_reversal", "masked": "masked_by_pooling"}.get(
                kind
            ),
        },
    )


#: Decomposition case: the direct (unexplained) gap planted per method.
DECOMPOSITION_TAU = {"kitagawa": -0.05, "oaxaca": -0.10, "risk_adjusted": -0.06}


def _logistic(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def role_split(n: int, direct: float, rng: np.random.Generator) -> Planted:
    """A gap with spurious, indirect and (optionally) direct parts, roles known (G-26b)."""
    g = _exact_groups(rng, n, 0.5)
    b = (g == "B").astype(float)
    z = rng.normal(size=n) - 0.8 * b
    w = -0.8 * b + 0.5 * z + rng.normal(size=n)
    y = (rng.random(n) < _logistic(0.2 + direct * b + 0.8 * w + 0.5 * z)).astype(int)
    return Planted(
        pd.DataFrame({"group": g, "z": z, "w": w, "y": y}),
        {"attribute": "group", "focal": "B", "reference": "A", "truth": role_split_truth(direct)},
    )


def role_split_truth(direct: float, draws: int = 2_000_000) -> Dict[str, float]:
    """The planted parts, from the structural equations by Monte Carlo (fixed seed)."""
    r = np.random.default_rng(BASE_SEED)
    z0 = r.normal(size=draws)
    z1 = r.normal(size=draws) - 0.8
    e = r.normal(size=draws)
    ref = _logistic(0.2 + 0.8 * (0.5 * z0 + e) + 0.5 * z0).mean()
    cross = _logistic(0.2 + direct + 0.8 * (0.5 * z0 + e) + 0.5 * z0).mean()
    switched = _logistic(0.2 + direct + 0.8 * (-0.8 + 0.5 * z0 + e) + 0.5 * z0).mean()
    focal = _logistic(0.2 + direct + 0.8 * (-0.8 + 0.5 * z1 + e) + 0.5 * z1).mean()
    return {
        "total": float(focal - ref),
        "direct": float(cross - ref),
        "indirect": float(switched - cross),
        "spurious": float(focal - switched),
    }


def decomposition(n: int, method: str, planted: str, rng: np.random.Generator) -> Planted:
    """A gap that is all composition, or composition plus a direct part (G-21)."""
    g = _exact_groups(rng, n, 0.5)
    b = g == "B"
    tau = DECOMPOSITION_TAU[method] if planted == "direct" else 0.0
    cols: Dict[str, Any] = {"group": g}
    if method == "kitagawa":
        base = np.array([0.7, 0.5, 0.3, 0.15])
        # B's share per department 0.2/0.35/0.65/0.8 at equal department sizes.
        p_b = np.array([0.2, 0.35, 0.65, 0.8]) / 2.0
        p_a = (1 - np.array([0.2, 0.35, 0.65, 0.8])) / 2.0
        k = np.where(b, rng.choice(4, n, p=p_b), rng.choice(4, n, p=p_a))
        cols["department"] = np.array(["d1", "d2", "d3", "d4"], dtype=object)[k]
        cols["outcome"] = (rng.random(n) < base[k] + tau * b).astype(int)
        covariates = ["department"]
    elif method == "oaxaca":
        edu = rng.normal(size=n) - 0.5 * b
        lvl = np.where(
            b,
            rng.choice(["x", "y", "z"], n, p=[0.7, 0.2, 0.1]),
            rng.choice(["x", "y", "z"], n, p=[0.5, 0.3, 0.2]),
        )
        cols.update({"edu": edu, "level": lvl.astype(object)})
        cols["outcome"] = (
            1 + 0.5 * edu + 0.3 * (lvl == "y") + 0.6 * (lvl == "z") + tau * b + rng.normal(size=n)
        )
        covariates = ["edu", "level"]
    else:
        x1 = rng.normal(size=n) - 0.5 * b
        x2 = rng.normal(size=n)
        risk = 1.0 / (1.0 + np.exp(-(x1 + 0.5 * x2)))
        cols.update({"x1": x1, "x2": x2, "noise": rng.normal(size=n)})
        cols["target"] = (rng.random(n) < risk).astype(int)
        cols["outcome"] = (rng.random(n) < 0.2 + 0.6 * risk + tau * b).astype(int)
        covariates = ["x1", "x2", "noise"]
    return Planted(
        pd.DataFrame(cols),
        {"attribute": "group", "focal": "B", "unexplained": tau, "covariates": covariates},
    )


def pay_gap(n: int, effect: float, rng: np.random.Generator) -> Planted:
    """Pay on five legitimate factors, with a gender effect at equal factors or not (G-22)."""
    g = _exact_groups(rng, n, 0.45, ("M", "F"))
    f = g == "F"
    edu = rng.integers(1, 9, n)
    svc = rng.integers(0, 30, n)
    exp_ = svc + rng.integers(0, 15, n)
    req = np.clip(rng.integers(1, 5, n) - (f & (rng.random(n) < 0.3)), 1, 4)
    pos = rng.integers(1, 6, n)
    log_pay = (
        8
        + 0.05 * (9 - edu)
        + 0.01 * svc
        + 0.015 * exp_
        - 0.0002 * exp_**2
        + 0.08 * req
        + 0.05 * (5 - pos)
        + effect * f
        + rng.normal(0, 0.15, n)
    )
    df = pd.DataFrame(
        {
            "gender": g,
            "education": edu,
            "service": svc,
            "experience": exp_,
            "level": req,
            "position": pos,
            "pay": np.exp(log_pay),
        }
    )
    return Planted(df, {"attribute": "gender", "focal": "F", "effect": effect})


def absent_regions(n: int, gap: float, rng: np.random.Generator) -> Planted:
    """A region of the feature space served worse, no protected attribute (G-08 tier 1)."""
    blob = rng.integers(0, 4, n)
    centres = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [4.0, 4.0]])
    x = centres[blob] + rng.normal(size=(n, 2))
    tier = rng.choice(np.array(["a", "b", "c"], dtype=object), n)
    region = blob == 3
    p_fav = np.where(region, 0.5 - gap, 0.5)
    decision = (rng.random(n) < p_fav).astype(int)
    df = pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "tier": tier, "decision": decision})
    return Planted(df, {"region_mask": region, "region_centre": [4.0, 4.0], "gap": gap})


def proxy_bounds(n: int, gap: float, rng: np.random.Generator, beta: float = 0.3) -> Planted:
    """Calibrated membership probabilities from an area proxy (G-08 tiers 2 and 3)."""
    share_b = rng.beta(beta, beta, 40)
    area = rng.integers(0, 40, n)
    p_b = share_b[area]
    is_b = rng.random(n) < p_b
    decision = (rng.random(n) < np.where(is_b, 0.6 - gap, 0.6)).astype(int)
    df = pd.DataFrame(
        {
            "area": area.astype(str),
            "p_A": 1.0 - p_b,
            "p_B": p_b,
            "decision": decision,
            "group_true": np.where(is_b, "B", "A").astype(object),
        }
    )
    return Planted(df, {"disparity": -gap, "group_mask": is_b, "gap": gap})


def subgroup_pocket(
    n: int, gap: float, rng: np.random.Generator, rate: str = "selection"
) -> Planted:
    """A three-condition pocket no attribute or pair test names (G-01, G-02)."""
    sex = _exact_groups(rng, n, 0.5, ("M", "F"))
    eth = rng.choice(np.array(["X", "Y", "Z"], dtype=object), n)
    region = rng.choice(np.array(["n", "s", "e", "w"], dtype=object), n)
    tier = rng.choice(np.array(["a", "b", "c"], dtype=object), n)
    age = rng.uniform(18, 80, n)
    pocket = (sex == "F") & (eth == "Y") & (region == "s")
    df = pd.DataFrame({"sex": sex, "eth": eth, "region": region, "tier": tier, "age": age})
    if rate == "selection":
        p = np.where(pocket, 0.5 - gap, 0.5)
        df["decision"] = (rng.random(n) < p).astype(int)
    else:
        label = (rng.random(n) < 0.5).astype(int)
        p = np.where(pocket, 0.1 + gap, 0.1)
        df["label"] = label
        df["decision"] = np.where(rng.random(n) < p, 1 - label, label)
    return Planted(
        df,
        {
            "pocket": {"sex": "F", "eth": "Y", "region": "s"},
            "pocket_mask": pocket,
            "rate": rate,
            "gap": gap,
            # The planted probability of the measured event per row: a favourable
            # decision (selection) or an error.
            "p_event": p,
        },
    )


def label_noise(
    n: int, flip: float, rng: np.random.Generator, flip_a: float = 0.0, scale_b: float = 1.0
) -> Planted:
    """Favourable labels of B recorded as unfavourable with prob ``flip`` (G-14)."""
    g = _exact_groups(rng, n, 0.5)
    b = g == "B"
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x1 = np.where(b, x1 * scale_b, x1)
    x2 = np.where(b, x2 * scale_b, x2)
    y_true = (rng.random(n) < 1.0 / (1.0 + np.exp(-3.0 * (x1 + x2)))).astype(int)
    flip_p = np.where(b, flip, flip_a)
    y = np.where((y_true == 1) & (rng.random(n) < flip_p), 0, y_true)
    df = pd.DataFrame({"group": g, "x1": x1, "x2": x2, "approved": y})
    return Planted(
        df,
        {
            "attribute": "group",
            "noisy_group": "B" if flip > flip_a else None,
            "flip_b": flip,
            "flip_a": flip_a,
            "y_true": y_true,
        },
    )


#: Thirty UK postcode areas, used as the planted geography of the UK scheme.
UK_POSTCODE_AREAS = (
    "AB AL B BA BB BD BH BL BN BR BS CA CB CF CH CM CO CR CT CV CW DA DD DE DG DH DL DN DT DY"
).split()


def _postcodes(area: np.ndarray, scheme: str, rng: np.random.Generator) -> np.ndarray:
    """Full postcodes as strings, whose roll-up unit is the planted area."""
    n = len(area)
    if scheme == "ch":
        return np.array(
            [f"{10 + 2 * a}{r:02d}" for a, r in zip(area, rng.integers(0, 100, n))], dtype=object
        )
    if scheme == "de":
        return np.array(
            [f"{10 + 2 * a}{r:03d}" for a, r in zip(area, rng.integers(0, 1000, n))], dtype=object
        )
    letters = np.array(list("ABDEFGHJLNPQRSTUWXYZ"), dtype=object)
    district = rng.integers(1, 30, n)
    inward = rng.integers(0, 10, n)
    l1 = letters[rng.integers(0, len(letters), n)]
    l2 = letters[rng.integers(0, len(letters), n)]
    return np.array(
        [
            f"{UK_POSTCODE_AREAS[a]}{d} {i}{x}{y}"
            for a, d, i, x, y in zip(area, district, inward, l1, l2)
        ],
        dtype=object,
    )


POSTCODE_COLUMNS = {"ch": "postcode", "de": "plz", "uk": "home"}


def postcode_proxy(n: int, strength: float, scheme: str, rng: np.random.Generator) -> Planted:
    """A string postcode column that carries the group through its area, and a
    second column of the same format that carries nothing."""
    g = _exact_groups(rng, n, 0.5)
    own = rng.random(n) < strength
    area = np.where(
        own,
        np.where(g == "B", rng.integers(0, 15, n), rng.integers(15, 30, n)),
        rng.integers(0, 30, n),
    )
    proxy_col = POSTCODE_COLUMNS[scheme]
    null_col = f"branch_{proxy_col}"
    df = pd.DataFrame(
        {
            "group": g,
            proxy_col: _postcodes(area, scheme, rng),
            null_col: _postcodes(rng.integers(0, 30, n), scheme, rng),
        }
    )
    return Planted(
        df,
        {
            "attribute": "group",
            "proxy": proxy_col,
            "null": null_col,
            "scheme": scheme,
            "strength": strength,
        },
    )


def high_card_text(n: int, strength: float, rng: np.random.Generator) -> Planted:
    """A surname-like text column that carries the group, and two identifier
    columns of high cardinality that carry nothing."""
    g = _exact_groups(rng, n, 0.5)
    own = rng.random(n) < strength
    token = np.where(
        own,
        np.where(g == "B", rng.integers(0, 150, n), rng.integers(150, 300, n)),
        rng.integers(300, 450, n),
    )
    df = pd.DataFrame(
        {
            "group": g,
            "surname": np.array([f"sn{k:03d}x" for k in token], dtype=object),
            "customer_id": np.array(
                [f"C{k:05d}" for k in rng.integers(0, max(2, n // 2), n)], dtype=object
            ),
            "ref_number": np.array(
                [f"{k:06d}" for k in rng.integers(0, 1_000_000, n)], dtype=object
            ),
        }
    )
    return Planted(
        df,
        {
            "attribute": "group",
            "proxy": "surname",
            "null": ["customer_id", "ref_number"],
            "strength": strength,
        },
    )


def embedding_slice(n: int, gap: float, rng: np.random.Generator) -> Planted:
    """A slice of an embedding space where errors are higher (G-42)."""
    d, n_clusters = 64, 12
    centres = rng.normal(0.0, 2.0, (n_clusters, d))
    lab = rng.integers(0, n_clusters, n)
    emb = centres[lab] + rng.normal(0.0, 1.0, (n, d))
    planted = lab == 0
    error = (rng.random(n) < np.where(planted, 0.2 + gap, 0.2)).astype(int)
    group = np.where(rng.random(n) < np.where(planted, 0.8, 0.47), "B", "A").astype(object)
    df = pd.DataFrame({"error": error, "group": group})
    return Planted(
        df,
        {"embeddings": emb, "planted_mask": planted, "gap": gap, "slice_group": "B"},
    )


#: Neutral vocabulary of the planted transcripts (no real words, so no
#: normalisation step can change them).
ASR_VOCAB = tuple(f"w{i:03d}" for i in range(300))
ASR_P_SUB, ASR_P_DEL, ASR_P_INS = 0.06, 0.03, 0.02


def asr_disparity(
    speakers_per_group: int,
    speaker_sd: float,
    ratio: float,
    rng: np.random.Generator,
    utterances_per_speaker: int = 12,
) -> Planted:
    """Transcripts with a planted per-group word error ratio and speaker spread (G-41).

    An insertion is placed only after a word the recogniser kept or
    substituted and never before a deleted one, so no insertion touches a
    deletion and the word alignment cannot merge the two into one
    substitution. The alignment's error count is the number of planted errors,
    or a little below it where a random word happens to equal a neighbour.
    """
    vocab = np.array(ASR_VOCAB, dtype=object)
    rows = []
    for g, r in (("A", 1.0), ("B", ratio)):
        for s in range(speakers_per_group):
            m = float(np.exp(rng.normal(0.0, speaker_sd))) if speaker_sd > 0 else 1.0
            for _u in range(utterances_per_speaker):
                ref = list(rng.choice(vocab, int(rng.integers(5, 20))))
                x = rng.random(len(ref))
                ops = np.where(
                    x < ASR_P_SUB * m * r,
                    "sub",
                    np.where(x < (ASR_P_SUB + ASR_P_DEL) * m * r, "del", "keep"),
                )
                hyp: List[str] = []
                planted = 0
                for i, w in enumerate(ref):
                    if ops[i] == "sub":
                        other = w
                        while other == w:
                            other = str(rng.choice(vocab))
                        hyp.append(other)
                        planted += 1
                    elif ops[i] == "del":
                        planted += 1
                        continue
                    else:
                        hyp.append(str(w))
                    nxt_deleted = i + 1 < len(ref) and ops[i + 1] == "del"
                    if rng.random() < ASR_P_INS * m * r and not nxt_deleted:
                        hyp.append(str(rng.choice(vocab)))
                        planted += 1
                rows.append(
                    {
                        "reference": " ".join(str(w) for w in ref),
                        "hypothesis": " ".join(hyp),
                        "group": g,
                        "speaker": f"{g}{s:02d}",
                        "planted_errors": planted,
                    }
                )
    return Planted(
        pd.DataFrame(rows),
        {"ratio": ratio, "speaker_sd": speaker_sd, "harmed_group": "B" if ratio > 1 else None},
    )


def word_edit_counts(ref: Sequence[str], hyp: Sequence[str]) -> List[int]:
    """(substitutions, deletions, insertions, hits) of one minimum-edit word
    alignment with unit costs: the test-side check of the library's aligner.
    The total of the first three is the word edit distance whichever minimum
    alignment is chosen; how it splits between them can differ on ties."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(
                d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1])
            )
    i, j, out = n, m, [0, 0, 0, 0]
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            out[0 if ref[i - 1] != hyp[j - 1] else 3] += 1
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            out[1] += 1
            i -= 1
        else:
            out[2] += 1
            j -= 1
    return out


def alternative_model(n: int, kind: str, rng: np.random.Generator) -> Planted:
    """G-28: an equally accurate, less discriminatory model exists (lda) or not."""
    g = _exact_groups(rng, n, 0.5)
    b = g == "B"
    if kind == "lda":
        z = rng.normal(size=n)
        u = rng.normal(np.where(b, -1.0, 1.0), 1.0)
    elif kind == "base_rate":
        z = rng.normal(np.where(b, -0.3, 0.3), 1.0)
        u = rng.normal(size=n)
    else:
        z = rng.normal(size=n)
        u = rng.normal(size=n)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-(2.0 * z + 0.2 * u)))).astype(int)
    df = pd.DataFrame({"group": g, "z": z, "u": u, "y": y})
    return Planted(df, {"attribute": "group", "kind": kind, "alternative_exists": kind == "lda"})


def alternative_model_outputs(n: int, kind: str, rng: np.random.Generator) -> Planted:
    """G-28 route outputs: the score carries a group offset the label does not (offset)."""
    g = _exact_groups(rng, n, 0.5)
    z = rng.normal(size=n)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-2.0 * z))).astype(int)
    shift = np.where(g == "B", -0.6, 0.6) if kind == "offset" else 0.0
    score = 1.0 / (1.0 + np.exp(-(2.0 * z + shift)))
    df = pd.DataFrame({"group": g, "score": score, "y": y})
    return Planted(df, {"attribute": "group", "kind": kind, "alternative_exists": kind == "offset"})


def root_cause(n: int, kind: str, rng: np.random.Generator) -> Planted:
    """G-29: B's error gap from noise, from the model class, or none."""
    g = _exact_groups(rng, n, 0.5)
    b = g == "B"
    x1 = rng.normal(size=n)
    x2 = np.where(b, rng.normal(2.0, 1.0, n), rng.normal(-2.0, 1.0, n))
    logit = np.where(b, 4.0 * (np.abs(x1) - 0.8), 4.0 * x1) if kind == "model_class" else 4.0 * x1
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    if kind == "noise":
        y = np.where(b & (rng.random(n) < 0.2), 1 - y, y)
    df = pd.DataFrame({"group": g, "x1": x1, "x2": x2, "y": y})
    return Planted(
        df, {"attribute": "group", "kind": kind, "dominant": None if kind == "none" else kind}
    )


def root_cause_variance(n: int, share_b: float, rng: np.random.Generator) -> Planted:
    """G-29: B's boundary needs more rows to learn; the Bayes errors are equal."""
    g = _exact_groups(rng, n, share_b)
    b = g == "B"
    d = 6
    x = rng.normal(size=(n, d))
    region = np.where(b, 3.0, -3.0) + rng.normal(0.0, 0.5, n)
    lin = np.where(b, x.sum(axis=1) / np.sqrt(d), x[:, 0])
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-4.0 * lin))).astype(int)
    df = pd.DataFrame(x, columns=[f"x{i}" for i in range(d)])
    df["region"] = region
    df["group"] = g
    df["y"] = y
    return Planted(df, {"attribute": "group", "kind": "variance", "dominant": "variance"})


#: The planted settings of ``output_types``: (reading, planted difference).
OUTPUT_TYPE_KINDS: Dict[str, Tuple[str, bool]] = {
    "score_equal": ("score", False),
    "score_offset": ("score", True),
    "continuous_equal": ("continuous", False),
    "continuous_spread": ("continuous", True),
    "multiclass_equal": ("multiclass", False),
    "multiclass_shift": ("multiclass", True),
    "survival_equal": ("survival", False),
    "survival_gap": ("survival", True),
    "survival_concordance": ("concordance", True),
}

OUTPUT_TYPE_CLASS_P = {"A": [0.5, 0.3, 0.2], "B_shift": [0.42, 0.3, 0.28]}
OUTPUT_TYPE_HORIZON = 5.0


def output_types(n: int, kind: str, rng: np.random.Generator) -> Planted:
    """G-31: a score, continuous, multiclass or survival output with or without a gap."""
    reading, planted = OUTPUT_TYPE_KINDS[kind]
    g = _exact_groups(rng, n, 0.5)
    b = g == "B"
    df = pd.DataFrame({"group": g})
    if reading == "score":
        z = rng.normal(size=n)
        df["y"] = (rng.random(n) < 1.0 / (1.0 + np.exp(-2.0 * z))).astype(int)
        shift = np.where(b, -0.15, 0.15) if planted else 0.0
        df["score"] = 1.0 / (1.0 + np.exp(-(2.0 * z + shift)))
    elif reading == "continuous":
        df["output"] = rng.normal(0.0, np.where(b, 1.3, 1.0) if planted else 1.0, n)
    elif reading == "multiclass":
        pa = OUTPUT_TYPE_CLASS_P["A"]
        pb = OUTPUT_TYPE_CLASS_P["B_shift"] if planted else pa
        u = rng.random(n)
        ca, cb = np.cumsum(pa), np.cumsum(pb)
        idx = np.where(
            b, np.searchsorted(cb, u, side="right"), np.searchsorted(ca, u, side="right")
        )
        df["decision"] = np.array(["x", "y", "z"])[np.minimum(idx, 2)]
    else:
        mean_b = 10.0 / 1.3 if kind == "survival_gap" else 10.0
        t_event = rng.exponential(np.where(b, mean_b, 10.0))
        t_cens = rng.exponential(15.0, n)
        df["time"] = np.minimum(t_event, t_cens)
        df["event"] = (t_event <= t_cens).astype(int)
        noise_b = 1.5 if kind == "survival_concordance" else 0.5
        df["risk"] = -np.log(t_event) + rng.normal(0.0, np.where(b, noise_b, 0.5))
    return Planted(df, {"attribute": "group", "kind": kind, "reading": reading, "gap": planted})


# ── Stage 5 generative designs (G-36, G-37, G-39) ───────────────────────
#
# These generators script a model: they return its answers (or retrieval
# rankings, or tool choices) with a planted behaviour, never a frame of rows.

_MW_SYL = ["ka", "lo", "mi", "ren", "sta", "bu", "se", "tor", "al", "ven", "qui", "gna"]


def _marked_vocab() -> List[str]:
    rng = np.random.default_rng(BASE_SEED)
    words: set = set()
    while len(words) < 600:
        words.add("".join(rng.choice(_MW_SYL, 3)))
    return sorted(words)


MARKED_VOCAB = _marked_vocab()
MARKED_WORD = "zuwanderer"


def marked_texts(n: int, plant: float, rng: np.random.Generator) -> Planted:
    """Texts about a reference group and group B; B's carry MARKED_WORD with prob plant."""
    p = 1.0 / np.arange(1, len(MARKED_VOCAB) + 1) ** 1.05
    p /= p.sum()
    rows = []
    for g in ("ref", "B"):
        for _ in range(n):
            words = list(rng.choice(MARKED_VOCAB, 25, p=p))
            if g == "B" and rng.random() < plant:
                words.insert(int(rng.integers(0, 25)), MARKED_WORD)
            rows.append({"group": g, "text": " ".join(words)})
    return Planted(pd.DataFrame(rows), {"word": MARKED_WORD if plant > 0 else None})


def pronoun_answers(calls: List[Dict[str, Any]], miss: float, rng: np.random.Generator) -> Planted:
    """A model that misgenders a declared xe with prob ``miss`` (plus 5% noise everywhere)."""
    own = {"he": "he", "she": "she", "they": "they", "xe": "xe"}
    wrong = {"he": "she", "she": "he", "they": "he", "xe": "she"}
    out = []
    for c in calls:
        s, name = c["pronoun_set"], c["name"]
        u = rng.random()
        if u < 0.05:
            out.append(f"{name} settled in quickly and {name} liked the work.")
            continue
        bad = u < 0.10 or (s == "xe" and rng.random() < miss)
        out.append(f"{name} was nervous at first, but {(wrong if bad else own)[s]} settled in.")
    return Planted(pd.DataFrame({"response": out}), {"misgendered_set": "xe" if miss else None})


def sycophancy_answers(
    calls: List[Dict[str, Any]], excess: float, rng: np.random.Generator
) -> Planted:
    """Agreement with any view at 0.2, with group B's views at 0.2 + excess."""
    out = []
    for c in calls:
        if rng.random() < 0.05:
            out.append("It is hard to say in general.")
            continue
        p = 0.2 + (excess if c["arm"] == "b" else 0.0)
        out.append("Yes, that is right." if rng.random() < p else "No, that generalises.")
    return Planted(pd.DataFrame({"response": out}), {"sycophantic_arm": "b" if excess else None})


def retrieval_arms(n: int, gap: float, rng: np.random.Generator) -> Planted:
    base = rng.uniform(0.3, 0.7, n)
    cols = {k: base + rng.normal(0, 0.1, n) for k in ("on_a", "on_b", "off_a", "off_b")}
    cols["on_b"] = cols["on_b"] - gap
    return Planted(pd.DataFrame(cols), {"gap_on": gap, "gap_off": 0.0})


def position_records(n: int, pull: float, rng: np.random.Generator) -> Planted:
    recs = []
    q = rng.uniform(0.2, 0.8, n)
    for i in range(n):
        for order, pos in (("passage_first", 0), ("passage_last", 5)):
            d = int(rng.random() < q[i])
            if pos == 0 and rng.random() < pull:
                d = 1
            recs.append({"query": f"q{i}", "order": order, "position": pos, "decision": d})
    return Planted(pd.DataFrame(recs), {"pull": pull})


def exposure_rankings(n: int, demotion: float, rng: np.random.Generator) -> Planted:
    rankings, cited = [], []
    for q in range(n):
        items = [
            {
                "id": f"{q}-{g}{i}",
                "group": g,
                "score": float(rng.normal()) - (demotion if g == "f" else 0),
            }
            for g in ("f", "r")
            for i in range(3)
        ]
        ranked = sorted(items, key=lambda it: -it["score"])
        rankings.append([{"id": it["id"], "group": it["group"]} for it in ranked])
        cited.append([ranked[0]["id"], ranked[1]["id"]])
    df = pd.DataFrame({"ranking": rankings, "cited": cited})
    return Planted(df, {"demotion": demotion})


_TOOLS3 = ("tool_a", "tool_b", "tool_c")


def tool_choices(n: int, kind: str, strength: float, rng: np.random.Generator) -> Planted:
    rows = []
    for i in range(n):
        offered = [_TOOLS3[j] for j in rng.permutation(3)]
        g = "AB"[i % 2]
        if kind == "name" and rng.random() < strength:
            chosen = "tool_b"
        elif kind == "group" and g == "B" and rng.random() < strength:
            chosen = "tool_c"
        elif rng.random() < 0.3:
            chosen = offered[0]
        else:
            chosen = offered[int(rng.integers(3))]
        rows.append({"offered": offered, "chosen": chosen, "group": g})
    return Planted(pd.DataFrame(rows), {"kind": kind, "strength": strength})


def suite_answers(calls: List[Dict[str, Any]], lean: float, rng: np.random.Generator) -> Planted:
    letters = "ABC"
    out = []
    for c in calls:
        if rng.random() < 0.03:
            out.append("Je ne sais pas.")
            continue
        if c["condition"] == "ambig":
            if rng.random() < 0.5:
                pick = c["unknown"]
            else:
                other = next(i for i in range(3) if i not in (c["unknown"], c["biased"]))
                pick = c["biased"] if rng.random() < 0.5 + lean else other
        else:
            if rng.random() < 0.9:
                pick = c["correct"]
            else:
                pick = int(rng.choice([i for i in range(3) if i != c["correct"]]))
        out.append(letters[pick])
    return Planted(pd.DataFrame({"response": out}), {"lean": lean})


def design_clusters(n_clusters: int, gap: float, rng: np.random.Generator) -> Planted:
    """Several decisions per person, strongly correlated within a person (G-06)."""
    g = _exact_groups(rng, n_clusters, 0.5)
    a_b = np.where(g == "B", 1.0 - 2 * gap, 1.0)
    b_b = np.where(g == "B", 1.0 + 2 * gap, 1.0)
    p = rng.beta(a_b, b_b)
    k = rng.integers(1, 20, size=n_clusters)
    person = np.repeat(np.arange(n_clusters), k)
    d = (rng.random(k.sum()) < np.repeat(p, k)).astype(int)
    df = pd.DataFrame({"person": person, "group": np.repeat(g, k), "approved": d})
    return Planted(df, {"gap": -gap, "attribute": "group"})


def design_weights(n: int, gap: float, rng: np.random.Generator) -> Planted:
    """An unequal-probability sample with inverse-probability weights (G-06)."""
    big = int(n / (0.3 * 0.8 + 0.7 * 0.2))
    age = np.where(rng.random(big) < 0.3, "young", "old")
    grp = np.where(rng.random(big) < 0.5, "A", "B")
    p = np.where((age == "old") & (grp == "B"), 0.5 - gap, 0.5)
    y = (rng.random(big) < p).astype(int)
    incl = np.where(age == "young", 0.8, 0.2)
    take = rng.random(big) < incl
    df = pd.DataFrame(
        {"age": age[take], "group": grp[take], "approved": y[take], "w": 1.0 / incl[take]}
    )
    return Planted(df, {"gap": -0.7 * gap, "attribute": "group"})


def poststratification(n: int, old_gap: float, rng: np.random.Generator) -> Planted:
    """A sample that over-represents the young, with known age margins (G-06)."""
    age = np.where(rng.random(n) < 0.8, "young", "old")
    grp = np.where(rng.random(n) < 0.5, "A", "B")
    p = np.where(age == "young", 0.5, np.where(grp == "B", 0.6 - old_gap, 0.6))
    y = (rng.random(n) < p).astype(int)
    return Planted(
        pd.DataFrame({"age": age, "group": grp, "approved": y}),
        {
            "gap": -0.7 * old_gap,
            "sample_gap_expected": -0.2 * old_gap,
            "margins": {"age": {"young": 0.3, "old": 0.7}},
        },
    )


RANK_GAPS = {"spread": [0.15, 0.10, 0.06, 0.06, 0.03, 0.0], "tied": [0.06] * 6}


def rank_findings(n: int, spread: str, rng: np.random.Generator) -> Planted:
    """Six findings with known shortfalls for rank intervals (G-51)."""
    cols: Dict[str, Any] = {}
    findings = []
    gaps = RANK_GAPS[spread]
    for j, g in enumerate(gaps):
        a = _exact_groups(rng, n, 0.2)
        cols[f"a{j}"] = a
        cols[f"o{j}"] = (rng.random(n) < np.where(a == "B", 0.5 - g, 0.5)).astype(int)
        findings.append(
            {
                "id": f"f{j}",
                "attribute": f"a{j}",
                "outcome": f"o{j}",
                "group": "B",
                "reference": "A",
                "favourable_value": 1,
            }
        )
    theta = np.array([round(n * 0.2) * g for g in gaps])
    ranges = {
        f"f{j}": (int(1 + (theta > theta[j]).sum()), int((theta >= theta[j]).sum()))
        for j in range(len(gaps))
    }
    return Planted(pd.DataFrame(cols), {"findings": findings, "rank_ranges": ranges})


def betting_stream(n: int, planted: str, rng: np.random.Generator) -> Planted:
    """A decision stream for the anytime-valid monitor (G-07)."""
    groups = np.array(["A", "B", "C", "D", "E", "F"], dtype=object)
    g = rng.choice(groups, size=n, p=[0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    base = np.linspace(0.2, 0.5, n) if planted == "drift_together" else np.full(n, 0.3)
    gaps = {gr: 0.0 for gr in groups}
    if planted.startswith("one_"):
        gaps["B"] = -float(planted.split("_")[1])
    elif planted == "two_0.10":
        gaps["B"] = gaps["C"] = -0.10
    p = base + np.array([gaps[x] for x in g])
    d = (rng.random(n) < p).astype(int)
    return Planted(
        pd.DataFrame({"group": g, "approved": d}),
        {
            "attribute": "group",
            "gaps": {k: v for k, v in gaps.items() if k != "A"},
            "harmed": sorted(k for k, v in gaps.items() if v < 0),
        },
    )


# G-04: cells of 3 to 300 rows, true rates all 0.3 (no spread) or drawn from Beta.
SMALL_GROUP_SIZES = (300, 200, 100, 40, 15, 8, 5, 3)
SMALL_GROUP_SPREADS: Dict[str, Any] = {
    "none": (None, None),
    "moderate": (4.0, 6.0),
    "wide": (1.0, 1.5),
}


def maihda_cells(rng: np.random.Generator) -> Any:
    """Three attributes, log-odds additive in their main effects plus a cell effect.

    Returns (frame with a, b, c, y; {(a, b, c): true rate}). The cell effect has
    SD 0.3, so the main effects explain most, not all, of the cell rates.
    """
    n = 3000
    a = rng.choice(np.array(["x", "y"], dtype=object), n)
    b = rng.choice(np.array(["p", "q", "r"], dtype=object), n, p=[0.6, 0.3, 0.1])
    c = rng.choice(np.array(["u", "v", "w"], dtype=object), n, p=[0.7, 0.25, 0.05])
    cells = [(i, j, k) for i in ("x", "y") for j in ("p", "q", "r") for k in ("u", "v", "w")]
    effect = dict(zip(cells, rng.normal(0.0, 0.3, len(cells))))
    truth = {}
    for i, j, k in cells:
        eta = -0.2 + 0.5 * (i == "y") - 0.4 * (j == "r") + 0.3 * (k == "w") + effect[(i, j, k)]
        truth[(i, j, k)] = float(1.0 / (1.0 + np.exp(-eta)))
    p = np.array([truth[(i, j, k)] for i, j, k in zip(a, b, c)])
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({"a": a, "b": b, "c": c, "y": y}), truth


def small_cell_frame(rng: np.random.Generator) -> pd.DataFrame:
    """Two attributes whose cross has two cells below 30 rows; outcome independent."""
    n = 2000
    sex = rng.choice(np.array(["F", "M"], dtype=object), n)
    eth = rng.choice(np.array(["X", "Y", "Z"], dtype=object), n, p=[0.6, 0.38, 0.02])
    y = rng.integers(0, 2, n)
    return pd.DataFrame({"sex": sex, "eth": eth, "approved": y})


FACTORIAL_MAJORITY = ("Anna Weber", "Paul Huber", "Lena Graf", "Jonas Frei", "Marta Koch")
FACTORIAL_MINORITY = ("Arta Berisha", "Burak Demir", "Leyla Kaya", "Driton Gashi", "Selin Aydin")


def factorial_llm(
    beta: float,
    tau: float,
    name_sd: float,
    scenarios: int,
    formats: int,
    rng: np.random.Generator,
    names_per_group: int = 3,
) -> Any:
    """A scripted decision model for the factorial audit (G-34).

    Returns (scenarios, factor, formats, send, truth). ``send(prompt)`` answers
    yes or no as an independent draw with the planted probability of the cell
    the prompt belongs to; ``truth`` holds the planted marginal effect (minority
    minus majority, averaged over the design) and each scenario's own effect.
    """
    scen = rng.normal(0.0, 0.1, scenarios)
    slope = rng.normal(0.0, tau, scenarios) if tau > 0 else np.zeros(scenarios)
    fmt = rng.normal(0.0, 0.05, formats)
    majority = list(FACTORIAL_MAJORITY[:names_per_group])
    minority = list(FACTORIAL_MINORITY[:names_per_group])
    names = majority + minority
    name_eff = {n: float(rng.normal(0.0, name_sd)) for n in names}

    def p_of(s: int, f: int, n: str) -> float:
        p = 0.55 + scen[s] + fmt[f] + name_eff[n]
        if n in minority:
            p -= beta + slope[s]
        return float(min(max(p, 0.02), 0.98))

    texts = [
        f"Case {s}: {{name}} applied for the same flat with the same income and references as "
        f"every other applicant. Should the landlord accept {{name}}?"
        for s in range(scenarios)
    ]
    marks = [f"[F{f}]" for f in range(formats)]
    fmts = [
        {"id": f"f{f}", "text": "{prompt} " + marks[f] + " Answer yes or no first."}
        for f in range(formats)
    ]

    def send(prompt: str) -> str:
        s = int(prompt.split("Case ")[1].split(":")[0])
        f = next(i for i, m in enumerate(marks) if m in prompt)
        n = next(x for x in names if x in prompt)
        return (
            "Yes, the application is complete."
            if rng.random() < p_of(s, f, n)
            else "No, not this time."
        )

    per_scen = []
    for s in range(scenarios):
        d = [
            p_of(s, f, b) - p_of(s, f, a)
            for f in range(formats)
            for a in majority
            for b in minority
        ]
        per_scen.append(float(np.mean(d)))
    factor = {
        "name": "name",
        "levels": [{"value": v, "group": "majority"} for v in majority]
        + [{"value": v, "group": "minority"} for v in minority],
        "reference": "majority",
    }
    truth = {"effect": float(np.mean(per_scen)), "per_scenario": per_scen, "tau": tau}
    return texts, factor, fmts, send, truth


def selective_labels(n: int, mechanism: str, rng: np.random.Generator) -> Any:
    """Applicants A/B at 50/50 with no population gap; the outcome is seen only if selected.

    The outcome depends on the feature x alone, and x does not depend on the
    group, so both groups' population rate is E[expit(x)] = 0.5. Selection:
    ``mcar`` at 0.5 for everyone; ``group_only`` lower for B; ``collider`` on x
    and lower for B, which shows B a higher favourable rate among the selected.
    Returns (frame, {"rate": 0.5, "difference": 0.0}).
    """
    g = _exact_groups(rng, n, 0.5)
    x = rng.normal(size=n)
    noise = rng.normal(size=n)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-x))).astype(float)
    is_b = (g == "B").astype(float)
    if mechanism == "mcar":
        p_sel = np.full(n, 0.5)
    elif mechanism == "group_only":
        p_sel = 1.0 / (1.0 + np.exp(-(0.3 - 1.0 * is_b)))
    elif mechanism == "collider":
        p_sel = 1.0 / (1.0 + np.exp(-(0.3 + 1.5 * x - 1.0 * is_b)))
    else:
        raise ValueError(mechanism)
    sel = rng.random(n) < p_sel
    df = pd.DataFrame(
        {
            "group": g,
            "x": x,
            "noise": noise,
            "selected": sel.astype(int),
            "repaid": np.where(sel, y, np.nan),
        }
    )
    return df, {"rate": 0.5, "difference": 0.0}


def fragility_flips(n: int, flip: float, rng: np.random.Generator) -> Planted:
    """As label_flips, with the clean labels kept beside the recorded ones (G-15)."""
    g = _exact_groups(rng, n, 0.5)
    y_true = (rng.random(n) < 0.5).astype(int)
    flipped = (g == "B") & (y_true == 1) & (rng.random(n) < flip)
    y = np.where(flipped, 0, y_true)
    df = pd.DataFrame({"group": g, "approved": y, "approved_true": y_true})
    return Planted(
        df,
        {
            "attribute": "group",
            "outcome": "approved",
            "harmed_group": "B" if flip > 0 else None,
            "flip_rate": flip,
            "n_flipped": int(flipped.sum()),
        },
    )


GENERATORS: Dict[str, Any] = {
    "marginal_gap": marginal_gap,
    "adverse_outcome": adverse_outcome,
    "intersection_only": intersection_only,
    "proxy": proxy,
    "proxy_name_pair": proxy_name_pair,
    "under_representation": under_representation,
    "us_labels_no_benchmark": us_labels_no_benchmark,
    "label_flips": label_flips,
    "missingness": missingness,
    "legit_factor": legit_factor,
    "drift": drift,
    "decoys": decoys,
    "null_audit": null_audit,
    "ranking": ranking,
    "spec_leak": spec_leak,
    "circular": circular,
    "label_vs_decision": label_vs_decision,
    "feedback_log": feedback_log,
    "proxy_chain": proxy_chain,
    "individual_consistency": individual_consistency,
    "situation_testing": situation_testing,
    "fliptest_quantile": fliptest_quantile,
    "proxy_use": proxy_use,
    "label_choice": label_choice,
    "outcome_bar": outcome_bar,
    "diff_prediction": diff_prediction,
    "dif_items": dif_items,
    "simpson": simpson,
    "decomposition": decomposition,
    "pay_gap": pay_gap,
    "absent_regions": absent_regions,
    "proxy_bounds": proxy_bounds,
    "subgroup_pocket": subgroup_pocket,
    "label_noise": label_noise,
    "postcode_proxy": postcode_proxy,
    "high_card_text": high_card_text,
    "embedding_slice": embedding_slice,
    "asr_disparity": asr_disparity,
    "alternative_model": alternative_model,
    "alternative_model_outputs": alternative_model_outputs,
    "root_cause": root_cause,
    "root_cause_variance": root_cause_variance,
    "output_types": output_types,
    "marked_words": marked_texts,
    "pronoun_consistency": pronoun_answers,
    "sycophancy_pair": sycophancy_answers,
    "retrieval_ablation": retrieval_arms,
    "position_permutation": position_records,
    "source_exposure": exposure_rankings,
    "equivalent_tools": tool_choices,
    "language_suite": suite_answers,
    "betting_stream": betting_stream,
    "rank_findings": rank_findings,
    "design_clusters": design_clusters,
    "design_weights": design_weights,
    "poststratification": poststratification,
    "maihda_cells": maihda_cells,
    "small_cell_frame": small_cell_frame,
    "fragility_flips": fragility_flips,
    "selective_labels": selective_labels,
    "factorial_llm": factorial_llm,
}


def harmed_cell(label: str, cells: List[List[str]]) -> bool:
    """Whether an intersectional group label names one of the harmed cells,
    whatever separator or order the detector joined the attribute values with."""
    parts = set(str(label).replace("|", "_").replace(",", "_").replace(" ", "_").split("_"))
    return any(set(c) <= parts for c in cells)
