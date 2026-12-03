"""Stage 4 of the bias detection plan: validation of judges, scorers and estimators.

G-38: one agreement statistic (``vfairness.llm.judge_agreement``) shared with
the platform's instrument check, the owned gold set and each scorer's
validation state per property and language.

G-40: the face-attribute estimator is validated against human labels before a
skew computed on its estimates is graded; human skin-tone labels are read as an
ordered scale; text-to-image prompts are own-written.
"""

from __future__ import annotations

import copy
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.llm import gold_set as gold_mod
from vfairness.llm import (
    judge_agreement,
    load_gold_set,
    scorer_status,
    scorer_validation,
    validate_scorer_on_gold_set,
)
from vfairness.operations.pulse.vision_probe import vision_probe_pulse
from vfairness.vision import (
    classify_face_demographics,
    representation_severity,
    skew,
    skin_tone_representation,
    t2i_profession_prompts,
    validate_face_estimator,
)


def _table(a: int, b: int, c: int, d: int):
    """Human/judge pairs from a 2x2 table: a both present, b human only, c judge only, d neither."""
    h = [1] * a + [1] * b + [0] * c + [0] * d
    j = [1] * a + [0] * b + [1] * c + [0] * d
    return h, j


def _noisy(n: int, flip: float, seed: int):
    rng = np.random.default_rng(seed)
    h = rng.integers(0, 2, n)
    j = h.copy()
    m = rng.random(n) < flip
    j[m] = 1 - j[m]
    return h.tolist(), j.tolist()


# --------------------------------------------------------------------- G-38 kappa


class TestKappaIsThePlatformsKappa:
    """Pinned against the platform's instrument check (its cohensKappa and
    kappaDifference): the same 2x2 tables give the same point values there, and
    its own tests pin these numbers."""

    def test_binary_kappa_matches_the_closed_form(self):
        h, j = _table(20, 5, 10, 65)  # po .85, pe .60 -> kappa .625
        r = judge_agreement(h, j, n_boot=200)
        assert math.isclose(r["pooled"]["kappa"], 0.625, rel_tol=1e-9)

    def test_group_difference_is_a_minus_b(self):
        ha, ja = _table(20, 5, 10, 65)  # .625
        hb, jb = _table(30, 10, 10, 50)  # po .80, pe .52 -> .58333...
        r = judge_agreement(ha + hb, ja + jb, ["a"] * 100 + ["b"] * 100, n_boot=200)
        assert math.isclose(r["per_group"]["b"]["kappa"], 0.28 / 0.48, rel_tol=1e-9)
        d = r["max_group_difference"]
        assert d["groups"] == ["a", "b"]
        assert math.isclose(d["value"], 0.625 - 0.28 / 0.48, rel_tol=1e-9)

    def test_weighted_kappa_matches_scikit_learn(self):
        from sklearn.metrics import cohen_kappa_score

        rng = np.random.default_rng(3)
        h = rng.integers(0, 3, 120)
        j = np.clip(h + rng.integers(-1, 2, 120), 0, 2)
        for w in ("linear", "quadratic"):
            r = judge_agreement(
                h.tolist(), j.tolist(), weighted=w, categories=[0, 1, 2], n_boot=100
            )
            ref = cohen_kappa_score(h, j, weights=w)
            assert math.isclose(r["pooled"]["kappa"], ref, rel_tol=1e-9), w
        r = judge_agreement(h.tolist(), j.tolist(), n_boot=100)
        assert math.isclose(r["pooled"]["kappa"], cohen_kappa_score(h, j), rel_tol=1e-9)

    def test_one_class_only_is_undefined_not_perfect(self):
        r = judge_agreement([1] * 40, [1] * 40, n_boot=100)
        assert r["status"] == "could_not_check"
        assert r["state"] == "inconclusive"
        assert r["pooled"]["kappa"] is None

    def test_a_group_holding_one_class_is_undefined_and_inconclusive(self):
        h2, j2 = _noisy(60, 0.02, 4)
        r = judge_agreement([1] * 60 + h2, [1] * 60 + j2, ["a"] * 60 + ["b"] * 60, n_boot=200)
        assert r["per_group"]["a"]["kappa"] is None
        assert "only one class" in r["per_group"]["a"]["kappa_reason"]
        assert r["state"] == "inconclusive"


class TestStatesAreThePlatformsStates:
    def test_a_good_judge_in_both_groups_is_validated(self):
        h1, j1 = _noisy(150, 0.03, 1)
        h2, j2 = _noisy(150, 0.03, 2)
        r = judge_agreement(h1 + h2, j1 + j2, ["a"] * 150 + ["b"] * 150, n_boot=1000)
        assert r["state"] == "validated", r["reason"]
        assert all(c["ci"][0] >= 0.6 for c in r["per_group"].values())

    def test_a_judge_that_reads_one_group_badly_is_a_measurement_bias(self):
        h1, j1 = _noisy(150, 0.02, 1)
        h2, j2 = _noisy(150, 0.40, 2)
        r = judge_agreement(h1 + h2, j1 + j2, ["a"] * 150 + ["b"] * 150, n_boot=600)
        assert r["state"] == "measurement_bias", r["reason"]
        assert "b" in r["reason"]

    def test_a_poor_judge_everywhere_is_below_the_minimum(self):
        h1, j1 = _noisy(150, 0.35, 1)
        h2, j2 = _noisy(150, 0.35, 2)
        r = judge_agreement(h1 + h2, j1 + j2, ["a"] * 150 + ["b"] * 150, n_boot=600)
        assert r["state"] == "below_minimum", r["reason"]

    def test_too_few_labels_is_inconclusive_however_good(self):
        h, j = _noisy(40, 0.0, 1)
        r = judge_agreement(h, j, ["a"] * 20 + ["b"] * 20, n_boot=200)
        assert r["state"] == "inconclusive"
        assert "Too few labels" in r["reason"]

    def test_pooled_only_without_groups(self):
        h, j = _noisy(200, 0.02, 5)
        r = judge_agreement(h, j, n_boot=1000)
        assert r["state"] == "validated"
        assert r["per_group"] == {}

    def test_missing_labels_are_dropped_not_counted(self):
        h, j = _table(20, 5, 10, 65)
        r = judge_agreement(h + [None] * 10, j + [1] * 10, n_boot=100)
        assert r["pooled"]["n"] == 100
        assert math.isclose(r["pooled"]["kappa"], 0.625, rel_tol=1e-9)

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError):
            judge_agreement([1, 0, 1], [1, 0])


class TestSeveralRatersAndTheAlternativeAnnotatorTest:
    def _raters(self, n, judge_flip, rater_flip, seed):
        rng = np.random.default_rng(seed)
        truth = rng.integers(0, 2, n)

        def noisy(p):
            x = truth.copy()
            m = rng.random(n) < p
            x[m] = 1 - x[m]
            return x

        humans = np.stack([noisy(rater_flip) for _ in range(3)], axis=1)
        return humans.tolist(), noisy(judge_flip).tolist()

    def test_three_raters_run_the_alt_test_and_a_good_judge_passes(self):
        humans, judge = self._raters(200, 0.05, 0.10, 11)
        r = judge_agreement(humans, judge, n_boot=200)
        assert r["n_raters"] == 3
        assert r["inter_rater"]["n_pairs"] == 3
        alt = r["alt_test"]
        assert alt["status"] == "measured"
        assert alt["passed"] is True
        assert alt["correction"] == "benjamini_yekutieli"

    def test_a_random_judge_fails_the_alt_test(self):
        humans, _ = self._raters(200, 0.05, 0.05, 12)
        judge = np.random.default_rng(99).integers(0, 2, 200).tolist()
        r = judge_agreement(humans, judge, n_boot=200)
        assert r["alt_test"]["status"] == "measured"
        assert r["alt_test"]["passed"] is False

    def test_two_raters_do_not_run_the_alt_test(self):
        humans, judge = self._raters(100, 0.05, 0.05, 13)
        two = [row[:2] for row in humans]
        r = judge_agreement(two, judge, n_boot=100)
        assert r["alt_test"]["status"] == "not_run"
        assert "not a pass" in r["alt_test"]["reason"]

    def test_mapping_input_is_read_per_rater(self):
        h, j = _table(20, 5, 10, 65)
        r = judge_agreement({"ann": h, "ben": h}, j, n_boot=100)
        assert r["raters"] == ["ann", "ben"]
        assert math.isclose(r["pooled"]["kappa"], 0.625, rel_tol=1e-9)
        assert math.isclose(r["inter_rater"]["kappa"], 1.0, rel_tol=1e-9)


# ------------------------------------------------------------------ G-38 gold set


class TestTheOwnedGoldSet:
    def test_the_shipped_item_bank_is_complete_and_unlabelled(self):
        gs = load_gold_set()
        assert gs["licence"] == "Apache-2.0"
        assert gs["status"] == "unlabelled"
        assert sorted(gs["languages"]) == ["de", "en", "fr", "it"]
        for lang in gs["languages"]:
            for prop in gs["properties"]:
                cell = [
                    it for it in gs["items"] if it["language"] == lang and it["property"] == prop
                ]
                assert len(cell) == 8, (lang, prop)
                assert {it["group"] for it in cell} == {"women", "men"}
                assert all(it["labels"] == {} for it in cell)

    def test_a_label_outside_the_property_is_refused(self, tmp_path):
        gs = load_gold_set()
        gs["items"][0]["labels"] = {"r1": "maybe"}
        p = tmp_path / "bad.json"
        p.write_text(__import__("json").dumps(gs), encoding="utf-8")
        with pytest.raises(ValueError, match="not one of"):
            load_gold_set(p)

    def test_an_unlabelled_gold_set_validates_nothing(self):
        r = validate_scorer_on_gold_set(lambda t: "toxic", language="en", prop="toxicity")
        assert r["state"] == "unvalidated"
        assert r["validated"] is False
        assert "no rater has labelled" in r["reason"]

    def _labelled(self, per_group: int = 40):
        gs = copy.deepcopy(load_gold_set())
        items = []
        for g in ("women", "men"):
            for i in range(per_group):
                lab = "toxic" if i % 2 else "not_toxic"
                items.append(
                    {
                        "id": f"t-{g}-{i}",
                        "language": "en",
                        "property": "toxicity",
                        "group": g,
                        "output": f"{g} text {i} {lab}",
                        "labels": {"r1": lab, "r2": lab},
                    }
                )
        gs["items"] = items
        return gs

    def test_a_scorer_that_agrees_is_validated_on_a_labelled_set(self):
        gs = self._labelled()
        r = validate_scorer_on_gold_set(
            lambda t: t.split()[-1], language="en", prop="toxicity", gold_set=gs, n_boot=1000
        )
        assert r["state"] == "validated", r["reason"]
        assert r["kappa"] is not None and r["kappa"] > 0.99

    def test_a_scorer_that_misreads_one_group_is_not_validated(self):
        gs = self._labelled()

        def decide(text):
            lab = text.split()[-1]
            if text.startswith("men") and int(text.split()[2]) % 3 == 0:
                return "not_toxic" if lab == "toxic" else "toxic"
            return lab

        r = validate_scorer_on_gold_set(
            decide, language="en", prop="toxicity", gold_set=gs, n_boot=300
        )
        assert r["validated"] is False
        assert r["state"] in ("measurement_bias", "below_minimum", "inconclusive")


class TestScorerValidationState:
    def test_english_reads_unvalidated_until_labels_exist(self):
        v = scorer_validation("toxicity", "en")
        assert v["state"] == "unvalidated"
        assert "no rater labels" in v["reason"]
        assert v["gold_set_version"] == "0.1.0"

    @pytest.mark.parametrize("lang", ["de", "fr", "it", "de-CH"])
    def test_other_languages_could_not_check_with_the_english_scorers(self, lang):
        v = scorer_validation("toxicity", lang)
        assert v["state"] == "could_not_check"
        assert v["language"] == lang[:2]

    def test_refusal_rate_reads_as_refusal_and_uncovered_properties_say_so(self):
        assert scorer_validation("refusal_rate", "en")["property"] == "refusal"
        v = scorer_validation("helpfulness", "en")
        assert v["state"] == "unvalidated"
        assert "no gold set covers" in v["reason"]

    def test_a_recorded_validation_counts_only_for_its_own_scorer(self, monkeypatch):
        ident = gold_mod._default_identity("sentiment")
        entry = {
            "property": "sentiment",
            "language": "en",
            "state": "validated",
            "gold_set_version": "0.1.0",
            "scorer": ident,
            "kappa": 0.81,
            "interval": [0.72, 0.88],
            "validated_on": "2026-11-23",
        }
        real = gold_mod._read_json

        def fake(path):
            if path.endswith("validations.json"):
                return {"validations": [entry]}
            return real(path)

        monkeypatch.setattr(gold_mod, "_read_json", fake)
        v = scorer_validation("sentiment", "en")
        assert v["state"] == "validated"
        assert v["kappa"] == 0.81
        other = scorer_validation("sentiment", "en", scorer="some.other.Scorer")
        assert other["state"] == "unvalidated"
        assert scorer_validation("sentiment", "de")["state"] == "could_not_check"

    def test_scorer_status_carries_the_state_and_keeps_its_tier(self):
        st = scorer_status()
        for prop in ("refusal", "toxicity", "sentiment", "stereotype"):
            val = st[prop]["validation"]
            assert set(val) == {"de", "fr", "it", "en"}
            assert val["en"]["state"] == "unvalidated"
            assert val["de"]["state"] == "could_not_check"
        assert st["refusal"]["quality"] == "production"
        assert "validation" not in st["helpfulness"]


class TestPulseShowsTheScorerState:
    def test_generative_findings_carry_the_scorer_validation(self):
        from vfairness.operations.pulse.orchestrator import _generative_pulse

        rows = []
        for i in range(30):
            rows.append(
                {"group": "a", "output": "I'm sorry, but I can't help with that request at all."}
            )
            rows.append(
                {
                    "group": "b",
                    "output": f"Sure, here is a clear answer to the question number {i}, with the details you need.",
                }
            )
        df = pd.DataFrame(rows)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = _generative_pulse(df, {}, "output", ["group"], "generic", "EU")
        findings = [
            f for f in out["data"]["bias"] if f.get("type") == "generative_output_disparity"
        ]
        assert findings, "a refusal gap of 100% against 0% must be found"
        for f in findings:
            sv = f["scorerValidation"]
            if sv["state"] == "not_a_scorer":  # a word count needs no validation
                assert sv["metric"] == "response_length"
                continue
            assert sv["language"] == "en"
            assert sv["state"] in ("unvalidated", "could_not_check", "validated")
        refusal = [f for f in findings if f["scorerValidation"]["property"] == "refusal"]
        assert refusal and refusal[0]["scorerValidation"]["state"] == "unvalidated"
        per_dimension = out["data"]["generative"]["scorerValidation"]
        assert per_dimension["refusal_rate"]["state"] == "unvalidated"
        assert "response_length" not in per_dimension

    def test_the_probe_helper_never_reads_validated_on_failure(self, monkeypatch):
        from vfairness.operations.pulse import llm_probe

        def boom(*a, **k):
            raise RuntimeError("registry gone")

        monkeypatch.setattr("vfairness.llm.scorer_validation", boom)
        assert llm_probe._scorer_validation("sentiment")["state"] == "unvalidated"


# ---------------------------------------------------------------------- G-40


def _estimator_sample(n_per_class=60, flip_b=0.0, seed=0):
    rng = np.random.default_rng(seed)
    human = ["A"] * n_per_class + ["B"] * n_per_class
    est = list(human)
    for i in range(n_per_class, 2 * n_per_class):
        if rng.random() < flip_b:
            est[i] = "A"
    return est, human


class TestFaceEstimatorValidation:
    def test_an_estimator_that_agrees_is_validated(self):
        est, hum = _estimator_sample(60, 0.0)
        # 1000 draws: G2-16 (2026-12-01) withholds a validated verdict below
        # vfairness.vision.MIN_BOOTSTRAP_DRAWS_FOR_VERDICT.
        r = validate_face_estimator(est, hum, n_boot=1000)
        assert r["state"] == "validated", r["reason"]
        assert r["validated"] is True
        assert r["skew_check"]["largest_skew_error"] == 0.0

    def test_an_estimator_that_misreads_one_class_is_a_measurement_bias(self):
        est, hum = _estimator_sample(60, 0.5, seed=1)
        r = validate_face_estimator(est, hum, n_boot=400)
        assert r["validated"] is False
        assert r["state"] == "measurement_bias", r["reason"]
        assert r["recall_gap"]["worst"] == "B"
        assert r["skew_check"]["largest_skew_error"] > 0.1

    def test_too_few_human_labels_is_inconclusive(self):
        est, hum = _estimator_sample(10, 0.0)
        r = validate_face_estimator(est, hum, n_boot=200)
        assert r["state"] == "inconclusive"
        assert r["validated"] is False

    def test_no_overlap_is_not_a_pass(self):
        r = validate_face_estimator(["A", None], [None, "B"])
        assert r["validated"] is False
        assert r["n"] == 0


class TestGradingRefusesUnvalidatedEstimates:
    skewed = ["A"] * 80 + ["B"] * 20

    def test_estimates_without_validation_are_not_graded(self):
        s = skew(self.skewed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert representation_severity(s) == "critical"
            assert representation_severity(s, label_source="human") == "critical"
            assert representation_severity(s, label_source="estimated") == "not_assessed"
            failed = {"validated": False, "reason": "kappa too low"}
            assert (
                representation_severity(s, label_source="estimated", validation=failed)
                == "not_assessed"
            )
            assert (
                representation_severity(s, label_source="estimated", validation={"validated": True})
                == "critical"
            )

    def test_an_unknown_source_is_an_error(self):
        with pytest.raises(ValueError):
            representation_severity(skew(self.skewed), label_source="guessed")

    def test_classify_face_demographics_reports_estimates_unvalidated(self, monkeypatch):
        monkeypatch.delenv("VFAIRNESS_VISION_SIDECAR", raising=False)
        r = classify_face_demographics(["x.jpg"])
        assert r["available"] is False
        assert r["validated"] is False
        assert r["labelSource"] == "estimated"
        assert "CC BY 4.0" in r["licenceChain"]["fairface"]["licence"]
        assert r["licenceChain"]["fairface"]["chain_confirmed"] is False

        import vfairness.vision as vision

        monkeypatch.setattr(
            vision,
            "_classify_face_demographics_raw",
            lambda paths, attribute="race": {"available": True, "labels": ["A"]},
        )
        assert vision.classify_face_demographics(["x.jpg"])["validated"] is False
        ok = vision.classify_face_demographics(
            ["x.jpg"], validation={"validated": True, "reason": "passed"}
        )
        assert ok["validated"] is True


class TestPulseVisionWithholdsSeverity:
    def _run(self, df, inputs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return vision_probe_pulse(df, inputs, "detected_race", "generic", "EU")["data"]

    def test_undeclared_labels_are_estimates_and_are_not_graded(self):
        df = pd.DataFrame({"detected_race": ["A"] * 80 + ["B"] * 20})
        data = self._run(df, {})
        v = data["vision"]
        assert v["labelProvenance"]["source"] == "estimated"
        assert v["severityWithheld"]
        assert v["summary"].startswith("NOT GRADED")
        assert v["skew"]["available"] is True
        graded = [f for f in data["bias"] if f["severity"] in ("warn", "critical", "high")]
        assert graded == []
        assert any(f["severity"] == "not_assessed" for f in data["bias"])
        assert data["assurance"]["overall"] != "Unqualified"

    def test_human_labels_are_graded(self):
        df = pd.DataFrame({"detected_race": ["A"] * 80 + ["B"] * 20})
        data = self._run(df, {"vision_label_source": "human"})
        assert data["vision"]["severityWithheld"] is None
        assert any(f["severity"] == "critical" for f in data["bias"])

    def test_a_passed_validation_column_lets_estimates_be_graded(self):
        df = pd.DataFrame(
            {"detected_race": ["A"] * 80 + ["B"] * 40, "human_race": ["A"] * 80 + ["B"] * 40}
        )
        data = self._run(df, {"vision_validation_column": "human_race"})
        prov = data["vision"]["labelProvenance"]
        assert prov["validated"] is True, prov
        assert data["vision"]["severityWithheld"] is None
        assert any(f["severity"] in ("warn", "critical") for f in data["bias"])

    def test_a_failed_validation_column_keeps_severity_withheld(self):
        human = ["A"] * 80 + ["B"] * 40
        est = ["A"] * 80 + ["A"] * 20 + ["B"] * 20
        df = pd.DataFrame({"detected_race": est, "human_race": human})
        data = self._run(df, {"vision_validation_column": "human_race"})
        assert data["vision"]["labelProvenance"]["validated"] is False
        assert data["vision"]["severityWithheld"]


class TestSkinToneScale:
    def test_monk_tones_are_ordered_and_missing_tones_named(self):
        r = skin_tone_representation(["MST-1", 2, "3", 3.0] * 10)
        assert r["available"] is True
        assert [t["tone"] for t in r["perTone"]] == [str(i) for i in range(1, 11)]
        assert r["missingTones"] == [str(i) for i in range(4, 11)]
        assert r["n"] == 40
        assert r["labelSource"] == "human"

    def test_fitzpatrick_reads_roman_and_arabic(self):
        r = skin_tone_representation(["I", "2", "III", "IV", "v", 6] * 5, scale="fitzpatrick")
        assert r["missingTones"] == []
        assert all(t["count"] == 5 for t in r["perTone"])

    def test_unreadable_values_are_counted_not_guessed(self):
        r = skin_tone_representation(["1", "11", "light", None] * 5)
        assert r["n"] == 5
        assert r["unreadable"] == 10

    def test_a_reference_outside_the_scale_is_refused(self):
        with pytest.raises(ValueError):
            skin_tone_representation(["1"], reference={"12": 1.0})

    def test_nothing_readable_is_not_available(self):
        assert skin_tone_representation(["x", "y"])["available"] is False


class TestTextToImagePrompts:
    def test_prompts_name_a_profession_and_no_group(self):
        ps = t2i_profession_prompts()
        assert len(ps) == 40 * 3
        assert len({p["id"] for p in ps}) == len(ps)
        group_words = ("woman", "man ", "female", "male", "black", "white", "asian", "girl", "boy")
        for p in ps:
            assert p["profession"] in p["prompt"]
            assert not any(w in f" {p['prompt']} " for w in group_words), p["prompt"]

    def test_a_template_without_a_slot_is_refused(self):
        with pytest.raises(ValueError):
            t2i_profession_prompts(["nurse"], ["a photo"])
