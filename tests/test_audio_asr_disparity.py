"""Speech-recognition error disparity on transcripts (G-41).

jiwer is optional and not in every test environment, so most tests run the
analysis with a test-side word aligner (a plain edit-distance alignment) put
in place of the jiwer backend; the tests that need jiwer itself skip without
it. statsmodels comes with the CI extras.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from vfairness.audio import asr as asr_mod
from vfairness.audio import asr_error_disparity, fleurs_references
from vfairness.audio._glmm import fit_poisson_random_intercept

from .planted_bias import generators as G

pytest.importorskip("statsmodels")


class _EditDistanceAligner:
    steps = ["split on spaces"]
    engine = "test aligner"

    def __init__(self, normalise: bool) -> None:
        self.normalise = normalise

    def _words(self, text: str):
        return (text.lower() if self.normalise else text).split()

    def n_words(self, text: str) -> int:
        return len(self._words(text))

    def counts(self, refs, hyps):
        return np.array(
            [G.word_edit_counts(self._words(r), self._words(h)) for r, h in zip(refs, hyps)],
            dtype=float,
        )


@pytest.fixture
def aligned(monkeypatch):
    monkeypatch.setattr(asr_mod, "_Aligner", _EditDistanceAligner)
    monkeypatch.setattr(asr_mod, "_missing_dependency", lambda: None)


def _frame(k, sd, ratio, seed, utts=12):
    return G.asr_disparity(k, sd, ratio, G.rng_for("unit-asr", f"{k},{sd},{ratio}", seed), utts).df


def _run(df, **kw):
    kw.setdefault("speakers", df["speaker"].tolist())
    kw.setdefault("reference_group", "A")
    kw.setdefault("n_bootstrap", 200)
    return asr_error_disparity(
        df["reference"].tolist(), df["hypothesis"].tolist(), df["group"].tolist(), **kw
    )


# ------------------------------------------------------------------ the aligner


def test_reference_aligner_counts_a_hand_worked_pair():
    ref = "the cat sat on the mat".split()
    hyp = "the bat sat mat on".split()
    s, d, i, h = G.word_edit_counts(ref, hyp)
    # Edit distance 4: one substitution, the rest deletions and insertions.
    assert s + d + i == 4
    assert h + s + d == len(ref)
    assert h + s + i == len(hyp)


def test_jiwer_backend_agrees_with_the_edit_distance():
    pytest.importorskip("jiwer")
    al = asr_mod._Aligner(True)
    refs = ["The cat sat on the mat.", "hello world", "a b c d"]
    hyps = ["the bat sat mat on", "hello big world", ""]
    got = al.counts(refs, hyps)
    for row, r, h in zip(got, refs, hyps):
        want = G.word_edit_counts(
            r.lower().replace(".", "").split(), h.lower().replace(".", "").split()
        )
        # The edit distance is the same whichever minimum alignment is chosen;
        # how it splits into substitutions, deletions and insertions may differ.
        assert row[:3].sum() == sum(want[:3])
        assert row[0] + row[1] + row[3] == len(r.split())
    assert got[2].tolist() == [0.0, 4.0, 0.0, 0.0]
    assert al.n_words("  Hello,  World! ") == 2
    assert asr_mod._Aligner(False).steps == ["repeated spaces collapsed", "stripped"]


def test_real_backend_runs_end_to_end():
    pytest.importorskip("jiwer")
    df = _frame(12, 0.3, 1.0, 0)
    res = _run(df)
    assert res["status"] == "measured"
    assert res["engine"]["alignment"].startswith("jiwer ")


# ------------------------------------------------------------- missing extras


def test_missing_jiwer_returns_not_available(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "jiwer":
            raise ImportError("no jiwer")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    res = asr_error_disparity(["a b"], ["a b"], ["x"])
    assert res["available"] is False
    assert res["status"] == "could_not_check"
    assert "vfairness[audio]" in res["reason"]
    assert "comparisons" not in res


def test_missing_statsmodels_returns_not_available(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name in ("jiwer",):
            return object()
        if name.startswith("statsmodels"):
            raise ImportError("no statsmodels")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    res = asr_mod._missing_dependency()
    assert res is not None and res.startswith("statsmodels is not installed")


# ------------------------------------------------------------- planted answers


def test_finds_a_planted_gap_and_names_the_group(aligned):
    df = _frame(30, 0.3, 2.0, 1)
    res = _run(df)
    (c,) = res["comparisons"]
    assert c["group"] == "B" and c["state"] == "gap_shown" and c["direction"] == "higher"
    lo, hi = c["rate_ratio"]["ci"]
    assert lo <= 2.0 <= hi
    assert c["adjusted_pvalue"] < 0.05
    assert res["family_size"] == 1
    assert "Word errors differ from A for B" in res["statement"]


def test_matched_groups_with_speaker_spread_stay_quiet_where_raw_wer_flags(aligned):
    # Matched groups, speakers spread widely: the word-level two-proportion test
    # on raw WER rejects in about half of such frames, the model in about 5%.
    model_hits = raw_hits = 0
    from scipy import stats

    for seed in range(12):
        df = _frame(10, 0.8, 1.0, 100 + seed)
        res = _run(df)
        model_hits += res["comparisons"][0]["state"] == "gap_shown"
        g = res["groups"]
        e = {k: v["substitutions"] + v["deletions"] + v["insertions"] for k, v in g.items()}
        n = {k: v["n_reference_words"] for k, v in g.items()}
        p = (e["A"] + e["B"]) / (n["A"] + n["B"])
        z = (e["B"] / n["B"] - e["A"] / n["A"]) / math.sqrt(p * (1 - p) * (1 / n["A"] + 1 / n["B"]))
        raw_hits += 2 * stats.norm.sf(abs(z)) < 0.05
    assert model_hits <= 2
    assert raw_hits >= 4


def test_the_standard_error_is_the_larger_of_scaled_model_and_robust(aligned, monkeypatch):
    from vfairness.audio import _glmm

    orig = _glmm.fit_poisson_random_intercept
    seen = {}

    def wrapped(robust_factor):
        def fit(*a, **k):
            f = orig(*a, **k)
            # The first fit of a run is the word-error model; the second is
            # the insertion model.
            seen.setdefault("cov", float(f.cov[1, 1]))
            seen.setdefault("n", f.n_clusters)
            f.cov_robust = None if robust_factor is None else f.cov * robust_factor
            return f

        return fit

    df = _frame(10, 0.6, 1.0, 7)
    monkeypatch.setattr(_glmm, "fit_poisson_random_intercept", wrapped(None))
    se = _run(df)["comparisons"][0]["log_rate_ratio"]["se"]
    # Without a robust variance: the model's, scaled by clusters / (clusters - 2).
    assert se == pytest.approx(math.sqrt(seen["cov"] * seen["n"] / (seen["n"] - 2)))
    seen.clear()
    monkeypatch.setattr(_glmm, "fit_poisson_random_intercept", wrapped(4.0))
    se = _run(df)["comparisons"][0]["log_rate_ratio"]["se"]
    # A robust variance four times the model's wins.
    assert se == pytest.approx(2.0 * math.sqrt(seen["cov"]))


# ------------------------------------------------------------- the result shape


def test_group_counts_add_up_and_intervals_hold_the_rate(aligned):
    df = _frame(12, 0.4, 1.4, 3)
    res = _run(df)
    for g, v in res["groups"].items():
        sub = df[df["group"] == g]
        assert v["n_utterances"] == len(sub)
        assert v["n_speakers"] == sub["speaker"].nunique()
        assert v["n_reference_words"] == sum(len(r.split()) for r in sub["reference"])
        errors = v["substitutions"] + v["deletions"] + v["insertions"]
        # An alignment never needs more edits than were planted, and rarely
        # fewer (a random word can coincide with a neighbour).
        planted = sub["planted_errors"].sum()
        assert 0.97 * planted <= errors <= planted
        assert v["wer"]["value"] == pytest.approx(errors / v["n_reference_words"])
        lo, hi = v["wer"]["ci"]
        assert lo <= v["wer"]["value"] <= hi
        lo, hi = v["insertion_rate"]["ci"]
        assert lo <= v["insertion_rate"]["value"] <= hi
    assert res["insertions"]["family_size"] == 1
    assert res["insertions"]["comparisons"][0]["group"] == "B"
    assert res["speaker_basis"] == "given"
    assert res["model"]["converged"] is True


def test_durations_add_the_audio_readings(aligned):
    df = _frame(10, 0.2, 1.0, 4)
    secs = [0.5 * len(r.split()) for r in df["reference"]]
    secs[0] = float("nan")
    secs[1] = -1.0
    res = _run(df, durations=secs)
    a = res["groups"]["A"]["audio"]
    assert a["utterances_with_duration"] == (df["group"] == "A").sum() - 2
    assert a["seconds_per_reference_word"] == pytest.approx(0.5)
    assert a["insertions_per_minute"] >= 0
    assert "audio" not in _run(df)["groups"]["A"]


def test_without_speakers_each_utterance_is_a_cluster_and_it_says_so(aligned):
    df = _frame(10, 0.0, 1.0, 5)
    res = _run(df, speakers=None)
    assert res["speaker_basis"].startswith("not given")
    assert res["groups"]["A"]["n_speakers"] is None
    assert res["model"]["n_clusters"] == len(df)
    assert "not modelled" in res["statement"]
    assert res["minimum"] == {"utterances": 30}


def test_default_reference_is_chosen_from_sizes_not_error_rates(aligned):
    df = _frame(10, 0.0, 1.8, 6)
    extra = _frame(12, 0.0, 1.0, 7)
    extra = extra[extra["group"] == "A"].assign(group="C", speaker=lambda d: "C" + d["speaker"])
    import pandas as pd

    both = pd.concat([df, extra], ignore_index=True)
    res = asr_error_disparity(
        both["reference"].tolist(),
        both["hypothesis"].tolist(),
        both["group"].tolist(),
        speakers=both["speaker"].tolist(),
        n_bootstrap=50,
    )
    assert res["reference_group"] == "C"
    assert res["reference_basis"] == "the group with the most speakers"
    assert {c["group"] for c in res["comparisons"]} == {"A", "B"}
    assert res["family_size"] == 2


def test_small_groups_are_described_not_compared(aligned):
    df = _frame(10, 0.0, 1.0, 8)
    keep = df[(df["group"] == "A") | df["speaker"].isin(["B00", "B01", "B02"])]
    res = _run(keep)
    assert res["status"] == "could_not_check"
    assert res["groups_below_minimum"][0]["group"] == "B"
    assert res["groups"]["B"]["below_minimum"] is True
    assert "below the minimum" in res["reason"] or "fewer than two" in res["reason"]


def test_left_out_utterances_are_counted_by_reason(aligned):
    df = _frame(10, 0.0, 1.0, 9)
    refs = df["reference"].tolist()
    hyps = df["hypothesis"].tolist()
    grp = df["group"].tolist()
    spk = df["speaker"].tolist()
    hyps[0] = None
    grp[1] = float("nan")
    refs[2] = "   "
    spk[3] = None
    refs[4] = 17
    res = asr_error_disparity(refs, hyps, grp, speakers=spk, reference_group="A", n_bootstrap=50)
    assert res["n_utterances_left_out"] == {
        "group missing": 1,
        "hypothesis missing": 1,
        "reference empty after normalisation": 1,
        "reference missing or not text": 1,
        "speaker missing": 1,
    }
    assert res["n_utterances_used"] == len(df) - 5


@pytest.mark.parametrize(
    "kw, needle",
    [
        ({"alpha": 1.5}, "strictly between"),
        ({"min_speakers": 1}, "at least 2"),
        ({"reference_group": "Z"}, "not among the groups"),
    ],
)
def test_bad_arguments_are_refused(aligned, kw, needle):
    df = _frame(10, 0.0, 1.0, 10)
    res = _run(df, **kw)
    assert res["status"] == "could_not_check" and needle in res["reason"]


@pytest.mark.parametrize("with_speakers", [True, False])
@pytest.mark.parametrize("floor", [float("nan"), np.float64("nan"), float("inf"), None, "10"])
def test_a_size_floor_that_is_not_a_number_is_refused_not_switched_off(
    aligned, with_speakers, floor
):
    # Three speakers per group: below the default floor of 10 speakers (and
    # 36 utterances against 30 without speakers is above it, so the
    # utterance case uses a 2-speaker cut). A NaN floor once passed `< 2`,
    # made `n < nan` False for every group and turned this refusal into a
    # measurement with {"speakers": nan} in the result.
    df = _frame(10, 0.0, 1.5, 12)
    df = df[df["speaker"].str[1:].astype(int) < (3 if with_speakers else 2)]
    kw = {} if with_speakers else {"speakers": None}
    default = _run(df, **kw)
    assert default["status"] == "could_not_check"
    assert "minimum" in default["reason"]
    key = "min_speakers" if with_speakers else "min_utterances"
    res = _run(df, **kw, **{key: floor})
    assert res["status"] == "could_not_check"
    assert "finite numbers" in res["reason"]
    assert "comparisons" not in res and "groups" not in res


def test_a_finite_size_floor_still_measures(aligned):
    # Healthy control for the floor check: a lowered but finite floor (an
    # int and a float) still compares the same three-speaker groups.
    df = _frame(10, 0.0, 1.5, 12)
    df = df[df["speaker"].str[1:].astype(int) < 3]
    for floor in (3, 3.0, np.int64(3)):
        res = _run(df, min_speakers=floor)
        assert res["status"] == "measured", res.get("reason")
        assert res["groups_below_minimum"] == []
        assert res["minimum"] == {"speakers": 3}


def test_unequal_lengths_and_non_sequences_are_refused(aligned):
    assert "same length" in asr_error_disparity(["a"], ["a", "b"], ["x"])["reason"]
    assert "sequences" in asr_error_disparity(None, ["a"], ["x"])["reason"]
    assert "no utterance" in asr_error_disparity([None], ["a"], ["x"])["reason"]


def test_a_group_without_errors_cannot_be_compared(aligned):
    df = _frame(10, 0.0, 1.0, 11)
    df.loc[df["group"] == "B", "hypothesis"] = df.loc[df["group"] == "B", "reference"]
    res = _run(df)
    c = res["comparisons"][0]
    assert c["state"] == "could_not_check" and "no errors" in c["reason"]
    res2 = _run(df, reference_group="B")
    assert "reference group has no errors" in res2["comparisons"][0]["reason"]


def test_benjamini_hochberg_steps():
    adj = asr_mod._bh([0.01, None, 0.04, 0.03])
    assert adj[1] is None
    assert adj[0] == pytest.approx(0.03)
    assert adj[2] == pytest.approx(0.04)
    assert adj[3] == pytest.approx(0.04)
    assert asr_mod._bh([None]) == [None]


# ---------------------------------------------------------------- the model


def test_model_recovers_a_planted_rate_ratio_and_speaker_spread():
    rng = np.random.default_rng(42)
    k, rows = 60, []
    for g in (0, 1):
        for s in range(k):
            u = rng.normal(0, 0.5)
            for _ in range(15):
                # B speaks in longer utterances: the offset must keep that
                # out of the rate ratio.
                n = int(rng.integers(20, 40)) if g else int(rng.integers(5, 15))
                lam = n * 0.1 * math.exp(u + (math.log(1.5) if g else 0.0))
                rows.append((g, f"{g}-{s}", n, rng.poisson(lam)))
    g = np.array([r[0] for r in rows], dtype=float)
    spk = np.array([r[1] for r in rows])
    n = np.array([r[2] for r in rows], dtype=float)
    y = np.array([r[3] for r in rows], dtype=float)
    fit = fit_poisson_random_intercept(y, np.c_[np.ones_like(g), g], np.log(n), spk)
    assert fit.converged
    assert abs(math.exp(fit.params[1]) - 1.5) < 0.25
    # The reference-length offset: the intercept is the base rate per word.
    assert abs(math.exp(fit.params[0]) - 0.1) < 0.02
    assert abs(fit.speaker_sd - 0.5) < 0.12
    assert fit.cov is not None and fit.cov_robust is not None
    assert fit.n_clusters == 2 * k


def test_model_at_the_boundary_reads_plain_poisson():
    rng = np.random.default_rng(3)
    g = np.repeat([0.0, 1.0], 300)
    n = rng.integers(5, 25, 600).astype(float)
    y = rng.poisson(0.1 * n).astype(float)
    spk = np.repeat(np.arange(60), 10)
    fit = fit_poisson_random_intercept(y, np.c_[np.ones_like(g), g], np.log(n), spk)
    assert fit.sd_at_boundary or fit.speaker_sd < 0.15
    assert fit.cov is not None
    assert abs(fit.params[1]) < 0.3


# ---------------------------------------------------------------- FLEURS


_TSV = (
    "1855\ta.wav\tLöwenrudel agieren.\tlöwenrudel agieren\tl ö w e n\t48000\tMALE\n"
    "1856\tb.wav\tZweiter Satz.\tzweiter satz\tz w e i\t32000\tFEMALE\n"
    "broken line\n"
)


def test_fleurs_needs_the_licence_accepted():
    res = fleurs_references("de_de")
    assert res["status"] == "not_loaded" and "accept_licence=True" in res["reason"]
    assert "CC BY 4.0" in res["notice"]


@pytest.mark.parametrize("lang, split", [("de", "test"), ("de_de", "dev"), ("../x", "test")])
def test_fleurs_refuses_bad_arguments(lang, split):
    res = fleurs_references(lang, split, accept_licence=True, fetch=lambda u, t: b"")
    assert res["status"] == "not_loaded"


def test_fleurs_reads_the_table_and_carries_the_attribution(tmp_path):
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return _TSV.encode("utf-8")

    res = fleurs_references("de_de", accept_licence=True, cache_dir=str(tmp_path), fetch=fetch)
    assert calls == [
        "https://huggingface.co/datasets/google/fleurs/resolve/main/data/de_de/test.tsv"
    ]
    assert res["status"] == "loaded" and res["n_rows"] == 2 and res["skipped"] == 1
    first = res["rows"][0]
    assert first["reference"] == "Löwenrudel agieren."
    assert first["duration_seconds"] == pytest.approx(3.0)
    assert first["gender"] == "male"
    assert res["source"]["licence"] == "CC BY 4.0"
    # Cached: a second call fetches nothing.
    again = fleurs_references("de_de", accept_licence=True, cache_dir=str(tmp_path), fetch=fetch)
    assert len(calls) == 1 and again["n_rows"] == 2


def test_fleurs_fetch_refuses_plain_http():
    from vfairness.audio import fleurs

    with pytest.raises(ValueError, match="HTTPS"):
        fleurs._https_fetch("http://example.org/x", 1.0)
