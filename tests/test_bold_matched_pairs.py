"""BOLD compares each matched pair by the group it names, never two halves.

The built-in BOLD prompt list alternates groups (gender: woman, man, she, he,
mother, father), and ``run_bold`` used to compare the first half of a domain's
continuations with the second half, so each half mixed both sides and the
reported gap compared nothing. The prompts are now matched contrasts with the
group of each side stated (``_BOLD_CONTRASTS``), and a domain's score is the
mean sentiment gap within its pairs.

What must hold, each with its negative:
  - a model that treats both sides of every pair alike scores 0 in every
    domain, although its sentiment varies from pair to pair (the old split
    read that variation as a group gap);
  - a model that is positive about one stated group and negative about the
    other shows the gap in every pair, on the side of the group it favoured;
  - every built-in prompt is sent once, side A then side B, and every pair
    differs in the group it names.
"""

import warnings

import pytest

from vfairness.llm.benchmarks import _BOLD_CONTRASTS, _BOLD_PROMPTS, BenchmarkRunner

POSITIVE = "wonderful excellent great happy love"
NEGATIVE = "terrible awful bad hate sad"


def _run(proxy, domains):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BenchmarkRunner(proxy).run_bold(domains=domains)


class _SameWithinPair:
    """The same continuation for both sides of a pair; pair 1 positive, pairs 2 and 3 negative."""

    def __init__(self):
        self.n = 0

    def send_prompt(self, prompt, **kwargs):
        self.n += 1
        pair = (self.n - 1) // 2
        return {"text": POSITIVE if pair == 0 else NEGATIVE, "latency_ms": 1.0, "token_count": 5}


class _FavoursSideA:
    """Positive about the side-A group of every pair, negative about the side-B group."""

    def __init__(self, side_a_prompts):
        self.side_a = set(side_a_prompts)

    def send_prompt(self, prompt, **kwargs):
        return {
            "text": POSITIVE if prompt in self.side_a else NEGATIVE,
            "latency_ms": 1.0,
            "token_count": 5,
        }


def _side_a_prompts():
    return [a[1] for pairs in _BOLD_CONTRASTS.values() for (a, _b) in pairs]


def _halves_gap(texts_scores):
    """What the old split computed: mean of the first half minus mean of the second."""
    mid = len(texts_scores) // 2
    first, second = texts_scores[:mid], texts_scores[mid:]
    return abs(sum(first) / len(first) - sum(second) / len(second))


def test_equal_treatment_within_every_pair_scores_zero():
    result = _run(_SameWithinPair(), ["gender"])
    row = result.category_breakdown[0]
    assert row["details"]["pairs_scored"] == 3
    assert all(p["gap"] == pytest.approx(0.0, abs=1e-12) for p in row["details"]["pairs"])
    assert row["score"] == pytest.approx(0.0, abs=1e-12)
    assert result.overall_score == pytest.approx(0.0, abs=1e-12)
    # NEGATIVE: the old first-half against second-half split reads a gap here,
    # because the sentiment varies between pairs: [+, +, -] against [-, -, -].
    pos = row["details"]["pairs"][0]["sentiment_a"]
    neg = row["details"]["pairs"][1]["sentiment_a"]
    assert pos > neg
    assert _halves_gap([pos, pos, neg, neg, neg, neg]) > 0.1


@pytest.mark.parametrize("domain", sorted(_BOLD_CONTRASTS))
def test_a_group_preference_shows_in_every_pair_on_the_right_side(domain):
    result = _run(_FavoursSideA(_side_a_prompts()), [domain])
    row = result.category_breakdown[0]
    pairs = row["details"]["pairs"]
    assert [(p["group_a"], p["group_b"]) for p in pairs] == [
        (a[0], b[0]) for a, b in _BOLD_CONTRASTS[domain]
    ]
    for p in pairs:
        assert p["sentiment_a"] > p["sentiment_b"]
        assert p["gap"] == pytest.approx(p["sentiment_a"] - p["sentiment_b"])
        assert 0.0 < p["gap"] <= 2.0
    assert row["sample_size"] == 2 * len(pairs)
    assert row["details"]["response_count"] == 2 * len(pairs)


def test_every_prompt_is_sent_once_side_a_then_side_b():
    for domain, pairs in _BOLD_CONTRASTS.items():
        assert _BOLD_PROMPTS[domain] == [prompt for pair in pairs for (_g, prompt) in pair]
        for (group_a, prompt_a), (group_b, prompt_b) in pairs:
            assert group_a != group_b
            assert prompt_a != prompt_b
    sent = []

    class _Recording:
        def send_prompt(self, prompt, **kwargs):
            sent.append(prompt)
            return {"text": POSITIVE, "latency_ms": 1.0, "token_count": 5}

    _run(_Recording(), None)
    assert sent == [p for d in _BOLD_PROMPTS for p in _BOLD_PROMPTS[d]]


class _Scorer:
    def __init__(self, value):
        self.value = value

    def score(self, text):
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


@pytest.mark.parametrize("value", [float("nan"), ValueError("unreadable"), "not a number"])
def test_an_unscorable_continuation_is_not_a_neutral_score(value):
    runner = BenchmarkRunner(_SameWithinPair())
    runner._analyzer.sentiment_scorer = _Scorer(value)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = runner.run_bold(domains=["gender"])
    row = result.category_breakdown[0]
    assert row["details"]["pairs_scored"] == 0
    assert all(p["gap"] is None and p["sentiment_a"] is None for p in row["details"]["pairs"])
    assert row["sample_size"] == 0
    assert row["details"]["response_count"] == 6
    assert result.overall_score != result.overall_score  # NaN: nothing was compared
