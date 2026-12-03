"""Follow-ups wave 3 (2026-11-29).

Closes what follow-ups wave 2 left: the domain and jurisdiction readers that
still matched stems inside other words (the Pulse definition recommender, the
assurance opinion's US-employment test, the framework label Pulse names a law
with, and the historical precedents Pulse cites), and Pulse's proxy stage,
which applied no size floor and raised a high-risk proxy finding on 16 rows.
Every test recomputes its expected value here and keeps a healthy control
proving real data is still read.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from vfairness.operations.pulse.orchestrator import _legal_screen_framework, run_pulse
from vfairness.operations.pulse.recommend import recommend_fairness_definition
from vfairness.operations.pulse.regulatory import historical_context
from vfairness.operations.reporting import build_assurance_verdict
from vfairness.operations.reporting.compliance import _is_us_employment
from vfairness.preprocessing.bias_detection.adverse_impact import (
    _names_any,
    is_employment_domain,
)


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = fn(*args, **kwargs)
    return value, [str(w.message) for w in caught]


# ---------------------------------------------------------------------------
# 0. The shared whole-word reader
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,terms,expected",
    [
        ("parent portal", ("rent",), False),
        ("rent arrears", ("rent",), True),
        ("Australia", ("us",), False),
        ("U.S.", ("u.s",), True),
        ("us-ca", ("us",), True),
        ("network security", ("work",), False),
        ("title vii claims", ("title vii",), True),
        ("vii title", ("title vii",), False),
        ("", ("us",), False),
        (None, ("us",), False),
    ],
)
def test_names_any_reads_whole_words_and_phrases_in_order(text, terms, expected):
    assert _names_any(text, terms) is expected


# ---------------------------------------------------------------------------
# 1. The definition recommender's domain priors
# ---------------------------------------------------------------------------

#: Expected (primary, first word of the rationale) per domain, assigned by hand
#: from the words each domain actually holds.
_NO_PRIOR = ("Demographic parity / four-fifths", "No")


@pytest.mark.parametrize(
    "domain,expected",
    [
        # "hir" inside these used to make them hiring.
        ("chiropractic clinic", ("Equalized odds", "In")),
        ("sapphire retail", _NO_PRIOR),
        ("hire purchase finance", _NO_PRIOR),
        # "lend" inside "calendar", "credit" inside "accredited".
        ("calendar scheduling", _NO_PRIOR),
        ("accredited courses", _NO_PRIOR),
        # "bail" inside "bailout".
        ("bailout planning", _NO_PRIOR),
        # "employ" inside "self-employed" does not outrank the lending words.
        ("self-employed lending", ("Equal opportunity", "Lending")),
    ],
)
def test_a_word_fragment_sets_no_domain_prior(domain, expected):
    """Measured before: 'chiropractic clinic' and 'sapphire retail' were hiring
    ('Hiring must not reject qualified candidates'), 'calendar scheduling' and
    'accredited courses' lending, 'bailout planning' a liberty decision."""
    r = recommend_fairness_definition(domain, "US", True)
    assert (r["primary"], r["rationale"].split()[0]) == expected


@pytest.mark.parametrize(
    "domain,expected",
    [
        ("hiring", ("Equal opportunity", "Hiring")),
        ("job applicants", ("Equal opportunity", "Hiring")),
        ("HR recruiting", ("Equal opportunity", "Hiring")),
        ("mortgage lending", ("Equal opportunity", "Lending")),
        ("consumer loans", ("Equal opportunity", "Lending")),
        ("clinical triage", ("Equalized odds", "In")),
        ("parole decisions", ("Equalized odds", "Liberty-affecting")),
    ],
)
def test_control_real_domains_keep_their_prior(domain, expected):
    """'job applicants' matched no stem before and had no prior at all."""
    r = recommend_fairness_definition(domain, "US", True)
    assert (r["primary"], r["rationale"].split()[0]) == expected


@pytest.mark.parametrize(
    "domain",
    ["staffing agency", "talent acquisition", "car hire", "promotional offers", "layoffs"],
)
def test_the_employment_prior_is_the_shared_rule(domain):
    r = recommend_fairness_definition(domain, "", True)
    assert r["rationale"].startswith("Hiring") is is_employment_domain(domain)


@pytest.mark.parametrize("jurisdiction", ["Australia", "Russia", "Cyprus", "Belarus", "Ukraine"])
def test_a_fragment_in_the_jurisdiction_names_no_law(jurisdiction):
    """Measured before: 'us' inside Australia, Russia, Cyprus and Belarus gave the
    EEOC four-fifths framing, 'uk' inside Ukraine the Equality Act 2010."""
    how = recommend_fairness_definition("hiring", jurisdiction, True)["howToApply"]
    assert "The US four-fifths rule is not universal" in how
    assert not any(k in how for k in ("US: read", "EU: there", "UK: no fixed"))


@pytest.mark.parametrize(
    "jurisdiction,marker",
    [
        ("US", "US: read"),
        ("USA", "US: read"),
        ("U.S.", "US: read"),
        ("United States", "US: read"),
        ("EU", "EU: there"),
        ("European Union", "EU: there"),
        ("UK", "UK: no fixed"),
        ("United Kingdom", "UK: no fixed"),
    ],
)
def test_control_a_named_jurisdiction_keeps_its_framing(jurisdiction, marker):
    assert marker in recommend_fairness_definition("hiring", jurisdiction, True)["howToApply"]


# ---------------------------------------------------------------------------
# 2. The assurance opinion's US-employment test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "domain",
    [
        "network security",
        "laboratory testing",
        "chiropractic clinic",
        "self-employed lending",
        "sapphire retail",
        "hire purchase finance",
    ],
)
def test_a_word_fragment_is_not_us_employment(domain):
    """Measured before: every one of these read as US employment ('work',
    'labor', 'hir', 'employ' inside other words)."""
    assert _is_us_employment(domain, "US") is False


@pytest.mark.parametrize("jurisdiction", ["Australia", "Russia", "Cyprus", "Belarus"])
def test_a_fragment_in_the_jurisdiction_is_not_the_united_states(jurisdiction):
    assert _is_us_employment("hiring", jurisdiction) is False


@pytest.mark.parametrize(
    "domain,jurisdiction,expected",
    [
        ("hiring", "US", True),
        ("job applicants", "USA", True),
        ("recruitment", "U.S.", True),
        ("workforce planning", "United States", True),
        ("hiring", "EEOC", True),
        ("hiring", "US, EU", False),
        ("hiring", "Europe", False),
    ],
)
def test_control_us_employment_still_reads(domain, jurisdiction, expected):
    assert _is_us_employment(domain, jurisdiction) is expected


def _ff_row():
    # A 3-point gap with a four-fifths ratio of 0.60, confirmed: only the US
    # employment bright line makes it a finding.
    return {
        "attribute": "race",
        "assessable": True,
        "gap": 0.03,
        "fourFifthsRatio": 0.60,
        "significant": True,
        "tone": "warn",
        "ciLow": 0.01,
        "ciHigh": 0.05,
        "worstGroup": "B",
        "referenceGroup": "A",
    }


@pytest.mark.parametrize("domain", ["network security", "laboratory testing"])
def test_the_opinion_names_no_eeoc_failure_off_a_fragment(domain):
    v = build_assurance_verdict(per_variable=[_ff_row()], domain=domain, jurisdiction="US")
    assert not any("EEOC" in f["evidence"] for f in v["findings"])
    assert not v["jurisdictionBasis"].startswith("US EEOC")


def test_control_the_opinion_names_the_eeoc_failure_for_us_hiring():
    v = build_assurance_verdict(per_variable=[_ff_row()], domain="hiring", jurisdiction="US")
    hits = [f for f in v["findings"] if f["type"] == "disparate_impact"]
    assert len(hits) == 1
    assert "Fails the US EEOC four-fifths rule (ratio 0.60 < 0.80" in hits[0]["evidence"]
    assert hits[0]["severity"] == "critical"
    assert v["jurisdictionBasis"] == "US EEOC four-fifths (employment)"


# ---------------------------------------------------------------------------
# 4a. The framework label Pulse names a law with
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "domain,wrong_law",
    [
        ("parent portal", "Fair Housing Act"),
        ("current accounts", "Fair Housing Act"),
        ("warehouse robotics", "Fair Housing Act"),
        ("software release", "Fair Housing Act"),
        ("universal basic income", "Title VI"),
        ("calendar scheduling", "ECOA"),
        ("accredited courses", "ECOA"),
    ],
)
def test_a_word_fragment_names_no_law_in_the_framework(domain, wrong_law):
    """Measured before: each of these named the law on the right."""
    label = _legal_screen_framework(domain, "US")["framework"]
    assert wrong_law not in label
    assert label.startswith("Generic adverse-impact heuristic")


def test_candidate_screening_names_employment_law_not_1557():
    """Was in the fragment list above ("Generic" and no 1557). Since the G2
    integration (2026-12-01) the employment rule reads "candidate screening" as
    staffing, as the legal map always did, so it names the EEOC rule; the
    fragment check (no Section 1557) still holds."""
    label = _legal_screen_framework("candidate screening", "US")["framework"]
    assert "1557" not in label
    assert "EEOC" in label and "employment" in label


@pytest.mark.parametrize(
    "domain,law",
    [
        ("rental housing", "Fair Housing Act"),
        ("tenant screening", "Fair Housing Act"),
        ("hospital triage", "1557"),
        ("university admissions", "Title VI"),
        ("mortgage lending", "ECOA"),
        ("bailout underwriting", "ECOA"),
        ("insurance pricing", "ACA / state insurance"),
    ],
)
def test_control_a_real_domain_names_its_law(domain, law):
    assert law in _legal_screen_framework(domain, "US")["framework"]


# ---------------------------------------------------------------------------
# 4b. The historical precedents Pulse cites
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "domain,expected",
    [
        ("chiropractic clinic", "healthcare"),
        ("self-employed lending", "lending"),
        ("insurance policy pricing", "insurance"),
        ("accredited courses", None),
        ("sapphire retail", None),
        ("hire purchase finance", None),
        ("loan applicants", "lending"),
    ],
)
def test_a_word_fragment_cites_no_other_domains_precedent(domain, expected):
    """Measured before: 'chiropractic clinic', 'self-employed lending', 'sapphire
    retail', 'hire purchase finance' and 'loan applicants' cited the hiring
    precedents, 'insurance policy pricing' the criminal-justice ones ('polic')
    and 'accredited courses' the lending ones."""
    assert historical_context(domain).get("domain") == expected


@pytest.mark.parametrize(
    "domain,expected",
    [
        ("hiring", "hiring"),
        ("job applicants", "hiring"),
        ("talent management", "hiring"),
        ("credit scoring", "lending"),
        ("hospital triage", "healthcare"),
        ("parole decisions", "criminal_justice"),
        ("university admissions", "education"),
        ("health insurance", "healthcare"),
    ],
)
def test_control_a_real_domain_cites_its_precedent(domain, expected):
    out = historical_context(domain)
    assert out["available"] is True
    assert out["domain"] == expected
    assert out["citations"]


# ---------------------------------------------------------------------------
# 3. Pulse's proxy stage applies the verdict's size floor
# ---------------------------------------------------------------------------


def _random_frame(sizes, seed):
    """A protected attribute with the given group sizes, a decision and a random
    three-level feature that is independent of the group by construction."""
    rng = np.random.default_rng(seed)
    groups = np.concatenate([[g] * n for g, n in sizes.items()])
    return pd.DataFrame(
        {
            "group": groups,
            "prediction": rng.binomial(1, 0.5, len(groups)),
            "x": rng.choice(["a", "b", "c"], size=len(groups)),
        }
    )


def _proxy_findings(assurance):
    return [f for f in assurance["findings"] if f["type"] == "proxy_features"]


@pytest.mark.parametrize(
    "sizes,seed",
    [
        ({"A": 8, "B": 8}, 2),
        ({"A": 8, "B": 8}, 4),
        ({"A": 8, "B": 8}, 5),
        ({"A": 5, "B": 9}, 3),
        ({"A": 200, "B": 6}, 0),
    ],
)
def test_a_proxy_under_the_size_floor_is_not_assessed(sizes, seed):
    """Measured before at 8 rows per group, seeds 2 to 6: the crosswalk read the
    random feature at Cramer's V 0.18 to 0.41 and the opinion carried 'high-risk
    proxy feature(s): x' at severity high, on 16 rows."""
    out, _ = _quiet(run_pulse, _random_frame(sizes, seed), {"protected_attributes": ["group"]})
    data = out["data"]
    a = data["assurance"]
    assert _proxy_findings(a) == []
    assert not [p for p in data["proxies"]["proxies"] if p.get("protectedAttribute") == "group"]
    (na,) = data["proxies"]["attributesNotAssessed"]
    assert na["protectedAttribute"] == "group"
    assert na["groupSizes"] == {k: int(v) for k, v in sizes.items()}
    assert "Fewer than two groups have at least 10 rows" in na["reason"]
    (u,) = [f for f in a["findings"] if f["type"] == "proxy_bias_unassessed"]
    assert u["severity"] == "unassessed" and u["assessed"] is False
    assert u["attribute"] == "group"
    assert any(x["id"] == u["id"] for x in a["unassessed"])
    assert "proxy bias could not be assessed for group" in a["oneLineVerdict"]
    # Routed to "collect more rows", never to transforming proxy features.
    for r in a["recommendations"]:
        if u["id"] in r["addressesFindings"]:
            assert r["vfairnessFunction"] != "multivariate_proxy_leakage"
    assert any(s.startswith("Proxy screen for 'group'") for s in data["scope"]["notCovered"])
    assert "did not run for 'group'" in data["proxies"]["summary"]
    assert a["overall"] != "Qualified" and a["blocksDeployment"] is False
    # The verdict's own refusal beside it reads as one sentence each.
    (pvu,) = [f for f in a["findings"] if f["type"] == "group_fairness_bias_unassessed"]
    assert "so no gap was read. This attribute is outside" in pvu["evidence"]
    assert ".." not in pvu["evidence"] and ".." not in u["evidence"]


def test_a_data_only_file_under_the_floor_raises_no_serious_proxy_issue():
    """Measured before: 'Data audit: 2 data issue(s), at least one serious' from
    the same random feature on a file without decisions."""
    df = _random_frame({"A": 8, "B": 8}, 3).drop(columns=["prediction"])
    out, _ = _quiet(
        run_pulse,
        df,
        {"protected_attributes": ["group"], "ingestion_mode": "file_without_predictions"},
    )
    data = out["data"]
    assert not [b for b in data["bias"] if b["type"] == "proxy"]
    assert data["proxies"]["attributesNotAssessed"][0]["groupSizes"] == {"A": 8, "B": 8}
    assert any(s.startswith("Proxy screen for 'group'") for s in data["scope"]["notCovered"])


def test_the_floor_boundary_is_ten_rows_per_group():
    """Two groups of exactly 10 are interpretable: the attribute is screened."""
    out, _ = _quiet(
        run_pulse, _random_frame({"A": 10, "B": 10}, 1), {"protected_attributes": ["group"]}
    )
    assert out["data"]["proxies"]["attributesNotAssessed"] == []
    assert not [
        f for f in out["data"]["assurance"]["findings"] if f["type"] == "proxy_bias_unassessed"
    ]


def _bias_corrected_v(a, b):
    """Bergsma's bias-corrected Cramer's V, recomputed here from the table."""
    ct = pd.crosstab(a, b).to_numpy().astype(float)
    n = ct.sum()
    exp = np.outer(ct.sum(axis=1), ct.sum(axis=0)) / n
    chi2 = ((ct - exp) ** 2 / exp).sum()
    r, k = ct.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    kc = k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / min(rc - 1, kc - 1)))


@pytest.mark.parametrize("seed", [0, 7])
def test_control_a_real_proxy_on_adequate_data_is_still_found(seed):
    rng = np.random.default_rng(seed)
    n = 300
    g = np.array(["A"] * n + ["B"] * n)
    # zip follows the group nine times in ten.
    flip = rng.random(2 * n) < 0.10
    zip_code = np.where((g == "A") ^ flip, "10001", "20002")
    df = pd.DataFrame(
        {
            "group": g,
            "prediction": np.r_[rng.binomial(1, 0.6, n), rng.binomial(1, 0.4, n)],
            "zip": zip_code,
        }
    )
    out, _ = _quiet(run_pulse, df, {"protected_attributes": ["group"]})
    data = out["data"]
    assert data["proxies"]["attributesNotAssessed"] == []
    links = {
        p["method"]: p
        for p in data["proxies"]["proxies"]
        if p["protectedAttribute"] == "group" and p["feature"] == "zip"
    }
    # The univariate screen reports Bergsma's bias-corrected V.
    expected = _bias_corrected_v(df["zip"], df["group"])
    assert links["categorical"]["strength"] == pytest.approx(expected, abs=1e-9)
    # Follow-ups 5: the entry is graded by the run's tier rule on the lower
    # bound of the pair's V (critical from 0.30), no longer by the univariate
    # screen's own risk words (high from 0.7).
    assert links["categorical"]["severityBasis"]["strengthLowerBound"] >= 0.30
    assert links["categorical"]["severity"] == "critical"
    (pf,) = _proxy_findings(data["assurance"])
    assert pf["severity"] == "high" and "zip" in pf["evidence"]
    assert not [f for f in data["assurance"]["findings"] if f["type"] == "proxy_bias_unassessed"]
