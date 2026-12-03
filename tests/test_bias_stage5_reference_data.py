"""G-43, G-44, G-45 addition halves: cited reference data, deprivation screen, precedent store.

* G-43: ``vfairness.reference_data.reference_shares`` answers with a cited table
  for the jurisdiction asked, or with an explicit "no reference data here", and
  ``BiasDetector(jurisdiction=...)`` grades representation against it.
* G-44: ``area_deprivation_screen`` reads outcome rates by deprivation decile
  against a packaged open index (England, Wales, Scotland, Germany).
* G-45: one jurisdiction-keyed precedent store, read by the library banner and
  by Pulse; an unsourced claim is refused when the store loads.

The planted cases: a resolver that returns another jurisdiction's or another
period's table fails ``_check_resolver``; an index read the wrong way round
(GISD's decile 10 is the most deprived) reports the opposite direction and
fails; a precedent claim without a source makes the store refuse to load.
"""

from __future__ import annotations

import json
import math
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vfairness import reference_data as rd
from vfairness.legal import precedents as pc
from vfairness.preprocessing.bias_detection import (
    AREA_DEPRIVATION_LABEL,
    BiasDetector,
    area_deprivation_screen,
    attribute_historical_pattern,
    detect_representation_bias,
    domain_historical_context,
)
from vfairness.reference_data import deprivation_index, reference_catalogue, reference_shares

_EU27 = set(
    "AT BE BG CY CZ DE DK EE EL ES FI FR HR HU IE IT LT LU LV MT NL PL PT RO SE SI SK".split()
)
_EFTA = {"CH", "IS", "LI", "NO"}


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ── G-43: the packaged tables ────────────────────────────────────────────────


def test_every_packaged_table_is_cited_licensed_and_adds_up():
    pop = rd._population()
    assert pop["tables"], "no packaged tables"
    for sid, src in pop["sources"].items():
        lic = src["licence"]
        assert lic["commercial_use"] is True, sid
        assert lic["share_alike"] is False, sid
        assert lic["attribution_required"] is True, sid
        for key in (
            "publisher",
            "table_id",
            "url",
            "period",
            "retrieved",
            "attribution",
            "changes",
            "refresh",
        ):
            assert src.get(key), (sid, key)
        assert src["retrieved"] == pop["retrieved"]
    for t in pop["tables"]:
        assert t["source"] in pop["sources"], t["id"]
        assert all(isinstance(v, int) and v >= 0 for v in t["counts"].values()), t["id"]
        # Each table adds up to its own total (ONS census tables carry cell key
        # perturbation, so the totals of two ONS tables may differ slightly).
        assert sum(t["counts"].values()) == t["total"], t["id"]
        assert t["period"] == pop["sources"][t["source"]]["period"], t["id"]


def test_eurostat_rows_are_eu_and_efta_only_and_confidential_cells_are_withheld():
    # The Eurostat notice excepts data for any other country from commercial
    # reuse, and a cell flagged 'not for publication' would be recoverable from
    # the total, so neither may be packaged.
    pop = rd._population()
    geos = {t["geography"]["code"] for t in pop["tables"] if t["source"].startswith("eurostat_")}
    assert geos <= _EU27 | _EFTA | {"EU27_2020"}, geos - (_EU27 | _EFTA | {"EU27_2020"})
    for t in pop["tables"]:
        assert not any("not for publication" in f for f in t["flags"]), t["id"]
    withheld = pop["sources"]["eurostat_migr_pop3ctb"].get("geographies_withheld", [])
    assert {w["geography"] for w in withheld} == {"EU27_2020", "LT"}
    assert not [
        t
        for t in pop["tables"]
        if t["source"] == "eurostat_migr_pop3ctb" and t["geography"]["code"] == "LT"
    ]


def test_deprivation_files_match_their_records():
    for index_id, rec in rd._deprivation_records()["indices"].items():
        idx = deprivation_index(index_id)
        assert len(idx["deciles"]) == rec["n_areas"], index_id
        assert set(idx["deciles"].values()) == set(range(1, 11)), index_id
        assert idx["most_deprived_decile"] in (1, 10)
        assert idx["licence"]["commercial_use"] is True and idx["licence"]["share_alike"] is False
        assert idx["attribution"] and idx["retrieved"]
        import re

        pat = re.compile(rec["area_code_pattern"])
        assert all(pat.match(code) for code in idx["deciles"]), index_id
    with pytest.raises(ValueError):
        deprivation_index("switzerland_sep")


# ── G-43: the resolver ───────────────────────────────────────────────────────

_EXPECTED = [
    # (ground, jurisdiction, kwargs, geography code, source family)
    ("sex", "ch", {}, "CH", "fso"),
    ("sex", "Switzerland", {"geography": "ZH"}, "CH-ZH", "fso"),
    ("sex", "ch", {"source": "eurostat"}, "CH", "eurostat"),
    ("age", "Germany", {}, "DE", "eurostat"),
    ("citizenship", "fr", {}, "FR", "eurostat"),
    ("country_of_birth", "AT", {}, "AT", "eurostat"),
    ("sex", "eu", {}, "EU27_2020", "eurostat"),
    ("ethnicity", "uk", {}, "K04000001", "ons"),
    ("sex", "wales", {}, "W92000004", "ons"),
    ("sex", "uk", {"geography": "London"}, "E12000007", "ons"),
    ("sex", "gr", {}, "EL", "eurostat"),
]


def _check_resolver(resolver):
    """The invariant a resolver must keep: the table it returns is the one asked for."""
    for ground, juris, kw, code, family in _EXPECTED:
        out = resolver(ground, juris, **kw)
        assert out["status"] == "available", (ground, juris, out["reason"])
        assert out["geography"]["code"] == code, (ground, juris, out["geography"])
        assert out["source_id"].split("_", 1)[0] == family, (ground, juris, out["source_id"])
        assert out["table_id"].split(":")[2] == code
        assert math.isclose(sum(out["shares"].values()), 1.0, rel_tol=0, abs_tol=1e-12)
        assert out["period"] == out["periods_available"][-1]
    asked = resolver("sex", "ch", period="2019")
    assert asked["status"] == "not_found" and asked["shares"] is None, asked
    latest = resolver("sex", "ch")["period"]
    assert resolver("sex", "ch", period=latest)["period"] == latest


def test_resolver_returns_the_table_for_the_jurisdiction_and_period_asked():
    _check_resolver(reference_shares)


def test_planted_a_resolver_that_swaps_jurisdiction_or_period_fails_the_check():
    def wrong_country(ground, juris, **kw):
        if juris == "ch":
            juris = "de"
        return reference_shares(ground, juris, **kw)

    def any_period(ground, juris, **kw):
        kw.pop("period", None)  # serves the latest year whatever was asked
        return reference_shares(ground, juris, **kw)

    def wrong_source(ground, juris, **kw):
        if juris == "ch":
            kw.setdefault("source", "eurostat")  # passes over the national office
        return reference_shares(ground, juris, **kw)

    for broken in (wrong_country, any_period, wrong_source):
        with pytest.raises(AssertionError):
            _check_resolver(broken)


def test_grounds_without_reference_data_say_so_with_the_reason():
    eth = reference_shares("ethnicity", "ch")
    assert eth["status"] == "no_reference_data" and eth["shares"] is None
    assert "England and Wales" in eth["reason"]
    us = reference_shares("sex", "United States")
    assert us["status"] == "no_reference_data" and "API" in us["reason"]
    sct = reference_shares("sex", "scotland")
    assert sct["status"] == "no_reference_data"
    assert "not a finding" in us["statement"]


@pytest.mark.parametrize("juris", ["uk", "england", "wales", "england and wales"])
@pytest.mark.parametrize("geo", ["Spain", "ES", "Greece", "EL", "Estonia", "EE", "EU27_2020"])
def test_a_uk_request_never_answers_with_a_eurostat_country(juris, geo):
    # The UK filter once admitted every code starting with E or W, so a UK,
    # England or Wales request for Spain answered "available" with Spain's
    # Eurostat table presented as the UK reference.
    out = reference_shares("sex", juris, geography=geo)
    assert out["status"] == "not_found" and out["shares"] is None, out.get("geography")
    assert "no packaged geography" in out["reason"]


def test_a_nation_answers_for_its_own_geographies_only():
    for juris, geo, code in (
        ("uk", "London", "E12000007"),
        ("uk", "Wales", "W92000004"),
        ("england", "London", "E12000007"),
        ("england", "England", "E92000001"),
        ("wales", "Wales", "W92000004"),
        ("england and wales", "Wales", "W92000004"),
        ("es", "Spain", "ES"),
    ):
        out = reference_shares("sex", juris, geography=geo)
        assert out["status"] == "available", (juris, geo, out["reason"])
        assert out["geography"]["code"] == code
    for juris, geo in (("england", "Wales"), ("wales", "London"), ("wales", "England")):
        assert reference_shares("sex", juris, geography=geo)["status"] == "not_found", (juris, geo)


def test_returned_source_records_are_copies_not_the_cached_ones():
    first = reference_shares("sex", "ch")
    licence = first["licence"]
    first["source"]["licence"]["name"] = "edited by a caller"
    assert reference_shares("sex", "ch")["source"]["licence"]["name"] == licence
    dep = deprivation_index("england_iod2025")
    dep_licence = dep["licence"]["name"]
    dep["licence"]["name"] = "edited by a caller"
    assert deprivation_index("england_iod2025")["licence"]["name"] == dep_licence
    cat = reference_catalogue()
    key = next(iter(cat["sources"]))
    kept = cat["sources"][key]["licence"]["name"]
    cat["sources"][key]["licence"]["name"] = "edited by a caller"
    cat["tables"][0]["geography"]["name"] = "edited by a caller"
    again = reference_catalogue()
    assert again["sources"][key]["licence"]["name"] == kept
    assert again["tables"][0]["geography"]["name"] != "edited by a caller"


def test_ambiguous_ground_or_jurisdiction_is_refused_not_guessed():
    nat = reference_shares("national_origin", "de")
    assert (
        nat["status"] == "could_not_resolve" and "citizenship or country of birth" in nat["reason"]
    )
    two = reference_shares("sex", ["ch", "de"])
    assert two["status"] == "could_not_resolve" and "different populations" in two["reason"]
    assert reference_shares("sex", "atlantis")["status"] == "could_not_resolve"
    assert reference_shares("sex", "ch", geography="Bavaria")["status"] == "not_found"
    assert reference_shares("sex", "ch", source="ons")["status"] == "not_found"
    # Column names resolve whole-token, through the library's synonym table.
    assert reference_shares("applicant_gender", "ch")["ground"] == "sex"
    assert reference_shares("Geschlecht", "ch")["ground"] == "sex"
    assert reference_shares("Staatsangehörigkeit", "ch")["ground"] == "citizenship"


def test_schemes_and_category_restriction_are_stated_and_sum_to_one():
    eth = reference_shares("ethnicity", "uk", scheme="high_level")
    assert set(eth["shares"]) == {
        "Asian, Asian British or Asian Welsh",
        "Black, Black British, Black Welsh, Caribbean or African",
        "Mixed or Multiple ethnic groups",
        "Other ethnic group",
        "White",
    }
    assert "five high-level groups" in eth["changes"]
    fine = reference_shares("ethnicity", "uk")
    assert sum(fine["counts"].values()) == sum(eth["counts"].values())
    adults = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    a = reference_shares("age", "ch", categories=adults)
    assert set(a["shares"]) == set(adults)
    assert math.isclose(sum(a["shares"].values()), 1.0, abs_tol=1e-12)
    assert "rescaled" in a["changes"]
    b = reference_shares("citizenship", "de", scheme="binary")
    assert set(b["shares"]) == {"nationals", "foreign_citizens", "unknown"}
    full = reference_shares("citizenship", "de")
    assert b["counts"]["foreign_citizens"] == sum(
        full["counts"][k]
        for k in ("citizens_of_other_eu27_countries", "citizens_of_non_eu27_countries", "stateless")
    )
    with pytest.raises(ValueError):
        reference_shares("age", "ch", categories=["toddlers"])
    with pytest.raises(ValueError):
        reference_shares("sex", "ch", scheme="binary")


_ENGLAND_CODES = {f"E1200000{i}" for i in range(1, 10)} | {"E92000001"}
_UK_CODES = _ENGLAND_CODES | {"K04000001", "W92000004"}
_NOT_UK = {"EE", "EL", "ES", "EU27_2020", "DE", "CH"}


def test_catalogue_lists_tables_sources_and_what_is_not_covered():
    cat = reference_catalogue(jurisdiction="uk")
    # Named, not a prefix test: the old pin asserted startswith(("K04", "E", "W")),
    # the same test as the defective filter, so it could not see Estonia (EE),
    # Greece (EL), Spain (ES) and EU27_2020 listed as UK tables.
    assert {t["geography"]["code"] for t in cat["tables"]} == _UK_CODES
    assert len(cat["tables"]) == 3 * len(_UK_CODES)  # sex, age, ethnicity each
    assert {i["id"] for i in cat["deprivation_indices"]} == {
        "england_iod2025",
        "wales_wimd2025",
        "scotland_simd2020v2",
    }
    assert {n.get("jurisdiction") for n in cat["not_covered"]} >= {"us", "ch"}
    # Each nation lists its own tables and deprivation index only. Scotland has
    # no packaged census table (reference_shares says no_reference_data), so its
    # catalogue lists none, never England and Wales's.
    per_key = {
        "england": (_ENGLAND_CODES, {"england_iod2025"}),
        "wales": ({"W92000004"}, {"wales_wimd2025"}),
        "england and wales": (_UK_CODES, {"england_iod2025", "wales_wimd2025"}),
        "scotland": (set(), {"scotland_simd2020v2"}),
        "northern ireland": (set(), set()),
    }
    for juris, (codes, indices) in per_key.items():
        sub = reference_catalogue(jurisdiction=juris)
        listed = {t["geography"]["code"] for t in sub["tables"]}
        assert listed == codes, juris
        assert not listed & _NOT_UK, juris
        assert {i["id"] for i in sub["deprivation_indices"]} == indices, juris
    # Control: the EU and Swiss listings still hold their own tables.
    assert {t["geography"]["code"] for t in reference_catalogue(jurisdiction="es")["tables"]} == {
        "ES"
    }
    assert "EU27_2020" in {
        t["geography"]["code"] for t in reference_catalogue(jurisdiction="eu")["tables"]
    }
    assert reference_catalogue(ground="sex")["tables"]
    with pytest.raises(ValueError):
        reference_catalogue(ground="national_origin")


# ── G-43: representation graded against the cited table ─────────────────────


def _swiss_frame(female_share: float, n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "geschlecht": rng.choice(["Mann", "Frau"], n, p=[1 - female_share, female_share]),
            "ethnicity": rng.choice(["a", "b"], n),
            "y": rng.integers(0, 2, n),
        }
    )


def test_bias_detector_grades_representation_against_the_jurisdiction_table():
    ch = reference_shares("sex", "ch")["shares"]
    fair = _quiet(
        BiasDetector(
            _swiss_frame(ch["female"]), ["geschlecht"], label_column="y", jurisdiction="ch"
        ).full_audit
    )
    rep = {r.attribute: r for r in fair.representation_findings}["geschlecht"]
    assert rep.benchmark_source == "reference_data"
    assert rep.severity.value in ("none", "adequate", "low")
    assert rep.benchmark_reference["table_id"] == "fso_px-x-0102010000_101:sex:CH:2025"
    assert "FSO" in rep.benchmark_reference["citation"]
    assert rep.to_dict()["benchmark_reference"]["licence"].startswith("FSO terms of use")
    skewed = _quiet(
        BiasDetector(
            _swiss_frame(0.2), ["geschlecht"], label_column="y", jurisdiction="Switzerland"
        ).full_audit
    )
    rep2 = {r.attribute: r for r in skewed.representation_findings}["geschlecht"]
    assert [g["group"] for g in rep2.underrepresented_groups] == ["female"]
    assert skewed.metadata["run_manifest"]["call"]["jurisdiction"] == "Switzerland"
    assert skewed.metadata["run_manifest"]["benchmark_sources"]["geschlecht"] == "reference_data"


def test_without_a_jurisdiction_nothing_changes_and_a_caller_benchmark_wins():
    df = _swiss_frame(0.2)
    plain = _quiet(detect_representation_bias, df, ["geschlecht"], include_intersectional=False)[0]
    assert plain.benchmark_source is None and plain.benchmark_reference is None
    assert plain.severity.value == "insufficient_data"
    own = _quiet(
        detect_representation_bias,
        df,
        ["geschlecht"],
        benchmarks={"geschlecht": {"mann": 0.8, "frau": 0.2}},
        jurisdiction="ch",
        include_intersectional=False,
    )[0]
    assert own.benchmark_source == "provided" and own.benchmark_reference is None


def test_a_ground_without_reference_data_stays_ungraded_with_the_reason():
    res = _quiet(
        detect_representation_bias,
        _swiss_frame(0.5),
        ["ethnicity"],
        jurisdiction="ch",
        include_intersectional=False,
    )[0]
    assert res.severity.value == "insufficient_data"
    assert res.benchmark_reference["status"] == "no_reference_data"
    assert any("No packaged reference data" in r for r in res.recommendations)


def test_the_grouping_that_covers_the_data_is_chosen_and_stated():
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {"ethnicity": rng.choice(["White", "Asian", "Black", "Mixed", "Other"], 4000)}
    )
    res = _quiet(
        detect_representation_bias,
        df,
        ["ethnicity"],
        jurisdiction="uk",
        include_intersectional=False,
    )[0]
    assert res.benchmark_reference["scheme"] == "high_level"
    assert "covers the most rows" in res.benchmark_reference["scheme_basis"]
    assert res.benchmark_coverage == pytest.approx(1.0)


# ── G-44: the deprivation screen ─────────────────────────────────────────────


def _frame_for(index_id: str, slope: float, n: int, seed: int, worst_low: bool = True):
    idx = deprivation_index(index_id)
    rng = np.random.default_rng(seed)
    codes = rng.choice(sorted(idx["deciles"]), n)
    most = idx["most_deprived_decile"]
    harmonised = np.array(
        [idx["deciles"][c] if most == 1 else 11 - idx["deciles"][c] for c in codes]
    )
    p = 0.3 + slope * harmonised if worst_low else 0.7 - slope * harmonised
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({"area": codes, "approved": y})


def test_planted_gradient_is_shown_with_its_direction_and_the_label():
    df = _frame_for("england_iod2025", 0.04, 4000, 1)
    out = area_deprivation_screen(df, "area", "approved", jurisdiction="england")
    assert out["status"] == "measured" and out["state"] == "gradient_shown"
    assert (
        out["label"] == AREA_DEPRIVATION_LABEL == "area disadvantage, not historical discrimination"
    )
    (eng,) = out["indices"]
    assert eng["direction"] == "lower_in_more_deprived_areas"
    assert eng["trend"]["slope"] > 0
    assert eng["gap"]["value"] < 0 and eng["gap"]["ci"][1] < 0
    assert (
        eng["licence"] == "Open Government Licence v3.0"
        and "Indices of Deprivation 2025" in eng["citation"]
    )
    assert out["direction_basis"] == "assumed: 1 is favourable"
    flat = _frame_for("england_iod2025", 0.0, 4000, 2)
    none = area_deprivation_screen(flat, "area", "approved", jurisdiction="uk")
    assert none["state"] == "no_gradient_shown"
    assert "not evidence" in none["statement"]


def test_planted_gisd_is_read_with_decile_ten_as_most_deprived():
    # GISD publishes decile 10 as the HIGHEST deprivation, the UK indices decile 1.
    # Rates planted lower in GISD decile 10 must read as lower in MORE deprived
    # areas; a screen that took the published decile at face value reports the
    # opposite direction.
    df = _frame_for("germany_gisd_kreis", 0.04, 4000, 4)
    df["area"] = df["area"].astype(int)  # leading zeros lost, as a CSV reader does
    out = area_deprivation_screen(df, "area", "approved", jurisdiction="de", area_level="kreis")
    (de,) = out["indices"]
    assert out["match"]["match_share"] == pytest.approx(1.0)
    assert de["direction"] == "lower_in_more_deprived_areas"
    assert de["deciles"][0]["published_decile"] == 10
    assert "11 minus the published decile" in de["decile_basis"]


def test_uk_nations_are_read_separately_with_a_family_correction():
    eng = _frame_for("england_iod2025", 0.04, 3000, 5)
    wal = _frame_for("wales_wimd2025", 0.0, 1500, 6)
    out = area_deprivation_screen(
        pd.concat([eng, wal], ignore_index=True), "area", "approved", jurisdiction="uk"
    )
    states = {i["index_id"]: i["state"] for i in out["indices"]}
    assert states["england_iod2025"] == "gradient_shown"
    assert out["family_size"] == 2 and out["correction"] == "holm"
    ps = sorted((i["trend"]["pvalue"], i["trend"]["adjusted_pvalue"]) for i in out["indices"])
    assert ps[0][1] == pytest.approx(min(1.0, 2 * ps[0][0]))  # Holm: the smallest p times 2
    assert ps[1][1] == pytest.approx(max(ps[0][1], ps[1][0]))
    assert states["wales_wimd2025"] == "no_gradient_shown"


def test_a_trend_significant_only_before_the_correction_is_not_shown():
    # England's raw trend p is below 0.05 here, but two nations were read, and
    # after Holm it is not: an uncorrected screen would report a gradient.
    eng = _frame_for("england_iod2025", 0.008, 3000, 10)
    wal = _frame_for("wales_wimd2025", 0.008, 3000, 110)
    out = area_deprivation_screen(
        pd.concat([eng, wal], ignore_index=True), "area", "approved", jurisdiction="uk"
    )
    e = [i for i in out["indices"] if i["index_id"] == "england_iod2025"][0]
    assert 0.0 < e["trend"]["pvalue"] < 0.05
    assert e["trend"]["adjusted_pvalue"] == pytest.approx(2 * e["trend"]["pvalue"])
    assert e["state"] == "no_gradient_shown" and out["state"] == "no_gradient_shown"


def test_one_decile_above_the_minimum_is_not_enough_for_a_reading():
    idx = deprivation_index("england_iod2025")["deciles"]
    by_decile = {}
    for code, d in sorted(idx.items()):
        by_decile.setdefault(d, code)
    rows = [(by_decile[1], i % 2) for i in range(40)]
    rows += [(by_decile[d], i % 2) for d in range(2, 6) for i in range(6)]
    df = pd.DataFrame(rows, columns=["area", "approved"])
    out = area_deprivation_screen(
        df, "area", "approved", jurisdiction="england", min_rows_per_decile=30
    )
    (eng,) = out["indices"]
    assert eng["state"] == "could_not_check" and "fewer than two deciles" in eng["reason"]
    assert eng["deciles_below_minimum"] == [2, 3, 4, 5]


def test_could_not_check_cases_are_said_not_skipped():
    df = _frame_for("germany_gisd_kreis", 0.0, 600, 7)
    five = area_deprivation_screen(df, "area", "approved", jurisdiction="de")
    assert five["state"] == "could_not_check" and "area_level" in five["reason"]
    ch = area_deprivation_screen(df, "area", "approved", jurisdiction="ch")
    assert ch["state"] == "could_not_check" and "Swiss-SEP" in ch["reason"]
    assert (
        area_deprivation_screen(df, "area", "approved", jurisdiction="fr")["state"]
        == "could_not_check"
    )
    text = df.assign(approved=np.where(df["approved"] == 1, "yes", "no"))
    refused = area_deprivation_screen(
        text, "area", "approved", jurisdiction="de", area_level="kreis"
    )
    assert refused["state"] == "could_not_check" and "favourable" in refused["reason"]
    declared = area_deprivation_screen(
        text,
        "area",
        "approved",
        jurisdiction="de",
        area_level="kreis",
        favourable_value="yes",
        min_rows_per_decile=10,
    )
    assert declared["status"] == "measured" and declared["direction_basis"] == "declared"
    thin = area_deprivation_screen(
        df.head(40), "area", "approved", jurisdiction="de", area_level="kreis"
    )
    assert thin["state"] == "could_not_check" and "fewer than two deciles" in thin["reason"]
    wrong_units = pd.DataFrame({"area": ["SW1A 1AA"] * 50, "approved": [1, 0] * 25})
    assert (
        area_deprivation_screen(wrong_units, "area", "approved", jurisdiction="uk")["state"]
        == "could_not_check"
    )


def test_a_caller_index_needs_its_source_and_direction():
    df = pd.DataFrame(
        {
            "zone": [f"Z{i % 100}" for i in range(2000)],
            "y": [(i % 100) // 10 % 2 for i in range(2000)],
        }
    )
    mine = {f"Z{i}": i // 10 + 1 for i in range(100)}
    assert area_deprivation_screen(df, "zone", "y", index=mine)["state"] == "could_not_check"
    assert (
        area_deprivation_screen(
            df, "zone", "y", index=mine, index_source={"name": "Own index", "licence": "own"}
        )["state"]
        == "could_not_check"
    )
    ok = area_deprivation_screen(
        df,
        "zone",
        "y",
        index=mine,
        index_source={"name": "Own index", "licence": "own"},
        most_deprived_decile=10,
    )
    assert ok["status"] == "measured" and ok["indices"][0]["licence"] == "own"
    with pytest.raises(ValueError):
        area_deprivation_screen(
            df,
            "zone",
            "y",
            index={"Z1": 11},
            index_source={"name": "x", "licence": "y"},
            most_deprived_decile=1,
        )


# ── G-45: the precedent store ────────────────────────────────────────────────


def test_every_store_entry_is_sourced_and_effect_sizes_carry_their_locator():
    store = pc._store()
    assert store["entries"]
    for e in store["entries"]:
        assert pc.validate_precedent_entry(e) == [], e["id"]
        if e.get("effect_size"):
            assert e["source"]["url"].startswith("https://") and e["source"]["locator"]
    ids = {e["id"] for e in store["entries"]}
    assert {
        "hangartner2021-ch-origin",
        "lippens2021-europe-ethnicity",
        "quillian2019-france",
    } <= ids


def test_planted_an_unsourced_claim_makes_the_store_refuse_to_load(tmp_path):
    src = Path(pc._DIR)
    dst = tmp_path / "precedents"
    shutil.copytree(src, dst)
    assert pc._load(dst)["entries"]
    path = dst / "hiring.ch.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["entries"][0]["source"] = {"citation": ""}
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="unsourced precedent is refused"):
        pc._load(dst)
    entry = dict(json.loads((src / "hiring.ch.json").read_text(encoding="utf-8"))["entries"][0])
    entry["source"] = dict(entry["source"], locator=None)
    assert any("table or page" in p for p in pc.validate_precedent_entry(entry))
    assert pc.validate_precedent_entry({"id": "x"})  # nothing about it is acceptable
    assert pc.validate_precedent_entry("not an entry") == ["the entry is not an object"]


def test_jurisdiction_selects_entries_in_the_library_banner():
    ch = domain_historical_context("hiring", "Switzerland")
    assert ch["precedent_status"] == "entries" and ch["jurisdiction_key"] == "ch"
    assert {e["jurisdiction"] for e in ch["entries"]} <= {"ch", "europe", "international"}
    assert any("Hangartner" in c for c in ch["citations"])
    assert not any("Bertrand" in c or "Griggs" in c for c in ch["citations"])
    assert ch["regulatory"] == []  # EU law does not apply in Switzerland
    assert "Swiss public employment service" in ch["summary"]
    de = domain_historical_context("hiring", "Germany")
    assert any("EU AI Act" in r for r in de["regulatory"])
    assert any(e["id"] == "quillian2019-germany" for e in de["entries"])
    us = domain_historical_context("hiring", "us")
    assert any("Bertrand" in c for c in us["citations"]) and not any(
        "Lippens" in c for c in us["citations"]
    )
    every = domain_historical_context("hiring")
    assert (
        every["jurisdiction_key"] is None
        and "no jurisdiction was declared" in every["jurisdiction_basis"]
    )
    assert {e["jurisdiction"] for e in every["entries"]} >= {"us", "ch", "europe", "eu"}


def test_a_domain_without_entries_for_the_jurisdiction_is_not_reported_as_no_precedent():
    out = domain_historical_context("healthcare", "ch")
    assert out is not None
    assert out["precedent_status"] == "no_entries_for_jurisdiction"
    assert out["citations"] == [] and out["jurisdictions_in_store"]
    assert "not evidence that none exists" in out["summary"]
    assert domain_historical_context("quantum widgets", "ch") is None


def test_pulse_reads_the_same_store_with_the_run_jurisdiction():
    from vfairness.operations.pulse.regulatory import historical_context

    ch = historical_context("hiring platform", "Switzerland")
    assert ch["available"] is True and ch["jurisdiction"] == "ch"
    assert any("Hangartner" in c for c in ch["citations"])
    assert not any("Griggs" in c for c in ch["citations"])
    assert {e["jurisdiction"] for e in ch["entries"]} <= {"ch", "europe", "international"}
    hit = [e for e in ch["entries"] if e["id"] == "lippens2021-europe-age"][0]
    assert hit["effectSize"]["value"] == pytest.approx(0.5367)
    assert "Table 3" in hit["source"]["locator"]
    every = historical_context("hiring")
    assert any("Griggs" in c for c in every["citations"]) and any(
        "Hangartner" in c for c in every["citations"]
    )
    health = historical_context("hospital triage", "ch")
    assert health["available"] is False and health["jurisdictionsCovered"] == ["us"]


def test_attribute_lookup_adds_the_jurisdiction_entries_for_its_ground():
    out = attribute_historical_pattern("nationality", "hiring", "ch")
    assert out["pattern_id"] == "hiring_national_origin"
    assert out["jurisdiction_entries_status"] == "entries"
    assert [e["id"] for e in out["jurisdiction_entries"]] == [
        "hangartner2021-ch-origin",
        "lippens2021-europe-ethnicity",
    ]
    plain = attribute_historical_pattern("nationality", "hiring")
    assert "jurisdiction_entries" not in plain
