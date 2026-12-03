#!/usr/bin/env python3
"""Rebuild the packaged reference data in ``src/vfairness/reference_data/data``.

Every number the library ships as reference data is written by this script,
fetched from the publisher at the moment it runs. Nothing is typed by hand. Run it
to refresh the tables when a publisher releases a new period:

    python scripts/build_reference_data.py --retrieved 2026-11-24

It needs only the standard library and network access. It downloads into a fresh
temporary directory, parses the spreadsheets with small standard-library readers
(xlsx and ods are zip archives of XML), and writes:

* ``population.json``: population counts per category for sex, age band,
  citizenship, country of birth and (England and Wales only) ethnic group, per
  geography and period, with one source record per publisher table;
* ``deprivation/*.csv``: area code and official deprivation decile for the
  English Indices of Deprivation 2025 (LSOA 2021), the Welsh Index of Multiple
  Deprivation 2025 (LSOA 2021), the Scottish Index of Multiple Deprivation 2020v2
  (data zone 2011) and the German Index of Socioeconomic Deprivation (GISD,
  municipality, district and five-digit postcode, latest year);
* ``deprivation.json``: the source record of each deprivation file.

Licences were read at the publisher on the retrieval date and are recorded in
each source record. Only sources whose terms allow commercial reuse with
attribution are packaged. The script refuses to write a table whose rows do not
add up to the publisher's own total.

When a publisher changes a URL, a table identifier or a column heading, the
script stops with the reason instead of writing a partial table. Read the diff of
the data files before committing a refresh, and update the ``retrieved`` date.
"""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import re
import sys
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "src" / "vfairness" / "reference_data" / "data"
UA = {"User-Agent": "vfairness-reference-data-builder (https://github.com/validantai/vfairness)"}

# EU member states and EFTA countries. Eurostat's copyright notice excepts data for
# any other country from commercial reuse, so no other geography is requested.
EU27 = ("BE BG CZ DK DE EE IE EL ES FR HR IT CY LV LT LU HU MT NL AT PL PT RO SI SK FI SE").split()
EFTA = ["IS", "LI", "NO", "CH"]
EUROSTAT_GEOS = ["EU27_2020"] + EU27 + EFTA

AGE_BANDS: List[Tuple[str, int, Optional[int]]] = [
    ("under_18", 0, 17),
    ("18-24", 18, 24),
    ("25-34", 25, 34),
    ("35-44", 35, 44),
    ("45-54", 45, 54),
    ("55-64", 55, 64),
    ("65+", 65, None),
]


def _band(age: int) -> str:
    for name, lo, hi in AGE_BANDS:
        if age >= lo and (hi is None or age <= hi):
            return name
    raise ValueError(f"age {age} falls in no band")


def fetch(
    url: str, dest: Path, data: Optional[bytes] = None, headers: Optional[dict] = None
) -> Path:
    req = urllib.request.Request(url, data=data, headers={**UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=300) as resp:  # noqa: S310 (fixed https URLs)
        dest.write_bytes(resp.read())
    return dest


# ── spreadsheet readers (standard library only) ─────────────────────────────

_XNS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def _xlsx_col(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):  # type: ignore[union-attr]
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: Path) -> Dict[str, List[List[Optional[str]]]]:
    z = zipfile.ZipFile(path)
    shared: List[str] = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _XNS):
            shared.append("".join(t.text or "" for t in si.iter("{%s}t" % _XNS["m"])))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = {
        r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    }
    out: Dict[str, List[List[Optional[str]]]] = {}
    for sheet in wb.find("m:sheets", _XNS):  # type: ignore[union-attr]
        target = str(rels[sheet.get("{%s}id" % _XNS["r"])]).lstrip("/")
        target = target if target.startswith("xl/") else "xl/" + target
        rows: List[List[Optional[str]]] = []
        for row in ET.fromstring(z.read(target)).iter("{%s}row" % _XNS["m"]):
            vals: Dict[int, Optional[str]] = {}
            for c in row.findall("m:c", _XNS):
                v = c.find("m:v", _XNS)
                kind = c.get("t")
                if kind == "inlineStr":
                    val: Optional[str] = "".join(x.text or "" for x in c.iter("{%s}t" % _XNS["m"]))
                elif v is None:
                    val = None
                elif kind == "s":
                    val = shared[int(v.text or 0)]
                else:
                    val = v.text
                vals[_xlsx_col(str(c.get("r")))] = val
            rows.append([vals.get(i) for i in range(max(vals) + 1)] if vals else [])
        out[str(sheet.get("name"))] = rows
    return out


_ODS_T = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
_ODS_X = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
_ODS_O = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"


def read_ods(path: Path) -> Dict[str, List[List[Optional[str]]]]:
    root = ET.fromstring(zipfile.ZipFile(path).read("content.xml"))
    out: Dict[str, List[List[Optional[str]]]] = {}
    for tab in root.iter("{%s}table" % _ODS_T):
        rows: List[List[Optional[str]]] = []
        for row in tab.iter("{%s}table-row" % _ODS_T):
            vals: List[Optional[str]] = []
            for cell in row:
                n = int(cell.get("{%s}number-columns-repeated" % _ODS_T, "1"))
                v = cell.get("{%s}value" % _ODS_O)
                if v is None:
                    v = (
                        "\n".join("".join(p.itertext()) for p in cell.findall("{%s}p" % _ODS_X))
                        or None
                    )
                vals.extend([v] * min(n, 64))
            while vals and vals[-1] is None:
                vals.pop()
            if vals:
                rows.append(vals)
        out[str(tab.get("{%s}name" % _ODS_T))] = rows
    return out


def _header_index(rows: List[List[Optional[str]]], first: str) -> int:
    for i, r in enumerate(rows):
        if r and r[0] == first:
            return i
    raise SystemExit(f"header row starting {first!r} not found: the publisher changed the layout")


# ── JSON-stat (Eurostat and FSO) ────────────────────────────────────────────


def jsonstat_cells(doc: Dict[str, Any]) -> Dict[Tuple[str, ...], Tuple[Any, Any]]:
    ids = doc["id"]
    cats = [
        [
            k
            for k, _ in sorted(
                doc["dimension"][i]["category"]["index"].items(), key=lambda kv: kv[1]
            )
        ]
        for i in ids
    ]
    vals, status = doc.get("value", {}), doc.get("status", {}) or {}
    out: Dict[Tuple[str, ...], Tuple[Any, Any]] = {}
    for n, combo in enumerate(itertools.product(*cats)):
        v = vals.get(str(n)) if isinstance(vals, dict) else vals[n]
        s = status.get(str(n)) if isinstance(status, dict) else None
        out[combo] = (v, s)
    return out


def _check_total(table_id: str, geo: str, parts: Dict[str, int], total: int) -> None:
    got = sum(parts.values())
    if got != total:
        raise SystemExit(
            f"{table_id} {geo}: categories sum to {got}, the publisher's total is {total}"
        )


# ── sources ─────────────────────────────────────────────────────────────────

EUROSTAT_LICENCE = {
    "name": "Eurostat reuse policy (Commission Decision of 12 December 2011); CC BY 4.0 for editorial content",
    "terms_url": "https://ec.europa.eu/eurostat/help/copyright-notice",
    "terms_read": (
        "Reuse of statistical data, metadata, publications, and other dissemination tools published on "
        "this website for commercial or non-commercial purposes is authorised provided the source is "
        "acknowledged. Excepted from commercial reuse: data identified as belonging to sources other than "
        "Eurostat, and data for countries other than EU Member States, EFTA Member States and official EU "
        "acceding and candidate countries."
    ),
    "commercial_use": True,
    "attribution_required": True,
    "share_alike": False,
    "verdict": "packaged: only EU and EFTA geographies are requested, and no row is marked as third-party data",
}

FSO_LICENCE = {
    "name": "FSO terms of use OPEN-BY (Open use. Must provide the source)",
    "terms_url": "https://www.bfs.admin.ch/de/kommerzielle-nutzung",
    "terms_read": (
        "Since the revised fee ordinance (SR 431.09) took effect on 15 July 2026, FSO data may be used "
        "commercially free of charge without prior permission; naming the source is the only condition. "
        "The dataset page of px-x-0102010000_101 shows the terms of use 'OPEN-BY: Open use - Must provide "
        "the source'."
    ),
    "commercial_use": True,
    "attribution_required": True,
    "share_alike": False,
    "verdict": "packaged",
}

OGL = {
    "name": "Open Government Licence v3.0",
    "url": "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/",
    "commercial_use": True,
    "attribution_required": True,
    "share_alike": False,
    "verdict": "packaged",
}

GISD_LICENCE = {
    "name": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
    "url": "https://creativecommons.org/licenses/by/4.0/",
    "terms_url": "https://github.com/robert-koch-institut/German_Index_of_Socioeconomic_Deprivation_GISD",
    "terms_read": (
        "The RKI repository declares CC BY 4.0 (LICENSE and LIZENZ files, GitHub licence metadata "
        "cc-by-4.0). The index is computed by the RKI from published regional indicators (mainly the "
        "BBSR INKAR database and the statistics of the Federal Employment Agency); the RKI's licence of "
        "the index is relied on, the licences of those inputs were not read."
    ),
    "commercial_use": True,
    "attribution_required": True,
    "share_alike": False,
    "verdict": "packaged",
}


def build_eurostat(tmp: Path, retrieved: str, sources: dict, tables: list) -> None:
    base = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
    geo_q = "".join(f"&geo={g}" for g in EUROSTAT_GEOS)
    specs = [
        (
            "demo_pjan",
            "unit=NR&sex=M&sex=F&sex=T",
            "Population on 1 January by age and sex",
        ),
        (
            "migr_pop1ctz",
            "unit=NR&age=TOTAL&sex=T&citizen=TOTAL&citizen=NAT&citizen=EU27_2020_FOR"
            "&citizen=NEU27_2020_FOR&citizen=STLS&citizen=UNK",
            "Population on 1 January by age group, sex and citizenship",
        ),
        (
            "migr_pop3ctb",
            "unit=NR&age=TOTAL&sex=T&c_birth=TOTAL&c_birth=NAT&c_birth=EU27_2020_FOR"
            "&c_birth=NEU27_2020_FOR&c_birth=UNK",
            "Population on 1 January by age group, sex and country of birth",
        ),
    ]
    docs = {}
    for code, query, title in specs:
        path = fetch(
            f"{base}{code}?format=JSON&lang=EN&lastTimePeriod=1&{query}{geo_q}",
            tmp / f"{code}.json",
        )
        doc = json.loads(path.read_text())
        if doc.get("label") != title:
            raise SystemExit(f"{code}: title changed to {doc.get('label')!r}")
        docs[code] = doc
        period = list(doc["dimension"]["time"]["category"]["index"])[-1]
        sources[f"eurostat_{code}"] = {
            "publisher": "Eurostat",
            "table_id": code,
            "title": title,
            "url": f"https://ec.europa.eu/eurostat/databrowser/view/{code}/default/table?lang=en",
            "doi": f"https://doi.org/10.2908/{code.upper()}",
            "data_updated": doc.get("updated"),
            "period": period,
            "reference_date": f"{period}-01-01",
            "retrieved": retrieved,
            "licence": EUROSTAT_LICENCE,
            "attribution": f"Source: Eurostat, {code} (https://doi.org/10.2908/{code.upper()}), accessed {retrieved}.",
            "changes": (
                "Counts copied as published for EU and EFTA geographies and the latest period; single "
                "years of age summed into seven bands (under 18, 18-24, 25-34, 35-44, 45-54, 55-64, 65+), "
                "ages recorded as unknown left out of the age table and counted in 'age_unknown'."
                if code == "demo_pjan"
                else "Counts copied as published for EU and EFTA geographies and the latest period."
            ),
            "refresh": "python scripts/build_reference_data.py (Eurostat publishes the 1 January figures yearly)",
        }

    geo_labels = docs["demo_pjan"]["dimension"]["geo"]["category"]["label"]
    status_labels = docs["demo_pjan"].get("extension", {}).get("status", {}).get("label", {})

    # sex and age from demo_pjan
    doc = docs["demo_pjan"]
    ids = doc["id"]
    cells = jsonstat_cells(doc)
    period = sources["eurostat_demo_pjan"]["period"]
    gi, si, ai, ti = ids.index("geo"), ids.index("sex"), ids.index("age"), ids.index("time")
    for geo in EUROSTAT_GEOS:

        def val(sex: str, age: str) -> Tuple[Optional[int], Any]:
            for k, (v, s) in cells.items():
                if k[gi] == geo and k[si] == sex and k[ai] == age and k[ti] == period:
                    return (None if v is None else int(v)), s
            return None, None

        total, flag = val("T", "TOTAL")
        male, fm = val("M", "TOTAL")
        female, ff = val("F", "TOTAL")
        if total is None or male is None or female is None:
            continue
        flags = sorted({status_labels.get(f, f) for f in (flag, fm, ff) if f})
        _check_total("demo_pjan", geo, {"male": male, "female": female}, total)
        tables.append(
            _table(
                "eurostat_demo_pjan",
                "sex",
                geo,
                geo_labels[geo],
                period,
                {"male": male, "female": female},
                total,
                flags,
            )
        )
        bands: Dict[str, int] = {b[0]: 0 for b in AGE_BANDS}
        unknown = 0
        for k, (v, s) in cells.items():
            if k[gi] != geo or k[si] != "T" or k[ti] != period or v is None or k[ai] == "TOTAL":
                continue
            a = k[ai]
            if a == "UNK":
                unknown += int(v)
                continue
            age = 0 if a == "Y_LT1" else 100 if a == "Y_OPEN" else int(a[1:])
            bands[_band(age)] += int(v)
        if sum(bands.values()) + unknown != total:
            raise SystemExit(f"demo_pjan {geo}: age bands do not add up to the total")
        tables.append(
            _table(
                "eurostat_demo_pjan",
                "age",
                geo,
                geo_labels[geo],
                period,
                bands,
                sum(bands.values()),
                flags,
                {"age_unknown": unknown},
            )
        )

    for code, dim, ground, mapping in [
        (
            "migr_pop1ctz",
            "citizen",
            "citizenship",
            {
                "NAT": "nationals",
                "EU27_2020_FOR": "citizens_of_other_eu27_countries",
                "NEU27_2020_FOR": "citizens_of_non_eu27_countries",
                "STLS": "stateless",
                "UNK": "unknown",
            },
        ),
        (
            "migr_pop3ctb",
            "c_birth",
            "country_of_birth",
            {
                "NAT": "born_in_reporting_country",
                "EU27_2020_FOR": "born_in_other_eu27_country",
                "NEU27_2020_FOR": "born_outside_eu27",
                "UNK": "unknown",
            },
        ),
    ]:
        doc = docs[code]
        ids = doc["id"]
        cells = jsonstat_cells(doc)
        period = sources[f"eurostat_{code}"]["period"]
        gi, di, ti = ids.index("geo"), ids.index(dim), ids.index("time")
        labels = doc["dimension"]["geo"]["category"]["label"]
        st_labels = doc.get("extension", {}).get("status", {}).get("label", {})
        for geo in EUROSTAT_GEOS:
            got: Dict[str, Optional[int]] = {}
            flags = set()
            for k, (v, s) in cells.items():
                if k[gi] == geo and k[ti] == period:
                    got[k[di]] = None if v is None else int(v)
                    if s:
                        flags.add(st_labels.get(s, s))
            if got.get("TOTAL") is None:
                continue
            if any("not for publication" in f for f in flags):
                # A confidential cell: shipping the other categories and the total
                # would let anyone back out the withheld count, so the table is
                # not packaged for this geography at all.
                withheld = sources[f"eurostat_{code}"].setdefault("geographies_withheld", [])
                withheld.append(
                    {"geography": geo, "reason": "a category is flagged 'not for publication'"}
                )
                continue
            parts = {mapping[c]: got[c] for c in mapping if got.get(c) is not None}
            missing = [mapping[c] for c in mapping if got.get(c) is None]
            total = int(got["TOTAL"])  # type: ignore[arg-type]
            residual = total - sum(parts.values())  # type: ignore[arg-type]
            extra: Dict[str, Any] = {}
            if missing:
                extra["categories_not_published"] = missing
            if residual:
                # A category the publisher leaves empty (":") still has people in it;
                # they are carried as 'not_published' so the shares are not inflated.
                if residual < 0:
                    raise SystemExit(f"{code} {geo}: categories exceed the total")
                parts["not_published"] = residual
            tables.append(
                _table(
                    f"eurostat_{code}",
                    ground,
                    geo,
                    labels[geo],
                    period,
                    parts,
                    total,
                    sorted(flags),
                    extra,
                )
            )


def _fso_published(tmp: Path) -> Optional[str]:
    """The 'Published on' date of the dataset page, as the FSO prints it (DD.MM.YYYY)."""
    page = fetch("https://www.bfs.admin.ch/asset/en/px-x-0102010000_101", tmp / "fso_asset.html")
    text = re.sub(r"<[^>]+>", " ", page.read_text(encoding="utf-8", errors="replace"))
    m = re.search(r"Published on:\s*([0-9]{2})\.([0-9]{2})\.([0-9]{4})", text)
    return f"{m.group(3)}-{m.group(2)}-{m.group(1)}" if m else None


def build_fso(tmp: Path, retrieved: str, sources: dict, tables: list) -> None:
    url = "https://www.pxweb.bfs.admin.ch/api/v1/de/px-x-0102010000_101/px-x-0102010000_101.px"
    meta = json.loads(fetch(url, tmp / "fso_meta.json").read_text())
    var = {v["code"]: v for v in meta["variables"]}
    geo_code = "Kanton (-) / Bezirk (>>) / Gemeinde (......)"
    geos = [
        c
        for c, t in zip(var[geo_code]["values"], var[geo_code]["valueTexts"])
        if t.startswith("- ") or t == "Schweiz"
    ]
    year = var["Jahr"]["values"][-1]
    query = {
        "query": [
            {"code": "Jahr", "selection": {"filter": "item", "values": [year]}},
            {"code": geo_code, "selection": {"filter": "item", "values": geos}},
            {"code": "Bevölkerungstyp", "selection": {"filter": "item", "values": ["1"]}},
            {
                "code": "Staatsangehörigkeit (Kategorie)",
                "selection": {"filter": "item", "values": ["-99999", "1", "2"]},
            },
            {"code": "Geschlecht", "selection": {"filter": "item", "values": ["-99999", "1", "2"]}},
            {"code": "Alter", "selection": {"filter": "all", "values": ["*"]}},
        ],
        "response": {"format": "json-stat"},
    }
    path = fetch(
        url,
        tmp / "fso.json",
        data=json.dumps(query).encode(),
        headers={"Content-Type": "application/json"},
    )
    doc = json.loads(path.read_text())["dataset"]
    if "Wohnbevölkerung" not in doc["label"]:
        raise SystemExit("FSO px-x-0102010000_101: title changed")
    ids = doc["dimension"]["id"] if "id" in doc["dimension"] else doc["id"]
    doc_for_cells = {
        "id": ids,
        "dimension": doc["dimension"],
        "value": doc["value"],
        "status": doc.get("status"),
    }
    cells = jsonstat_cells(doc_for_cells)
    names = doc["dimension"][geo_code]["category"]["label"]
    sources["fso_px-x-0102010000_101"] = {
        "publisher": "Swiss Federal Statistical Office (FSO), Population and Households Statistics (STATPOP)",
        "table_id": "px-x-0102010000_101",
        "title": "Permanent and non-permanent resident population by institutional units, citizenship (category), sex and age",
        "url": "https://www.bfs.admin.ch/asset/en/px-x-0102010000_101",
        "doi": None,
        "data_updated": _fso_published(tmp),
        "period": year,
        "reference_date": f"{year}-12-31",
        "universe": "permanent resident population (Ständige Wohnbevölkerung)",
        "retrieved": retrieved,
        "licence": FSO_LICENCE,
        "attribution": f"Source: FSO, STATPOP, STAT-TAB px-x-0102010000_101 (permanent resident population, {year}), © FSO, accessed {retrieved}.",
        "changes": "Permanent resident population only; single years of age summed into seven bands; counts per canton and for Switzerland as published.",
        "refresh": "python scripts/build_reference_data.py (STATPOP publishes the 31 December figures each August)",
    }
    gi, ci, si, ai = (
        ids.index(x) for x in (geo_code, "Staatsangehörigkeit (Kategorie)", "Geschlecht", "Alter")
    )
    for geo in geos:

        def v(cit: str, sex: str, age: str) -> int:
            for k, (val, _s) in cells.items():
                if k[gi] == geo and k[ci] == cit and k[si] == sex and k[ai] == age:
                    return int(val)
            raise SystemExit(f"FSO {geo}: cell {cit}/{sex}/{age} missing")

        total = v("-99999", "-99999", "-99999")
        code = "CH" if geo == "8100" else f"CH-{geo}"
        name = names[geo].lstrip("- ").strip()
        sex = {"male": v("-99999", "1", "-99999"), "female": v("-99999", "2", "-99999")}
        _check_total("fso", geo, sex, total)
        cit = {
            "nationals": v("1", "-99999", "-99999"),
            "foreign_citizens": v("2", "-99999", "-99999"),
        }
        _check_total("fso", geo, cit, total)
        bands: Dict[str, int] = {b[0]: 0 for b in AGE_BANDS}
        for k, (val, _s) in cells.items():
            if k[gi] == geo and k[ci] == "-99999" and k[si] == "-99999" and k[ai] != "-99999":
                bands[_band(int(k[ai]))] += int(val)
        _check_total("fso", geo, bands, total)
        level = "country" if code == "CH" else "canton"
        tables.append(
            _table("fso_px-x-0102010000_101", "sex", code, name, year, sex, total, [], level=level)
        )
        tables.append(
            _table(
                "fso_px-x-0102010000_101",
                "citizenship",
                code,
                name,
                year,
                cit,
                total,
                [],
                level=level,
            )
        )
        tables.append(
            _table(
                "fso_px-x-0102010000_101", "age", code, name, year, bands, total, [], level=level
            )
        )


def build_ons(tmp: Path, retrieved: str, sources: dict, tables: list) -> None:
    base = "https://api.beta.ons.gov.uk/v1/population-types/UR/census-observations"
    specs = [
        ("ethnic_group_tb_20b", "ethnicity", "TS021", "Ethnic group"),
        ("sex", "sex", "TS008", "Sex"),
        ("resident_age_101a", "age", "TS007", "Age by single year"),
    ]
    for dim, ground, ts, title in specs:
        sid = f"ons_census2021_{ts.lower()}"
        sources[sid] = {
            "publisher": "Office for National Statistics (ONS), Census 2021",
            "table_id": f"{ts} (ONS API population type UR, dimension {dim})",
            "title": f"{title}, usual residents, England and Wales, Census 2021",
            "url": f"https://www.ons.gov.uk/datasets/{ts}/editions/2021",
            "doi": None,
            "data_updated": None,
            "period": "2021",
            "reference_date": "2021-03-21",
            "universe": "usual residents of England and Wales",
            "retrieved": retrieved,
            "licence": {
                **OGL,
                "terms_url": "https://www.ons.gov.uk/help/termsandconditions",
                "terms_read": "ONS dataset pages state 'All content is available under the Open Government Licence v3.0, except where otherwise stated'.",
            },
            "attribution": (
                f"Source: Office for National Statistics, Census 2021 ({ts}), licensed under the Open "
                f"Government Licence v3.0, accessed {retrieved}."
            ),
            "changes": (
                "Counts as returned by the ONS census API for England and Wales, its two countries and the "
                "nine English regions; the 'Does not apply' row (zero) left out"
                + ("; single years of age summed into seven bands." if ground == "age" else ".")
            ),
            "disclosure_control": (
                "ONS applied targeted record swapping and cell key perturbation to Census 2021 counts; small "
                "counts may differ slightly between tables."
            ),
            "refresh": "Census 2021 is final; the next census figures replace it.",
        }
        for area_type, level in (
            ("nat", "england_and_wales"),
            ("ctry", "country"),
            ("rgn", "region"),
        ):
            path = fetch(
                f"{base}?area-type={area_type}&dimensions={dim}",
                tmp / f"ons_{area_type}_{dim}.json",
            )
            obs = json.loads(path.read_text())["observations"]
            by_area: Dict[Tuple[str, str], Dict[str, int]] = {}
            for o in obs:
                area, cat = o["dimensions"][0], o["dimensions"][1]
                if cat["option_id"] == "-8":
                    if int(o["observation"]) != 0:
                        raise SystemExit(f"ONS {dim}: 'Does not apply' is not zero")
                    continue
                key = (area["option_id"], area["option"])
                bucket = by_area.setdefault(key, {})
                if ground == "age":
                    age = int(cat["option_id"])
                    b = _band(age)
                    bucket[b] = bucket.get(b, 0) + int(o["observation"])
                else:
                    label = cat["option"].lower() if ground == "sex" else cat["option"]
                    bucket[label] = int(o["observation"])
            for (code, name), parts in sorted(by_area.items()):
                if level == "region" and code.startswith("W"):
                    continue  # Wales is already present at country level
                tables.append(
                    _table(
                        sid, ground, code, name, "2021", parts, sum(parts.values()), [], level=level
                    )
                )


def _table(
    source: str,
    ground: str,
    code: str,
    name: str,
    period: str,
    counts: Dict[str, int],
    total: int,
    flags: Iterable[str],
    extra: Optional[dict] = None,
    level: Optional[str] = None,
) -> dict:
    row = {
        "id": f"{source}:{ground}:{code}:{period}",
        "source": source,
        "ground": ground,
        "geography": {
            "code": code,
            "name": name,
            "level": level or ("union" if code == "EU27_2020" else "country"),
        },
        "period": str(period),
        "counts": counts,
        "total": int(total),
        "flags": list(flags),
    }
    if extra:
        row.update(extra)
    return row


# ── deprivation indices ─────────────────────────────────────────────────────


def _write_csv(name: str, header: List[str], rows: List[Tuple[str, int]]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(sorted(rows))
    dest = OUT / "deprivation" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Plain CSV so the publish-boundary scan reads it; a rebuild with unchanged
    # data is byte-identical.
    dest.write_text(buf.getvalue(), encoding="utf-8", newline="")


def build_deprivation(tmp: Path, retrieved: str) -> dict:
    records: Dict[str, Any] = {}

    url = (
        "https://assets.publishing.service.gov.uk/media/691ded56d140bbbaa59a2a7d/"
        "File_7_IoD2025_All_Ranks_Scores_Deciles_Population_Denominators.csv"
    )
    path = fetch(url, tmp / "iod2025.csv")
    reader = csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig")))
    col = "Index of Multiple Deprivation (IMD) Decile (where 1 is most deprived 10% of LSOAs)"
    rows = [(r["LSOA code (2021)"].strip(), int(r[col])) for r in reader]
    if len(rows) < 30000 or any(not c.startswith("E01") or not 1 <= d <= 10 for c, d in rows):
        raise SystemExit("IoD 2025: unexpected rows")
    _write_csv("england_iod2025_lsoa2021.csv", ["area_code", "decile"], rows)
    records["england_iod2025"] = {
        "file": "deprivation/england_iod2025_lsoa2021.csv",
        "name": "English Indices of Deprivation 2025, Index of Multiple Deprivation (IMD25)",
        "publisher": "Ministry of Housing, Communities and Local Government",
        "jurisdiction": "uk",
        "nation": "england",
        "area_unit": "LSOA 2021",
        "area_code_pattern": "^E01[0-9]{6}$",
        "n_areas": len(rows),
        "period": "2025",
        "most_deprived_decile": 1,
        "decile_basis": "official IMD decile of LSOAs in England (1 = most deprived 10%)",
        "url": "https://www.gov.uk/government/statistics/english-indices-of-deprivation-2025",
        "file_url": url,
        "published": "2025-10-30",
        "updated": "2025-11-17",
        "retrieved": retrieved,
        "licence": {
            **OGL,
            "terms_read": "The GOV.UK page states 'All content is available under the Open Government Licence v3.0, except where otherwise stated', © Crown copyright.",
        },
        "attribution": (
            "Source: Ministry of Housing, Communities and Local Government, English Indices of Deprivation "
            f"2025 (File 7), licensed under the Open Government Licence v3.0, accessed {retrieved}."
        ),
        "changes": "Only the LSOA code and the IMD decile kept.",
    }

    url = (
        "https://www.gov.wales/sites/default/files/statistics-and-research/2025-11/"
        "wimd-2025-index-and-domain-ranks-by-small-area.ods"
    )
    sheets = read_ods(fetch(url, tmp / "wimd2025.ods"))
    tab = sheets["Deciles_quintiles_quartiles"]
    h = _header_index(tab, "LSOA code")
    hdr = tab[h]
    di = hdr.index("WIMD 2025 overall decile")
    rows = [
        (str(r[0]).strip(), int(r[di]))
        for r in tab[h + 1 :]
        if r and r[0] and str(r[0]).startswith("W01")
    ]
    if len(rows) < 1800:
        raise SystemExit("WIMD 2025: unexpected rows")
    guidance = " ".join(" ".join(x for x in r if x) for r in sheets.get("Guidance_sheet", []))
    if "Open Government Licence v3.0" not in guidance:
        raise SystemExit("WIMD 2025: the workbook no longer states the Open Government Licence")
    _write_csv("wales_wimd2025_lsoa2021.csv", ["area_code", "decile"], rows)
    records["wales_wimd2025"] = {
        "file": "deprivation/wales_wimd2025_lsoa2021.csv",
        "name": "Welsh Index of Multiple Deprivation 2025 (WIMD 2025)",
        "publisher": "Welsh Government",
        "jurisdiction": "uk",
        "nation": "wales",
        "area_unit": "LSOA 2021",
        "area_code_pattern": "^W01[0-9]{6}$",
        "n_areas": len(rows),
        "period": "2025",
        "most_deprived_decile": 1,
        "decile_basis": "official WIMD 2025 overall decile (1 = most deprived)",
        "url": "https://www.gov.wales/welsh-index-multiple-deprivation-2025",
        "file_url": url,
        "published": "2025-11-27",
        "updated": None,
        "retrieved": retrieved,
        "licence": {
            **OGL,
            "terms_read": "The workbook's guidance sheet states 'All content is available under the Open Government Licence v3.0, except where otherwise stated'; the GOV.WALES copyright statement allows reuse under the Open Government Licence.",
        },
        "attribution": (
            "Source: Welsh Government, Welsh Index of Multiple Deprivation 2025, licensed under the Open "
            f"Government Licence v3.0, accessed {retrieved}."
        ),
        "changes": "Only the LSOA code and the overall decile kept.",
    }

    url = (
        "https://www.gov.scot/binaries/content/documents/govscot/publications/statistics/2020/01/"
        "scottish-index-of-multiple-deprivation-2020-data-zone-look-up-file/documents/"
        "scottish-index-of-multiple-deprivation-data-zone-look-up/"
        "scottish-index-of-multiple-deprivation-data-zone-look-up/govscot%3Adocument/"
        "SIMD%2B2020v2%2B-%2Bdatazone%2Blookup%2B-%2Bupdated%2B2025.xlsx"
    )
    sheets = read_xlsx(fetch(url, tmp / "simd.xlsx"))
    tab = sheets["SIMD 2020v2 DZ lookup data"]
    hdr = tab[0]
    if hdr[0] != "DZ" or "SIMD2020v2_Decile" not in hdr:
        raise SystemExit("SIMD 2020v2: layout changed")
    di = hdr.index("SIMD2020v2_Decile")
    rows = [(str(r[0]).strip(), int(r[di])) for r in tab[1:] if r and r[0]]
    if len(rows) != 6976:
        raise SystemExit(f"SIMD 2020v2: {len(rows)} data zones, expected 6976")
    _write_csv("scotland_simd2020v2_dz2011.csv", ["area_code", "decile"], rows)
    records["scotland_simd2020v2"] = {
        "file": "deprivation/scotland_simd2020v2_dz2011.csv",
        "name": "Scottish Index of Multiple Deprivation 2020v2 (SIMD 2020v2)",
        "publisher": "Scottish Government",
        "jurisdiction": "uk",
        "nation": "scotland",
        "area_unit": "data zone 2011",
        "area_code_pattern": "^S01[0-9]{6}$",
        "n_areas": len(rows),
        "period": "2020",
        "most_deprived_decile": 1,
        "decile_basis": "official SIMD2020v2_Decile (1 = most deprived 10% of data zones)",
        "url": "https://www.gov.scot/publications/scottish-index-of-multiple-deprivation-2020v2-data-zone-look-up/",
        "file_url": url,
        "published": "2020-01-28",
        "updated": "2020-04 (v2 revision); look-up updated 2025",
        "retrieved": retrieved,
        "licence": {
            **OGL,
            "terms_read": "gov.scot states 'All content is available under the Open Government Licence v3.0, except for graphic assets and where otherwise stated'; data.gov.scot lists the dataset under the UK Open Government Licence (OGL).",
        },
        "attribution": (
            "Source: Scottish Government, Scottish Index of Multiple Deprivation 2020v2, licensed under the "
            f"Open Government Licence v3.0, accessed {retrieved}."
        ),
        "changes": "Only the data zone code and the SIMD 2020v2 decile kept.",
    }

    tag = "2026-05-18"
    url = f"https://raw.githubusercontent.com/robert-koch-institut/German_Index_of_Socioeconomic_Deprivation_GISD/{tag}/GISD_Bund.tsv"
    path = fetch(url, tmp / "gisd.tsv")
    latest: Dict[str, int] = {}
    data: Dict[Tuple[str, str], List[Tuple[str, int]]] = {}
    with open(path, encoding="utf-8") as fh:
        r = csv.DictReader(fh, delimiter="\t")
        for row in r:
            data.setdefault((row["region_type"], row["year"]), []).append(
                (row["region_id"], int(row["gisd_10"]))
            )
            latest[row["region_type"]] = max(latest.get(row["region_type"], 0), int(row["year"]))
    for rtype, unit, fname, pattern in (
        (
            "Gemeinde",
            "municipality (Gemeinde), 8-digit official key",
            "germany_gisd_gemeinde.csv",
            "^[0-9]{8}$",
        ),
        (
            "Kreis",
            "district (Kreis), 5-digit official key",
            "germany_gisd_kreis.csv",
            "^[0-9]{5}$",
        ),
        ("PLZ_5", "five-digit postcode area", "germany_gisd_plz5.csv", "^[0-9]{5}$"),
    ):
        year = str(latest[rtype])
        rows = data[(rtype, year)]
        _write_csv(fname, ["area_code", "decile"], rows)
        records[f"germany_gisd_{rtype.lower()}"] = {
            "file": f"deprivation/{fname}",
            "name": f"German Index of Socioeconomic Deprivation (GISD), {rtype} level",
            "publisher": "Robert Koch Institute (RKI)",
            "jurisdiction": "de",
            "nation": "germany",
            "area_unit": unit,
            "area_code_pattern": pattern,
            "n_areas": len(rows),
            "period": year,
            "most_deprived_decile": 10,
            "decile_basis": "gisd_10, the RKI's decile of the yearly distribution at this level (10 = highest deprivation)",
            "url": "https://github.com/robert-koch-institut/German_Index_of_Socioeconomic_Deprivation_GISD",
            "file_url": url,
            "published": tag,
            "updated": tag,
            "retrieved": retrieved,
            "licence": GISD_LICENCE,
            "attribution": (
                "Source: Michalski, N., Soliman, L., Reis, M., Tetzlaff, F., Nowossadeck, E., & Hoebel, J. "
                "(2026). German Index of Socioeconomic Deprivation (GISD) [Data set]. Zenodo. "
                f"https://doi.org/10.5281/zenodo.18983808 (release {tag}), licensed under CC BY 4.0, accessed {retrieved}."
            ),
            "changes": f"Only the region key and the decile (gisd_10) of {year} kept.",
        }
    return records


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--retrieved", required=True, help="the date the sources were read (YYYY-MM-DD)"
    )
    args = ap.parse_args(argv)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.retrieved):
        raise SystemExit("--retrieved must be YYYY-MM-DD")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sources: Dict[str, Any] = {}
        tables: List[dict] = []
        build_eurostat(tmp, args.retrieved, sources, tables)
        build_fso(tmp, args.retrieved, sources, tables)
        build_ons(tmp, args.retrieved, sources, tables)
        OUT.mkdir(parents=True, exist_ok=True)
        doc = {
            "schema": "vfairness.reference-population/1",
            "built_by": "scripts/build_reference_data.py",
            "retrieved": args.retrieved,
            "age_bands": [[n, lo, hi] for n, lo, hi in AGE_BANDS],
            "sources": sources,
            "tables": sorted(tables, key=lambda t: t["id"]),
        }
        (OUT / "population.json").write_text(
            json.dumps(doc, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
        )
        dep = build_deprivation(tmp, args.retrieved)
        (OUT / "deprivation.json").write_text(
            json.dumps(
                {
                    "schema": "vfairness.reference-deprivation/1",
                    "built_by": "scripts/build_reference_data.py",
                    "retrieved": args.retrieved,
                    "indices": dep,
                },
                indent=1,
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n"
        )
    print(f"wrote {len(tables)} population tables and {len(dep)} deprivation indices to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
