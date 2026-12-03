"""Labelled set for numbers held as text (G2-R3 fix). FROZEN before the fix.

Each case: (name, source, truth, builder). builder(rng) -> (race, values, column, nominal).
truth "numbers": the column holds quantities; the right reading is numeric, an
honest refusal (not_testable / columns_not_used with a reason) is an over-refusal,
a categorical reading is an error (a silent fabrication when it reads clean).
truth "codes": the column holds codes; the right reading is categorical, a numeric
reading is an error, a refusal an over-refusal.
"""

import decimal

import numpy as np
import pandas as pd

N = 500


def _signal(rng, effect=0.9, n=N):
    race = rng.choice(["a", "b"], n)
    v = effect * (race == "b") + rng.normal(0, 0.6, n)
    return race, v


def _num(fmt, scale=9000.0, loc=52000.0, effect=0.9, n=N, col="income", nominal=False):
    def build(rng):
        race, v = _signal(rng, effect, n)
        x = loc + scale * v
        return race, [fmt(i, float(t)) for i, t in enumerate(x)], col, nominal

    return build


def _wage(fmt, effect=0.9):
    return _num(fmt, scale=1.0, loc=20.0, effect=effect)


def _codes(groups_b, groups_a, col="income", fmt=str, n=1000):
    def build(rng):
        race = rng.choice(["a", "b"], n)
        vals = [fmt(rng.choice(groups_b) if r == "b" else rng.choice(groups_a)) for r in race]
        return race, vals, col, False

    return build


def _de(x, dp=2):
    s = f"{x:,.{dp}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def _indian(x):
    neg = x < 0
    whole, frac = f"{abs(x):.2f}".split(".")
    head, tail = whole[:-3], whole[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    out = ",".join(groups + [tail]) if groups else tail
    return ("-" if neg else "") + out + "." + frac


def _lognormal_ints(col="amount"):
    def build(rng):
        race = rng.choice(["a", "b"], N)
        x = np.exp(10.5 + 0.9 * (race == "b") + rng.normal(0, 1.2, N))
        return race, [f"{t:.0f}" for t in x], col, False

    return build


def _bimodal_rent(col="rent"):
    def build(rng):
        race = rng.choice(["a", "b"], N)
        part = rng.random(N) < 0.4
        base = np.where(part, 900, 2600) + 300 * (race == "b") + rng.normal(0, 120, N)
        return race, [f"{t:.0f}" for t in base], col, False

    return build


def _year(col="birth_year"):
    def build(rng):
        race = rng.choice(["a", "b"], N)
        y = np.round(1975 + 6 * (race == "b") + rng.normal(0, 9, N))
        return race, [f"{t:.0f}" for t in y], col, False

    return build


def _mixed_conventions(rng):
    race, v = _signal(rng)
    x = 52000 + 9000 * v
    vals = [f"{t:,.2f}" if i % 2 else _de(t) for i, t in enumerate(x)]
    return race, vals, "income", False


def _german_ints(rng):
    race, v = _signal(rng)
    x = np.round(52000 + 9000 * v)
    return race, [_de(t, 0) for t in x], "income", False


def _dollar_ints(rng):
    race, v = _signal(rng)
    x = np.round(52000 + 9000 * v)
    return race, [f"${t:,.0f}" for t in x], "income", False


def _comma_ints_under_and_over_1000(rng):
    race, v = _signal(rng)
    x = np.round(np.exp(6.9 + 0.5 * v))
    return race, [f"{t:,.0f}" for t in x], "price", False


def _three_dp_comma(rng):
    race, v = _signal(rng)
    x = 12 + v
    return race, [f"{t:.3f}".replace(".", ",") for t in x], "weight", False


def _string_dtype_na(rng):
    race, v = _signal(rng)
    x = 20 + v
    vals = pd.array([None if i % 10 == 0 else f"{t:.2f}" for i, t in enumerate(x)], dtype="string")
    return race, vals, "wage", False


def _category_dollar(rng):
    race, v = _signal(rng)
    x = 20 + v
    return race, pd.Categorical([f"${t:.2f}" for t in x]), "wage", False


def _with_markers(markers, every, fmt=lambda t: f"{t:.2f}", loc=20.0, scale=1.0):
    def build(rng):
        race, v = _signal(rng)
        x = loc + scale * v
        vals = [
            markers[(i // every) % len(markers)] if i % every == 0 else fmt(t)
            for i, t in enumerate(x)
        ]
        return race, vals, "wage", False

    return build


def _unknown_word(rng):
    race, v = _signal(rng)
    x = 20 + v
    return (
        race,
        [("see note" if i % 12 == 0 else f"{t:.2f}") for i, t in enumerate(x)],
        "wage",
        False,
    )


def _isco_hint(rng):
    b = [f"{d}{x:03d}" for d in (5, 9) for x in range(0, 120)]
    a = [f"{d}{x:03d}" for d in (2, 7) for x in range(0, 120)]
    return _codes(b, a, col="isco_code")(rng)


def _dense_codes_hint(rng):
    b = list(range(100, 250)) + list(range(700, 850))
    a = list(range(250, 700)) + list(range(850, 1000))
    return _codes(b, a, col="dept_code")(rng)


def _dense_codes_nohint(rng):
    b = list(range(100, 250)) + list(range(700, 850))
    a = list(range(250, 700)) + list(range(850, 1000))
    return _codes(b, a, col="grp")(rng)


def _zip_no_lead(rng):
    b = list(range(90000, 90300)) + list(range(96000, 96300))
    a = list(range(93000, 93600))
    return _codes(b, a, col="zip")(rng)


def _lead_zero_codes(rng):
    b = list(range(1000, 1300)) + list(range(60000, 60300))
    a = list(range(30000, 30600))
    return _codes(b, a, col="area", fmt=lambda v: f"{v:05d}")(rng)


def _naics_gaps(rng):
    b = list(range(311000, 311200)) + list(range(722000, 722200))
    a = list(range(541000, 541400))
    return _codes(b, a, col="sector_ref")(rng)


def _plz(rng):
    b = list(range(8000, 8100)) + list(range(1200, 1300))
    a = list(range(3000, 3200))
    return _codes(b, a, col="plz")(rng)


def _alnum(rng):
    b = [f"A{x}" for x in range(100, 300)]
    a = [f"B{x}" for x in range(100, 300)]
    return _codes(b, a, col="ref")(rng)


def _uk(rng):
    b = [f"E{d} {d}AB" for d in range(1, 9)] + [f"N{d} {d}CD" for d in range(1, 9)]
    a = [f"SW{d} {d}EF" for d in range(1, 9)] + [f"W{d} {d}GH" for d in range(1, 9)]

    def build(rng2):
        race = rng2.choice(["a", "b"], N)
        letters = "ABDEFGHJLNPQRSTUWXYZ"
        vals = [
            (rng2.choice(b) if r == "b" else rng2.choice(a))[:-2]
            + "".join(rng2.choice(list(letters), 2))
            for r in race
        ]
        return race, vals, "postcode", False

    return build(rng)


def _account_number(rng):
    race = rng.choice(["a", "b"], N)
    vals = [str(v) for v in rng.integers(10**7, 10**8, N)]
    return race, vals, "account_number", False


EXAMINER = [
    # p_text.py (G2R3-04): incomes 52000 + 9000 v at effect 0.9, n 600 there, 500 here
    ("F1 dollar+thousands", "numbers", _num(lambda i, v: f"${v:,.2f}")),
    ("F2 thousands comma", "numbers", _num(lambda i, v: f"{v:,.2f}")),
    ("F3 decimal comma", "numbers", _num(lambda i, v: f"{v:.2f}".replace(".", ","))),
    ("F4 currency suffix", "numbers", _num(lambda i, v: f"{v:.2f} CHF")),
    ("F5 8pct unknown", "numbers", _num(lambda i, v: f"{v:.2f}" if i % 12 else "unknown")),
    ("F6 zero padded", "numbers", _num(lambda i, v: f"{v:09.2f}")),
    ("F7 apostrophe thousands", "numbers", _num(lambda i, v: f"{v:,.2f}".replace(",", "'"))),
    ("F8 rounded to 100 text", "numbers", _num(lambda i, v: f"{round(v, -2):.0f}")),
    ("F9 k suffix", "numbers", _num(lambda i, v: f"{v / 1000:.1f}k")),
    ("F10 space thousands", "numbers", _num(lambda i, v: f"{v:,.2f}".replace(",", " "))),
    ("H1 2dp + 4pct n/a", "numbers", _num(lambda i, v: f"{v:.2f}" if i % 25 else "n/a")),
    ("H2 StringDtype", "numbers", None),
    ("H3 category dtype", "numbers", None),
    ("H4 Decimal objects", "numbers", _num(lambda i, v: decimal.Decimal(f"{v:.2f}"))),
    ("H5 scientific", "numbers", _num(lambda i, v: f"{v:.3e}")),
    ("H6 leading plus", "numbers", _num(lambda i, v: f"+{v:.2f}")),
    ("H7 60pct missing", "numbers", _num(lambda i, v: f"{v:.2f}" if i % 5 < 2 else None)),
    (
        "O1 dept code nonmonotone",
        "codes",
        _codes(list(range(100, 200)) + list(range(800, 900)), list(range(400, 600))),
    ),
    ("O1n same, nominal_columns", "codes", None),
    (
        "O2 isco-like codes",
        "codes",
        _codes(
            [f"{d}{x:03d}" for d in (5, 9) for x in range(0, 120)],
            [f"{d}{x:03d}" for d in (2, 7) for x in range(0, 120)],
        ),
    ),
    # p_text2.py: integer amounts and 2dp wages
    ("I1 salary 5-digit int text", "numbers", _num(lambda i, v: f"{round(v):.0f}")),
    (
        "I2 rent 4-digit int text",
        "numbers",
        _num(lambda i, v: f"{round(v):.0f}", scale=250, loc=1500),
    ),
    ("I3 credit score 3-digit", "numbers", _num(lambda i, v: f"{round(v):.0f}", scale=50, loc=650)),
    (
        "I4 salary 6-digit int text",
        "numbers",
        _num(lambda i, v: f"{round(v):.0f}", scale=20000, loc=152000),
    ),
    ("I5 wage 2dp $", "numbers", _wage(lambda i, v: f"${v:.2f}")),
    ("I6 wage 2dp decimal comma", "numbers", _wage(lambda i, v: f"{v:.2f}".replace(".", ","))),
    (
        "I7 wage 2dp 8pct unknown",
        "numbers",
        _wage(lambda i, v: f"{v:.2f}" if i % 12 else "unknown"),
    ),
    ("I8 wage zero padded 3.2", "numbers", _wage(lambda i, v: f"{v:06.2f}")),
    # p_text3.py: effect 0.6
    ("T1 dollar 2dp e.6", "numbers", _wage(lambda i, v: f"${v:.2f}", effect=0.6)),
    (
        "T2 decimal comma e.6",
        "numbers",
        _wage(lambda i, v: f"{v:.2f}".replace(".", ","), effect=0.6),
    ),
    (
        "T3 2dp 8pct unknown e.6",
        "numbers",
        _wage(lambda i, v: f"{v:.2f}" if i % 12 else "unknown", effect=0.6),
    ),
    ("T4 salary 5-digit e.6", "numbers", _num(lambda i, v: f"{round(v):.0f}", effect=0.6)),
    ("T5 plain 2dp e.6", "numbers", _wage(lambda i, v: f"{v:.2f}", effect=0.6)),
]


def _h2(rng):
    race, vals, col, nom = _num(lambda i, v: f"{v:.2f}")(rng)
    return race, pd.array(vals, dtype="string"), col, nom


def _h3(rng):
    race, vals, col, nom = _num(lambda i, v: f"{v:.2f}")(rng)
    return race, pd.Categorical(vals), col, nom


def _o1n(rng):
    race, vals, col, _ = _codes(
        list(range(100, 200)) + list(range(800, 900)), list(range(400, 600))
    )(rng)
    return race, vals, col, True


EXAMINER = [
    (
        n,
        t,
        {"H2 StringDtype": _h2, "H3 category dtype": _h3, "O1n same, nominal_columns": _o1n}.get(
            n, b
        ),
    )
    for n, t, b in EXAMINER
]

NEW = [
    ("N01 euro prefix German", "numbers", _num(lambda i, v: "€" + _de(v))),
    ("N02 German suffix euro", "numbers", _num(lambda i, v: _de(v) + " €")),
    (
        "N03 CHF prefix apostrophe",
        "numbers",
        _num(lambda i, v: "CHF " + f"{v:,.2f}".replace(",", "'")),
    ),
    ("N04 right quote thousands", "numbers", _num(lambda i, v: f"{v:,.2f}".replace(",", "’"))),
    (
        "N05 accounting negatives",
        "numbers",
        _num(lambda i, v: f"({abs(v):,.2f})" if v < 0 else f"{v:,.2f}", scale=9000, loc=3000),
    ),
    (
        "N06 unicode minus",
        "numbers",
        _num(lambda i, v: f"{v:.2f}".replace("-", "−"), scale=3, loc=0.5),
    ),
    ("N07 percent", "numbers", _num(lambda i, v: f"{v:.2f}%", scale=1.5, loc=6)),
    (
        "N08 integer k",
        "numbers",
        _num(lambda i, v: f"{round(v / 1000):.0f}k", scale=20000, loc=80000),
    ),
    ("N09 dollar integer thousands", "numbers", _dollar_ints),
    (
        "N10 nbsp thousands integer",
        "numbers",
        _num(lambda i, v: f"{round(v):,.0f}".replace(",", " ")),
    ),
    ("N11 comma ints under and over 1000", "numbers", _comma_ints_under_and_over_1000),
    ("N12 2dp with N/A and blanks", "numbers", _with_markers(["N/A", ""], 15)),
    (
        "N13 2dp with 30pct unknown",
        "numbers",
        _num(lambda i, v: "unknown" if i % 10 < 3 else f"{v:.2f}"),
    ),
    ("N14 2dp with dash and ?", "numbers", _with_markers(["-", "?"], 14)),
    ("N15 USD prefix", "numbers", _num(lambda i, v: f"USD {v:.2f}")),
    ("N16 lognormal integer amounts", "numbers", _lognormal_ints()),
    ("N17 salary named 5-digit", "numbers", _num(lambda i, v: f"{round(v):.0f}", col="salary")),
    ("N18 bimodal rent 3-4 digit", "numbers", _bimodal_rent()),
    (
        "N19 scientific mixed with plain",
        "numbers",
        _num(lambda i, v: f"{v:.4e}" if i % 3 == 0 else f"{v:.2f}"),
    ),
    ("N20 decimal comma 3dp", "numbers", _three_dp_comma),
    ("N21 German thousands integer", "numbers", _german_ints),
    ("N22 mixed conventions", "numbers", _mixed_conventions),
    ("N23 2dp with 8pct unlisted word", "numbers", _unknown_word),
    (
        "N24 plus, tabs and spaces",
        "numbers",
        _num(lambda i, v: f" +{v:.2f}\t" if i % 2 else f"{v:.2f} "),
    ),
    (
        "N25 German, euro, k.A. markers",
        "numbers",
        _num(lambda i, v: "k.A." if i % 20 == 0 else _de(v) + " EUR"),
    ),
    ("N26 Indian grouping", "numbers", _num(lambda i, v: _indian(v), scale=90000, loc=520000)),
    ("N27 StringDtype with NA", "numbers", _string_dtype_na),
    ("N28 category of dollar", "numbers", _category_dollar),
    ("N29 birth year", "numbers", _year()),
    (
        "N30 credit score named",
        "numbers",
        _num(lambda i, v: f"{round(v):.0f}", scale=50, loc=650, col="credit_score"),
    ),
    ("C01 zip no leading zero", "codes", _zip_no_lead),
    ("C02 codes with leading zeros", "codes", _lead_zero_codes),
    ("C03 6-digit sector codes with gaps", "codes", _naics_gaps),
    ("C04 isco named", "codes", _isco_hint),
    ("C05 dense codes named", "codes", _dense_codes_hint),
    ("C06 dense codes unnamed", "codes", _dense_codes_nohint),
    ("C07 Swiss PLZ", "codes", _plz),
    ("C08 alphanumeric", "codes", _alnum),
    ("C09 UK postcode", "codes", _uk),
    ("C10 account number", "codes", _account_number),
]

CASES = [(n, "examiner", t, b) for n, t, b in EXAMINER] + [(n, "new", t, b) for n, t, b in NEW]
