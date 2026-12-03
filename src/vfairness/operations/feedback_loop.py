"""
Feedback loop simulation: does a decision process that learns only from what it
chose to look at amplify the difference between groups? (Ensign et al. 2018,
"Runaway Feedback Loops in Predictive Policing", FAT* 2018.)

The model is the urn model of that paper, generalised to any number of groups.
A process allocates ``n_per_round`` units of attention (audits, inspections,
offers, approvals) to the groups in proportion to its current share for each.
Events are discovered only where attention went: in group g, a Binomial draw of
the attention it received at the group's true event rate. The process then
updates its shares from what it discovered:

    observed    share_g = cumulative discoveries_g / all discoveries. The loop:
                a group that received more attention yields more discoveries
                and so receives more attention, whatever its true rate.
    reweighted  each round's discoveries are divided by the share that produced
                them before they are added (the paper's correction), so the
                shares estimate the true rates instead of the attention.

The fair share of a group is its true rate over the sum of the true rates
(attention in proportion to where events actually occur). The gap of a group is
its share minus its fair share. The amplification is the systematic part: the
largest absolute gap of the expected share after the last round (the mean over
``n_simulations`` independent runs) minus the largest absolute gap at the
start. Its interval comes from a simultaneous confidence interval for every
group's expected final share (Student t on the runs, Bonferroni over the
groups): the lower end is the smallest largest gap any shares inside it allow,
the upper end the largest.

    amplifies           the interval lies wholly above ``tolerance``
    does_not_amplify    the interval lies wholly below ``tolerance``
    inconclusive        it straddles ``tolerance``

One run drifts from the fair share by chance even when the rates are equal (the
urn has a random limit), so a spread over single runs is not amplification:
read that way, equal rates were certified "amplifies" whenever every run happened
to drift past the tolerance (R-06 audit, 2026-11-30). Equal rates from equal
starting shares have no systematic direction, and at 40 runs and 40 rounds
they read "amplifies" in at most 2 of 200 seeds for two to four groups at rates
0.1 to 0.9, under the 2.5% one tail allows (measured 2026-11-30; 0.6 against
0.3 read "amplifies" in 200 of 200). ``share_interval`` still shows the spread
of the single runs.

Refused (``ValueError``): fewer than two groups, or two group keys that read
as the same label (1 and "1"); a rate outside (0, 1]; initial shares that are
not positive or do not sum to 1; a round count, units per round or simulation
count that is not a whole number; fewer than one round or one unit per round;
fewer than ``2 / (1 - confidence)`` simulations (40 at 95%), below which the
interval's bounds are the extreme runs rather than its quantiles and two runs
certified "amplifies" for equal rates in 9 of 10 seeds; an unknown update rule;
a ``tolerance`` that is not a finite number of at least 0.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from vfairness._json_boundary import _json_boundary

UPDATES = ("observed", "reweighted")


def _validate_tolerance(tolerance: Any, fn: str) -> float:
    """``tolerance`` as a finite float of at least 0, or ConfigurationError.

    THE ONE THRESHOLD THAT MAKES THE VERDICT (P2 audit, 2026-11-29). It was
    never checked: a negative tolerance certified "amplifies" for the
    reweighted process on equal rates, which by construction does not amplify
    (interval 0.000 to 0.032 against -0.1); infinity certified
    "does_not_amplify" for a process that amplifies at the default; NaN made
    every run "inconclusive" and the result unserialisable as strict JSON.
    """
    from vfairness.evaluation.vfairness_metrics._statistics import validate_parameter

    return validate_parameter(tolerance, "tolerance", low=0.0, high=None, low_inclusive=True, fn=fn)


@dataclass
class FeedbackLoopResult:
    """The share trajectory per group and the amplification, three states."""

    groups: List[str]
    true_rates: Dict[str, float]
    fair_share: Dict[str, float]
    initial_share: Dict[str, float]
    update: str
    rounds: int
    n_per_round: int
    n_simulations: int
    #: per round (0 = before the first round), per group: mean share and interval over the runs
    share_mean: List[Dict[str, float]] = field(default_factory=list)
    share_interval: List[Dict[str, Tuple[float, float]]] = field(default_factory=list)
    # G2-14 (1 Dec 2026): a record built without a simulation carries NaN
    # here, never 0.0. The zeros were a measured "no gap, no amplification"
    # that to_dict published for a loop nobody ran; NaN is null at to_dict.
    initial_gap: float = float("nan")
    final_gap: float = float("nan")
    amplification: float = float("nan")
    amplification_interval: Tuple[float, float] = (float("nan"), float("nan"))
    tolerance: float = 0.02
    verdict: str = "inconclusive"
    source: str = "Ensign et al. (2018), Runaway Feedback Loops in Predictive Policing, FAT* 2018: the urn model"

    @_json_boundary
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["amplification_interval"] = [float(x) for x in self.amplification_interval]
        d["share_interval"] = [
            {g: [float(lo), float(hi)] for g, (lo, hi) in r.items()} for r in self.share_interval
        ]
        return d


def _systematic_amplification(
    final: np.ndarray, fair: np.ndarray, gap0: float, confidence: float
) -> Tuple[float, float, float]:
    """Amplification of the expected final share, with its interval.

    ``final`` holds one row of final shares per run. Each group's expected share
    gets a Student t interval at confidence ``1 - (1 - confidence) / k`` for ``k``
    groups, so all ``k`` hold together at ``confidence`` (Bonferroni). The
    largest absolute gap over shares inside that box runs from the distance of
    the nearest point (0 when the fair share is inside) to that of the farthest.
    """
    from scipy import stats

    n, k = final.shape
    mean = final.mean(axis=0)
    se = final.std(axis=0, ddof=1) / np.sqrt(n)
    q = float(stats.t.ppf(1.0 - (1.0 - confidence) / (2.0 * k), n - 1))
    lo, hi = mean - q * se, mean + q * se
    inside = (lo <= fair) & (fair <= hi)
    nearest = np.where(inside, 0.0, np.minimum(np.abs(lo - fair), np.abs(hi - fair)))
    farthest = np.maximum(np.abs(lo - fair), np.abs(hi - fair))
    point = float(np.max(np.abs(mean - fair))) - gap0
    return point, float(np.max(nearest)) - gap0, float(np.max(farthest)) - gap0


def feedback_loop_simulation(
    true_rates: Mapping[str, float],
    initial_share: Optional[Mapping[str, float]] = None,
    *,
    n_per_round: int = 100,
    rounds: int = 50,
    update: str = "observed",
    n_simulations: int = 500,
    confidence: float = 0.95,
    tolerance: float = 0.02,
    random_state: int = 0,
) -> FeedbackLoopResult:
    """Simulate the attention a learning-from-what-it-sees process gives each group.

    Args:
        true_rates: per group, the rate at which an event occurs in a unit of
            attention (for example the share of applicants who would repay, or
            of inspected sites with a violation).
        initial_share: per group, the share of attention at the start; equal
            shares when omitted.
        n_per_round: units of attention allocated per round.
        rounds: rounds simulated.
        update: ``observed`` (the loop) or ``reweighted`` (the correction).
        n_simulations: independent runs for the intervals, at least
            ``2 / (1 - confidence)`` (40 at the default 95%).

    Returns:
        :class:`FeedbackLoopResult`.
    """
    groups = [str(g) for g in true_rates]
    if len(groups) < 2:
        raise ValueError("At least two groups are needed to compare their shares.")
    if len(set(groups)) != len(groups):
        # {1: 0.6, "1": 0.3} simulated two groups and reported one of them twice.
        raise ValueError("Two group keys read as the same label; name each group once.")
    rates = np.array([float(true_rates[g]) for g in true_rates], dtype=float)
    if not np.all(np.isfinite(rates)) or np.any(rates <= 0) or np.any(rates > 1):
        raise ValueError(
            "Every true rate must be in (0, 1]: a group with no events can never be discovered."
        )
    if initial_share is None:
        share0 = np.full(len(groups), 1.0 / len(groups))
    else:
        if set(map(str, initial_share)) != set(groups):
            raise ValueError("The initial shares must name exactly the groups of the true rates.")
        share0 = np.array([float(initial_share[g]) for g in true_rates], dtype=float)
        if np.any(~np.isfinite(share0)) or np.any(share0 <= 0) or abs(share0.sum() - 1.0) > 1e-6:
            raise ValueError("The initial shares must be positive and sum to 1.")
    for name, value in (
        ("rounds", rounds),
        ("n_per_round", n_per_round),
        ("n_simulations", n_simulations),
    ):
        # rounds=1.9 ran as one round.
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be a whole number, got {value!r}")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be between 0 and 1")
    # R-06 audit (2026-11-30): the verdict reads the interval over the runs, and
    # with two runs that interval is the two runs themselves: equal rates were
    # certified "amplifies" in 9 of 10 seeds, while 200 runs read "inconclusive"
    # every time. Below 2 / (1 - confidence) runs each tail of the interval holds
    # less than one run, so it cannot carry the confidence it names.
    min_runs = int(np.ceil(round(2.0 / (1.0 - confidence), 9)))
    if int(rounds) < 1 or int(n_per_round) < 1 or int(n_simulations) < min_runs:
        raise ValueError(
            f"Need at least 1 round, 1 unit per round and {min_runs} simulations for a "
            f"{confidence:.0%} interval (got {int(n_simulations)} simulations)."
        )
    if update not in UPDATES:
        raise ValueError(f"update must be one of {UPDATES}")
    tolerance = _validate_tolerance(tolerance, "feedback_loop_simulation")

    fair = rates / rates.sum()
    rng = np.random.default_rng(random_state)
    shares = np.zeros((int(n_simulations), int(rounds) + 1, len(groups)))
    for s in range(int(n_simulations)):
        share = share0.copy()
        # The urn starts with one pseudo-discovery per unit of initial share, so
        # the first update is defined and the initial share is its prior.
        counts = share0.copy()
        shares[s, 0] = share
        for t in range(1, int(rounds) + 1):
            attention = rng.multinomial(int(n_per_round), share)
            found = rng.binomial(attention, rates).astype(float)
            if update == "reweighted":
                found = found / np.maximum(share, 1e-12) / len(groups)
            counts = counts + found
            share = counts / counts.sum()
            shares[s, t] = share
    lo_q, hi_q = (1.0 - confidence) / 2.0, 1.0 - (1.0 - confidence) / 2.0
    gap0 = float(np.max(np.abs(share0 - fair)))
    amp_point, amp_lo, amp_hi = _systematic_amplification(shares[:, -1, :], fair, gap0, confidence)
    if amp_lo > tolerance:
        verdict = "amplifies"
    elif amp_hi < tolerance:
        verdict = "does_not_amplify"
    else:
        verdict = "inconclusive"
    mean = shares.mean(axis=0)
    lo = np.quantile(shares, lo_q, axis=0)
    hi = np.quantile(shares, hi_q, axis=0)
    return FeedbackLoopResult(
        groups=groups,
        true_rates={g: float(r) for g, r in zip(groups, rates)},
        fair_share={g: float(f) for g, f in zip(groups, fair)},
        initial_share={g: float(x) for g, x in zip(groups, share0)},
        update=update,
        rounds=int(rounds),
        n_per_round=int(n_per_round),
        n_simulations=int(n_simulations),
        share_mean=[
            {g: float(mean[t, i]) for i, g in enumerate(groups)} for t in range(int(rounds) + 1)
        ],
        share_interval=[
            {g: (float(lo[t, i]), float(hi[t, i])) for i, g in enumerate(groups)}
            for t in range(int(rounds) + 1)
        ],
        initial_gap=gap0,
        final_gap=amp_point + gap0,
        amplification=amp_point,
        amplification_interval=(amp_lo, amp_hi),
        tolerance=float(tolerance),
        verdict=verdict,
    )


#: Attended rows with a readable outcome each group needs before its event rate
#: is estimated from a log.
MIN_ATTENDED_PER_GROUP = 30


def _wilson(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * float(np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def _outcome_readable(value: Any, event_value: Any) -> bool:
    """Does this outcome cell read on the scale of ``event_value``?

    A number or boolean event value (the default 1) puts the outcome on a coded
    scale: the cell is read when it is a number, a boolean, or text spelling
    one ("0", "1.0", "true"); 'N/A', '-' or 'missing' is no outcome on that
    scale. A text event value ("default") puts it on a label scale: the cell is
    read when it is the event value itself, or written text that the package's
    free-text rule (``_favourable.free_text_is_absent``) does not call empty.

    G2-R2 audit (2026-12-01): the label scale used only pandas' own missing
    spellings, so with event_value='default' an outcome written 'missing',
    'unknown', 'pending', 'TBD', 'n.a.' or 'not available' was an observed
    non-event, and 400 of them in one group dropped its event rate from 0.51 to
    0.34 and turned the verdict to 'amplifies', the G2-R finding through the
    text branch. The shared rule reads every such placeholder as absent.
    """
    from pandas._libs.parsers import STR_NA_VALUES

    from vfairness._favourable import free_text_is_absent, normalise_label

    if isinstance(event_value, (bool, int, float, np.bool_, np.integer, np.floating)):
        try:
            return math.isfinite(float(normalise_label(value)))
        except (TypeError, ValueError):
            return False
    if normalise_label(value) == normalise_label(event_value):
        return True
    text = str(value).strip()
    return text not in STR_NA_VALUES and not free_text_is_absent(text)


def feedback_loop_from_log(
    df: Any,
    group_column: str,
    decision_column: str,
    outcome_column: str,
    *,
    attended_value: Any = 1,
    event_value: Any = 1,
    min_attended: int = MIN_ATTENDED_PER_GROUP,
    n_per_round: int = 100,
    rounds: int = 50,
    update: str = "observed",
    n_simulations: int = 200,
    tolerance: float = 0.02,
    random_state: int = 0,
) -> Dict[str, Any]:
    """Estimate the inputs of :func:`feedback_loop_simulation` from logged decisions.

    G-32 (2026-11-22). The simulation takes per-group event rates and the
    starting share of attention, which a user otherwise types. A log of
    decisions with the outcomes observed later holds both: the share of the
    attended rows (``decision_column == attended_value``) that fell to each
    group is the attention share, and the share of a group's attended rows
    whose outcome is ``event_value`` is its event rate. Each comes with a
    Wilson 95% interval, and the simulation is run three times: at the point
    estimates, with the rates at the ends of their intervals that pull them
    furthest apart, and with them closest together. A verdict that differs
    between the three is not settled by this log.

    The rates are of ATTENDED rows only, because the log records an outcome
    only where attention went (selective labels). That is the quantity the
    simulated process learns from; it is not the rate in the whole group, and
    the result says so in ``basis``.

    Args:
        df: The log, one row per unit (person, site, application).
        group_column: The group of each unit.
        decision_column: Whether the unit received attention.
        outcome_column: The outcome observed afterwards (missing where none
            was observed).
        attended_value: The decision value that means "attended" (default 1).
        event_value: The outcome value that counts as an event (default 1).
        min_attended: Attended rows with a readable outcome each group needs
            (default 30, at least 1); below it no rate is estimated for any
            group.
        n_per_round, rounds, update, n_simulations, tolerance, random_state:
            Passed to :func:`feedback_loop_simulation`.

    Returns:
        A dict with ``status`` (``measured`` or ``could_not_check`` with
        ``reason``), ``basis``, per group ``groups`` (rows, attended rows,
        attention share and its interval, events, event rate and its
        interval), ``simulation`` (the point-estimate run, as
        :meth:`FeedbackLoopResult.to_dict`), ``sensitivity`` (the verdict
        and amplification of the three runs) and ``verdict`` (the point
        verdict, or ``inconclusive`` when the three disagree).
    """
    import pandas as pd

    from vfairness._favourable import absent_group_mask, normalise_label
    from vfairness.evaluation.vfairness_metrics._validation import matches_value

    def _holds(column: Any, value: Any) -> np.ndarray:
        # The same number (True, 1, 1.0 and "1" agree) or the same label after
        # strip and lower case, the reading this function always gave text.
        want = normalise_label(value)
        text = column.map(lambda v: None if pd.isna(v) else normalise_label(v)) == want
        return np.asarray(matches_value(column, value), dtype=bool) | text.to_numpy(dtype=bool)

    # Settings are refused before the log is read: a negative or infinite
    # tolerance decides the verdict by itself, and a floor of 0 let a group
    # with no attended row reach a division by zero.
    _validate_tolerance(tolerance, "feedback_loop_from_log")
    if (
        isinstance(min_attended, bool)
        or not isinstance(min_attended, (int, np.integer))
        or int(min_attended) < 1
    ):
        raise ValueError(
            f"feedback_loop_from_log: min_attended must be an integer of at least 1, "
            f"got {min_attended!r}"
        )

    out: Dict[str, Any] = {
        "group_column": group_column,
        "decision_column": decision_column,
        "outcome_column": outcome_column,
        "basis": (
            "estimated from logged decisions: attention share = share of attended rows per "
            "group; event rate = events among a group's attended rows with an observed "
            "outcome (selective labels: outcomes are seen only where attention went)"
        ),
    }
    missing = [c for c in (group_column, decision_column, outcome_column) if c not in df.columns]
    if missing:
        out.update({"status": "could_not_check", "reason": f"column(s) {missing} not in the log"})
        return out
    g = df[group_column]
    # ONE ABSENCE RULE, AND A BOOLEAN IS 1 (P2 audit, 2026-11-29). A missing
    # group (NaN, pd.NA) raised "boolean value of NA is ambiguous"; a group
    # written '' or 'None' became a group and drew a verdict; and a boolean
    # decision or outcome column was compared as the text 'true' against the
    # default 1, so about 2000 attended rows read as none and the log was
    # refused as "fewer than 30 attended rows". Absence is the package's rule
    # (``_favourable.absent_group_mask``, as tabular Pulse); a value matches
    # when it is the same label or the same number (``matches_value``, so True,
    # 1, 1.0 and "1" agree).
    known = (~absent_group_mask(g)).to_numpy(dtype=bool)
    attended = _holds(df[decision_column], attended_value) & known
    outc = df[outcome_column]
    # G2-14 (1 Dec 2026): the OUTCOME takes the same absence rule as the group.
    # notna() read an outcome written '' or 'None' as observed and, not being
    # the event value, as a non-event: 400 such rows in one group's 1153
    # attended outcomes dropped its event rate from 0.51 to 0.34 and turned
    # 'inconclusive' into 'amplifies'. They are now missing, and counted.
    #
    # G2-R audit (1 Dec 2026): the same class through every other unreadable
    # text. 'N/A', 'NA', '#N/A', '-', '?' and 'missing' each still read as an
    # observed non-event, with the same 0.51 to 0.34 drop and 'amplifies'. The
    # rule is now positive: an outcome is OBSERVED when it reads on the event
    # value's own scale (see _outcome_readable); everything else is missing and
    # counted beside the absence spellings.
    outcome_absent = absent_group_mask(outc).to_numpy(dtype=bool)
    readable = outc.map(lambda v: _outcome_readable(v, event_value)).to_numpy(dtype=bool)
    observed = ~outcome_absent & readable
    spelled_absent = ~observed & outc.notna().to_numpy(dtype=bool)
    event = _holds(outc, event_value) & observed
    groups = sorted({str(x) for x in g[known]})
    if len(groups) < 2:
        out.update({"status": "could_not_check", "reason": "fewer than two groups in the log"})
        return out
    gs = np.where(known, g.astype(str).to_numpy(dtype=object), None)
    total_attended = int(attended.sum())
    rows: Dict[str, Any] = {}
    short: List[str] = []
    for grp in groups:
        m = np.asarray(gs == grp, dtype=bool)
        att = attended & m
        seen = att & observed
        k_att, n_seen, k_ev = int(att.sum()), int(seen.sum()), int((seen & event).sum())
        row: Dict[str, Any] = {
            "rows": int(m.sum()),
            "attended": k_att,
            "attended_observed": n_seen,
            "attended_outcome_spelled_absent": int((att & spelled_absent).sum()),
        }
        if total_attended:
            row["attention_share"] = k_att / total_attended
            row["attention_share_interval"] = list(_wilson(k_att, total_attended))
        if n_seen >= min_attended:
            row["events"] = k_ev
            row["event_rate"] = k_ev / n_seen
            row["event_rate_interval"] = list(_wilson(k_ev, n_seen))
        else:
            short.append(grp)
        rows[grp] = row
    out["groups"] = rows
    out["outcomes_without_attention"] = int((observed & ~attended & known).sum())
    # Outcomes written as text that means no value ('', 'None', 'nan', 'null')
    # or that does not read on the event value's scale ('N/A', '-', 'missing'
    # against an event value of 1): not observed above, and named here so a
    # reader sees how many.
    out["outcomes_spelled_absent"] = {
        "count": int(spelled_absent.sum()),
        "spellings": sorted({str(v) for v in outc[spelled_absent]}),
    }
    if short:
        out.update(
            {
                "status": "could_not_check",
                "reason": (
                    f"group(s) {short} hold fewer than {min_attended} attended rows with an "
                    "observed outcome, so no event rate is estimated from this log"
                ),
            }
        )
        return out
    rates = {grp: rows[grp]["event_rate"] for grp in groups}
    if any(r <= 0.0 for r in rates.values()) or any(rows[grp]["attended"] == 0 for grp in groups):
        out.update(
            {
                "status": "could_not_check",
                "reason": (
                    "a group has no event or no attention in the log, and the urn model "
                    "cannot run on a zero rate or a zero share"
                ),
            }
        )
        return out
    share = {grp: rows[grp]["attention_share"] for grp in groups}

    def _run(r: Mapping[str, float]) -> FeedbackLoopResult:
        return feedback_loop_simulation(
            r,
            share,
            n_per_round=n_per_round,
            rounds=rounds,
            update=update,
            n_simulations=n_simulations,
            tolerance=tolerance,
            random_state=random_state,
        )

    point = _run(rates)
    centre = float(np.median(list(rates.values())))
    lo = {grp: max(rows[grp]["event_rate_interval"][0], 1e-6) for grp in groups}
    hi = {grp: min(rows[grp]["event_rate_interval"][1], 1.0) for grp in groups}
    apart = {grp: (hi[grp] if rates[grp] >= centre else lo[grp]) for grp in groups}
    close = {grp: (lo[grp] if rates[grp] >= centre else hi[grp]) for grp in groups}
    runs = {"point": point, "rates_furthest_apart": _run(apart), "rates_closest": _run(close)}
    out["simulation"] = point.to_dict()
    out["sensitivity"] = {
        name: {
            "true_rates": res.true_rates,
            "verdict": res.verdict,
            "amplification": res.amplification,
            "amplification_interval": [float(x) for x in res.amplification_interval],
        }
        for name, res in runs.items()
    }
    verdicts = {res.verdict for res in runs.values()}
    out["verdict"] = point.verdict if len(verdicts) == 1 else "inconclusive"
    out["verdict_settled"] = len(verdicts) == 1
    out["status"] = "measured"
    return out
