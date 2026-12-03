"""One reader for a caller-supplied reference distribution (G2-R2 re-audit, 2026-12-01).

Five public entry points take a mapping of group to expected share from the
caller: ``compare_to_benchmark`` and ``detect_representation_bias`` (with its
weighted re-read) in ``preprocessing.bias_detection.representation``, and
``vision.skew`` and ``vision.bias_amplification``. Each read it its own way, and
each fix closed one of them while another reopened: wave A stopped
``compare_to_benchmark`` renormalising a benchmark that leaves an observed group
out, and the consolidation pass then taught ``skew`` to rescale every reference
not summing to 1, which is that defect again (50/50 data against ``{'a': 0.3}``
read ``a`` at skew ln(0.5 / 1.0) = -0.69, "critical", where the stated share
gives +0.51). Measured before this module, on 150 rows coded 1 and 149 coded 2
plus one NaN (so the column is float64) against ``{1: 0.5, 2: 0.5}``:
``compare_to_benchmark`` published both groups at ratio 0.0 and gap -0.5, two
groups holding half the rows each reported wholly absent, because ``'1.0'`` is
not ``'1'`` as text.

The rules, once:

* a label matches a key BY VALUE, by the library's one label rule
  (:func:`vfairness._favourable.normalise_label`): the float label 1.0, the
  integer key 1 and the JSON key ``"1"`` are one group (text is folded by the
  caller's own rule, see :func:`label_key`);
* a reference that leaves out an observed group, or gives it a share of 0, does
  not cover the population, so its shares are read AS GIVEN and never
  renormalised: the missing mass may be exactly that group's share. Summing
  above 1 they cannot be proportions, and nothing is readable;
* a reference that names every observed group with a positive share and merely
  does not sum to 1 (a percentage table, counts) is rescaled to proportions, and
  the caller says so with a warning.

G2-R3 re-audit, 2026-12-01, three more rules:

* shares summing to 1 within rounding (:data:`ROUNDING_TOLERANCE`, 0.5%) ARE
  proportions. A table of three shares printed to three decimals sums to 1.001,
  and the rule above refused it as "above 1, cannot be proportions" whenever the
  data held one rare group it did not list: 300 graded rows became
  insufficient_data;
* a reference no observed label matches is not read at all. 'female' and 'male'
  against ``{'F': .5, 'M': .5}`` published F and M at ratio 0.0 and gap -0.5,
  two groups holding half the rows each reported wholly absent, because a
  reference key with no row reads as an absent group. The reading is unreadable,
  and the reason names the labels on both sides. The same holds per group: a
  reference group with no row is measured absent only when the observed labels
  matching no reference key hold at most ``1 - min_coverage`` of the rows (see
  :meth:`ReferenceShares.absent_not_measured`), since it may be one of them
  under another spelling;
* a non-integral number is matched at float32 precision, so a float32 column
  holding 0.1 (0.10000000149011612 as a double) is the key 0.1, and the computed
  code 0.1 + 0.2 is the key 0.3. Before, both published every group at ratio 0.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

import numpy as np

from vfairness._favourable import normalise_label

#: ONE tolerance for "the shares sum to 1", as in representation.py's
#: _BENCHMARK_SUM_TOLERANCE, which the chi-squared totals check also uses.
SUM_TOLERANCE = 1e-6

#: How far above 1 the shares of a reference may sum and still be proportions:
#: rounding. Three shares printed to three decimals reach 1.0015; 0.5% leaves
#: room for a table of ten such shares and still refuses a percentage table or
#: counts, which sum to 100 or more.
ROUNDING_TOLERANCE = 0.005

#: The share of the rows that must carry a label the reference names before a
#: reference group with no row is measured as absent, as
#: representation.DEFAULT_MIN_BENCHMARK_COVERAGE grades.
MIN_COVERAGE_FOR_ABSENCE = 0.95

_F32 = np.finfo(np.float32)


def _float32_key(key: str) -> str:
    """A non-integral number key as its value at float32 precision; anything else unchanged.

    A float32 column holds 0.1 as 0.10000000149011612 and a computed code
    0.1 + 0.2 is 0.30000000000000004; as exact doubles neither is the key 0.1 or
    0.3 a caller writes. Both are one value at float32 precision, and no group
    coding tells two codes apart below it. An integer is left exact (the
    normaliser reads 9007199254740993 as itself), and a number float32 cannot
    hold is left as its double.
    """
    try:
        int(key)
        return key
    except ValueError:
        pass
    try:
        f = float(key)
    except ValueError:
        return key
    if not math.isfinite(f) or abs(f) > float(_F32.max) or (f != 0.0 and abs(f) < float(_F32.tiny)):
        return key
    return np.format_float_positional(np.float32(f), unique=True, trim="-")


def _is_number_key(key: str) -> bool:
    try:
        return math.isfinite(float(key))
    except ValueError:
        return False


def label_key(label: Any, *, casefold: bool = True) -> str:
    """The key a group label is matched on: the library's one label rule.

    :func:`vfairness._favourable.normalise_label` already reads 1, 1.0,
    np.float64(1.0), "1" and True as one label, and is reused rather than
    written again. ``casefold`` is the text rule of the caller: the
    representation module folds case and surrounding space ('Female ' is
    'female'), as that normaliser does; vision keeps a text label exactly as
    written, so there only a label the normaliser reads as a number or a truth
    value takes its normalised key. A non-integral number is read at float32
    precision (:func:`_float32_key`) under both rules.
    """
    key = _float32_key(normalise_label(label))
    if casefold or _is_number_key(key):
        return key
    text = str(label)
    return text if key == text.strip().lower() else key


def _usable_share(value: Any) -> bool:
    """A share that is a finite number of at least 0 (a bool is not a number here)."""
    if isinstance(value, (bool, np.bool_)):
        return False
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v >= 0.0


@dataclass
class ReferenceShares:
    """How a reference distribution was read against the groups observed.

    ``shares`` maps a key to the share divided by: rescaled only when the
    reference covers every observed group, otherwise the caller's share as
    given. A key whose share is not a finite number of at least 0 is in
    ``unusable`` and not in ``shares``. ``uncovered`` lists the observed keys
    the reference leaves out or gives 0, and ``unmatched`` the observed keys it
    does not name at all (``unmatched_mass`` their share of the rows, None when
    the caller passed keys without shares). ``absent`` lists the reference keys
    with a positive share and no observed row. ``readable`` is False when the
    shares, read as given, sum above 1 beyond rounding and so cannot be
    proportions, or when no observed label matches any reference key: no share
    is then to be divided by, and :meth:`explain` says which it was.
    """

    shares: Dict[str, float]
    given: Dict[str, Any]
    unusable: List[str]
    uncovered: List[str]
    mass: float
    renormalised_from: Optional[float]
    readable: bool
    folded: Dict[str, List[str]] = field(default_factory=dict)
    unmatched: List[str] = field(default_factory=list)
    unmatched_mass: Optional[float] = None
    absent: List[str] = field(default_factory=list)
    no_label_matches: bool = False

    @property
    def covers_population(self) -> bool:
        """True when every observed group has a usable positive share."""
        return not self.uncovered and not self.unusable

    def absent_not_measured(self, min_coverage: float = MIN_COVERAGE_FOR_ABSENCE) -> List[str]:
        """The reference groups with no row whose absence cannot be stated.

        A reference group no row carries is a measured absence only when the
        observed labels the reference does not name are too few to hide it: at
        most ``1 - min_coverage`` of the rows. Above that, the group may be one
        of them under another spelling ('F' among 'female' rows), and a ratio of
        0.0 for it would be a number for a group nobody measured. Unknown masses
        (keys passed without shares) count as too many.
        """
        if not self.absent or not self.unmatched:
            return []
        if self.unmatched_mass is not None and self.unmatched_mass <= (1.0 - min_coverage) + 1e-12:
            return []
        return list(self.absent)

    def absence_reason(self, groups: Iterable[str]) -> str:
        """Why the reference groups *groups* are not measured as absent."""
        mass = f", {self.unmatched_mass:.1%} of the rows" if self.unmatched_mass is not None else ""
        return (
            f"the reference group(s) {sorted(groups)} have no row, while the observed "
            f"label(s) {self.unmatched[:10]}{mass} match no reference key, so each may be "
            "one of them spelt differently: not measured, NOT a ratio of 0"
        )

    def explain(self, *, what: str = "reference") -> Optional[str]:
        """One sentence on what was done with the shares, or None when nothing was."""
        if self.no_label_matches:
            return (
                f"no observed label matches a {what} key (observed {self.unmatched[:10]}, "
                f"{what} {sorted(self.given)[:10]}), so no group was measured against it: "
                "a group cannot be called absent when its label may only be spelt differently"
            )
        if self.renormalised_from is not None:
            return (
                f"the {what} shares sum to {self.renormalised_from:g}, not 1, and name every "
                "observed group, so they were rescaled to proportions of that total"
            )
        if self.covers_population:
            return None
        why = []
        if self.uncovered:
            why.append(f"leaves out or gives 0 to the observed group(s) {self.uncovered}")
        if self.unusable:
            why.append(f"gives {self.unusable} a share that is not a number of at least 0")
        head = f"the {what} " + " and ".join(why) + ", so it does not cover the population"
        if not self.readable:
            return (
                f"{head}; its shares sum to {self.mass:g}, above 1 by more than rounding "
                f"({ROUNDING_TOLERANCE:.1%}), so they cannot be proportions and none is used"
            )
        if self.mass > 1.0 + SUM_TOLERANCE:
            return (
                f"{head}; its shares sum to {self.mass:g}, within rounding of 1, and are "
                "read as given"
            )
        if abs(self.mass - 1.0) > SUM_TOLERANCE:
            return f"{head}; its shares are read as given (summing to {self.mass:g}), not rescaled"
        return f"{head}; its shares are read as given"


def read_reference_shares(
    reference: Mapping[Any, Any],
    observed_keys: Iterable[str],
    *,
    key: Callable[[Any], str] = label_key,
) -> ReferenceShares:
    """Read *reference* against the groups observed (keys already folded by *key*).

    *observed_keys* may be a mapping of key to share of the rows, which is what
    lets :meth:`ReferenceShares.absent_not_measured` weigh the unmatched labels;
    plain keys are read as an unknown mass. Reference labels are folded with the
    same *key*; two labels folding onto one key are one group, their shares
    ADDED and the labels reported in ``folded``. See the module docstring for
    the rules.
    """
    given: Dict[str, Any] = {}
    raw_labels: Dict[str, List[str]] = {}
    for label, share in reference.items():
        k = key(label)
        raw_labels.setdefault(k, []).append(str(label))
        if k in given and _usable_share(given[k]) and _usable_share(share):
            given[k] = float(given[k]) + float(share)
        elif k in given and not _usable_share(share):
            given[k] = share
        elif k not in given:
            given[k] = share
    unusable = sorted(k for k, v in given.items() if not _usable_share(v))
    usable = {k: float(v) for k, v in given.items() if _usable_share(v)}
    mass = float(sum(usable.values()))
    observed_shares: Optional[Dict[str, float]] = None
    if isinstance(observed_keys, Mapping):
        try:
            observed_shares = {str(k): float(v) for k, v in observed_keys.items()}
        except (TypeError, ValueError):
            observed_shares = None
    observed = sorted({str(k) for k in observed_keys})
    uncovered = [k for k in observed if usable.get(k, 0.0) <= 0.0 and k not in unusable]
    unmatched = [k for k in observed if k not in given]
    unmatched_mass = (
        float(sum(observed_shares.get(k, 0.0) for k in unmatched))
        if observed_shares is not None
        else None
    )
    absent = sorted(k for k, v in usable.items() if v > 0.0 and k not in set(observed))
    # Nothing on either side names the same group: every reference group would
    # read as absent and every observed one as unreferenced.
    no_label_matches = bool(observed) and bool(given) and len(unmatched) == len(observed)
    covers = not uncovered and not unusable
    renormalised_from: Optional[float] = None
    readable = not no_label_matches
    if covers:
        if mass > 0 and abs(mass - 1.0) > SUM_TOLERANCE:
            renormalised_from = mass
            usable = {k: v / mass for k, v in usable.items()}
    elif mass > 1.0 + ROUNDING_TOLERANCE:
        readable = False
    return ReferenceShares(
        shares=usable,
        given=given,
        unusable=unusable,
        uncovered=uncovered,
        mass=mass,
        renormalised_from=renormalised_from,
        readable=readable,
        folded={k: v for k, v in raw_labels.items() if len(v) > 1},
        unmatched=unmatched,
        unmatched_mass=unmatched_mass,
        absent=absent,
        no_label_matches=no_label_matches,
    )
