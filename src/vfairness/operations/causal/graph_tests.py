"""
Testing a stated causal graph against the data, and the E-value.

A causal graph is a set of claims. Some of them can be checked: every pair of
measured variables that the graph d-separates given some set implies that the
two are independent given that set in the data (the graph's "implied
conditional independencies", the local Markov statements: each variable is
independent of its non-descendants given its parents). This module lists those
statements from the graph itself and tests each one on the data with the
generalised covariance measure where both tested variables are numbers (or
yes/no columns), or with a group score test where a tested variable is stored
as text, Holm-adjusted across the statements tested. Where a statement holds
only text equal, or nothing, two tested variables of two values each are
tested by Fisher's exact count of the rows where their rarer values meet, and
where few rows carry another statement (a rare value against a small group, a
heavy tail) its p-value comes from rearranging the rows within the groups held
equal instead of the chi-square. With a number held equal, a group or a 0/1
value that few rows carry against a number takes its p-value from drawing
each row's group or value from its fitted shares (a conditional
randomization test). A number against a group then enters by the normal
scores of the ranks of its residual from a robust (Huber) fit, and the one
row where that residual is most extreme is left out; where those scores
leave the score near normal (a kurtosis of 1/50 or less), its chi-square
stands in for the draws. A number with a value farther out than as many
rows of normal noise reach with chance 1/20 (a data-entry error) is read
the same way (``_outlying``), and two such numbers both enter by the
normal scores of their Huber residuals. Where one row carries more than
half of a contradicted statement's score, its p-value is at least that
of the same test over the other rows. A p-value from draws takes as many
as Holm's threshold needs, within a limit of rows times draws; one that the
limit leaves unable to reach the threshold is said not tested rather than
consistent. Until
this module's 2026-11 change a statement of numbers alone was tested with
Fisher's z on the partial correlation, which assumes one spread and no few
carrying rows: with a spread that moved with a variable held equal it read
0.163 to 0.174 of correct graphs as contradicted at 0.05, and with a 0/1
column of 20 ones against a lognormal number 0.0075 below 0.001.

The conditioning variables are accounted for flexibly, not with a straight
line. A partial correlation that removes only the linear part of a
conditioning variable calls a CORRECT graph contradicted whenever a tested
variable depends on it along a curve: a yes/no outcome that follows a
continuous mediator (a logistic curve), an exponential relation, a threshold.
What the straight line leaves behind in both tested variables is then
correlated, although the graph is right. In simulation (x -> m -> y, 20000
rows, 40 runs each) the linear adjustment contradicted the correct graph in
every run for a logistic, an exponential and a threshold relation; with the
adjustment below the rate is the nominal one where one tested variable
follows the curve. Where both follow the same curve or step, what each fit
misses is a fixed function of the variable held equal, and its product can
still read as a contradiction in large data, or where the rows carry only
the straight line or the cubic (five held numbers on 300 rows, the share
logistic and the number quadratic in their sum: 0.38 of correct graphs at
0.05 in the fifth check's setting): the steps grow with the rows to
shrink it (see ``_adjustment``), and each held number gains, for each
tested variable, the one step that best separates it (``_with_steps``),
which lands on a sharp jump the quantile steps miss; a held number of 5
to 40 values enters by each of its values where the rows carry that. The
products of every pair of conditioning variables enter where the rows
carry them, and two or more text columns held equal enter by the
combinations of their groups where the rows carry them beside the terms
of the numbers, so a joint relation of two of them, or of all those text
columns, is adjusted for too (``_adjustment``, ``_test_by_group``). All
the terms together stay within ``_ROW_TERMS`` rows times terms. A
statement with more than ``_SAMPLE_ROWS`` complete rows (or ``min_rows``,
where that is more) once the rows of the groups of a tested text column
with fewer than ``_MIN_GROUP_ROWS`` complete rows are left out, as all the
rows leave them out, is tested on that many of them, the first in a random
order of its complete rows that comes from their values and the names of
its columns, seeded by all of those rows together (``_row_keys``): the
same rows give the same result in any order, other columns and other
statements of the graph leave it as it is, and data of few values (text,
0/1 columns, codes) are cut afresh in each data set; one changed value,
or one row more or less, draws another sample. Where one tested
variable is text, every row of a group of it of which the sample is
expected to take fewer than ``_FLOOR_ROWS`` rows, or takes fewer than
``_MIN_GROUP_ROWS``, is tested too, and the strength and the signed
correlation estimate those of all the rows the sample is drawn from, each
other row standing for as many rows as the sample's share leaves
(``_weighted_strength``).
Where both are text, a group the sample leaves with fewer than
``_MIN_GROUP_ROWS`` rows is left out and the sample drawn again from the
others, or every row is tested where those are no more than the sample. On
200000 rows the limit leaves room for the flexible level (each number's
square, cube and at least 9 quantile steps) beside two text columns of
20 groups and the products up to 125 held numbers (158 without text).
A number whose size (the larger of its spread and the magnitude of its
median) lies outside 2^-10 to 2^10 is scaled by a power of two to a size
near 1 first, so a column multiplied by a constant gives the same
p-value; a value farther from its column's median than 2^26 times the
column's spread (the median distance; where one value holds half the
values or more, also from the other values' median and spread, unless
that spread is at most 2^-40 of their median's size) is left
out of every test that uses the column, as an empty cell is, where at
most 5 of the column's values, or 0.1% of them where that is more, are so
far; where more are, every statement that uses the column is not tested,
since such values can be codes or the column's own values and the data
cannot tell which (``_far_bound``).

What a result means, and what it does not:
    contradicted  the data show an association the graph says should not be
                  there: an arrow, a hidden common cause or a variable is
                  probably missing. This is the useful direction.
    consistent    the test found no such association. It does NOT establish the
                  graph: other graphs imply the same independencies (Markov
                  equivalence), and the link between the two tested variables
                  themselves is still measured as a straight line, so a purely
                  curved dependence between them can pass.
    not_tested    the statement could not be tested here, with the reason: a
                  column that holds neither numbers nor text (a datetime or
                  timedelta column; dates read from a CSV are text); a name
                  that more than one column carries; a text column with more
                  than 20 groups, or a tested one left with fewer than two
                  groups of at least 30 rows; fewer than 5 rows expected in
                  a combination of the categories of both tested variables,
                  with a number held equal; too few complete rows; a p-value
                  from draws that the limit of rows times draws keeps from
                  reaching the threshold Holm sets; variables held equal
                  that by themselves (each number as itself, each text
                  column by its groups) pass the limit of rows times terms;
                  the memory running out while it was tested, where an
                  allocation fails (the other statements are still tested;
                  where the system stops the process instead, the call
                  ends).

The E-value (VanderWeele and Ding 2017) answers "how strong would an unmeasured
confounder have to be, on the risk-ratio scale, with both the attribute and the
outcome, to explain the estimate away?": E = RR + sqrt(RR (RR - 1)) for a risk
ratio RR >= 1 (its reciprocal below 1). For a difference in a continuous
outcome it uses the standardised difference d and the approximation
RR = exp(0.91 d) (VanderWeele 2017), and says so.

numpy, pandas and networkx, with scipy.stats for the chi-square tail, the
hypergeometric counts and the random tables, and scipy.linalg for the thin SVD
of the adjustment's terms: no estimation library, no model call.
"""

from __future__ import annotations

import contextvars
import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd

from vfairness._json_boundary import _null_for_json

from ...exceptions import ConfigurationError
from ._groups import _is_group_column

#: At most this many statements are tested per call; the rest are listed as not tested.
MAX_TESTS = 60

#: A conditioning variable with more than ``_STEPS + 1`` values enters the
#: adjustment with steps at its quantiles, beside its square and its cube: at
#: least this many, and about n^(1/3) of them where the rows carry more, at most
#: ``_MAX_STEPS`` (see ``_adjustment``).
_STEPS = 9
_MAX_STEPS = 40
#: A conditioning variable of this many to ``_MANY_VALUES`` values enters with
#: a step at each of its values instead, where the rows carry that (see
#: ``_adjustment``); with fewer, its square and cube already follow every
#: pattern over its values.
_FEW_VALUES = 5
_MANY_VALUES = 40
#: The adjustment gets a term only when the rows carry it: this many rows per term.
_ROWS_PER_TERM = 20
#: At most this many rows times terms of the adjustment in all (see ``_adjustment``): 2000
#: columns at ``_SAMPLE_ROWS`` rows. 250000000 until the tenth check, when one statement's peak
#: held 4.6 to 6.2 copies of its widest matrix of terms (now 2.2 to 2.6; numpy's allocations at
#: 20000 rows, see ``_basis``); near 1e6 rows it kept 9 quantile steps out, and the cubic level
#: in their place read a curve both tested variables follow as a contradiction.
_ROW_TERMS = 400_000_000
#: A statement with more complete rows than this (or than ``min_rows``, where that is more) is
#: tested on this many of them, the first in an order of its complete rows that comes from their
#: values and the names of its columns and from all of those rows together (see ``_row_keys``). Until the
#: eleventh check every row entered, and near 1e6 rows and above the limit of rows times terms
#: left fewer than 9 quantile steps, or none, beside the products and the combinations of text:
#: two text columns of 20 and 19 groups and a lognormal number held equal, both tested numbers
#: following 0.3 log of it, read p 2.7e-56, 1.9e-66 and 4.3e-51 at 1e6 rows. On this many rows
#: the limit leaves 2000 columns: 9 quantile steps of each number pass it beside the products and
#: the combinations of two text columns of 20 groups only with more than 125 held numbers.
_SAMPLE_ROWS = 200_000
#: A Huber fit whose scale is at most this fraction of the values' own spread has fitted half
#: the rows or more exactly, to rounding: its least-squares residual stands (see ``_robust_residual``).
_COLLAPSED = 1e-9
#: At most this many columns of pairwise products of the conditioning variables (see ``_adjustment``).
_MAX_INTERACTION_TERMS = 100
#: At most this many columns of combinations of the groups of text held equal;
#: where three or more text columns are held equal, this many rows per such
#: column (see ``_test_by_group``).
_MAX_COMBINATIONS = 400
_COMBINATION_ROWS = 10
#: Below this strength a contradicted statement says that the link is weak.
WEAK_LINK = 0.05
#: A column stored as text is compared by its groups; one with more groups than
#: this (an identifier, a code, free text) is not tested.
_MAX_GROUPS = 20
#: A group of a tested text column with fewer rows than this is left out, with
#: its rows (the library's default min_group_size).
_MIN_GROUP_ROWS = 30
#: Where one tested variable is text and a statement is tested on a sample of its
#: rows, a group of which the sample is expected to take fewer rows than this is
#: tested on all of its rows (see ``_sample``).
_FLOOR_ROWS = 50
#: The group score's variance is accumulated over chunks of at most this many rows.
_CHUNK_ROWS = 10000
#: A direction of a tested variable's residuals counts only above this fraction
#: of the variable's own spread: below it the variables held equal determine it.
_DETERMINED = 1e-10
#: Where fewer rows than this are expected in a combination of the categories of
#: both tested variables, or a comparison's kurtosis exceeds one over this (as
#: few carrying rows give), the chi-square is not trusted (Cochran's rule).
_MIN_EXPECTED = 5
#: Where one row carries more than this share of a statement's statistic (half
#: of its score: the statistic is the square of the score), its p-value is at
#: least that of the other rows (see ``_judge_without_one_row``).
_ONE_ROW = 0.75
#: A number with one value farther from the median of its residuals than a
#: normal sample of as many rows reaches with this chance is carried by few rows
#: (see ``_outlying``), its bound Student's t with at least this many degrees of freedom.
_OUTLIER = 0.05
_OUTLIER_FREEDOM = 30
#: The rows examined for that where the statistic has more than one direction.
_GUARD_ROWS = 5
#: Where the normal scores of a number's ranks leave the score that few rows
#: carried with a kurtosis of at most this (as about 150 rows of a rare group
#: give: 0.0185 at 10000 rows, 0.02 at 1e6), its chi-square stands in for the
#: draws (see ``_rank_chi_square``).
_RANK_KURTOSIS = 0.02
#: Rearrangements behind a p-value from rearranging rows: the first stage, and
#: all of them when the first stage gives 0.05 or less.
_REARRANGEMENTS = (999, 4999)
#: The Huber fit of a number that few rows carry: its tuning constant (in
#: robust standard deviations) and its most reweightings (see ``_robust_residual``).
_HUBER = 1.345
_HUBER_STEPS = 20
#: At most this many in all where Holm's threshold needs more (see ``_rearranged``),
#: and at most this many rows times draws; up to ``_ROW_DRAWS_UNDECIDED`` where
#: fewer would leave a p-value at or below the level unable to reach Holm's threshold.
_MOST_REARRANGEMENTS = 199999
_ROW_DRAWS = 1_000_000_000
_ROW_DRAWS_UNDECIDED = 10_000_000_000
#: Mixed into the seed of the draws, which is taken from the observed statistic:
#: the same data give the same p-value, and other data other draws.
_SEED = 0
#: A data-chosen step of a held number needs at least this many rows on each side.
_SPLIT_ROWS = 20
#: A number whose size (the larger of its spread, ``_spread``, and the magnitude of its median) lies
#: outside 2^-_SPREAD_BITS to 2^_SPREAD_BITS is scaled by a power of two first (see ``_in_range``).
_SPREAD_BITS = 10
#: A value of a number farther from the column's median than this many times its spread (``_spread``,
#: see ``_far_bound``) is left out of every test that uses the column, as an empty cell is, where at
#: most ``_FAR_ROWS`` values of the column, or ``_FAR_SHARE`` of them where that is more, are so far;
#: where more are, every statement that uses the column is not tested.
_FAR = 2.0**26
_FAR_ROWS = 5
_FAR_SHARE = 0.001
#: A level of ``_far_bound`` after the first gives no bound where its spread is at most 2^-_ROUNDING_BITS
#: of the magnitude of its median: such a spread is float rounding of one value, not a spread of values.
_ROUNDING_BITS = 40
#: The bounds of ``_far_bound``: each a median and the distance from it beyond which a value is far.
_Bounds = Tuple[Tuple[float, float], ...]


@dataclass
class IndependenceTest:
    x: str
    y: str
    given: List[str]
    state: str  # consistent | contradicted | not_tested
    n: int = 0
    #: Signed, when both tested variables are one column (a number, or text with
    #: two groups: positive means its second group in sorted order has the higher
    #: value); None when a tested text column has three or more groups.
    partial_correlation: Optional[float] = None
    p_value: Optional[float] = None
    p_value_holm: Optional[float] = None
    reason: str = ""
    #: How the conditioning variables were accounted for: "none" (there are
    #: none), "flexible", "cubic" or "linear" (see ``_adjustment``).
    adjustment: str = ""
    #: Which test ran: "gcm" (both tested variables are numbers or yes/no
    #: columns; where few rows carry two numbers, on the normal scores of
    #: their Huber residuals; a result kept from before this module's 2026-11
    #: change can hold "fisher_z", which no longer runs), "group_score" (a
    #: tested variable is stored as text),
    #: "permutation" (only text is held equal, or nothing, and either both
    #: tested variables take two values or few rows carry the statement: the
    #: p-value of rearranging the rows within the groups held equal, the exact
    #: count for two variables of two values each, else from 999 to 199999
    #: rearrangements), "randomization" (a number held equal, and few rows
    #: carry a group or a 0/1 value against a number: the p-value of drawing
    #: each row's group or value from its fitted shares, as many times) or
    #: "rank_score" (few rows carry a group or a 0/1 value against a number,
    #: but the normal scores of the number's ranks leave the score near
    #: normal: the chi-square of the statistic those draws would test).
    test: str = ""
    #: The strength of the link on a 0 to 1 scale: |partial correlation| for
    #: the covariance measure; for the group score sqrt((T - df) / (n min(qx,
    #: qy))), 0 when T is below df and at most 1, which takes out what chance
    #: alone adds (see ``_group_score``). Where the number enters by the
    #: normal scores of its ranks (drawn groups, rearranged rows), both come
    #: from those scores; a rearranged count or table keeps the strength of
    #: the test it stands in for. A statement tested on a sample with rows
    #: added for small groups takes the strength and signed correlation that
    #: all the rows the sample is drawn from would give, estimated with each
    #: row of the sample standing for as many rows as the sample's share
    #: leaves; its signed correlation keeps the sign of its test (see
    #: ``_weighted_strength``).
    strength: Optional[float] = None
    #: For each tested text column, the groups compared, sorted, the first being
    #: the reference. Only groups of at least 30 rows. No label of a column held
    #: equal is ever written here.
    groups: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class GraphTestResult:
    tests: List[IndependenceTest] = field(default_factory=list)
    alpha: float = 0.05
    n_rows: int = 0
    #: An identifier the readers of a result already know (it says the
    #: adjustment is flexible and the p-values Holm-adjusted); each statement's
    #: own test is in ``IndependenceTest.test``. It still names Fisher's z,
    #: which no longer runs: readers tell results of this test from those of
    #: the linear one before it by this exact value, so a new one would read
    #: every new result as one from an earlier version.
    method: str = "partial_correlation_flexible_adjustment_fisher_z_holm"
    assumptions: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def counts(self) -> Dict[str, int]:
        out = {"consistent": 0, "contradicted": 0, "not_tested": 0}
        for t in self.tests:
            out[t.state] = out.get(t.state, 0) + 1
        return out

    def to_dict(self) -> Dict[str, Any]:
        # JSON boundary: an unmeasured number is written as None, its key kept (FU-06).
        return _null_for_json(self._raw_dict())

    def _raw_dict(self) -> Dict[str, Any]:
        # NaN kept on purpose: the causal task handler's ``_ok`` nulls each
        # non-finite number AND names it in ``unmeasured_fields``, which it can
        # only do while the NaN is still there to be found.
        d = asdict(self)
        d["counts"] = self.counts()
        return d


def implied_independencies(graph, observed: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """The local Markov statements between measured nodes of a networkx DiGraph.

    Each measured node v whose parents are all measured gives, for every
    measured non-descendant w that is not a parent, the statement
    v independent of w given parents(v), kept when the graph d-separates them
    (it always does for a DAG; the check guards a graph with a hidden node).
    Each unordered pair appears once.

    A graph with a cycle is refused (``ValueError``), as check_graph_against_data
    refuses it: it returned [] for some cycles, the answer of a DAG that implies
    nothing, and raised NetworkXError for others (G2-05 audit, 2026-12-01).
    """
    import networkx as nx

    if not graph.is_directed():
        # Said as what it is (G2-R audit, 2026-12-01): an undirected graph was
        # refused with the cycle message, which names a defect it does not have.
        raise ValueError(
            "The graph is not a directed graph, so it states no causal directions and "
            "implies no independencies: it is not a causal DAG. Nothing was derived."
        )
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError(
            "The graph has a cycle, so its implied independencies are undefined: it is "
            "not a causal DAG. Nothing was derived."
        )
    measured = set(map(str, observed)) if observed is not None else {str(n) for n in graph.nodes()}
    nodes = [str(n) for n in graph.nodes()]
    out: List[Dict[str, Any]] = []
    seen = set()
    d_sep = getattr(nx, "is_d_separator", None) or getattr(nx, "d_separated")
    for v in sorted(nodes):
        if v not in measured:
            continue
        parents = sorted(str(p) for p in graph.predecessors(v))
        if any(p not in measured for p in parents):
            continue
        desc = {str(d) for d in nx.descendants(graph, v)}
        for w in sorted(nodes):
            if w == v or w not in measured or w in desc or w in parents:
                continue
            key = tuple(sorted((v, w)))
            if key in seen:
                continue
            if not d_sep(graph, {v}, {w}, set(parents)):
                continue
            seen.add(key)
            out.append({"x": v, "y": w, "given": parents})
    return out


def _adjustment(
    Z: np.ndarray,
    groups: Sequence[np.ndarray] = (),
    dropped: Optional[List[Tuple[int, int]]] = None,
    combined: Optional[np.ndarray] = None,
    saturated: Optional[List[int]] = None,
    unvalued: Optional[List[int]] = None,
    bounded: Optional[List[bool]] = None,
    combined_rows: int = _ROWS_PER_TERM,
    intercept: bool = False,
) -> tuple[np.ndarray, str]:
    """The terms the conditioning variables are accounted for with, and their name.

    "flexible": every conditioning variable with more than two values enters
    with itself, its square, its cube and steps at its quantiles, and the
    variables enter with their pairwise products, so a curved or stepped
    relation with one of them, or one that depends on two of them together, is
    removed from both tested variables before they are compared. A variable
    with two values needs only itself: a straight line through two points is
    exact, as the square and the cube are through three or four. One of
    ``_FEW_VALUES`` to ``_STEPS + 1`` values enters with itself and a step at
    each value between its lowest and its highest, which together follow
    every pattern over its values, in place of its square, cube and steps:
    with only the cubic terms, two numbers that both followed a pattern over
    the ten values of a held level read 0.97 of correct graphs as
    contradicted at 0.05 at 10000 rows. One of ``_STEPS + 2`` to
    ``_MANY_VALUES`` values enters so too where the rows carry that beside
    the other terms, else with its square, cube and quantile steps: fewer
    steps than values do not follow a pattern over them (20 values on 1000
    rows, both tested numbers following a pattern of SD 0.3: 0.093 at 0.05
    in the ninth check). "cubic" drops the quantile steps and gives each
    number of ``_FEW_VALUES`` to ``_MANY_VALUES`` values its steps at its
    values as far as the rows carry them, the numbers of fewest values first
    (until this change all of them or none: six held numbers of 10 values on
    600 rows, both following a pattern of the first, read 0.37 at 0.05);
    "linear" keeps only the variables themselves. Each is chosen when the
    rows do not carry the richer one (``_ROWS_PER_TERM`` rows per term) or
    it would pass ``_ROW_TERMS`` rows times terms (two text columns of 10
    groups held by their combinations beside eight held numbers did not
    finish within 16 GB in the ninth check); then the quantile steps are as
    many as fit, at least ``_STEPS``. After the tenth check the flexible
    level took fewer, down to one, where the rows carried ``_STEPS`` but the
    limit did not; few steps read a curve both tested variables follow as a
    contradiction about as often as the cubic level (1, 3 and 7 steps:
    0.99, 1.00 and 0.825 of correct graphs at 0.05 in the eleventh check),
    and since no statement is tested on more than ``_SAMPLE_ROWS`` rows
    the limit turns 9 steps away beside the combinations of two text
    columns of 20 groups only with more than 125 held numbers (158 without
    text), so the cubic level takes their place again. The caller checked
    that every column varies. The numbers
    that the terms follow at every value (two values; three or four above
    "linear"; those entered by their values), as indices, are appended to
    ``saturated`` where it is given: a data-chosen step of such a number
    would add nothing. Those of ``_FEW_VALUES`` to ``_MANY_VALUES`` values
    that do not enter by their values above "linear" are appended to
    ``unvalued``, and True to ``bounded`` where the limit of rows times
    terms, not the rows, turned a richer form away.

    The products are those of every pair of variables, however many are held
    equal, the cheapest pairs first, at most ``_MAX_INTERACTION_TERMS``
    columns in all, of the numbers themselves (scaled) and the 0/1 columns
    of the ``groups``, not of squares, cubes or steps. Where the rows carry
    the cubic terms but not with every product, the cubic level keeps the
    pairs the rows carry, in that order, none if no pair fits: until this
    change it then fell to "linear", and a held number lost its square and
    cube although the rows carried them (one number and a 20-group text on
    700 rows, both tested numbers following 0.3 (w^2 - 1): 0.97 of correct
    graphs contradicted at 0.05). "linear" takes no product. The pairs left
    out, as indices into the variables (the numbers, then the ``groups``),
    are appended to ``dropped`` where it is given, so that the result can say
    which joint relations were not adjusted for. Until this module's 2026-11
    change a pair that needed more than 19 product columns, or any pair where
    more than five variables were held equal, got none whatever the rows: two
    text columns of 6 and 5 groups whose cells both tested numbers follow
    read 0.69 of correct graphs as contradicted at 0.05 at 10000 rows, six
    held numbers 0.53 at 3000.

    ``combined``, where given, is one 0/1 block of the combinations of the
    groups of every text column held equal (see ``_test_by_group``), or
    each row's combination as a code 0 to C - 1 (``_block_columns``), which
    spares a dense copy of the block. It takes the place of the ``groups``
    among the terms at every level, and the products of two text columns,
    in its span, are not formed; the ``groups`` still enter the products
    with the numbers. Each of its columns takes ``combined_rows`` rows.
    The terms are written into one column-ordered array, after a column of
    ones where ``intercept`` is set, ready for ``_basis`` to work on in
    place.

    The steps are ``_STEPS`` at the deciles below 858 rows and about n^(1/3)
    from there (10 at 1000 rows, 14 at 3000, 22 at 10000, at most
    ``_MAX_STEPS``), where the rows carry them. A fixed number of terms leaves
    a fixed misfit of each tested variable where both follow the same curve or
    step of a held variable; their product summed over n rows grows like n
    while its noise grows like sqrt(n), so a correct graph read as
    contradicted more often the more rows (a step at the 75th percentile on
    both sides, 0.26 at 0.05 at 10000 rows with 9 steps). n^(1/3) steps make
    the product of the two misfits of a smooth curve vanish faster than
    1 / sqrt(n) (Shah and Peters 2020, their rate condition); for a jump
    that falls between two steps it only shrinks.

    ``groups`` holds one 0/1 block per text column held equal (one column per
    group except the first). A block enters at every level, which
    accounts for its column exactly, and takes part in the pairwise products
    as ONE variable, each of its columns times each column of the other
    factor (numbers scaled, 0/1 columns as they are), so the products are
    still counted by variable. With no ``groups`` every operation is the one
    for numbers alone, in the same order.
    """
    n, k = Z.shape
    if k == 0 and not groups and combined is None:
        return (np.ones((n, 1), order="F") if intercept else Z), "none"
    spread = [Z[:, j].std(ddof=0) for j in range(k)]
    scaled = [(Z[:, j] - Z[:, j].mean()) / spread[j] for j in range(k)]
    many_valued = [len(np.unique(Z[:, j])) for j in range(k)]
    few = [_FEW_VALUES <= many_valued[j] <= _MANY_VALUES for j in range(k)]
    factors = [[scaled[j]] for j in range(k)] + [
        [g[:, i] for i in range(g.shape[1])] for g in groups
    ]
    variables = len(factors)
    # Every pair, the cheapest first, within the cap on product columns; two text
    # columns that enter by their combinations need no product.
    pairs = sorted(
        (
            (len(factors[a]) * len(factors[b]), a, b)
            for a in range(variables)
            for b in range(a + 1, variables)
            if combined is None or a < k
        )
    )
    within: List[Tuple[int, int]] = []
    capped: List[Tuple[int, int]] = []
    used = 0
    for size, a, b in pairs:
        if used + size <= _MAX_INTERACTION_TERMS:
            within.append((a, b))
            used += size
        else:
            capped.append((a, b))
    blocks = list(groups) if combined is None else [combined]
    fixed = sum(_block_width(g) for g in blocks)
    # The columns besides the blocks that the rows carry, and that the limit of
    # rows times terms leaves; a column of combinations takes ``combined_rows``.
    by_rows = (
        n - (combined_rows if combined is not None else _ROWS_PER_TERM) * fixed
    ) // _ROWS_PER_TERM
    room = min(by_rows, _ROW_TERMS // n - fixed)
    limited = False

    def fits(count: int) -> bool:
        nonlocal limited
        if count <= room:
            return True
        # Turned away by the limit of rows times terms, not by the rows.
        limited = limited or count <= by_rows
        return False

    cut_at: Dict[Tuple[int, int], List[float]] = {}

    def edges(j: int, steps: int) -> List[float]:
        """The quantile steps of number j that split its rows."""
        if (j, steps) not in cut_at:
            at = np.unique(np.quantile(Z[:, j], np.linspace(0.0, 1.0, steps + 2)[1:-1]))
            cut_at[j, steps] = [float(e) for e in at if 0 < int((Z[:, j] > e).sum()) < n]
        return cut_at[j, steps]

    # Each number's form: "self" (itself), "cubic" (with its square and cube),
    # "values" (with a step at each value between its lowest and its highest:
    # every pattern over its values) or "stepped" (cubic, and steps at its quantiles).
    def width(kinds: Sequence[str], steps: int) -> int:
        sizes = {"self": 1, "cubic": 3}
        return sum(
            sizes[kind]
            if kind in sizes
            else many_valued[j] - 1
            if kind == "values"
            else 3 + len(edges(j, steps))
            for j, kind in enumerate(kinds)
        )

    def build(
        kinds: Sequence[str], steps: int, chosen: Sequence[Tuple[int, int]] = ()
    ) -> np.ndarray:
        """The terms of ``kinds`` and the products of the ``chosen`` pairs, written in place
        into one column-ordered array, the intercept first where it is asked for (built as a
        list of columns, stacked, and stacked again beside the intercept, they took two
        copies of the terms at once)."""
        size = int(intercept) + width(kinds, steps) + fixed
        size += sum(len(factors[a]) * len(factors[b]) for a, b in chosen)
        out = np.empty((n, size), order="F")
        c = 0
        if intercept:
            out[:, 0] = 1.0
            c = 1
        for j, kind in enumerate(kinds):
            out[:, c] = Z[:, j]
            c += 1
            if kind == "values":
                for edge in np.unique(Z[:, j])[1:-1]:
                    out[:, c] = Z[:, j] > edge
                    c += 1
            elif kind != "self":
                out[:, c] = scaled[j] ** 2
                out[:, c + 1] = scaled[j] ** 3
                c += 2
                if kind == "stepped":
                    for edge in edges(j, steps):
                        out[:, c] = Z[:, j] > edge
                        c += 1
        for g in blocks:
            for column in _block_columns(g):
                out[:, c] = column
                c += 1
        for a, b in chosen:
            for fa in factors[a]:
                for fb in factors[b]:
                    np.multiply(fa, fb, out=out[:, c])
                    c += 1
        return out

    def by_values(kinds: List[str], steps: int, extra: int, candidates: Sequence[str]) -> List[str]:
        """``kinds`` with each number of ``_FEW_VALUES`` to ``_MANY_VALUES`` values whose form is a candidate by its values where the rows carry that, the fewest values first."""
        for j in sorted(
            (j for j in range(k) if few[j] and kinds[j] in candidates),
            key=lambda j: (many_valued[j], j),
        ):
            trial = kinds[:j] + ["values"] + kinds[j + 1 :]
            if fits(width(trial, steps) + extra):
                kinds = trial
        return kinds

    def done(
        terms: np.ndarray,
        level: str,
        left_out: Sequence[Tuple[int, int]],
        kinds: Sequence[str],
    ):
        if dropped is not None:
            dropped.extend(sorted(left_out))
        if saturated is not None:
            saturated.extend(
                j
                for j in range(k)
                if many_valued[j] <= 2
                or (level != "linear" and (many_valued[j] < _FEW_VALUES or kinds[j] == "values"))
            )
        if unvalued is not None and level != "linear":
            unvalued.extend(j for j in range(k) if few[j] and kinds[j] != "values")
        if bounded is not None and limited:
            bounded.append(True)
        return terms, level

    count = sum(len(factors[a]) * len(factors[b]) for a, b in within)
    # The flexible level: a number of up to _STEPS + 1 values by its values, one of more
    # with its square, its cube and steps at its quantiles, every product within the cap.
    kinds = [
        "self"
        if many_valued[j] <= 2
        else "cubic"
        if many_valued[j] < _FEW_VALUES
        else "values"
        if many_valued[j] <= _STEPS + 1
        else "stepped"
        for j in range(k)
    ]
    if fits(width(kinds, _STEPS) + count):
        # Then by their values where the rows carry that, and as many steps as fit, up to
        # about n^(1/3).
        kinds = by_values(kinds, _STEPS, count, ("stepped",))
        more = min(_MAX_STEPS, int(round(n ** (1.0 / 3.0))))
        stepped = [j for j in range(k) if kinds[j] == "stepped"]
        options = [_STEPS]
        if stepped and more > _STEPS:
            unstepped = width(["cubic" if kind == "stepped" else kind for kind in kinds], 0) + count
            options = sorted(
                {more, min(more, max(_STEPS, (room - unstepped) // len(stepped))), _STEPS}
            )[::-1]
        steps = next(s for s in options if fits(width(kinds, s) + count))
        return done(build(kinds, steps, within), "flexible", capped, kinds)
    kinds = ["self" if many_valued[j] <= 2 else "cubic" for j in range(k)]
    if fits(width(kinds, 0)):
        # The cubic level: the numbers by their values as far as the rows carry that, then
        # the products of as many pairs as the rows carry, perhaps none.
        kinds = by_values(kinds, 0, 0, ("cubic",))
        carried: List[Tuple[int, int]] = []
        total = width(kinds, 0)
        for a, b in within:
            size = len(factors[a]) * len(factors[b])
            if fits(total + size):
                carried.append((a, b))
                total += size
        rest = [p for p in within if p not in carried]
        # Without a number of more than two values the cubic terms are the linear ones.
        plain = not carried and all(many_valued[j] <= 2 for j in range(k))
        return done(
            build(kinds, 0, carried),
            "linear" if plain else "cubic",
            [*rest, *capped],
            kinds,
        )
    kinds = ["self"] * k
    return done(build(kinds, 0), "linear", [(a, b) for _, a, b in pairs], kinds)


def _block_width(block: np.ndarray) -> int:
    """The 0/1 columns of a block of groups: its columns, or, given as the group codes 0 to G - 1 of each row, G - 1."""
    return int(block.shape[1]) if block.ndim == 2 else int(block.max(initial=0))


def _block_columns(block: np.ndarray):
    """The 0/1 columns of a block of groups one at a time (for codes, one per group except the first)."""
    if block.ndim == 2:
        return (block[:, i] for i in range(block.shape[1]))
    return (block == i for i in range(1, int(block.max(initial=0)) + 1))


def _normal_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _is_text(s: pd.Series) -> bool:
    """A column of words or categories, compared by its groups and never as a quantity.

    Object, string (pandas 3 reads text as ``str``) and categorical columns are
    text; numbers and yes/no columns are not.
    """
    return (
        isinstance(s.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(s.dtype)
        or pd.api.types.is_string_dtype(s.dtype)
    )


def _codes(labels: pd.Series, groups: List[str]) -> np.ndarray:
    """The group of each row as 0 to len(groups) - 1, in the order of ``groups``."""
    return np.asarray(pd.Categorical(labels, categories=groups).codes, dtype=np.intp)


def _indicators(codes: np.ndarray, size: int) -> np.ndarray:
    """One 0/1 column per group except the first, the reference."""
    return (codes[:, None] == np.arange(1, size)[None, :]).astype(float)


def _two_values(v: np.ndarray) -> Optional[Tuple[float, float]]:
    """The two values of a variable that takes exactly two, the smaller first; else None."""
    lo, hi = float(v.min()), float(v.max())
    if lo == hi or not bool(np.all((v == lo) | (v == hi))):
        return None
    return lo, hi


def _rate(fitted: np.ndarray, pair: Tuple[float, float]) -> np.ndarray:
    """Each row's fitted chance of the larger of the two values, clipped to [0, 1] as the shares are."""
    return np.clip((fitted - pair[0]) / (pair[1] - pair[0]), 0.0, 1.0)


def _rarer(values: np.ndarray, size: int) -> np.ndarray:
    """Where a variable of two values (a two-group text column's codes, or a number) takes its rarer one."""
    if size:
        return values == int(np.argmin(np.bincount(values, minlength=size)))
    lo, hi = float(values.min()), float(values.max())
    return values == (hi if (values == hi).sum() <= (values == lo).sum() else lo)


def _exact_two_by_two(strata: np.ndarray, xr: np.ndarray, yr: np.ndarray) -> float:
    """The exact conditional test of two variables of two values each within strata.

    Given every margin of every stratum, the count of rows where both rarer
    values meet is a sum of independent hypergeometric counts. The p-value is
    Fisher's two-sided one: the probabilities of the totals as likely as the
    observed one or less likely, so given the margins it is below the level
    in at most the level's share of draws. The mid-p (Lancaster 1961), which
    counts the totals as likely as the observed one by half, rejected twice
    its level where one or two rows carry the count (one event in a 95-row
    group of 1000 rows has probability 0.095 and a mid-p of 0.0475), and
    never letting it fall below the observed total's own probability still
    left the size given the margins at up to 1.5 times the level (0.0744 at
    0.05 with 3000 rows, groups of 80 and 85). A total's probability below
    the smallest positive float is 0, and such totals are dropped.
    """
    dist = np.ones(1)
    low = observed = 0
    for rows in _strata_rows(strata):
        xs, ys = xr[rows], yr[rows]
        nk, mk, rk = len(rows), int(xs.sum()), int(ys.sum())
        observed += int((xs & ys).sum())
        lo, hi = max(0, mk + rk - nk), min(mk, rk)
        if hi > lo:
            pmf, lo = _carried_counts(nk, mk, rk, lo, hi)
            dist = np.convolve(dist, pmf)
        low += lo
    dist = dist / dist.sum()
    at = observed - low
    own = float(dist[at]) if 0 <= at < len(dist) else 0.0
    return min(1.0, float(dist[dist <= own * (1.0 + 1e-7)].sum()))


def _carried_counts(nk: int, mk: int, rk: int, lo: int, hi: int) -> Tuple[np.ndarray, int]:
    """One stratum's hypergeometric probabilities that a float carries (above 0), and the count of the first.

    The count's probabilities fall away from its mode on both sides, so they
    are computed in a window about the mean, 40 standard deviations wide and
    doubled until both ends are 0 or the ends of the support: the same values
    as over the whole support, which costs 1.2 s for a stratum of 50000 rows
    with both variables at one half.
    """
    from scipy import stats

    mean = mk * rk / nk
    sd = math.sqrt(mean * (1.0 - mk / nk) * (nk - rk) / max(nk - 1, 1))
    width = 40.0 * sd + 10.0
    while True:
        a, b = max(lo, int(mean - width)), min(hi, int(mean + width) + 1)
        pmf = stats.hypergeom.pmf(np.arange(a, b + 1), nk, mk, rk)
        if (a == lo or pmf[0] == 0.0) and (b == hi or pmf[-1] == 0.0):
            break
        width *= 2.0
    carried = np.flatnonzero(pmf > 0.0)
    return pmf[carried[0] : carried[-1] + 1], a + int(carried[0])


def _strata_rows(strata: np.ndarray) -> List[np.ndarray]:
    """The rows of each stratum, in their order."""
    order = np.argsort(strata, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(strata[order])) + 1)


#: The p-values of draws that stopped short of what Holm's threshold needs while
#: at or below the level, for the statement being tested (see ``_rearranged``).
_UNDECIDED: contextvars.ContextVar[Optional[List[float]]] = contextvars.ContextVar(
    "_UNDECIDED", default=None
)


def _seed(observed: float, rows: int) -> List[int]:
    """The seed of the draws: the observed statistic to 12 significant digits, the rows, and ``_SEED``.

    A fixed seed gave every data set nearly the same draws where the margins
    were alike, so their Monte Carlo error did not average out: text against
    text with nothing held equal, a 4% group against a 5% value, read 0.0018
    of correct graphs as contradicted below 0.001 in 20000 seeds, and the
    true chance of p < 0.001 at the fixed seed's threshold was 0.0017 to
    0.0023 across six margin sets. Seeded from the data, the same data still
    give the same p-value. Rounding to 12 digits keeps most last-bit
    differences of the arithmetic from changing the draws, not all: under a
    1e-15 relative change of the terms of the module's collapse test, in 2 of
    its 12 data sets on Linux the statistic moved by 6.4e-13 and 8.9e-14
    relative, its twelfth digit changed, and so did the draws.
    """
    word = int(np.float64(float(f"{observed:.12g}")).view(np.uint64))
    return [word & 0xFFFFFFFF, word >> 32, int(rows), _SEED]


def _rearranged(
    draw: Any, observed: float, alpha: float = 0.05, family: int = MAX_TESTS, rows: int = 0
) -> float:
    """The p-value of ``observed`` against draws: (1 + as large or larger) / (1 + draws).

    999 draws first; when they give 0.05 or less, 4999 in all, so a p-value
    can reach 0.0002. Where that is too coarse for Holm across the
    ``family`` statements to be tested (``family`` times 0.0002 at or above
    the level) and the 4999 give a p-value at or below the level, or their
    smallest, there are more draws: as many as make ``family`` times the
    smallest p-value half the level, at most ``_MOST_REARRANGEMENTS``, and no
    more than ``_ROW_DRAWS`` rows times draws in all (``rows`` is the number
    of rows each draw takes). Where that limit leaves a p-value at or below
    the level with ``family`` times it at or above the level, the draws go
    on up to ``_ROW_DRAWS_UNDECIDED`` rows times draws; a p-value still short
    of what Holm needs is recorded in ``_UNDECIDED``, and the statement is
    said not tested where Holm would read it consistent. The cap alone made
    a strong link unreachable: 5 groups of 4% against lognormal noise at
    20000 rows, 13 statements, alpha 0.001, read p 8.0e-5 and Holm 1.04e-3,
    consistent. The seed comes from the data (``_seed``). Stopping at a stage
    keeps the p-value valid: one at or below a stage's threshold always
    comes from the later stage.
    """
    rng = np.random.default_rng(_seed(observed, rows))
    first, total = _REARRANGEMENTS
    family = max(family, 1)

    def hits(size: int) -> int:
        return int(np.sum(draw(rng, size) >= observed * (1.0 - 1e-9)))

    found = hits(first)
    drawn = first
    p = (1 + found) / (1 + drawn)
    if p <= 0.05:
        found += hits(total - first)
        drawn = total
        p = (1 + found) / (1 + drawn)
        needed = int(math.ceil(2.0 * family / alpha)) - 1
        most = min(_MOST_REARRANGEMENTS, needed)
        if most > total and p <= max(alpha, 1.0 / (1 + total)):
            for budget in (_ROW_DRAWS, _ROW_DRAWS_UNDECIDED):
                target = min(most, budget // rows) if rows else most
                if target > drawn:
                    found += hits(target - drawn)
                    drawn = target
                    p = (1 + found) / (1 + drawn)
                if drawn >= most or not (p <= alpha <= p * family):
                    break
        if drawn < needed and p <= alpha <= p * family:
            undecided = _UNDECIDED.get()
            if undecided is not None:
                undecided.append(float(p))
    return float(p)


@dataclass
class _Resampled:
    """A p-value from draws, the strength and signed correlation of the statistic it tests, and its one-row judgement.

    ``without`` holds the p-value of the other rows, drawn the same way
    without the row that carries most of the statistic, and that row's share
    of it; where the p-value is not below the level, or the share is
    ``_ONE_ROW`` or less, the other rows are not drawn and the p-value stands in for theirs.
    ``drawn`` is False where the p-value is the chi-square of the statistic
    instead (see ``_rank_chi_square``). ``ranked`` holds the number's
    residual whose ranks the scores were read from, for every row.
    """

    p: float
    strength: float = 0.0
    correlation: Optional[float] = None
    without: Tuple[float, float] = (1.0, 0.0)
    drawn: bool = True
    ranked: Optional[np.ndarray] = None


def _strength_of(share: float) -> float:
    """The square root of ``share`` clipped to [0, 1], or NaN where it is NaN.

    Until the sixteenth check the clip was ``max(0.0, share)``, which is 0.0
    for NaN in Python, so a strength that is not a number read 0 and the
    guard of ``check_graph_against_data`` could not catch it.
    """
    return math.nan if math.isnan(share) else math.sqrt(min(1.0, max(0.0, share)))


def _weighted_rank_scores(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The normal scores of the weighted mid-ranks of ``values``: Phi^-1 of each value's place in the weighted distribution.

    A value's place is the weight of the values below it and half its own,
    over the weight of all, ties at their weighted mean; with equal weights
    it is ``_rank_scores``.
    """
    from scipy import stats

    order = np.argsort(values, kind="stable")
    ordered = weights[order]
    cumulative = np.cumsum(ordered)
    place = (cumulative - ordered / 2.0) / cumulative[-1]
    _, tie = np.unique(values[order], return_inverse=True)
    place = (np.bincount(tie, place * ordered) / np.bincount(tie, ordered))[tie]
    scores = np.empty(len(values))
    scores[order] = stats.norm.ppf(place)
    return scores


def _weighted_strength(
    t: IndependenceTest,
    Q: np.ndarray,
    codes: np.ndarray,
    groups: int,
    number: np.ndarray,
    weights: np.ndarray,
    ranked: Optional[np.ndarray],
    eligible: int,
) -> None:
    """The strength and signed correlation of a statement tested with rows added for small groups, as all its rows would give them.

    The test's rows hold every row of the groups the rows were added for
    and a random sample of the others; ``weights`` holds 1 for the former
    and the rows each of the latter stands for (the rows the sample is
    drawn from over the sample's), so that a sum over the test's rows
    weighted by them estimates the sum over all ``eligible`` rows (Horvitz
    and Thompson 1952). The text column's 0/1 columns (``codes``, of
    ``groups`` groups) and the number are fitted on the test's basis Q by
    least squares weighted so, the fitted shares clipped to [0, 1] and
    divided by their sum; where the test read the number by the normal
    scores of its ranks, the residual it ranked (``ranked``) enters by the
    normal scores of its weighted ranks (``_weighted_rank_scores``). With
    E the residuals of the 0/1 columns, e the number's, V_i = diag(P_i) -
    P_i P_i' and w_i the weights, s = sum w_i E_i e_i, S = sum w_i V_i
    e_i^2 and T = s' S^+ s over its df directions estimate the statistic
    all the rows give; the sampling adds about c = tr(S^+ sum w_i (w_i -
    1) y_i y_i') to it, y_i = E_i e_i, the Horvitz and Thompson variance of
    s, so the strength is sqrt((T - df - c) / eligible), 0 below 0 and at
    most 1, as all the rows' is sqrt((T - df) / rows). With two groups the
    signed correlation is the weighted correlation of E and e, with its own
    sign. Until the sixteenth check it took the sign of the test's own, and
    where a small group's effect reverses across a held text column and the
    sample keeps few of the other rows in the stratum where the group is
    dense, the test weighs that stratum far less than all the rows do: the
    published value had about all the rows' size with the opposite sign (a
    group of 2400 rows of 1e5, 2000 of them in a stratum of 3000, shifted +5
    there and -0.5 elsewhere, a sample of 2000: in 100 of 100 data sets; on
    1e7 rows -0.0222 where all the rows give +0.0274). Where the test reads
    the ranks and all the rows the raw scores, the estimate lies below its
    target, the correlation of all the rows' ranks, which has the sign of
    their raw one, and that bias turns the sign: a 240-row group of 1e5
    rows, 150 of them in a stratum of 200, shifted +10 there and -1.5
    elsewhere, a sample of 20000, read the sign opposite to all the rows' in
    17 of 73 data sets (in 72 with the test's sign), at most 0.0162 in size
    where all the rows give 0.0120 to 0.0638; in the 33 of 73 whose test
    read ranks, all the rows' rank correlation was positive (median 0.0085)
    and the estimate lay a mean 0.0086 below it (SD 0.0075). The cause of
    that bias is not known.

    Along a large group the sample alone carries the estimate, so the
    sampling adds noise of about 1 / f - 1 to T in each such direction (f
    the sample's share), a fixed amount that a link of strength s outweighs
    once the rows times s^2 exceed it: on 1e7 rows a link of 0.0205 gives
    about 4200 against it, on 1e5 rows (with the share of 1e7) about 42,
    and there it can read 0. A link that a small group of fixed size
    carries gives about the same T on any number of rows, so its strength
    has a floor that the rows do not lower: on many more rows than the
    sample, about sqrt(sqrt(2 k) / m) with m the sample's rows and k the
    directions between large groups, 0.0027 for one direction. On 1e7 rows
    with a sample of 200000, 150-row groups, one shifted 0.6 SD, which all
    the rows put at 0.0024 to 0.0026, read 0.0013 to 0.0063 (4 data sets);
    on 1e6 rows a median of 0.0075 against all the rows' 0.0076 (20).

    Until the thirteenth check the statistic with the added rows was
    divided by the test's rows, and a link in a small group read up to
    sqrt(rows / sample) stronger (0.0678 where all of 1e7 rows give
    0.0097). From then on the strength was the larger of that of the
    sample alone and that of the test with the added rows spread over all
    the rows, from the fourteenth check with that variance read on the
    sample's own rows (``_plain_ratio``). Where the variables held equal
    place two or more small groups that differ in the other variable, that
    ratio measured how their fitted shares differ on the added rows and
    the sample's rows, not the variance it was meant to undo, and in the
    fifteenth check the strength read up to 2.33 times all the rows'
    (0.0669 against 0.0286, 1e6 rows with a sample of 20000; on 1e7 rows
    0.0416 against 0.0184), the weak-link remark lost where all the rows
    write it. The larger of two estimates also lifted a precise one by the
    other's noise, and where the test reads ranks a shifted small group's
    ranks were compressed among the test's rows (0.968 of all the rows'
    strength). Weighted, the reviewer's trial of this estimator read 0.972
    and 1.02 of all the rows' on those cases.
    """
    one = weights == 1.0
    heavy = float(weights[~one][0]) if (~one).any() else 1.0
    # Q' W Q = heavy I - (heavy - 1) Q_1' Q_1 for an orthonormal Q, Q_1 the rows that weigh 1.
    inner = heavy * np.eye(Q.shape[1]) - (heavy - 1.0) * (Q[one].T @ Q[one])

    def fitted(Y: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, Q @ np.linalg.solve(inner, Q.T @ (weights[:, None] * Y)))

    D = (codes[:, None] == np.arange(groups)[None, :]).astype(float)
    shares = fitted(D)
    E = D[:, 1:] - shares[:, 1:]
    shares = np.clip(shares, 0.0, 1.0)
    shares /= shares.sum(axis=1, keepdims=True)
    scores = number if ranked is None else _weighted_rank_scores(ranked, weights)
    e = scores - fitted(scores[:, None])[:, 0]
    s = E.T @ (weights * e)
    S = _sum_kron(shares[:, 1:], True, (np.sqrt(weights) * e)[:, None], False)
    T, df, whiten = _quadratic(S, s)
    if df == 0:
        t.strength = 0.0
        if t.partial_correlation is not None:
            t.partial_correlation = 0.0
        return
    y = E * e[:, None]
    added = float(np.trace(whiten.T @ ((y * (weights * (weights - 1.0))[:, None]).T @ y) @ whiten))
    t.strength = _strength_of((T - df - added) / eligible)
    if t.partial_correlation is not None:
        g = E[:, 0]
        norm = math.sqrt(float(g @ (weights * g)) * float(e @ (weights * e)))
        size = float(g @ (weights * e)) / norm if norm > 0.0 else 0.0
        t.partial_correlation = math.copysign(min(abs(size), 0.999999), size)


def _rank_chi_square(P: np.ndarray, e: np.ndarray, T: float, df: int) -> Optional[float]:
    """The chi-square p-value of a rank-score statistic T where its score is near normal, else None.

    ``e`` holds the scores (the normal scores of the number's ranks, as the
    draws use them) and ``P`` each row's shares of the groups the draws give
    it. Where ``_score_kurtosis`` of the score is ``_RANK_KURTOSIS`` or less,
    the draws would only reproduce the chi-square at great cost: a strong
    rearranged link of 0.5% of 1e6 rows took 110 s of draws and stayed short
    of Holm's threshold, so the statement was said not tested. The bound is
    tighter than the 1 / ``_MIN_EXPECTED`` that trusts the chi-square of a
    raw score: in twelve settings where 20 to 100 rows of a group or a 0/1
    value carried the score (10000 or 20000 correct graphs each), the
    chi-square of the ranks read 0.0015 to 0.0043 more of them as
    contradicted at 0.05 than the draws on the same data (a 2% 0/1 column
    against lognormal noise, w held equal: 0.0432 against 0.03895; a 4% group,
    nothing held: 0.0529 against 0.0499), as the heavier tails of a positive
    kurtosis would give. Where 200 or 400 rows carried it at 10000 rows, below
    the bound, the chi-square read 0.04425 and 0.05025 (4000 correct graphs
    each), the draws 0.04225 and 0.0465.
    """
    from scipy import stats

    if _score_kurtosis(P, e) > _RANK_KURTOSIS:
        return None
    return float(stats.chi2.sf(T, df))


def _batches(rows: int, size: int) -> List[int]:
    """Rearrangements per batch, so that a batch holds about two million values."""
    step = max(1, 2_000_000 // max(rows, 1))
    return [min(step, size - a) for a in range(0, size, step)]


def _rows_statistic(
    psi: np.ndarray, codes: np.ndarray, size: int, strata: np.ndarray, kept: np.ndarray
) -> Tuple[float, int, np.ndarray, List[Tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    """T = s' V^+ s of the scores ``psi`` of the ``kept`` rows against their groups, within the strata.

    s_j is the sum over group j of the stratum-centred scores (groups 2 to
    G), V their covariance under rearrangement within the strata:
    sum_k c_k' c_k / (n_k - 1) (diag(m_k) - m_k m_k' / n_k) for a stratum of
    n_k kept rows, m_k rows per group. Also returns its whitening, the blocks
    the draws rearrange, and for every row its centred score and the
    deviation of its group from the stratum's shares (0 for rows not kept),
    so that s = sum_i dev_i c_i.
    """
    n = len(psi)
    centred_all = np.zeros(n)
    dev = np.zeros((n, size - 1))
    blocks = []
    V = np.zeros((size - 1, size - 1))
    s = np.zeros(size - 1)
    for rows in _strata_rows(strata):
        rows = rows[kept[rows]]
        if len(rows) == 0:
            continue
        centred = psi[rows] - psi[rows].mean()
        counts = np.bincount(codes[rows], minlength=size)
        onehot = (codes[rows][:, None] == np.arange(1, size)[None, :]).astype(float)
        centred_all[rows] = centred
        dev[rows] = onehot - counts[1:] / len(rows)
        s += onehot.T @ centred
        order = np.argsort(codes[rows], kind="stable")
        blocks.append((centred[order], np.r_[0, np.cumsum(counts)]))
        if len(rows) > 1:
            m = counts[1:].astype(float)
            V += (
                float(centred @ centred)
                / (len(rows) - 1)
                * (np.diag(m) - np.outer(m, m) / len(rows))
            )
    T, df, whiten = _quadratic(V, s)
    return T, df, whiten, blocks, centred_all, dev


def _left_out(residual: np.ndarray, skip: Sequence[int]) -> np.ndarray:
    """The rows kept: all but ``skip`` and the one whose ``residual`` lies farthest from the median of the others."""
    kept = np.ones(len(residual), dtype=bool)
    kept[list(skip)] = False
    far = np.abs(residual - np.median(residual[kept]))
    far[~kept] = -1.0
    kept[int(np.argmax(far))] = False
    return kept


def _rearrange_rows(
    values: np.ndarray,
    codes: np.ndarray,
    size: int,
    strata: np.ndarray,
    alpha: float = 0.05,
    family: int = MAX_TESTS,
    skip: Sequence[int] = (),
    judge: bool = True,
) -> _Resampled:
    """A number against a text column's groups (or a 0/1 column) that few rows carry, its rows rearranged within the strata.

    The number enters by the normal scores of the ranks of its distance from
    its stratum's median (a robust form of the stratum means that are the
    adjustment), centred within the strata, and the row whose distance lies
    farthest from the median of all is left out, its group held as observed
    (see ``_randomized``). T is ``_rows_statistic``'s;
    its draws rearrange the scores within each stratum, or where the scores
    leave its kurtosis at ``_RANK_KURTOSIS`` or less (each row's group
    drawn from its stratum's shares) T is read against the chi-square
    (``_rank_chi_square``). The strength is
    sqrt((T - df) / n) over the rows kept, as for the group score; with two
    groups the correlation is that of the group with the scores.
    """
    residual = values.astype(float).copy()
    for rows in _strata_rows(strata):
        residual[rows] -= float(np.median(values[rows]))
    kept = _left_out(residual, skip)
    psi = _rank_scores(residual)
    T, df, whiten, blocks, centred, dev = _rows_statistic(psi, codes, size, strata, kept)
    if df == 0:
        return _Resampled(1.0)
    rows_kept = int(kept.sum())
    strength = _strength_of((T - df) / rows_kept)
    correlation: Optional[float] = None
    if size == 2:
        d = dev[kept, 0]
        correlation = float(d @ centred[kept]) / math.sqrt(
            float(d @ d) * float(centred[kept] @ centred[kept])
        )
    shares = np.zeros((len(psi), size))
    for rows in _strata_rows(strata):
        rows = rows[kept[rows]]
        if len(rows):
            shares[rows] = np.bincount(codes[rows], minlength=size) / len(rows)
    chi_square = _rank_chi_square(shares[kept], centred[kept], T, df)

    def score(matrix: np.ndarray, edges: np.ndarray) -> np.ndarray:
        sums = np.concatenate([np.zeros((matrix.shape[0], 1)), np.cumsum(matrix, axis=1)], axis=1)
        return sums[:, edges[1:]] - sums[:, edges[:-1]]

    def statistic(sums: np.ndarray) -> np.ndarray:
        u = sums[:, 1:] @ whiten
        return np.sum(u * u, axis=1)

    def draw(rng: np.random.Generator, size_: int) -> np.ndarray:
        found = []
        for b in _batches(rows_kept, size_):
            sums = np.zeros((b, size))
            for c, edges in blocks:
                sums += score(rng.permuted(np.tile(c, (b, 1)), axis=1), edges)
            found.append(statistic(sums))
        return np.concatenate(found)

    p = _rearranged(draw, T, alpha, family, rows_kept) if chi_square is None else chi_square
    result = _Resampled(p, strength, correlation, drawn=chi_square is None, ranked=residual)
    result.without = (p, 0.0)
    if judge and p < alpha:
        direction = whiten @ (whiten.T @ (dev[kept].T @ centred[kept]))
        parts = (dev * centred[:, None]) @ direction
        parts[~kept] = -np.inf
        row = int(np.argmax(parts))
        fewer = kept.copy()
        fewer[row] = False
        T_rest, df_rest, *_ = _rows_statistic(psi, codes, size, strata, fewer)
        share = 1.0 - T_rest / T if df_rest else 1.0
        if share > _ONE_ROW:
            rest = _rearrange_rows(
                values, codes, size, strata, alpha, family, (*skip, row), judge=False
            )
            result.without = (rest.p, share)
        else:
            result.without = (p, share)
    return result


def _rearrange_tables(
    xc: np.ndarray,
    gx: int,
    yc: np.ndarray,
    gy: int,
    strata: np.ndarray,
    whiten: np.ndarray,
    alpha: float = 0.05,
    family: int = MAX_TESTS,
) -> float:
    """Two variables of categories against each other, rearranged within the strata: random tables with every margin fixed.

    s is the sum over strata of each table minus its expected counts (rows 2
    to gx, columns 2 to gy), T = |whiten' s|^2.
    """
    from scipy import stats

    tables = []
    observed = np.zeros((gx, gy))
    for rows in _strata_rows(strata):
        r = np.bincount(xc[rows], minlength=gx)
        c = np.bincount(yc[rows], minlength=gy)
        expected = np.outer(r, c) / len(rows)
        np.add.at(observed, (xc[rows], yc[rows]), 1.0)
        observed -= expected
        if (r > 0).sum() > 1 and (c > 0).sum() > 1:
            tables.append((r, c, expected))

    def statistic(dev: np.ndarray) -> np.ndarray:
        u = dev[:, 1:, 1:].reshape(dev.shape[0], -1) @ whiten
        return np.sum(u * u, axis=1)

    def draw(rng: np.random.Generator, size: int) -> np.ndarray:
        dev = np.zeros((size, gx, gy))
        for r, c, expected in tables:
            rr, cc = np.flatnonzero(r), np.flatnonzero(c)
            drawn = stats.random_table(r[rr], c[cc]).rvs(size=size, random_state=rng)
            dev[np.ix_(np.arange(size), rr, cc)] += drawn
            dev -= expected[None]
        return statistic(dev)

    return _rearranged(draw, float(statistic(observed[None])[0]), alpha, family, len(xc))


def _draw_groups(
    shares: np.ndarray,
    values: np.ndarray,
    whiten: np.ndarray,
    observed: float,
    kept: np.ndarray,
    alpha: float = 0.05,
    family: int = MAX_TESTS,
) -> float:
    """A group against a number with a number held equal: each row's group drawn from its fitted shares.

    The conditional randomization test (Candes, Fan, Janson and Lv 2018).
    Under the implied independence, given the variables held equal, each
    row's group is drawn from its fitted shares P_i whatever the other
    variable: the model the group score's variance already assumes. A draw
    gives s* = sum_i (D*_i - P_i) v_i over groups 2 to G and T* = |whiten'
    s*|^2, v_i the other variable's scores divided by sqrt(1 - h_ii), so that
    the draws vary as S says (HC2). Unlike the chi-square, the draws keep the
    shape of s where few rows carry it, as rearranging rows within the groups
    held equal does, which no number held equal allows. Only the ``kept``
    rows are drawn; the others are not in s. The p-value is
    ``_rearranged``'s.
    """
    G = shares.shape[1]
    P, v = shares[kept], values[kept]
    cum = np.cumsum(P, axis=1)[:, :-1]
    centre = P[:, 1:].T @ v
    rows = len(v)

    def draw(rng: np.random.Generator, size: int) -> np.ndarray:
        out = []
        for b in _batches(rows * (G - 1), size):
            u = rng.random((b, rows))
            if G == 2:
                s = ((u > cum[:, 0]) @ v)[:, None] - centre
            else:
                codes = (u[:, :, None] > cum[None, :, :]).sum(axis=2)
                s = np.stack([(codes == j) @ v for j in range(1, G)], axis=1) - centre
            w = s @ whiten
            out.append(np.sum(w * w, axis=1))
        return np.concatenate(out)

    return _rearranged(draw, observed, alpha, family, rows * (G - 1))


def _robust_residual(values: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """What is left of ``values`` after a Huber fit on the orthonormal basis Q, by reweighted least squares.

    Rows more than ``_HUBER`` robust standard deviations (1.4826 times the
    median absolute deviation) from the fit weigh in inversely to their
    distance, so a few extreme values cannot drive the fit that the others'
    residuals are read from, as least squares lets them; at most
    ``_HUBER_STEPS`` reweightings. Where half the rows or more share one
    residual, at any reweighting, the scale is 0 or rounding (at most
    ``_COLLAPSED`` times the standard deviation of the values) and the
    least-squares residual stands. Until the eleventh check only a scale
    of exactly 0 counted: a number of three values against a 30-row group
    of 600, 529 of its rows 0 and fitted exactly, kept reweighting at a
    scale of 4.1e-16, and the ranks of residuals equal in exact arithmetic
    followed rounding (a 1e-15 relative change of the terms moved p by
    more than 0.01 in 12 of 100 data sets, by up to 0.476). One value 1e12
    times the values' spread sets that bar so high that the fit counts as
    collapsed and a contradicted statement reads consistent (500 rows: p
    0.919 where the data give 3.3e-36); no such value reaches the fit: a few
    are left out before, and a statement that reads a column with more is
    not tested (``_far_bound``). Until the sixteenth check the bar came from
    the values clipped to their 1% and 99% quantiles instead, which missed a
    collapse where that band holds only a tiny step (600 rows, 98% of them 5
    and 1.2% 5 + 1e-7: under a 1e-15 relative change of the terms, 589 to
    597 of the 600 ranks the test reads moved in 8 of 12 data sets; with the
    bar of all the values none moved in 12 of 12, on macOS and on Linux).
    """
    least = values - Q @ (Q.T @ values)
    residual = least
    collapsed = _COLLAPSED * float(np.std(values))
    for _ in range(_HUBER_STEPS):
        scale = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
        if scale <= collapsed:
            return least
        weight = np.minimum(1.0, _HUBER * scale / np.maximum(np.abs(residual), 1e-300))
        WQ = Q * weight[:, None]
        beta = np.linalg.lstsq(Q.T @ WQ, WQ.T @ values, rcond=None)[0]
        # Released before the next one is formed: two of them held two more copies of Q.
        del WQ
        moved = values - Q @ beta
        done = float(np.max(np.abs(moved - residual))) <= 1e-9 * scale
        residual = moved
        if done:
            break
    return residual


def _rank_scores(values: np.ndarray) -> np.ndarray:
    """The normal scores of the ranks of ``values`` (van der Waerden): Phi^-1((rank - 1/2) / n), ties at their mean rank."""
    from scipy import stats

    return cast(np.ndarray, stats.norm.ppf((stats.rankdata(values) - 0.5) / len(values)))


def _randomized(
    shares: np.ndarray,
    Et: np.ndarray,
    Pt: np.ndarray,
    number: np.ndarray,
    Q: np.ndarray,
    lever: np.ndarray,
    alpha: float,
    family: int = MAX_TESTS,
    skip: Sequence[int] = (),
    judge: bool = True,
) -> _Resampled:
    """A group (or a 0/1 value) against a number that few rows carry, with a number held equal.

    The number enters by the normal scores of the ranks of its residual from
    a Huber fit on the adjustment (``_robust_residual``), the adjustment then
    taken out of the scores (psi). Ranking the least-squares residual let a
    few extreme values drive the fit the scores were read from (a 35-row
    group of 1000 raised by a quarter of the noise IQR, lognormal(2) noise:
    found in 0.282 of draws where a rank analysis of covariance found 0.865);
    ranking the number itself before the adjustment lost the link where the
    variables held equal move the number as much as the noise does. The row
    whose robust residual lies farthest from the median is left out, its
    group held as observed, so one extreme value, a data-entry error say,
    neither makes nor hides a contradiction; since that row is chosen from
    the number alone, the other rows keep their level. Over the other rows
    s = sum_i E_i psi_i for groups 2 to G (E the group side's residuals,
    ``Et``), S = sum_i (diag(P_i) - P_i P_i') psi_i^2 / (1 - h_ii) and
    T = s' S^+ s, as in the group score; the p-value is that of drawing their
    groups from their fitted shares (``_draw_groups``), or where the scores
    leave the drawn score's kurtosis at ``_RANK_KURTOSIS`` or less, T
    read against the chi-square (``_rank_chi_square``). The strength is
    sqrt((T - df) / n) over the rows kept, and with one direction the
    correlation is that of E with psi, so both describe the statistic that
    was tested. Where the p-value is below alpha, the kept row with the
    largest part of T is judged as in ``_judge_without_one_row``: the other
    rows are drawn without it where it carries more than ``_ONE_ROW`` of T.
    """
    robust = _robust_residual(number, Q)
    psi = _rank_scores(robust)
    psi = psi - Q @ (Q.T @ psi)
    kept = _left_out(robust, skip)
    values = psi * np.sqrt(lever)
    S = _sum_kron(Pt[kept], True, values[kept][:, None], False)
    s = Et[kept].T @ psi[kept]
    T, df, whiten = _quadratic(S, s)
    if df == 0:
        return _Resampled(1.0)
    rows = int(kept.sum())
    strength = _strength_of((T - df) / rows)
    correlation: Optional[float] = None
    if Et.shape[1] == 1:
        e = Et[kept, 0]
        correlation = float(e @ psi[kept]) / math.sqrt(float(e @ e) * float(psi[kept] @ psi[kept]))
    chi_square = _rank_chi_square(shares[kept], values[kept], T, df)
    p = (
        _draw_groups(shares, values, whiten, T, kept, alpha, family)
        if chi_square is None
        else chi_square
    )
    result = _Resampled(p, strength, correlation, drawn=chi_square is None, ranked=robust)
    result.without = (p, 0.0)
    if judge and p < alpha:
        parts = (Et * psi[:, None]) @ (whiten @ (whiten.T @ s))
        parts[~kept] = -np.inf
        row = int(np.argmax(parts))
        rest_S = S - lever[row] * _row_term(row, Et, Pt, psi[:, None], None)
        T_rest, df_rest, _ = _quadratic(rest_S, s - Et[row] * psi[row])
        share = 1.0 - T_rest / T if df_rest else 1.0
        if share > _ONE_ROW:
            rest = _randomized(shares, Et, Pt, number, Q, lever, alpha, family, (*skip, row), False)
            result.without = (rest.p, share)
        else:
            result.without = (p, share)
    return result


def _score_kurtosis(P: np.ndarray, e: np.ndarray) -> float:
    """The largest excess kurtosis, over the groups, of sum_i (D_ij - P_ij) e_i when each row's group is drawn from P_i.

    About one over the number of rows that carry the comparison: 1 / (n_j r)
    for a group of n_j rows against a 0/1 outcome of rate r.
    """
    v = P * (1.0 - P)
    # A share of 0 or 1 up to rounding draws nothing: its rows carry no variance.
    v = np.where(v > 1e-9, v, 0.0)
    fourth = ((v * (1.0 - 6.0 * v)) * (e**4)[:, None]).sum(axis=0)
    second = (v * (e**2)[:, None]).sum(axis=0) ** 2
    ratio = np.divide(fourth, second, out=np.zeros_like(fourth), where=second > 0)
    return float(ratio.max(initial=0.0))


def _spread_terms(
    Z: np.ndarray,
    groups: Sequence[np.ndarray] = (),
    values: Sequence[int] = (),
    intercept: bool = False,
) -> np.ndarray:
    """The terms a residual's spread is fitted on in ``_outlying``: each held number, its square and its cube, and the 0/1 blocks.

    Fewer terms than the adjustment's (no quantile steps, no products), so
    that each row's fitted spread rests on many rows. The numbers ``values``
    (indices) enter as in the adjustment, with a step at each value between
    their lowest and highest instead of their square and cube. A block may be
    given as each row's group codes (see ``_block_columns``). Written in place
    into one column-ordered array, the intercept first where it is asked for.
    """
    distinct = [np.unique(Z[:, j]) for j in range(Z.shape[1])]
    size = int(intercept) + sum(_block_width(g) for g in groups)
    size += sum(
        len(u) - 1 if j in values else 3 if len(u) > 2 else 1 for j, u in enumerate(distinct)
    )
    out = np.empty((len(Z), size), order="F")
    c = 0
    if intercept:
        out[:, 0] = 1.0
        c = 1
    for j, u in enumerate(distinct):
        v = Z[:, j]
        out[:, c] = v
        c += 1
        if j in values:
            for edge in u[1:-1]:
                out[:, c] = v > edge
                c += 1
        elif len(u) > 2:
            scaled = (v - v.mean()) / v.std(ddof=0)
            out[:, c] = scaled**2
            out[:, c + 1] = scaled**3
            c += 2
    for g in groups:
        for column in _block_columns(g):
            out[:, c] = column
            c += 1
    return out


def _outlying(e: np.ndarray, Q: np.ndarray, spread_basis: Optional[np.ndarray] = None) -> bool:
    """Whether one residual lies farther out than as many rows of normal noise reach with chance ``_OUTLIER``.

    Each residual (of the adjustment Q) is first divided by its fitted
    spread: the square root of the fit of the squared residuals on
    ``spread_basis`` (the terms of ``_spread_terms``; Q where None) without
    the row's own, at least a quarter of their mean, times sqrt(1 - h_ii) of
    Q, so that a spread the variables held equal explain, or a row's
    leverage, is not read as an outlier. The scale is then 1.4826 times the
    median absolute deviation (1.2533 times the mean absolute deviation
    where half the values or more share one). Each row's bound is the
    quantile at 1 - ``_OUTLIER`` / (2 n) of Student's t with (1 - g_ii) / g_ii
    degrees of freedom, g_ii the row's leverage in the spread's fit (the
    rows its fitted spread rests on), at least ``_OUTLIER_FREEDOM``: 3.77
    robust standard deviations at 300 rows for a spread that rests on many
    rows, 4.06 at 1000, 5.45 at 1000000, and at most 4.30 at 300 rows and
    4.73 at 1000 where it rests on few. One data-entry error of 10
    standard deviations crosses it; read by the chi-square, such an error in
    a 60-row group with a number held equal, carrying just under half of T,
    made 0.0044 of correct graphs contradicted below 0.001 in the fifth
    check. The rows are then rearranged or drawn, the number entering by its
    ranks without its most extreme value.

    The chance is 1/20, not the 1/1000 before the eighth check: one error
    just inside that bound, on the rare side, was read by the chi-square,
    and errors of 4 to 6 standard deviations in a 30- to 60-row group read
    0.0659 to 0.0678 of correct graphs as contradicted at 0.05 and 0.0154 to
    0.0164 at 0.01 (20000 or 10000 seeds each); at 1/20 0.0514 to 0.0551 and
    0.0104 to 0.0120, and 0.00105 to 0.0015 at 0.001. Clean normal data
    cross the bound more often than its chance, as the spread is estimated:
    in 0.072 to 0.212 of data sets with one to five held numbers or small
    groups (0.003 to 0.025 at 1/1000), which then take the ranks.

    With the row's own squared residual in its fitted spread (leverage times
    its square), an error inflated the spread it was divided by and hid
    itself: a 7 SD error in a 30-row group of 300, a number held equal, read
    0.0041 of correct graphs as contradicted below 0.001, and the rule found
    0.156 of such errors at 300 rows (0.963 now). Without its own row the
    fitted spread is noisier the fewer rows it rests on, and against the
    normal bound clean normal noise crossed it in 0.054 of draws at 300 rows
    with the adjustment's terms and in 0.109 with 10 groups of 10 rows held
    equal: hence the fewer terms and the t bound (0.005 and 0.027). With no
    floor on its degrees of freedom, the t bound found almost no error at
    the row of the most extreme held number, where the cubic fit's
    leverage is largest (0.015 of 8 SD errors at 1000 rows; 0.158 now).
    """
    from scipy import stats

    n = len(e)
    if n < 3:
        return False
    square = e * e
    mean = float(square.mean())
    if mean <= 0.0:
        return False
    S = Q if spread_basis is None else spread_basis
    room = np.maximum(1.0 - np.einsum("ij,ij->i", Q, Q), 1e-12)
    fitted = np.minimum(np.einsum("ij,ij->i", S, S), 1.0 - 1e-12)
    # The fit at row i without row i: (fit_i - g_ii square_i) / (1 - g_ii).
    own = (S @ (S.T @ square) - fitted * square) / (1.0 - fitted)
    spread = np.maximum(own, 0.25 * mean) * room
    z = e / np.sqrt(spread)
    centred = np.abs(z - np.median(z))
    scale = 1.4826 * float(np.median(centred))
    if scale <= 0.0:
        scale = 1.2533 * float(centred.mean())
    if scale <= 0.0:
        return False
    freedom = np.clip((1.0 - fitted) / np.maximum(fitted, 1e-12), _OUTLIER_FREEDOM, 1e9)
    return bool(np.any(centred > scale * stats.t.isf(_OUTLIER / (2.0 * n), freedom)))


def _product_kurtosis(ex: np.ndarray, ey: np.ndarray) -> float:
    """The excess kurtosis of sum_i e_x,i e_y,i when one side's residuals are drawn independently of the other's; the larger way round."""

    def one_way(a: np.ndarray, b: np.ndarray) -> float:
        m2 = float(np.mean(a * a))
        k4 = float(np.mean(a**4)) - 3.0 * m2 * m2
        den = (m2 * float(b @ b)) ** 2
        return max(0.0, k4) * float(np.sum(b**4)) / den if den > 0.0 else 0.0

    return max(one_way(ex, ey), one_way(ey, ex))


def _covariance_measure(
    t: IndependenceTest,
    x: np.ndarray,
    y: np.ndarray,
    Q: np.ndarray,
    n: int,
    strata: Optional[np.ndarray],
    alpha: float = 0.05,
    family: int = MAX_TESTS,
    base: int = 0,
    smooth: Optional[np.ndarray] = None,
) -> Optional[Tuple[float, float]]:
    """Two numbers (or yes/no columns): the generalised covariance measure.

    Shah and Peters (2020). With e_x and e_y the residuals of the
    adjustment (the orthonormal basis Q of [1, terms]), T = (sum_i e_x,i
    e_y,i)^2 / V against a chi-square with one degree of freedom. V is the
    variance of the sum under the implied independence, row by row: a yes/no
    variable contributes its fitted rate p_i (1 - p_i), clipped as the group
    shares are, a number the fit of its squared residuals on the adjustment,
    and two numbers take the average of both one-sided forms,
    ((s_x,i e_y,i^2 + e_x,i^2 s_y,i) / 2). Each row's term is divided by
    1 - h_ii, its leverage in the adjustment (HC2), which keeps the size with
    many groups held equal on few rows. So it holds when the spread of both
    numbers moves with the terms of the adjustment, and its variance does
    not collapse when few rows carry the products. Fisher's z, which this
    replaces for numbers alone, assumes one spread: with both numbers 2.5
    times as spread in one of four groups held equal, it called 0.17 of
    correct graphs contradicted at 0.05.

    Where both variables take two values and only text is held equal, the
    statement is tested by the exact conditional count; with a number held
    equal and fewer than ``_MIN_EXPECTED`` rows expected where their rarer
    values meet, it is not tested. Where few rows carry the products
    (``_product_kurtosis`` above 1 / ``_MIN_EXPECTED``, or a value beyond
    ``_outlying``'s bound), a 0/1 column against a number is a variable of
    two groups: its rows rearranged within the groups held equal
    (``_rearrange_rows``) where only text is held equal, else its values
    drawn from its fitted rate (``_randomized``). Two numbers then both
    enter by the normal scores of the ranks of their Huber residuals
    (``_robust_residual``), whatever is held equal, and take the covariance
    measure on those scores. Before, they kept the chi-square on the raw
    numbers with a number held equal and rearranged the raw products with
    text or nothing held: one 100 SD error in one of two linked numbers
    (r 0.1, 1000 rows, a number held equal) left the link found in 0.038 of
    draws where a rank analysis of covariance found 0.869, and two
    lognormal(1.5) numbers read 0.0029 of correct graphs as contradicted at
    0.05. The strength is |r| of the residuals (of the rank scores where a
    number enters by them). A number whose residual is below ``_DETERMINED``
    times its own spread is determined by the variables held equal, and the
    statement is not tested. For the chi-square and the exact count it
    returns the p-value without the row that carries most of the statistic
    and that row's share (see ``_judge_without_one_row``). The rules on few
    carrying rows read the residuals of the first ``base`` columns of Q (all
    where 0): the adjustment before the steps of ``_with_steps``, so that a
    step cannot take part of an error into a column of its own and hide it;
    ``_outlying`` fits their spread on ``smooth`` (see ``_spread_terms``).
    """
    k = Q.shape[1] - 1
    if n - k - 3 <= 0:
        t.reason = f"Only {n} complete rows for {k} adjustment terms."
        return None
    rx, ry = x - Q @ (Q.T @ x), y - Q @ (Q.T @ y)
    denom = float(np.sqrt((rx @ rx) * (ry @ ry)))
    determined = any(
        float(np.linalg.norm(r)) <= _DETERMINED * float(np.linalg.norm(v - v.mean()))
        for r, v in ((rx, x), (ry, y))
    )
    if denom == 0.0 or determined:
        t.reason = "The residuals do not vary once the conditioning variables are accounted for."
        return None
    spreads: List[Optional[np.ndarray]] = []
    rates: List[np.ndarray] = []
    for v, e in ((x, rx), (y, ry)):
        pair = _two_values(v)
        if pair is None:
            spreads.append(None)
            continue
        rate = _rate(v - e, pair)
        rates.append(rate)
        spreads.append((pair[1] - pair[0]) ** 2 * rate * (1.0 - rate))
    vx, vy = spreads
    exact: Optional[float] = None
    test = "permutation"
    drawn: Optional[_Resampled] = None
    B = Q[:, :base] if 0 < base < Q.shape[1] else Q
    bx, by = (rx, ry) if B is Q else (x - B @ (B.T @ x), y - B @ (B.T @ y))
    if len(rates) == 2:
        if strata is not None:
            exact = _exact_two_by_two(strata, _rarer(x, 0), _rarer(y, 0))
        else:
            px, py = (np.column_stack([1.0 - q, q]) for q in rates)
            if float((px.T @ py).min()) < _MIN_EXPECTED:
                t.reason = _too_few_expected(t)
                return None
    elif not rates:
        if (
            _product_kurtosis(bx, by) > 1.0 / _MIN_EXPECTED
            or _outlying(bx, B, smooth)
            or _outlying(by, B, smooth)
        ):
            # Two numbers that few rows carry: both by the normal scores of their Huber residuals.
            x, y = (_rank_scores(_robust_residual(v, Q)) for v in (x, y))
            rx, ry = x - Q @ (Q.T @ x), y - Q @ (Q.T @ y)
            denom = float(np.sqrt((rx @ rx) * (ry @ ry)))
            if denom == 0.0:
                t.reason = (
                    "The residuals do not vary once the conditioning variables are accounted for."
                )
                return None
    elif _product_kurtosis(bx, by) > 1.0 / _MIN_EXPECTED or _outlying(
        by if vx is not None else bx, B, smooth
    ):
        # A 0/1 column against a number: a variable of two groups, as in the group score.
        values01, e01, number = (x, rx, y) if vx is not None else (y, ry, x)
        pair = cast(Tuple[float, float], _two_values(values01))
        if strata is not None:
            codes = (values01 == pair[1]).astype(np.intp)
            drawn = _rearrange_rows(number, codes, 2, strata, alpha, family)
        else:
            rate = rates[0]
            shares = np.column_stack([1.0 - rate, rate])
            Et = (e01 / (pair[1] - pair[0]))[:, None]
            drawn = _randomized(
                shares, Et, rate[:, None], number, Q, _inverse_room(Q), alpha, family
            )
            test = "randomization"
        if not drawn.drawn:
            test = "rank_score"
        exact = drawn.p
    r = float(np.clip((rx @ ry) / denom, -0.999999, 0.999999))
    products = rx * ry
    total = float(products.sum())
    if vx is not None and vy is not None:
        w = vx * vy
    elif vx is not None:
        w = vx * ry * ry
    elif vy is not None:
        w = rx * rx * vy
    else:
        sx = np.maximum(Q @ (Q.T @ (rx * rx)), 0.0)
        sy = np.maximum(Q @ (Q.T @ (ry * ry)), 0.0)
        w = 0.5 * (sx * ry * ry + rx * rx * sy)
    room = 1.0 - np.einsum("ij,ij->i", Q, Q)
    w = np.divide(w, room, out=np.zeros_like(w), where=room > 1e-12)
    spread = float(w.sum())
    statistic = total * total / spread if spread > 0.0 else 0.0
    t.partial_correlation = r if drawn is None or drawn.correlation is None else drawn.correlation
    # The chi-square tail with one degree of freedom is the normal one of sqrt(T).
    t.p_value = exact if exact is not None else _normal_two_sided(math.sqrt(statistic))
    t.test = "gcm" if exact is None else test
    t.strength = abs(t.partial_correlation)
    t.state = "tested"
    if drawn is not None:
        return drawn.without
    rest = spread - w
    kept = rest > 1e-12 * spread
    left = np.divide((total - products) ** 2, rest, out=np.zeros_like(rest), where=kept)
    row = int(np.argmin(left))
    lowest = float(left[row]) if spread > 0.0 else 0.0
    share = 1.0 - lowest / statistic if statistic > 0.0 else 0.0
    if exact is None:
        return _normal_two_sided(math.sqrt(lowest)), share
    if exact >= alpha or share <= _ONE_ROW:
        return exact, share
    # The exact count of the other rows.
    keep = np.ones(n, dtype=bool)
    keep[row] = False
    assert strata is not None
    return _exact_two_by_two(strata[keep], _rarer(x, 0)[keep], _rarer(y, 0)[keep]), share


def _inverse_room(Q: np.ndarray) -> np.ndarray:
    """1 / (1 - h_ii) for each row's leverage h_ii in the adjustment basis Q (HC2), 0 where the basis fits the row exactly."""
    room = 1.0 - np.einsum("ij,ij->i", Q, Q)
    return np.divide(1.0, room, out=np.zeros_like(room), where=room > 1e-12)


def _basis(R: np.ndarray, floor: float = 0.0, overwrite: bool = False) -> np.ndarray:
    """An orthonormal basis of the columns of ``R``, without the directions ``R`` does not carry.

    A direction counts when its singular value exceeds the largest one times
    max(rows, columns) times the machine epsilon, the rule of numpy's lstsq,
    and exceeds ``floor``. The thin SVD runs in LAPACK's gesdd in place on a
    column-ordered copy of ``R``, or on ``R`` itself where ``overwrite`` is
    set and it is column-ordered (its values are then lost): numpy's SVD
    held three more copies of ``R`` at its peak, this one copy, the singular
    vectors. The directions kept are the first ones (the singular values
    come largest first), so the basis is a view of them, not a copy.
    """
    from scipy import linalg

    shape = R.shape
    if not (overwrite and R.dtype == np.float64 and R.flags.f_contiguous):
        R = np.array(R, dtype=np.float64, order="F")
    u, s, _ = linalg.svd(
        R, full_matrices=False, overwrite_a=True, check_finite=False, lapack_driver="gesdd"
    )
    del R
    if s.size == 0 or s[0] == 0.0:
        return u[:, :0]
    return u[
        :, : int(np.count_nonzero((s > s[0] * max(shape) * np.finfo(float).eps) & (s > floor)))
    ]


def _best_cut(held: np.ndarray, left: np.ndarray) -> Optional[Tuple[float, int, float]]:
    """The value of ``held`` at which a step best separates ``left``, the residual block of a tested variable.

    Over every cut between two distinct values of ``held`` with at least
    ``_SPLIT_ROWS`` rows on each side, the one that maximises
    sum_j C_j(k)^2 n / (k (n - k)), C_j(k) the sum of column j of an
    orthonormal basis of the centred block over the k rows below the cut:
    the block's R^2 on the step, which for a text column does not depend on
    its reference group or on whether two groups are coded as text or as a
    yes/no column. Returns the cut, its position in the sorted
    order (the rows below it) and its gain; None where no cut qualifies or
    nothing is left to separate.
    """
    n = len(held)
    if n < 2 * _SPLIT_ROWS:
        return None
    left = left - left.mean(axis=0)
    # An orthonormal basis of the block, so that a text column's redundant 0/1 columns count once.
    white = _basis(left)
    if white.shape[1] == 0:
        return None
    order = np.argsort(held, kind="stable")
    ordered = held[order]
    sums = np.cumsum(white[order], axis=0)[:-1]
    k = np.arange(1, n, dtype=float)
    gain = (sums * sums).sum(axis=1) * n / (k * (n - k))
    valid = (ordered[:-1] < ordered[1:]) & (k >= _SPLIT_ROWS) & (n - k >= _SPLIT_ROWS)
    if not valid.any():
        return None
    gain[~valid] = -1.0
    best = int(np.argmax(gain))
    return float(ordered[best]), best + 1, float(gain[best])


def _with_steps(
    Q: np.ndarray,
    held: Sequence[np.ndarray],
    sides: Sequence[np.ndarray],
    room: int,
    smooth: Optional[np.ndarray] = None,
    rows_room: int = 0,
    bounded: Optional[List[bool]] = None,
) -> np.ndarray:
    """The basis Q with, per held number and tested variable, the step at ``_best_cut`` of what ``smooth`` leaves of it.

    ``smooth`` is the basis of the smooth terms (``_spread_terms``: each held
    number with its square and cube, the 0/1 blocks; Q where None). Read
    against it, a jump of a tested variable stays a step across the whole
    sample, which the cut finds at once; what the quantile steps leave of it
    is only the part between two of them (one value 1 SD off from w > 0.7 at
    1000 rows: a split statistic of 0.9 against Q, under the 10 that noise
    gives, so the cut went elsewhere).

    ``sides`` holds each tested variable as a block: a number (or a 0/1
    column) as one column, text as its 0/1 columns. A number of three or
    more values is read by what Q leaves of the normal scores of its ranks,
    which keep a jump where it is, so that one extreme value cannot choose
    the cut: on its raw residual a 100 SD error picks a cut that leaves it
    with 19 other rows, and the step then moves those rows by 5 SD each; on
    the ranks of the residual, the error's pull on the fit still moved the
    cut to the top 22 rows. Quantile steps leave the
    misfit of a sharp jump that falls between two of them: where both tested
    variables follow it, the two misfits multiply into a covariance that
    grows like n while its noise grows like sqrt(n) (a jump of 1.5 SD at
    w > 1.0 on both sides read 0.19 of correct graphs as contradicted at
    0.05 at 1000 rows, 0.57 at 10000). The cut that best separates what the
    adjustment leaves of a tested variable lands on such a jump, a few rows
    off at most, and both tested variables are adjusted for every chosen
    step. Choosing it from one tested variable keeps the independence the
    graph implies: given the variables held equal, the other one is
    independent of anything computed from this one and them. At most
    ``room`` steps; the cuts of one held number at least ``_SPLIT_ROWS`` rows
    apart, the one with the larger gain kept (two cuts a few rows apart would
    give those rows a column of their own), so the steps do not depend on
    which tested variable is x; steps already in the span of Q add nothing.
    Q's own columns come first and stay as they are. Where ``rows_room``
    (the steps the rows carry) exceeds ``room`` and more steps than ``room``
    would be taken within it, True is appended to ``bounded``: the limit of
    rows times terms kept them out.
    """
    n = Q.shape[0]
    found: List[List[Tuple[float, int, float]]] = [[] for _ in held]
    B = Q if smooth is None else smooth
    for side in sides:
        if side.shape[1] == 1 and _two_values(side[:, 0]) is None:
            side = _rank_scores(side[:, 0])[:, None]
        left = side - B @ (B.T @ side)
        for j, h in enumerate(held):
            best = _best_cut(h, left)
            if best is not None:
                found[j].append(best)
    cuts: List[Tuple[int, float]] = []
    limit = max(room, rows_room)
    for j, h in enumerate(held):
        # The larger gain first, whichever tested variable it came from, so x and y are alike.
        taken: List[int] = []
        for cut, position, _ in sorted(found[j], key=lambda c: (-c[2], c[1])):
            if len(cuts) < limit and all(abs(position - p) >= _SPLIT_ROWS for p in taken):
                taken.append(position)
                cuts.append((j, cut))
    if len(cuts) > max(room, 0) and bounded is not None:
        bounded.append(True)
    # The first ``room`` of them are the ones taken within ``room`` alone.
    cuts = cuts[: max(room, 0)]
    if not cuts:
        return Q
    S = np.column_stack([(held[j] > cut).astype(float) for j, cut in cuts])
    for _ in range(2):  # twice, for orthogonality to working precision
        S = S - Q @ (Q.T @ S)
    u, s, _ = np.linalg.svd(S, full_matrices=False)
    keep = s > 1e-6 * math.sqrt(n)
    if not keep.any():
        return Q
    return np.column_stack([Q, u[:, keep]])


def _tested_side(
    values: np.ndarray, size: int, Q: np.ndarray
) -> Tuple[np.ndarray, Optional[np.ndarray], float, Optional[np.ndarray]]:
    """One tested variable: its residual block, for text its fitted shares, its own spread, and its categories' chances.

    ``size`` is 0 for a number (``values`` its values) and the number of groups
    G for text (``values`` the group codes). A number gives its residual as one
    column. Text gives the residuals of its 0/1 columns for groups 2 to G and
    each row's fitted shares of those groups: the fit of all G indicators on
    the adjustment, clipped to [0, 1] and divided by the row's sum, as one
    vector, so that nothing depends on which group is the reference. The
    spread is the norm of the same columns about their means, before the
    adjustment. The chances are each row's shares of all G groups, or for a
    number of two values its fitted chance of each (else None). A number of
    three or more values is not read as categories: its score is one mean
    difference per group, whose validity the kurtosis rule judges, not
    Cochran's rule for cell counts.
    """
    if size == 0:
        column = values[:, None]
        residual = column - Q @ (Q.T @ column)
        pair = _two_values(values)
        chances = None
        if pair is not None:
            rate = _rate(values - residual[:, 0], pair)
            chances = np.column_stack([1.0 - rate, rate])
        return residual, None, float(np.linalg.norm(column - column.mean())), chances
    D = (values[:, None] == np.arange(size)[None, :]).astype(float)
    fitted = Q @ (Q.T @ D)
    shares = _shares(Q, D, fitted)
    spread = float(np.linalg.norm(D[:, 1:] - D[:, 1:].mean(axis=0)))
    return D[:, 1:] - fitted[:, 1:], shares[:, 1:], spread, shares


def _shares(Q: np.ndarray, D: np.ndarray, fitted: Optional[np.ndarray] = None) -> np.ndarray:
    """Each row's fitted shares of the categories whose 0/1 columns are ``D``: the fit on Q, clipped to [0, 1], divided by the row's sum."""
    shares = np.clip(Q @ (Q.T @ D) if fitted is None else fitted, 0.0, 1.0)
    shares /= shares.sum(axis=1, keepdims=True)
    return shares


def _per_row(block: np.ndarray, shares: bool) -> np.ndarray:
    """Each row's matrix: diag(P_i) - P_i P_i^T for fitted shares P, else E_i E_i^T for residuals E."""
    out = block[:, :, None] * block[:, None, :]
    if shares:
        out = -out
        i = np.arange(block.shape[1])
        out[:, i, i] += block
    return out


def _sum_kron(
    left: np.ndarray, left_shares: bool, right: np.ndarray, right_shares: bool
) -> np.ndarray:
    """The sum over rows of kron(left_i, right_i), one matrix product per chunk of rows."""
    n, p = left.shape
    q = right.shape[1]
    M = np.zeros((p * p, q * q))
    for a in range(0, n, _CHUNK_ROWS):
        b = min(n, a + _CHUNK_ROWS)
        L = _per_row(left[a:b], left_shares).reshape(b - a, p * p)
        R = _per_row(right[a:b], right_shares).reshape(b - a, q * q)
        M += L.T @ R
    # M[(a, b), (c, d)] holds sum_i left_iab right_icd, which is S[(a, c), (b, d)].
    return M.reshape(p, p, q, q).transpose(0, 2, 1, 3).reshape(p * q, p * q)


def _quadratic(S: np.ndarray, s: np.ndarray) -> Tuple[float, int, np.ndarray]:
    """T = s' S^+ s over the directions S carries, their number, and ``whiten`` with S^+ = whiten whiten'."""
    w, U = np.linalg.eigh(0.5 * (S + S.T))
    directions = w > 1e-10 * max(float(w[-1]), 0.0)
    if not directions.any():
        return 0.0, 0, U[:, :0]
    whiten = U[:, directions] / np.sqrt(w[directions])
    u = whiten.T @ s
    return float(u @ u), int(directions.sum()), whiten


def _group_score(
    t: IndependenceTest,
    x: np.ndarray,
    x_groups: int,
    y: np.ndarray,
    y_groups: int,
    Q: np.ndarray,
    n: int,
    strata: Optional[np.ndarray],
    alpha: float = 0.05,
    family: int = MAX_TESTS,
    base: int = 0,
    smooth: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    eligible: int = 0,
) -> Optional[Tuple[float, float]]:
    """A tested variable stored as text: all its groups compared at once.

    Both tested variables are taken on the same adjustment basis Q (the thin
    SVD of [1, terms], with the rank rule of ``_basis``; k = rank - 1). A text column with G groups contributes the residuals of its
    0/1 columns for groups 2 to G, a number its one residual. The statistic is
    s = sum_i c_i with c_i = kron(E_X,i, E_Y,i), tested by T = s' S^+ s against
    a chi-square with df degrees of freedom, as many as S has directions
    (normally p * q).

    The variance S follows each row's fitted group shares P_i:
    V_i = diag(P_i) - P_i P_i'. Under the implied independence, given the other
    variable and the variables held equal, each row's group is drawn from its
    shares independently of the other variable, so with one text side X,
    S = sum_i kron(V_X,i, E_Y,i E_Y,i') / (1 - h_ii) is the conditional
    covariance of s. It assumes nothing about the other variable's spread.
    The fitted shares' V_i is low by 1 - h_ii, the row's leverage in the
    adjustment (exactly so for groups held equal, where h_ii is one over the
    row's group size), so each row's term is divided by it (HC2): without it,
    two groups against a number with 20 groups held equal on 60 rows rejected
    0.089 of correct graphs at 0.05 in the re-examination.
    With two text sides S is the average of both one-sided forms. Without
    anything held equal every h_ii is 1 / n and T is (n - 1) R^2 of the other
    variable on the groups (Kruskal-Wallis's H on ranks), (n - 1) / n times
    Pearson's chi-square for two text columns; with a text column held equal
    and two variables of two values, T is the Cochran-Mantel-Haenszel
    statistic.

    The chi-square needs many rows to share s. Where only text is held equal,
    or nothing, two variables of two values each (text, or a number of two
    values) are tested by the exact count (``_exact_two_by_two``). Where both
    variables take categories otherwise and fewer than ``_MIN_EXPECTED`` rows
    are expected for a combination of them, or a number's heavy tail against
    a small group gives the score a kurtosis above 1 / ``_MIN_EXPECTED``
    (``_score_kurtosis``), the p-value is that of rearranging the rows within
    the groups held equal: random tables, or rearranged rows of the number
    (``_rearrange_rows``). With a number held equal, categories with fewer than
    ``_MIN_EXPECTED`` rows expected in a combination are not tested, and a
    heavy tail against a small group takes the p-value of drawing each row's
    group from its fitted shares (``_randomized``). For the chi-square it
    returns the p-value without the row that carries most of T and that row's
    share (see ``_judge_without_one_row``). The kurtosis and outlier rules
    read the first ``base`` columns of Q (all where 0), as in
    ``_covariance_measure``.

    A residual block whose directions are all below ``_DETERMINED`` times the
    variable's own spread is determined by the variables held equal, and the
    statement is not tested. The strength is sqrt((T - df) / (n min(qx, qy))),
    0 when T is below df and at most 1, with qx and qy the directions of the
    two residual blocks: T / n would be R^2 against a number and Cramer's V
    squared between two text columns with nothing held equal, and subtracting
    df removes what chance alone adds (about df / n), so a weak link between
    many groups reads as weak.

    ``weights``, where rows were added to a sample for the small groups of
    the one tested text column, holds each row's weight (1 for those
    groups' rows, the rows each other row stands for), and ``eligible`` the
    rows the sample is drawn from: the strength and signed correlation are
    then ``_weighted_strength``'s, those all the rows would give, and the
    p-value is the test's own.
    """
    from scipy import stats

    k = Q.shape[1] - 1
    if n - k - 3 <= 0:
        t.reason = f"Only {n} complete rows for {k} adjustment terms."
        return None
    EX, PX, spread_x, chances_x = _tested_side(x, x_groups, Q)
    EY, PY, spread_y, chances_y = _tested_side(y, y_groups, Q)
    p, q = EX.shape[1], EY.shape[1]
    s = (EX.T @ EY).reshape(p * q)
    # Each row's term divided by 1 - h_ii: the residual block that multiplies the
    # shares is scaled by the square root of 1 / (1 - h_ii).
    lever = _inverse_room(Q)
    root = np.sqrt(lever)[:, None]
    if PX is not None and PY is not None:
        S = 0.5 * (_sum_kron(PX, True, EY * root, False) + _sum_kron(EX * root, False, PY, True))
    elif PX is not None:
        S = _sum_kron(PX, True, EY * root, False)
    else:
        S = _sum_kron(EX * root, False, cast(np.ndarray, PY), True)
    T, df, whiten = _quadratic(S, s)
    qx = _basis(EX, _DETERMINED * spread_x).shape[1]
    qy = _basis(EY, _DETERMINED * spread_y).shape[1]
    if df == 0 or min(qx, qy) == 0:
        t.reason = "The residuals do not vary once the conditioning variables are accounted for."
        return None
    exact: Optional[float] = None
    test = "permutation"
    drawn: Optional[_Resampled] = None
    counted: Optional[Tuple[np.ndarray, np.ndarray]] = None
    # A number of three or more values (the side that is not text), if there is one.
    number = None if x_groups and y_groups else (y if x_groups else x)
    many = number is not None and _two_values(number) is None
    sparse = (
        chances_x is not None
        and chances_y is not None
        and float((chances_x.T @ chances_y).min()) < _MIN_EXPECTED
    )
    if many:
        if x_groups:
            shares, Et, Pt, residual, codes, groups = chances_x, EX, PX, EY[:, 0], x, x_groups
        else:
            shares, Et, Pt, residual, codes, groups = chances_y, EY, PY, EX[:, 0], y, y_groups
        shares = cast(np.ndarray, shares)
        # The rules on few carrying rows read the adjustment before its data-chosen steps.
        B = Q[:, :base] if 0 < base < Q.shape[1] else Q
        rule_shares, rule_residual = shares, residual
        if B is not Q:
            rule_shares = _shares(B, (codes[:, None] == np.arange(groups)[None, :]).astype(float))
            rule_residual = cast(np.ndarray, number) - B @ (B.T @ cast(np.ndarray, number))
        ranks = _score_kurtosis(rule_shares, rule_residual) > 1.0 / _MIN_EXPECTED or _outlying(
            rule_residual, B, smooth
        )

        def by_ranks() -> _Resampled:
            # The number by the normal scores of its ranks: rows rearranged within the strata, or
            # each row's group drawn from its fitted shares where a number is held equal.
            if strata is not None:
                return _rearrange_rows(
                    cast(np.ndarray, number), codes, groups, strata, alpha, family
                )
            return _randomized(
                shares,
                Et,
                cast(np.ndarray, Pt),
                cast(np.ndarray, number),
                Q,
                lever,
                alpha,
                family,
            )

    if p == 1 and q == 1:
        ex, ey = EX[:, 0], EY[:, 0]
        correlation: Optional[float] = float(
            np.clip((ex @ ey) / math.sqrt(float(ex @ ex) * float(ey @ ey)), -0.999999, 0.999999)
        )
    else:
        correlation = None
    if sparse and strata is None:
        t.reason = _too_few_expected(t)
        return None
    if strata is not None and not many and chances_x is not None and chances_y is not None:
        xc = x if x_groups else (x == float(x.max())).astype(np.intp)
        yc = y if y_groups else (y == float(y.max())).astype(np.intp)
        if chances_x.shape[1] == 2 and chances_y.shape[1] == 2:
            counted = (_rarer(x, x_groups), _rarer(y, y_groups))
            exact = _exact_two_by_two(strata, *counted)
        elif sparse:
            exact = _rearrange_tables(
                xc, max(x_groups, 2), yc, max(y_groups, 2), strata, whiten, alpha, family
            )
    if many and ranks:
        drawn = by_ranks()
        if strata is None:
            test = "randomization"
        if not drawn.drawn:
            test = "rank_score"
        exact = drawn.p
    t.partial_correlation = correlation
    t.p_value = exact if exact is not None else float(stats.chi2.sf(T, df))
    t.test = test if exact is not None else "group_score"
    t.strength = _strength_of((T - df) / (n * min(qx, qy)))
    t.state = "tested"
    if drawn is not None:
        # The strength and the correlation of the statistic the p-value tests.
        t.strength = drawn.strength
        if p == 1 and q == 1 and drawn.correlation is not None:
            t.partial_correlation = drawn.correlation
    if weights is not None and number is not None:
        # Rows were added for small groups: the strength and correlation all the rows would give.
        text_codes, text_groups = (x, x_groups) if x_groups else (y, y_groups)
        _weighted_strength(
            t,
            Q,
            text_codes,
            text_groups,
            cast(np.ndarray, number),
            weights,
            None if drawn is None else drawn.ranked,
            eligible,
        )
    if drawn is not None:
        return drawn.without
    p_without, share, row = _without_one_row(EX, PX, EY, PY, lever, S, s, whiten, T)
    if exact is None:
        return p_without, share
    if exact >= alpha or share <= _ONE_ROW:
        return exact, share
    # The exact count or the random tables of the other rows.
    keep = np.ones(n, dtype=bool)
    keep[row] = False
    assert strata is not None
    if counted is not None:
        return _exact_two_by_two(strata[keep], counted[0][keep], counted[1][keep]), share
    return _rearrange_tables(
        xc[keep], max(x_groups, 2), yc[keep], max(y_groups, 2), strata[keep], whiten, alpha, family
    ), share


def _too_few_expected(t: IndependenceTest) -> str:
    """The reason for categories that the chi-square cannot test and no rearrangement can."""
    return (
        f"Fewer than {_MIN_EXPECTED} rows are expected in a combination of the categories of both "
        f"tested variables, so this test does not apply: {t.x}, {t.y}."
    )


def _row_term(
    i: int, EX: np.ndarray, PX: Optional[np.ndarray], EY: np.ndarray, PY: Optional[np.ndarray]
) -> np.ndarray:
    """Row i's term of S, before its division by 1 - h_ii."""
    parts: List[np.ndarray] = []
    if PX is not None:
        parts.append(np.kron(_per_row(PX[i : i + 1], True)[0], np.outer(EY[i], EY[i])))
    if PY is not None:
        parts.append(np.kron(np.outer(EX[i], EX[i]), _per_row(PY[i : i + 1], True)[0]))
    return parts[0] if len(parts) == 1 else (parts[0] + parts[1]) / 2.0


def _without_one_row(
    EX: np.ndarray,
    PX: Optional[np.ndarray],
    EY: np.ndarray,
    PY: Optional[np.ndarray],
    lever: np.ndarray,
    S: np.ndarray,
    s: np.ndarray,
    whiten: np.ndarray,
    T: float,
) -> Tuple[float, float, int]:
    """The p-value without the row whose removal lowers the evidence most, that row's share of T, and the row.

    Without row i the statistic is (s - c_i)' (S - S_i)^+ (s - c_i), S_i the
    row's own term of S, divided by 1 - h_ii as in S (``lever`` holds
    1 / (1 - h_ii)). With one direction every row is examined; with more, the
    ``_GUARD_ROWS`` rows with the largest part c_i' S^+ s of T (the row is
    the first of them where none lowers the evidence).
    """
    from scipy import stats

    n, p = EX.shape
    q = EY.shape[1]
    if p * q == 1:
        c = EX[:, 0] * EY[:, 0]
        terms = []
        if PX is not None:
            terms.append(PX[:, 0] * (1.0 - PX[:, 0]) * EY[:, 0] ** 2)
        if PY is not None:
            terms.append(PY[:, 0] * (1.0 - PY[:, 0]) * EX[:, 0] ** 2)
        rest = float(S[0, 0]) - lever * sum(terms) / len(terms)
        kept = rest > 1e-12 * float(S[0, 0])
        left = np.divide((float(s[0]) - c) ** 2, rest, out=np.zeros_like(rest), where=kept)
        row = int(np.argmin(left))
        lowest, df = float(left[row]), 1
    else:
        direction = whiten @ (whiten.T @ s)
        parts = np.concatenate(
            [
                (EX[a : a + _CHUNK_ROWS, :, None] * EY[a : a + _CHUNK_ROWS, None, :]).reshape(
                    -1, p * q
                )
                @ direction
                for a in range(0, n, _CHUNK_ROWS)
            ]
        )
        lowest, df = T, whiten.shape[1]
        first = np.argsort(-parts, kind="stable")[:_GUARD_ROWS]
        row = int(first[0])
        for i in first:
            Ti, dfi, _ = _quadratic(
                S - lever[i] * _row_term(int(i), EX, PX, EY, PY), s - np.kron(EX[i], EY[i])
            )
            if dfi == 0:
                Ti, dfi = 0.0, df
            if stats.chi2.sf(Ti, dfi) > stats.chi2.sf(lowest, df):
                lowest, df, row = Ti, dfi, int(i)
    share = 1.0 - lowest / T if T > 0.0 else 0.0
    return float(stats.chi2.sf(lowest, df)), share, row


def _spread(values: np.ndarray) -> float:
    """The median distance of finite ``values`` from their median, or where half of them or more equal it, the median of the other distances; 0 where all are equal."""
    if len(values) == 0:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        distance = np.abs(values - np.median(values))
    spread = float(np.median(distance))
    if spread == 0.0:
        moved = distance[distance > 0.0]
        spread = float(np.median(moved)) if len(moved) else 0.0
    return spread


def _in_range(values: np.ndarray) -> np.ndarray:
    """``values`` scaled by a power of two to a size in [0.5, 1) where it lies outside 2^-10 to 2^10, else as they are.

    The size is the larger of the spread (``_spread``'s, so that one value
    far out cannot set the scale) and the magnitude of the median, so that
    the column stays near the size of the adjustment's intercept beside it.
    Then, as before the fifteenth check, to a largest magnitude in [0.5, 1)
    where that lies outside 2^-60 to 2^60. Until the sixteenth check the
    size was the spread alone: a held number of small spread and a large
    offset (1 + 1e-6 z) came to 2^19 times its size beside the intercept,
    which raised the bar of the SVD's rank rule for every term, so the
    adjustment lost a direction and p moved by up to 0.809 relative (2000
    rows; a statement turned from consistent, 0.0312, to contradicted). A
    column whose median is 1e12 or more times its spread still loses a
    direction (500 rows: p 5.79e-38 where the plain column gives 6.41e-37);
    until then from 1e9 times, and at 1e13 times p moved by 5 orders.
    """
    if len(values) == 0:
        return values
    size = max(_spread(values), abs(float(np.median(values))))
    if size > 0.0 and math.isfinite(size) and not (2.0**-_SPREAD_BITS <= size <= 2.0**_SPREAD_BITS):
        values = np.ldexp(values, -math.frexp(size)[1])
    top = float(np.max(np.abs(values)))
    if top == 0.0 or 2.0**-60 <= top <= 2.0**60:
        return values
    return np.ldexp(values, -math.frexp(top)[1])


@dataclass
class _Noted:
    """What one statement's adjustment left out, for the first assumption.

    ``uncombined``: three or more text columns held equal whose combinations
    were not formed; ``unvalued``: the held numbers of ``_FEW_VALUES`` to
    ``_MANY_VALUES`` values that did not enter by their values above
    "linear"; ``bounded``: whether the limit of rows times terms, not the
    rows, kept terms out; ``sampled_from``: the complete rows of a
    statement tested on a sample of them, else 0; ``size``: the rows of
    that sample; ``added``: the rows of the groups of the one tested text
    column of which the sample is expected to take fewer than
    ``_FLOOR_ROWS`` rows or takes fewer than ``_MIN_GROUP_ROWS``, tested
    beside it, and ``added_to`` that column.
    """

    uncombined: List[str] = field(default_factory=list)
    unvalued: List[str] = field(default_factory=list)
    bounded: bool = False
    sampled_from: int = 0
    size: int = 0
    added: int = 0
    added_to: str = ""


#: splitmix64's constants (Steele, Lea and Flood 2014), for ``_row_keys``.
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX = (np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB))


def _mixed(h: np.ndarray) -> np.ndarray:
    """splitmix64's finaliser of each entry of the uint64 array ``h``, wrapping as unsigned 64-bit arithmetic does."""
    h = h + _GOLDEN
    h = (h ^ (h >> np.uint64(30))) * _MIX[0]
    h = (h ^ (h >> np.uint64(27))) * _MIX[1]
    return cast(np.ndarray, h ^ (h >> np.uint64(31)))


def _far_bound(values: np.ndarray) -> Optional[_Bounds]:
    """The medians of a number's finite ``values`` and the distances from them beyond which a value is far, or None where none is.

    The bound is ``_FAR`` times ``_spread``'s spread: the median distance of
    the values from their median, or where half of them or more equal it,
    the median of the other distances, which values in fewer than half the
    rows cannot set. Where one value holds half the values or more (it is
    one of the two middle values, whose mean can overflow), codes that fill
    half of the other values, or half the rows, set that spread; so the
    value is peeled off and the other values give a median and a spread of
    their own, again while one of them holds half, and a value is far where
    it lies beyond any of these bounds. A level after the first whose
    spread is at most 2^-40 (``_ROUNDING_BITS``) of the magnitude of its
    median is float rounding and gives no bound. Until the twentieth check
    such a level made the other values far: a 0/1 column whose ones hold one
    0.9999999999999999 was not tested (with the zeros peeled off, the
    spread is that residue's distance, so every zero lay far). The mirror,
    whose ones hold half and one zero is 0.1 * 3 - 0.3, stays not tested:
    the zeros' median is 0, so their spread of 5.55e-17 is not rounding by
    this rule, and every one lies far. Measuring such a level also against
    the value peeled off before it would test the mirror, but it kept codes
    that hold half a 0/1 column in the arithmetic (codes of 1e15 in 1198 of
    2000 rows: the true statement read contradicted, p 6.0e-72, where those
    cells empty read consistent, p 0.807). Until
    the nineteenth check only the first bound counted, the codes stayed in
    the arithmetic and verdicts were wrong (main's chain, m 0 but for 5% real
    values: 6% codes of 1e12 among 20000 rows read the true statement
    contradicted in 23 of 30 data sets where those cells empty read 0; a
    tested x with 1% real values and 1.2% codes lost the link in 9 of 10).
    Where at most ``_FAR_ROWS`` of the finite values, or
    ``_FAR_SHARE`` of them where that is more, lie beyond it, they are left
    out of every test that uses the column, as an empty cell is, and a
    warning names them: rows chosen by a variable's own value keep every
    independence the graph implies. Where more lie beyond it, every
    statement that uses the column is not tested, with its reason. Such
    values can be codes, which the arithmetic can fail to carry beside the
    others (main's chain, x _||_ y | m, codes in m: six of 1e15 among 500
    values read the true statement contradicted in 50 of 50 data sets where
    those cells empty read 2), or the column's own values beside a bulk of
    float residues (computed amounts, most of them 0 or a residue near
    1e-14: left out, 5% open on 20000 rows read p 0.637 where all the rows
    give 2.96e-105), and the data cannot tell the two apart; a count or a
    share of the rows cannot either. So no verdict is published for them.
    Values left out in at most that count can be the column's own as well,
    and a link they carry is then not tested: with 0.08% open on 1e5 rows
    the rule switched off reads 14 of 20 data sets contradicted and this
    rule none; with 0.05% and 0.09% open on 1e6 rows, 5 of 5 each (strength
    up to 0.0174 with the rule off); with 1% open on 600 rows, 5 open rows
    left out read p 0.807 where all the rows give 0.0375 (1 of 30 data
    sets). A link that a share q of the rows carries has a strength of at
    most about sqrt(q), 0.032 at 0.1%. After the sixteenth check the
    spread was also the standard deviation of the values clipped to their 1%
    and 99% quantiles, and more values than the count were kept: codes in
    more rows than the clip set that spread and stayed in the arithmetic (a
    held m of 2000 rows with 40 codes of 1e12 read a true statement
    contradicted in 30 of 50 data sets; a tested x with six of 1e12 lost the
    link in 29 of 30); after the seventeenth check a held column left them
    all out, and a tested one kept them where its values repeat (x in
    integer steps: 2 of 30 contradicted where those cells empty read 30).
    """
    finite = values[np.isfinite(values)]
    bounds: List[Tuple[float, float]] = []
    rest = finite
    while len(rest):
        with np.errstate(over="ignore", invalid="ignore"):
            centre = float(np.median(rest))
            bound = _FAR * _spread(rest)
        # After the first level, a spread of at most 2^-_ROUNDING_BITS of the median is float rounding: no bound.
        if (
            bound > 0.0
            and math.isfinite(bound)
            and math.isfinite(centre)
            and (len(rest) == len(finite) or bound > _FAR * 2.0**-_ROUNDING_BITS * abs(centre))
        ):
            bounds.append((centre, bound))
        # A value that holds half the values or more is one of the two middle ones: peel it off and read the others.
        low, high = (len(rest) - 1) // 2, len(rest) // 2
        equal = [rest == v for v in np.partition(rest, [low, high])[[low, high]]]
        top = [e for e in equal if 2 * int(e.sum()) >= len(rest)]
        if not top:
            break
        rest = rest[~top[0]]
    found = tuple(bounds)
    if not found or not bool(_far_rows(finite, found).any()):
        return None
    return found


def _far_rows(values: np.ndarray, bounds: _Bounds) -> np.ndarray:
    """Which of ``values`` lie farther from a median of ``bounds`` than its distance (``_far_bound``)."""
    far = np.zeros(len(values), dtype=bool)
    with np.errstate(over="ignore", invalid="ignore"):
        for centre, bound in bounds:
            far |= np.abs(values - centre) > bound
    return far


def _complete_rows(
    frame: pd.DataFrame,
    names: Sequence[str],
    text: Sequence[str],
    far: Optional[Dict[str, Optional[_Bounds]]] = None,
) -> np.ndarray:
    """The positions, in order, of the rows of ``frame`` with no missing value in ``names`` and every number finite.

    Column by column, so that no copy of all the rows of the statement's
    columns is made: until the twelfth check the statement's columns, their
    complete rows and their finite rows were each copied before the sample
    was drawn, and one statement of 50 columns on 1e7 rows failed the whole
    call for memory.
    """
    keep = np.ones(len(frame), dtype=bool)
    for v in names:
        column = frame[v]
        keep &= column.notna().to_numpy(dtype=bool)
        if v not in text:
            values = column.to_numpy(dtype=float, na_value=np.nan)
            keep &= np.isfinite(values)
            bound = None if far is None else far.get(v)
            if bound is not None:
                keep &= ~_far_rows(values, bound)
    return np.flatnonzero(keep)


def _label_places(column: pd.Series, rows: np.ndarray) -> np.ndarray:
    """The place of the label of each of ``rows``, as text, among the labels of those rows sorted; -1 where missing.

    Labels are told apart as text, as the test's groups are: ``pd.factorize``
    of the column itself took 1 and 1.0, True and 1, or 0.0 and -0.0 for one
    label, so rows that the test compares as two groups shared a key and
    were told apart by their order (an object column of 1, 1.0, 2 and 3:
    p 0.4478 to 0.6468 over six orders of the same rows in the thirteenth
    check). A missing label is missing in every pandas version: ranked as
    the text "nan", "None" or "<NA>", as pandas 2 writes it, it moved the
    places of the other labels and so the sample.
    """
    part = column.take(rows)
    codes, words = pd.factorize(part)
    words = np.asarray(words, dtype=object)
    if not isinstance(part.dtype, pd.CategoricalDtype) and not all(
        isinstance(w, str) for w in words
    ):
        # Labels of other types, which Python can hold equal while their text differs: as text. Words
        # alone and categories (unique under ==) need not be written out, and a place is that of a text.
        codes, words = pd.factorize(part.astype(str).where(part.notna().to_numpy()))
        words = np.asarray(words, dtype=object)
    place = {w: i for i, w in enumerate(sorted({str(w) for w in words}))}
    lookup = np.array([place[str(w)] for w in words] + [-1], dtype=np.int64)
    return cast(np.ndarray, lookup[np.asarray(codes)])


def _row_keys(
    frame: pd.DataFrame,
    text: Sequence[str],
    rows: Optional[np.ndarray] = None,
    names: Optional[Sequence[str]] = None,
    places: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """One 64-bit key for each of ``rows`` of ``frame`` (every row without), from the values in ``names`` (every column without).

    Each column's values become 64 bits: a number its float64 bits (-0.0 as
    0.0, every missing value alike), a column of ``text`` the place of its
    label, as recorded, among the labels of these rows sorted (-1 where
    missing). Column by column, in the sorted order of their names, they
    are mixed into one key with splitmix64's finaliser, starting from
    ``_SEED``; among rows whose keys are then equal, as rows equal in every
    column are, each gets mixed in how many of them come before it. Last,
    the sum of all the keys (an order-free digest of these rows) is mixed
    into each. So the keys, and the rows in the order of their keys, are
    the same whatever order the rows come in, and the first rows in that
    order are a random sample of the rows whose seed is the rows
    themselves. Without the digest every data set whose columns hold the
    same few values (text, 0/1 columns, codes) took the same copies of each
    combination of values, so the sample's departure from the data was the
    same in each: a correct graph over a text column, a 0/1 outcome and a
    text column of 3 to 10 groups held equal was contradicted in 0.345 to
    0.478 of data sets of 1e6 rows at 0.05 in the twelfth check, and most
    other such graphs almost never.
    """
    names = sorted(map(str, frame.columns if names is None else names))
    rows = np.arange(len(frame)) if rows is None else rows
    keys = np.full(len(rows), np.uint64(_SEED), dtype=np.uint64)
    for name in names:
        column = frame[name]
        if name in text:
            found = None if places is None else places.get(name)
            bits = (_label_places(column, rows) if found is None else found).astype(np.uint64)
        else:
            values = column.to_numpy(dtype=float, na_value=np.nan)[rows]
            bits = np.where(np.isnan(values), np.nan, values + 0.0).view(np.uint64)
        keys = _mixed(keys ^ _mixed(bits))
    n = len(keys)
    before = np.zeros(n, dtype=np.uint64)
    codes, distinct = pd.factorize(keys)
    if len(distinct) < n:
        # Rows equal in every column are told apart by how many of them come before:
        # a stable sort of their codes (16 bits where they fit, which numpy sorts in linear time).
        codes = np.asarray(codes)
        order = np.argsort(
            codes.astype(np.uint16) if len(distinct) <= 2**16 else codes, kind="stable"
        )
        ranked = codes[order]
        first = np.ones(n, dtype=bool)
        first[1:] = ranked[1:] != ranked[:-1]
        positions = np.arange(n)
        before[order] = (positions - np.maximum.accumulate(np.where(first, positions, 0))).astype(
            np.uint64
        )
    keys = _mixed(keys ^ _mixed(before))
    return cast(np.ndarray, _mixed(keys ^ _mixed(np.atleast_1d(keys.sum(dtype=np.uint64)))))


def _sample(
    frame: pd.DataFrame,
    names: Sequence[str],
    text: Sequence[str],
    rows: np.ndarray,
    size: int,
    tested_text: Sequence[str],
) -> Optional[Tuple[np.ndarray, int, int, List[str], Optional[np.ndarray]]]:
    """The ``size`` rows a statement is tested on, in the order of their keys, with the rows added for small groups.

    Returns those rows, how many were added, how many of ``rows`` the
    sample is drawn from, the tested text columns that lost groups, and
    which of the rows belong to a group taken whole (None where no rows
    were added); None where those are ``size`` or fewer, or where both tested variables
    are text and the groups the sample keeps hold ``size`` rows or fewer,
    so that every complete row is tested. The keys come from ``_row_keys`` over the statement's own
    columns ``names`` in these rows alone, so no other column and no other
    statement of the graph changes the sample: until the twelfth check one
    order over the columns of every statement served the call, and adding
    an unrelated node to the graph moved the p-value of every unchanged
    statement and turned its verdict at 0.05 in 0.130 of data sets of 1e6
    rows. ``np.argpartition`` takes the first rows, then only they are
    sorted. The rows of a group of a tested text column with fewer than
    ``_MIN_GROUP_ROWS`` of ``rows``, which all the rows leave out, are
    left out before the sample is drawn, so that it holds ``size`` rows
    that the test compares: until the thirteenth check they were left out
    after it, and with ``min_rows`` above the sample a statement with a
    group of 10 rows in 1e6 read "Only 249999 complete rows; at least
    250000 are needed". Where exactly one tested variable is text, every
    row of a group of it of which the sample is expected to take fewer than
    ``_FLOOR_ROWS`` rows, or takes fewer than ``_MIN_GROUP_ROWS``, enters
    too, after the sample in the same order: the sample would leave out a
    group of 150 rows of 1e6 about every second time where all the rows
    compare it, and a group's rows chosen by the count the sample happened
    to take of it moved p from 1.8e-5 to 1.3e-34 in the thirteenth check.
    Rows chosen by one tested variable alone keep the independence the
    graph implies; chosen by both, they would not, so where both are text
    the rows of a group the sample leaves with fewer than
    ``_MIN_GROUP_ROWS`` are left out and the sample is drawn again from the
    other rows, which leaves every other group at least as many. Where those
    rows are ``size`` or fewer, every complete row is tested instead: taking
    them all left fewer than ``size`` rows, and with ``min_rows`` 2005 of
    2010 complete rows a statement that all the rows test read "Only 1980
    complete rows; at least 2005 are needed" in the fourteenth check.
    """
    places = {v: _label_places(frame[v], rows) for v in tested_text}
    eligible = np.ones(len(rows), dtype=bool)
    lost: List[str] = []

    def leave_out(keep: np.ndarray) -> bool:
        left = False
        changed = True
        while changed:
            changed = False
            for v in tested_text:
                counts = np.bincount(places[v][keep], minlength=int(places[v].max()) + 1)
                small = (counts > 0) & (counts < _MIN_GROUP_ROWS)
                if small.any():
                    keep &= ~small[places[v]]
                    changed = left = True
                    if v not in lost:
                        lost.append(v)
        return left

    leave_out(eligible)
    candidates = np.flatnonzero(eligible)
    if len(candidates) <= size:
        return None
    keys = _row_keys(frame, text, rows, names, places)[candidates]
    chosen = np.zeros(len(candidates), dtype=bool)
    chosen[np.argpartition(keys, size - 1)[:size]] = True
    added = 0
    whole: Optional[np.ndarray] = None
    if len(tested_text) == 1:
        at = places[tested_text[0]][candidates]
        everywhere = np.bincount(at)
        inside = np.bincount(at[chosen], minlength=len(everywhere))
        expected = everywhere * (size / len(candidates))
        short = (everywhere >= _MIN_GROUP_ROWS) & (
            (expected < _FLOOR_ROWS) | (inside < _MIN_GROUP_ROWS)
        )
        if short.any():
            extra = short[at] & ~chosen
            added = int(extra.sum())
            chosen |= extra
            whole = short[at]
    elif len(tested_text) == 2:
        kept = chosen.copy()
        for v in tested_text:
            places[v] = places[v][candidates]
        if leave_out(kept):
            # Drawn again from the rows of the groups the sample kept: each kept group gains rows.
            others = np.flatnonzero(
                np.all(
                    [np.isin(places[v], np.unique(places[v][kept])) for v in tested_text], axis=0
                )
            )
            if len(others) <= size:
                # Fewer rows than the sample's in the groups it kept: every complete row is tested.
                return None
            chosen[:] = False
            chosen[others[np.argpartition(keys[others], size - 1)[:size]]] = True
    picked = np.flatnonzero(chosen)
    picked = picked[np.argsort(keys[picked], kind="stable")]
    if not added:
        whole = None
    return (
        rows[candidates[picked]],
        added,
        len(candidates),
        lost,
        None if whole is None else whole[picked],
    )


def _test_by_group(
    t: IndependenceTest,
    s: Dict[str, Any],
    sub: pd.DataFrame,
    text: List[str],
    min_rows: int,
    alpha: float = 0.05,
    family: int = MAX_TESTS,
    far: Optional[Dict[str, Optional[_Bounds]]] = None,
) -> Tuple[List[str], Optional[Tuple[float, float]], List[Tuple[str, str]], _Noted]:
    """One statement, in the order of the module's rules (``text`` names its columns stored as text, perhaps none).

    ``sub`` holds the statement's columns, perhaps beside others, which are
    neither read nor copied. Complete rows only; a number that is not finite
    (inf, read from a CSV as such) counts as missing; labels as recorded.
    Where more rows are complete than ``_SAMPLE_ROWS`` (or ``min_rows``,
    where that is more), beyond the groups of a tested text column that all
    of them leave out, the statement is tested on that many of them, with
    the rows ``_sample`` adds, chosen and ordered by ``_row_keys`` over the
    statement's own columns in its complete rows (on all of them where
    ``_sample`` says so); they enter in that order, and only they are copied. Where rows were added, the strength is
    ``_weighted_strength``'s. A value of a number that ``far`` marks
    (``_far_bound``, per column over all the rows) counts as missing too.
    In each tested text column a
    group with fewer than ``_MIN_GROUP_ROWS`` rows is left out with its rows,
    until none is left; the columns that lost groups are returned, for the
    warning. A text column held equal keeps every group: coarsening a variable
    held equal breaks the independence the graph implies. Two numbers (or
    yes/no columns) are tested by ``_covariance_measure``, a tested text
    column by ``_group_score``; where only text is held equal, or nothing,
    its groups (crossed when there are several; one group when nothing is
    held) are the strata that rows are rearranged within. Two or more text
    columns held equal, whatever else is held, enter the adjustment as one
    factor, the combinations of their groups that occur, where the rows
    carry them beside each held number by itself or with its square and
    cube (``_ROWS_PER_TERM`` rows per term, ``_COMBINATION_ROWS`` per
    column of combinations where three or more are held and
    ``_ROWS_PER_TERM`` where two, at most ``_MAX_COMBINATIONS`` columns,
    all within ``_ROW_TERMS`` rows times terms), so that every joint
    relation of them is adjusted for; a number of ``_FEW_VALUES`` to
    ``_MANY_VALUES`` values then takes its steps at each value beside them
    as far as the rows carry those. Where the numbers by themselves and the
    groups of the text columns already pass ``_ROW_TERMS`` rows times
    terms, the statement is not tested. Formed
    without room for the numbers' terms, they made every held number enter
    linearly: two text columns of 10 groups and one number on 2000 rows,
    both tested numbers following 0.1 (w^2 - 1), read 0.138 of correct
    graphs as contradicted at 0.05 in the ninth check; three text columns
    of 4 groups on 1000 rows, their combinations not formed at 20 rows per
    column, read 0.30 with a cell effect of SD 0.3. Two text columns of 6 and 5 groups
    whose cells both tested numbers follow, at 3000 rows, read 0.9972 of
    correct graphs as contradicted at 0.05 with the columns and no
    products, 0.0440 by their combinations; three of 5 groups (125
    combinations) 0.61 at 3000 rows with the combinations capped at 100,
    and three of 3 groups with a number held equal 0.18, as no combination
    was formed beside a number. Each column still enters the products with
    the numbers by its own groups. Where three or more are held and the
    combinations are not formed, they are returned, so that the result says
    their joint relation beyond pairs was not adjusted for. With a number
    held equal that the terms do not follow at every value, at the flexible
    and the cubic level, the basis gains the steps of ``_with_steps`` (at
    the cubic level until this change none: six held numbers on 1000 rows,
    both tested numbers following a jump of one of them, read 0.41 of
    correct graphs as contradicted at 0.05). ``family`` is the number of
    statements to be tested, for ``_rearranged``. A number whose size (the
    larger of its spread and the magnitude of its median) lies outside
    2^-10 to 2^10 is first scaled by a power of two (exactly) to a size
    near 1 (``_in_range``), so that no product of four of its values leaves
    the range of a float and its own column stays near the size of the
    adjustment's intercept beside it, so that it does not raise the bar of
    the SVD's rank rule for the other terms: a column and its multiples
    give the same p-value. Until the fifteenth check a number was
    scaled only where its largest magnitude lay outside 2^-60 to 2^60, so
    a held column of values near 1e16 left the adjustment without its
    intercept and ended the call, and one near 1e12 or 1e-12 moved p from
    0.0312 to 0.0188 or 0.0103 (2000 rows); one value far out, scaled to 1,
    took the others to denormal numbers. Returns the columns that lost groups, the one-row judgement
    of ``_judge_without_one_row``, the pairs of conditioning variables
    whose products the adjustment left out, and what else it left out
    (``_Noted``).
    """
    names = [s["x"], s["y"], *s["given"]]
    tested_text = [v for v in (s["x"], s["y"]) if v in text]
    rows = _complete_rows(sub, names, text, far)
    size = max(_SAMPLE_ROWS, min_rows)
    sampled = added = eligible = 0
    early: List[str] = []
    weights: Optional[np.ndarray] = None
    if len(rows) > size:
        drawn = _sample(sub, names, text, rows, size, tested_text)
        if drawn is not None:
            sampled = len(rows)
            rows, added, eligible, early, whole = drawn
            if whole is not None:
                # Each row of a group taken whole stands for itself, each other row for as many as
                # the sample's share leaves (see ``_weighted_strength``).
                weights = np.where(whole, 1.0, eligible / size)
    frame = pd.DataFrame({v: sub[v].take(rows).reset_index(drop=True) for v in names})
    del rows
    done = _Noted(
        sampled_from=sampled,
        size=size if sampled else 0,
        added=added,
        added_to=tested_text[0] if added else "",
    )
    try:
        lost, without, unadjusted, noted = _tested_rows(
            t,
            s,
            frame,
            text,
            tested_text,
            min_rows,
            alpha,
            family,
            done,
            early,
            weights,
            eligible,
        )
    except np.linalg.LinAlgError:
        # Not tested, and the reason keeps the count of the sample it was tested on: until the
        # sixteenth check the call's own catch wrote the reason without it.
        _untested(t, _ARITHMETIC_FAILED)
        return [], None, [], done
    return lost, without, unadjusted, noted


def _tested_rows(
    t: IndependenceTest,
    s: Dict[str, Any],
    sub: pd.DataFrame,
    text: List[str],
    tested_text: List[str],
    min_rows: int,
    alpha: float,
    family: int,
    done: _Noted,
    lost_before: Sequence[str] = (),
    weights: Optional[np.ndarray] = None,
    eligible: int = 0,
) -> Tuple[List[str], Optional[Tuple[float, float]], List[Tuple[str, str]], _Noted]:
    """One statement on the rows of ``sub`` that it is tested on, in their order (see ``_test_by_group``).

    ``lost_before`` names the tested text columns whose groups the sample
    left out before. ``weights`` holds each row's weight where rows were
    added to a sample of ``eligible`` rows for small groups, else None (see
    ``_group_score``).
    """
    names = [s["x"], s["y"], *s["given"]]
    labels = {v: sub[v].astype(str) for v in text}
    keep = np.ones(len(sub), dtype=bool)
    lost: List[str] = list(lost_before)
    changed = True
    while changed:
        changed = False
        for v in tested_text:
            counts = labels[v][keep].value_counts()
            small = counts.index[counts < _MIN_GROUP_ROWS]
            if len(small):
                keep &= ~labels[v].isin(small).to_numpy()
                changed = True
                if v not in lost:
                    lost.append(v)
    if weights is not None:
        weights = weights[keep]
    sub = sub[keep]
    labels = {v: lab[keep] for v, lab in labels.items()}
    groups = {v: sorted(set(labels[v].tolist())) for v in text}
    n = len(sub)
    t.n = int(n)
    too_many = [v for v in text if len(groups[v]) > _MAX_GROUPS]
    if too_many:
        t.reason = (
            f"More than {_MAX_GROUPS} groups, so this test does not apply: {', '.join(too_many)}."
        )
        return lost, None, [], done
    too_few = [v for v in tested_text if v in lost and len(groups[v]) < 2]
    if too_few:
        t.reason = (
            f"Fewer than two groups with at least {_MIN_GROUP_ROWS} rows, so this test does not apply: "
            f"{', '.join(too_few)}."
        )
        return lost, None, [], done
    k = len(s["given"])
    if n < max(min_rows, k + 4):
        t.reason = f"Only {n} complete rows; at least {max(min_rows, k + 4)} are needed."
        return lost, None, [], done
    numbers = {v: _in_range(sub[v].astype(float).to_numpy()) for v in names if v not in text}
    if any(len(groups[v]) < 2 for v in text) or any(np.ptp(a) == 0 for a in numbers.values()):
        t.reason = "A variable does not vary in these rows."
        return lost, None, [], done
    codes = {v: _codes(labels[v], groups[v]) for v in text}
    held_names = [g for g in s["given"] if g not in text]
    held_numbers = [numbers[g] for g in held_names]
    held_text = [g for g in s["given"] if g in text]
    strata: Optional[np.ndarray] = None
    blocks = [_indicators(codes[g], len(groups[g])) for g in held_text]
    factors = held_names + held_text
    combined: Optional[np.ndarray] = None
    uncombined: List[str] = []
    crossed = np.zeros(n, dtype=np.int64)
    for g in held_text:
        crossed = crossed * len(groups[g]) + codes[g]
    if not held_numbers:
        strata = crossed
    bounded: List[bool] = []
    # Each number by itself and each text column by its groups always enter; where they
    # alone pass the limit of rows times terms, no level stays within it.
    alone = len(held_numbers) + sum(len(groups[g]) - 1 for g in held_text)
    if n * alone > _ROW_TERMS:
        t.reason = (
            f"The variables held equal take more than {_ROW_TERMS} rows times terms by themselves "
            "(each number as itself, each text column by its groups), so this test does not apply: "
            f"{', '.join(s['given'])}."
        )
        return lost, None, [], done
    # The rows each column of combinations takes: fewer where three or more text columns
    # are held, whose pairwise products miss what they do together.
    combined_rows = _COMBINATION_ROWS if len(held_text) >= 3 else _ROWS_PER_TERM
    if len(held_text) >= 2:
        # The combinations of the groups that occur, as one factor (each row's code), where
        # the rows carry them beside each held number by itself or with its square and cube.
        # Counted by its steps at each value, a number of 5 to 40 values kept them out until
        # the rows carried both, and the joint relation of the text columns was left out
        # instead (two text columns of 10 groups and an age of 36 values on 2500 rows, both
        # tested numbers following a cell effect of SD 0.3: 0.93 of correct graphs
        # contradicted at 0.05 in the tenth check); such a number now takes its value steps
        # beside the combinations as far as the rows carry them.
        _, cells = np.unique(crossed, return_inverse=True)
        size = int(np.max(cells)) + 1
        beside = sum(1 if len(np.unique(h)) <= 2 else 3 for h in held_numbers)
        carried = n >= combined_rows * (size - 1) + _ROWS_PER_TERM * beside
        within = n * (size - 1 + beside) <= _ROW_TERMS
        if size - 1 <= _MAX_COMBINATIONS and carried and within:
            combined = cells.astype(np.intp)
        else:
            if size - 1 <= _MAX_COMBINATIONS and carried:
                bounded.append(True)
            if len(held_text) >= 3:
                # Their pairwise products miss what three or more of them do together: said.
                uncombined = held_text
    dropped: List[Tuple[int, int]] = []
    saturated: List[int] = []
    unvalued: List[int] = []
    held = np.column_stack(held_numbers) if held_numbers else np.empty((n, 0))
    A, t.adjustment = _adjustment(
        held, blocks, dropped, combined, saturated, unvalued, bounded, combined_rows, True
    )
    unadjusted = [(factors[a], factors[b]) for a, b in dropped]
    combined_columns = 0 if combined is None else _block_width(combined)
    # The smooth terms: the spread's fit in _outlying, and the cuts of _with_steps.
    stepped = [
        j for j in saturated if len(np.unique(held_numbers[j])) >= _FEW_VALUES
    ]  # the numbers of few values that enter by a step at each value
    # Combinations at _COMBINATION_ROWS rows each would rest each row's fitted spread on
    # as few rows: there the groups of each column take their place. On their combinations,
    # one 5 SD error on a one of a 5% 0/1, three text columns of 4 groups on 1000 rows,
    # read 0.0686 of correct graphs as contradicted at 0.05, on the groups 0.0578 (the
    # columns not combined: 0.0563).
    spread_blocks = blocks if combined is None or combined_rows < _ROWS_PER_TERM else [combined]
    # Where the adjustment has no term beyond the smooth ones (no product, no quantile step,
    # each number by itself only where it has two values), the smooth terms are its own and
    # one basis serves both: its numbers' terms hold the smooth ones at every level but the
    # linear one, and a product or a step only adds columns, so equal widths mean equal terms.
    smooth_width = sum(_block_width(g) for g in spread_blocks) + sum(
        len(np.unique(h)) - 1 if j in stepped else 3 if len(np.unique(h)) > 2 else 1
        for j, h in enumerate(held_numbers)
    )
    same = (combined is None or combined_rows == _ROWS_PER_TERM) and A.shape[1] - 1 == smooth_width
    Q = _basis(A, overwrite=True)
    del A
    smooth = (
        Q
        if same
        else _basis(_spread_terms(held, spread_blocks, stepped, intercept=True), overwrite=True)
    )
    del spread_blocks, held
    del blocks, combined

    def side(v: str) -> Tuple[np.ndarray, int]:
        return (codes[v], len(groups[v])) if v in text else (numbers[v], 0)

    base = Q.shape[1]
    # The held numbers the terms do not follow at every value, at the levels with each number's square and cube.
    open_numbers = [h for j, h in enumerate(held_numbers) if j not in saturated]
    if open_numbers and t.adjustment in ("flexible", "cubic"):
        terms = Q.shape[1] - 1
        taken = combined_rows * combined_columns + _ROWS_PER_TERM * max(terms - combined_columns, 0)
        rows_room = (n - taken) // _ROWS_PER_TERM
        room = min(rows_room, _ROW_TERMS // n - terms)
        if max(room, rows_room) > 0:
            # A yes/no side whose rarer value has fewer than _SPLIT_ROWS rows places no cut: a cut
            # fitted to its few events would take them into a column of their own.
            sides = [
                (codes[v][:, None] == np.arange(len(groups[v]))[None, :]).astype(float)
                if v in text
                else numbers[v][:, None]
                for v in (s["x"], s["y"])
                if v in text
                or _two_values(numbers[v]) is None
                or int(_rarer(numbers[v], 0).sum()) >= _SPLIT_ROWS
            ]
            Q = _with_steps(Q, open_numbers, sides, room, smooth, rows_room, bounded)
    noted = replace(
        done,
        uncombined=uncombined,
        unvalued=[held_names[j] for j in unvalued],
        bounded=bool(bounded),
    )
    if not tested_text:
        return (
            lost,
            _covariance_measure(
                t, numbers[s["x"]], numbers[s["y"]], Q, n, strata, alpha, family, base, smooth
            ),
            unadjusted,
            noted,
        )

    without = _group_score(
        t,
        *side(s["x"]),
        *side(s["y"]),
        Q,
        n,
        strata,
        alpha,
        family,
        base,
        smooth,
        weights,
        eligible,
    )
    if t.state == "tested":
        t.groups = {v: groups[v] for v in tested_text}
    return lost, without, unadjusted, noted


def _judge_without_one_row(t: IndependenceTest, without: Tuple[float, float], alpha: float) -> None:
    """A contradiction does not rest on one row alone: its p-value is at least that of the other rows.

    ``without`` holds the p-value of the other rows, tested the same way
    without the row that carries most of the statistic (the chi-square
    without that row; for the exact count, drawn groups and rearranged rows
    the same count or draws without it), and that row's share of the
    statistic. Where the share exceeds ``_ONE_ROW`` the statement's p-value
    becomes at least the other rows', and that is the p-value Holm reads, so
    the other rows must reach the threshold the statement faces in the
    family, not only the level. The other rows are tested only where the
    p-value is below alpha, the only place where the larger p-value can
    change a reading. One data-entry error showed the need: with one value
    100 standard deviations off on the rare side of otherwise normal data, a
    number held equal, keeping the p-value at only a tenth of the other rows'
    at least read 542 of 1174 such draws as contradicted (20000 seeds, a
    60-row group of 1000). Requiring only that the other rows reach the level
    made a contradicted statement not tested where Holm would have read it
    consistent. Such an error can carry just under half of T, whose removal
    moves a small p-value by a factor of 10 to 25; it is no longer read by
    the chi-square at all (``_outlying``). A bound of a fifth instead of half
    read the borderline contradictions of small groups in clean data as
    resting on one row: a 35-row group of 1000 against normal noise, a
    number held equal, was contradicted in 0.0176 of 20000 correct graphs at
    0.05, and a 0/1 column with 20 ones that raises a number by 0.67 SD was
    found in 0.609 of 1000 draws, against 0.776 at half. Half of T in
    turn judged a row that carries 30% of the score as more than half of
    the statistic, and three equal events as one: a 1% 0/1 column raising a
    number by 1 SD was found in 0.690 of 2000 draws where it is 0.818 at
    three quarters of T (half of the score) and 0.848 by an analysis of
    covariance, with the error settings at the same level (one 4 SD error
    in a 60-row group: 0.0699 and 0.0015 at 0.05 and 0.001, against 0.0704
    and 0.0015).
    """
    p_without, share = without
    if share > _ONE_ROW and t.p_value is not None and t.p_value < alpha:
        t.p_value = max(float(t.p_value), p_without)


#: The reason of a statement whose test ran out of memory where an allocation failed; the call goes on
#: with the others. Where the system stops the process instead (no swap, an out-of-memory killer), the
#: call ends with it.
_OUT_OF_MEMORY = "The memory ran out while this statement was tested, so this test does not apply."
#: The reason of a statement whose linear algebra failed (numpy's LinAlgError, or a p-value or a
#: strength that is not a number); the call goes on with the others.
_ARITHMETIC_FAILED = (
    "The linear algebra of this test failed on these values, so this test does not apply."
)


def _untested(t: IndependenceTest, reason: str) -> None:
    """``t`` not tested, with ``reason``, and nothing of a test it may have begun."""
    t.state, t.reason, t.p_value, t.p_value_holm, t.partial_correlation = (
        "not_tested",
        reason,
        None,
        None,
        None,
    )
    t.test, t.strength, t.groups, t.adjustment, t.n = "", None, {}, "", 0


def _count_setting(value: Any, name: str, low: int, fn: str) -> int:
    """A count setting (a row floor, a number of resamples) as an int, or a refusal.

    The causal ops compared their floors directly: ``n < nan`` is False, so a
    NaN floor switched the floor off and a 3-row group was measured; 0 or a
    negative number did the same, and 0.5 resamples was recorded as 0.5 (P2
    audit, 2026-11-29). A bool, a non-integer or a value below ``low`` is
    refused, naming the parameter.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
        raise ConfigurationError(
            f"{fn}: {name} must be an integer of at least {low}, got {value!r}"
        )
    return int(value)


def _infinite_cells_sentence(listing: str) -> str:
    """Rows a test left out for an infinite value: ``listing`` names each column and
    its count ("'y' (1 of 500 rows)")."""
    return (
        f"Rows holding an infinite value were left out of each test that uses the column, "
        f"as an empty cell is: {listing}."
    )


def _far_cells_sentence(listing: str) -> str:
    """Rows a test left out for a value far out (``_far_bound``): ``listing`` names each column and its count.

    Until the sixteenth check it defined the spread as the median distance of
    the values from their median, false where half of them or more equal it,
    and said the arithmetic cannot carry such a value, false where the few
    values far out are a column's real values beside float residues. Until
    the eighteenth check it did not say that a link such values carry is
    then not tested. Until the twentieth check it named the column's median
    and spread only, false where a value was found far from the values left
    after a value that holds half of them was set aside (codes in half the
    rows or more are the column's median).
    """
    return (
        f"Rows holding a value farther from the median of its column's values than {_FAR / 1e6:.0f} million "
        "times their spread, or from that of the values left each time a value that holds half of them is set "
        "aside (unless their spread is at most 2^-40 of their median's size), were left out of each test that "
        "uses the column, as an "
        "empty cell is: the arithmetic of the tests can fail to carry such a value beside the others; where "
        f"such values are the column's own rather than codes, a link they carry is not tested. {listing}."
    )


def _too_far_reason(listing: str) -> str:
    """The reason of a statement that reads a number with more values far out than are left out (``_far_bound``): ``listing`` names each such column and its count.

    Until the twentieth check it began "More values lie farther from the
    column's median than 67 million times its spread than are left out as
    codes": false where a value was found far from the values left after a
    value that holds half of them was set aside, it called the values beyond
    the cap codes, and it kept the singular with several columns.
    """
    return (
        f"Values lying farther from the median of a column's values than {_FAR / 1e6:.0f} million times their "
        "spread, or from that of the values left each time a value that holds half of them is set aside (unless "
        f"their spread is at most 2^-40 of their median's size), are more than can be left out ({_FAR_ROWS}, or "
        f"{_FAR_SHARE:.1%} of its "
        "values where that is more), and whether they are codes or their column's own values cannot be told "
        f"from the data, so this test does not apply: {listing}."
    )


def check_graph_against_data(
    graph,
    data: pd.DataFrame,
    observed: Optional[Sequence[str]] = None,
    *,
    alpha: float = 0.05,
    min_rows: int = 30,
) -> GraphTestResult:
    """Test the graph's implied independencies on ``data`` (see the module docstring).

    A graph with a cycle is refused (``ValueError``): it is not a causal DAG, and
    it used to come back with no statement and "implies no independence", which
    reads as a graph that claims nothing testable. ``min_rows`` must be an
    integer of at least 1. A row holding an infinite value in a number a test
    uses is left out of that test, as an empty cell is, and a warning counts
    them (P2 audit, 2026-11-29): every row of the column that holds one,
    whatever else the row holds (main's count of that date counted within
    each statement's complete rows, the last statement to read the column
    giving the number, so a row missing another value was not counted); it
    names a column only where a statement that reads it was compared, and
    until the twentieth check it named one that no compared statement read
    too. A value farther from its column's median than 2^26 times the column's
    spread is left out the same way, with its own warning, where at most 5
    of the column's values, or 0.1% of them where that is more, are so far;
    where more are, every statement that uses the column is not tested,
    with that reason (``_far_bound``). Until the eighteenth check the
    warning on values far out counted a row holding an infinite value too.
    A statement whose linear algebra fails (numpy's ``LinAlgError``, or a
    p-value or strength that is not a number) is not tested, with that
    reason, and the others are tested: until the fifteenth check the
    failure ended the call. Where the statement was tested on a sample, its
    reason carries the sample's count, as every other reason does except
    those of the memory running out and of a statement beyond the first
    ``MAX_TESTS``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be between 0 and 1")
    min_rows = _count_setting(min_rows, "min_rows", 1, "check_graph_against_data")
    import networkx as nx

    if not nx.is_directed_acyclic_graph(graph):
        try:
            cycle = " (e.g. " + " -> ".join(str(a) for a, _ in nx.find_cycle(graph)) + ")"
        except Exception:  # noqa: BLE001 - the cycle is illustrative, not required
            cycle = ""
        raise ValueError(
            f"The graph is not acyclic{cycle}, so it is not a causal DAG and implies no "
            f"independence that could be tested. Nothing was tested."
        )
    result = GraphTestResult(alpha=alpha, n_rows=int(len(data)))
    result.assumptions = [
        "Each statement is tested after the conditioning variables are accounted for flexibly, with these terms "
        f"as far as the rows carry them ({_ROWS_PER_TERM} rows per term), at most {_ROW_TERMS} rows times terms "
        f"in all: each number with its square and its cube, or, with {_FEW_VALUES} to {_MANY_VALUES} values, by "
        "each of its values as text is by its groups, as far as the rows and that limit carry that beside the "
        "other terms, the numbers of fewest values first; each text column by its groups, or, where two or more "
        "are held equal and the rows and that limit carry their combinations beside each number with its square "
        f"and its cube ({_COMBINATION_ROWS} rows per combination where three or more are held equal), all of them "
        f"together by the combinations of their groups that occur, at most {_MAX_COMBINATIONS}; the products of "
        "every pair of conditioning variables, of the numbers themselves and the groups of each text column (none "
        f"between text columns that enter by their combinations), at most {_MAX_INTERACTION_TERMS} columns; where "
        f"the rows carry all of these and {_STEPS} steps at the quantiles of each number of more than "
        f"{_STEPS + 1} values that does not enter by its values (each number of {_FEW_VALUES} to {_STEPS + 1} "
        "values by its values), those steps, up to about the cube root of the rows from 858 rows (at most "
        f"{_MAX_STEPS}) as far as the rows and that limit carry them; and in the rows left within that limit, for each tested "
        f"variable (a yes/no one with at least {_SPLIT_ROWS} rows of its rarer value) one more step of each number "
        "not followed at each of its values, where it best separates what a smooth fit on the conditioning "
        "variables leaves of that variable. Where "
        "the rows or that limit do not carry each number's square and cube beside the groups of each text "
        "column, the numbers enter by themselves alone, with no "
        "product or step. So a curved, stepped or joint relation of one tested variable with the conditioning "
        "variables does not by itself read as a contradiction. Where both tested variables follow the same curve, "
        "step or joint relation, what the adjustment misses of it can still read as a contradiction, the more "
        "often the more rows a statement is tested on or the fewer terms they carry. The terms do not follow a "
        "joint relation "
        "of two conditioning variables beyond their product (a joint threshold, the square of a number times "
        "another number or a group), several steps of one number that fall between its quantile steps, or a "
        "joint relation of three or more conditioning variables except of text columns by their combinations.",
        "The link between the two tested variables themselves is measured as a straight line: a purely curved "
        "dependence between them can pass.",
        "A statement the data do not contradict does not prove the graph: other graphs imply the same independencies.",
        f"p-values are Holm-adjusted across the statements tested; a statement is contradicted when its adjusted p-value is below {alpha}.",
    ]
    columns = set(map(str, data.columns))
    # The caller's measured set when it gives one (a variable it marks as not
    # measured is never tested), else every graph node that is a column.
    measured = (
        [str(c) for c in observed]
        if observed is not None
        else [str(n) for n in graph.nodes() if str(n) in columns]
    )
    statements = implied_independencies(graph, measured)
    if not statements:
        result.warnings.append(
            "The graph implies no independence between measured variables, so there is nothing to test."
        )
        return result

    raw: List[IndependenceTest] = []
    named_text = False
    # Each statement tested through _test_by_group: the columns that lost groups,
    # whether a tested variable is text, the pairs whose products were left out,
    # whether its p-value came from draws short of what Holm needs, and what else
    # its adjustment left out.
    lost_by: List[
        Tuple[IndependenceTest, List[str], bool, List[Tuple[str, str]], bool, _Noted]
    ] = []
    labels = pd.Index([str(c) for c in data.columns])
    duplicated = set(labels[labels.duplicated()])
    family = min(len(statements), MAX_TESTS)
    # The statements that reach a test, with their columns stored as text.
    to_test: List[Tuple[IndependenceTest, Dict[str, Any], List[str]]] = []
    # Each number such a statement reads: its rows holding an infinite value, which the test leaves out,
    # and those holding a value far out (``_far_bound``), which it leaves out too where they are few
    # (``far_rows`` counts them); ``too_far`` counts them where they are more, and a statement that reads
    # such a number is not tested.
    infinite: Dict[str, int] = {}
    far: Dict[str, Optional[_Bounds]] = {}
    far_rows: Dict[str, int] = {}
    too_far: Dict[str, int] = {}
    for s in statements:
        t = IndependenceTest(x=s["x"], y=s["y"], given=list(s["given"]), state="not_tested")
        raw.append(t)
        names = [s["x"], s["y"], *s["given"]]
        missing = [n for n in names if n not in columns]
        if missing:
            t.reason = f"Not a column of the data: {', '.join(missing)}."
            continue
        shared = [n for n in names if n in duplicated]
        if shared:
            t.reason = (
                "More than one column has this name, so this test does not apply: "
                f"{', '.join(shared)}."
            )
            continue
        text = [n for n in names if _is_text(data[n])]
        non_numeric = [
            n
            for n in names
            if n not in text
            and not pd.api.types.is_numeric_dtype(data[n])
            and not pd.api.types.is_bool_dtype(data[n])
        ]
        if non_numeric:
            t.reason = f"Not numeric, so this test does not apply: {', '.join(non_numeric)}."
            continue
        to_test.append((t, s, text))
        for v in names:
            if v not in text and v not in infinite:
                values = data[v].to_numpy(dtype=float, na_value=np.nan)
                finite = np.isfinite(values)
                infinite[v] = int(np.isinf(values).sum())
                bound = _far_bound(values)
                count = 0 if bound is None else int((finite & _far_rows(values, bound)).sum())
                if count > max(_FAR_ROWS, _FAR_SHARE * int(finite.sum())):
                    too_far[v], far[v], far_rows[v] = count, None, 0
                else:
                    far[v], far_rows[v] = bound, count
    size = max(_SAMPLE_ROWS, min_rows)
    for t, s, text in to_test:
        named_text = named_text or bool(text)
        held_far = sorted(v for v in {s["x"], s["y"], *s["given"]} if v in too_far)
        if held_far:
            # Codes or the column's own values: the data cannot tell, so no verdict is published.
            t.reason = _too_far_reason(
                ", ".join(f"'{c}' ({too_far[c]} of {len(data)} rows)" for c in held_far)
            )
            lost_by.append((t, [], s["x"] in text or s["y"] in text, [], False, _Noted()))
            continue
        token = _UNDECIDED.set([])
        try:
            # Each statement reads its own columns of the data, without a copy of all its rows.
            lost, without, unadjusted, noted = _test_by_group(
                t,
                s,
                data,
                text,
                min_rows,
                alpha,
                family,
                far,
            )
            if without is not None and t.state == "tested":
                _judge_without_one_row(t, without, alpha)
            if t.state == "tested" and not (
                math.isfinite(cast(float, t.p_value)) and math.isfinite(cast(float, t.strength))
            ):
                _untested(t, _ARITHMETIC_FAILED)
            short = t.state == "tested" and any(
                t.p_value == p for p in cast(List[float], _UNDECIDED.get())
            )
        except MemoryError:
            # One statement that runs out of memory leaves the others to be tested.
            lost, without, unadjusted, noted, short = [], None, [], _Noted(), False
            _untested(t, _OUT_OF_MEMORY)
        except np.linalg.LinAlgError:
            # One statement whose linear algebra fails leaves the others to be tested: until the
            # fifteenth check one value of 1e15 in a held number ended the whole call.
            lost, without, unadjusted, noted, short = [], None, [], _Noted(), False
            _untested(t, _ARITHMETIC_FAILED)
        except RuntimeError as error:
            # scipy.linalg reports a failed allocation as "Memory error in ...".
            if "memory error" not in str(error).lower():
                raise
            lost, without, unadjusted, noted, short = [], None, [], _Noted(), False
            _untested(t, _OUT_OF_MEMORY)
        finally:
            _UNDECIDED.reset(token)
        if noted.sampled_from and t.state != "tested":
            t.reason += (
                f" Counted in the random sample of {noted.size} of its {noted.sampled_from} "
                f"complete rows that a statement with more than {noted.size} is tested on"
                + (
                    f", with the {noted.added} rows of the groups of {noted.added_to} of which it "
                    f"is expected to take fewer than {_FLOOR_ROWS} rows or takes fewer than "
                    f"{_MIN_GROUP_ROWS}."
                    if noted.added
                    else "."
                )
            )
        lost_by.append((t, lost, s["x"] in text or s["y"] in text, unadjusted, short, noted))

    tested = [t for t in raw if t.state == "tested"]
    if len(tested) > MAX_TESTS:
        for t in tested[MAX_TESTS:]:
            t.state, t.reason, t.p_value, t.partial_correlation = (
                "not_tested",
                f"Only the first {MAX_TESTS} statements are tested in one run.",
                None,
                None,
            )
            t.test, t.strength, t.groups = "", None, {}
        tested = tested[:MAX_TESTS]
    # The warning names a column, and an assumption describes a test, only where
    # a statement was compared: tested, and within the cap.
    compared = [entry for entry in lost_by if entry[0].state == "tested"]
    tested_text = any(entry[2] for entry in compared)
    unadjusted_pairs: List[Tuple[str, str]] = []
    for entry in compared:
        for pair in entry[3]:
            if pair not in unadjusted_pairs:
                unadjusted_pairs.append(pair)
    if unadjusted_pairs:
        result.assumptions[0] += (
            " In at least one statement the rows or the limit of rows times terms do not carry the products of "
            f"these pairs beside the terms before them, or they pass the {_MAX_INTERACTION_TERMS} columns, so their joint relation is not "
            "adjusted for there: " + "; ".join(f"{a} and {b}" for a, b in unadjusted_pairs) + "."
        )
    uncombined_sets: List[List[str]] = []
    unvalued: List[str] = []
    bounded_pairs: List[str] = []
    for entry in compared:
        noted = entry[5]
        if noted.uncombined and noted.uncombined not in uncombined_sets:
            uncombined_sets.append(noted.uncombined)
        unvalued.extend(v for v in noted.unvalued if v not in unvalued)
        if noted.bounded and f"{entry[0].x} and {entry[0].y}" not in bounded_pairs:
            bounded_pairs.append(f"{entry[0].x} and {entry[0].y}")
    if uncombined_sets:
        result.assumptions[0] += (
            " In at least one statement the rows or the limit of rows times terms do not carry the combinations "
            "of the groups of these text columns held equal beside each number with its square and its cube, or "
            f"there are more than {_MAX_COMBINATIONS} of them, so what three or more of them do together is not "
            "adjusted for there: " + "; ".join(", ".join(v) for v in uncombined_sets) + "."
        )
    if unvalued:
        result.assumptions[0] += (
            " In at least one statement the rows or the limit of rows times terms do not carry a step at each "
            "value of these numbers beside the other terms, so a pattern over their values is followed there only "
            "by their square and cube and, where the rows and that limit leave room, by steps at their quantiles "
            "and the step chosen from the data for each tested variable: "
            + ", ".join(unvalued)
            + "."
        )
    if bounded_pairs:
        result.assumptions[0] += (
            f" In the statements of these pairs the rows carry more terms than {_ROW_TERMS} rows times terms "
            "allow, so fewer are used there (fewer steps, no combinations or a simpler level), and what they "
            "miss of a curve, step or joint relation that both tested variables follow can read as a "
            "contradiction there: " + "; ".join(bounded_pairs) + "."
        )
    if named_text:
        result.assumptions.append(
            "A column stored as text is compared by its groups, never as a quantity. Held equal, it enters with one "
            "0/1 column per group except the first, and these take part in the pairwise products; where two or "
            "more are held equal and the rows carry them beside each number held equal with its square and its "
            "cube, within the limit of rows times terms, one 0/1 column per combination of their groups that "
            f"occurs, except the first, takes their place, at most {_MAX_COMBINATIONS}, and the groups of each "
            "still take part in the products with numbers. Tested, all its groups are "
            "compared at once with a score test whose variance follows each row's fitted group shares, so it holds "
            f"when the other variable's spread changes with the variables held equal; groups with fewer than "
            f"{_MIN_GROUP_ROWS} rows are left out. Against a number this finds a difference between groups in the "
            "average, not a difference in spread only; against another text column, a difference in its mix of "
            "groups. The strength is on the same 0 to 1 scale."
        )
    if any(entry[0].test == "gcm" for entry in compared):
        result.assumptions.append(
            "Where both tested variables are numbers (or yes/no columns) and the limits below name no other test, "
            "the test is the generalised covariance measure (Shah and Peters 2020). Its variance is taken under "
            "the implied independence, from each row's fitted spread of both numbers (for a yes/no variable, its "
            "fitted rate), divided by one minus the row's leverage, so it holds when the spread of the two numbers "
            "moves with the terms of the adjustment and when many groups are held equal on few rows."
        )
    if compared:
        result.assumptions.append(
            "Where a statement's p-value is below the level and one row carries more than half of its "
            "score (three quarters of its statistic), the p-value is raised to that of the same test over the "
            "other rows where that is larger, "
            "so a contradiction does not rest on that row alone. Two variables of two values each, with only "
            "text or nothing held equal, are tested by Fisher's exact count of the rows where their rarer values "
            f"meet. Where few rows carry another statement (fewer than {_MIN_EXPECTED} rows expected in a "
            f"combination of categories, a score whose kurtosis exceeds 1/{_MIN_EXPECTED}, as a heavy tail or a "
            "rare value gives, or a number with a value beyond the bound that as many rows of normal noise cross "
            f"with chance 1/{round(1 / _OUTLIER)} where its spread is known, read against the spread the other "
            "rows give it on the variables held equal (clean data cross it more often, as that spread is "
            "estimated), as a data-entry error gives), two numbers both enter by the normal "
            "scores of the ranks of what a Huber fit on the variables held equal leaves of each. A group or a "
            "yes/no value against such a number takes its p-value from the chi-square where the normal scores of "
            f"the number's ranks leave the score's kurtosis at 1/{round(1 / _RANK_KURTOSIS)} or below, as about 150 "
            "rows of a rare group give, and otherwise from "
            "rearranging the rows within the groups held equal when only text or nothing is held equal, and from "
            "drawing each row's group or yes/no value from its fitted shares when a number is held equal; the "
            "number enters by the normal scores of the "
            "ranks of what a robust fit on the variables held equal leaves of it (a Huber fit, or with only text "
            "or nothing held equal its distance from the median of its group), and the one row where that is most "
            "extreme is left out. Categories against categories are rearranged the same way with only text or "
            "nothing held equal, and are not tested with a number held equal (text, or a number of two values, "
            f"with fewer than {_MIN_EXPECTED} rows expected in a combination). A rearranged or drawn p-value takes "
            "as many draws as Holm's threshold across the statements tested needs, within a limit of rows times "
            "draws."
        )
    if tested_text:
        result.assumptions.append(
            "The strength of a comparison by group is corrected for what chance alone adds, so with no link it is "
            "0 or near 0 for any number of groups."
        )
    sampled_pairs = [
        f"{entry[0].x} and {entry[0].y}" for entry in compared if entry[5].sampled_from
    ]
    if sampled_pairs:
        result.assumptions.append(
            f"Where a statement has more than {size} complete rows once the rows of the groups of a tested text "
            f"column with fewer than {_MIN_GROUP_ROWS} complete rows are left out, as all the rows leave them out, "
            f"it is tested on {size} of them, the first in a random order of its complete rows that comes from "
            "their values and the names of its columns, seeded by all of those rows together: the same rows give "
            "the same result in any order, and neither other columns nor other statements of the graph change "
            "which rows it takes, but one changed value, or one row more or less, draws another sample, so near "
            "the level a rerun can turn the verdict. Where one tested variable is text, every row of a group of "
            f"it of which those {size} are expected to take fewer than {_FLOOR_ROWS} rows, or take fewer than "
            f"{_MIN_GROUP_ROWS}, is tested too, and the strength and the signed correlation are estimates of "
            "those all the rows the sample is drawn from would give, each other row standing for as many rows as "
            "the sample's share leaves. Where both are text, "
            "a group with fewer than "
            f"{_MIN_GROUP_ROWS} rows in the sample is left out and the sample is drawn again from the rows of the "
            f"other groups, or where those are {size} or fewer, every row is tested. A link of strength below "
            "about 0.01 that all the rows would show can then pass at a level of 0.05, up to about 0.015 for a "
            "tested text column of many groups among many statements; at 0.001, below about 0.0125, up to about "
            "0.017. "
            "These statements were tested so: " + "; ".join(sampled_pairs) + "."
        )
    left_out: List[str] = []
    for entry in compared:
        for v in entry[1]:
            if v not in left_out:
                left_out.append(v)
    if left_out:
        result.warnings.append(
            f"Groups with fewer than {_MIN_GROUP_ROWS} rows (in the sample, where one was drawn) were left out, "
            f"with their rows, where these columns were compared by group: {', '.join(left_out)}."
        )
    # Holm step-down adjustment, monotone. Every tested statement has a p-value:
    # its state is "tested" only after the p-value was computed, so there is
    # no missing value to stand in for.
    pvals: List[float] = [cast(float, t.p_value) for t in tested]
    order = sorted(range(len(tested)), key=lambda i: pvals[i])
    running = 0.0
    m = len(tested)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        tested[i].p_value_holm = running
    for t in tested:
        if cast(float, t.p_value_holm) < alpha:
            t.state = "contradicted"
            if cast(float, t.strength) < WEAK_LINK:
                # Said, not hidden: with many rows a slight misfit of the adjustment is
                # significant too, and a weak real link can still matter for fairness.
                t.reason = (
                    f"A weak link (strength below {WEAK_LINK}). With this many rows a slight misfit of the "
                    "adjustment can be significant: check whether a real link is plausible here."
                )
        else:
            t.state = "consistent"
    for t, _, _, _, short, _ in lost_by:
        if short and t.state == "consistent":
            # Its p-value stayed in Holm's family; too few draws to tell whether it reaches its threshold.
            reached = np.format_float_positional(float(f"{cast(float, t.p_value):.2g}"), trim="-")
            t.state, t.p_value, t.p_value_holm, t.partial_correlation, t.strength = (
                "not_tested",
                None,
                None,
                None,
                None,
            )
            t.reason = (
                "Telling this statement apart at the level, across the statements tested, needs more draws "
                f"than the limit of rows times draws allows (the draws made give it a p-value of {reached}, at or "
                f"below the level), so this test does not apply: {t.x}, {t.y}."
            )
            t.test, t.groups = "", {}
    # Each warning names a column only where a statement that reads it was compared, as the note before
    # ``compared`` says. Until the twentieth check the infinite warning named every column that holds one.
    read = {v for entry in compared for v in (entry[0].x, entry[0].y, *entry[0].given)}
    infinite_read = {c: k for c, k in infinite.items() if k and c in read}
    if infinite_read:
        result.warnings.append(
            _infinite_cells_sentence(
                ", ".join(
                    f"'{c}' ({k} of {len(data)} rows)" for c, k in sorted(infinite_read.items())
                )
            )
        )
    left = {c: k for c, k in far_rows.items() if k and c in read}
    if left:
        result.warnings.append(
            _far_cells_sentence(
                ", ".join(f"'{c}' ({k} of {len(data)} rows)" for c, k in sorted(left.items()))
            )
        )
    result.tests = raw
    return result


def e_value_from_risk_ratio(rr: float) -> Optional[float]:
    """E-value of a risk ratio (VanderWeele and Ding 2017); None for an undefined ratio.

    None also when the E-value is too large for a float (a ratio above about
    9e307, or below its reciprocal): that number is defined but cannot be
    written, and infinity would read as "no confounder could explain this".

    P2 re-audit R-05, 2026-11-30. ``r * (r - 1)`` overflowed for r above about
    1.34e154, so a finite, defined ratio returned inf where the E-value is
    about 2r (1e200 gave inf for 2e200), and ``e_value_for_estimate`` published
    that inf beside a finite risk_ratio. ``sqrt(r) * sqrt(r - 1)`` is the same
    number without the overflowing product.

    A boolean is refused with ``TypeError``, as text is (G2-R audit, 2026-12-01):
    ``True`` was read as the ratio 1 and answered 1.0, "no confounding needed",
    for a flag that is no ratio at all.
    """
    if isinstance(rr, (bool, np.bool_)):
        raise TypeError(
            f"e_value_from_risk_ratio: the risk ratio is a boolean ({rr!r}), not a number; "
            "pass the ratio of two risks."
        )
    if rr is None or not math.isfinite(rr) or rr <= 0:
        return None
    r = rr if rr >= 1.0 else 1.0 / rr
    e_value = r + math.sqrt(r) * math.sqrt(r - 1.0)
    return float(e_value) if math.isfinite(e_value) else None


def _treatment_groups(treatment: Optional[pd.Series]) -> Tuple[Optional[pd.Series], bool]:
    """The treatment as group labels, and whether those labels are numbers.

    A treatment stored as text (see ``_groups._is_group_column``) is read as the
    text of each cell that holds a value; any other as numbers. Before, the
    treatment was always read as numbers, so the two groups of a text treatment
    became NaN: a continuous outcome fell back to the outcome's spread over every
    row (an E-value of 3.8899 where the same groups coded 0/1 gave 4.4892, under
    the same method label) and a 0/1 outcome was refused as if the attribute did
    not hold two values (P2 audit, 2026-11-29).
    """
    if treatment is None:
        return None, True
    if _is_group_column(treatment):
        return treatment.astype(str).where(treatment.notna()), False
    return pd.to_numeric(treatment, errors="coerce"), True


def _pooled_sd(outcome: pd.Series, treatment: Optional[pd.Series]) -> Optional[float]:
    """The pooled within-group SD of ``outcome`` over a two-valued ``treatment``, or None.

    The two groups are read whatever their coding: 0/1, -1/1, 1/2 or two texts.
    """
    labels, _ = _treatment_groups(treatment)
    if labels is None:
        return None
    joined = pd.DataFrame({"y": pd.to_numeric(outcome, errors="coerce"), "t": labels}).dropna()
    levels = sorted(set(joined["t"].tolist()))
    if len(levels) != 2:
        return None
    parts = [joined.loc[joined["t"] == v, "y"] for v in levels]
    if min(len(p) for p in parts) < 2:
        return None
    pooled = sum((len(p) - 1) * float(p.var(ddof=1)) for p in parts) / (len(joined) - 2)
    return math.sqrt(pooled)


def _per_step_sentence(lo: str, hi: str, steps: str) -> str:
    """A per-step estimate of an attribute of two numbers, read as the gap between them."""
    return (
        f"The attribute holds the two values {lo} and {hi}, read as the reference group {lo} "
        f"and the group {hi}: the estimate, for one step up, was multiplied by {steps} to give "
        f"the gap between them."
    )


def e_value_for_estimate(
    estimate: Optional[float],
    outcome: pd.Series,
    treatment: Optional[pd.Series] = None,
    *,
    per_step: bool = False,
) -> Dict[str, Any]:
    """The E-value of an effect estimate on ``outcome``, with how it was computed.

    A 0/1 outcome with a two-valued ``treatment``: the estimate is a risk
    difference, turned into a risk ratio against the outcome's rate in the
    treatment's lower-coded group (a risk of 1 included). Any other numeric
    outcome: the standardised difference d = estimate / sd and RR = exp(0.91 d),
    where sd is the pooled standard deviation of the outcome within the two
    groups of a two-valued ``treatment`` (each with 2 rows or more), else the
    outcome's own. Measured before on four groups: d was read against the
    outcome's spread over every row and group (1.928 where the two groups
    compared pool to 1.725), so the E-value was 3.1643 where it is 3.4633.
    Undefined cases answer None with the reason, never a number.

    The two groups of ``treatment`` are read whatever their coding, text
    included. A 0/1 outcome with a text treatment is refused: nothing says which
    group the risk difference is measured from. An outcome holding an infinite
    value is refused with that reason.

    ``per_step``: the estimate is for one step up in a treatment that holds
    numbers (the refutation suite's and the decomposition's estimate for such an
    attribute). With exactly two values a < b that are not one step apart, it is
    multiplied by b - a to give the gap between the two groups, and ``mapping``
    and ``note`` state the reading. Before, an attribute coded -1/1 or 0/2 had
    its E-value read from half the group gap (3.0581 where 0/1 coding gave
    4.7528 on the same data).
    """
    out: Dict[str, Any] = {"e_value": None, "risk_ratio": None, "method": None, "reason": ""}
    if estimate is None or not math.isfinite(float(estimate)):
        out["reason"] = "There is no estimate to compute an E-value for."
        return out
    y = pd.to_numeric(outcome, errors="coerce").dropna()
    if len(y) < 2:
        out["reason"] = "The outcome has too few numeric values."
        return out
    if not np.isfinite(y.to_numpy(dtype=float)).all():
        out["reason"] = (
            "The outcome holds an infinite value, so its risks and spread are not defined."
        )
        return out
    labels, numeric = _treatment_groups(treatment)
    levels = sorted(set(labels.dropna().tolist())) if labels is not None else []
    if per_step and numeric and len(levels) == 2 and float(levels[1]) - float(levels[0]) != 1.0:
        lo, hi = float(levels[0]), float(levels[1])
        estimate = float(estimate) * (hi - lo)
        out["mapping"] = {f"{lo:g}": 0, f"{hi:g}": 1}
        out["note"] = _per_step_sentence(f"{lo:g}", f"{hi:g}", f"{hi - lo:g}")
    values = set(np.unique(y.to_numpy()).tolist())
    if values <= {0.0, 1.0}:
        if len(levels) != 2:
            out["reason"] = (
                "A 0 or 1 outcome needs a two-valued attribute to read the baseline risk from."
            )
            return out
        if not numeric:
            out["reason"] = (
                "A 0 or 1 outcome needs to know which group of the attribute is the reference, "
                "and an attribute stored as text does not say: code it 0/1, with 0 for the "
                "reference group."
            )
            return out
        joined = pd.DataFrame({"y": pd.to_numeric(outcome, errors="coerce"), "t": labels}).dropna()
        base = joined.loc[joined["t"] == levels[0], "y"]
        if len(base) < 2:
            out["reason"] = "Too few rows in the reference group to read its risk."
            return out
        p0 = float(base.mean())
        p1 = p0 + float(estimate)
        # A risk of exactly 1 is a risk (its ratio to p0 is finite); 0 is not, for p0
        # (no ratio) nor for p1 (an infinite E-value). Before, p1 == 1 was refused.
        if not (0.0 < p0 <= 1.0 and 0.0 < p1 <= 1.0):
            out["reason"] = (
                "The estimate implies a risk outside 0 to 1, so no risk ratio is defined."
            )
            return out
        rr = p1 / p0
        out["method"] = "risk_ratio_from_risk_difference"
    else:
        sd = _pooled_sd(outcome, treatment)
        if sd is None:
            sd = float(y.std(ddof=1))
        if sd == 0.0 or not math.isfinite(sd):
            out["reason"] = "The outcome does not vary."
            return out
        exponent = 0.91 * float(estimate) / sd
        # exp() raises OverflowError above about 709.78 and gives 0.0 below about
        # -745: either way the ratio is not a float, and an E-value from 0.0 or
        # an exception is not one either.
        if not -745.0 < exponent < 709.0:
            out["reason"] = (
                "The standardised difference is too large for its risk ratio to be "
                "written as a number."
            )
            return out
        rr = math.exp(exponent)
        out["method"] = "standardised_difference_exp_0.91d"
    out["risk_ratio"] = float(rr)
    out["e_value"] = e_value_from_risk_ratio(rr)
    if out["e_value"] is None:
        out["reason"] = "The E-value of this risk ratio is too large to be written as a number."
    return out
