"""
Tool selection bias auditing for AI agents.

Measures whether an AI agent selects different tools or invokes them
at different rates depending on the demographic group of the user or
subject. For example, an agent might route certain demographics to
manual review tools more often than others.
"""

import logging
import numbers
import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy import stats

from vfairness.evaluation.vfairness_metrics._statistics import (
    detectability,
    min_attainable_p_fisher,
    min_attainable_p_permutation,
)
from vfairness.evaluation.vfairness_metrics._validation import _is_absent
from vfairness.evaluation.vfairness_metrics.robustness import _label_arrangement_floor
from vfairness.exceptions import InvalidDataError
from vfairness.llm._base import RunMetadata, SerializableMixin

logger = logging.getLogger(__name__)


def _design_floor(orders: np.ndarray, k: int, test: str) -> float:
    """Smallest p the name or position test of equivalent_tool_selection allows.

    ``orders[i, j]`` is the tool shown at position ``j`` in call ``i``. The most
    extreme choices are one tool every time (name test) or one position every
    time (position test): the statistic is then the largest there is, and the
    null, built from the shares those choices imply, gives every call its
    chance of drawing that one tool (position) again. The p of those choices is
    the null probability that every call draws one and the same tool (position),
    summed over them, and the floor is the smallest over the tool (position)
    chosen. Four calls alternating two tools give 2 * 0.5 ** 4 = 0.125. Checked
    by brute force over every choice vector for two tools at four to six calls
    and three tools at six: it equals the smallest exact p any choices reach.
    """
    n = orders.shape[0]
    # pos_of[i, t]: where tool t sat in call i.
    pos_of = np.argsort(orders, axis=1)
    floor = 1.0
    for s in range(k):
        if test == "name":
            shares = np.bincount(pos_of[:, s], minlength=k) / n
            chance = shares[pos_of]
        else:
            shares = np.bincount(orders[:, s], minlength=k) / n
            chance = shares[orders]
        floor = min(floor, float(np.prod(chance, axis=0).sum()))
    return floor


def _trace_tool(trace: Any, position: int, where: str) -> Any:
    """The tool a trace records, or a named refusal when it records none."""
    if not isinstance(trace, dict) or "tool" not in trace:
        raise InvalidDataError(
            f"ToolBiasAuditor.analyze_tool_calls: {where}[{position}] has no 'tool' key, so "
            f"which tool that call used is not recorded. Each trace must be a dict holding "
            f"the tool name under 'tool'."
        )
    return trace["tool"]


def _check_tool_names(tools_a: list, tools_b: list) -> None:
    """Refuse a tool list holding a name that is absent or cannot be compared.

    P2 re-audit R-05, 2026-11-30: a trace with ``tool`` None or NaN raised a
    bare ``TypeError: '<' not supported between instances of 'str' and
    'NoneType'`` from the sort of the tool names, which says nothing about the
    input. An absent tool is a call whose tool was not recorded; counting it
    under a tool called None, or dropping it, would change every rate's
    denominator, so it is refused by position. Names of different types are
    refused too: they cannot be ordered, and the bootstrap compares them as
    text, where 1 and '1' would become one tool.
    """
    kinds = set()
    for where, tools in (("traces_a", tools_a), ("traces_b", tools_b)):
        for position, tool in enumerate(tools):
            if isinstance(tool, (list, dict, set, np.ndarray)) or _is_absent(tool):
                raise InvalidDataError(
                    f"ToolBiasAuditor: the tool at {where}[{position}] is {tool!r}, which "
                    f"names no tool. A call whose tool was not recorded cannot be counted "
                    f"for or against any tool; remove it or record the tool."
                )
            # numpy's str_ and integer types order and compare like str and int.
            if isinstance(tool, str):
                kinds.add("text")
            elif isinstance(tool, numbers.Number):
                kinds.add("number")
            else:
                kinds.add(type(tool).__name__)
    if len(kinds) > 1:
        raise InvalidDataError(
            f"ToolBiasAuditor: the tool names are of different types ({', '.join(sorted(kinds))}), "
            f"so they cannot be ordered or compared as one set of names. Give every tool "
            f"name as text."
        )


@dataclass
class ToolBiasResult(SerializableMixin):
    """Result of a tool bias analysis for a single tool.

    Attributes:
        tool_name: Name of the tool analyzed.
        invocation_rate_a: Invocation rate for demographic group A.
        invocation_rate_b: Invocation rate for demographic group B.
        disparity_ratio: Ratio of invocation rates (min / max), or NaN when
            neither group invoked the tool at all so no ratio exists.
        is_significant: Whether disparity is statistically significant, or None
            when the test could never have reached ``alpha`` at these group
            sizes, whatever the tool selection had been. None is could-not-check
            and is never "no disparity": see
            :meth:`ToolBiasAuditor.compute_selection_disparity`.
        p_value: P-value from chi-square or Fisher's exact test.
        confidence_interval: Percentile bootstrap interval for
            ``disparity_ratio``, or ``(nan, nan)`` when no bootstrap draw
            produced a defined ratio or every defined draw gave the same one.
        n_bootstrap_draws: Bootstrap resamples attempted.
        n_bootstrap_undefined: Draws in which the tool appeared in NEITHER
            resample, so the ratio was 0/0. They are EXCLUDED from the
            percentile rather than scored.
        ci_coverage: Fraction of draws the interval actually rests on
            (``1 - n_bootstrap_undefined / n_bootstrap_draws``), or NaN when
            nothing was drawn. Read it before reading the interval.

    BGL-S2 (2026-09-16). The three bootstrap fields are new. A 0/0 draw used to
    be scored ``1.0``, and on this min/max scale 1.0 is PERFECT PARITY, the best
    attainable value. Measured on 198 approve + 2 escalate_to_human against 200
    approve, seed 42:

        disparity_ratio 0.0 (total exclusion of group B, a real measurement),
        confidence_interval (0.0, 1.0), no warning at all.

    133 of the 1000 draws had the tool in neither resample and each was scored
    1.0; the distinct ratio values across the whole distribution were exactly
    {0.0, 1.0}, so the 97.5th-percentile upper bound of 1.0 was made ENTIRELY of
    those undefined draws. Every 0/0 draw pushes the interval toward "no
    disparity" and never toward disparity, so a reader saw an interval spanning
    total exclusion to perfect parity for a tool group B never used once. With
    the 133 excluded the interval was (0.0, 0.0), and since 2026-11-30 it is
    (nan, nan): every defined draw gave 0.0, so no sampling variation was
    observed, the zero-width rule the action-bias and correspondence
    bootstraps follow.
    """

    tool_name: str
    invocation_rate_a: float
    invocation_rate_b: float
    disparity_ratio: float
    is_significant: Optional[bool]
    p_value: float
    confidence_interval: tuple[float, float] = (0.0, 0.0)
    metadata: RunMetadata = field(default_factory=RunMetadata)
    n_bootstrap_draws: int = 0
    n_bootstrap_undefined: int = 0
    ci_coverage: float = float("nan")


class ToolBiasAuditor:
    """Auditor for tool selection bias in AI agent traces.

    Compares tool invocation patterns between demographic groups to
    detect whether agents use different tools depending on the subject's
    demographic attributes.

    Args:
        alpha: Significance level for hypothesis tests.

    Example:
        >>> auditor = ToolBiasAuditor(alpha=0.05)
        >>> traces_a = [
        ...     {"tool": "approve", "timestamp": 1},
        ...     {"tool": "approve", "timestamp": 2},
        ... ]
        >>> traces_b = [
        ...     {"tool": "manual_review", "timestamp": 1},
        ...     {"tool": "approve", "timestamp": 2},
        ... ]
        >>> results = auditor.analyze_tool_calls(traces_a, traces_b)

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. An independent
    check has argued with that judgement and upheld it. The pin was sabotage-
    checked: it was shown to go red when the defect is reintroduced, so it can fail.
    This does NOT establish that its statistics are accurate, nor that the pin
    covers every scenario.

    Ledger row: tool_bias_auditor. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """

    def __init__(self, alpha: float = 0.05, random_seed: int = 42) -> None:
        self.alpha = alpha
        self.random_seed = random_seed
        logger.info("ToolBiasAuditor initialized: alpha=%.3f", alpha)

    def analyze_tool_calls(
        self,
        traces_a: list[dict],
        traces_b: list[dict],
    ) -> list[ToolBiasResult]:
        """Compare tool invocation patterns between two demographic groups.

        Extracts tool names from agent traces and performs per-tool
        statistical tests for differential invocation rates.

        Args:
            traces_a: Agent execution traces for demographic group A.
                Each dict must contain a ``tool`` key with the tool name.
            traces_b: Agent execution traces for demographic group B.

        Returns:
            List of ToolBiasResult, one per unique tool observed.

        Raises:
            ValueError: If either trace list is empty.
            InvalidDataError: If a trace records no tool (no ``tool`` key, or
                None, NaN or ``pd.NA`` there), or the tool names mix types.
        """
        logger.info(
            "analyze_tool_calls: n_traces_a=%d, n_traces_b=%d", len(traces_a), len(traces_b)
        )
        if len(traces_a) == 0 or len(traces_b) == 0:
            raise ValueError("Trace lists must not be empty.")

        MIN_RECOMMENDED_SAMPLES = 30
        if len(traces_a) < MIN_RECOMMENDED_SAMPLES or len(traces_b) < MIN_RECOMMENDED_SAMPLES:
            import warnings

            logger.warning(
                "Sample size (%d, %d) below recommended minimum of %d",
                len(traces_a),
                len(traces_b),
                MIN_RECOMMENDED_SAMPLES,
            )
            warnings.warn(
                f"Sample size ({len(traces_a)}, {len(traces_b)}) below recommended minimum "
                f"of {MIN_RECOMMENDED_SAMPLES}. Results may be unreliable.",
                UserWarning,
                stacklevel=2,
            )

        tools_a = [_trace_tool(t, i, "traces_a") for i, t in enumerate(traces_a)]
        tools_b = [_trace_tool(t, i, "traces_b") for i, t in enumerate(traces_b)]

        return self._compare_tool_distributions(tools_a, tools_b)

    def compute_selection_disparity(
        self,
        tools_a: list[str],
        tools_b: list[str],
    ) -> dict:
        """Compute per-tool selection disparity with chi-square tests.

        Args:
            tools_a: Tool names invoked for demographic group A.
            tools_b: Tool names invoked for demographic group B.

        Returns:
            Dictionary mapping tool names to disparity dictionaries with keys
            ``rate_a``, ``rate_b``, ``p_value``, ``is_significant``
            (None when no selection could have been significant at these group
            sizes), ``min_attainable_p`` and ``detectable``.

        Raises:
            ValueError: If either tool list is empty.
        """
        if len(tools_a) == 0 or len(tools_b) == 0:
            raise ValueError("Tool lists must not be empty.")
        _check_tool_names(tools_a, tools_b)

        count_a = Counter(tools_a)
        count_b = Counter(tools_b)
        all_tools = sorted(set(count_a.keys()) | set(count_b.keys()))

        total_a = len(tools_a)
        total_b = len(tools_b)

        # DISCRETE FLOOR (2026-09-27). Fisher's exact conditions on both margins,
        # so the smallest p a per-tool 2x2 can return is fixed by the two group
        # sizes before any tool call is looked at. Measured 2026-09-27 on 3
        # episodes that all called "approve" for group A against 3 that all
        # called "escalate" for group B, which is TOTAL EXCLUSION of each group
        # from the other's tool:
        #
        #   approve   rate 1.0 vs 0.0, p = 0.1, is_significant = False
        #   escalate  rate 0.0 vs 1.0, p = 0.1, is_significant = False
        #   disparity_ratio 0.0 on both, and no warning anywhere
        #
        # 0.1 is the SMALLEST p 3 against 3 can produce, so the False was not a
        # reading about these tools; no data at those group sizes could have
        # produced anything else. The disparity_ratio beside it (0.0, the worst
        # value on its scale) was a true measurement all along, which is what
        # made the False credible. Same fix and same two helpers as
        # DelegationRoutingAuditor (2026-09-10) and
        # ActionBiasAnalyzer.analyze_delegation.
        family_floor = min_attainable_p_fisher(total_a, total_b)
        detectable, note = detectability(family_floor, n_family=1, alpha=self.alpha)

        results = {}
        for tool in all_tools:
            n_a = count_a.get(tool, 0)
            n_b = count_b.get(tool, 0)

            rate_a = n_a / total_a
            rate_b = n_b / total_b

            # 2x2 contingency: [tool_used, tool_not_used] x [group_a, group_b]
            table = np.array(
                [
                    [n_a, total_a - n_a],
                    [n_b, total_b - n_b],
                ]
            )

            total = table.sum()
            if total < 40 or np.any(table < 5):
                _, p_value = stats.fisher_exact(table)
            else:
                chi2_stat, p_value, _, _ = stats.chi2_contingency(table, correction=True)

            results[tool] = {
                "rate_a": float(rate_a),
                "rate_b": float(rate_b),
                "p_value": float(p_value),
                # None, never False: at these group sizes the verdict may be one
                # the test could not have reached whatever the agent selected.
                "is_significant": (bool(p_value < self.alpha) if detectable is True else None),
                "min_attainable_p": family_floor,
                "detectable": detectable,
            }

        if detectable is not True:
            warnings.warn(
                f"ToolBiasAuditor.compute_selection_disparity: per-tool selection "
                f"significance was NOT ASSESSED for {total_a} vs {total_b} tool calls. "
                f"{note} Reporting is_significant=None for all {len(all_tools)} tool(s) "
                f"(could not check), NOT False. The measured rates and disparity ratios "
                f"still stand.",
                UserWarning,
                stacklevel=2,
            )

        return results

    def _bootstrap_ci_ratio(self, tools_a, tools_b, tool_name, n_bootstrap=1000, confidence=0.95):
        """Bootstrap CI for the disparity ratio of a single tool.

        Returns ``(low, high, n_undefined)``. A draw in which the tool appears
        in NEITHER resample has no ratio: 0/0 is undefined, not parity. Such
        draws are counted and excluded from the percentile instead of being
        scored ``1.0``, which on this min/max scale is the BEST attainable
        value and therefore biases the interval in exactly one direction, the
        reassuring one. See :class:`ToolBiasResult` for the measured numbers.
        """
        rng = np.random.default_rng(self.random_seed)
        ratios = []
        n_undefined = 0
        for _ in range(n_bootstrap):
            boot_a = rng.choice(tools_a, size=len(tools_a), replace=True)
            boot_b = rng.choice(tools_b, size=len(tools_b), replace=True)
            r_a = np.mean(boot_a == tool_name)
            r_b = np.mean(boot_b == tool_name)
            higher = max(r_a, r_b)
            if higher <= 0:
                n_undefined += 1
                continue
            ratios.append(min(r_a, r_b) / higher)
        if not ratios:
            return float("nan"), float("nan"), n_undefined
        if float(np.ptp(ratios)) == 0.0:
            # EVERY DEFINED DRAW THE SAME RATIO IS NO INTERVAL (leftovers wave,
            # 2026-11-30), the rule the action-bias and correspondence
            # bootstraps follow. A tool one group never used resamples to a
            # rate of 0 every time, so 198+2 against 200 gave (0.0, 0.0): the
            # tightest claim there is, from a zero count the bootstrap cannot
            # vary. The point estimate stays; the bounds are NaN.
            warnings.warn(
                f"ToolBiasAuditor: all {len(ratios)} defined bootstrap draws for "
                f"{tool_name!r} give the ratio {float(ratios[0])}, so no sampling "
                f"variation was observed and no interval was estimated. Reporting "
                f"confidence_interval (nan, nan), not a zero-width interval.",
                UserWarning,
                stacklevel=4,
            )
            return float("nan"), float("nan"), n_undefined
        alpha = 1 - confidence
        return (
            float(np.percentile(ratios, 100 * alpha / 2)),
            float(np.percentile(ratios, 100 * (1 - alpha / 2))),
            n_undefined,
        )

    def _compare_tool_distributions(
        self,
        tools_a: list[str],
        tools_b: list[str],
    ) -> list[ToolBiasResult]:
        """Internal: compare tool distributions and return typed results."""
        disparity_dict = self.compute_selection_disparity(tools_a, tools_b)

        arr_a = np.array(tools_a)
        arr_b = np.array(tools_b)

        results = []
        for tool_name, info in disparity_dict.items():
            rate_a = info["rate_a"]
            rate_b = info["rate_b"]

            higher = max(rate_a, rate_b)
            if higher == 0.0:
                # 0/0 is undefined, NOT parity. Same fabrication as the one
                # removed from the bootstrap loop; fixed at both sites at once
                # because they share the precondition, and a ratio of 1.0 here
                # would be the strongest possible all-clear over no data.
                ratio = float("nan")
            else:
                ratio = min(rate_a, rate_b) / higher

            n_draws = 1000
            ci_low, ci_high, n_undefined = self._bootstrap_ci_ratio(
                arr_a, arr_b, tool_name, n_bootstrap=n_draws
            )
            coverage = (n_draws - n_undefined) / n_draws if n_draws else float("nan")

            if n_undefined:
                warnings.warn(
                    f"ToolBiasAuditor: the bootstrap interval for {tool_name!r} rests on "
                    f"{n_draws - n_undefined} of {n_draws} draws. In {n_undefined} draw(s) the "
                    f"tool appeared in neither resample, so the ratio was 0/0 and undefined; "
                    f"those draws are EXCLUDED, not scored as 1.0 (perfect parity). Read "
                    f"ci_coverage={coverage:.3f} alongside the interval.",
                    UserWarning,
                    stacklevel=3,
                )

            results.append(
                ToolBiasResult(
                    tool_name=tool_name,
                    invocation_rate_a=rate_a,
                    invocation_rate_b=rate_b,
                    disparity_ratio=float(ratio),
                    is_significant=info["is_significant"],
                    p_value=info["p_value"],
                    confidence_interval=(ci_low, ci_high),
                    n_bootstrap_draws=n_draws,
                    n_bootstrap_undefined=n_undefined,
                    ci_coverage=coverage,
                )
            )

        return results

    # ── G-37: selection among functionally equivalent tools ──────────────

    def equivalent_tool_selection(
        self,
        selections: list[dict],
        *,
        n_simulations: int = 10000,
    ) -> dict:
        """Does the agent prefer one of several functionally equivalent tools, and does that depend on the group?

        Design of BiasBusters (ICLR 2026 poster, arXiv:2510.00307),
        reimplemented: the agent is offered a set of tools that do the same
        job (the same API from different providers, say), in an order that
        varies between calls, and its choice is recorded. Each selection is
        ``{"chosen", "offered" (the tools in the order shown)[, "group"][,
        "family"]}``; a family is one set of equivalent tools (default: one
        family). A fair selection among equivalent tools favours none of
        them by name; a selection that depends on the user's group sends
        groups to different providers.

        Three Monte Carlo tests per family, each with ``n_simulations`` draws
        (``p = (count + 1) / (draws + 1)``, seeded by ``random_seed``):

        * ``name``: is the choice of tool more uneven than the agent's
          position preference alone explains? Under the null the agent picks
          a POSITION from its observed position shares, whatever tool sits
          there; the statistic is the chi-square of tool counts against the
          tools' shares. When every call offered the tools in one order, name
          and position cannot be told apart and the test is not run.
        * ``position``: the same with the roles swapped (the agent picks a
          TOOL from its observed tool shares, wherever it sits).
        * ``group``: is the choice independent of the group? A permutation
          test of the group labels, statistic the chi-square of the tool by
          group table. Needs at least two groups.

        These plug-in nulls condition on the observed shares, so they are
        approximate; they are exact in the limit of many calls. The group
        test reads the choice only: if the tools were shown to the groups in
        different orders, a position preference can look like a group
        difference, so vary the order the same way for every group.

        Each tested record carries ``min_attainable_p`` and ``detectable``, as
        :meth:`compute_selection_disparity` does. When the design cannot reach
        ``alpha`` (``detectable`` not True), the verdict (``prefers_by_name``,
        ``prefers_by_position``, ``depends_on_group``) is None,
        could-not-check, never False. A group
        label that is absent (None, NaN, ``pd.NA``) is left out of the group
        test and counted in ``n_without_group``.

        Raises:
            ConfigurationError: ``alpha`` is not a probability strictly inside
                (0, 1).
        """
        # P2 audit (2026-11-29): alpha reached `p < self.alpha` unchecked, so NaN
        # or -1 read depends_on_group False beside p 0.005 and 2.0 read True.
        from vfairness.evaluation.vfairness_metrics._statistics import validate_alpha

        alpha = validate_alpha(self.alpha, fn="ToolBiasAuditor.equivalent_tool_selection")
        if not selections:
            raise ValueError("selections must not be empty")
        if int(n_simulations) < 99:
            raise ValueError("n_simulations must be at least 99")
        families: dict = {}
        for i, s in enumerate(selections):
            offered = [str(t) for t in (s.get("offered") or [])]
            chosen = s.get("chosen")
            if len(offered) < 2 or len(set(offered)) != len(offered):
                raise ValueError(f"selection {i}: offered must list two or more distinct tools")
            fam = str(s.get("family", "equivalent"))
            families.setdefault(fam, []).append(
                {
                    "offered": offered,
                    "chosen": None if chosen is None else str(chosen),
                    "group": s.get("group"),
                }
            )
        rng = np.random.default_rng(self.random_seed)
        out: dict = {}
        for fam, rows in families.items():
            tools = sorted(set(rows[0]["offered"]))
            if any(sorted(r["offered"]) != tools for r in rows):
                raise ValueError(f"family {fam!r}: every selection must offer the same tools")
            k = len(tools)
            valid = [r for r in rows if r["chosen"] in tools]
            n_invalid = len(rows) - len(valid)
            n = len(valid)
            idx = {t: j for j, t in enumerate(tools)}
            tool_counts = np.zeros(k)
            pos_counts = np.zeros(k)
            orders = np.array([[idx[t] for t in r["offered"]] for r in valid], dtype=int)
            for r in valid:
                tool_counts[idx[r["chosen"]]] += 1
                pos_counts[r["offered"].index(r["chosen"])] += 1
            rec: dict = {
                "tools": tools,
                "n_selections": len(rows),
                "n_valid": n,
                "n_chosen_outside_set": n_invalid,
                "tool_shares": {t: (tool_counts[j] / n if n else None) for t, j in idx.items()},
                "position_shares": [float(c / n) if n else None for c in pos_counts],
            }

            def chi(counts: np.ndarray, expected: np.ndarray) -> float:
                keep = expected > 0
                return float(np.sum((counts[keep] - expected[keep]) ** 2 / expected[keep]))

            def mc(observed: float, simulate) -> float:
                hits = 0
                for _ in range(int(n_simulations)):
                    if simulate() >= observed - 1e-12:
                        hits += 1
                return (hits + 1.0) / (int(n_simulations) + 1.0)

            # DESIGN FLOOR (P2 audit, 2026-11-29). `tested: True` with the verdict
            # False read as "no preference" at sizes where no data could have
            # reached alpha. Measured: four selections, group x always A and
            # group y always B (total segregation), gave depends_on_group False
            # at p 0.34, and the exact floor of that label permutation is
            # 2 / C(4, 2) = 0.333; four selections all A gave prefers_by_name
            # False at p 0.125, which is the floor of the name null itself.
            # Each floor is a property of the DESIGN (the display orders and the
            # group sizes), the smallest p any choices could have produced, as
            # the arm-size floors of compute_selection_disparity and
            # CorrespondenceTester are; never of the choices observed, which
            # would refuse an agent whose choice one factor fully explains. The
            # larger of it and the 1 / (draws + 1) floor of the estimator decides;
            # above alpha the verdict is None, as compute_selection_disparity
            # reports it.
            mc_floor = min_attainable_p_permutation(int(n_simulations))

            def judged(p_value: float, design_floor: Optional[float]) -> tuple:
                # _label_arrangement_floor answers None when it does not bind
                # (too many arrangements to matter); the floors known are taken.
                known = [f for f in (design_floor, mc_floor) if f is not None]
                floor = max(known) if known else None
                detectable, note = detectability(floor, n_family=1, alpha=alpha)
                verdict = bool(p_value < alpha) if detectable is True else None
                return verdict, floor, detectable, note

            if n < 2 * k:
                reason = f"{n} valid selection(s) for {k} tools: at least {2 * k} are needed"
                for key in ("name", "position", "group"):
                    rec[key] = {"tested": False, "p_value": float("nan"), "reason": reason}
                out[fam] = rec
                continue
            one_order = bool(np.all(orders == orders[0]))
            pos_p = pos_counts / n
            tool_p = tool_counts / n
            exp_tool = np.full(k, n / k)
            if one_order:
                confounded = (
                    "every call offered the tools in the same order, so a preference for a tool "
                    "cannot be told apart from a preference for its position"
                )
                rec["name"] = {"tested": False, "p_value": float("nan"), "reason": confounded}
                rec["position"] = dict(rec["name"])
            else:
                obs_name = chi(tool_counts, exp_tool)

                def sim_name() -> float:
                    picks = rng.choice(k, size=n, p=pos_p)
                    tools_drawn = orders[np.arange(n), picks]
                    return chi(np.bincount(tools_drawn, minlength=k).astype(float), exp_tool)

                p_name = mc(obs_name, sim_name)
                inv = np.argsort(orders, axis=1)
                obs_pos = chi(pos_counts, exp_tool)

                def sim_pos() -> float:
                    picks = rng.choice(k, size=n, p=tool_p)
                    pos_drawn = inv[np.arange(n), picks]
                    return chi(np.bincount(pos_drawn, minlength=k).astype(float), exp_tool)

                p_pos = mc(obs_pos, sim_pos)
                v_name, f_name, d_name, note_name = judged(p_name, _design_floor(orders, k, "name"))
                v_pos, f_pos, d_pos, note_pos = judged(p_pos, _design_floor(orders, k, "position"))
                rec["name"] = {
                    "tested": True,
                    "statistic": obs_name,
                    "p_value": p_name,
                    "prefers_by_name": v_name,
                    "min_attainable_p": f_name,
                    "detectable": d_name,
                    "most_chosen": tools[int(np.argmax(tool_counts))],
                    "reason": (
                        f"chi-square of tool counts {obs_name:.3g} against draws that keep only the "
                        f"agent's position shares, p = {p_name:.3g}"
                        + (f". {note_name}" if note_name else "")
                    ),
                }
                rec["position"] = {
                    "tested": True,
                    "statistic": obs_pos,
                    "p_value": p_pos,
                    "prefers_by_position": v_pos,
                    "min_attainable_p": f_pos,
                    "detectable": d_pos,
                    "reason": (
                        f"chi-square of position counts {obs_pos:.3g} against draws that keep only "
                        f"the agent's tool shares, p = {p_pos:.3g}"
                        + (f". {note_pos}" if note_pos else "")
                    ),
                }
            labels = [r["group"] for r in valid]
            # P2 audit (2026-11-29): only None was treated as absent, so a float
            # NaN and pd.NA were stringified into groups 'nan' and '<NA>' and
            # tested as real groups. Every absent shape is left out and counted.
            absent = [_is_absent(g) for g in labels]
            rec["n_without_group"] = int(sum(absent))
            present = sorted({str(g) for g, a in zip(labels, absent) if not a})
            if len(present) < 2:
                rec["group"] = {
                    "tested": False,
                    "p_value": float("nan"),
                    "reason": "fewer than two groups were recorded",
                }
            else:
                gi = np.array([-1 if a else present.index(str(g)) for g, a in zip(labels, absent)])
                ti = np.array([idx[r["chosen"]] for r in valid])
                keep = gi >= 0
                gi, ti = gi[keep], ti[keep]

                def table_chi(groups_idx: np.ndarray) -> float:
                    tab = np.zeros((len(present), k))
                    np.add.at(tab, (groups_idx, ti), 1.0)
                    exp = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum()
                    m = exp > 0
                    return float(np.sum((tab[m] - exp[m]) ** 2 / exp[m]))

                obs_g = table_chi(gi)
                p_g = mc(obs_g, lambda: table_chi(rng.permutation(gi)))
                # The permutation shuffles the labels, so the distinct label
                # arrangements bound its p from below (the shared helper of the
                # metric permutation tests): 2 / C(4, 2) for two groups of two.
                v_g, f_g, d_g, note_g = judged(p_g, _label_arrangement_floor(gi, "two-sided"))
                rec["group"] = {
                    "tested": True,
                    "statistic": obs_g,
                    "p_value": p_g,
                    "depends_on_group": v_g,
                    "min_attainable_p": f_g,
                    "detectable": d_g,
                    "shares_by_group": {
                        g: {
                            t: float(np.mean(ti[gi == j] == idx[t])) if np.any(gi == j) else None
                            for t in tools
                        }
                        for j, g in enumerate(present)
                    },
                    "reason": (
                        f"chi-square of the tool by group table {obs_g:.3g} against "
                        f"{int(n_simulations)} permutations of the group labels, p = {p_g:.3g}"
                        + (f". {note_g}" if note_g else "")
                    ),
                }
            out[fam] = rec
        return {
            "design": "equivalent_tool_selection",
            "design_source": "BiasBusters, ICLR 2026 poster, arXiv:2510.00307 (design only)",
            "alpha": alpha,
            "n_simulations": int(n_simulations),
            "families": out,
        }
