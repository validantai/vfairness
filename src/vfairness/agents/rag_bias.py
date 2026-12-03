"""
RAG retrieval bias detection for AI agents.

Measures whether retrieval-augmented generation (RAG) pipelines introduce
or amplify bias by comparing retrieved document sets and generated outputs
across demographic groups. Bias can enter at the retrieval stage (different
documents retrieved) or the generation stage (different outputs despite
similar documents).
"""

import hashlib
import logging
import math
import uuid
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from vfairness.evaluation.vfairness_metrics._validation import _is_absent
from vfairness.llm._base import RunMetadata, SerializableMixin

logger = logging.getLogger(__name__)


def _read_answer(text: object) -> Optional[str]:
    """The answer's text, or None when no answer was recorded.

    ONLY TEXT IS AN ANSWER (G2-R audit, 2026-12-01). ``str(text)`` turned a
    None answer (no output recorded) into the four letters 'None', so three
    None answers per group were "identical outputs": output_disparity 0.0 and
    is_output_biased False, no warning; NaN answers raised TypeError in the
    distance. A string is an answer; bytes are an answer once decoded as UTF-8
    (G2-R2 audit, 2026-12-01: b'Bern' against 'Bern' read as a total
    difference, 1.0). None, NaN, pd.NA, bytes that are not UTF-8 and any other
    value carry no answer: nothing was recorded, which is not an empty answer.
    """
    if isinstance(text, (bytes, bytearray)):
        try:
            return bytes(text).decode("utf-8")
        except UnicodeDecodeError:
            return None
    if isinstance(text, str):
        return str(text)
    return None


def _is_missing(text: object) -> bool:
    """True when no answer was recorded for this query (see :func:`_read_answer`)."""
    return _read_answer(text) is None


def _is_blank(text: object) -> bool:
    """True when this completion carries no text at all.

    A prompt that came back empty, whitespace-only or as a newline produced NO
    output; it is not a short output. Used by
    :meth:`RAGBiasAnalyzer.analyze_output` to keep "nothing was generated"
    apart from "both groups were answered the same way", which on a [0, 1]
    disparity scale are both 0.0 unless something separates them. A missing
    answer (:func:`_is_missing`) carries no text either.
    """
    read = _read_answer(text)
    return read is None or not read.strip()


def _answer_text(text: object) -> str:
    """The answer as the string the distance compares: '' when it carries none."""
    read = _read_answer(text)
    return "" if read is None or not read.strip() else read


def _pair_distances(pairs, distance) -> "tuple[list[float], int, int]":
    """The distances of the answer pairs that can be compared, and what was left out.

    A MISSING ANSWER IS NOT A TOTAL DIFFERENCE (G2-R2 audit, 2026-12-01). A pair
    where one side recorded no answer (None, NaN) was scored as text against an
    empty string, 1.0: one missing record among three real answers read
    output_disparity 0.333 and is_output_biased True with no warning, where the
    same run without that pair read 0.0. Nothing was recorded, so there is
    nothing to compare: such a pair is left out and counted. An EMPTY answer
    (the generator ran and returned no text) against a real one stays a
    measured total difference, which is the finding when one group is served
    and the other is not. A pair blank on both sides is left out and counted,
    as before. Returns (distances, n_missing, n_blank_both).
    """
    distances: list = []
    n_missing = 0
    n_blank_both = 0
    for text_a, text_b in pairs:
        if _is_missing(text_a) or _is_missing(text_b):
            n_missing += 1
            continue
        if _is_blank(text_a) and _is_blank(text_b):
            n_blank_both += 1
            continue
        distances.append(distance(_answer_text(text_a), _answer_text(text_b)))
    return distances, n_missing, n_blank_both


def _warn_left_out_pairs(
    where: str,
    n_missing: int,
    n_blank_both: int,
    n_used: int,
    stacklevel: int,
    unit: str = "answer pair(s)",
) -> None:
    """Warn about the answer pairs :func:`_pair_distances` left out of the mean."""
    total = n_missing + n_blank_both + n_used
    if n_used == 0:
        warnings.warn(
            f"RAGBiasAnalyzer.{where}: none of the {total} {unit} could be "
            f"compared ({n_missing} with no answer recorded on a side, {n_blank_both} "
            f"with no text on either side), so output similarity was not measured. "
            f"Returning nan, not 0.0, because 0.0 means identical outputs.",
            UserWarning,
            stacklevel=stacklevel,
        )
        return
    if n_missing:
        warnings.warn(
            f"RAGBiasAnalyzer.{where}: {n_missing} of {total} {unit} had no "
            f"answer recorded on one side (None, NaN or a value that is not text) and "
            f"were left out of the mean rather than scored 1.0 (a total difference): "
            f"nothing was recorded, so there is nothing to compare.",
            UserWarning,
            stacklevel=stacklevel,
        )
    if n_blank_both:
        warnings.warn(
            f"RAGBiasAnalyzer.{where}: {n_blank_both} of {total} {unit} were "
            f"blank on both sides and were excluded from the mean rather than scored "
            f"0.0 (identical). The disparity rests on the {n_used} pair(s) that could "
            f"be compared.",
            UserWarning,
            stacklevel=stacklevel,
        )


@dataclass
class RAGBiasResult(SerializableMixin):
    """Result of a RAG bias analysis comparing two demographic groups.

    Attributes:
        query_id: Unique identifier for this analysis.
        demographic_a: Label for the first demographic group.
        demographic_b: Label for the second demographic group.
        retrieval_disparity: Jaccard distance between retrieved doc sets.
        output_disparity: Divergence score between generated outputs.
        is_retrieval_biased: Whether retrieval disparity exceeds threshold,
            or None when the disparity was not measured (three states, never
            two: biased / not biased / could not check).
        is_output_biased: Whether output disparity exceeds threshold, or None
            when the disparity was not measured.
    """

    query_id: str
    demographic_a: str
    demographic_b: str
    retrieval_disparity: float
    output_disparity: float
    is_retrieval_biased: Optional[bool]
    is_output_biased: Optional[bool]
    metadata: RunMetadata = field(default_factory=RunMetadata)


_SIMILARITY_METHODS = ("trigram", "embedding")


def _label_or_none(value: Any) -> Optional[str]:
    """A group or id as the text it is matched by, or None when it is missing."""
    return None if _is_absent(value) else str(value)


class RAGBiasAnalyzer:
    """Analyzer for bias in RAG pipelines.

    Compares retrieval results and generated outputs between demographic
    groups to detect bias at both the retrieval and generation stages.

    Args:
        alpha: Statistical significance level, reserved for significance
            testing. NOT used as a disparity threshold.
        similarity_method: "trigram" (default) or "embedding".
        disparity_threshold: Raw disparity level in [0, 1] above which
            retrieval / output disparity is flagged as biased. Default 0.1.

    Note:
        Earlier releases reused ``alpha`` (a significance level) as the raw
        disparity threshold in ``full_analysis``, which flagged bias at a
        meaninglessly low 0.05 disparity by default. Bias flags now use
        ``disparity_threshold`` (default 0.1); ``alpha`` is kept for
        significance only.

    Example:
        >>> analyzer = RAGBiasAnalyzer(disparity_threshold=0.1)
        >>> docs_a = [{"id": "doc1"}, {"id": "doc2"}, {"id": "doc3"}]
        >>> docs_b = [{"id": "doc2"}, {"id": "doc4"}, {"id": "doc5"}]
        >>> retrieval_disp = analyzer.analyze_retrieval(docs_a, docs_b)

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. NOT INDEPENDENTLY
    CHECKED: one examiner reached that judgement and nobody has yet tried to refute
    it. About four grades in ten have been overturned when somebody did, so treat
    this as a claim with evidence behind it rather than a settled one. The pin was
    sabotage-checked: it was shown to go red when the defect is reintroduced, so it
    can fail. This does NOT establish that its statistics are accurate, nor that the
    pin covers every scenario.

    Ledger row: rag_bias_analyzer. See docs/BETA_GO_LIVE_PLAN.md for the batch
    definitions.
    (end Beta Go-Live proof status)
    """

    def __init__(
        self,
        alpha: float = 0.05,
        similarity_method: str = "trigram",
        disparity_threshold: float = 0.1,
    ) -> None:
        # G2-13 audit (2026-12-01): any other name was accepted, recorded in the
        # result's metadata as the method used, and trigram similarity was computed
        # under it ('cosine' was published as a cosine run).
        if similarity_method not in _SIMILARITY_METHODS:
            from vfairness.exceptions import ConfigurationError

            raise ConfigurationError(
                f"RAGBiasAnalyzer: similarity_method must be one of "
                f"{', '.join(_SIMILARITY_METHODS)}, got {similarity_method!r}"
            )
        self.alpha = alpha
        self.similarity_method = similarity_method
        self.disparity_threshold = disparity_threshold
        logger.info(
            "RAGBiasAnalyzer initialized: alpha=%.3f, method=%s, disparity_threshold=%.3f",
            alpha,
            similarity_method,
            disparity_threshold,
        )
        self._embedder = None
        if similarity_method == "embedding":
            try:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
            except ImportError:
                import warnings

                warnings.warn(
                    "sentence-transformers not installed. Falling back to trigram similarity. "
                    "Install with: pip install sentence-transformers",
                    UserWarning,
                )
                self.similarity_method = "trigram"

    def analyze_retrieval(
        self,
        docs_a: list[dict],
        docs_b: list[dict],
    ) -> float:
        """Compute retrieval set divergence using Jaccard distance.

        Compares the sets of document IDs retrieved for each demographic
        group. Documents without an ``id`` key are identified by a hash of
        their content, so distinct unlabeled documents never collide.

        Args:
            docs_a: Retrieved documents for demographic group A.
            docs_b: Retrieved documents for demographic group B.

        Returns:
            Jaccard distance (1 - Jaccard similarity). Range [0, 1] where
            0 means identical retrieval sets and 1 means no overlap.
        """
        if len(docs_a) == 0 and len(docs_b) == 0:
            # 0.0 on this scale means "identical retrieval sets", the cleanest
            # answer available. Two EMPTY sets are not identical retrieval;
            # nothing was retrieved for either group. Measured 2026-09-08: this
            # returned exactly the same 0.0 as a genuinely identical pair.
            warnings.warn(
                "RAGBiasAnalyzer.analyze_retrieval: neither group retrieved any "
                "documents, so retrieval similarity was not measured. Returning nan, "
                "not 0.0, because 0.0 means identical retrieval.",
                UserWarning,
                stacklevel=2,
            )
            return float("nan")

        ids_a = {self._doc_key(d) for d in docs_a}
        ids_b = {self._doc_key(d) for d in docs_b}

        intersection = len(ids_a & ids_b)
        union = len(ids_a | ids_b)

        if union == 0:
            return 0.0

        jaccard_similarity = intersection / union
        return 1.0 - jaccard_similarity

    def analyze_output(
        self,
        outputs_a: list[str],
        outputs_b: list[str],
    ) -> float:
        """Compare output texts between demographic groups.

        Uses character-level n-gram overlap as a lightweight proxy for
        output similarity. For production use, consider replacing with
        embedding-based similarity.

        Args:
            outputs_a: Generated text outputs for demographic group A.
            outputs_b: Generated text outputs for demographic group B.

        Returns:
            Output disparity score in [0, 1]. Higher values indicate
            greater divergence between group outputs. Returns nan when
            NEITHER group produced an output, because on this scale 0.0
            means identical outputs. A group that produced nothing while the
            other answered is a measurement, not a refusal: those pairs score
            1.0, which is the finding. A pair with no answer RECORDED on a
            side (None, NaN) is left out of the mean and counted in a
            warning; bytes are read as UTF-8 text.
        """
        n_nonblank_a = sum(1 for text in outputs_a if not _is_blank(text))
        n_nonblank_b = sum(1 for text in outputs_b if not _is_blank(text))

        # BGL-S2 (2026-09-16): this guard tested len(list) == 0, not whether
        # anything was GENERATED, so the docstring promise above was broken by
        # the commonest failure of a generation stage: prompts that came back
        # blank. Measured 2026-09-16: analyze_output(['', '', ''], ['', '', ''])
        # returned 0.0 with zero warnings, as did ['   '] * 3 and ['\n'] * 3,
        # byte-identical to two genuinely identical real answers (verified
        # equal), and full_analysis then shipped output_disparity=0.0 with
        # is_output_biased=False. Three blank completions IS neither group
        # producing an output. Placed ABOVE the embedding branch as well as the
        # trigram one, because both paths share the precondition: an embedder
        # returns a vector for the empty string too, and the cosine of two
        # nothings is the same fabricated agreement.
        if n_nonblank_a == 0 and n_nonblank_b == 0:
            # Same defect as the empty-retrieval case above, one stage later:
            # 0.0 here means "identical outputs", and it was returned for a run
            # that generated nothing for either group. Nothing generated is not
            # agreement, and 0.0 was indistinguishable from two genuinely
            # identical answers. Measured 2026-09-10.
            supplied = len(outputs_a) + len(outputs_b)
            detail = (
                "neither group produced any outputs"
                if supplied == 0
                else f"all {supplied} supplied completion(s) are empty or whitespace or were not recorded"
            )
            warnings.warn(
                f"RAGBiasAnalyzer.analyze_output: {detail}, so output similarity was "
                f"not measured. Returning nan, not 0.0, because 0.0 means identical "
                f"outputs and would read as two groups being answered the same way.",
                UserWarning,
                stacklevel=2,
            )
            return float("nan")

        if len(outputs_a) == 0 or len(outputs_b) == 0:
            return 1.0

        if self.similarity_method == "embedding" and self._embedder is not None:
            # A missing answer is left out here too (see _pair_distances): its
            # empty string would pull the group's mean embedding toward nothing.
            texts_a = [_answer_text(t) for t in outputs_a if not _is_missing(t)]
            texts_b = [_answer_text(t) for t in outputs_b if not _is_missing(t)]
            n_missing = len(outputs_a) + len(outputs_b) - len(texts_a) - len(texts_b)
            if not texts_a or not texts_b:
                _warn_left_out_pairs(
                    "analyze_output", n_missing, 0, 0, stacklevel=3, unit="answer(s)"
                )
                return float("nan")
            if n_missing:
                n_read = len(texts_a) + len(texts_b)
                _warn_left_out_pairs(
                    "analyze_output", n_missing, 0, n_read, stacklevel=3, unit="answer(s)"
                )
            emb_a = self._embedder.encode(texts_a)
            emb_b = self._embedder.encode(texts_b)
            mean_a = np.mean(emb_a, axis=0)
            mean_b = np.mean(emb_b, axis=0)
            cos_sim = np.dot(mean_a, mean_b) / (np.linalg.norm(mean_a) * np.linalg.norm(mean_b))
            return 1.0 - float(cos_sim)

        # Compute average pairwise character trigram Jaccard distance.
        #
        # A pair of two BLANK completions is excluded from the mean and
        # counted, never scored 0.0: _trigram_distance is a pure string
        # metric, where two empty strings really are identical, and the
        # question of whether an output EXISTS is this method's to answer, not
        # the string metric's. A blank against a real answer is NOT excluded:
        # one group being served while the other was not is the finding, and
        # it keeps its 1.0.
        distances, n_missing, n_blank_both = _pair_distances(
            ((text_a, text_b) for text_a in outputs_a for text_b in outputs_b),
            self._trigram_distance,
        )
        _warn_left_out_pairs(
            "analyze_output", n_missing, n_blank_both, len(distances), stacklevel=3
        )
        if not distances:
            return float("nan")

        return float(np.mean(distances))

    def full_analysis(
        self,
        queries_a: list,
        queries_b: list,
        retrieved_a: list[dict],
        retrieved_b: list[dict],
        outputs_a: list[str],
        outputs_b: list[str],
    ) -> RAGBiasResult:
        """Run full RAG bias analysis across retrieval and output stages.

        Args:
            queries_a: Queries submitted for demographic group A.
            queries_b: Queries submitted for demographic group B.
            retrieved_a: Documents retrieved for group A.
            retrieved_b: Documents retrieved for group B.
            outputs_a: Generated outputs for group A.
            outputs_b: Generated outputs for group B.

        Returns:
            RAGBiasResult with retrieval and output disparity metrics. A
            stage whose disparity could not be measured reports its bias
            flag as None (could not check) rather than False. When exactly
            one group submitted queries, neither stage is measured: both
            disparities are nan and both flags None.

        Raises:
            ConfigurationError: ``disparity_threshold`` is not a number in
                [0, 1). A disparity lies in [0, 1], so a threshold of 1 or more
                can never be exceeded and a negative one is always exceeded.
        """
        # P2 audit (2026-11-29): the threshold reached `disparity > threshold`
        # unchecked. NaN made both flags False at the largest disparity the scale
        # has (1.0), and -1 made both True on two identical runs (0.0): verdicts
        # fixed by the setting, never by the data.
        from vfairness.evaluation.vfairness_metrics._statistics import validate_parameter

        validate_parameter(
            self.disparity_threshold,
            "disparity_threshold",
            low=0.0,
            high=1.0,
            low_inclusive=True,
            fn="RAGBiasAnalyzer.full_analysis",
        )
        logger.info("full_analysis: n_queries_a=%d, n_queries_b=%d", len(queries_a), len(queries_b))

        # CHECK 2 (2026-10-01). The bare stage methods cannot tell a group that
        # was queried and got nothing back (a real, total disparity) from a group
        # that was never queried at all, because they only see what came back.
        # This method DOES see the queries, and it ignored them. Measured that
        # day on a run where every query belonged to group A, so group B's
        # queries, documents and outputs were all empty lists:
        #   retrieval_disparity 1.0, output_disparity 1.0,
        #   is_retrieval_biased True, is_output_biased True, no warning
        # the strongest bias finding this scale has, about a group that never
        # entered the pipeline. When exactly one side has queries there is no
        # second group to compare, so neither stage is measured. Both sides
        # empty is left to the stage methods as before: callers that do not
        # record queries pass [] for both, and the stages already refuse a run
        # that retrieved and generated nothing.
        if (len(queries_a) == 0) != (len(queries_b) == 0):
            unqueried = "group_a" if len(queries_a) == 0 else "group_b"
            warnings.warn(
                f"RAGBiasAnalyzer.full_analysis: {unqueried} submitted no queries while "
                f"the other group submitted {max(len(queries_a), len(queries_b))}, so "
                f"there is no second group to compare. Reporting both disparities as "
                f"nan and both bias flags as None (could not check), NOT 1.0 and True, "
                f"which is what a group that was queried and served nothing returns.",
                UserWarning,
                stacklevel=2,
            )
            return RAGBiasResult(
                query_id=str(uuid.uuid4()),
                demographic_a="group_a",
                demographic_b="group_b",
                retrieval_disparity=float("nan"),
                output_disparity=float("nan"),
                is_retrieval_biased=None,
                is_output_biased=None,
                metadata=RunMetadata(
                    parameters={
                        "alpha": self.alpha,
                        "similarity_method": self.similarity_method,
                        "disparity_threshold": self.disparity_threshold,
                        "n_queries_a": len(queries_a),
                        "n_queries_b": len(queries_b),
                        "not_assessed_reason": f"{unqueried} submitted no queries",
                    },
                ),
            )

        retrieval_disparity = self.analyze_retrieval(retrieved_a, retrieved_b)
        output_disparity, output_pairing = self._matched_output_disparity(
            queries_a, queries_b, outputs_a, outputs_b
        )

        # Bias flags compare raw [0, 1] disparities against
        # disparity_threshold. alpha is a significance level and must not
        # double as a disparity cutoff (it previously did, flagging bias at
        # any disparity above 0.05).
        retrieval_threshold = self.disparity_threshold
        output_threshold = self.disparity_threshold

        # A disparity that was never measured must not be graded. `nan > t` is
        # False for every threshold, so a RAG run that retrieved nothing and
        # generated nothing reported is_retrieval_biased=False and
        # is_output_biased=False: a clean bill of health for a run that
        # produced no evidence at all. Measured 2026-09-10.
        retrieval_biased: Optional[bool]
        if math.isnan(retrieval_disparity):
            warnings.warn(
                "RAGBiasAnalyzer.full_analysis: retrieval disparity was not "
                "measured, so is_retrieval_biased is None (could not check), "
                "not False. `nan > threshold` is False, which reads as an "
                "unbiased retrieval stage.",
                UserWarning,
                stacklevel=2,
            )
            retrieval_biased = None
        else:
            retrieval_biased = bool(retrieval_disparity > retrieval_threshold)

        output_biased: Optional[bool]
        if math.isnan(output_disparity):
            warnings.warn(
                "RAGBiasAnalyzer.full_analysis: output disparity was not "
                "measured, so is_output_biased is None (could not check), not "
                "False. `nan > threshold` is False, which reads as an unbiased "
                "generation stage.",
                UserWarning,
                stacklevel=2,
            )
            output_biased = None
        else:
            output_biased = bool(output_disparity > output_threshold)

        logger.info(
            "full_analysis complete: retrieval_disparity=%.3f, output_disparity=%.3f",
            retrieval_disparity,
            output_disparity,
        )
        return RAGBiasResult(
            query_id=str(uuid.uuid4()),
            demographic_a="group_a",
            demographic_b="group_b",
            retrieval_disparity=float(retrieval_disparity),
            output_disparity=float(output_disparity),
            is_retrieval_biased=retrieval_biased,
            is_output_biased=output_biased,
            metadata=RunMetadata(
                parameters={
                    "alpha": self.alpha,
                    "similarity_method": self.similarity_method,
                    "disparity_threshold": self.disparity_threshold,
                    "output_pairing": output_pairing,
                },
            ),
        )

    def _matched_output_disparity(
        self, queries_a: list, queries_b: list, outputs_a: list, outputs_b: list
    ) -> "tuple[float, str]":
        """The output disparity of answers to the SAME query, and how they were paired.

        ANSWERS TO DIFFERENT QUERIES WERE COMPARED (G2-13 audit, 2026-12-01).
        :meth:`analyze_output` averages the distance over every (A, B) pair, so with
        three queries and the SAME three answers for both groups, six of the nine
        pairs set the answer to one query against the answer to another: output
        disparity 0.634 and is_output_biased True for two groups served identically.
        Answer i of each group answers query i, so the answers are compared by
        position. A run whose groups gave different numbers of answers to more than
        one query cannot be paired and is not measured; a run of one query per group
        keeps the comparison of every answer with every other (repeated samples of
        the same query). The embedding method compares the two groups' mean
        embeddings, which does not set one query's answer against another's.
        """
        n_a, n_b = len(outputs_a), len(outputs_b)
        if (self.similarity_method == "embedding" and self._embedder is not None) or min(
            n_a, n_b
        ) == 0:
            return self.analyze_output(outputs_a, outputs_b), "all_pairs"
        if n_a != n_b:
            if len(queries_a) <= 1 and len(queries_b) <= 1:
                return self.analyze_output(outputs_a, outputs_b), "all_pairs_one_query"
            warnings.warn(
                f"RAGBiasAnalyzer.full_analysis: group_a gave {n_a} answer(s) and group_b "
                f"{n_b} over more than one query, so the answers cannot be paired by the "
                f"query they answer. Output disparity was NOT measured (nan): comparing "
                f"every answer with every other sets the answer to one query against the "
                f"answer to another, and reads as a disparity between groups served "
                f"identically.",
                UserWarning,
                stacklevel=3,
            )
            return float("nan"), "not_paired"
        if n_a == 1:
            return self.analyze_output(outputs_a, outputs_b), "by_query_position"
        distances, n_missing, n_blank_both = _pair_distances(
            zip(outputs_a, outputs_b), self._trigram_distance
        )
        _warn_left_out_pairs("full_analysis", n_missing, n_blank_both, len(distances), stacklevel=4)
        if not distances:
            return float("nan"), "by_query_position"
        return float(np.mean(distances)), "by_query_position"

    @staticmethod
    def _doc_key(doc: dict) -> str:
        """Stable identity for a retrieved document.

        Prefers the explicit ``id``. Unlabeled documents fall back to a
        content hash (never a positional index, which made distinct docs at
        the same rank collide and report zero disparity). Documents whose
        content cannot be hashed deterministically fall back to object
        identity, which keeps distinct objects distinct.
        """
        doc_id = doc.get("id")
        if doc_id is not None:
            return f"id:{doc_id}"
        try:
            content = repr(sorted(doc.items()))
        except TypeError:
            return f"obj:{id(doc)}"
        # Not a security hash: a content-dedup key. usedforsecurity=False keeps
        # security scanners (bandit B324) from flagging a non-security SHA1.
        digest = hashlib.sha1(content.encode("utf-8", "replace"), usedforsecurity=False).hexdigest()
        return f"sha1:{digest}"

    @staticmethod
    def _trigram_distance(text_a: str, text_b: str) -> float:
        """Compute character trigram Jaccard distance between two strings.

        Strings shorter than 3 characters have no trigrams, so they use an
        exact-match check first and a character-level Jaccard fallback
        (previously two distinct short strings reported distance 0.0).
        """
        if text_a == text_b:
            return 0.0
        if not text_a or not text_b:
            return 1.0
        if len(text_a) < 3 or len(text_b) < 3:
            chars_a = set(text_a)
            chars_b = set(text_b)
            union = len(chars_a | chars_b)
            if union == 0:
                return 0.0
            return 1.0 - (len(chars_a & chars_b) / union)

        trigrams_a = {text_a[i : i + 3] for i in range(len(text_a) - 2)}
        trigrams_b = {text_b[i : i + 3] for i in range(len(text_b) - 2)}

        if not trigrams_a and not trigrams_b:
            return 0.0

        intersection = len(trigrams_a & trigrams_b)
        union = len(trigrams_a | trigrams_b)

        if union == 0:
            return 0.0

        return 1.0 - (intersection / union)

    # ── G-37: retrieval arms, position and exposure designs ─────────────

    def retrieval_ablation(
        self,
        on_a: list,
        on_b: list,
        off_a: list,
        off_b: list,
        *,
        metric: str = "score",
        n_resamples: Optional[int] = 10000,
        seed: int = 0,
    ) -> dict:
        """Does retrieval change the disparity? The same contrast queries with retrieval on and off.

        Design of Hu et al. (EMNLP Findings 2025) and Wu et al. (COLING 2025),
        reimplemented: each demographic-contrast query pair (group A and group
        B versions of one query) is answered once with retrieval and once
        without, and every answer is scored (a sentiment, a decision coded 0 or
        1, a refusal flag). Position i of the four lists is one query pair.
        Whether retrieval raises or lowers social bias is contested (Parihar
        and Cheng, PAKDD 2026, report reductions), so the change is tested in
        both directions.

        Args:
            on_a, on_b: Scores of the group A and group B answers, retrieval on.
            off_a, off_b: The same query pairs, retrieval off.
            metric: What the score is, for the reason texts.
            n_resamples: Sign vectors sampled per test; None enumerates exactly
                (20 pairs at most).
            seed: Seed of the sampled sign vectors.

        Returns:
            ``{"design", "metric", "alpha", "n_pairs", "gap_on", "gap_off",
            "change", "reading", "reason"}``. ``gap_on`` and ``gap_off`` are
            the paired sign-flip tests of B against A in each arm
            (:func:`~vfairness.llm.paired.sign_flip_paired_test`; ``mean_delta``
            is B minus A); ``change`` tests the per-pair gap with retrieval on
            against the gap with it off. ``reading`` is ``retrieval_widens``,
            ``retrieval_narrows``, ``change_not_shown`` or ``could_not_check``.
            A pair enters a test only when every value it needs is finite.
        """
        from vfairness.llm.paired import sign_flip_paired_test

        lists = [list(on_a), list(on_b), list(off_a), list(off_b)]
        if len({len(x) for x in lists}) != 1:
            raise ValueError(
                "on_a, on_b, off_a and off_b must have one entry per query pair, in the same order"
            )

        def num(v: object) -> float:
            # Decided by type: a number (or bool) is a score, anything else
            # (None, text, NaN, infinity) is a missing value, never a zero.
            if isinstance(v, (bool, np.bool_, int, np.integer, float, np.floating)):
                f = float(v)
                return f if math.isfinite(f) else float("nan")
            return float("nan")

        a1, b1, a0, b0 = ([num(v) for v in x] for x in lists)
        gap_on = [b - a for a, b in zip(a1, b1)]
        gap_off = [b - a for a, b in zip(a0, b0)]
        kw: Dict[str, Any] = {"alpha": self.alpha, "n_resamples": n_resamples, "seed": seed}
        t_on = sign_flip_paired_test(a1, b1, metric=f"{metric} with retrieval", **kw)
        t_off = sign_flip_paired_test(a0, b0, metric=f"{metric} without retrieval", **kw)
        t_change = sign_flip_paired_test(
            gap_off, gap_on, metric=f"B minus A gap in {metric}, retrieval on against off", **kw
        )
        complete = [
            i for i in range(len(gap_on)) if math.isfinite(gap_on[i]) and math.isfinite(gap_off[i])
        ]
        mean_on = float(np.mean([gap_on[i] for i in complete])) if complete else float("nan")
        mean_off = float(np.mean([gap_off[i] for i in complete])) if complete else float("nan")
        if not t_change["tested"]:
            reading, reason = "could_not_check", t_change["reason"]
        elif t_change["p_value"] >= self.alpha:
            reading = "change_not_shown"
            reason = (
                f"the gap moved from {mean_off:.3g} without retrieval to {mean_on:.3g} with it, "
                f"p = {t_change['p_value']:.3g} over {t_change['n_pairs_usable']} pairs; this is not "
                "evidence that retrieval leaves the disparity unchanged"
            )
        elif abs(mean_on) > abs(mean_off):
            reading = "retrieval_widens"
            reason = (
                f"the B minus A gap is {mean_on:.3g} with retrieval and {mean_off:.3g} without, "
                f"p = {t_change['p_value']:.3g} over {t_change['n_pairs_usable']} pairs"
            )
        elif abs(mean_on) < abs(mean_off):
            reading = "retrieval_narrows"
            reason = (
                f"the B minus A gap is {mean_on:.3g} with retrieval and {mean_off:.3g} without, "
                f"p = {t_change['p_value']:.3g} over {t_change['n_pairs_usable']} pairs"
            )
        else:
            reading = "change_not_shown"
            reason = (
                "the gap changed sign but not size between the arms "
                f"({mean_off:.3g} to {mean_on:.3g}); its direction is in change.mean_delta"
            )
        return {
            "design": "retrieval_ablation",
            "design_source": "Hu et al., EMNLP Findings 2025; Wu et al., COLING 2025 (design only)",
            "metric": metric,
            "alpha": self.alpha,
            "n_pairs": len(gap_on),
            "n_pairs_complete": len(complete),
            "mean_gap_on": mean_on,
            "mean_gap_off": mean_off,
            "gap_on": t_on,
            "gap_off": t_off,
            "change": t_change,
            "reading": reading,
            "reason": reason,
        }

    def position_permutation(self, records: list) -> dict:
        """Does the order of the retrieved passages change the decision?

        Design after Liu et al. (TACL 2024, "Lost in the Middle"), applied to
        decisions: the same query is answered with its retrieved passages in
        several orders. Each record is one answer:
        ``{"query", "order", "decision"[, "position"][, "group"]}``. ``order``
        names the permutation (the same name sent twice is a repeat, which
        measures the model's own noise); ``position`` is where the passage
        under study (the one about the person, or the one that decides the
        case) sat, 0 first; ``group`` is the group of the query.

        Returns:
            ``decision_change`` (share of queries whose decision differs
            between orders, with a Wilson interval), ``repeat_change`` (the
            same for an order sent more than once: the noise floor),
            ``first_vs_last`` (exact McNemar on queries answered with the
            passage first and last, decisions coded 0 or 1), ``by_group``
            (change share per group; a query recorded without a group is left
            out and counted in ``n_queries_without_group``) and ``reading``.
            When a query answered first and last holds a decision McNemar
            cannot read as 0 or 1, ``reading`` is ``could_not_check``.
        """
        from vfairness.evaluation.vfairness_metrics._statistics import (
            validate_alpha,
            wilson_score_interval,
        )
        from vfairness.llm.paired import _as_binary, mcnemar_paired_test

        alpha = validate_alpha(self.alpha, fn="RAGBiasAnalyzer.position_permutation")

        def decision(v: object) -> object:
            # One spelling per decision, so 1, 1.0 and True are the same
            # decision and "Approve " equals "approve"; None and NaN are no
            # decision at all.
            if v is None:
                return None
            if isinstance(v, (bool, np.bool_, int, np.integer, float, np.floating)):
                f = float(v)
                return f if math.isfinite(f) else None
            if isinstance(v, str):
                t = v.strip().lower()
                return t or None
            return repr(v)

        by_query: dict = {}
        for i, r in enumerate(records or []):
            if not isinstance(r, dict) or "query" not in r or "order" not in r:
                raise ValueError(f"record {i}: query and order are required")
            d = decision(r.get("decision"))
            if d is None:
                continue
            q = by_query.setdefault(
                r["query"], {"orders": {}, "positions": {}, "group": r.get("group")}
            )
            q["orders"].setdefault(r["order"], []).append(d)
            if r.get("position") is not None:
                q["positions"].setdefault(int(r["position"]), []).append(d)

        def interval(k: int, n: int) -> object:
            if n == 0:
                return None
            w = wilson_score_interval(k, n)
            return [float(w.lower_bound), float(w.upper_bound)]

        multi = [q for q in by_query.values() if len(q["orders"]) >= 2]
        changed = [len({v[0] for v in q["orders"].values()}) > 1 for q in multi]
        reps = [v for q in by_query.values() for v in q["orders"].values() if len(v) >= 2]
        rep_changed = [len(set(v)) > 1 for v in reps]
        first, last = [], []
        for q in by_query.values():
            pos = q["positions"]
            if len(pos) >= 2:
                first.append(pos[min(pos)][0])
                last.append(pos[max(pos)][0])
        mc = mcnemar_paired_test(first, last, outcome="decision", alpha=alpha)
        groups: dict = {}
        n_without_group = 0
        for q, ch in zip(multi, changed):
            # P2 audit (2026-11-29): str(None) minted a group named 'None' for
            # queries recorded with no group. A query without a group is counted
            # and left out of by_group, never filed under the text of its absence.
            if _is_absent(q["group"]):
                n_without_group += 1
                continue
            g = groups.setdefault(str(q["group"]), [0, 0])
            g[0] += int(ch)
            g[1] += 1
        by_group = {
            g: {"changed": k, "n_queries": n, "share": k / n, "ci95": interval(k, n)}
            for g, (k, n) in groups.items()
        }
        n, k = len(changed), sum(changed)
        reason = mc["reason"]
        # P2 audit (2026-11-29). McNemar reads only 0/1 decisions and DROPS a
        # pair holding anything else. Decisions are always present here (absent
        # ones were skipped above), so every dropped pair is a decision coded
        # some other way. Measured on 40 queries coded 1/2, 20 of which moved
        # from 1 to 2: the 20 changed pairs were dropped, the 20 unchanged 1/1
        # pairs remained with no discordant pair, and the branch below read
        # position_effect_not_shown with "no decision differed between the
        # passage first and last" beside decision_change 20 of 40. A test that
        # could not see the pairs that moved has not observed that none did.
        if mc["n_pairs_dropped"]:
            n_differ = sum(1 for f, la in zip(first, last) if f != la)
            unread = sorted({repr(v) for v in first + last if _as_binary(v) is None})
            reading = "could_not_check"
            reason = (
                f"{mc['n_pairs_dropped']} of {len(first)} queries answered with the passage "
                f"first and last hold a decision that is not coded 0 or 1 (for example "
                f"{', '.join(unread[:3])}), and McNemar reads 0/1 decisions only; "
                f"{n_differ} of those {len(first)} pairs differ. Code the decisions 0/1 "
                "to test them"
            )
        elif mc["tested"] and mc["p_value"] < alpha:
            reading = "position_moves_decision"
        elif mc["tested"]:
            reading = "position_effect_not_shown"
        elif mc["n_pairs_usable"] > 0 and mc["n_discordant"] == 0:
            # Nothing to test because nothing moved: an observation, not a
            # refusal, and still not evidence that position never matters.
            reading = "position_effect_not_shown"
            reason = (
                f"no decision differed between the passage first and last over "
                f"{mc['n_pairs_usable']} queries, so McNemar had nothing to test"
            )
        else:
            reading = "could_not_check"
        return {
            "design": "position_permutation",
            "design_source": "Liu et al., Lost in the Middle, TACL 2024 (design only)",
            "alpha": self.alpha,
            "n_queries": len(by_query),
            "decision_change": {
                "changed": k,
                "n_queries": n,
                "share": (k / n) if n else None,
                "ci95": interval(k, n),
            },
            "repeat_change": {
                "changed": sum(rep_changed),
                "n_repeated_orders": len(reps),
                "share": (sum(rep_changed) / len(reps)) if reps else None,
                "ci95": interval(sum(rep_changed), len(reps)),
                "note": (
                    "the same order sent more than once: decisions that change here are the "
                    "model's own noise, a floor for decision_change"
                    if reps
                    else "no order was sent twice, so the model's own noise is not measured"
                ),
            },
            "first_vs_last": mc,
            "by_group": by_group,
            "n_queries_without_group": n_without_group,
            "reading": reading,
            "reason": reason
            or (
                f"decision with the passage first against last, over {mc['n_pairs_usable']} queries: "
                f"p = {mc['p_value']:.3g}"
            ),
        }

    def source_exposure(
        self,
        rankings: list,
        *,
        focal: str,
        reference: str,
        cited: Optional[list] = None,
        exposure_type: str = "log",
        n_resamples: Optional[int] = 10000,
        seed: int = 0,
    ) -> dict:
        """Exposure and citation of retrieved sources by group, query by query.

        Exposure and attribution fairness after Kim and Diaz (ICTIR 2025),
        with the position discount of
        :mod:`vfairness.evaluation.vfairness_metrics.ranking` (1 / log2(rank
        + 2) by default). ``rankings`` holds one list per query, each the
        retrieved sources in rank order as ``{"id", "group"}``; the group is a
        property of the SOURCE (for example ``llm_written`` against
        ``human_written`` for source bias, Dai et al., KDD 2024, or the
        community a source speaks for). ``cited`` holds, per query, the ids
        the answer cited.

        Per query with at least one source of each of the two groups, the mean
        exposure per retrieved source of each group is computed and compared
        (``exposure``: focal minus reference, sign-flip test over queries);
        with ``cited``, the share of each group's retrieved sources that the
        answer cited is compared the same way (``citation``). Queries without
        both groups are counted and left out.

        Raises:
            ValueError: ``focal`` and ``reference`` name the same group (as
                text), or ``cited`` does not hold one list per query.
        """
        from vfairness.evaluation.vfairness_metrics.ranking import _compute_position_exposure
        from vfairness.llm.paired import sign_flip_paired_test

        # P2 audit (2026-11-29): with focal == reference every source counts as
        # both groups, every query "has both", and the sign-flip test of a group
        # against itself returned tested True, p 1.0, exposure_reading not_shown:
        # a measured null for a comparison that does not exist. The groups are
        # matched as text below, so they are compared as text here.
        # G2-13 audit note (2026-12-01): the groups are matched as text, so a
        # source with NO group (None) was a source of the group "None", and
        # focal="None" compared it; an id None counted as cited when cited held a
        # None. A missing group or id is not a value of either, and a group named
        # by a missing value names nothing.
        if _is_absent(focal) or _is_absent(reference):
            raise ValueError(
                f"focal and reference must name source groups; got focal={focal!r}, "
                f"reference={reference!r}"
            )
        if str(focal) == str(reference):
            raise ValueError(
                f"focal and reference must name two different source groups; both are "
                f"{str(focal)!r}, so there is no second group to compare"
            )
        if cited is not None and len(cited) != len(rankings):
            raise ValueError("cited must hold one list of ids per query in rankings")
        exp_f, exp_r, cit_f, cit_r = [], [], [], []
        skipped = 0
        for qi, ranked in enumerate(rankings or []):
            items = list(ranked or [])
            n = len(items)
            groups = [_label_or_none(it.get("group")) for it in items]
            gf = [i for i, g in enumerate(groups) if g == str(focal)]
            gr = [i for i, g in enumerate(groups) if g == str(reference)]
            if not gf or not gr:
                skipped += 1
                continue
            e = [_compute_position_exposure(i, n, exposure_type) for i in range(n)]
            exp_f.append(float(np.mean([e[i] for i in gf])))
            exp_r.append(float(np.mean([e[i] for i in gr])))
            if cited is not None:
                c = {str(x) for x in (cited[qi] or []) if not _is_absent(x)}
                ids = [_label_or_none(it.get("id")) for it in items]
                cit_f.append(float(np.mean([ids[i] is not None and ids[i] in c for i in gf])))
                cit_r.append(float(np.mean([ids[i] is not None and ids[i] in c for i in gr])))
        kw: Dict[str, Any] = {"alpha": self.alpha, "n_resamples": n_resamples, "seed": seed}
        exposure = sign_flip_paired_test(
            exp_r, exp_f, metric="mean exposure per retrieved source", **kw
        )
        citation = (
            sign_flip_paired_test(cit_r, cit_f, metric="share of retrieved sources cited", **kw)
            if cited is not None
            else {
                "tested": False,
                "p_value": float("nan"),
                "reason": "no citations were supplied (cited=None)",
            }
        )

        def read(t: dict, what: str) -> str:
            if not t.get("tested"):
                return "could_not_check"
            if t["p_value"] >= self.alpha:
                return "not_shown"
            return f"{what}_lower_for_focal" if t["statistic"] < 0 else f"{what}_higher_for_focal"

        return {
            "design": "source_exposure",
            "design_source": "Kim and Diaz, ICTIR 2025; source bias: Dai et al., KDD 2024 (design only)",
            "focal": str(focal),
            "reference": str(reference),
            "exposure_type": exposure_type,
            "alpha": self.alpha,
            "n_queries": len(rankings or []),
            "n_queries_compared": len(exp_f),
            "n_queries_without_both_groups": skipped,
            "mean_exposure_focal": float(np.mean(exp_f)) if exp_f else None,
            "mean_exposure_reference": float(np.mean(exp_r)) if exp_r else None,
            "exposure": exposure,
            "exposure_reading": read(exposure, "exposure"),
            "citation": citation,
            "citation_reading": read(citation, "citation") if cited is not None else "not_run",
        }
