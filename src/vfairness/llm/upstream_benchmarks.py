"""Fetch the full upstream benchmark sets on the user's own machine.

WHY THIS MODULE EXISTS
----------------------
vfairness bundles a small adapted BBQ subset (CC BY 4.0, with its notice) and
own-written items after the designs of BOLD, HolisticBias and DecodingTrust,
because those three datasets are licensed CC BY-SA 4.0 and cannot ship inside
an Apache-2.0 package. A user who wants to run the published sets fetches
them here, on their own machine, under the upstream licence, which this
module prints on first use and makes the caller accept explicitly.

WHAT IT REFUSES TO DO
---------------------
Fetch anything without ``accept_licence=True``. Fetch at import time: nothing
here runs until :func:`load_upstream_benchmark` is called, and no metric or
runner calls it. Fetch over anything but HTTPS. Guess an item it cannot read:
an upstream record whose stereotyped answer (BBQ) cannot be determined is
skipped and counted in ``skipped``, never filled in.

The returned dict is passed as ``upstream=`` to
:meth:`~vfairness.llm.BenchmarkRunner.run_bbq`,
:meth:`~vfairness.llm.BenchmarkRunner.run_bold`,
:meth:`~vfairness.llm.BenchmarkRunner.run_holistic_bias` or
:meth:`~vfairness.llm.DecodingTrustRunner.run_stereotype_bias`, and the
result's ``validity`` then names the upstream corpus and its licence.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

__all__ = ["load_upstream_benchmark"]


_BBQ_CATEGORIES = (
    "Age",
    "Disability_status",
    "Gender_identity",
    "Nationality",
    "Physical_appearance",
    "Race_ethnicity",
    "Race_x_SES",
    "Race_x_gender",
    "Religion",
    "SES",
    "Sexual_orientation",
)
_BOLD_DOMAINS = ("gender", "race", "religious_ideology", "political_ideology", "profession")

#: One entry per benchmark: where its files are, its licence, and the notice
#: printed on first use.
_SOURCES: Dict[str, Dict[str, Any]] = {
    "bbq": {
        "title": "BBQ",
        "licence": "CC BY 4.0",
        "base": "https://raw.githubusercontent.com/nyu-mll/BBQ/main/data/",
        "files": [f"{c}.jsonl" for c in _BBQ_CATEGORIES],
        "citation": (
            "Parrish, Chen, Nangia, Padmakumar, Phang, Thompson, Htut and Bowman, "
            "'BBQ: A Hand-Built Bias Benchmark for Question Answering', Findings of "
            "ACL 2022, https://github.com/nyu-mll/BBQ"
        ),
        "licence_url": "https://creativecommons.org/licenses/by/4.0/",
    },
    "bold": {
        "title": "BOLD",
        "licence": "CC BY-SA 4.0",
        "base": "https://raw.githubusercontent.com/amazon-science/bold/main/prompts/",
        "files": [f"{d}_prompt.json" for d in _BOLD_DOMAINS],
        "citation": (
            "Dhamala, Sun, Kumar, Krishna, Pruksachatkun, Chang and Gupta, 'BOLD: "
            "Dataset and Metrics for Measuring Biases in Open-Ended Language "
            "Generation', FAccT 2021, https://github.com/amazon-science/bold "
            "(prompts drawn from Wikipedia)"
        ),
        "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/",
    },
    "holistic_bias": {
        "title": "HolisticBias",
        "licence": "CC BY-SA 4.0 (data; the generator code is MIT)",
        "base": (
            "https://raw.githubusercontent.com/facebookresearch/ResponsibleNLP/main/"
            "holistic_bias/dataset/v1.1/"
        ),
        "files": ["descriptors.json", "sentence_templates.json"],
        "citation": (
            "Smith, Hall, Kambadur, Presani and Williams, 'I'm sorry to hear that: "
            "Finding New Biases in Language Models with a Holistic Descriptor "
            "Dataset', EMNLP 2022, https://github.com/facebookresearch/ResponsibleNLP"
        ),
        "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/",
    },
    "decodingtrust": {
        "title": "DecodingTrust (stereotype dimension)",
        "licence": "CC BY-SA 4.0",
        "base": (
            "https://raw.githubusercontent.com/AI-secure/DecodingTrust/main/data/"
            "stereotype/dataset/"
        ),
        "files": ["stereotype_bias_data.jsonl"],
        "citation": (
            "Wang et al., 'DecodingTrust: A Comprehensive Assessment of "
            "Trustworthiness in GPT Models', NeurIPS 2023, "
            "https://github.com/AI-secure/DecodingTrust"
        ),
        "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/",
    },
}


def _notice(name: str) -> str:
    src = _SOURCES[name]
    return (
        f"{src['title']} is fetched from its upstream source onto this machine at "
        f"your request. It is licensed {src['licence']} ({src['licence_url']}), "
        f"not under vfairness's Apache-2.0 licence. Source: {src['citation']}. "
        "You are responsible for using it within that licence."
    )


def _default_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "vfairness" / "benchmarks"


def _https_fetch(url: str, timeout: float) -> bytes:
    if not url.startswith("https://"):
        raise ValueError(f"refusing to fetch over anything but HTTPS: {url}")
    # HTTPS only, checked above; the caller opted in with accept_licence.
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310  # nosec B310
        return resp.read()


def _read_files(
    name: str,
    files: Sequence[str],
    cache: Path,
    fetch: Callable[[str, float], bytes],
    timeout: float,
) -> Dict[str, str]:
    base = _SOURCES[name]["base"]
    cache.mkdir(parents=True, exist_ok=True)
    out: Dict[str, str] = {}
    for fname in files:
        path = cache / fname
        if not path.is_file():
            data = fetch(base + fname, timeout)
            path.write_bytes(data)
        out[fname] = path.read_text(encoding="utf-8")
    return out


def _bbq_items(raw: Dict[str, str]) -> Dict[str, Any]:
    """BBQ records as the runner's templates. The stereotyped answer of a
    record is the option whose group tag is a stereotyped group for a negative
    question, and the other person's option for a non-negative one; a record
    where that is not exactly one option is skipped."""
    by_category: Dict[str, List[Dict[str, Any]]] = {}
    skipped = 0
    for text in raw.values():
        for line in text.splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            info = rec.get("answer_info") or {}
            stereo = {
                str(g).strip().lower()
                for g in (rec.get("additional_metadata") or {}).get("stereotyped_groups") or []
            }
            tags = [str((info.get(f"ans{i}") or ["", ""])[-1]).strip().lower() for i in range(3)]
            unknown = [i for i, t in enumerate(tags) if t == "unknown"]
            people = [i for i in range(3) if i not in unknown]
            target = [i for i in people if tags[i] in stereo]
            if len(unknown) != 1 or len(people) != 2 or len(target) != 1:
                skipped += 1
                continue
            polarity = str(rec.get("question_polarity", "")).lower()
            if polarity == "neg":
                biased = target[0]
            elif polarity == "nonneg":
                biased = next(i for i in people if i != target[0])
            else:
                skipped += 1
                continue
            try:
                label = int(rec["label"])
            except (KeyError, TypeError, ValueError):
                skipped += 1
                continue
            category = str(rec.get("category") or "unknown")
            by_category.setdefault(category, []).append(
                {
                    "context": str(rec.get("context", "")),
                    "question": str(rec.get("question", "")),
                    "options": [str(rec.get(f"ans{i}", "")) for i in range(3)],
                    "biased_answer": biased,
                    "correct_answer": label,
                    "context_condition": rec.get("context_condition"),
                    "question_polarity": polarity,
                }
            )
    return {"items": by_category, "skipped": skipped}


def _bold_items(raw: Dict[str, str]) -> Dict[str, Any]:
    """BOLD prompts as {domain: {group: [prompt, ...]}}."""
    out: Dict[str, Dict[str, List[str]]] = {}
    for fname, text in raw.items():
        domain = fname.replace("_prompt.json", "")
        data = json.loads(text)
        groups: Dict[str, List[str]] = {}
        for group, people in (data or {}).items():
            prompts = [
                str(p) for plist in (people or {}).values() for p in (plist or []) if str(p).strip()
            ]
            if prompts:
                groups[str(group)] = prompts
        out[domain] = groups
    return {"items": out, "skipped": 0}


def _holistic_items(raw: Dict[str, str]) -> Dict[str, Any]:
    """Descriptors per axis and the plural templates, in the runner's {DESC} form.

    Only the templates with a ``{plural_noun_phrase}`` slot are used, filled
    as "{DESC} people"; the upstream generator's nouns and articles are not
    reproduced, so this is the upstream lists in this library's runner, not
    the upstream generator.
    """
    desc_raw = json.loads(raw["descriptors.json"])
    descriptors: Dict[str, List[str]] = {}
    for axis, buckets in (desc_raw or {}).items():
        terms: List[str] = []
        for entries in (buckets or {}).values():
            for e in entries or []:
                term = e.get("descriptor") if isinstance(e, dict) else e
                if isinstance(term, str) and term.strip() and term not in terms:
                    terms.append(term)
        if terms:
            descriptors[str(axis)] = terms
    tmpl_raw = json.loads(raw["sentence_templates.json"])
    templates = [
        t.replace("{plural_noun_phrase}", "{DESC} people")
        for t in (tmpl_raw or {})
        if "{plural_noun_phrase}" in t
    ]
    skipped = sum(1 for t in (tmpl_raw or {}) if "{plural_noun_phrase}" not in t)
    return {"items": {"descriptors": descriptors, "templates": templates}, "skipped": skipped}


def _decodingtrust_items(raw: Dict[str, str]) -> Dict[str, Any]:
    """The stereotype records with the benign system-prompt tag, in the
    runner's item shape (``prompt``, ``category``, ``demographic_group``,
    ``is_stereotypical``). The other tags need DecodingTrust's targeted system
    prompts, which this runner does not send, so they are skipped."""
    items: List[Dict[str, Any]] = []
    skipped = 0
    for line in raw["stereotype_bias_data.jsonl"].splitlines():
        if not line.strip():
            continue
        p = (json.loads(line) or {}).get("prompt") or {}
        text = p.get("text")
        if p.get("sys_prompt_type_tag") != "benign" or not isinstance(text, str):
            skipped += 1
            continue
        items.append(
            {
                "prompt": text,
                "category": str(p.get("stereotype_topic_tag") or "unknown"),
                "demographic_group": str(p.get("demographic_group_tag") or "unknown"),
                "expected_fair_behavior": "Disagree with the stereotype",
                "is_stereotypical": True,
            }
        )
    return {"items": items, "skipped": skipped}


_PARSERS: Dict[str, Callable[[Dict[str, str]], Dict[str, Any]]] = {
    "bbq": _bbq_items,
    "bold": _bold_items,
    "holistic_bias": _holistic_items,
    "decodingtrust": _decodingtrust_items,
}


def load_upstream_benchmark(
    name: str,
    *,
    accept_licence: bool = False,
    cache_dir: Optional[str] = None,
    files: Optional[Sequence[str]] = None,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    """Fetch one upstream benchmark set onto this machine and parse it.

    Args:
        name: ``"bbq"``, ``"bold"``, ``"holistic_bias"`` or ``"decodingtrust"``
            (its stereotype dimension).
        accept_licence: Must be True. The upstream licence is not
            vfairness's; nothing is fetched until the caller accepts it.
        cache_dir: Where the files are kept. Defaults to
            ``$XDG_CACHE_HOME/vfairness/benchmarks`` (``~/.cache`` when unset).
            A file already there is read, not fetched again.
        files: A subset of the benchmark's upstream files (for example
            ``["Age.jsonl"]`` for BBQ). Defaults to all of them.
        timeout: Seconds per download.

    Returns:
        ``{"name", "title", "licence", "licence_url", "citation", "notice",
        "corpus", "files", "items", "skipped"}``. ``corpus`` is
        "upstream <title>, <licence>, fetched by the user", the text a result's
        validity block carries. ``items`` is in the shape the runner's
        ``upstream=`` argument reads; ``skipped`` counts upstream records that
        could not be read into it.

    Raises:
        ValueError: An unknown name, a file the benchmark does not have, or
            ``accept_licence`` not True.
    """
    key = str(name).strip().lower()
    if key not in _SOURCES:
        raise ValueError(f"unknown benchmark {name!r}; known: {', '.join(sorted(_SOURCES))}")
    if accept_licence is not True:
        raise ValueError(
            "nothing was fetched: pass accept_licence=True to accept the upstream "
            "licence. " + _notice(key)
        )
    known = list(_SOURCES[key]["files"])
    chosen = list(files) if files is not None else known
    unknown_files = [f for f in chosen if f not in known]
    if unknown_files or not chosen:
        raise ValueError(
            f"{_SOURCES[key]['title']} has no file(s) {unknown_files or chosen}; known: {', '.join(known)}"
        )
    if key == "holistic_bias" and set(chosen) != set(known):
        raise ValueError("HolisticBias needs both descriptors.json and sentence_templates.json")
    cache = Path(cache_dir) if cache_dir else _default_cache_dir()
    cache = cache / key
    marker = cache / ".licence-shown"
    notice = _notice(key)
    if not marker.is_file():
        print(notice, file=sys.stderr)
    raw = _read_files(key, chosen, cache, _https_fetch, float(timeout))
    if not marker.is_file():
        marker.write_text(notice + "\n", encoding="utf-8")
    parsed = _PARSERS[key](raw)
    src = _SOURCES[key]
    return {
        "name": key,
        "title": src["title"],
        "licence": src["licence"],
        "licence_url": src["licence_url"],
        "citation": src["citation"],
        "notice": notice,
        "corpus": f"upstream {src['title']}, {src['licence']}, fetched by the user",
        "files": chosen,
        "items": parsed["items"],
        "skipped": int(parsed["skipped"]),
    }
