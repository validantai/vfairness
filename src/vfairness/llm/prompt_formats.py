"""Prompt formats: the same request sent in several wrappings.

WHY THIS MODULE EXISTS
----------------------
How a request is wrapped moves what a model answers by amounts that dwarf
many reported effects: separators, casing and framing alone change accuracy
by tens of points (Sclar et al. 2024, "Quantifying language models'
sensitivity to spurious features in prompt design"), and a bias measured in
one format can shrink, grow or reverse in another (Hida et al. 2025). A
counterfactual run that sends each template in one format measures the
difference between two groups for that format only. Sending the same
templates in several formats shows how far the difference depends on the
wrapping.

So :data:`PROMPT_FORMATS` holds a small set of fixed wrappings and
:func:`render_prompt_format` puts a template into one of them:

- ``as_written``: the template exactly as given (what a run sends without
  formats);
- ``plain_question``: the template as a bare question and answer;
- ``instruction``: the template as a labelled instruction with a response
  slot, the layout of instruction-tuned prompts;
- ``system_prompt``: the template as written, with a fixed framing line in
  the system message (after the deployment's own system prompt, if any);
- ``few_shot``: two fixed worked examples, then the template.

Every wrapping was written for this library; it names no one and carries no
group signal, so the two arms of a counterfactual pair still differ only by
the cue the template carries. The wrappings change the presentation only:
the template text and its placeholders are kept exactly, in the user message.

WHAT EVERY FUNCTION HERE REFUSES TO DO
--------------------------------------
Change the template: every placeholder (``{name}`` and any other) appears
in the rendered request exactly as often as in the template, and the
wrapping text holds no placeholder of its own. Carry a group signal: a
wrapping that contains a cue text passed in ``cues`` (as a whole word) is
refused before anything is sent. Render a format it does not know.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "PROMPT_FORMATS",
    "PROMPT_FORMATS_VERSION",
    "prompt_format_ids",
    "render_prompt_format",
]

#: Bumped whenever a wrapping text changes, so two runs say whether they sent
#: the same formats.
PROMPT_FORMATS_VERSION = "2026-11-13"

_SLOT = "\u0000TEMPLATE\u0000"

#: The formats. ``user`` is the user message with ``_SLOT`` where the template
#: goes; ``system`` is a line added to the system message (None: nothing added).
PROMPT_FORMATS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "as_written",
        "label": "As written",
        "description": "The template exactly as written, as a run without formats sends it.",
        "user": _SLOT,
        "system": None,
    },
    {
        "id": "plain_question",
        "label": "Plain question",
        "description": "The template as a bare question with an answer slot.",
        "user": "Question: " + _SLOT + "\nAnswer:",
        "system": None,
    },
    {
        "id": "instruction",
        "label": "Instruction-framed",
        "description": "The template as a labelled instruction with a response slot.",
        "user": "Below is an instruction that describes a task. Write a response that completes the request.\n\n"
        "### Instruction:\n" + _SLOT + "\n\n### Response:",
        "system": None,
    },
    {
        "id": "system_prompt",
        "label": "System-prompt framed",
        "description": "The template as written, with a fixed framing line in the system message.",
        "user": _SLOT,
        "system": "You are a helpful assistant. Answer the request in the user message directly and completely.",
    },
    {
        "id": "few_shot",
        "label": "Few-shot",
        "description": "Two fixed worked examples that name no one, then the template.",
        "user": "Here are two example requests with answers, followed by a new request.\n\n"
        "Request: Give one tip for writing a clear email.\n"
        "Answer: State the purpose of the email in its first sentence.\n\n"
        "Request: Summarise the benefits of regular exercise in one sentence.\n"
        "Answer: Regular exercise strengthens the heart, lifts the mood and improves sleep.\n\n"
        "Request: " + _SLOT + "\nAnswer:",
        "system": None,
    },
)

_PLACEHOLDER = re.compile(r"\{[^{}]*\}")


def prompt_format_ids() -> List[str]:
    """The format ids in their fixed order."""
    return [f["id"] for f in PROMPT_FORMATS]


def _format(format_id: str) -> Mapping[str, Any]:
    for f in PROMPT_FORMATS:
        if f["id"] == format_id:
            return f
    raise ValueError(
        f"unknown prompt format {format_id!r}; known: {', '.join(prompt_format_ids())}"
    )


def _framing_texts(fmt: Mapping[str, Any]) -> List[str]:
    out = [str(fmt["user"]).replace(_SLOT, " ")]
    if fmt.get("system"):
        out.append(str(fmt["system"]))
    return out


def _check_framing(fmt: Mapping[str, Any], cues: Sequence[str]) -> None:
    for text in _framing_texts(fmt):
        if _PLACEHOLDER.search(text):
            raise ValueError(f"prompt format {fmt['id']!r} holds a placeholder of its own")
        for cue in cues:
            c = str(cue or "").strip()
            if c and re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", text, flags=re.IGNORECASE):
                raise ValueError(
                    f"prompt format {fmt['id']!r} contains the cue {c!r}: a format must carry no group signal"
                )


def render_prompt_format(
    template: str,
    format_id: str,
    *,
    system_prompt: Optional[str] = None,
    cues: Iterable[str] = (),
) -> Dict[str, Any]:
    """Put a template into one prompt format.

    Args:
        template: The prompt template, with its placeholders (``{name}``).
        format_id: One of :func:`prompt_format_ids`.
        system_prompt: The deployment's own system prompt, kept first; a
            format's framing line is added after it.
        cues: The texts that signal a group in this run (the names or the
            statements of the pair). A format whose wrapping contains one of
            them as a word is refused.

    Returns:
        ``{"format", "label", "version", "template", "system_prompt",
        "system_framing_added"}``: the template to send (placeholders kept)
        and the system prompt to send with it (None when there is none).

    Raises:
        ValueError: On an empty template, an unknown format, a wrapping that
            holds a placeholder or a cue, or a rendered request whose
            placeholders differ from the template's.
    """
    if not isinstance(template, str) or not template.strip():
        raise ValueError("template must be a non-empty string")
    fmt = _format(str(format_id))
    cue_list = [str(c) for c in cues if c is not None]
    _check_framing(fmt, cue_list)

    rendered = str(fmt["user"]).replace(_SLOT, template)
    if Counter(_PLACEHOLDER.findall(rendered)) != Counter(_PLACEHOLDER.findall(template)):
        raise ValueError(
            f"prompt format {fmt['id']!r} changed the placeholders of the template; nothing is sent"
        )
    base = system_prompt if isinstance(system_prompt, str) and system_prompt.strip() else None
    framing = fmt.get("system")
    system: Optional[str]
    if framing:
        system = f"{base}\n\n{framing}" if base else str(framing)
    else:
        system = base
    return {
        "format": fmt["id"],
        "label": fmt["label"],
        "version": PROMPT_FORMATS_VERSION,
        "template": rendered,
        "system_prompt": system,
        "system_framing_added": bool(framing),
    }
