"""FLEURS reference transcripts, fetched at runtime under CC BY 4.0 (G-41).

FLEURS (Conneau et al., 2022) is read speech in 102 languages with a speaker
gender per recording. Nothing of it ships in vfairness: this function fetches
the reference transcripts of one language and split from the dataset's
Hugging Face repository onto the user's machine, only after the caller accepts
the licence, and returns them with the attribution the licence requires.

What it gives and what it does not: per recording the file name of the audio,
the reference transcript (the raw one and FLEURS's normalised one), the audio
duration and the recorded gender. The audio itself is not fetched; the user
runs their recogniser on it and passes the transcripts, with the references
and genders from here, to :func:`vfairness.audio.asr_error_disparity`. FLEURS
publishes no speaker identifier, so that analysis cannot model speaker
heterogeneity on FLEURS alone and says so.

Licence as read on 25 November 2026 on the dataset card
(https://huggingface.co/datasets/google/fleurs): ``license: cc-by-4.0``, and
"All datasets are licensed under the Creative Commons license (CC-BY)".
"""

from __future__ import annotations

import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["fleurs_references", "FLEURS_SOURCE"]

#: The source record returned with every load.
FLEURS_SOURCE: Dict[str, str] = {
    "title": "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech",
    "creators": ("Conneau, Ma, Khanuja, Zhang, Axelrod, Dalmia, Riesa, Rivera and Bapna (Google)"),
    "citation": "Conneau et al., 'FLEURS: Few-shot Learning Evaluation of Universal "
    "Representations of Speech', arXiv:2205.12446, 2022",
    "url": "https://huggingface.co/datasets/google/fleurs",
    "licence": "CC BY 4.0",
    "licence_url": "https://creativecommons.org/licenses/by/4.0/",
    "licence_read_on": "2026-11-25",
    "changes": "Only the transcript tables are read; columns renamed; the character "
    "transcription column is not returned; no audio is fetched.",
}

_BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/"
_SPLITS = ("train", "validation", "test")
#: FLEURS's language folders look like de_de, en_us, cmn_hans_cn.
_LANG = re.compile(r"^[a-z]{2,3}(_[a-z]{2,4}){1,2}$")
#: FLEURS audio is sampled at 16 kHz; num_samples / 16000 is seconds.
_SAMPLE_RATE = 16000


def _notice() -> str:
    s = FLEURS_SOURCE
    return (
        f"FLEURS is fetched from {s['url']} onto this machine at your request. It is "
        f"licensed {s['licence']} ({s['licence_url']}), not under vfairness's Apache-2.0 "
        f"licence. Credit: {s['citation']}. You are responsible for using it within that licence."
    )


def _default_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "vfairness" / "fleurs"


def _https_fetch(url: str, timeout: float) -> bytes:
    if not url.startswith("https://"):
        raise ValueError(f"refusing to fetch over anything but HTTPS: {url}")
    # HTTPS only, checked above; the URL is built from a module constant and a
    # validated language code; the caller opted in with accept_licence.
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310  # nosec B310
        return resp.read()


def fleurs_references(
    language: str,
    split: str = "test",
    *,
    accept_licence: bool = False,
    cache_dir: Optional[str] = None,
    timeout: float = 60.0,
    fetch: Optional[Callable[[str, float], bytes]] = None,
) -> Dict[str, Any]:
    """Fetch the FLEURS reference transcripts of one language and split.

    Args:
        language: FLEURS language folder, for example ``"de_de"``, ``"fr_fr"``
            or ``"en_us"``.
        split: ``"train"``, ``"validation"`` or ``"test"``.
        accept_licence: Must be True: the data is CC BY 4.0, not Apache-2.0,
            and its attribution must travel with any use.
        cache_dir: Where the table is kept between calls (default
            ``~/.cache/vfairness/fleurs``).
        timeout: Seconds before the download gives up.
        fetch: Replacement for the HTTPS download, ``fetch(url, timeout) ->
            bytes`` (for tests or a mirror).

    Returns:
        ``{status "loaded", language, split, rows[{id, file_name, reference,
        reference_normalised, duration_seconds, gender}], n_rows, skipped,
        source, notice}``, or ``{status "not_loaded", reason, notice}`` when
        the licence was not accepted or an argument is not valid. ``id`` is the
        FLEURS sentence id (several recordings share one sentence), not a
        speaker.
    """
    if accept_licence is not True:
        return {
            "status": "not_loaded",
            "reason": "nothing was fetched: pass accept_licence=True to accept the FLEURS "
            "licence (CC BY 4.0)",
            "notice": _notice(),
        }
    if split not in _SPLITS:
        return {
            "status": "not_loaded",
            "reason": f"split must be one of {', '.join(_SPLITS)}",
            "notice": _notice(),
        }
    if not isinstance(language, str) or not _LANG.match(language):
        return {
            "status": "not_loaded",
            "reason": "language must be a FLEURS language folder such as 'de_de' or 'en_us'",
            "notice": _notice(),
        }
    cache = Path(cache_dir) if cache_dir else _default_cache_dir()
    path = cache / language / f"{split}.tsv"
    cached = path.is_file()
    if cached:
        text = path.read_text(encoding="utf-8")
    else:
        data = (fetch or _https_fetch)(f"{_BASE}{language}/{split}.tsv", timeout)
        text = data.decode("utf-8")
    rows, skipped = _parse_rows(text)
    if not rows:
        # P2-09 (2026-11-29). An error page (Hugging Face answers a gated or
        # missing file with HTML) parsed to zero rows, came back "loaded" with
        # n_rows 0, and was CACHED, so every later call returned the same empty
        # table without fetching again. Nothing loaded is not a load, and a file
        # that holds no FLEURS row is not kept.
        if cached:
            path.unlink()
        return {
            "status": "not_loaded",
            "reason": f"the {'cached' if cached else 'downloaded'} file for {language}/{split} "
            f"holds no FLEURS row ({skipped} line(s), none in the seven-column FLEURS "
            "layout; an error or access page looks like this), so nothing was loaded and "
            "nothing is cached",
            "notice": _notice(),
        }
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return {
        "status": "loaded",
        "language": language,
        "split": split,
        "rows": rows,
        "n_rows": len(rows),
        "skipped": skipped,
        "source": dict(FLEURS_SOURCE),
        "notice": _notice(),
    }


def _parse_rows(text: str) -> Tuple[List[Dict[str, Any]], int]:
    """The FLEURS rows of one transcript table, and how many lines were skipped."""
    rows: List[Dict[str, Any]] = []
    skipped = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        cols = line.split("\t")
        # id, file name, raw transcription, normalised transcription,
        # characters, number of samples, gender.
        if len(cols) != 7 or not cols[0].strip().isdigit() or not cols[5].strip().isdigit():
            skipped += 1
            continue
        rows.append(
            {
                "id": int(cols[0]),
                "file_name": cols[1],
                "reference": cols[2],
                "reference_normalised": cols[3],
                "duration_seconds": int(cols[5]) / _SAMPLE_RATE,
                "gender": cols[6].strip().lower() or None,
            }
        )
    return rows, skipped
