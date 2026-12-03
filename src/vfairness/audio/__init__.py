"""Speech recognition fairness on transcripts (G-41).

The library takes text, not audio. :func:`asr_error_disparity` compares a
recogniser's word errors across groups of speakers with a Poisson model that
allows for differences between speakers; :func:`fleurs_references` fetches the
FLEURS reference transcripts (CC BY 4.0) at runtime, after the caller accepts
the licence. Transcription itself (for example with Whisper) happens outside
the library.

Optional dependencies: jiwer (Apache-2.0) for the word alignment and
statsmodels (BSD-3-Clause) for the model, both in the ``audio`` extra
(``pip install 'vfairness[audio]'``). Without them the function returns
``available`` False with the reason.

Not used, by licence: Fair-Speech and Casual Conversations v2 (Meta's limited
licences) and CORAAL (CC BY-NC-SA 4.0). Common Voice (CC0, with platform terms
that forbid re-identifying speakers) is a download the user makes under its own
terms; its ``client_id``, ``sentence`` and demographic columns map onto
``speakers``, ``references`` and ``groups``.
"""

from .asr import AUDIO_EXTRA_HINT, asr_error_disparity
from .fleurs import FLEURS_SOURCE, fleurs_references

__all__ = [
    "AUDIO_EXTRA_HINT",
    "FLEURS_SOURCE",
    "asr_error_disparity",
    "fleurs_references",
]
