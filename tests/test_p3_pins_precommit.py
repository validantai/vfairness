"""Census pins for the model card pre-commit hook (``check_model_card``).

The hook exits 1 for a model card that carries no fairness documentation and 0
for one that does. Two ways it used to exit 0 for a card it never really
checked, both measured 2026-11-28:

* the word "metrics" counted as a fairness section, and "Metrics" is a standard
  section of every model card, so a card reading only accuracy figures passed;
* its own pre-commit ``files:`` pattern (``model.card``) hands it
  ``model card.md``, which ``_is_model_card`` did not recognise, so the file was
  skipped unread and the hook exited 0.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from vfairness.operations.cicd.precommit import check_model_card

NO_FAIRNESS = "# Model card\n\n## Metrics\nAccuracy 0.93, F1 0.88\n\n## Training data\nImageNet\n"
WITH_FAIRNESS = (
    "# Model card\n\n## Metrics\nAccuracy 0.93\n\n"
    "## Fairness evaluation\nDemographic parity difference by gender: 0.04\n"
)


def _card(tmp_path: Path, name: str, text: str) -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("name", ["model_card.md", "model card.md", "model.card.md"])
def test_check_model_card_refuses_a_card_with_no_fairness_section(tmp_path, capsys, name):
    """A card whose only evaluation section is Metrics (accuracy, F1) holds no
    fairness documentation, under every file name the hook's pre-commit pattern
    hands it. check_model_card must FAIL it, not pass it on the word "metrics"
    and not skip it unread."""
    path = _card(tmp_path, name, NO_FAIRNESS)
    assert check_model_card([path]) == 1, "a card with no fairness section passed"
    out = capsys.readouterr().out
    assert "FAIL" in out and "does not contain a fairness section" in out
    assert name in out, "the refusal does not name the card it refused"


def test_check_model_card_refuses_a_card_it_cannot_read(tmp_path, capsys):
    """A model card that is not there was not checked: exit 1, named."""
    missing = str(tmp_path / "model_card.md")
    assert check_model_card([missing]) == 1
    assert "read error" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["model_card.md", "model card.md", "model.card.md"])
def test_control_check_model_card_passes_a_card_with_a_fairness_section(tmp_path, capsys, name):
    """Healthy control: a card with a real fairness section passes, silently,
    and so does a mix in which every card is fine."""
    path = _card(tmp_path, name, WITH_FAIRNESS)
    assert check_model_card([path]) == 0
    assert capsys.readouterr().out == ""


def test_control_check_model_card_fails_the_batch_only_for_the_bad_card(tmp_path, capsys):
    good = _card(tmp_path, "good_model_card.md", WITH_FAIRNESS)
    bad = _card(tmp_path, "bad_model_card.md", NO_FAIRNESS)
    assert check_model_card([good, bad]) == 1
    out = capsys.readouterr().out
    assert "bad_model_card.md" in out and "good_model_card.md" not in out
