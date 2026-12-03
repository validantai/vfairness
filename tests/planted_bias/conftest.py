"""Keep the full planted-bias grid out of ordinary runs.

The suite runs with no marker filter, so a test marked ``planted`` would run on
every push and cost tens of minutes. It is skipped unless the marker expression
selects it (``pytest -m planted``). The smoke tests carry no marker and always run.
"""

from __future__ import annotations

import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list) -> None:
    expr = config.getoption("markexpr", "") or ""
    if "planted" in expr and "not planted" not in expr:
        return
    skip = pytest.mark.skip(reason="full planted-bias grid: select it with `pytest -m planted`")
    for item in items:
        if item.get_closest_marker("planted") is not None:
            item.add_marker(skip)
