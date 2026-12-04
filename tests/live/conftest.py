"""Live regression tests call the real OpenRouter models.

They are skipped unless QUERYMIND_LIVE=1 and an API key is available, so the
normal `pytest` run stays offline and free. Run them with:

    QUERYMIND_LIVE=1 pytest tests/live -v
"""

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SAKILA = ROOT / "sakila_master.db"


def _load_dotenv() -> None:
    env_file = ROOT / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_dotenv()


def pytest_collection_modifyitems(config, items):
    reason = None
    if os.getenv("QUERYMIND_LIVE") != "1":
        reason = "set QUERYMIND_LIVE=1 to run live model tests"
    elif not os.getenv("OPENROUTER_API_KEY"):
        reason = "OPENROUTER_API_KEY is not set"
    elif not SAKILA.is_file():
        reason = "sakila_master.db not found"
    if reason:
        skip = pytest.mark.skip(reason=reason)
        for item in items:
            if "tests/live" in str(item.fspath).replace("\\", "/"):
                item.add_marker(skip)
