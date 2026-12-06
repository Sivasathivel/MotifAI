"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def memory_data_dir(tmp_path, monkeypatch):
    """Durable memory goes to a folder of the test, never to the user's data directory."""
    monkeypatch.setenv("MOTIF_AI_DATA_DIR", str(tmp_path / "motif-data"))
