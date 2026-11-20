"""Block all network access during tests. No DeepSeek API spend."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise RuntimeError("network calls are forbidden in tests")

    monkeypatch.setattr("socket.socket.connect", blocked)
    monkeypatch.setattr("socket.create_connection", blocked)

    import httpx

    monkeypatch.setattr(httpx.Client, "request", blocked)
    monkeypatch.setattr(httpx.AsyncClient, "request", blocked)

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", blocked)
