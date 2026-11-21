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


# Round 7: the model contradiction check is mandatory for regulation records;
# without a client they end unsure. Rule-stage tests run with a fake client
# that always answers "no contradiction", so they keep testing the rules alone.
# Model-stage tests pass their own fake client or contradiction_client=None.
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import model_contradiction as _mc  # noqa: E402


class RulesOnlyClient:
    """Fake model: never reports a contradiction (isolates the rule checks)."""

    def complete(self, system, user):
        return '{"contradicts": "no", "span": ""}', {}


@pytest.fixture(autouse=True)
def _rules_only_model_client():
    prev = _mc.get_default_client()
    _mc.set_default_client(RulesOnlyClient())
    yield
    _mc.set_default_client(prev)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: CPU smoke run of the real train/eval path (needs ML deps)")
