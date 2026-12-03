import pytest

import agent.tools

PAPER = ("Solar cell efficiency", "http://arxiv.org/abs/1234.5678v1", "Solar panels convert sunlight into electricity.")
PAGE = ("Wind power pros and cons", "https://example.com/wind", "Wind output varies with the weather.")


@pytest.fixture
def offline_search(monkeypatch):
    """Replace both network calls with canned results so tests never go online."""
    monkeypatch.setattr(agent.tools, "fetch_arxiv", lambda query: [PAPER])
    monkeypatch.setattr(agent.tools, "fetch_web", lambda query: [PAGE])
