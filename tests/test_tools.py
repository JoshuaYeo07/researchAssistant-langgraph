import io
import json

import agent.tools
from agent.tools import parse_arxiv, search_papers, web_search

FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2108.00589v1</id>
    <title>Frequency support for
      wind turbines</title>
    <summary>  Wind plants must provide
      frequency support.  </summary>
  </entry>
</feed>"""


def test_parse_arxiv_extracts_title_link_and_abstract():
    assert parse_arxiv(FEED) == [(
        "Frequency support for wind turbines",
        "http://arxiv.org/abs/2108.00589v1",
        "Wind plants must provide frequency support.",
    )]


def test_parse_arxiv_empty_feed():
    assert parse_arxiv(b'<feed xmlns="http://www.w3.org/2005/Atom"></feed>') == []


def test_search_papers_tags_sources(offline_search):
    out = search_papers.invoke({"query": "solar"})
    assert out.startswith("[source: http://arxiv.org/abs/1234.5678v1]")
    assert "Title: Solar cell efficiency" in out


def test_web_search_tags_sources(offline_search):
    assert "[source: https://example.com/wind]" in web_search.invoke({"query": "wind"})


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return False


def capture_tavily(monkeypatch):
    sent = {}

    def fake_urlopen(request, timeout):
        sent["headers"] = {k.lower(): v for k, v in request.header_items()}
        sent["body"] = json.loads(request.data)
        return FakeResponse(json.dumps({"results": [
            {"title": "Wind", "url": "https://example.com/wind", "content": "x" * 5000}]}).encode())

    monkeypatch.setattr(agent.tools.urllib.request, "urlopen", fake_urlopen)
    return sent


def test_fetch_web_with_key_sends_bearer_and_parses_results(monkeypatch):
    sent = capture_tavily(monkeypatch)
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    [(title, url, text)] = agent.tools.fetch_web("wind power")
    assert sent["headers"]["authorization"] == "Bearer test-key"
    assert sent["body"] == {"query": "wind power", "max_results": 3}
    assert (title, url) == ("Wind", "https://example.com/wind")
    assert len(text) == agent.tools.MAX_PAGE_CHARS


def test_fetch_web_without_key_uses_keyless_mode(monkeypatch):
    sent = capture_tavily(monkeypatch)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    agent.tools.fetch_web("wind power")
    assert sent["headers"]["x-tavily-access-mode"] == "keyless"
    assert "authorization" not in sent["headers"]


def test_search_reports_no_results(monkeypatch):
    monkeypatch.setattr(agent.tools, "fetch_arxiv", lambda query: [])
    assert search_papers.invoke({"query": "zzzz"}) == "Paper search found no results."


def test_search_failure_returns_message_instead_of_raising(monkeypatch):
    def down(query):
        raise ConnectionError("network unreachable")
    monkeypatch.setattr(agent.tools, "fetch_web", down)
    assert web_search.invoke({"query": "wind"}) == "Web search failed: network unreachable"
