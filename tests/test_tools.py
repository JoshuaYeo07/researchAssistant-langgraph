import io
import json

import agent.tools
from agent.tools import parse_arxiv, search_papers, web_search

FEED = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
  <id>http://arxiv.org/abs/2108.00589v1</id>
  <title>Frequency support for
    wind turbines</title>
  <summary> Wind plants must provide frequency support. </summary>
</entry></feed>"""


def test_parse_arxiv_extracts_title_link_and_abstract():
    assert parse_arxiv(FEED) == [("Frequency support for wind turbines", "http://arxiv.org/abs/2108.00589v1",
                                  "Wind plants must provide frequency support.")]


def test_search_papers_tags_sources(offline_search):
    out = search_papers.invoke({"query": "solar"})
    assert out.startswith("[source: http://arxiv.org/abs/1234.5678v1]\nTitle: Solar cell efficiency")


def test_fetch_web_auth_and_parsing(monkeypatch):
    sent = []
    page = {"title": "Wind", "url": "https://example.com/wind", "content": "x" * 5000}

    def fake_urlopen(request, timeout):
        sent.append({k.lower(): v for k, v in request.header_items()})
        return io.BytesIO(json.dumps({"results": [page]}).encode())

    monkeypatch.setattr(agent.tools.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    [(title, url, text)] = agent.tools.fetch_web("wind")
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    agent.tools.fetch_web("wind")
    assert (title, url, len(text)) == ("Wind", "https://example.com/wind", agent.tools.MAX_PAGE_CHARS)
    assert sent[0]["x-tavily-access-mode"] == "keyless" and "authorization" not in sent[0]
    assert sent[1]["authorization"] == "Bearer test-key"


def test_search_reports_no_results(monkeypatch):
    monkeypatch.setattr(agent.tools, "fetch_arxiv", lambda query: [])
    assert search_papers.invoke({"query": "zzzz"}) == "Paper search found no results."


def test_search_failure_returns_message_instead_of_raising(monkeypatch):
    def down(query):
        raise ConnectionError("network unreachable")
    monkeypatch.setattr(agent.tools, "fetch_web", down)
    assert web_search.invoke({"query": "wind"}) == "Web search failed: network unreachable"
