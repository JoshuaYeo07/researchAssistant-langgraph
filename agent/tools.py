import json
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from langchain_core.tools import tool

ARXIV_URL = "https://export.arxiv.org/api/query"
OLLAMA_SEARCH_URL = "https://ollama.com/api/web_search"
ATOM = "{http://www.w3.org/2005/Atom}"
MAX_RESULTS = 3
MAX_PAGE_CHARS = 1500  # web results can be whole pages; keep the prompt small

Result = tuple[str, str, str]  # (title, url, text)


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())  # arXiv titles and abstracts contain hard line breaks


def parse_arxiv(feed_xml: bytes) -> list[Result]:
    feed = ET.fromstring(feed_xml)
    return [(_clean(e.findtext(f"{ATOM}title")), _clean(e.findtext(f"{ATOM}id")),
             _clean(e.findtext(f"{ATOM}summary")))
            for e in feed.iter(f"{ATOM}entry")]


def fetch_arxiv(query: str) -> list[Result]:
    # arXiv ORs the words and ranks by relevance, so natural-language queries work.
    params = urllib.parse.urlencode({"search_query": f"all:{query}", "max_results": MAX_RESULTS})
    with urllib.request.urlopen(f"{ARXIV_URL}?{params}", timeout=20) as resp:
        return parse_arxiv(resp.read())


def fetch_web(query: str) -> list[Result]:
    key = os.getenv("OLLAMA_API_KEY")
    if not key:
        raise RuntimeError("OLLAMA_API_KEY is not set")
    request = urllib.request.Request(
        OLLAMA_SEARCH_URL,
        data=json.dumps({"query": query, "max_results": MAX_RESULTS}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=20) as resp:
        results = json.load(resp)["results"]
    return [(r["title"], r["url"], r["content"][:MAX_PAGE_CHARS]) for r in results]


def format_results(results: list[Result]) -> str:
    return "\n\n".join(f"[source: {url}]\nTitle: {title}\n{text}" for title, url, text in results)


def _run_search(fetch, query: str, label: str) -> str:
    # Network or API failures go back to the agent as text, so it can try the other tool instead of crashing.
    try:
        results = fetch(query)
    except Exception as exc:
        return f"{label} failed: {exc}"
    return format_results(results) or f"{label} found no results."


@tool
def search_papers(query: str) -> str:
    """Search arXiv for research papers. Returns titles, abstracts and links. Best for scientific and technical topics."""
    return _run_search(fetch_arxiv, query, "Paper search")


@tool
def web_search(query: str) -> str:
    """Search the web. Returns page titles, text and links. Best for general, practical or recent topics."""
    return _run_search(fetch_web, query, "Web search")


TOOLS = [search_papers, web_search]
