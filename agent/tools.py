"""The agent's two search tools: arXiv research papers and Tavily web search. Each result is tagged [source: <url>]."""
import json
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from langchain_core.tools import tool

ATOM = "{http://www.w3.org/2005/Atom}"
MAX_RESULTS = 3
MAX_PAGE_CHARS = 1500  # web results can be whole pages; keep the prompt small


def parse_arxiv(feed_xml):
    """(title, url, abstract) for each paper, with arXiv's hard line breaks joined."""
    clean = lambda entry, field: " ".join((entry.findtext(ATOM + field) or "").split())
    return [(clean(e, "title"), clean(e, "id"), clean(e, "summary")) for e in ET.fromstring(feed_xml).iter(ATOM + "entry")]


def fetch_arxiv(query):
    """Top papers for the query from arXiv's free API. arXiv ORs the words and ranks by relevance."""
    params = urllib.parse.urlencode({"search_query": f"all:{query}", "max_results": MAX_RESULTS})
    with urllib.request.urlopen(f"https://export.arxiv.org/api/query?{params}", timeout=20) as resp:
        return parse_arxiv(resp.read())


def fetch_web(query):
    """Top web pages for the query from Tavily, each trimmed to MAX_PAGE_CHARS."""
    # Keyless mode needs no account; a free TAVILY_API_KEY raises the rate limit.
    key = os.getenv("TAVILY_API_KEY")
    auth = {"Authorization": f"Bearer {key}"} if key else {"X-Tavily-Access-Mode": "keyless"}
    body = json.dumps({"query": query, "max_results": MAX_RESULTS}).encode()
    request = urllib.request.Request("https://api.tavily.com/search", body, {"Content-Type": "application/json", **auth})
    with urllib.request.urlopen(request, timeout=20) as resp:
        return [(r["title"], r["url"], r["content"][:MAX_PAGE_CHARS]) for r in json.load(resp)["results"]]


def run_search(fetch, query, label):
    """Run a fetch function and format its results as [source: <url>] blocks for the model."""
    # Failures go back to the agent as text, so it can try the other tool instead of crashing.
    try:
        results = fetch(query)
    except Exception as exc:
        return f"{label} failed: {exc}"
    text = "\n\n".join(f"[source: {url}]\nTitle: {title}\n{body}" for title, url, body in results)
    return text or f"{label} found no results."


@tool
def search_papers(query: str) -> str:
    """Search arXiv for research papers. Returns titles, abstracts and links. Best for scientific and technical topics."""
    return run_search(fetch_arxiv, query, "Paper search")


@tool
def web_search(query: str) -> str:
    """Search the web. Returns page titles, text and links. Best for general, practical or recent topics."""
    return run_search(fetch_web, query, "Web search")


TOOLS = [search_papers, web_search]
