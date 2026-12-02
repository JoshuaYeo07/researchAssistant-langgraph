from agent.tools import search_corpus, search_docs


def test_search_corpus_returns_matching_paragraph_with_filename(corpus):
    results = search_corpus("solar panels", corpus)
    assert results[0][0] == "solar.md"
    assert "solar" in results[0][1].lower()


def test_search_corpus_is_case_insensitive(corpus):
    assert search_corpus("SOLAR", corpus)[0][0] == "solar.md"


def test_search_corpus_no_match_returns_empty(corpus):
    assert search_corpus("zzzz chromodynamics", corpus) == []


def test_search_corpus_missing_dir_returns_empty(tmp_path):
    assert search_corpus("solar", tmp_path / "nope") == []


def test_search_docs_tool_tags_sources(corpus):
    out = search_docs.invoke({"query": "wind turbines"})
    assert "[source: wind.md]" in out


def test_search_docs_tool_reports_no_match(corpus):
    assert search_docs.invoke({"query": "zzzz chromodynamics"}) == "No matching documents found."
