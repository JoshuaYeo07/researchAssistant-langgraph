from pathlib import Path

from langchain_core.tools import tool

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"


# shortcut: keyword match, upgrade to embeddings if the corpus grows past a few dozen docs
def search_corpus(query: str, docs_dir: Path, k: int = 3) -> list[tuple[str, str]]:
    words = [w for w in query.lower().split() if len(w) > 2]
    scored = []
    for path in sorted(docs_dir.glob("*.md")):
        for para in path.read_text(encoding="utf-8").split("\n\n"):
            para = para.strip()
            score = sum(w in para.lower() for w in words)
            if score > 0:
                scored.append((score, path.name, para))
    scored.sort(key=lambda s: -s[0])  # stable: ties keep file order
    return [(name, para) for _, name, para in scored[:k]]


@tool
def search_docs(query: str) -> str:
    """Search the local research documents. Returns matching passages tagged with their source file."""
    results = search_corpus(query, DOCS_DIR)
    if not results:
        return "No matching documents found."
    return "\n\n".join(f"[source: {name}]\n{para}" for name, para in results)


TOOLS = [search_docs]
