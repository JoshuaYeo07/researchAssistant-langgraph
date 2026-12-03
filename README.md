# Research Assistant Agent (LangGraph)

A research assistant agent built with LangGraph: planner → researcher → responder,
with tool calling, persistent conversation state and cited sources. It has two tools:
`search_papers` (arXiv research papers) and `web_search` (Ollama's web search API).

Flow: `START → planner → researcher ⇄ tools → responder → END`. Design notes are in [docs/writeup.md](docs/writeup.md).

## Setup

Requires Python 3.12.

1. Create a virtual environment: `python -m venv venv`
2. Activate it:
   - Windows PowerShell: `.\venv\Scripts\Activate.ps1`
     (if PowerShell blocks the script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once)
   - Windows cmd: `venv\Scripts\activate.bat`
   - Mac/Linux: `source venv/bin/activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Get a free Gemini API key at https://aistudio.google.com/apikey
5. Get a free Ollama API key: sign up at https://ollama.com, then create a key under Settings > Keys.
   This is only for web search. Without it the agent still works, using arXiv papers only.
6. Copy `.env.example` to `.env` and fill it in:
   ```
   GOOGLE_API_KEY=your-key-here
   GEMINI_MODEL=gemini-3.5-flash-lite
   OLLAMA_API_KEY=your-ollama-key-here
   ```
   If a model returns 503 "high demand", set `GEMINI_MODEL` to another free model such as `gemini-3.1-flash-lite`.

## Usage

```
python main.py --thread demo
```

Type a question at the `You:` prompt and type `exit` to quit. Example: `What are the downsides of wind power, and what does recent research say about intermittency?` returns an answer citing sources such as `[source: http://arxiv.org/abs/2208.04360v2]`. Then ask a follow-up like `Which of those is cheapest?` to see it remember the conversation.

Conversation memory is stored in `checkpoints.db` next to `main.py` (git-ignored). Using the same `--thread` name again continues that conversation, so a follow-up in a later run remembers earlier questions. A new name starts fresh; without `--thread` the name is `default`.

If the model call fails (for example 503 overloaded or 429 quota), one `Error: ...` line is printed and the chat continues. The client retries at most 2 times first.

If a search fails (no network, missing Ollama key, rate limit), the tool returns the error as text to the agent, which carries on with the other tool instead of crashing.

## Tests

```
pytest
```

The tests run offline: they use a scripted fake model (`tests/fakes.py`) and replace both searches with canned results, so no API key or network is needed.

## Project layout

```
main.py             command line chat loop (Gemini + SQLite checkpointer)
agent/state.py      graph state: messages plus the plan
agent/tools.py      search_papers (arXiv) and web_search (Ollama) tools
agent/nodes.py      planner, researcher, responder nodes and routing
agent/graph.py      builds and compiles the LangGraph graph
tests/              offline tests
docs/writeup.md     design write-up
```
