# Research Assistant Agent (LangGraph)

A research assistant agent built with LangGraph: planner → researcher → responder,
with tool calling, persistent conversation state and cited sources.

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
5. Copy `.env.example` to `.env` and fill it in:
   ```
   GOOGLE_API_KEY=your-key-here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```
   If a model returns 503 "high demand", set `GEMINI_MODEL` to another free model such as `gemini-3.1-flash-lite`.

## Usage

```
python main.py --thread demo
```

Type a question at the `You:` prompt and type `exit` to quit. Example: `What are the pros and cons of solar panels?` returns an answer citing `[source: solar.md]`.

Conversation memory is stored in `checkpoints.db` next to `main.py` (git-ignored). Using the same `--thread` name again continues that conversation, so a follow-up in a later run remembers earlier questions. A new name starts fresh; without `--thread` the name is `default`.

If the model call fails (for example 503 overloaded or 429 quota), one `Error: ...` line is printed and the chat continues. The client retries at most 2 times first.

## Tests

```
pytest
```

The tests run offline: they use a scripted fake model (`tests/fakes.py`), so no API key or network is needed.

## Project layout

```
main.py             command line chat loop (Gemini + SQLite checkpointer)
agent/state.py      graph state: messages plus the plan
agent/tools.py      search_docs tool (keyword search over data/corpus/)
agent/nodes.py      planner, researcher, responder nodes and routing
agent/graph.py      builds and compiles the LangGraph graph
data/corpus/        the research documents (solar.md, wind.md, batteries.md)
tests/              offline tests
docs/writeup.md     design write-up
```

## Adding documents

Drop `.md` files into `data/corpus/`. Separate paragraphs with a blank line; each paragraph is searched and cited as one passage, tagged with its file name.
