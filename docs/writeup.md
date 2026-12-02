# Research Assistant: design write-up

## Overview

A command line research assistant built on LangGraph. It answers questions from a small local document corpus (`data/corpus/`: solar, wind, batteries), cites the file each fact came from as `[source: solar.md]`, and remembers the conversation per thread across runs. The model is Google Gemini through `langchain-google-genai`.

## Architecture

```
START → planner → researcher ⇄ tools → responder → END
```

State (`agent/state.py`) is the message list plus a `plan` list of strings.

- **planner**: asks the model to split the user's latest question into 1-4 short steps. The reply is parsed into `plan`. Tools are bound with `tool_choice="none"`, so it cannot call any.
- **researcher**: given the plan, the model decides whether to call `search_docs`. If it requests a tool, the call goes onto the message list and the graph routes to `tools`. If it does not, the graph routes to `responder`.
- **tools**: LangGraph's prebuilt `ToolNode` runs `search_docs` and appends the result, then control returns to the researcher.
- **responder**: answers using only the search results in the conversation, citing the `[source: ...]` tag after each fact. If the results do not cover the question, it says so.

## Design choices

- **Keyword search, not embeddings.** `search_docs` scores each paragraph by how many query words (longer than 2 characters) it contains and returns the top 3. For three short documents this is predictable, needs no extra service or model, and is easy to test. The code notes when to upgrade.
- **5-round tool cap, enforced in the researcher.** `tool_rounds` counts tool-calling turns since the last user message. At 5, the researcher skips the model and returns nothing, so the router sends the graph to the responder. Skipping the model, rather than cutting a request off, keeps every tool call paired with its result.
- **Model injected.** `build_graph(llm, checkpointer)` takes the model as an argument. Tests pass a scripted fake model, so the suite runs offline with no key.
- **SQLite checkpointer, one thread per conversation.** `main.py` opens `checkpoints.db` with `SqliteSaver` and passes `--thread` as the thread id. Same name resumes the same history, including across runs.
- **Gemini free tier.** The model is set by `GEMINI_MODEL` (default `gemini-3.5-flash-lite`) so it can be swapped when one model is overloaded or out of quota. Failures print an `Error:` line and the chat continues; the client retries at most twice.

## Gemini-specific notes

- Replies can arrive as a list of content blocks rather than a plain string, so the code reads `.text` instead of `.content`.
- Gemini rejects a request whose last turn is the model's own. When the researcher finishes without a tool call, its closing text reply ("Research complete.") would be that last turn, so the researcher drops it and returns nothing. The responder's request then ends on the user's message or a tool result.

## Limitations and next steps

- Keyword search has no stemming or synonyms, and it counts stopwords such as "the" and "and" as matches, which can pull in irrelevant paragraphs. Embeddings, or at least a stopword list, would fix this.
- The only tool is local document search. A web search tool would let it answer beyond the corpus.
- Output is printed once the whole answer is ready; streaming tokens would feel faster.
- Retries and error handling are minimal: a failed turn prints an error and the user asks again.
