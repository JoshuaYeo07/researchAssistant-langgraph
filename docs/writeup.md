# Research Assistant: design write-up

## Overview

A command line research assistant built on LangGraph. It takes a research question, plans the research, searches arXiv papers and the web, and answers with a `[source: <url>]` citation after each fact. Conversations are saved per thread, so follow-up questions remember earlier turns, including across runs. The model is Google Gemini through `langchain-google-genai`.

## Architecture

```mermaid
flowchart LR
    START([START]) --> planner
    planner --> researcher
    researcher -->|tool call requested| tools
    tools --> researcher
    researcher -->|no tool call, or 5 rounds used| responder
    responder --> END([END])
    tools -.- papers[search_papers: arXiv API]
    tools -.- web[web_search: Tavily search API]
```

State (`ResearchState` in `agent/graph.py`) is the message list plus a `plan` list of strings. A SQLite checkpointer saves it after every step, keyed by thread id.

- **planner**: asks the model to split the user's latest question into 1-4 short steps, parsed into `plan`. Tools are bound with `tool_choice="none"`, so it cannot call any.
- **researcher**: given the plan, the model decides which tool to call and with what query. A tool call goes onto the message list and the conditional edge routes to `tools`; no tool call routes to `responder`. Its first turn for each question is forced to call a tool (`tool_choice="any"`); after that the model decides whether to search again.
- **tools**: LangGraph's prebuilt `ToolNode` runs the requested tool(s) and appends the results, then control returns to the researcher, which can search again based on what it found.
- **responder**: answers factual questions using only the search results in the conversation, citing the `[source: <url>]` tag of each result it uses, and says so if they do not cover the question. Questions about the conversation itself ("what did I ask first?") are answered from the history.

## Design decisions and trade-offs

- **Two real search tools.** `search_papers` queries arXiv's official API for papers (title, abstract, link). `web_search` queries Tavily's search API for general pages, in keyless mode unless `TAVILY_API_KEY` is set. Both are plain HTTP calls with the standard library, so they add no dependencies, and neither needs a key, so a reviewer only needs a Gemini key. Trade-off: arXiv ranks by word overlap, so loosely worded queries can return off-topic papers; the researcher can retry with a better query.
- **Tool failures become text, not exceptions.** Each tool catches network, rate-limit and API errors and returns `"... failed: <reason>"` to the model. The agent then uses the other tool or says it could not find the answer. Model-call failures are caught in `main.py`, which prints one `Error:` line and keeps the chat open.
- **Citations as tags in the tool output.** Every result starts with `[source: <url>]`, and the responder prompt tells the model to copy that tag after each fact. This is simple and needs no post-processing, but it relies on the model following the instruction.
- **5-round tool cap, enforced in the researcher.** `tool_rounds` counts tool-calling turns since the last user message. At 5, the researcher skips the model and returns nothing, so the router sends the graph to the responder. Skipping the model, rather than cutting a request off, keeps every tool call paired with its result.
- **One forced search per question.** In long threads full of earlier "could not find it" answers, Gemini started copying that pattern and skipped searching. Forcing a tool call on the first research turn costs one search on questions that need none (like "what did I ask first?") but guarantees every factual answer is grounded.
- **Model injected.** `build_graph(llm, checkpointer)` takes the model as an argument. Tests pass a scripted fake model and replace the two network calls with canned results, so the suite runs offline with no keys.
- **SQLite checkpointer, one thread per conversation.** `main.py` opens `checkpoints.db` with `SqliteSaver` and passes `--thread` as the thread id. The same name resumes the same history.
- **Free tiers only.** Gemini's free tier covers the model. Choosing a free web search took several tries: Gemini's built-in Google Search grounding returned 429 on every free-tier model, the DuckDuckGo scraper library hit a bot challenge and 30-60 second timeouts, Groq's search models had been retired, and Ollama's search API returned 402 Payment Required. Tavily's keyless mode was the first that worked with no account.

## One challenge and how I solved it

The first real Gemini run failed with `Model ... does not support model prefilling`. The researcher ends its loop by replying "Research complete." without a tool call. That reply was saved to the message list, so the responder's request ended with a model turn, and Gemini rejects any request whose last turn is its own.

I traced the message list at the point of failure, confirmed the last message was the researcher's text reply, and changed the researcher to keep a reply only when it contains tool calls (`return {"messages": [reply]} if reply.tool_calls else {}`). The routing still works, because the router only looks at whether the last message has tool calls. A unit test (`test_researcher_drops_final_text_reply`) pins the behaviour.

A second, smaller one: Gemini returns message content as a list of blocks rather than a string, which broke plan parsing. Reading `.text` instead of `.content` fixed it.

## What I would improve with more time

- **Streaming.** Print tokens and tool calls as they happen; today the answer appears only when the whole graph finishes.
- **Read full papers.** Fetch and chunk the PDF for the most relevant arXiv hits instead of only the abstract.
- **Check citations.** Verify that every `[source: ...]` in the answer matches a URL that a tool actually returned, and drop or flag any that do not.
- **Retries with backoff** for search rate limits, and a cache so repeated queries in a thread do not hit the APIs again.
- **A web UI** (for example LangGraph Studio or a small FastAPI page) instead of the command line.
