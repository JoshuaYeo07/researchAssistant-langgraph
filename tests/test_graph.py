from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from agent import build_graph
from agent.nodes import MAX_TOOL_ROUNDS
from tests.fakes import FakeLLM

def search_call(i, q="solar panels"):
    return AIMessage("", tool_calls=[{"name": "search_papers", "args": {"query": q}, "id": f"c{i}"}])

def cfg(thread):
    return {"configurable": {"thread_id": thread}}

PAPER_URL = "http://arxiv.org/abs/1234.5678v1"

def test_graph_plans_researches_and_answers_with_citation(offline_search):
    answer = f"Solar panels work. [source: {PAPER_URL}]"
    llm = FakeLLM(messages=iter([
        AIMessage("1. Look up solar panels"), search_call(1),
        AIMessage("Research complete."), AIMessage(answer),
    ]))
    out = build_graph(llm).invoke({"messages": [("user", "How do solar panels work?")]})
    assert out["plan"] == ["Look up solar panels"]
    assert any(isinstance(m, ToolMessage) and f"[source: {PAPER_URL}]" in m.content for m in out["messages"])
    assert out["messages"][-1].content == answer

def test_graph_runs_both_tools_in_one_turn(offline_search):
    web_call = AIMessage("", tool_calls=[{"name": "web_search", "args": {"query": "wind"}, "id": "w1"}])
    llm = FakeLLM(messages=iter([AIMessage("1. x"), search_call(1), web_call,
                                 AIMessage("Research complete."), AIMessage("done")]))
    out = build_graph(llm).invoke({"messages": [("user", "q")]})
    names = [m.name for m in out["messages"] if isinstance(m, ToolMessage)]
    assert names == ["search_papers", "web_search"]

def test_graph_caps_tool_rounds(offline_search):
    llm = FakeLLM(messages=iter([AIMessage("1. x"), *[search_call(i) for i in range(MAX_TOOL_ROUNDS)],
                                 AIMessage("final")]))
    out = build_graph(llm).invoke({"messages": [("user", "q")]})
    assert sum(isinstance(m, ToolMessage) for m in out["messages"]) == MAX_TOOL_ROUNDS
    assert out["messages"][-1].content == "final"

def test_graph_remembers_thread_and_isolates_others():
    turn = lambda a: [AIMessage("1. x"), AIMessage("Research complete."), AIMessage(a)]
    llm = FakeLLM(messages=iter(turn("a1") + turn("a2") + turn("b1")))
    graph = build_graph(llm, InMemorySaver())
    graph.invoke({"messages": [("user", "first")]}, cfg("a"))
    graph.invoke({"messages": [("user", "second")]}, cfg("a"))
    graph.invoke({"messages": [("user", "other")]}, cfg("b"))
    a = [m.content for m in graph.get_state(cfg("a")).values["messages"]]
    b = [m.content for m in graph.get_state(cfg("b")).values["messages"]]
    assert "first" in a and "second" in a
    assert "first" not in b
