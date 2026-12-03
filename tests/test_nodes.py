from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from agent.nodes import parse_plan, tool_rounds, make_planner, make_researcher
from tests.fakes import FakeLLM

def call(i):
    return AIMessage("", tool_calls=[{"name": "search_papers", "args": {"query": "x"}, "id": f"c{i}"}])

def test_researcher_drops_final_text_reply():
    llm = FakeLLM(messages=iter([AIMessage("Research complete.")]))
    assert make_researcher(llm)({"messages": [HumanMessage("q")], "plan": ["x"]}) == {}

def test_planner_reads_text_from_content_blocks():
    llm = FakeLLM(messages=iter([AIMessage(content=[{"type": "text", "text": "1. Find X"}])]))
    assert make_planner(llm)({"messages": [HumanMessage("q")]}) == {"plan": ["Find X"]}

def test_parse_plan_strips_list_markers():
    assert parse_plan("1. Find X\n2) Find Y\n- Z\n\n") == ["Find X", "Find Y", "Z"]

def test_tool_rounds_counts_only_current_question():
    msgs = [HumanMessage("q1"), call(1), ToolMessage("r", tool_call_id="c1"), AIMessage("a1"),
            HumanMessage("q2"), call(2), ToolMessage("r", tool_call_id="c2")]
    assert tool_rounds(msgs) == 1
