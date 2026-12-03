from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from agent.nodes import parse_plan, tool_rounds, route_after_research, MAX_TOOL_ROUNDS, make_planner, make_researcher
from tests.fakes import FakeLLM

def test_researcher_drops_final_text_reply():
    llm = FakeLLM(messages=iter([AIMessage("Research complete.")]))
    assert make_researcher(llm)({"messages": [HumanMessage("q")], "plan": ["x"]}) == {}

def test_planner_reads_text_from_content_blocks():
    llm = FakeLLM(messages=iter([AIMessage(content=[{"type": "text", "text": "1. Find X"}])]))
    assert make_planner(llm)({"messages": [HumanMessage("q")]}) == {"plan": ["Find X"]}

def call(i):
    return AIMessage("", tool_calls=[{"name": "search_papers", "args": {"query": "x"}, "id": f"c{i}"}])

def test_parse_plan_strips_list_markers():
    assert parse_plan("1. Find X\n2) Find Y\n- Z\n\n") == ["Find X", "Find Y", "Z"]

def test_parse_plan_empty_text():
    assert parse_plan("") == []

def test_tool_rounds_counts_only_current_question():
    msgs = [HumanMessage("q1"), call(1), ToolMessage("r", tool_call_id="c1"), AIMessage("a1"),
            HumanMessage("q2"), call(2), ToolMessage("r", tool_call_id="c2")]
    assert tool_rounds(msgs) == 1

def test_route_goes_to_tools_when_model_calls_tool():
    assert route_after_research({"messages": [HumanMessage("q"), call(1)]}) == "tools"

def test_route_goes_to_responder_without_tool_call():
    assert route_after_research({"messages": [HumanMessage("q"), AIMessage("done")]}) == "responder"

def test_route_goes_to_responder_when_cap_reached():
    msgs = [HumanMessage("q")]
    for i in range(MAX_TOOL_ROUNDS):
        msgs += [call(i), ToolMessage("r", tool_call_id=f"c{i}")]
    assert route_after_research({"messages": msgs}) == "responder"

def test_route_runs_tools_for_fifth_call():
    msgs = [HumanMessage("q")]
    for i in range(MAX_TOOL_ROUNDS - 1):
        msgs += [call(i), ToolMessage("r", tool_call_id=f"c{i}")]
    msgs.append(call(MAX_TOOL_ROUNDS))
    assert route_after_research({"messages": msgs}) == "tools"
