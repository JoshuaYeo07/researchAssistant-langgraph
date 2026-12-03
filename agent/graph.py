"""Wires the nodes into the graph: planner -> researcher <-> tools -> responder."""
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent.nodes import make_planner, make_researcher, make_responder
from agent.tools import TOOLS


class ResearchState(MessagesState):
    plan: list[str]  # research steps from the planner; messages (from MessagesState) hold the chat and tool results


def build_graph(llm, checkpointer=None):
    """Compile the research graph. Pass a checkpointer to keep each thread's history between calls."""
    g = StateGraph(ResearchState)
    g.add_node("planner", make_planner(llm))
    g.add_node("researcher", make_researcher(llm))
    g.add_node("tools", ToolNode(TOOLS))
    g.add_node("responder", make_responder(llm))
    g.add_edge(START, "planner")
    g.add_edge("planner", "researcher")
    # Tool call in the researcher's last message -> run tools; otherwise -> write the answer.
    g.add_conditional_edges("researcher", tools_condition, {"tools": "tools", END: "responder"})
    g.add_edge("tools", "researcher")
    g.add_edge("responder", END)
    return g.compile(checkpointer=checkpointer)
