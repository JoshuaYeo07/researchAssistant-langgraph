from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from agent.nodes import make_planner, make_researcher, make_responder, route_after_research
from agent.state import ResearchState
from agent.tools import TOOLS


def build_graph(llm: BaseChatModel, checkpointer: BaseCheckpointSaver | None = None):
    g = StateGraph(ResearchState)
    g.add_node("planner", make_planner(llm))
    g.add_node("researcher", make_researcher(llm))
    g.add_node("tools", ToolNode(TOOLS))
    g.add_node("responder", make_responder(llm))
    g.add_edge(START, "planner")
    g.add_edge("planner", "researcher")
    g.add_conditional_edges("researcher", route_after_research)
    g.add_edge("tools", "researcher")
    g.add_edge("responder", END)
    return g.compile(checkpointer=checkpointer)
