import re
from typing import Callable, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from agent.state import ResearchState
from agent.tools import TOOLS

MAX_TOOL_ROUNDS = 5

PLANNER_PROMPT = "Break the user's latest question into 1-4 short research steps. Reply with a numbered list only."
RESEARCHER_PROMPT = "You are a researcher. Use search_papers (arXiv research papers) and web_search (the web) to gather evidence for this plan:\n{plan}\nSearch for the user's latest question even if it is a follow-up; earlier results rarely cover it. Only when the results in this conversation answer it, reply 'Research complete.' without calling a tool."
RESPONDER_PROMPT = "Answer the user's latest question using only the search results in this conversation. After each fact, cite the [source: <url>] tag of the result it came from. If the results do not cover the question, say you could not find it."


def parse_plan(text: str) -> list[str]:
    lines = (re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", line).strip() for line in text.splitlines())
    return [line for line in lines if line]


def tool_rounds(messages: list[BaseMessage]) -> int:
    last_human = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    return sum(isinstance(m, AIMessage) and bool(m.tool_calls) for m in messages[last_human + 1:])


def route_after_research(state: ResearchState) -> Literal["tools", "responder"]:
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "responder"


def make_planner(llm) -> Callable[[ResearchState], dict]:
    def planner(state: ResearchState) -> dict:
        reply = llm.bind_tools(TOOLS, tool_choice="none").invoke(
            [SystemMessage(PLANNER_PROMPT), *state["messages"]])
        return {"plan": parse_plan(reply.text)}  # .text: Gemini returns content as a list of blocks
    return planner


def make_researcher(llm) -> Callable[[ResearchState], dict]:
    def researcher(state: ResearchState) -> dict:
        # The only cap enforcement: skipping the model keeps every tool call paired with a result.
        if tool_rounds(state["messages"]) >= MAX_TOOL_ROUNDS:
            return {}
        plan = "\n".join(f"- {step}" for step in state["plan"])
        reply = llm.bind_tools(TOOLS).invoke(
            [SystemMessage(RESEARCHER_PROMPT.format(plan=plan)), *state["messages"]])
        # Drop the closing "Research complete." text: Gemini rejects a request whose last turn is the model's.
        return {"messages": [reply]} if reply.tool_calls else {}
    return researcher


def make_responder(llm) -> Callable[[ResearchState], dict]:
    def responder(state: ResearchState) -> dict:
        reply = llm.bind_tools(TOOLS, tool_choice="none").invoke(
            [SystemMessage(RESPONDER_PROMPT), *state["messages"]])
        return {"messages": [reply]}
    return responder
