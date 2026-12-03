"""The planner, researcher and responder nodes. Each make_* factory takes the chat model and returns a node."""
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.tools import TOOLS

MAX_TOOL_ROUNDS = 5  # most search rounds per question, so a confused model cannot loop forever

PLANNER_PROMPT = "Break the user's latest question into 1-4 short research steps. Reply with a numbered list only."
RESEARCHER_PROMPT = "You are a researcher. Use search_papers (arXiv research papers) and web_search (the web) to gather evidence for this plan:\n{plan}\nSearch for the user's latest question even if it is a follow-up; earlier results rarely cover it. Only when the results in this conversation answer it, reply 'Research complete.' without calling a tool."
RESPONDER_PROMPT = "Answer the user's latest question. If it is about this conversation itself (e.g. what was asked earlier), answer from the conversation. Otherwise use only the search results in this conversation, and after each fact cite the [source: <url>] tag of the result it came from. If the results do not cover the question, say you could not find it."


def parse_plan(text):
    """Turn the planner's numbered or bulleted list into a list of step strings."""
    lines = (re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", line).strip() for line in text.splitlines())
    return [line for line in lines if line]


def tool_rounds(messages):
    """Tool-calling turns since the user's latest message."""
    last_human = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    return sum(isinstance(m, AIMessage) and bool(m.tool_calls) for m in messages[last_human + 1:])


def make_planner(llm):
    def planner(state):
        """Split the latest question into research steps. tool_choice="none" makes it plan without searching."""
        reply = llm.bind_tools(TOOLS, tool_choice="none").invoke([SystemMessage(PLANNER_PROMPT), *state["messages"]])
        return {"plan": parse_plan(reply.text)}  # .text: Gemini returns content as a list of blocks
    return planner


def make_researcher(llm):
    def researcher(state):
        """Let the model pick the next search for the plan, or stop when it has enough."""
        rounds = tool_rounds(state["messages"])
        # Cap: skip the model so the graph moves on to the responder with every tool call answered.
        if rounds >= MAX_TOOL_ROUNDS:
            return {}
        plan = "\n".join(f"- {step}" for step in state["plan"])
        # Force one search per question: in long threads Gemini copies earlier "could not find" answers and stops searching.
        llm_with_tools = llm.bind_tools(TOOLS, tool_choice="any" if rounds == 0 else None)
        reply = llm_with_tools.invoke([SystemMessage(RESEARCHER_PROMPT.format(plan=plan)), *state["messages"]])
        # Drop the closing "Research complete." text: Gemini rejects a request whose last turn is the model's.
        return {"messages": [reply]} if reply.tool_calls else {}
    return researcher


def make_responder(llm):
    def responder(state):
        """Write the final answer from the search results, citing a [source: <url>] after each fact."""
        reply = llm.bind_tools(TOOLS, tool_choice="none").invoke([SystemMessage(RESPONDER_PROMPT), *state["messages"]])
        return {"messages": [reply]}
    return responder
