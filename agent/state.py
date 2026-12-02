from langgraph.graph import MessagesState


class ResearchState(MessagesState):
    plan: list[str]
