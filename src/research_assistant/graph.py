from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from research_assistant.nodes import ResearchNodes
from research_assistant.state import ResearchState


def create_graph(nodes: ResearchNodes) -> CompiledStateGraph:
    builder = StateGraph(ResearchState)

    builder.add_node("resolve_follow_up", nodes.resolve_follow_up)
    builder.add_node("retrieve", nodes.retrieve)
    builder.add_node("generate", nodes.generate)

    builder.add_conditional_edges(
        START,
        lambda state: "resolve_follow_up" if state.get("history") else "retrieve",
        ["resolve_follow_up", "retrieve"],
    )
    builder.add_edge("resolve_follow_up", "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    return builder.compile()
