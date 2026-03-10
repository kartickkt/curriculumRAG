from langgraph.graph import StateGraph, END

from agent.state import AgentState

from agent.nodes import (
    retrieve_concept,
    teach,
    generate_question,
    evaluate
)


def build_graph():

    builder = StateGraph(AgentState)

    # Add nodes
    builder.add_node("retrieve", retrieve_concept)
    builder.add_node("teach", teach)
    builder.add_node("question", generate_question)
    builder.add_node("evaluate", evaluate)

    # Entry point
    builder.set_entry_point("retrieve")

    # Graph flow
    builder.add_edge("retrieve", "teach")
    builder.add_edge("teach", "question")
    builder.add_edge("question", "evaluate")

    # Conditional logic after evaluation
    def check_mastery(state):

        if state["mastery"]:
            return END

        # stop after 3 attempts
        if state["attempts"] >= 3:
            return END

        # otherwise reteach
        return "teach"

    builder.add_conditional_edges(
        "evaluate",
        check_mastery
    )

    graph = builder.compile()

    return graph