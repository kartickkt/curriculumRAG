from agent.graph import build_graph

graph = build_graph()

state = {
    "user_question": "Explain self attention",
    "student_answer": "Words attend to other words to understand context"
}

result = graph.invoke(state)

print(result)