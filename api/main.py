from fastapi import FastAPI
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from agent.nodes import (
    retrieve_concept,
    teach,
    generate_question,
    evaluate
)

from api.schemas import (
    LearnRequest,
    LearnResponse,
    AnswerRequest,
    AnswerResponse
)


app = FastAPI(
    title="Curriculum RAG Teaching Agent",
    description="A Retrieval-Augmented tutoring system using FAISS, LangGraph, and OpenAI",
    version="1.0"
)


# -----------------------------
# LEARN ENDPOINT
# -----------------------------

@app.post("/learn", response_model=LearnResponse)
def learn(req: LearnRequest):

    state = {
        "user_question": req.question
    }

    logger.info(f"User question: {req.question}")

    # Step 1: Retrieve concept
    state.update(retrieve_concept(state))

    logger.info(f"Retrieved concept: {state['concept']['high_level_concept']}")

    # Step 2: Teach concept
    state.update(teach(state))

    # Step 3: Generate question
    state.update(generate_question(state))

    return {
        "concept": state["concept"]["high_level_concept"],
        "explanation": state["explanation"],
        "test_question": state["test_question"],
        "similarity": state["concept"].get("similarity_score")
    }


# -----------------------------
# ANSWER ENDPOINT
# -----------------------------

@app.post("/answer", response_model=AnswerResponse)
def answer(req: AnswerRequest):

    state = {
        "concept": {"high_level_concept": req.concept},
        "test_question": req.question,
        "student_answer": req.student_answer,
        "attempts": 0
    }

    result = evaluate(state)

    logger.info(f"Evaluating student answer for concept: {req.concept}")
    logger.info(f"Student answer: {req.student_answer}")
    logger.info(f"Evaluation result: {result['evaluation']}")

    return {
        "evaluation": result["evaluation"],
        "mastery": result["mastery"]
    }