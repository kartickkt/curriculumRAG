from openai import OpenAI
from dotenv import load_dotenv

from rag.retriever import CurriculumRetriever

from agent.prompts import (
    TEACH_PROMPT,
    QUESTION_PROMPT,
    EVAL_PROMPT,
    DEFAULT_WORKFLOW
)

load_dotenv()

client = OpenAI()

retriever = CurriculumRetriever()

def retrieve_concept(state):

    query = state["user_question"]

    concept = retriever.retrieve(query)

    return {
        "concept": concept,
        "attempts": 0
    }

def teach(state):

    concept = state["concept"]

    # format sub concepts
    sub_concepts = "\n".join(
        [f"{s['order']}. {s['concept']}" for s in concept["sub_concepts"]]
    )

    workflows = concept.get("workflows")

    if workflows:

        steps = workflows[0]["steps"]

        workflow_text = "\n".join(
            [f"{s['order']}. {s['concept']}" for s in steps]
        )

    else:

        workflow_text = DEFAULT_WORKFLOW

    prompt = TEACH_PROMPT.format(
        concept=concept["high_level_concept"],
        sub_concepts=sub_concepts,
        workflow=workflow_text,
        question=state["user_question"]
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    explanation = response.choices[0].message.content

    return {
        "explanation": explanation
    }

def generate_question(state):

    prompt = QUESTION_PROMPT.format(
        concept=state["concept"]["high_level_concept"],
        explanation=state["explanation"]
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    question = response.choices[0].message.content

    return {
        "test_question": question
    }

def evaluate(state):

    prompt = EVAL_PROMPT.format(
        concept=state["concept"]["high_level_concept"],
        question=state["test_question"],
        answer=state["student_answer"]
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    result = response.choices[0].message.content

    mastery = "PASS" in result.upper()

    attempts = state["attempts"] + 1

    return {
        "evaluation": result,
        "mastery": mastery,
        "attempts": attempts
    }

