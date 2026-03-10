from pydantic import BaseModel


class LearnRequest(BaseModel):
    question: str


class LearnResponse(BaseModel):
    concept: str
    explanation: str
    test_question: str
    similarity: float | None = None


class AnswerRequest(BaseModel):
    concept: str
    question: str
    student_answer: str


class AnswerResponse(BaseModel):
    evaluation: str
    mastery: bool