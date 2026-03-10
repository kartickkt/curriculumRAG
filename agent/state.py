from typing import TypedDict, Optional


class AgentState(TypedDict):

    user_question: str

    concept: Optional[dict]

    explanation: Optional[str]

    test_question: Optional[str]

    student_answer: Optional[str]

    evaluation: Optional[str]

    mastery: Optional[bool]

    attempts: int