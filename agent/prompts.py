TEACH_PROMPT = """
You are an expert teacher.

Teach the following concept clearly.

Concept:
{concept}

Sub concepts:
{sub_concepts}

Follow this teaching plan:

{workflow}

User question:
{question}

Explain clearly using simple language.
"""


QUESTION_PROMPT = """
You are creating a short conceptual test question.

Concept:
{concept}

Explanation given to student:
{explanation}

Create ONE short question that checks understanding.
The student should be able to answer in 1-2 sentences.
"""

EVAL_PROMPT = """
You are grading a student's answer.

Concept:
{concept}

Question:
{question}

Student answer:
{answer}

If the answer shows reasonable conceptual understanding, return PASS.

Return:

PASS - short reason

or

FAIL - short reason
"""


DEFAULT_WORKFLOW = """
1. Define the concept clearly.
2. Explain why the concept is important.
3. Break down the key components.
4. Provide a simple example.
5. Explain how it is used in real systems.
6. Summarize the key takeaway.
"""