import os
import json
from dotenv import load_dotenv
from pathlib import Path
from openai import OpenAI

# -----------------------------
# Setup
# -----------------------------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

OUTPUT_FILE = Path("outputs/05_extract_workflows_output.json")

# -----------------------------
# Updated Problem Statements (from expanded concept coverage)
# -----------------------------
PROBLEM_STATEMENTS = [
    # Embeddings & Representations
    "How are embeddings generated, represented, and used in NLP models?",
    "What is the role of tokenization, positional encodings, and contextual embeddings in Transformers?",
    "How do embedding spaces capture semantic meaning and relationships?",

    # Inference & Deployment
    "How does the full LLM inference pipeline work, from input text to generated output?",
    "What steps are involved in deploying a trained LLM to production?",
    "How is model efficiency and latency handled during inference?",

    # Transfer Learning & Fine-Tuning
    "What is transfer learning and how is it applied to LLMs?",
    "How does fine-tuning differ from pretraining in large language models?",
    "What are typical approaches for domain adaptation and task-specific fine-tuning?",

    # Scaling & Large Model Strategies
    "What strategies are used to scale very large language models effectively?",
    "How do parallelism, model sharding, and memory optimizations work?",
    "What advanced tricks (like gradient checkpointing or mixed precision) are used to train large models?",

    # Optimization & Training
    "What optimization algorithms, hyperparameters, and regularization methods are used for training LLMs?",
    "How is learning rate scheduling, warmup, and gradient clipping applied?",
    "How are training costs, data requirements, and compute considerations managed?",

    # Evaluation & Metrics
    "How are evaluation metrics used to measure model quality?",
    "What datasets, benchmarks, and metrics are commonly used for LLM evaluation?",
    "How is model performance assessed for downstream tasks like translation, QA, and summarization?",

    # Advanced NLP Tasks & Applications
    "What are the main NLP tasks (translation, summarization, question answering, sentiment analysis, etc.)?",
    "How do attention mechanisms and transformer architectures apply to these tasks?",
    "What are real-world applications of attention mechanisms and large language models?",

    # Challenges, Limitations & Research Trends
    "What are the main challenges and limitations in training and deploying LLMs?",
    "How do computational complexity, long-range dependencies, and limited data affect model performance?",
    "What are current research trends and innovations in transformer architectures and attention mechanisms?"
]

# -----------------------------
# Prompt template
# -----------------------------
PROMPT_TEMPLATE = """
You are an expert educator designing a teaching workflow.
The user gives you a problem/question: "{problem}".
Break it into a structured workflow with ordered steps.
Each step should contain one clear concept.

Return JSON ONLY in this format:
{{
  "workflow_id": "<short_id>",
  "steps": [
    {{ "order": 1, "concept": "..." }},
    {{ "order": 2, "concept": "..." }}
  ]
}}
"""

# -----------------------------
# Call OpenAI API
# -----------------------------
def extract_workflow(problem: str):
    prompt = PROMPT_TEMPLATE.format(problem=problem)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a structured reasoning assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )

    text = response.choices[0].message.content

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"workflow_id": problem[:30].replace(" ", "_"), "steps": [{"order": 1, "concept": text}]}

# -----------------------------
# Main
# -----------------------------
def main():
    workflows = []

    for problem in PROBLEM_STATEMENTS:
        print(f"[INFO] Extracting workflow for: {problem}")
        workflow = extract_workflow(problem)
        workflows.append(workflow)

    # Save results
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(workflows, f, indent=2, ensure_ascii=False)

    print(f"[INFO] Saved {len(workflows)} workflows to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
