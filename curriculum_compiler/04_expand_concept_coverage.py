# src/04_expand_concept_coverage.py

import os
import json
import re
from openai import OpenAI
from dotenv import load_dotenv

# -----------------------------
# Setup
# -----------------------------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# File paths
INPUT_FILE = "outputs/03_group_concepts_output.json"
OUTPUT_FILE = "outputs/04_expand_concept_coverage_output.json"

# -----------------------------
# Problem statements to guide concept expansion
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
# Helper functions
# -----------------------------
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def parse_json_safe(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\[.*\]', text, re.DOTALL)
        if match:
            return json.loads(match.group())
        print("⚠️ Warning: Failed to parse JSON, returning empty list.")
        return []

def llm_call(system_message, user_message, max_tokens=4000, temperature=0.3):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message}
        ],
        temperature=temperature,
        max_tokens=max_tokens
    )
    return response.choices[0].message.content.strip()

# -----------------------------
# Concept Expansion
# -----------------------------
def expand_concept_coverage(existing_concepts, problem_statements):
    system_message = (
        "You are an expert AI educator designing a comprehensive course on "
        "Neural Networks and Transformers."
    )

    user_prompt = f"""
We have an existing set of high-level concepts and sub-concepts:

{json.dumps(existing_concepts, indent=2)}

We also have the following problem statements:

{json.dumps(problem_statements, indent=2)}

Your task:
1. Identify any **missing high-level concepts** needed to answer these problem statements.
2. Identify any **missing sub-concepts** under existing high-level concepts.
3. Do NOT remove or rename existing concepts.
4. Keep the JSON structure identical:
   - High-level concept object: {{"order": n, "priority": n, "high_level_concept": "...", "prerequisites": [...], "sub_concepts": [...], "domain": "..."}}
   - Sub-concepts: {{"order": n, "concept": "..."}}
5. Assign proper "order" for logical teaching sequence.
6. Return only valid JSON with new concepts/sub-concepts appended.
7. Avoid duplicate sub-concepts (e.g., "Positional Encodings" should appear only once).

Ensure that **all problem statements are covered by some concept or sub-concept**.
"""

    llm_output = llm_call(system_message, user_prompt)
    new_concepts = parse_json_safe(llm_output)

    # Merge with existing concepts
    merged_concepts = existing_concepts.copy()
    max_order = max(c.get("order", 0) for c in existing_concepts)

    for new_concept in new_concepts:
        # Normalize high-level concept name for comparison
        hlc_name = new_concept.get("high_level_concept", "").strip().lower()
        existing_hlc = next((c for c in merged_concepts if c["high_level_concept"].strip().lower() == hlc_name), None)

        if existing_hlc:
            # Merge sub-concepts without duplicates
            existing_subs = {sc["concept"].strip().lower() for sc in existing_hlc.get("sub_concepts", [])}
            for sc in new_concept.get("sub_concepts", []):
                sc_name = sc["concept"].strip()
                if sc_name.lower() not in existing_subs:
                    sc["order"] = len(existing_hlc["sub_concepts"]) + 1
                    existing_hlc["sub_concepts"].append(sc)
        else:
            # Add entirely new high-level concept
            max_order += 1
            new_concept["order"] = max_order
            if "domain" not in new_concept:
                new_concept["domain"] = "Neural Networks and Transformers"
            # Assign order to sub-concepts
            for idx, sc in enumerate(new_concept.get("sub_concepts", []), start=1):
                sc["order"] = idx
            merged_concepts.append(new_concept)

    return merged_concepts

# -----------------------------
# Main
# -----------------------------
def main():
    print("🔹 Loading grouped concepts from Step 3...")
    grouped_concepts = load_json(INPUT_FILE)
    print(f"🔹 Loaded {len(grouped_concepts)} high-level concepts.")

    print("🔹 Expanding concept coverage using problem statements...")
    expanded_concepts = expand_concept_coverage(grouped_concepts, PROBLEM_STATEMENTS)

    print(f"🔹 Total concepts after expansion: {len(expanded_concepts)}")
    save_json(expanded_concepts, OUTPUT_FILE)
    print(f"✅ Saved expanded concepts to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
