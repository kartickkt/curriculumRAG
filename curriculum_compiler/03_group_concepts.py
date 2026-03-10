import os
import json
import re
from openai import OpenAI
from dotenv import load_dotenv

# Load API key
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# File paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_FILE = os.path.join(BASE_DIR, "outputs", "02_initial_concept_extract_output.json")
OUTPUT_FILE = os.path.join(BASE_DIR, "outputs", "03_group_concepts_output.json")

# You can define your domain here
DOMAIN_NAME = "Neural Networks and Transformers"


def load_raw_concepts(path):
    """Load raw n-gram concepts from Step 2 output."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_output(data, path):
    """Save grouped concepts as pretty JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def parse_json_safe(text):
    """Extract JSON array from LLM response, even with extra text."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\[.*\]', text, re.DOTALL)
        if match:
            return json.loads(match.group())
        print("⚠️ Warning: Failed to extract JSON, returning raw text.")
        return text


def llm_call(prompt, max_tokens=3000):
    """Wrapper for OpenAI chat completions."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()


def group_concepts(raw_concepts, max_subconcepts=6):
    """
    Step A & B: Group raw concepts into structured outline with priorities, order, and prerequisites.
    """
    prompt = f"""
You are an expert teacher designing a course.

Here is a list of raw candidate concepts:
{raw_concepts}

Your tasks:
1. Identify 15–20 HIGH-LEVEL concepts needed to teach this subject.
   - Use the raw sub-concepts as context to decide the correct high-level grouping
     (e.g., if raw concepts include "backpropagation" and "gradient descent", 
     group them under "Neural Networks").
2. For each high-level concept:
   - Add a "priority" score (1=optional, 5=core).
   - Add an "order" for teaching sequence.
   - Add a "prerequisites" list of other high-level concepts.
   - Attach at most {max_subconcepts} DISTINCT sub-concepts.
   - Each sub-concept should have "order" (teaching sequence within bucket).
3. Do NOT assign priorities to sub-concepts — only order.
4. Remove duplicates, vague phrases, or generic filler.
5. Ensure that important isolated raw concepts are not lost — 
   instead, fold them into the right high-level bucket.
6. Return only valid JSON in this format:
[
  {{
    "order": <int>,
    "priority": <1-5>,
    "high_level_concept": "...",
    "prerequisites": ["..."],
    "sub_concepts": [
      {{
        "order": <int>,
        "concept": "..."
      }},
      ...
    ]
  }},
  ...
]
"""
    output_text = llm_call(prompt)
    grouped = parse_json_safe(output_text)

    # Attach domain to each high-level concept
    for item in grouped:
        item["domain"] = DOMAIN_NAME
        # Optional: prepend domain to high-level concept name
        item["high_level_concept"] = f"{DOMAIN_NAME}: {item['high_level_concept']}"

    return grouped


def enforce_coverage(grouped_concepts, raw_concepts):
    """
    Step C: Ensure coverage — add missing but essential concepts.
    """
    prompt = f"""
You are a domain expert teacher. Here is a structured course outline:

{json.dumps(grouped_concepts, indent=2)}

And here is the full list of raw candidate concepts:
{raw_concepts}

Check coverage:
- Are there any essential high-level or sub-concepts missing for a complete understanding?
- If yes, add them under the right high-level concept or create a new one.
- Do not remove or rename existing concepts.
- Make sure all important raw concepts are accounted for, directly or indirectly.
- Keep JSON format identical.

Return only valid JSON.
"""
    output_text = llm_call(prompt)
    enriched = parse_json_safe(output_text)

    # Attach domain consistently
    for item in enriched:
        if "domain" not in item:
            item["domain"] = DOMAIN_NAME
        if not item["high_level_concept"].startswith(DOMAIN_NAME):
            item["high_level_concept"] = f"{DOMAIN_NAME}: {item['high_level_concept']}"
    return enriched


def main():
    print("🔹 Loading raw concepts...")
    raw_concepts = load_raw_concepts(INPUT_FILE)
    print(f"🔹 Loaded {len(raw_concepts)} raw concepts.")

    print("🔹 Grouping into high-level teaching concepts...")
    grouped = group_concepts(raw_concepts)

    print("🔹 Enforcing coverage with raw concepts...")
    enriched = enforce_coverage(grouped, raw_concepts)

    print("🔹 Preview of enriched concepts:")
    if isinstance(enriched, list):
        print(json.dumps(enriched[:3], indent=2, ensure_ascii=False))
    else:
        print(enriched)

    print(f"✅ Saving final grouped concepts to {OUTPUT_FILE}")
    save_output(enriched, OUTPUT_FILE)


if __name__ == "__main__":
    main()
