# src/02_initial_concept_extract.py

import os
import json
from openai import OpenAI
from dotenv import load_dotenv  # NEW

# Load .env file
load_dotenv()

# Initialize client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

INPUT_FILE = "outputs/01_chunks.json"
OUTPUT_FILE = "outputs/02_initial_concept_extract_output.json"


def load_chunks(input_file):
    with open(input_file, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_raw_concepts(chunks, n_min=200, n_max=400):
    combined_text = "\n".join(chunk["text"] for chunk in chunks)

    prompt = f"""
You are an assistant that extracts candidate teaching concepts from study material.

Task:
- Read the following text.
- Extract between {n_min} and {n_max} unique raw concepts (n-grams, phrases, terms).
- Do NOT group them. Just output a flat list.
- Keep them short and specific (2–5 words ideally).
- Focus on technical terms, definitions, and key ideas.
- Remove duplicates, trivial stopwords, and overly generic terms.

Text:
\"\"\"
{combined_text}
\"\"\"

Return the concepts as a JSON array of strings.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )

    try:
        concepts = json.loads(response.choices[0].message.content)
    except Exception:
        concepts = [
            line.strip("-• \n")
            for line in response.choices[0].message.content.splitlines()
            if line.strip()
        ]

    return concepts


def save_output(concepts, output_file):
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(concepts, f, indent=2, ensure_ascii=False)


def main():
    print("🔹 Loading chunks...")
    chunks = load_chunks(INPUT_FILE)

    print("🔹 Extracting raw concepts...")
    concepts = extract_raw_concepts(chunks)

    print(f"🔹 Extracted {len(concepts)} concepts.")
    save_output(concepts, OUTPUT_FILE)

    print(f"✅ Saved raw concepts to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
