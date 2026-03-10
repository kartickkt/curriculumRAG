import json
import os
from openai import OpenAI
from dotenv import load_dotenv
import numpy as np
from pathlib import Path

# -----------------------------
# Setup
# -----------------------------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

CONCEPT_FILE = Path("outputs/04_expand_concept_coverage_output.json")
WORKFLOW_FILE = Path("outputs/05_extract_workflows_output.json")
EMBEDDINGS_CONCEPTS_FILE = Path("outputs/06_concept_embeddings.json")
EMBEDDINGS_WORKFLOWS_FILE = Path("outputs/06_workflow_embeddings.json")
OUTPUT_FILE = Path("outputs/curriculum.json")

EMBEDDING_MODEL = "text-embedding-3-large"

# Thresholds
PRIMARY_THRESHOLD = 0.65
SECONDARY_THRESHOLD = 0.5

# -----------------------------
# Helpers
# -----------------------------
def get_embedding(text: str, model=EMBEDDING_MODEL):
    response = client.embeddings.create(model=model, input=text)
    return response.data[0].embedding

def cosine_similarity(vec1, vec2):
    v1, v2 = np.array(vec1), np.array(vec2)
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

# -----------------------------
# Load inputs
# -----------------------------
with open(CONCEPT_FILE, "r", encoding="utf-8") as f:
    high_level_concepts = json.load(f)

with open(WORKFLOW_FILE, "r", encoding="utf-8") as f:
    workflow_data = json.load(f)

# Flatten all workflows from concept_groups
workflows = []
for cg in workflow_data.get("concept_groups", []):
    for wf in cg.get("workflows", []):
        workflows.append(wf)

# -----------------------------
# Prepare concept entries
# -----------------------------
concept_entries = []
for hlc in high_level_concepts:
    concept_entries.append({
        "path": hlc["high_level_concept"],
        "ref": hlc
    })
    for sub in hlc.get("sub_concepts", []):
        concept_entries.append({
            "path": f"{hlc['high_level_concept']} → {sub['concept']}",
            "ref": sub
        })

# -----------------------------
# Compute concept embeddings (cache if exists)
# -----------------------------
concept_embeddings_to_save = []
if not EMBEDDINGS_CONCEPTS_FILE.exists():
    for entry in concept_entries:
        entry["embedding"] = get_embedding(entry["path"])
        concept_embeddings_to_save.append({
            "path": entry["path"],
            "embedding": entry["embedding"],
            "model": EMBEDDING_MODEL
        })

    EMBEDDINGS_CONCEPTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(EMBEDDINGS_CONCEPTS_FILE, "w", encoding="utf-8") as f:
        json.dump(concept_embeddings_to_save, f, indent=2, ensure_ascii=False)
else:
    with open(EMBEDDINGS_CONCEPTS_FILE, "r", encoding="utf-8") as f:
        concept_embeddings_to_save = json.load(f)
    for entry, saved in zip(concept_entries, concept_embeddings_to_save):
        entry["embedding"] = saved["embedding"]

# -----------------------------
# Compute workflow embeddings (cache if exists)
# -----------------------------
workflow_embeddings = {}
workflow_embeddings_to_save = {}

if not EMBEDDINGS_WORKFLOWS_FILE.exists():
    for wf in workflows:
        wf_text = wf["workflow_id"] + " " + " ".join([s["concept"] for s in wf.get("steps", [])])
        wf_emb = get_embedding(wf_text)
        workflow_embeddings[wf["workflow_id"]] = wf_emb
        workflow_embeddings_to_save[wf["workflow_id"]] = {
            "embedding": wf_emb,
            "model": EMBEDDING_MODEL
        }

    with open(EMBEDDINGS_WORKFLOWS_FILE, "w", encoding="utf-8") as f:
        json.dump(workflow_embeddings_to_save, f, indent=2, ensure_ascii=False)
else:
    with open(EMBEDDINGS_WORKFLOWS_FILE, "r", encoding="utf-8") as f:
        workflow_embeddings_to_save = json.load(f)
    for wf_id, data in workflow_embeddings_to_save.items():
        workflow_embeddings[wf_id] = data["embedding"]

# -----------------------------
# Attach workflows
# -----------------------------
unassigned = []
for wf in workflows:
    wf_id = wf["workflow_id"]
    wf_embedding = workflow_embeddings[wf_id]

    sims = [(cosine_similarity(wf_embedding, c["embedding"]), c) for c in concept_entries]
    sims.sort(key=lambda x: x[0], reverse=True)
    best_sim, best_entry = sims[0]

    target = best_entry["ref"]
    wf_copy = dict(wf)
    wf_copy["similarity_score"] = round(best_sim, 4)

    if best_sim >= PRIMARY_THRESHOLD:
        target.setdefault("workflows", []).append(wf_copy)
    elif best_sim >= SECONDARY_THRESHOLD:
        target.setdefault("secondary_workflows", []).append(wf_copy)
    else:
        unassigned.append({
            "workflow_id": wf_id,
            "steps": wf.get("steps", []),
            "suggested": best_entry["path"],
            "score": round(best_sim, 4),
            "reason": f"Low similarity ({round(best_sim, 4)})"
        })

# -----------------------------
# Save final output
# -----------------------------
output = {
    "concepts": high_level_concepts,
    "unassigned_workflows": unassigned
}

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print(f"[INFO] Workflows attached. {len(unassigned)} left unassigned for manual review.")
