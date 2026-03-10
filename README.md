# Curriculum-Aware RAG Teaching Agent

This project implements a curriculum-aware AI teaching agent using Retrieval-Augmented Generation (RAG).

The system converts unstructured learning material into a structured curriculum and uses that curriculum to power an adaptive tutoring agent.

It demonstrates how to build an end-to-end GenAI system including:

- curriculum extraction
- vector retrieval
- LLM-driven teaching
- mastery-based evaluation
- API serving


------------------------------------------------------------

SYSTEM ARCHITECTURE

The project has two main components:

1) Curriculum Compiler  
2) RAG Teaching Agent

Pipeline:

Learning Material (PDF / text)
↓
Curriculum Compiler
↓
curriculum.json (knowledge graph)
↓
Embeddings + FAISS index
↓
Retriever
↓
LangGraph Teaching Agent
↓
FastAPI API

The curriculum defines both:

• what to teach (concepts + prerequisites)  
• how to teach it (teaching workflows)


------------------------------------------------------------

CURRICULUM COMPILER

The curriculum compiler converts unstructured learning material into a structured machine-readable curriculum.

The generated curriculum includes:

• high-level concepts  
• sub-concepts  
• prerequisite relationships  
• teaching order  
• step-by-step teaching workflows  


Compiler Pipeline:

PDF / Text  
→ Text Chunking  
→ Concept Extraction  
→ Concept Grouping (order + prerequisites)  
→ Coverage Expansion  
→ Workflow Generation  
→ Embedding Matching  
→ curriculum.json  


Compiler Files:

curriculum_compiler/

01_extract_chunks.py  
02_initial_concept_extract.py  
03_group_concepts.py  
04_expand_concept_coverage.py  
05_extract_workflows.py  
06_attach_workflows.py  


Compiler Outputs:

curriculum_compiler_outputs/

curriculum.json  
intermediate JSON files


------------------------------------------------------------

RAG TEACHING AGENT

The teaching agent retrieves concepts from the curriculum and generates explanations, questions, and evaluations.

The agent follows a deterministic tutoring loop:

retrieve → explain → quiz → evaluate → remediate


------------------------------------------------------------

RETRIEVAL

Concepts are retrieved using:

• OpenAI embeddings  
• FAISS vector search  
• cosine similarity  

Each concept/subconcept path is embedded to enable semantic retrieval.

Example query:

Explain self attention

Retrieved concept:

Neural Networks and Transformers → Self-Attention


------------------------------------------------------------

AGENT ORCHESTRATION

The tutoring workflow is implemented using LangGraph.

The state machine coordinates:

User question  
↓  
retrieve concept  
↓  
generate explanation  
↓  
generate question  
↓  
evaluate student answer  


------------------------------------------------------------

API LAYER

The agent is exposed via a FastAPI backend.

LEARN ENDPOINT

POST /learn

Input

{
  "question": "Explain self attention"
}

Response

{
  "concept": "Neural Networks and Transformers: Attention Mechanisms",
  "explanation": "...",
  "test_question": "Why does self-attention help models understand context?"
}


ANSWER ENDPOINT

POST /answer

Input

{
  "concept": "Neural Networks and Transformers: Attention Mechanisms",
  "question": "Why does self-attention help models understand context?",
  "student_answer": "It allows words to focus on other relevant words."
}

Response

{
  "evaluation": "PASS - student shows conceptual understanding",
  "mastery": true
}


------------------------------------------------------------

REPO STRUCTURE

curriculumRAG/

curriculum_compiler/  
curriculum_compiler_outputs/  

agent/  
state.py  
nodes.py  
prompts.py  
graph.py  

rag/  
retriever.py  
vector_store.py  
embeddings.py  

api/  
main.py  
schemas.py  

data/  
curriculum.json  

embeddings/  
concept_embeddings.json  

test_agent.py  
requirements.txt  


------------------------------------------------------------

RUNNING THE PROJECT

Install dependencies

pip install -r requirements.txt

Run the API

uvicorn api.main:app --reload

Open interactive API docs

http://127.0.0.1:8000/docs


------------------------------------------------------------

TECHNOLOGIES USED

Python  
OpenAI API  
FAISS  
LangGraph  
FastAPI  


------------------------------------------------------------

FUTURE IMPROVEMENTS

Possible extensions:

• retrieval of teaching workflows using embeddings  
• student knowledge tracking  
• distributed vector search  
• web-based tutoring interface  


------------------------------------------------------------

AUTHOR

Kartick Narayan