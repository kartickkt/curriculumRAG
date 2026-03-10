import json
import faiss
import numpy as np
from pathlib import Path


EMBEDDINGS_PATH = Path("embeddings/concept_embeddings.json")


class ConceptVectorStore:

    def __init__(self):
        self.index = None
        self.concepts = []

    def build(self):

        with open(EMBEDDINGS_PATH, "r") as f:
            data = json.load(f)

        vectors = np.array([item["embedding"] for item in data]).astype("float32")

        self.concepts = [item["path"] for item in data]

        # Normalize vectors for cosine similarity
        faiss.normalize_L2(vectors)

        dim = vectors.shape[1]

        # Inner product index (used for cosine similarity)
        self.index = faiss.IndexFlatIP(dim)

        self.index.add(vectors)

    def search(self, query_vector, k=1):

        # Normalize query vector for cosine similarity
        faiss.normalize_L2(query_vector)

        scores, indices = self.index.search(query_vector, k)

        return scores, [self.concepts[i] for i in indices[0]]