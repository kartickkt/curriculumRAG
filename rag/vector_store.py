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

        dim = vectors.shape[1]

        self.index = faiss.IndexFlatL2(dim)
        self.index.add(vectors)

    def search(self, query_vector, k=1):

        distances, indices = self.index.search(query_vector, k)

        return [self.concepts[i] for i in indices[0]]