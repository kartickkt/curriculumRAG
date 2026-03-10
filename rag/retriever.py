from .loader import load_curriculum
from .vector_store import ConceptVectorStore
from .embeddings import embed_query


class CurriculumRetriever:

    def __init__(self):

        self.curriculum = load_curriculum()
        self.store = ConceptVectorStore()
        self.store.build()

    def retrieve(self, query):

        query_vec = embed_query(query)

        scores, paths = self.store.search(query_vec, k=1)

        path = paths[0]
        score = scores[0][0]

        print("FAISS returned:", path)
        print("cosine similarity:", score)

        # cosine similarity threshold
        if score < 0.40:
            print("No relevant concept found")
            return None

        # return full concept object
        for c in self.curriculum["concepts"]:
            if c["high_level_concept"] in path:
                return c

        return None