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

        concept_name = self.store.search(query_vec, k=1)[0]

        # return full concept object
        for c in self.curriculum["concepts"]:
            if c["high_level_concept"] == concept_name:
                return c

        return None