from rag.retriever import CurriculumRetriever

retriever = CurriculumRetriever()

query = "Explain self attention"

concept = retriever.retrieve(query)

print(concept["high_level_concept"])
print(concept["sub_concepts"])