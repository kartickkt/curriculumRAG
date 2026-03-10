from rag.retriever import CurriculumRetriever

retriever = CurriculumRetriever()

query = "Explain self attention"
# query = "Explain about India"

concept = retriever.retrieve(query)

if concept is None:
    print("No relevant concept found")
else:
    print(concept["high_level_concept"])
    print(concept["sub_concepts"])