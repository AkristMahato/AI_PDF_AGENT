from vector_store import cosine_collection, question_vector
results = cosine_collection.query(
    query_embeddings = [question_vector],
    n_results = 3
)

retrieved_chunks = results["documents"][0]
for i, document in enumerate(retrieved_chunks):
    print(f"\nResult {i+1}: ")
    print(document)