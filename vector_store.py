from chunking import embedding_model
import chromadb
client = chromadb.PersistentClient(path="./chroma_db")
#This creates a local database folder
cosine_collection = client.get_or_create_collection(
    name = "pdf_documents",
    metadata={"hnsw:space": "cosine"}
    )

def store_chunks(chunk_texts, vectors, source):
    ids = []
    for i in range(len(chunk_texts)):
        unique_id = f"chunk_{i}"
        ids.append(unique_id)

    metadatas = [{'source': "/home/akrist-raj-mahato/Desktop/Ai_pdf_agent2/APP_FILES/EJ1172284.pdf",
                "chunk_index": i}
                for i in range(len(chunk_texts))
    ]

    cosine_collection.upsert(
        ids= ids,
        documents = chunk_texts,
        embeddings = vectors,
        metadatas = metadatas
    )

def search(question, k=3):
    question_vector = embedding_model.embed_query(question)
    results = cosine_collection.query(
        query_embeddings = [question_vector],
        n_results = k
    )
    return results