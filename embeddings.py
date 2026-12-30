from chunking import embedding_model
def create_embeddings(pdf_chunk):
    chunk_texts = [chunk.page_content for chunk in pdf_chunk]
    vectors = embedding_model.embed_documents(chunk_texts)

    return chunk_texts, vectors

