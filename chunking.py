from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
text_splitter = SemanticChunker(embeddings=embedding_model, breakpoint_threshold_type="percentile", breakpoint_threshold_amount=90)  

def pdf_chunks(text):
    pdf_chunk = text_splitter.create_documents([text])
    return pdf_chunk
