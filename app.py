import gradio as gr

from pdf_loader import extract_pdf_text
from chunking import pdf_chunks
from embeddings import create_embeddings
from vector_store import store_chunks, search
from llm_call import llm_calls


custom_css = """
.gradio-container {
    max-width: 100% !important;
    padding: 0 !important;
    background: #0b0d12 !important;
}

#app-shell {
    min-height: 100vh;
    gap: 0 !important;
}

#sidebar {
    background: #11141c;
    border-right: 1px solid #252a36;
    padding: 28px 22px;
    min-height: 100vh;
}

#main-panel {
    background: #0b0d12;
    padding: 35px 5%;
    min-height: 100vh;
}

#app-title {
    font-size: 25px;
    font-weight: 700;
}

#app-subtitle {
    color: #9299aa;
    font-size: 13px;
}

#upload-box {
    border: 1px dashed #454b60;
    border-radius: 14px;
    background: #171b26;
    padding: 12px;
}

#status-box {
    background: #151a24;
    border: 1px solid #292f3e;
    border-radius: 12px;
    padding: 12px;
}

#chatbot {
    border: 1px solid #252a36 !important;
    border-radius: 16px !important;
    background: #10131b !important;
}

#chat-input textarea {
    background: #171b26 !important;
    border: 1px solid #343a4a !important;
    border-radius: 14px !important;
}

#send-btn {
    border-radius: 12px !important;
    min-width: 90px;
}

#new-chat-btn {
    border: 1px solid #343a4a !important;
    border-radius: 10px !important;
}

footer {
    display: none !important;
}
"""


# PDF processing function
def process_pdf(file_path):

    if file_path is None:
        return "Please upload a PDF first.", False

    try:
        # Step 1: Extract text
        text = extract_pdf_text(file_path)

        # Step 2: Create semantic chunks
        chunks = pdf_chunks(text)

        # Step 3: Create Embeddings
        chunk_texts, vectors = create_embeddings(chunks)

        # Step 3: Store chunks in ChromaDB
        store_chunks(
            chunk_texts,
            vectors,
            file_path
        )
        

        return (
            f"PDF processed successfully!\n"
            f"Total chunks: {len(chunks)}",
            True
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Error processing PDF: {e}", False


# Question handling function
def ask_question(question, history, pdf_ready):

    # Handling the greetings before going into pdf retrievel
    greetings = ["hi", "hello", "hey", "good morning",
                 "good afternoon", "good evening", "how are you"]

    if question.strip().lower() in greetings:
        response = llm_calls(question, "")
        history = history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": response}
        ]
        return history, history, ""

    if not pdf_ready:
        history = history + [
            {"role": "assistant", "content": "Please upload and process a PDF first."}
        ]
        return history, history, ""

    if not question.strip():
        return history, history, ""

    # Step 1: Store the user's question
    history = history + [
        {"role": "user", "content": question}
    ]

    # Step 2: Pass question to embedding/retrieval tool
    results = search(
        question,
        k=3
    )

    retrieved_chunks = results["documents"][0]

    if not retrieved_chunks:
        return "I couldn't find relevant information in your PDF.", history
    
    #Step 3: Combine the retrieved chunks into context
    context = "\n\n".join(retrieved_chunks)

    #step 4: Send Question + context to LLM
    response = llm_calls(question, context)

    history = history + [
        {"role": "assistant", "content": response}
    ]

    return history, history, ""


# Gradio interface

# Gradio interface
with gr.Blocks(title="AI PDF Agent") as app:

    # Store questions for this session
    question_history = gr.State([])

    pdf_ready = gr.State(False)

    with gr.Row(elem_id="app-shell"):

        # Sidebar
        with gr.Column(
            scale=1,
            min_width=260,
            elem_id="sidebar"
        ):

            gr.Markdown(
                "# ✦ AI PDF Agent",
                elem_id="app-title"
            )

            gr.Markdown(
                "Your intelligent document assistant.",
                elem_id="app-subtitle"
            )

            gr.Markdown("### 📄 Your document")

            pdf_file = gr.File(
                label="Upload PDF",
                file_types=[".pdf"],
                type="filepath",
                elem_id="upload-box"
            )

            upload_btn = gr.Button(
                "Process PDF",
                variant="primary",
                size="lg",
            )

            upload_status = gr.Markdown(
                "No document uploaded yet.",
                elem_id="status-box"
            )

            gr.Markdown("---")

            new_chat_btn = gr.Button(
                "＋ New Chat",
                elem_id="new-chat-btn",
            )

            gr.Markdown(
                """
                ### About

                Upload documents and ask questions
                about their content.

                ---

                <center>
                <small>Powered by RAG + OpenAI</small>
                </center>
                """
            )

        # Main chat area
        with gr.Column(
            scale=4,
            elem_id="main-panel"
        ):

            gr.Markdown(
                """
                # Ask your document anything.

                Understand, explore and summarize your PDF documents.
                """
            )

            answer = gr.Chatbot(
                label="Conversation",
                height=450
            )

            with gr.Row():

                question = gr.Textbox(
                    label="Your Question",
                    placeholder="Ask something about your PDF...",
                    lines=2
                )

                ask_btn = gr.Button(
                    "Send ➤",
                    variant="primary",
                    scale=1,
                    elem_id="send-btn"
                )

    # Button events
    upload_btn.click(
        fn=process_pdf,
        inputs=[pdf_file],
        outputs=[upload_status, pdf_ready]
    )

    ask_btn.click(
        fn=ask_question,
        inputs=[question, question_history, pdf_ready],
        outputs=[answer, question_history, question]
    )

    question.submit(
        fn=ask_question,
        inputs=[question, question_history, pdf_ready],
        outputs=[answer, question_history]
    )

    new_chat_btn.click(
        fn=lambda: ([], []),
        outputs=[answer, question_history]
    )


# Launch application
if __name__ == "__main__":
    app.launch(
        share=True,
        theme=gr.themes.Soft(),
        css=custom_css
    )

