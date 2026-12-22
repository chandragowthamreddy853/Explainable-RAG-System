
import streamlit as st
import pymupdf
import hashlib
import logging

from src.text_chunking import chunk_document
from src.embedding_model import (
    load_embedding_model,
    generate_embeddings
)
from src.vector_store import (
    create_vector_database,
    search_documents
)
from src.answer_generation import generate_answer

from src.firebase_config import (
    save_document_metadata,
    save_chat_history
)


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Explainable RAG System",
    page_icon="📄",
    layout="centered"
)

logging.basicConfig(level=logging.ERROR)

st.title("Explainable RAG System")


# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

@st.cache_resource
def get_embedding_model():
    return load_embedding_model()


# ==========================================
# 3. PDF UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)


# ==========================================
# 4. PROCESS PDF
# ==========================================

if uploaded_file is not None:

    try:

        pdf_bytes = uploaded_file.getvalue()

        file_hash = hashlib.sha256(
            pdf_bytes
        ).hexdigest()

        # Process only when a new PDF is uploaded
        if (
            "rag_data" not in st.session_state
            or st.session_state.rag_data["file_hash"] != file_hash
        ):

            document = pymupdf.open(
                stream=pdf_bytes,
                filetype="pdf"
            )

            pages = []

            for page_number, page in enumerate(document):

                extracted_text = page.get_text("text")

                pages.append({
                    "page_number": page_number + 1,
                    "text": extracted_text
                })

            total_pages = len(document)
            document.close()

            chunks = chunk_document(
                pages,
                source=uploaded_file.name,
                chunk_size=500,
                overlap=100
            )

            if not chunks:
                st.error(
                    "No readable text was found in this PDF."
                )
                st.stop()

            model = get_embedding_model()

            embeddings = generate_embeddings(
                chunks,
                model
            )

            index = create_vector_database(
                embeddings
            )

            # ==========================================
            # 5. SAVE PDF DETAILS TO FIREBASE
            # ==========================================

            document_id = None

            try:

                document_id = save_document_metadata(
                    filename=uploaded_file.name,
                    file_type="application/pdf",
                    file_size=len(pdf_bytes),
                    page_count=total_pages,
                    file_hash=file_hash
                )

            except Exception:
                logging.exception(
                    "Could not save PDF metadata to Firebase."
                )

            # Store processed PDF data in session
            st.session_state.rag_data = {
                "file_hash": file_hash,
                "document_name": uploaded_file.name,
                "document_id": document_id,
                "chunks": chunks,
                "index": index,
                "model": model
            }

        # ==========================================
        # 6. QUESTION INPUT
        # ==========================================

        rag_data = st.session_state.rag_data

        with st.form("question_form"):

            query = st.text_input(
                "Ask a question about your PDF",
                placeholder="Enter your question here..."
            )

            ask_button = st.form_submit_button(
                "Ask Question"
            )

        # ==========================================
        # 7. RETRIEVAL AND ANSWER GENERATION
        # ==========================================

        if ask_button:

            if not query.strip():

                st.warning(
                    "Please enter a question."
                )

            else:

                try:

                    model = rag_data["model"]
                    chunks = rag_data["chunks"]
                    index = rag_data["index"]

                    # Retrieve relevant passages
                    results = search_documents(
                        query,
                        model,
                        index,
                        chunks,
                        top_k=min(5, len(chunks))
                    )

                    # Confidence filtering
                    threshold = 0.50

                    accepted_results = [
                        result for result in results
                        if result["combined_score"] >= threshold
                    ]

                    # Generate answer only from accepted PDF evidence
                    if accepted_results:

                        context = "\n\n".join(
                            [
                                (
                                    f"Source: {result['source']}\n"
                                    f"Page: {result['page_number']}\n"
                                    f"Evidence: {result['text']}"
                                )
                                for result in accepted_results
                            ]
                        )

                        answer = generate_answer(
                            query,
                            context
                        )

                        if not answer or not answer.strip():
                            answer = (
                                "The answer is not available "
                                "in the uploaded document."
                            )

                    else:

                        answer = (
                            "The answer is not available "
                            "in the uploaded document."
                        )

                    # ==========================================
                    # 8. SAVE QUESTION AND ANSWER TO FIREBASE
                    # ==========================================

                    try:

                        save_chat_history(
                            question=query,
                            answer=answer,
                            document_name=rag_data["document_name"],
                            document_id=rag_data["document_id"]
                        )

                    except Exception:
                        logging.exception(
                            "Could not save chat history to Firebase."
                        )

                    # ==========================================
                    # 9. DISPLAY FINAL ANSWER
                    # ==========================================

                    st.subheader("Answer")
                    st.write(answer)

                except Exception:

                    logging.exception(
                        "Question answering failed."
                    )

                    st.error(
                        "Unable to generate an answer. "
                        "Please try again."
                    )

    except Exception:

        logging.exception(
            "PDF processing failed."
        )

        st.error(
            "Unable to process this PDF. "
            "Please upload a valid PDF document."
        )
