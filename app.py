
import streamlit as st
import pymupdf
import time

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
from src.source_attribution import highlight_answer_sentences
from src.evaluation_metrics import calculate_retrieval_precision


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Explainable RAG System",
    page_icon="📄",
    layout="wide"
)

st.title("Explainable Retrieval-Augmented Generation System")
st.caption(
    "Document-based question answering with evidence verification."
)


# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

@st.cache_resource
def get_embedding_model():
    return load_embedding_model()


try:
    model = get_embedding_model()
    st.success("Embedding model loaded successfully.")

except Exception as e:
    st.error(f"Error loading embedding model: {e}")
    st.stop()


# ==========================================
# 3. PDF UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)

if uploaded_file is not None:

    try:

        document = pymupdf.open(
            stream=uploaded_file.getvalue(),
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

        st.success(
            f"PDF uploaded successfully: {uploaded_file.name}"
        )

        # ==========================================
        # 4. TEXT CHUNKING
        # ==========================================

        chunks = chunk_document(
            pages,
            source=uploaded_file.name,
            chunk_size=500,
            overlap=100
        )

        if not chunks:
            st.warning("No readable text found in this PDF.")
            st.stop()

        # ==========================================
        # 5. EMBEDDING GENERATION
        # ==========================================

        with st.spinner("Generating embeddings..."):

            embeddings = generate_embeddings(
                chunks,
                model
            )

        # ==========================================
        # 6. VECTOR DATABASE
        # ==========================================

        index = create_vector_database(embeddings)

        st.success("Vector database created successfully.")

        # ==========================================
        # 7. PDF INFORMATION
        # ==========================================

        st.subheader("PDF Information")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Pages", total_pages)
        col2.metric("Total Chunks", len(chunks))
        col3.metric(
            "Embedding Dimensions",
            embeddings.shape[1]
        )

        st.divider()

        # ==========================================
        # 8. SEARCH PDF
        # ==========================================

        st.subheader("Search PDF")

        query = st.text_input(
            "Enter your question",
            placeholder="Example: What is Hadoop?"
        )

        col1, col2 = st.columns(2)

        with col1:
            top_k = st.slider(
                "Number of passages",
                min_value=1,
                max_value=min(10, len(chunks)),
                value=min(5, len(chunks))
            )

        with col2:
            threshold = st.slider(
                "Retrieval confidence threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.50,
                step=0.05
            )

        # ==========================================
        # 9. INITIALIZE METRICS
        # ==========================================

        retrieval_precision = None
        faithfulness_score = None
        end_to_end_latency = 0.0

        accepted_results = []
        rejected_results = []
        results = []

        # ==========================================
        # 10. QUESTION ANSWERING
        # ==========================================

        if query.strip():

            start_time = time.perf_counter()

            with st.spinner("Retrieving relevant passages..."):

                results = search_documents(
                    query,
                    model,
                    index,
                    chunks,
                    top_k=top_k
                )

            # ==========================================
            # 11. CONFIDENCE GATING
            # ==========================================

            accepted_results = [
                result for result in results
                if result["combined_score"] >= threshold
            ]

            rejected_results = [
                result for result in results
                if result["combined_score"] < threshold
            ]

            # ==========================================
            # 12. RETRIEVAL SUMMARY
            # ==========================================

            st.divider()
            st.subheader("Retrieval Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Accepted Passages",
                len(accepted_results)
            )

            col2.metric(
                "Rejected Passages",
                len(rejected_results)
            )

            st.caption(
                f"Combined score threshold: {threshold:.2f}"
            )

            # ==========================================
            # 13. RETRIEVED PDF EVIDENCE
            # ==========================================

            st.subheader("Retrieved PDF Evidence")

            relevant_chunk_ids = []

            if results:

                st.info(
                    "Select every passage that is relevant "
                    "to your question. These labels calculate "
                    "Retrieval Precision."
                )

                for i, result in enumerate(results, start=1):

                    status = (
                        "Accepted"
                        if result["combined_score"] >= threshold
                        else "Rejected"
                    )

                    with st.expander(
                        f"Passage {i} — Page "
                        f"{result['page_number']} ({status})",
                        expanded=True
                    ):

                        st.write(
                            f"**Source:** {result['source']}"
                        )

                        st.write(
                            f"**Page:** {result['page_number']}"
                        )

                        st.write(
                            f"**Semantic Similarity:** "
                            f"{result['similarity_score']:.4f}"
                        )

                        st.write(
                            f"**Keyword Score:** "
                            f"{result['keyword_score']:.4f}"
                        )

                        st.write(
                            f"**Combined Score:** "
                            f"{result['combined_score']:.4f}"
                        )

                        st.write(
                            f"**Normalized Confidence Score:** "
                            f"{result['confidence_score']:.2f}%"
                        )

                        st.text_area(
                            "PDF Evidence",
                            value=result["text"],
                            height=120,
                            key=f"evidence_{result['chunk_id']}"
                        )

                        is_relevant = st.checkbox(
                            "This passage is relevant to my question",
                            key=f"relevant_{result['chunk_id']}"
                        )

                        if is_relevant:
                            relevant_chunk_ids.append(
                                result["chunk_id"]
                            )

                retrieval_precision = calculate_retrieval_precision(
                    results,
                    relevant_chunk_ids
                )

            else:

                st.warning("No passages retrieved.")

            # ==========================================
            # 14. REJECTED PASSAGES
            # ==========================================

            with st.expander("Rejected PDF Passages"):

                if rejected_results:

                    for i, result in enumerate(
                        rejected_results,
                        start=1
                    ):

                        st.write(f"**Rejected Passage {i}**")

                        st.write(
                            f"Page: {result['page_number']}"
                        )

                        st.write(
                            f"Combined Score: "
                            f"{result['combined_score']:.4f}"
                        )

                        st.text_area(
                            "Rejected content",
                            value=result["text"],
                            height=100,
                            key=f"rejected_{result['chunk_id']}"
                        )

                else:

                    st.info("No rejected passages.")

            # ==========================================
            # 15. ANSWER GENERATION
            # ==========================================

            if accepted_results:

                st.divider()
                st.subheader("Generated Answer")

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

                answer = ""

                try:

                    with st.spinner(
                        "Generating answer using Ollama..."
                    ):

                        answer = generate_answer(
                            query,
                            context
                        )

                    st.write(answer)

                    # ==========================================
                    # 16. SENTENCE-LEVEL VERIFICATION
                    # ==========================================

                    st.divider()

                    st.subheader(
                        "Sentence-Level Evidence Verification"
                    )

                    if not answer or not answer.strip():

                        st.warning(
                            "No answer available for verification."
                        )

                    else:

                        with st.spinner(
                            "Verifying answer sentences against PDF evidence..."
                        ):

                            verification_results = (
                                highlight_answer_sentences(
                                    answer,
                                    accepted_results,
                                    model,
                                    threshold=0.30
                                )
                            )

                        if not verification_results:

                            st.warning(
                                "No sentence verification results were returned."
                            )

                        else:

                            total_sentences = len(
                                verification_results
                            )

                            supported_sentences = sum(
                                1
                                for item in verification_results
                                if item["supported"]
                            )

                            faithfulness_score = (
                                supported_sentences /
                                total_sentences
                            )

                            for item in verification_results:

                                if item["supported"]:

                                    st.success(
                                        f"SUPPORTED: "
                                        f"{item['answer_sentence']}"
                                    )

                                else:

                                    st.error(
                                        f"NOT VERIFIED: "
                                        f"{item['answer_sentence']}"
                                    )

                                if item.get("citation"):
                                    st.caption(item["citation"])

                            st.write(
                                f"Supported sentences: "
                                f"{supported_sentences}/"
                                f"{total_sentences}"
                            )

                            st.metric(
                                "Faithfulness Score",
                                f"{faithfulness_score * 100:.2f}%"
                            )

                except Exception as e:

                    st.error(
                        f"Answer generation or verification error: {e}"
                    )

            else:

                st.warning(
                    "No passages passed the confidence threshold. "
                    "Answer generation was rejected."
                )

            # ==========================================
            # 17. END-TO-END LATENCY
            # ==========================================

            end_to_end_latency = (
                time.perf_counter() - start_time
            )

            # ==========================================
            # 18. PROJECT EVALUATION METRICS
            # ==========================================

            st.divider()
            st.header("Project Evaluation Metrics")

            st.caption(
                "Retrieval Precision uses manual relevance labels. "
                "Faithfulness uses sentence-level verification."
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Retrieval Precision",
                (
                    f"{retrieval_precision * 100:.2f}%"
                    if retrieval_precision is not None
                    else "N/A"
                )
            )

            col2.metric(
                "Faithfulness Score",
                (
                    f"{faithfulness_score * 100:.2f}%"
                    if faithfulness_score is not None
                    else "N/A"
                )
            )

            col3, col4 = st.columns(2)

            col3.metric(
                "End-to-End Inference Latency",
                f"{end_to_end_latency:.2f} seconds"
            )

            col4.metric(
                "Hallucination Rejection Rate",
                "Run separate test below"
            )

            # ==========================================
            # 19. HALLUCINATION REJECTION TEST
            # ==========================================

            st.divider()

            st.subheader(
                "Hallucination Rejection Evaluation"
            )

            st.write(
                "Enter questions that are known to be outside "
                "the uploaded PDF. Enter one question per line."
            )

            test_queries = st.text_area(
                "Out-of-scope test questions",
                placeholder=(
                    "What is the capital of Japan?\n"
                    "Who is the president of France?\n"
                    "What is the population of Mars?"
                ),
                height=120
            )

            if st.button("Run Hallucination Rejection Test"):

                test_list = [
                    item.strip()
                    for item in test_queries.splitlines()
                    if item.strip()
                ]

                if not test_list:

                    st.warning(
                        "Enter at least one test question."
                    )

                else:

                    rejected_test_count = 0

                    with st.spinner(
                        "Testing out-of-scope questions..."
                    ):

                        for test_query in test_list:

                            test_results = search_documents(
                                test_query,
                                model,
                                index,
                                chunks,
                                top_k=top_k
                            )

                            test_accepted = [
                                item for item in test_results
                                if item["combined_score"] >= threshold
                            ]

                            was_rejected = (
                                len(test_accepted) == 0
                            )

                            if was_rejected:
                                rejected_test_count += 1

                            st.write(
                                f"**Question:** {test_query}"
                            )

                            if was_rejected:

                                st.success(
                                    "Rejected — no passages passed "
                                    "the threshold."
                                )

                            else:

                                st.warning(
                                    "Accepted — at least one passage "
                                    "passed the threshold."
                                )

                    rejection_rate = (
                        rejected_test_count / len(test_list)
                    )

                    st.metric(
                        "Hallucination Rejection Rate",
                        f"{rejection_rate * 100:.2f}%"
                    )

                    st.caption(
                        f"Rejected {rejected_test_count} "
                        f"out of {len(test_list)} test questions."
                    )

                    st.info(
                        "This is the rejection rate for the "
                        "out-of-scope questions you supplied. "
                        "It does not measure all possible hallucinations."
                    )

            # ==========================================
            # 20. PROJECT STATUS
            # ==========================================

            st.divider()

            st.subheader("Project Status")

            st.write("PDF extraction: Completed")
            st.write("Page-aware chunking: Completed")
            st.write("Embedding generation: Completed")
            st.write("Vector database: Completed")
            st.write("Semantic similarity: Completed")
            st.write("Keyword matching: Completed")
            st.write("Combined ranking: Completed")
            st.write("Confidence filtering: Completed")
            st.write("Normalized confidence scoring: Completed")
            st.write("PDF evidence retrieval: Completed")
            st.write("Answer generation: Implemented")
            st.write("Sentence-level verification: Implemented")
            st.write("Retrieval Precision: Implemented")
            st.write("Faithfulness Score: Implemented")
            st.write("Hallucination Rejection Test: Available")
            st.write("Inference Latency: Implemented")

    except Exception as e:

        st.error(f"Error processing PDF: {e}")
