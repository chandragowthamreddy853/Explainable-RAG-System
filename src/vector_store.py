
import numpy as np
import re


# ==========================================
# 1. STOP WORDS
# ==========================================

STOP_WORDS = {
    "what", "is", "are", "was", "were",
    "the", "a", "an", "of", "in", "on",
    "at", "to", "for", "and", "or",
    "how", "why", "when", "where",
    "explain", "describe", "tell", "me",
    "about", "does", "do", "can"
}


# ==========================================
# 2. TEXT TOKENIZATION
# ==========================================

def tokenize(text):

    words = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )

    return [
        word for word in words
        if word not in STOP_WORDS and len(word) > 1
    ]


# ==========================================
# 3. CREATE VECTOR DATABASE
# ==========================================

def create_vector_database(embeddings):

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    return {
        "embeddings": embeddings,
        "ntotal": len(embeddings)
    }


# ==========================================
# 4. KEYWORD SIMILARITY
# ==========================================

def keyword_similarity(query, document):

    query_words = set(tokenize(query))
    document_words = set(tokenize(document))

    if not query_words:
        return 0.0

    matched_words = query_words.intersection(
        document_words
    )

    return len(matched_words) / len(query_words)


# ==========================================
# 5. NORMALIZED CONFIDENCE SCORE
# ==========================================

def normalize_confidence_score(score):

    # Convert the combined relevance score
    # into a 0-100 scaled indicator.

    normalized_score = np.clip(
        score,
        0.0,
        1.0
    )

    return float(normalized_score * 100)


# ==========================================
# 6. DOCUMENT SEARCH
# ==========================================

def search_documents(
    query,
    model,
    index,
    chunks,
    top_k=5
):

    if not query.strip():
        return []

    if len(chunks) == 0:
        return []

    # Generate query embedding.

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        show_progress_bar=False
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    # Calculate cosine similarity.

    semantic_scores = np.dot(
        index["embeddings"],
        query_embedding[0]
    )

    results = []

    for idx, chunk in enumerate(chunks):

        semantic_score = float(
            semantic_scores[idx]
        )

        # Calculate keyword similarity.

        keyword_score = keyword_similarity(
            query,
            chunk["text"]
        )

        # Combine semantic and keyword scores.

        combined_score = (
            0.85 * semantic_score +
            0.15 * keyword_score
        )

        # Calculate normalized confidence.

        confidence_score = normalize_confidence_score(
            combined_score
        )

        results.append({

            "chunk_id": chunk["chunk_id"],

            "source": chunk["source"],

            "page_number": chunk["page_number"],

            "text": chunk["text"],

            "similarity_score": semantic_score,

            "keyword_score": keyword_score,

            "combined_score": float(combined_score),

            "confidence_score": confidence_score

        })

    # Sort by combined relevance score.

    results.sort(
        key=lambda item: item["combined_score"],
        reverse=True
    )

    return results[:min(top_k, len(results))]
