
from sentence_transformers import SentenceTransformer


def load_embedding_model():
    """
    Load the sentence transformer model.
    """
    model = SentenceTransformer(
        "all-MiniLM-L6-v2",
        device="cpu"
    )

    return model


def generate_embeddings(chunks, model):
    """
    Generate embeddings from document chunks.
    """

    if not chunks:
        return []

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings



