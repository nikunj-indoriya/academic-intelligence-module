"""
embeddings_utils.py

Utility functions for encoding texts (professor papers, student profiles, etc.)
into embeddings using Sentence Transformers or OpenAI’s embedding models.

Purpose
-------
This module defines the standard method for converting textual information
(e.g., publication abstracts, resumes, or descriptions) into dense numerical
representations — referred to as *research fingerprints*.

These embeddings capture the semantic meaning of a person’s research or profile
and are later used for computing alignment scores, similarity, and matching
between professors and students.

Key Features
------------
- Default local embedding model: all-mpnet-base-v2 (high-accuracy, 768-dim)
- Automatic fallback to all-MiniLM-L6-v2 (lightweight)
- Optional support for OpenAI’s cloud-based embeddings (if OPENAI_API_KEY is set)
- Provides reusable helper functions for encoding, averaging, and similarity

Dependencies
------------
    pip install sentence-transformers numpy python-dotenv
    (optional for OpenAI cloud usage: pip install openai)

Usage
-----
    from embeddings_utils import encode_texts, average_embedding, cosine_similarity
    vecs = encode_texts(["Neural networks in vision", "Transformer architectures"])
    avg = average_embedding(vecs)
    sim = cosine_similarity(vecs[0], vecs[1])
"""

import os
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# Load environment variables (for API keys, etc.)
load_dotenv()

# ---------------------------------------------------------------------------
# Model Configuration
# ---------------------------------------------------------------------------

# The two SentenceTransformer models supported.
PRIMARY_MODEL = "all-mpnet-base-v2"     # Accurate but heavier (~420MB)
FALLBACK_MODEL = "all-MiniLM-L6-v2"     # Faster, lightweight fallback (~90MB)

# Check if an OpenAI API key exists to optionally enable cloud embeddings.
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
USE_OPENAI = bool(OPENAI_API_KEY)

model = None  # Global reference for the SentenceTransformer model

# ---------------------------------------------------------------------------
# Model Initialization
# ---------------------------------------------------------------------------

if USE_OPENAI:
    # If OPENAI_API_KEY is found, skip local models entirely
    CURRENT_MODEL = "openai-embedding"
    print("[INFO] Using OpenAI embeddings (text-embedding-3-large)")
else:
    # Attempt to load a local transformer model first
    try:
        model = SentenceTransformer(PRIMARY_MODEL)
        CURRENT_MODEL = PRIMARY_MODEL
        print(f"[INFO] Loaded local model: {PRIMARY_MODEL}")
    except Exception as e:
        # If primary model load fails, fallback to MiniLM automatically
        print(f"[WARN] Failed to load {PRIMARY_MODEL} due to: {e}")
        print(f"[INFO] Falling back to {FALLBACK_MODEL}")
        model = SentenceTransformer(FALLBACK_MODEL)
        CURRENT_MODEL = FALLBACK_MODEL


# ---------------------------------------------------------------------------
# Embedding Functions
# ---------------------------------------------------------------------------

def encode_texts(texts, batch_size: int = 32):
    """
    Encode a list of texts into embeddings (vector representations).

    Args
    ----
    texts : list[str]
        Sentences, paragraphs, or documents to embed.
    batch_size : int
        Batch size used for local model encoding (ignored for OpenAI).

    Returns
    -------
    np.ndarray
        Matrix of embeddings of shape (n_texts, embedding_dim).

    Notes
    -----
    - Uses OpenAI API if configured, otherwise SentenceTransformer locally.
    - Automatically normalizes local embeddings (unit length) for consistency.
    """
    global model

    if CURRENT_MODEL == "openai-embedding":
        # Use OpenAI's hosted embeddings model (requires openai>=1.0.0)
        import openai
        response = openai.embeddings.create(
            model="text-embedding-3-large",
            input=texts
        )
        # Convert list of OpenAI embedding objects to NumPy array
        return np.array([item.embedding for item in response.data])

    # Otherwise, encode locally using the loaded SentenceTransformer
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True  # Normalization improves cosine similarity reliability
    )
    return embeddings


def average_embedding(embeddings: np.ndarray) -> np.ndarray:
    """
    Compute an average embedding vector from a group of embeddings.

    Args
    ----
    embeddings : np.ndarray
        2D array (n, d) representing multiple sentence/document embeddings.

    Returns
    -------
    np.ndarray
        A single 1D average vector of length `d`.

    Notes
    -----
    This serves as a "research fingerprint" for a profile, summarizing
    the overall semantic direction of all their texts.
    """
    return np.mean(embeddings, axis=0)


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.

    Args
    ----
    vec1, vec2 : np.ndarray
        Input vectors of equal length.

    Returns
    -------
    float
        Cosine similarity score between -1.0 and 1.0.

    Notes
    -----
    A score closer to 1 indicates high similarity,
    while a score near 0 implies weak or no relationship.
    """
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(vec1, vec2) / (norm1 * norm2))


# ---------------------------------------------------------------------------
# Example Usage (for standalone testing)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Using embedding backend: {CURRENT_MODEL}")

    # Example inputs: typical research-related sentences
    sample_texts = [
        "Deep learning for computer vision applications",
        "Reinforcement learning applied to robotic control"
    ]

    # Generate embeddings
    embeddings = encode_texts(sample_texts)
    print("Shape of embeddings:", embeddings.shape)

    # Compute their average — analogous to a professor's fingerprint
    avg_vec = average_embedding(embeddings)
    print("Average vector shape:", avg_vec.shape)

    # Compute similarity between the two sentences
    sim = cosine_similarity(embeddings[0], embeddings[1])
    print("Cosine similarity between text 1 and 2:", sim)
