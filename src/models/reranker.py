"""
src/models/reranker.py

Wraps a cross-encoder model for fine-grained relevance scoring.

This is Stage 2 relevance (see retrieval_node.py for Stage 1). FAISS
retrieval used cosine/L2 distance on independently-computed embeddings
— fast but coarse. A cross-encoder instead takes (query, chunk) PAIRS
together and scores them jointly, which is more accurate because it
actually reads both texts in context of each other rather than
comparing two pre-computed vectors.

Used by: compression_node.py, to rank retrieved_chunks by true
relevance before greedily selecting which ones fit the token budget.
"""

from sentence_transformers import CrossEncoder

# Move to config.py once that exists.
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_reranker_model = None


def _load_reranker():
    global _reranker_model
    if _reranker_model is None:
        print(f"Loading reranker model: {RERANKER_MODEL_NAME}")
        _reranker_model = CrossEncoder(RERANKER_MODEL_NAME)
    return _reranker_model


def rerank_chunks(query: str, chunks: list, text_key: str = "text") -> list:
    """
    Scores each chunk's relevance to the query using the cross-encoder,
    and returns the chunks sorted by relevance score, descending
    (most relevant first).

    Each returned chunk dict gets a new "relevance_score" field added
    — higher is more relevant. This is what compression_node uses to
    decide selection order when greedily filling the token budget.
    """
    model = _load_reranker()

    pairs = [(query, chunk[text_key]) for chunk in chunks]
    scores = model.predict(pairs)

    scored_chunks = []
    for chunk, score in zip(chunks, scores):
        chunk_with_score = chunk.copy()
        chunk_with_score["relevance_score"] = float(score)
        scored_chunks.append(chunk_with_score)

    # Sort descending — most relevant chunk first, so compression_node's
    # greedy loop naturally picks the best ones before hitting budget.
    scored_chunks.sort(key=lambda c: c["relevance_score"], reverse=True)

    return scored_chunks