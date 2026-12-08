"""
tests/test_nodes.py

Unit tests for individual nodes using hand-built states. The reranker
is mocked so no model is downloaded or run, and no LLM is called.

Run from project root:
    python -m pytest tests/ -v
"""

import src.graph.nodes.compression_node as compression_mod
from src.graph.nodes.budget_check_node import budget_check_node
from src.graph.nodes.compression_node import compression_node
from src.graph.nodes.context_assembly_node import context_assembly_node
from src.graph.nodes.metrics_node import metrics_node
from src.graph.nodes.quality_eval_node import _parse_score
from src.graph.state import get_initial_state
from src.utils.token_counter import count_tokens, count_tokens_for_chunks


def make_chunk(i: int, words: int = 100) -> dict:
    return {"chunk_id": f"c{i}", "source_doc": f"doc{i}.txt", "text": "policy clause " * words}


def make_state(**overrides):
    state = get_initial_state("test query", token_budget=2000, max_retries=2)
    state.update(overrides)
    return state


# --- budget_check_node ---

def test_budget_check_counts_tokens_of_retrieved_chunks():
    chunks = [make_chunk(0), make_chunk(1)]
    result = budget_check_node(make_state(retrieved_chunks=chunks))
    assert result["current_token_count"] == count_tokens_for_chunks(chunks)


# --- compression_node (reranker mocked: assumes input is already ranked) ---

def test_compression_stays_within_budget(monkeypatch):
    chunks = [make_chunk(i, words=200) for i in range(10)]
    monkeypatch.setattr(compression_mod, "rerank_chunks", lambda query, c: c)

    budget = 1000
    result = compression_node(make_state(retrieved_chunks=chunks, token_budget=budget))

    used = count_tokens_for_chunks(result["compressed_chunks"])
    assert used <= budget
    assert len(result["compressed_chunks"]) >= 1
    assert result["compression_applied"] is True


def test_compression_skips_oversized_chunk_but_keeps_later_small_ones(monkeypatch):
    small_a, big, small_b = make_chunk(0, 50), make_chunk(1, 2000), make_chunk(2, 50)
    monkeypatch.setattr(compression_mod, "rerank_chunks", lambda query, c: c)

    budget = count_tokens(small_a["text"]) + count_tokens(small_b["text"]) + 5
    result = compression_node(make_state(retrieved_chunks=[small_a, big, small_b], token_budget=budget))

    selected_ids = [c["chunk_id"] for c in result["compressed_chunks"]]
    assert selected_ids == ["c0", "c2"]  # big one skipped, loop didn't stop early


# --- context_assembly_node ---

def test_assembly_uses_compressed_chunks_when_compression_ran():
    state = make_state(
        retrieved_chunks=[make_chunk(0), make_chunk(1)],
        compressed_chunks=[make_chunk(1)],
        compression_applied=True,
    )
    ctx = context_assembly_node(state)["final_context"]
    assert "doc1.txt" in ctx
    assert "doc0.txt" not in ctx


def test_assembly_uses_retrieved_chunks_when_compression_skipped():
    state = make_state(retrieved_chunks=[make_chunk(0), make_chunk(1)], compression_applied=False)
    ctx = context_assembly_node(state)["final_context"]
    assert "doc0.txt" in ctx and "doc1.txt" in ctx


def test_assembly_falls_back_if_compressed_list_is_empty():
    state = make_state(
        retrieved_chunks=[make_chunk(0)],
        compressed_chunks=[],
        compression_applied=True,
    )
    assert "doc0.txt" in context_assembly_node(state)["final_context"]


def test_assembly_tags_each_chunk_with_its_source():
    ctx = context_assembly_node(make_state(retrieved_chunks=[make_chunk(0)]))["final_context"]
    assert ctx.startswith("[Source: doc0.txt]")


# --- metrics_node ---

def test_metrics_compression_ratio_when_compressed():
    state = make_state(
        retrieved_chunks=[make_chunk(0)] * 10,
        compressed_chunks=[make_chunk(0)] * 4,
        compression_applied=True,
        current_token_count=5000,
        token_budget=2000,
        quality_score=0.8,
    )
    record = metrics_node(state)["metrics_log"][0]
    assert record["compression_ratio"] == 0.6
    assert record["chunks_retrieved"] == 10
    assert record["chunks_used"] == 4
    assert record["quality_passed"] is True


def test_metrics_ratio_is_zero_without_compression():
    state = make_state(
        retrieved_chunks=[make_chunk(0)] * 3,
        compression_applied=False,
        current_token_count=1500,
        quality_score=0.9,
    )
    record = metrics_node(state)["metrics_log"][0]
    assert record["compression_ratio"] == 0.0


# --- quality_eval_node score parsing ---

def test_parse_score_clean_number():
    assert _parse_score("0.85") == 0.85


def test_parse_score_number_inside_text():
    assert _parse_score("Score: 0.7") == 0.7


def test_parse_score_clamps_above_one():
    assert _parse_score("1.5") == 1.0


def test_parse_score_unparseable_fails_safe_to_zero():
    assert _parse_score("I cannot rate this") == 0.0