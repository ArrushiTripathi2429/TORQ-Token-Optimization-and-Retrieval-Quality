"""
tests/test_graph.py

Tests the WIRING of the graph: does compression fire only when over
budget, does the retry loop actually loop, does it terminate. The
nodes that need models/APIs (retrieval, compression, reasoning,
quality_eval) are replaced with fakes; budget_check, context_assembly,
metrics and all routing in edges.py are the real code.

Run from project root:
    python -m pytest tests/ -v
"""

import src.graph.build_graph as bg
from src.graph.state import get_initial_state


def make_chunks(n: int, words: int = 200) -> list:
    return [{"chunk_id": f"c{i}", "source_doc": f"doc{i}.txt", "text": "policy clause " * words} for i in range(n)]


def build_test_graph(monkeypatch, chunks: list, quality_scores: list):
    """
    Swaps the model-dependent nodes for fakes, then builds a fresh graph.
    quality_scores are returned in order; the last one repeats forever.
    """
    calls = {"compression": 0, "reasoning": 0, "quality_eval": 0}
    scores = list(quality_scores)

    def fake_retrieval(state):
        return {"retrieved_chunks": chunks}

    def fake_compression(state):
        calls["compression"] += 1
        return {"compressed_chunks": chunks[:1], "compression_applied": True}

    def fake_reasoning(state):
        calls["reasoning"] += 1
        return {"answer": "fake answer"}

    def fake_quality(state):
        calls["quality_eval"] += 1
        score = scores.pop(0) if len(scores) > 1 else scores[0]
        return {"quality_score": score}

    monkeypatch.setattr(bg, "retrieval_node", fake_retrieval)
    monkeypatch.setattr(bg, "compression_node", fake_compression)
    monkeypatch.setattr(bg, "reasoning_node", fake_reasoning)
    monkeypatch.setattr(bg, "quality_eval_node", fake_quality)

    return bg.build_graph(), calls


def run(graph, budget=2000, max_retries=2):
    state = get_initial_state("test query", token_budget=budget, max_retries=max_retries)
    return graph.invoke(state, config={"recursion_limit": 25})


def test_over_budget_runs_compression_once(monkeypatch):
    graph, calls = build_test_graph(monkeypatch, make_chunks(10), quality_scores=[0.9])
    result = run(graph)

    assert calls == {"compression": 1, "reasoning": 1, "quality_eval": 1}
    assert result["compression_applied"] is True
    assert result["answer"] == "fake answer"
    assert result["retry_count"] == 0
    assert len(result["metrics_log"]) == 1


def test_within_budget_skips_compression(monkeypatch):
    graph, calls = build_test_graph(monkeypatch, make_chunks(2), quality_scores=[0.9])
    result = run(graph)

    assert calls["compression"] == 0
    assert result["compression_applied"] is False
    assert len(result["metrics_log"]) == 1


def test_retry_loop_terminates_after_max_retries(monkeypatch):
    graph, calls = build_test_graph(monkeypatch, make_chunks(10), quality_scores=[0.2])
    result = run(graph, max_retries=2)

    # 1 initial attempt + 2 retries = 3 passes through reasoning/quality
    assert calls["reasoning"] == 3
    assert calls["quality_eval"] == 3
    assert result["retry_count"] == 2
    assert len(result["metrics_log"]) == 1  # metrics runs once, at the very end


def test_retry_then_pass_stops_early(monkeypatch):
    graph, calls = build_test_graph(monkeypatch, make_chunks(10), quality_scores=[0.2, 0.9])
    result = run(graph, max_retries=2)

    assert calls["quality_eval"] == 2
    assert result["retry_count"] == 1
    assert result["quality_score"] == 0.9


def test_zero_retries_means_no_loop(monkeypatch):
    graph, calls = build_test_graph(monkeypatch, make_chunks(10), quality_scores=[0.1])
    result = run(graph, max_retries=0)

    assert calls["quality_eval"] == 1
    assert result["retry_count"] == 0