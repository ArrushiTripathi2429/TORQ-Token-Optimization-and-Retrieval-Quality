"""
tests/test_budget_logic.py

Tests the decision logic (edges.py) and token counting — the parts
where a bug silently corrupts your results. No LLM or model calls.

Run from project root:
    python -m pytest tests/ -v
"""

from src.graph.edges import route_after_budget_check, route_after_quality, increment_retry_count
from src.graph.state import get_initial_state
from src.utils.token_counter import (
    count_tokens,
    count_tokens_for_chunks,
    count_tokens_per_chunk,
    truncate_to_token_limit,
)


def make_state(**overrides):
    state = get_initial_state("test query", token_budget=2000, max_retries=2)
    state.update(overrides)
    return state


# --- route_after_budget_check ---

def test_under_budget_skips_compression():
    assert route_after_budget_check(make_state(current_token_count=1500)) == "within_budget"


def test_exactly_at_budget_counts_as_within():
    assert route_after_budget_check(make_state(current_token_count=2000)) == "within_budget"


def test_over_budget_triggers_compression():
    assert route_after_budget_check(make_state(current_token_count=2001)) == "over_budget"


# --- route_after_quality ---

def test_good_quality_passes():
    assert route_after_quality(make_state(quality_score=0.85)) == "passed"


def test_quality_exactly_at_threshold_passes():
    assert route_after_quality(make_state(quality_score=0.7)) == "passed"


def test_low_quality_with_retries_left_retries():
    assert route_after_quality(make_state(quality_score=0.3, retry_count=0)) == "retry"


def test_low_quality_without_retries_gives_up():
    assert route_after_quality(make_state(quality_score=0.3, retry_count=2)) == "retries_exhausted"


def test_passing_quality_wins_even_when_retries_exhausted():
    assert route_after_quality(make_state(quality_score=0.9, retry_count=2)) == "passed"


def test_increment_retry_count():
    assert increment_retry_count(make_state(retry_count=1)) == {"retry_count": 2}


# --- token counter ---

def test_empty_string_is_zero_tokens():
    assert count_tokens("") == 0


def test_more_text_means_more_tokens():
    assert count_tokens("word " * 100) > count_tokens("word " * 10)


def test_per_chunk_counts_sum_to_total():
    chunks = [{"text": "alpha beta gamma"}, {"text": "delta " * 50}, {"text": "epsilon"}]
    assert sum(count_tokens_per_chunk(chunks)) == count_tokens_for_chunks(chunks)


def test_truncate_respects_limit():
    text = "word " * 500
    assert count_tokens(truncate_to_token_limit(text, 100)) <= 100


def test_truncate_leaves_short_text_untouched():
    assert truncate_to_token_limit("short text", 100) == "short text"