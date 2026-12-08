"""
app.py

Streamlit frontend for TORQ. Run from the project root:

    streamlit run app.py

Shows the same query answered two ways, side by side:
  - TORQ:     retrieve -> rerank -> keep only what fits the token budget
  - Baseline: send everything retrieved (no budget)
plus tokens saved, quality retained, latency change, and a chunk inspector
showing exactly which chunks survived compression and why.
"""

import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# Must be the first Streamlit call.
st.set_page_config(page_title="TORQ", page_icon="⚙️", layout="wide")

# --- API key: .env locally, Streamlit secrets when deployed ---
# Done BEFORE importing src.* because src/config.py reads the env at import time.
load_dotenv()
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass  # no secrets file locally; .env covers it

from src.config import INDEX_DIR, RECURSION_LIMIT  # noqa: E402
from src.graph.state import get_initial_state  # noqa: E402
from src.utils.token_counter import count_tokens, count_tokens_for_chunks  # noqa: E402

BASELINE_BUDGET = 10**9  # effectively unlimited -> compression never fires
INDEX_FILE = Path(INDEX_DIR) / "faiss_index.bin"


# ------------------------------------------------------------------ setup

@st.cache_resource(show_spinner="Loading models and index (slow on first run)...")
def load_system():
    """Builds the graph and pre-loads the embedding model, FAISS index and reranker once."""
    from src.graph.build_graph import app
    from src.graph.nodes.retrieval_node import _load_resources
    from src.models.reranker import _load_reranker

    _load_resources()
    _load_reranker()
    return app


@st.cache_data
def load_samples() -> list:
    path = Path("data/sample_queries.txt")
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def merge_update(state: dict, update: dict) -> None:
    """graph.stream() yields per-node updates, not full state; rebuild the state here."""
    for key, value in update.items():
        if key == "metrics_log":  # append-reducer field in the graph
            state[key] = state.get(key, []) + value
        else:
            state[key] = value


def summarize(state: dict, latency: float, trace: list) -> dict:
    # Same choice context_assembly_node makes: compressed chunks if compression
    # produced any, otherwise everything that was retrieved.
    compressed = bool(state.get("compression_applied") and state.get("compressed_chunks"))
    used = state["compressed_chunks"] if compressed else state["retrieved_chunks"]
    return {
        "state": state,
        "trace": trace,
        "latency": latency,
        "compressed": compressed,
        "tokens_retrieved": state["current_token_count"],
        "tokens_used": count_tokens_for_chunks(used),  # measured on the real final chunks
        "chunks_retrieved": len(state["retrieved_chunks"]),
        "chunks_used": len(used),
        "quality": state["quality_score"],
        "retries": state["retry_count"],
        "answer": state["answer"],
    }


def run_graph(graph, query: str, budget: int, max_retries: int, status, label: str) -> dict:
    init = get_initial_state(query=query, token_budget=budget, max_retries=max_retries)
    state, trace = dict(init), []
    start = time.perf_counter()
    for step in graph.stream(init, config={"recursion_limit": RECURSION_LIMIT}):
        for node, update in step.items():
            trace.append(node)
            status.write(f"{label}: ✓ {node}")
            merge_update(state, update)
    return summarize(state, time.perf_counter() - start, trace)


# ------------------------------------------------------------------ rendering

def render_run(title: str, s: dict) -> None:
    st.subheader(title)
    a, b = st.columns(2)
    a.metric("Tokens sent to LLM", f"{s['tokens_used']:,}")
    b.metric("Chunks used", f"{s['chunks_used']} / {s['chunks_retrieved']}")
    c, d = st.columns(2)
    c.metric("Quality (LLM-judged)", f"{s['quality']:.2f}")
    d.metric("Latency", f"{s['latency']:.1f}s")
    if s["retries"]:
        st.caption(f"Quality check triggered {s['retries']} retry loop(s).")
    with st.container(border=True):
        st.markdown("**Answer**")
        st.write(s["answer"])
    st.caption("Path: " + " → ".join(s["trace"]))


def render_comparison(t: dict, b: dict, budget: int) -> None:
    st.subheader("TORQ vs baseline")
    savings = 100 * (1 - t["tokens_used"] / b["tokens_used"]) if b["tokens_used"] else 0.0
    retention = 100 * t["quality"] / b["quality"] if b["quality"] else 0.0
    latency = 100 * (t["latency"] - b["latency"]) / b["latency"] if b["latency"] else 0.0

    c1, c2, c3 = st.columns(3)
    c1.metric("Tokens saved", f"{savings:.0f}%")
    c2.metric("Quality retained", f"{retention:.0f}%")
    c3.metric("Latency change", f"{latency:+.0f}%")

    chart = pd.DataFrame(
        {"tokens": [b["tokens_used"], t["tokens_used"], budget]},
        index=["Baseline sends", "TORQ sends", "Budget"],
    )
    st.bar_chart(chart)
    st.caption(
        "One query is an anecdote, and latency varies run to run with the LLM API. "
        "The multi-query numbers live in results/comparison.csv."
    )


def chunk_table(s: dict) -> pd.DataFrame:
    state = s["state"]
    kept = state["compressed_chunks"] if s["compressed"] else state["retrieved_chunks"]
    kept_ids = {c["chunk_id"] for c in kept}
    rerank = {c["chunk_id"]: c.get("relevance_score") for c in state["compressed_chunks"]}

    rows = []
    for c in state["retrieved_chunks"]:
        score = rerank.get(c["chunk_id"])
        rows.append({
            "kept": "✓" if c["chunk_id"] in kept_ids else "✗",
            "source": c["source_doc"],
            "tokens": count_tokens(c["text"]),
            "FAISS distance": round(c.get("retrieval_distance", 0.0), 3),
            "rerank score": round(score, 3) if score is not None else None,
            "preview": c["text"][:140].replace("\n", " ") + "…",
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ page

st.title("TORQ — Token Optimization & Retrieval Quality")
st.caption(
    "Treats the LLM context window as a budget: retrieve broadly, rerank, "
    "and send only the most relevant chunks that fit."
)

if not os.environ.get("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is not set. Locally: put it in .env. On Streamlit Cloud: App settings → Secrets.")
    st.stop()

if not INDEX_FILE.exists():
    st.error(
        f"FAISS index not found at {INDEX_FILE}. Build it first:\n\n"
        "`python -m src.ingestion.loader --input data/raw/ --output data/parsed/`\n\n"
        "`python -m src.ingestion.chunker --input data/parsed/ --output data/chunks/`\n\n"
        "`python -m src.ingestion.embed_and_index --input data/chunks/chunks.json --output data/index/`"
    )
    st.stop()

with st.sidebar:
    st.header("Settings")
    budget = st.slider("Token budget", min_value=250, max_value=6000, value=2000, step=250)
    max_retries = st.slider("Max quality retries", 0, 3, 2)
    compare = st.checkbox("Also run baseline (no budget)", value=True)
    st.caption("Baseline doubles the API calls. Turn it off if you hit rate limits.")

samples = load_samples()
choice = st.selectbox("Sample queries", ["— write your own —"] + samples)
query = st.text_area("Your question", value="" if choice.startswith("—") else choice, height=90)

if st.button("Run", type="primary", disabled=not query.strip()):
    graph = load_system()
    try:
        with st.status("Running pipeline...", expanded=True) as status:
            torq = run_graph(graph, query.strip(), budget, max_retries, status, "TORQ")
            base = run_graph(graph, query.strip(), BASELINE_BUDGET, max_retries, status, "Baseline") if compare else None
            status.update(label="Done", state="complete", expanded=False)
        st.session_state["results"] = {"torq": torq, "base": base, "budget": budget}
    except Exception as e:  # most likely an API error or rate limit
        st.error(f"Run failed: {e}")

res = st.session_state.get("results")
if res:
    torq, base, run_budget = res["torq"], res["base"], res["budget"]

    if not torq["compressed"]:
        if torq["state"].get("compression_applied"):
            st.warning("No single chunk fit under this budget, so the full retrieval was used. Raise the budget.")
        else:
            st.info(
                f"Retrieval returned {torq['tokens_retrieved']:,} tokens, which already fits the "
                f"{run_budget:,}-token budget, so compression was skipped. Lower the budget to see it work."
            )

    if base:
        left, right = st.columns(2)
        with left:
            render_run(f"TORQ (budget {run_budget:,})", torq)
        with right:
            render_run("Baseline (no budget)", base)
        render_comparison(torq, base, run_budget)
    else:
        render_run(f"TORQ (budget {run_budget:,})", torq)

    with st.expander("Chunk inspector — what survived and what was dropped"):
        st.dataframe(chunk_table(torq), hide_index=True)
        st.caption("Rerank score is only kept for chunks that were selected.")

    with st.expander("Exact context sent to the LLM (TORQ)"):
        st.text(torq["state"]["final_context"])

with st.expander("How it works"):
    st.markdown(
        "1. **Retrieve** top-k chunks with FAISS (fast, coarse bi-encoder).\n"
        "2. **Budget check** counts tokens; if within budget, skip compression.\n"
        "3. **Compress**: a cross-encoder reranks chunks, then the best ones are packed until the budget is full.\n"
        "4. **Reason**: the LLM answers from that context only.\n"
        "5. **Evaluate**: an LLM judge scores the answer; low scores loop back (bounded retries)."
    )