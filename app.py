"""
app.py  —  TORQ chat frontend (Streamlit)

Run from the project root:
    streamlit run app.py

A chat interface over the indexed documents. After every answer it shows a
detailed analysis: how much context was cut, which chunks survived, what each
pipeline step decided and how long it took, and (optionally) how the answer
compares with a no-budget baseline.

Each question is answered independently (retrieval-based, no chat memory).
"""

import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# Must be the first Streamlit call.
st.set_page_config(page_title="TORQ Chat", page_icon="⚙️", layout="wide")

# API key: .env locally, Streamlit secrets when deployed. Set BEFORE importing
# src.* because src/config.py reads the environment at import time.
load_dotenv()
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass  # no secrets file locally; .env covers it

from src.config import INDEX_DIR, RECURSION_LIMIT, QUALITY_THRESHOLD  # noqa: E402
from src.graph.state import get_initial_state  # noqa: E402
from src.utils.token_counter import count_tokens  # noqa: E402

BASELINE_BUDGET = 10**9  # effectively unlimited -> compression never fires
INDEX_FILE = Path(INDEX_DIR) / "faiss_index.bin"

DEFAULT_SAMPLES = [
    "What is the funding structure under PMGSY?",
    "Who is responsible for road maintenance after construction?",
    "What is the role of the State Rural Roads Development Agency?",
    "How is quality control carried out during construction?",
]

CSS = """
<style>
.torq-hero h1 {margin: 0; font-size: 2.1rem;}
.torq-hero p {margin: .25rem 0 1rem; opacity: .75;}
.torq-banner {padding: .85rem 1.1rem; border-radius: 12px; margin: .2rem 0 .9rem;
  border: 1px solid rgba(46, 204, 113, .45);
  background: linear-gradient(90deg, rgba(46, 204, 113, .16), rgba(46, 204, 113, 0));}
.torq-banner.neutral {border-color: rgba(128, 128, 128, .4); background: rgba(128, 128, 128, .08);}
.torq-banner.warn {border-color: rgba(241, 196, 15, .55); background: rgba(241, 196, 15, .10);}
.torq-banner .big {font-size: 1.2rem; font-weight: 700;}
.torq-banner .sub {opacity: .8; font-size: .9rem;}
.torq-tag {display: inline-block; padding: 1px 10px; border-radius: 999px; font-size: .78rem;
  font-weight: 600; border: 1px solid rgba(128, 128, 128, .45);}
.torq-tag.kept {color: #2ecc71; border-color: #2ecc71;}
.torq-tag.dropped {color: #e74c3c; border-color: #e74c3c;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ pipeline helpers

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
    if path.exists():
        lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines:
            return lines[:4]
    return DEFAULT_SAMPLES


def merge_update(state: dict, update: dict) -> None:
    """graph.stream() yields per-node updates, not full state; rebuild the state here."""
    for key, value in update.items():
        if key == "metrics_log":  # append-reducer field in the graph
            state[key] = state.get(key, []) + value
        else:
            state[key] = value


def summarize(state: dict, latency: float, timings: list) -> dict:
    compressed = bool(state.get("compression_applied") and state.get("compressed_chunks"))
    kept = state["compressed_chunks"] if compressed else state["retrieved_chunks"]
    kept_ids = {c["chunk_id"] for c in kept}
    rerank = {c["chunk_id"]: c.get("relevance_score") for c in state.get("compressed_chunks", [])}

    chunks = []
    for rank, c in enumerate(state["retrieved_chunks"], 1):
        chunks.append({
            "rank": rank,
            "label": f"#{rank:02d}",
            "chunk_id": c["chunk_id"],
            "source": c["source_doc"],
            "tokens": count_tokens(c["text"]),
            "kept": c["chunk_id"] in kept_ids,
            "distance": c.get("retrieval_distance"),
            "rerank": rerank.get(c["chunk_id"]),
            "text": c["text"],
        })

    return {
        "answer": state["answer"],
        "quality": state["quality_score"],
        "retries": state["retry_count"],
        "latency": latency,
        "timings": timings,
        "chunks": chunks,
        "chunks_total": len(chunks),
        "chunks_kept": sum(c["kept"] for c in chunks),
        "tokens_retrieved": sum(c["tokens"] for c in chunks),
        "tokens_used": sum(c["tokens"] for c in chunks if c["kept"]),
        "compressed": compressed,
        "compression_attempted": bool(state.get("compression_applied")),
        "final_context": state["final_context"],
    }


def run_graph(graph, query: str, budget: int, max_retries: int, status, label: str) -> dict:
    init = get_initial_state(query=query, token_budget=budget, max_retries=max_retries)
    state, timings = dict(init), []
    start = last = time.perf_counter()
    for step in graph.stream(init, config={"recursion_limit": RECURSION_LIMIT}):
        for node, update in step.items():
            now = time.perf_counter()
            timings.append((node, now - last))
            last = now
            status.write(f"{label}: ✓ {node} ({timings[-1][1]:.1f}s)")
            merge_update(state, update)
    return summarize(state, time.perf_counter() - start, timings)


# ------------------------------------------------------------------ rendering

def render_banner(r: dict, budget: int) -> None:
    if r["compressed"]:
        saved = r["tokens_retrieved"] - r["tokens_used"]
        pct = 100 * saved / r["tokens_retrieved"] if r["tokens_retrieved"] else 0
        st.markdown(
            f'<div class="torq-banner"><div class="big">Context reduced '
            f'{r["tokens_retrieved"]:,} → {r["tokens_used"]:,} tokens (−{pct:.0f}%)</div>'
            f'<div class="sub">{r["chunks_total"]} chunks retrieved → {r["chunks_kept"]} kept · '
            f'{saved:,} tokens saved · budget {budget:,}</div></div>',
            unsafe_allow_html=True,
        )
    elif r["compression_attempted"]:
        st.markdown(
            '<div class="torq-banner warn"><div class="big">Budget too tight</div>'
            '<div class="sub">No single chunk fit under the budget, so the full retrieval was used. '
            'Raise the budget.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="torq-banner neutral"><div class="big">Nothing to cut</div>'
            f'<div class="sub">Retrieval returned {r["tokens_retrieved"]:,} tokens, which already fits the '
            f'{budget:,}-token budget, so compression was skipped. Lower the budget to see it work.</div></div>',
            unsafe_allow_html=True,
        )


def render_metrics(r: dict) -> None:
    saved = r["tokens_retrieved"] - r["tokens_used"]
    cols = st.columns(5)
    with cols[0].container(border=True):
        st.metric("Tokens sent to LLM", f"{r['tokens_used']:,}",
                  delta=f"-{saved:,} vs retrieved" if saved else None, delta_color="inverse")
    with cols[1].container(border=True):
        st.metric("Chunks kept", f"{r['chunks_kept']} / {r['chunks_total']}")
    with cols[2].container(border=True):
        st.metric("Quality (LLM judge)", f"{r['quality']:.2f}")
    with cols[3].container(border=True):
        st.metric("Latency", f"{r['latency']:.1f}s")
    with cols[4].container(border=True):
        st.metric("Retries", r["retries"])


def render_tokens_tab(r: dict, budget: int) -> None:
    used_frac = min(r["tokens_used"] / budget, 1.0) if budget else 0.0
    st.progress(used_frac, text=f"{r['tokens_used']:,} of {budget:,} budget tokens used ({used_frac:.0%})")
    df = pd.DataFrame(
        {"tokens": [r["tokens_retrieved"], r["tokens_used"], budget]},
        index=["Retrieved (all chunks)", "Sent to LLM", "Budget limit"],
    )
    st.bar_chart(df)
    st.caption("Without TORQ, everything retrieved would be sent. TORQ keeps only what fits the budget.")


def render_chunks_tab(r: dict, msg_id: int) -> None:
    chunks = r["chunks"]
    chart = pd.DataFrame(
        {
            "Kept": [c["tokens"] if c["kept"] else 0 for c in chunks],
            "Dropped": [0 if c["kept"] else c["tokens"] for c in chunks],
        },
        index=[c["label"] for c in chunks],
    )
    st.markdown("**Tokens per chunk, in FAISS retrieval order** (green = kept, red = dropped)")
    st.bar_chart(chart, color=["#2ecc71", "#e74c3c"])

    table = pd.DataFrame([{
        "kept": "✓" if c["kept"] else "✗",
        "rank": c["rank"],
        "chunk": c["chunk_id"],
        "tokens": c["tokens"],
        "FAISS distance": round(c["distance"], 3) if c["distance"] is not None else None,
        "rerank score": round(c["rerank"], 3) if c["rerank"] is not None else None,
        "preview": c["text"][:110].replace("\n", " ") + "…",
    } for c in chunks])
    st.dataframe(table, hide_index=True)
    st.caption("Rerank score is stored only for chunks that were selected. Lower FAISS distance = closer match.")

    pick = st.selectbox("Read a chunk", [c["label"] + ("  ✓ kept" if c["kept"] else "  ✗ dropped") for c in chunks],
                        key=f"inspect_{msg_id}")
    chosen = chunks[[c["label"] + ("  ✓ kept" if c["kept"] else "  ✗ dropped") for c in chunks].index(pick)]
    tag = "kept" if chosen["kept"] else "dropped"
    st.markdown(
        f'<span class="torq-tag {tag}">{tag.upper()}</span> &nbsp; {chosen["source"]} · '
        f'{chosen["tokens"]} tokens',
        unsafe_allow_html=True,
    )
    st.text(chosen["text"])


def render_pipeline_tab(r: dict, budget: int) -> None:
    over = r["tokens_retrieved"] > budget
    passed = r["quality"] >= QUALITY_THRESHOLD
    steps = [
        f"**Retrieve** — FAISS returned {r['chunks_total']} chunks ({r['tokens_retrieved']:,} tokens).",
        f"**Budget check** — {r['tokens_retrieved']:,} tokens vs {budget:,} budget → "
        + ("over budget, routed to compression." if over else "within budget, compression skipped."),
    ]
    if r["compression_attempted"]:
        steps.append(
            f"**Compress** — cross-encoder reranked every chunk, then kept the best {r['chunks_kept']} "
            f"that fit ({r['tokens_used']:,} tokens) and dropped {r['chunks_total'] - r['chunks_kept']}."
        )
    steps.append("**Assemble** — kept chunks joined into one context, each tagged with its source.")
    steps.append("**Reason** — the LLM answered from that context only.")
    steps.append(
        f"**Evaluate** — judge scored {r['quality']:.2f} (pass ≥ {QUALITY_THRESHOLD}) → "
        + ("passed." if passed else "below threshold.")
        + (f" Retried {r['retries']} time(s)." if r["retries"] else "")
    )
    st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)))

    timing = pd.DataFrame(r["timings"], columns=["node", "seconds"]).groupby("node", sort=False).sum()
    st.markdown("**Time per node (seconds)**")
    st.bar_chart(timing)


def render_baseline_tab(r: dict, base: dict) -> None:
    if not base:
        st.info("Turn on “Compare with baseline” in the sidebar to see TORQ vs sending everything. "
                "It doubles the API calls per question.")
        return
    savings = 100 * (1 - r["tokens_used"] / base["tokens_used"]) if base["tokens_used"] else 0.0
    retention = 100 * r["quality"] / base["quality"] if base["quality"] else 0.0
    latency = 100 * (r["latency"] - base["latency"]) / base["latency"] if base["latency"] else 0.0
    a, b, c = st.columns(3)
    a.metric("Tokens saved vs baseline", f"{savings:.0f}%")
    b.metric("Quality retained", f"{retention:.0f}%")
    c.metric("Latency change", f"{latency:+.0f}%")

    left, right = st.columns(2)
    with left:
        st.markdown(f"**TORQ answer** · {r['tokens_used']:,} tokens")
        st.write(r["answer"])
    with right:
        st.markdown(f"**Baseline answer** · {base['tokens_used']:,} tokens")
        st.write(base["answer"])
    st.caption("One question is an anecdote, and latency varies with the LLM API. "
               "Multi-query numbers are in results/comparison.csv.")


def render_assistant(msg: dict, msg_id: int, expanded: bool) -> None:
    if msg.get("error"):
        st.error(f"Run failed: {msg['error']}")
        return

    r, base, budget = msg["result"], msg["base"], msg["budget"]
    st.markdown(r["answer"])

    sources = sorted({c["source"] for c in r["chunks"] if c["kept"]})
    if sources:
        st.caption("Sources: " + " · ".join(sources))

    with st.expander("📊 Detailed analysis", expanded=expanded):
        render_banner(r, budget)
        render_metrics(r)
        tabs = st.tabs(["Token reduction", "Chunks", "Pipeline", "Baseline compare", "Context sent"])
        with tabs[0]:
            render_tokens_tab(r, budget)
        with tabs[1]:
            render_chunks_tab(r, msg_id)
        with tabs[2]:
            render_pipeline_tab(r, budget)
        with tabs[3]:
            render_baseline_tab(r, base)
        with tabs[4]:
            st.caption(f"Exactly what the LLM received ({r['tokens_used']:,} tokens).")
            st.text(r["final_context"])


# ------------------------------------------------------------------ page

st.markdown(
    '<div class="torq-hero"><h1>⚙️ TORQ</h1>'
    "<p>Token Optimization &amp; Retrieval Quality — ask a question and see exactly how much context "
    "TORQ cut before the LLM answered.</p></div>",
    unsafe_allow_html=True,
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

if "messages" not in st.session_state:
    st.session_state["messages"] = []
messages = st.session_state["messages"]

with st.sidebar:
    st.header("⚙️ Settings")
    budget = st.slider("Token budget", min_value=250, max_value=6000, value=1000, step=250)
    max_retries = st.slider("Max quality retries", 0, 3, 2)
    compare = st.toggle("Compare with baseline (2× API calls)", value=False)
    st.caption("Lower the budget to force more compression. Each question is answered independently, "
               "with no memory of earlier turns.")
    if st.button("🗑️ Clear chat"):
        st.session_state["messages"] = []
        st.rerun()

    answered = [m for m in messages if m.get("result")]
    if answered:
        total = sum(m["result"]["tokens_retrieved"] for m in answered)
        saved = sum(m["result"]["tokens_retrieved"] - m["result"]["tokens_used"] for m in answered)
        st.divider()
        st.subheader("Session")
        st.metric("Questions answered", len(answered))
        st.metric("Tokens saved", f"{saved:,}", f"{100 * saved / total:.0f}% of retrieved" if total else None)

prompt = st.chat_input("Ask a question about the indexed documents…")
if not prompt and "queued" in st.session_state:
    prompt = st.session_state.pop("queued")

# Conversation history
for i, m in enumerate(messages):
    if m["role"] == "user":
        with st.chat_message("user"):
            st.markdown(m["content"])
    else:
        with st.chat_message("assistant", avatar="⚙️"):
            render_assistant(m, i, expanded=(i == len(messages) - 1 and not prompt))

# Empty state: greeting + clickable sample questions
if not messages and not prompt:
    with st.chat_message("assistant", avatar="⚙️"):
        st.markdown(
            "Hi! I answer questions from the indexed policy documents. After every answer I show how much "
            "context I cut, which chunks survived, what each pipeline step decided, and how it compares "
            "with sending everything. Try one of these, or type your own:"
        )
        for n, q in enumerate(load_samples()):
            if st.button(q, key=f"sample_{n}"):
                st.session_state["queued"] = q
                st.rerun()

# Handle a new question
if prompt:
    messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="⚙️"):
        try:
            graph = load_system()
            with st.status("Running TORQ pipeline…", expanded=True) as status:
                torq = run_graph(graph, prompt, budget, max_retries, status, "TORQ")
                base = run_graph(graph, prompt, BASELINE_BUDGET, max_retries, status, "Baseline") if compare else None
                status.update(label="Done", state="complete", expanded=False)
            msg = {"role": "assistant", "result": torq, "base": base, "budget": budget}
            messages.append(msg)
            render_assistant(msg, len(messages) - 1, expanded=True)
        except Exception as e:  # most likely an API error or rate limit
            messages.append({"role": "assistant", "error": str(e)})
            st.error(f"Run failed: {e}")