"""
app.py - TORQ chat frontend (Streamlit)
Token Optimization and Retrieval Quality
"""

import html
import os
import re
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Must be the first Streamlit call
st.set_page_config(
    page_title="TORQ | Token Optimization and Retrieval Quality",
    layout="centered",
    initial_sidebar_state="collapsed",
)

load_dotenv()
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

from src.config import INDEX_DIR, RECURSION_LIMIT, QUALITY_THRESHOLD
from src.graph.state import get_initial_state
from src.utils.token_counter import count_tokens

BASELINE_BUDGET = 10**9
INDEX_FILE = Path(INDEX_DIR) / "faiss_index.bin"

esc = html.escape

# ---------------------------------------------------------------- styling

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Figtree:wght@400;500;600&display=swap');

:root {
    --ink: #0F1423;
    --ink-2: #182036;
    --text: #EAEEF7;
    --muted: #98A2BA;
    --glass: rgba(255, 255, 255, 0.055);
    --glass-strong: rgba(255, 255, 255, 0.09);
    --edge: rgba(255, 255, 255, 0.13);
    --indigo: #6C7BFF;
    --cyan: #4CC3D3;
    --violet: #9A7BEA;
    --good: #5FD0A0;
    --warn: #E9B35E;
}

/* ---- page ---- */
.stApp {
    background: var(--ink);
    color: var(--text);
    font-family: 'Figtree', system-ui, sans-serif;
}
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    background:
        radial-gradient(520px 420px at 12% 8%, rgba(108, 123, 255, 0.32), transparent 70%),
        radial-gradient(560px 460px at 92% 28%, rgba(76, 195, 211, 0.20), transparent 70%),
        radial-gradient(640px 520px at 40% 100%, rgba(154, 123, 234, 0.24), transparent 70%);
}
[data-testid="stDecoration"] { display: none; }
[data-testid="stHeader"], #MainMenu, footer { background: transparent; visibility: hidden; }
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] { display: none; }
.block-container { max-width: 860px; padding-top: 1.6rem; padding-bottom: 9rem; position: relative; z-index: 1; }

.stApp, .stApp p, .stApp li, .stApp label { font-family: 'Figtree', system-ui, sans-serif; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4 { color: var(--text); }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { line-height: 1.7; font-size: 1.02rem; }
[data-testid="stMarkdownContainer"] code { background: rgba(255,255,255,0.09); color: #CFE3FF; border-radius: 6px; padding: 0.1rem 0.35rem; }
[data-testid="stMarkdownContainer"] a { color: var(--cyan); }

/* ---- project header ---- */
.torq-hero { padding: 1.2rem 0 2.4rem 0; }
.torq-hero.compact { padding: 0.2rem 0 1.4rem 0; }
.torq-hero .torq-title {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-weight: 800;
    font-size: clamp(6rem, 24vw, 13.5rem);
    line-height: 0.82;
    letter-spacing: -0.055em;
    color: #FFFFFF;
    margin: 0;
    padding: 0;
    text-shadow: 0 10px 60px rgba(108, 123, 255, 0.35);
}
.torq-hero.compact .torq-title { font-size: clamp(3.6rem, 10vw, 5.6rem); }
.torq-hero .torq-full {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-weight: 700;
    font-size: clamp(1.5rem, 4.6vw, 2.5rem);
    line-height: 1.12;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    margin: 1.3rem 0 0.9rem 0;
}
.torq-hero.compact .torq-full { font-size: 1.25rem; margin: 0.6rem 0 0.4rem 0; }
.torq-hero p.torq-lead { color: var(--muted); max-width: 38rem; font-size: 1.08rem; line-height: 1.65; margin: 0; }
.torq-hero.compact p.torq-lead { display: none; }

.torq-facts {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    margin-top: 2rem;
    background: var(--glass);
    border: 1px solid var(--edge);
    border-radius: 20px;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.10);
}
.torq-facts > div { padding: 1.05rem 1.25rem; color: var(--muted); font-size: 0.95rem; line-height: 1.5; }
.torq-facts > div + div { border-left: 1px solid var(--edge); }
.torq-facts b { display: block; color: var(--text); font-weight: 600; margin-bottom: 0.2rem; font-size: 1rem; }
.torq-hero.compact .torq-facts { display: none; }
@media (max-width: 640px) {
    .torq-facts { grid-template-columns: 1fr; }
    .torq-facts > div + div { border-left: none; border-top: 1px solid var(--edge); }
}

.torq-facts {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0;
    margin-top: 1.8rem;
    background: var(--glass);
    border: 1px solid var(--edge);
    border-radius: 20px;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.10);
}
.torq-facts > div { padding: 1.05rem 1.25rem; color: var(--muted); font-size: 0.95rem; line-height: 1.5; }
.torq-facts > div + div { border-left: 1px solid var(--edge); }
.torq-facts b { display: block; color: var(--text); font-weight: 600; margin-bottom: 0.2rem; font-size: 1rem; }
.torq-hero.compact .torq-facts { display: none; }
@media (max-width: 640px) {
    .torq-facts { grid-template-columns: 1fr; }
    .torq-facts > div + div { border-left: none; border-top: 1px solid var(--edge); }
}

/* ---- buttons and popover ---- */
.stButton > button, [data-testid="stPopover"] > button, [data-testid="stPopoverButton"] {
    background: var(--glass-strong);
    color: var(--text);
    border: 1px solid var(--edge);
    border-radius: 999px;
    padding: 0.4rem 1.2rem;
    font-weight: 600;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    transition: background 0.15s ease, border-color 0.15s ease;
}
.stButton > button:hover, [data-testid="stPopover"] > button:hover { background: rgba(255,255,255,0.15); border-color: rgba(255,255,255,0.28); color: #fff; }
[data-testid="stPopoverBody"] {
    background: rgba(24, 32, 54, 0.88);
    border: 1px solid var(--edge);
    border-radius: 18px;
    backdrop-filter: blur(24px);
    -webkit-backdrop-filter: blur(24px);
}
[data-testid="stPopoverBody"] label, [data-testid="stPopoverBody"] p { color: var(--text); }

/* ---- chat messages ---- */
[data-testid="stChatMessage"] { background: transparent; padding: 0.35rem 0; gap: 0; }
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] { display: none; }

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse;
    width: fit-content;
    max-width: 82%;
    margin-left: auto;
    background: linear-gradient(135deg, rgba(108,123,255,0.34), rgba(154,123,234,0.26));
    border: 1px solid rgba(160, 172, 255, 0.35);
    border-radius: 20px 20px 6px 20px;
    padding: 0.55rem 1.1rem;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    box-shadow: 0 8px 28px rgba(0,0,0,0.25), inset 0 1px 0 rgba(255,255,255,0.14);
    margin-bottom: 0.8rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background: var(--glass);
    border: 1px solid var(--edge);
    border-radius: 20px 20px 20px 6px;
    padding: 1rem 1.3rem;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    box-shadow: 0 10px 40px rgba(0,0,0,0.28), inset 0 1px 0 rgba(255,255,255,0.09);
    margin-bottom: 1.2rem;
}

/* ---- typing indicator ---- */
.typing { display: flex; align-items: center; gap: 0.7rem; color: var(--muted); font-size: 0.95rem; }
.typing .dots { display: inline-flex; gap: 5px; }
.typing .dots span {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--indigo);
    animation: blink 1.2s infinite ease-in-out;
}
.typing .dots span:nth-child(2) { animation-delay: 0.18s; background: var(--violet); }
.typing .dots span:nth-child(3) { animation-delay: 0.36s; background: var(--cyan); }
@keyframes blink { 0%, 80%, 100% { opacity: 0.25; transform: translateY(0); } 40% { opacity: 1; transform: translateY(-3px); } }
@media (prefers-reduced-motion: reduce) { .typing .dots span { animation: none; opacity: 0.8; } }

/* ---- chat input ---- */
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: transparent; }
[data-testid="stBottomBlockContainer"] { max-width: 860px; padding-bottom: 1.6rem; }
[data-testid="stChatInput"] {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid var(--edge);
    border-radius: 22px;
    backdrop-filter: blur(24px);
    -webkit-backdrop-filter: blur(24px);
    box-shadow: 0 14px 50px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.12);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stChatInput"]:focus-within {
    border-color: rgba(140, 155, 255, 0.7);
    box-shadow: 0 14px 50px rgba(0, 0, 0, 0.4), 0 0 0 3px rgba(108, 123, 255, 0.22);
}
[data-testid="stChatInput"] div, [data-testid="stChatInput"] textarea { background: transparent !important; box-shadow: none !important; border: none !important; color: var(--text); }
[data-testid="stChatInput"] textarea { font-family: 'Figtree', sans-serif; font-size: 1.02rem; caret-color: var(--cyan); }
[data-testid="stChatInput"] textarea::placeholder { color: var(--muted); }
[data-testid="stChatInput"] button { background: var(--indigo); color: #fff; border-radius: 14px; }

/* ---- expander and tabs ---- */
[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid var(--edge);
    border-radius: 16px;
    margin-top: 0.9rem;
}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p { color: var(--text); font-weight: 600; }
button[data-baseweb="tab"] { color: var(--muted); }
button[data-baseweb="tab"][aria-selected="true"] { color: #fff; }
[data-baseweb="tab-highlight"] { background-color: var(--indigo); }
[data-baseweb="tab-border"] { background-color: var(--edge); }

/* ---- analysis blocks ---- */
.sources { margin-top: 0.7rem; display: flex; flex-wrap: wrap; gap: 0.4rem; align-items: center; color: var(--muted); font-size: 0.9rem; }
.pill { background: var(--glass-strong); border: 1px solid var(--edge); border-radius: 999px; padding: 0.15rem 0.75rem; color: var(--text); font-size: 0.85rem; }

.verdict {
    background: var(--glass);
    border: 1px solid var(--edge);
    border-left: 3px solid var(--cyan);
    border-radius: 14px;
    padding: 0.9rem 1.1rem;
    color: var(--text);
    line-height: 1.6;
    margin-bottom: 1rem;
}
.verdict.warn { border-left-color: var(--warn); }
.verdict p { margin: 0 0 0.4rem 0; }
.verdict p:last-child { margin: 0; }

.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.7rem; margin-bottom: 1.1rem; }
.tile { background: var(--glass); border: 1px solid var(--edge); border-radius: 14px; padding: 0.8rem 0.95rem; }
.tile .k { color: var(--muted); font-size: 0.82rem; }
.tile .v { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.65rem; font-weight: 700; color: #fff; line-height: 1.2; margin: 0.15rem 0; }
.tile .h { color: var(--muted); font-size: 0.8rem; line-height: 1.35; }
@media (max-width: 700px) { .tiles { grid-template-columns: repeat(2, 1fr); } }

.note { color: var(--muted); font-size: 0.9rem; line-height: 1.55; margin: 0 0 0.9rem 0; }

.passage { background: var(--glass); border: 1px solid var(--edge); border-radius: 14px; margin-bottom: 0.55rem; overflow: hidden; }
.passage summary { list-style: none; cursor: pointer; padding: 0.7rem 0.95rem; display: flex; flex-wrap: wrap; gap: 0.35rem 0.8rem; align-items: center; }
.passage summary::-webkit-details-marker { display: none; }
.passage summary:hover { background: rgba(255,255,255,0.04); }
.tag { border-radius: 999px; padding: 0.1rem 0.65rem; font-size: 0.78rem; font-weight: 600; }
.tag.used { background: rgba(95, 208, 160, 0.16); color: var(--good); border: 1px solid rgba(95, 208, 160, 0.35); }
.tag.out { background: rgba(255,255,255,0.06); color: var(--muted); border: 1px solid var(--edge); }
.p-src { color: var(--text); font-weight: 600; font-size: 0.95rem; }
.p-meta { color: var(--muted); font-size: 0.82rem; margin-left: auto; }
.p-body { padding: 0.2rem 1rem 1rem 1rem; color: #CBD3E6; font-size: 0.92rem; line-height: 1.65; white-space: pre-wrap; border-top: 1px solid var(--edge); }

.timeline { position: relative; margin: 0 0 1.2rem 0.4rem; padding-left: 1.4rem; border-left: 2px solid var(--edge); }
.step { position: relative; padding: 0 0 0.95rem 0; }
.step:last-child { padding-bottom: 0; }
.step::before { content: ""; position: absolute; left: -1.95rem; top: 0.3rem; width: 11px; height: 11px; border-radius: 50%; background: var(--indigo); box-shadow: 0 0 0 4px rgba(108,123,255,0.2); }
.step.skip::before { background: var(--muted); box-shadow: none; }
.step b { color: var(--text); font-weight: 600; }
.step span { display: block; color: var(--muted); font-size: 0.92rem; line-height: 1.5; }

.bars .row { display: grid; grid-template-columns: 9rem 1fr 4rem; gap: 0.7rem; align-items: center; margin-bottom: 0.45rem; font-size: 0.88rem; color: var(--muted); }
.bars .track { background: rgba(255,255,255,0.07); border-radius: 999px; height: 8px; overflow: hidden; }
.bars .fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--indigo), var(--cyan)); }
.bars .row span:last-child { text-align: right; color: var(--text); }

.meter { background: rgba(255,255,255,0.07); border-radius: 999px; height: 10px; overflow: hidden; margin: 0.3rem 0 0.4rem 0; }
.meter .fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--indigo), var(--violet)); }
.ctx { background: rgba(8, 12, 24, 0.55); border: 1px solid var(--edge); border-radius: 14px; padding: 1rem; max-height: 380px; overflow: auto; white-space: pre-wrap; color: #CBD3E6; font-size: 0.9rem; line-height: 1.65; margin-top: 0.8rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- pipeline helpers

@st.cache_resource(show_spinner="Loading models and index")
def load_system():
    from src.graph.build_graph import app
    from src.graph.nodes.retrieval_node import _load_resources
    from src.models.reranker import _load_reranker

    _load_resources()
    _load_reranker()
    return app


def merge_update(state: dict, update: dict) -> None:
    for key, value in update.items():
        if key == "metrics_log":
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


def run_graph(graph, query: str, budget: int, max_retries: int, on_step, label: str) -> dict:
    init = get_initial_state(query=query, token_budget=budget, max_retries=max_retries)
    state, timings = dict(init), []
    start = last = time.perf_counter()
    for step in graph.stream(init, config={"recursion_limit": RECURSION_LIMIT}):
        for node, update in step.items():
            now = time.perf_counter()
            timings.append((node, now - last))
            last = now
            on_step(label, node)
            merge_update(state, update)
    return summarize(state, time.perf_counter() - start, timings)


def pretty(node: str) -> str:
    return node.replace("_node", "").replace("_", " ").strip().capitalize()


def type_out(text: str):
    """Yield the answer word by word so it types out like a chat reply."""
    parts = re.split(r"(\s+)", text)
    delay = min(0.02, 2.5 / max(len(parts), 1))
    for part in parts:
        yield part
        time.sleep(delay)


def typing_html(text: str) -> str:
    return f'<div class="typing"><div class="dots"><span></span><span></span><span></span></div><div>{esc(text)}</div></div>'


# ---------------------------------------------------------------- rendering

def tile(label: str, value: str, hint: str) -> str:
    return f'<div class="tile"><div class="k">{esc(label)}</div><div class="v">{esc(value)}</div><div class="h">{esc(hint)}</div></div>'


def render_verdict(r: dict, budget: int) -> None:
    saved = r["tokens_retrieved"] - r["tokens_used"]
    pct = 100 * saved / r["tokens_retrieved"] if r["tokens_retrieved"] else 0
    passed = r["quality"] >= QUALITY_THRESHOLD
    warn = ""

    if r["compressed"]:
        first = (
            f"TORQ found {r['chunks_total']} passages ({r['tokens_retrieved']:,} tokens) and kept the "
            f"{r['chunks_kept']} most relevant. The model read {r['tokens_used']:,} tokens, "
            f"{pct:.0f}% less, inside your {budget:,}-token budget."
        )
    elif r["compression_attempted"]:
        warn = " warn"
        first = (
            "The budget was too small for any single passage to fit, so TORQ sent everything it retrieved. "
            "Raise the token budget in Settings to see compression."
        )
    else:
        first = (
            f"All {r['chunks_total']} passages ({r['tokens_retrieved']:,} tokens) already fit inside your "
            f"{budget:,}-token budget, so nothing was removed."
        )

    verdict = "met" if passed else "fell short of"
    second = f"The answer scored {r['quality']:.2f} on the quality check and {verdict} the pass mark of {QUALITY_THRESHOLD}."
    if r["retries"]:
        second += f" It took {r['retries']} {'retry' if r['retries'] == 1 else 'retries'} to get there."

    st.markdown(f'<div class="verdict{warn}"><p>{esc(first)}</p><p>{esc(second)}</p></div>', unsafe_allow_html=True)


def render_tiles(r: dict) -> None:
    saved = r["tokens_retrieved"] - r["tokens_used"]
    st.markdown(
        '<div class="tiles">'
        + tile("Tokens sent to the model", f"{r['tokens_used']:,}", f"{saved:,} fewer than retrieved" if saved else "same as retrieved")
        + tile("Passages used", f"{r['chunks_kept']} of {r['chunks_total']}", "the rest were left out")
        + tile("Answer quality", f"{r['quality']:.2f}", f"pass mark {QUALITY_THRESHOLD}")
        + tile("Response time", f"{r['latency']:.1f}s", "from question to answer")
        + "</div>",
        unsafe_allow_html=True,
    )


def render_passages(r: dict) -> None:
    st.markdown(
        '<p class="note">Passages are the pieces of your documents that were pulled in for this question. '
        'Distance shows how far a passage sits from your question in search (lower is closer). '
        'Relevance is the reranker\'s score (higher is better). Open any passage to read it.</p>',
        unsafe_allow_html=True,
    )
    ordered = sorted(r["chunks"], key=lambda c: (not c["kept"], c["rank"]))
    rows = []
    for c in ordered:
        dist = f"{c['distance']:.3f}" if c["distance"] is not None else "n/a"
        rel = f"{c['rerank']:.3f}" if c["rerank"] is not None else "n/a"
        tag = '<span class="tag used">Used</span>' if c["kept"] else '<span class="tag out">Left out</span>'
        rows.append(
            f'<details class="passage"><summary>{tag}<span class="p-src">{esc(str(c["source"]))}</span>'
            f'<span class="p-meta">{c["tokens"]} tokens, distance {dist}, relevance {rel}</span></summary>'
            f'<div class="p-body">{esc(c["text"])}</div></details>'
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def render_process(r: dict, budget: int) -> None:
    over = r["tokens_retrieved"] > budget
    passed = r["quality"] >= QUALITY_THRESHOLD
    steps = [
        ("Retrieve", f"Searched your documents and pulled in {r['chunks_total']} passages ({r['tokens_retrieved']:,} tokens).", False),
        ("Check the budget", f"The passages were {'over' if over else 'within'} the {budget:,}-token budget.", False),
    ]
    if r["compression_attempted"]:
        steps.append(("Compress", f"Kept the {r['chunks_kept']} most relevant passages ({r['tokens_used']:,} tokens).", False))
    else:
        steps.append(("Compress", "Not needed, everything already fit.", True))
    steps += [
        ("Assemble", "Joined the chosen passages into one block of context.", False),
        ("Answer", "The language model wrote a reply using only that context.", False),
        (
            "Check quality",
            f"Scored the answer {r['quality']:.2f} against a pass mark of {QUALITY_THRESHOLD}: {'passed' if passed else 'did not pass'}."
            + (f" Retried {r['retries']} time(s)." if r["retries"] else ""),
            False,
        ),
    ]
    html_steps = "".join(
        f'<div class="step{" skip" if skip else ""}"><b>{esc(t)}</b><span>{esc(d)}</span></div>' for t, d, skip in steps
    )
    st.markdown(f'<div class="timeline">{html_steps}</div>', unsafe_allow_html=True)

    totals: dict = {}
    for node, secs in r["timings"]:
        totals[node] = totals.get(node, 0.0) + secs
    if totals:
        top = max(totals.values()) or 1.0
        rows = "".join(
            f'<div class="row"><span>{esc(pretty(n))}</span><div class="track"><div class="fill" style="width:{100 * s / top:.0f}%"></div></div><span>{s:.2f}s</span></div>'
            for n, s in totals.items()
        )
        st.markdown('<p class="note">Where the time went</p><div class="bars">' + rows + "</div>", unsafe_allow_html=True)


def render_context(r: dict, budget: int) -> None:
    used = min(r["tokens_used"] / budget, 1.0) if budget else 0.0
    st.markdown(
        '<p class="note">This is the exact text the language model received, along with your question.</p>'
        f'<div class="meter"><div class="fill" style="width:{used * 100:.0f}%"></div></div>'
        f'<div class="note">{r["tokens_used"]:,} tokens used of a {budget:,}-token budget</div>'
        f'<div class="ctx">{esc(r["final_context"])}</div>',
        unsafe_allow_html=True,
    )


def render_baseline(r: dict, base: dict) -> None:
    if not base:
        st.markdown(
            '<p class="note">Turn on "Compare with baseline" in Settings and ask again. The baseline sends every '
            'retrieved passage with no budget, so you can see what TORQ saves and what it costs in quality.</p>',
            unsafe_allow_html=True,
        )
        return
    savings = 100 * (1 - r["tokens_used"] / base["tokens_used"]) if base["tokens_used"] else 0.0
    retention = 100 * r["quality"] / base["quality"] if base["quality"] else 0.0
    st.markdown(
        '<div class="tiles" style="grid-template-columns:repeat(2,1fr)">'
        + tile("Tokens saved", f"{savings:.0f}%", "compared with sending everything")
        + tile("Quality kept", f"{retention:.0f}%", "TORQ score relative to baseline")
        + "</div>",
        unsafe_allow_html=True,
    )
    left, right = st.columns(2)
    with left:
        st.markdown(f"**TORQ**  \n{r['tokens_used']:,} tokens")
        st.write(r["answer"])
    with right:
        st.markdown(f"**Baseline**  \n{base['tokens_used']:,} tokens")
        st.write(base["answer"])


def render_assistant(msg: dict, expanded: bool, animate: bool = False) -> None:
    if msg.get("error"):
        st.error(msg["error"])
        return

    r, base, budget = msg["result"], msg["base"], msg["budget"]

    if animate:
        st.write_stream(type_out(r["answer"]))
    else:
        st.markdown(r["answer"])

    sources = sorted({c["source"] for c in r["chunks"] if c["kept"]})
    if sources:
        pills = "".join(f'<span class="pill">{esc(str(s))}</span>' for s in sources)
        st.markdown(f'<div class="sources">Based on {pills}</div>', unsafe_allow_html=True)

    with st.expander("How this answer was made", expanded=expanded):
        render_verdict(r, budget)
        render_tiles(r)
        t1, t2, t3, t4 = st.tabs(["Sources", "Process", "Model input", "Compare"])
        with t1:
            render_passages(r)
        with t2:
            render_process(r, budget)
        with t3:
            render_context(r, budget)
        with t4:
            render_baseline(r, base)


# ---------------------------------------------------------------- page layout

if not os.environ.get("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is not set. Add it to your .env file or Streamlit secrets.")
    st.stop()

if not INDEX_FILE.exists():
    st.error(f"FAISS index not found at {INDEX_FILE}. Build it first, see the README.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state["messages"] = []
messages = st.session_state["messages"]

# Settings live in a popover instead of a sidebar
_, settings_col = st.columns([5, 1])
with settings_col:
    with st.popover("Settings", use_container_width=True):
        budget = st.slider("Token budget", 250, 6000, 1000, 250, help="The most context tokens the model may read.")
        max_retries = st.slider("Max retries", 0, 3, 2, help="How many times TORQ may rewrite a low-quality answer.")
        compare = st.toggle("Compare with baseline", value=False, help="Runs the question twice, so it doubles API calls.")

        answered = [m for m in messages if m.get("result")]
        if answered:
            total = sum(m["result"]["tokens_retrieved"] for m in answered)
            saved = sum(m["result"]["tokens_retrieved"] - m["result"]["tokens_used"] for m in answered)
            st.divider()
            st.metric("Questions asked", len(answered))
            st.metric("Tokens saved", f"{saved:,}", f"{100 * saved / total:.0f}%" if total else None)

        if st.button("Clear chat", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

prompt = st.chat_input("Ask about your documents")

# Project front page header
hero_class = "torq-hero compact" if (messages or prompt) else "torq-hero"
st.markdown(
    f'<div class="{hero_class}">'
    '<div class="torq-title">TORQ</div>'
    '<div class="torq-full">Token Optimization and Retrieval Quality</div>'
    '<p class="torq-lead">A retrieval pipeline that reads your documents, keeps only the passages that matter for '
    'each question, and shows you exactly what it saved and why.</p>'
    '<div class="torq-facts">'
    '<div><b>Retrieve</b>Finds the passages in your documents closest to your question.</div>'
    '<div><b>Trim</b>Keeps the best ones that fit your token budget.</div>'
    '<div><b>Verify</b>Scores the answer and retries when it falls short.</div>'
    '</div></div>',
    unsafe_allow_html=True,
)

# History
for i, m in enumerate(messages):
    if m["role"] == "user":
        with st.chat_message("user"):
            st.markdown(m["content"])
    else:
        with st.chat_message("assistant"):
            render_assistant(m, expanded=(i == len(messages) - 1 and not prompt))

# Handle a new question
if prompt:
    messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        holder = st.empty()
        holder.markdown(typing_html("Reading your documents"), unsafe_allow_html=True)

        def on_step(label: str, node: str) -> None:
            prefix = f"{label}: " if compare else ""
            holder.markdown(typing_html(f"{prefix}{pretty(node)} finished"), unsafe_allow_html=True)

        try:
            graph = load_system()
            torq = run_graph(graph, prompt, budget, max_retries, on_step, "TORQ")
            base = run_graph(graph, prompt, BASELINE_BUDGET, max_retries, on_step, "Baseline") if compare else None
            holder.empty()

            msg = {"role": "assistant", "result": torq, "base": base, "budget": budget}
            messages.append(msg)
            render_assistant(msg, expanded=True, animate=True)
        except Exception as e:
            holder.empty()
            messages.append({"role": "assistant", "error": str(e)})
            st.error(str(e))