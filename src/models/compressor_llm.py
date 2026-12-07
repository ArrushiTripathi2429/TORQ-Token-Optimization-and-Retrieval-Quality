"""
src/models/compressor_llm.py

Cheap/fast LLM used to SHRINK text, as opposed to reasoning_llm.py
which generates the final answer. This fills the TODO in
compression_node.py: when greedy chunk selection alone can't fit the
budget (e.g. the single best chunk is bigger than the budget), the
chunk is summarized down instead of being dropped.
"""

from groq import Groq

from src.config import JUDGE_MODEL_NAME, GROQ_API_KEY
from src.utils.token_counter import count_tokens, truncate_to_token_limit

# Reusing the small model; swap for a dedicated one in config.py if needed.
COMPRESSOR_MODEL_NAME = JUDGE_MODEL_NAME

_client = None


def _load_client() -> Groq:
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not set. Add it to your .env file.")
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


PROMPT_TEMPLATE = """Compress the passage below to at most {target_tokens} tokens. \
Keep only the facts relevant to the question. Preserve numbers, names, dates and \
scheme/clause references exactly. Do not add anything that is not in the passage.

Question: {query}

Passage:
{text}

Compressed passage:"""


def compress_text(text: str, query: str, target_tokens: int) -> str:
    """
    Query-aware compression of a single passage to ~target_tokens.
    Hard-truncates as a last resort if the model overshoots, so the
    budget is never violated.
    """
    if count_tokens(text) <= target_tokens:
        return text

    client = _load_client()
    response = client.chat.completions.create(
        model=COMPRESSOR_MODEL_NAME,
        messages=[{
            "role": "user",
            "content": PROMPT_TEMPLATE.format(target_tokens=target_tokens, query=query, text=text),
        }],
        temperature=0.0,
    )
    compressed = response.choices[0].message.content.strip()
    return truncate_to_token_limit(compressed, target_tokens)