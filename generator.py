"""
generator.py — Assignment 4: Track A Text RAG

Public API:
    build_prompt(query, results) -> str
    generate(query, results) -> str
    format_sources(results) -> str
"""

from openai import OpenAI
from config import UTSA_API_KEY, UTSA_BASE_URL, GENERATOR_MODEL, MAX_TOKENS

client_llm = OpenAI(
    api_key=UTSA_API_KEY,
    base_url=UTSA_BASE_URL,
)

SYSTEM_PROMPT = (
    "You are a precise, factual assistant. "
    "Answer ONLY using the numbered context passages provided. "
    "If the context does not contain enough information to answer, "
    "say exactly: 'I do not know based on the provided context.' "
    "Always end your answer with a 'Sources:' section that lists "
    "every passage number you used, its title, and its URL."
)


def build_prompt(query: str, results: dict) -> str:
    """
    Assemble a grounded prompt from the query and Chroma result dict.
    Each passage is numbered and includes title + URL for citation.
    """
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    sims = results.get("similarities", [[0] * len(docs)])[0]

    context_blocks = []
    for i, (doc, meta, sim) in enumerate(zip(docs, metas, sims), 1):
        title = meta.get("title", "Unknown")
        url = meta.get("url", meta.get("source", ""))
        context_blocks.append(
            f"[{i}] title: {title} | url: {url} | similarity: {sim}\n{doc}"
        )

    context = "\n\n".join(context_blocks)

    return (
        f"Context passages:\n\n{context}\n\n"
        f"Question: {query}\n\n"
        f"Answer (use only the context above, cite sources by number, title, and url):"
    )


def generate(query: str, results: dict) -> str:
    """Call the UTSA Llama API and return the grounded answer."""
    prompt = build_prompt(query, results)
    try:
        response = client_llm.chat.completions.create(
            model=GENERATOR_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=MAX_TOKENS,
            temperature=0.1,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        return f"[Generator error: {exc}]"


def format_sources(results: dict) -> str:
    """Return a readable string listing all retrieved sources."""
    lines = []
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    sims = results.get("similarities", [[0] * len(docs)])[0]
    for i, (meta, sim) in enumerate(zip(metas, sims), 1):
        title = meta.get("title", "Unknown")
        url = meta.get("url", meta.get("source", ""))
        src_type = "custom" if "local://" in url else "wiki"
        lines.append(f"  [{i}] {title} | {url} | sim={sim} | type={src_type}")
    return "\n".join(lines)
