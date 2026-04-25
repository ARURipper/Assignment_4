"""
metrics.py — Assignment 4: Track A Text RAG

Evaluation helpers not present in the baseline:
    compute_grounded(answer, results) -> bool
    compute_source_coverage(results) -> dict
    summarise_run(result_rows) -> dict
"""


def compute_grounded(answer: str, results: dict) -> bool:
    """
    More reliable grounding check than simple title-word matching.

    Returns True if the answer:
      - Contains a source citation marker like [1], [2], etc., OR
      - Contains the word 'source' or 'context', AND
      - Is longer than 60 characters (not just 'I do not know')
    """
    if len(answer) < 60:
        return False
    lower = answer.lower()
    if "i do not know" in lower or "does not contain" in lower:
        return False
    has_citation = any(f"[{i}]" in answer for i in range(1, 8))
    has_keyword = "source" in lower or "context" in lower or "according" in lower
    return has_citation or has_keyword


def compute_source_coverage(results: dict) -> dict:
    """
    Analyse which corpus (wiki vs custom) the retrieved chunks come from.

    Returns:
        {
          'wiki_count': int,
          'custom_count': int,
          'coverage': 'wiki_only' | 'custom_only' | 'both'
        }
    """
    metas = results["metadatas"][0]
    wiki_count = sum(1 for m in metas if "local://" not in m.get("url", m.get("source", "")))
    custom_count = len(metas) - wiki_count

    if wiki_count > 0 and custom_count > 0:
        coverage = "both"
    elif custom_count > 0:
        coverage = "custom_only"
    else:
        coverage = "wiki_only"

    return {
        "wiki_count": wiki_count,
        "custom_count": custom_count,
        "coverage": coverage,
    }


def summarise_run(result_rows: list) -> dict:
    """
    Aggregate metrics across a list of result dicts.
    Each dict must have 'grounded' (bool) and 'top_similarity' (float).
    """
    n = len(result_rows)
    if n == 0:
        return {}
    grounded_count = sum(1 for r in result_rows if r.get("grounded"))
    avg_sim = sum(r.get("top_similarity", 0) for r in result_rows) / n
    return {
        "total_queries": n,
        "grounded_count": grounded_count,
        "grounding_rate": round(grounded_count / n, 3),
        "avg_top_similarity": round(avg_sim, 4),
    }
