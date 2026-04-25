#!/usr/bin/env python3
"""
run_part1.py — Assignment 4: Track A Text RAG

Part 1: Load Simple English Wikipedia into Chroma, run 10 baseline queries.

Steps:
  1. Stream wikimedia/wikipedia (20231101.simple) from Hugging Face
  2. Chunk each article into overlapping 1000-char passages
  3. Embed with all-MiniLM-L6-v2 and persist to Chroma
  4. Run 10 diverse, challenging queries
  5. Save results to results_part1.md and results_part1.json

Run:
    python run_part1.py
"""

import json
from datasets import load_dataset
from retriever import embed_and_store, retrieve, get_collection, chunk_text
from generator import generate, format_sources
from metrics import compute_grounded, compute_source_coverage, summarise_run
from config import (
    COLLECTION_NAME,
    WIKI_SUBSET_SIZE,
    TOP_K,
    HF_TOKEN,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

# 10 challenging queries spanning diverse Wikipedia topics
QUERIES = [
    "What mechanisms cause a star to transition from the main sequence to a red giant, and how does its core pressure change?",
    "How does the blood-brain barrier selectively allow molecules to pass, and what role does it play in neurological diseases?",
    "What is the difference between mitosis and meiosis in terms of genetic outcome and biological purpose?",
    "How did the Treaty of Versailles contribute to the economic and political conditions that led to World War II?",
    "What is the relationship between entropy and the second law of thermodynamics in isolated systems?",
    "How does CRISPR-Cas9 identify and cut specific DNA sequences, and what are its medical implications?",
    "What distinguishes a federal system of government from a unitary one, and what are the advantages of each?",
    "How do tectonic plate boundaries differ in geological activity between convergent, divergent, and transform boundaries?",
    "What role did the Silk Road play in the spread of religion, disease, and technology across Eurasia?",
    "How does the dopamine reward pathway in the brain relate to addiction and compulsive behavior?",
]


def load_wikipedia(collection, subset_size=WIKI_SUBSET_SIZE):
    """Stream Wikipedia and load chunked passages into Chroma."""
    existing = collection.count()
    if existing >= subset_size // 2:
        print(f"[Part 1] Chroma already has {existing} passages. Skipping load.")
        return

    print(f"[Part 1] Streaming Wikipedia ({WIKI_SUBSET_SIZE} articles)...")
    ds = load_dataset(
        "wikimedia/wikipedia",
        "20231101.simple",
        split="train",
        streaming=True,
        token=HF_TOKEN,
    )

    batch_texts, batch_ids, batch_metas = [], [], []
    total_stored = 0
    chunk_counter = 0
    BATCH_SIZE = 300

    for article_idx, row in enumerate(ds):
        if article_idx >= subset_size:
            break

        text = row["text"].strip()
        if not text:
            continue

        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        for j, chunk in enumerate(chunks):
            cid = f"{article_idx}_{j}"
            batch_texts.append(chunk)
            batch_ids.append(cid)
            batch_metas.append({
                "title": row["title"],
                "url": row["url"],
                "article_idx": article_idx,
                "chunk_idx": j,
            })
            chunk_counter += 1

            if len(batch_texts) >= BATCH_SIZE:
                embed_and_store(batch_texts, batch_ids, batch_metas, COLLECTION_NAME)
                total_stored += len(batch_texts)
                print(f"  Stored {total_stored} chunks ({article_idx+1} articles)...")
                batch_texts, batch_ids, batch_metas = [], [], []

    if batch_texts:
        embed_and_store(batch_texts, batch_ids, batch_metas, COLLECTION_NAME)
        total_stored += len(batch_texts)

    print(f"[Part 1] Done. {total_stored} chunks from {article_idx+1} articles in Chroma.")


def run_queries(collection_name=COLLECTION_NAME):
    """Run all 10 queries, display and return results."""
    print(f"\n{'='*90}")
    print(f"PART 1 — 10 BASELINE QUERIES  (collection='{collection_name}', top_k={TOP_K})")
    print(f"{'='*90}")

    rows = []
    for idx, query in enumerate(QUERIES, 1):
        print(f"\n[Q{idx:02d}] {query}")
        results = retrieve(query, collection_name, TOP_K)
        answer = generate(query, results)

        top_meta = results["metadatas"][0][0]
        top_sim = results["similarities"][0][0]
        grounded = compute_grounded(answer, results)
        coverage = compute_source_coverage(results)

        sentences = answer.replace("?\n", "? ").replace(".\n", ". ").split(". ")
        preview = ". ".join(sentences[:2]).strip()
        if not preview.endswith("."):
            preview += "."

        print(format_sources(results))
        print(f"Answer preview: {preview}")
        print(f"Grounded: {'Yes' if grounded else 'No'}")

        rows.append({
            "query_id": f"Q{idx:02d}",
            "query": query,
            "top_title": top_meta.get("title", ""),
            "top_url": top_meta.get("url", ""),
            "top_similarity": top_sim,
            "all_sources": [
                {
                    "title": m.get("title", ""),
                    "url": m.get("url", ""),
                    "similarity": s,
                }
                for m, s in zip(results["metadatas"][0], results["similarities"][0])
            ],
            "answer_preview": preview,
            "full_answer": answer,
            "grounded": grounded,
            "corpus_coverage": coverage["coverage"],
        })

    return rows


def save_markdown(rows, path="results_part1.md"):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Part 1 Results — Baseline Queries\n\n")
        f.write("| ID | Query | Top Source | URL | Similarity | Answer (first 2 sentences) | Grounded? |\n")
        f.write("|----|-------|-----------|-----|-----------|----------------------------|-----------|\n")
        for r in rows:
            q = r["query"][:55].replace("|", "/")
            t = r["top_title"][:30].replace("|", "/")
            url = r["top_url"]
            sim = r["top_similarity"]
            ans = r["answer_preview"][:120].replace("|", "/")
            g = "Yes" if r["grounded"] else "No"
            f.write(f"| {r['query_id']} | {q}... | {t} | {url} | {sim:.4f} | {ans} | {g} |\n")
    print(f"\n[Part 1] Markdown saved → {path}")


def save_json(rows, path="results_part1.json"):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"[Part 1] JSON saved → {path}")


def main():
    print("=" * 60)
    print("Assignment 4 — Track A Text RAG — Part 1")
    print("=" * 60)

    col = get_collection(COLLECTION_NAME)
    load_wikipedia(col)

    rows = run_queries()
    summary = summarise_run(rows)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    save_markdown(rows)
    save_json(rows)
    print("\nPart 1 complete.")


if __name__ == "__main__":
    main()
