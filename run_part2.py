#!/usr/bin/env python3
"""
run_part2.py — Assignment 4: Track A Text RAG

Part 2: Extend the corpus with 5 custom text files, run 5 targeted
        and 5 cross-corpus queries.

The extended collection contains BOTH the Wikipedia passages from Part 1
AND the 5 new custom documents. Cross-corpus queries therefore genuinely
search both corpora in a single retrieval call.

Run:
    python run_part2.py  (run AFTER run_part1.py)
"""

import os
import json
from pathlib import Path
from retriever import (
    embed_and_store,
    retrieve,
    get_collection,
    copy_collection,
    chunk_text,
)
from generator import generate, format_sources
from metrics import compute_grounded, compute_source_coverage, summarise_run
from config import (
    COLLECTION_NAME,
    EXTENDED_COLLECTION_NAME,
    CUSTOM_DATA_DIR,
    TOP_K,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

# 5 targeted queries — written to match the 5 custom files
TARGETED_QUERIES = [
    "How does neuroplasticity allow the brain to reorganise itself after injury, and what are the key mechanisms involved?",
    "How does CRISPR-Cas9 use guide RNA to locate and edit specific DNA sequences, and what are its therapeutic applications?",
    "What are climate tipping points and why are the Amazon rainforest and Greenland ice sheet considered critical thresholds?",
    "How do deep reinforcement learning agents use reward signals and value functions to learn optimal policies?",
    "How do subduction zones at convergent plate boundaries produce both earthquakes and volcanic activity?",
]

# 5 cross-corpus queries — designed to retrieve from BOTH corpora
CROSS_CORPUS_QUERIES = [
    "What biological mechanisms allow the brain to adapt and recover from disease or physical damage?",
    "How are gene-editing technologies changing the treatment of inherited diseases in humans?",
    "What is the relationship between greenhouse gas emissions and global temperature tipping points?",
    "How do learning algorithms in artificial intelligence relate to how animals learn through trial and error?",
    "How does volcanic activity at tectonic plate boundaries affect climate and human civilizations?",
]


def load_custom_files(collection_name=EXTENDED_COLLECTION_NAME):
    """Embed and store all .txt files from the data directory."""
    data_path = Path(CUSTOM_DATA_DIR)
    txt_files = sorted(data_path.glob("*.txt"))
    if not txt_files:
        print(f"[Part 2] No .txt files found in {CUSTOM_DATA_DIR}")
        return

    col = get_collection(collection_name)
    print(f"\n[Part 2] Loading {len(txt_files)} custom files...")

    for txt_file in txt_files:
        doc_id_base = f"custom_{txt_file.stem}"

        # Check if already loaded
        check = col.get(ids=[doc_id_base])
        if check["ids"]:
            print(f"  Already loaded: {txt_file.name}")
            continue

        text = txt_file.read_text(encoding="utf-8").strip()

        # Chunk the custom document too for better retrieval
        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        chunk_ids = [f"{doc_id_base}_{i}" for i in range(len(chunks))]
        chunk_metas = [
            {
                "title": txt_file.stem.replace("_", " ").title(),
                "url": f"local://data/{txt_file.name}",
                "source": f"data/{txt_file.name}",
                "type": "custom",
                "chunk_idx": i,
            }
            for i in range(len(chunks))
        ]

        embed_and_store(chunks, chunk_ids, chunk_metas, collection_name)
        print(f"  Loaded: {txt_file.name} → {len(chunks)} chunks")

    print(f"[Part 2] Extended collection has {col.count()} total items.")


def run_queries(queries, label, collection_name=EXTENDED_COLLECTION_NAME):
    """Run a set of queries, print results, return result rows."""
    print(f"\n{'='*90}")
    print(f"{label}  (collection='{collection_name}', top_k={TOP_K})")
    print(f"{'='*90}")

    rows = []
    for idx, query in enumerate(queries, 1):
        print(f"\n[{label[:1]}{idx:02d}] {query}")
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
        print(f"Corpus coverage: {coverage['coverage']} "
              f"(wiki={coverage['wiki_count']}, custom={coverage['custom_count']})")
        print(f"Answer preview: {preview}")
        print(f"Grounded: {'Yes' if grounded else 'No'}")

        rows.append({
            "query_id": f"{label[:1]}{idx:02d}",
            "query_type": label,
            "query": query,
            "top_title": top_meta.get("title", ""),
            "top_url": top_meta.get("url", top_meta.get("source", "")),
            "top_similarity": top_sim,
            "all_sources": [
                {
                    "title": m.get("title", ""),
                    "url": m.get("url", m.get("source", "")),
                    "similarity": s,
                    "type": "custom" if "local://" in m.get("url", m.get("source", "")) else "wiki",
                }
                for m, s in zip(results["metadatas"][0], results["similarities"][0])
            ],
            "corpus_coverage": coverage["coverage"],
            "wiki_chunks": coverage["wiki_count"],
            "custom_chunks": coverage["custom_count"],
            "answer_preview": preview,
            "full_answer": answer,
            "grounded": grounded,
        })
        print("-" * 60)

    return rows


def save_markdown(targeted, cross, path="results_part2.md"):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Part 2 Results\n\n")

        f.write("## Targeted Queries (against custom documents)\n\n")
        f.write("| ID | Query | Top Source | URL | Similarity | Corpus | Answer (first 2 sentences) | Grounded? |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for r in targeted:
            q = r["query"][:55].replace("|", "/")
            t = r["top_title"][:28].replace("|", "/")
            url = r["top_url"]
            sim = r["top_similarity"]
            corpus = r["corpus_coverage"]
            ans = r["answer_preview"][:110].replace("|", "/")
            g = "Yes" if r["grounded"] else "No"
            f.write(f"| {r['query_id']} | {q}... | {t} | {url} | {sim:.4f} | {corpus} | {ans} | {g} |\n")

        f.write("\n## Cross-Corpus Queries (both Wiki and custom)\n\n")
        f.write("| ID | Query | Top Source | URL | Similarity | Corpus | Answer (first 2 sentences) | Grounded? |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for r in cross:
            q = r["query"][:55].replace("|", "/")
            t = r["top_title"][:28].replace("|", "/")
            url = r["top_url"]
            sim = r["top_similarity"]
            corpus = r["corpus_coverage"]
            ans = r["answer_preview"][:110].replace("|", "/")
            g = "Yes" if r["grounded"] else "No"
            f.write(f"| {r['query_id']} | {q}... | {t} | {url} | {sim:.4f} | {corpus} | {ans} | {g} |\n")

    print(f"[Part 2] Markdown saved → {path}")


def save_json(targeted, cross, path="results_part2.json"):
    data = {"targeted": targeted, "cross_corpus": cross}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[Part 2] JSON saved → {path}")


def main():
    print("=" * 60)
    print("Assignment 4 — Track A Text RAG — Part 2")
    print("=" * 60)

    # Step 1: Copy Wikipedia passages into extended collection
    copy_collection(COLLECTION_NAME, EXTENDED_COLLECTION_NAME)

    # Step 2: Add custom files to extended collection
    load_custom_files()

    # Step 3: Targeted queries
    targeted = run_queries(TARGETED_QUERIES, "TARGETED")

    # Step 4: Cross-corpus queries
    cross = run_queries(CROSS_CORPUS_QUERIES, "CROSS-CORPUS")

    # Step 5: Summaries
    print(f"\n{'='*60}")
    print("TARGETED SUMMARY")
    for k, v in summarise_run(targeted).items():
        print(f"  {k}: {v}")
    print("CROSS-CORPUS SUMMARY")
    for k, v in summarise_run(cross).items():
        print(f"  {k}: {v}")

    save_markdown(targeted, cross)
    save_json(targeted, cross)
    print("\nPart 2 complete.")


if __name__ == "__main__":
    main()
