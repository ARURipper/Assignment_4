# Assignment 4: Retrieval Augmented Generation — Track A (Text RAG)

## Track Declaration

**Track A — Text RAG**

## Hugging Face Resources Used

| Resource | Purpose |
|---|---|
| `wikimedia/wikipedia (20231101.simple)` | Starter corpus — Simple English Wikipedia |
| `sentence-transformers/all-MiniLM-L6-v2` | Embedding model (no API key required) |

Generator: UTSA hosted Llama 3.3 70B Instruct API

## Repository Structure

```
assign4/
├── config.py          # All settings — reads from .env
├── retriever.py       # embed_and_store(), retrieve(), chunk_text(), copy_collection()
├── generator.py       # build_prompt(), generate(), format_sources()
├── metrics.py         # compute_grounded(), compute_source_coverage(), summarise_run()
├── run_part1.py       # Part 1: load Wikipedia + 10 baseline queries
├── run_part2.py       # Part 2: extend corpus + 5 targeted + 5 cross-corpus queries
├── requirements.txt
├── .env.example       # Copy to .env and fill in API keys
├── README.md
├── REPORT.md
└── data/
    ├── 01_neuroplasticity.txt
    ├── 02_crispr_gene_editing.txt
    ├── 03_climate_tipping_points.txt
    ├── 04_deep_reinforcement_learning.txt
    └── 05_plate_tectonics_volcanoes.txt
```

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy .env.example to .env and fill in your UTSA API key
copy .env.example .env      # Windows
# cp .env.example .env      # Mac/Linux
```

## Running

```bash
# Part 1: Load Wikipedia and run 10 baseline queries (~15-20 min first run)
python run_part1.py

# Part 2: Add custom files and run 5 targeted + 5 cross-corpus queries
python run_part2.py
```

Run Part 1 before Part 2. Part 1 builds the Wikipedia Chroma collection that Part 2 extends.

Results are saved to:
- `results_part1.md` and `results_part1.json`
- `results_part2.md` and `results_part2.json`

## Design Notes

**Chunking:** Wikipedia articles are split into overlapping 1000-character chunks with 150-character overlap. This produces richer context per chunk than simple 500-character truncation and improves retrieval precision.

**Cosine similarity:** Chroma is configured with `hnsw:space=cosine`. Similarity scores are normalised to [0,1] (1 = identical, 0 = orthogonal) and stored alongside distance scores.

**Cross-corpus retrieval:** The extended collection used in Part 2 contains all Wikipedia chunks plus the 5 custom files. A single retrieval call therefore genuinely searches both corpora simultaneously, not just the custom files.

**Grounding metric:** The grounding check uses citation marker detection (`[1]`, `[2]`, etc.) and keyword overlap rather than simple title-word matching. This reduces false positives from coincidental word overlap.

**Custom topics:** The 5 custom files cover neuroplasticity, CRISPR gene editing, climate tipping points, deep reinforcement learning, and plate tectonics — topics underrepresented in Simple English Wikipedia, ensuring targeted queries reliably surface the custom files.

**Vector store:** FAISS (faiss-cpu) instead of Chroma — used due to SQLite version 
incompatibility on Python 3.8 Windows. FAISS IndexFlatIP with L2 normalisation 
  provides equivalent cosine similarity search.