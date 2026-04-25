"""
config.py — Assignment 4: Track A Text RAG
All settings loaded from environment variables via .env
"""
import os
from dotenv import load_dotenv

load_dotenv()

# --- Embedding (no API key needed) ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# --- Vector DB ---
VECTOR_DB_PATH = "./chroma_wiki"
COLLECTION_NAME = "wiki"
EXTENDED_COLLECTION_NAME = "wiki_extended"

# --- Retrieval ---
TOP_K = 5

# --- Dataset ---
WIKI_DATASET = "wikimedia/wikipedia"
WIKI_CONFIG = "20231101.simple"
WIKI_SUBSET_SIZE = 10000  # number of articles to stream

# --- Chunking ---
CHUNK_SIZE = 1000    # characters per chunk
CHUNK_OVERLAP = 150  # overlap between consecutive chunks

# --- Generator (UTSA Llama API) ---
UTSA_API_KEY = os.getenv("UTSA_API_KEY")
UTSA_BASE_URL = os.getenv("UTSA_BASE_URL")
GENERATOR_MODEL = os.getenv("UTSA_MODEL", "llama-3.3-70b-instruct-awq")
MAX_TOKENS = 600

# --- Hugging Face ---
HF_TOKEN = os.getenv("HF_TOKEN", None)

# --- Custom data ---
CUSTOM_DATA_DIR = "./data"
