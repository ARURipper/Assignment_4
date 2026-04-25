"""
retriever.py — Assignment 4: Track A Text RAG
Uses FAISS for vector storage (no SQLite dependency).
"""

import pickle
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL, TOP_K, VECTOR_DB_PATH

try:
    import faiss
except ImportError:
    raise ImportError("Run: pip install faiss-cpu")

print(f"[retriever] Loading embedding model: {EMBEDDING_MODEL}")
model = SentenceTransformer(EMBEDDING_MODEL)


class FAISSCollection:
    """
    FAISS-backed collection with a Chroma-compatible query/add API.
    Persists index and metadata to disk automatically.
    """

    def __init__(self, path: str, name: str):
        self.path = Path(path)
        self.name = name
        self.index_file = self.path / f"{name}.index"
        self.meta_file = self.path / f"{name}.meta.pkl"
        self.path.mkdir(parents=True, exist_ok=True)

        if self.index_file.exists() and self.meta_file.exists():
            self.index = faiss.read_index(str(self.index_file))
            with open(self.meta_file, "rb") as f:
                saved = pickle.load(f)
            self.ids = saved["ids"]
            self.documents = saved["documents"]
            self.metadatas = saved["metadatas"]
        else:
            # Inner product index — cosine similarity after L2 normalisation
            self.index = faiss.IndexFlatIP(384)
            self.ids = []
            self.documents = []
            self.metadatas = []

    def count(self) -> int:
        return len(self.ids)

    def _save(self):
        faiss.write_index(self.index, str(self.index_file))
        with open(self.meta_file, "wb") as f:
            pickle.dump(
                {
                    "ids": self.ids,
                    "documents": self.documents,
                    "metadatas": self.metadatas,
                },
                f,
            )

    def add(self, ids, embeddings, documents, metadatas):
        vecs = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(vecs)
        self.index.add(vecs)
        self.ids.extend(ids)
        self.documents.extend(documents)
        self.metadatas.extend(metadatas)
        self._save()

    def query(self, query_embeddings, n_results=4, include=None):
        if self.count() == 0:
            return {
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }
        q = np.array(query_embeddings, dtype="float32")
        faiss.normalize_L2(q)
        k = min(n_results, self.count())
        scores, indices = self.index.search(q, k)

        result_ids, result_docs, result_metas, result_dists = [], [], [], []
        for score_row, idx_row in zip(scores, indices):
            r_ids, r_docs, r_metas, r_dists = [], [], [], []
            for score, idx in zip(score_row, idx_row):
                if idx < 0:
                    continue
                r_ids.append(self.ids[idx])
                r_docs.append(self.documents[idx])
                r_metas.append(self.metadatas[idx])
                r_dists.append(float(1.0 - score))   # cosine distance
            result_ids.append(r_ids)
            result_docs.append(r_docs)
            result_metas.append(r_metas)
            result_dists.append(r_dists)

        return {
            "ids": result_ids,
            "documents": result_docs,
            "metadatas": result_metas,
            "distances": result_dists,
        }

    def get(self, ids=None, limit=None, offset=None, include=None):
        if ids is not None:
            idxs = [i for i, id_ in enumerate(self.ids) if id_ in ids]
        else:
            start = offset or 0
            end = start + (limit or len(self.ids))
            idxs = list(range(start, min(end, len(self.ids))))

        if not idxs:
            return {"ids": [], "documents": [], "metadatas": [], "embeddings": []}

        result_ids = [self.ids[i] for i in idxs]
        result_docs = [self.documents[i] for i in idxs]
        result_metas = [self.metadatas[i] for i in idxs]

        # Reconstruct stored vectors for copy_collection support
        embs = []
        for i in idxs:
            vec = self.index.reconstruct(i)
            embs.append(vec.tolist())

        return {
            "ids": result_ids,
            "documents": result_docs,
            "metadatas": result_metas,
            "embeddings": embs,
        }


_collections: dict = {}


def get_collection(collection_name: str, db_path: str = VECTOR_DB_PATH) -> FAISSCollection:
    key = f"{db_path}/{collection_name}"
    if key not in _collections:
        _collections[key] = FAISSCollection(db_path, collection_name)
    return _collections[key]


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list:
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start: start + chunk_size].strip()
        if len(chunk) > 80:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def embed_and_store(texts, ids, metadatas, collection_name=None, db_path=VECTOR_DB_PATH):
    from config import COLLECTION_NAME
    name = collection_name or COLLECTION_NAME
    col = get_collection(name, db_path)
    embeddings = model.encode(texts, show_progress_bar=False).tolist()
    col.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)


def retrieve(query, collection_name=None, top_k=TOP_K, db_path=VECTOR_DB_PATH):
    from config import COLLECTION_NAME
    name = collection_name or COLLECTION_NAME
    col = get_collection(name, db_path)
    query_embedding = model.encode(query).tolist()
    results = col.query(query_embeddings=[query_embedding], n_results=top_k)
    results["similarities"] = [
        [round(max(0.0, 1.0 - d), 4) for d in row]
        for row in results["distances"]
    ]
    return results


def copy_collection(src_name, dst_name, db_path=VECTOR_DB_PATH):
    src = get_collection(src_name, db_path)
    dst = get_collection(dst_name, db_path)
    if dst.count() >= src.count():
        print(f"[retriever] '{dst_name}' already has {dst.count()} items. Skipping copy.")
        return
    print(f"[retriever] Copying {src.count()} items '{src_name}' -> '{dst_name}'...")
    BATCH = 500
    copied = 0
    while copied < src.count():
        batch = src.get(limit=BATCH, offset=copied)
        if not batch["ids"]:
            break
        dst.add(
            ids=batch["ids"],
            embeddings=batch["embeddings"],
            documents=batch["documents"],
            metadatas=batch["metadatas"],
        )
        copied += len(batch["ids"])
        print(f"  Copied {copied}/{src.count()}...")
    print(f"[retriever] Done. '{dst_name}' now has {dst.count()} items.")