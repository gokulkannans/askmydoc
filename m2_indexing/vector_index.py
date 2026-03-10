"""
M2 - Step 2: Vector Index (Semantic Search)
=============================================
Converts every chunk into a "meaning vector" and stores it.
At query time, converts the query to a vector and finds the
closest chunk vectors — regardless of exact word match.

🧠 HOW VECTOR SEARCH WORKS:

  Imagine a giant map where every concept has a location:

       [serialize] ──────────────── [encode]
            ↕  (close together)         ↕
       [json.dumps]              [base64.encode]

  "serialize python object" → lands near json.dumps on the map
  even if it never uses the word "serialize"!

  This map is called an EMBEDDING SPACE.
  The location of each word/sentence is its VECTOR (list of ~1500 numbers).
  Distance between vectors = semantic similarity.

  We use COSINE SIMILARITY to measure distance:
    - 1.0 = identical meaning
    - 0.0 = completely unrelated
    - -1.0 = opposite meaning (rare in practice)

MODELS WE SUPPORT:
  - sentence-transformers all-MiniLM-L6-v2 (free, local, great quality) ← default
  - sentence-transformers all-mpnet-base-v2 (free, local, higher quality, slower)
  - OpenAI text-embedding-3-small  (paid, fast, highest quality)

Real-world analogy:
  Every chunk gets GPS coordinates based on its meaning.
  Searching = finding chunks whose GPS coords are closest to your query's coords.
"""

import json
import pickle
import os
import time
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional

# ── Absolute paths (work regardless of where script is run from) ──────────────
_HERE = Path(__file__).parent.resolve()  # m2_indexing/
_ROOT = _HERE.parent  # AskMyDoc/
CHUNKS_PATH = _ROOT / "data" / "chunks" / "chunks.jsonl"
INDEX_DIR = _ROOT / "data" / "indexes"

# ── Embedding Provider Config ─────────────────────────────────────────────────
EMBEDDING_PROVIDER = "local"  # "local" (free) | "openai" (paid)

# Local model options — all free, no API key needed:
#   "all-MiniLM-L6-v2"          → fast, 384-dim, ~90MB  ✅ recommended
#   "all-mpnet-base-v2"         → slower, 768-dim, ~420MB, better quality
#   "multi-qa-MiniLM-L6-cos-v1" → tuned specifically for Q&A retrieval
LOCAL_MODEL_NAME = "all-MiniLM-L6-v2"

OPENAI_MODEL = "text-embedding-3-small"
OPENAI_BATCH_SIZE = 100  # embed 100 chunks per API call


# ── Embedding Functions ───────────────────────────────────────────────────────


def embed_openai(texts: List[str]) -> np.ndarray:
    """
    Embed a batch of texts using OpenAI's API.
    Returns a numpy array of shape (len(texts), embedding_dim).

    Cost: ~$0.002 per million tokens with text-embedding-3-small
    For our ~2000 chunks of avg 400 tokens = ~$0.0016 total (basically free)
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("pip install openai")

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    all_embs = []

    for i in range(0, len(texts), OPENAI_BATCH_SIZE):
        batch = texts[i : i + OPENAI_BATCH_SIZE]
        resp = client.embeddings.create(model=OPENAI_MODEL, input=batch)
        batch_embs = [item.embedding for item in resp.data]
        all_embs.extend(batch_embs)
        print(
            f"  Embedded {min(i + OPENAI_BATCH_SIZE, len(texts))}/{len(texts)} chunks...",
            end="\r",
        )
        time.sleep(0.1)  # gentle rate limiting

    return np.array(all_embs, dtype=np.float32)


def embed_local(texts: List[str]) -> np.ndarray:
    """
    Embed using a local sentence-transformers model.
    No API key needed. Slightly lower quality but completely free.
    First run downloads ~90MB model.

    pip install sentence-transformers
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError("pip install sentence-transformers")

    print(f"  Loading local model '{LOCAL_MODEL_NAME}' (downloads once ~90MB)...")
    model = SentenceTransformer(LOCAL_MODEL_NAME)
    print(f"  Embedding {len(texts)} chunks locally (may take 1-2 min)...")
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True)
    return np.array(embeddings, dtype=np.float32)


def get_embeddings(texts: List[str]) -> np.ndarray:
    """Route to the configured embedding provider."""
    if EMBEDDING_PROVIDER == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            print("⚠️  OPENAI_API_KEY not set. Falling back to local embeddings.")
            return embed_local(texts)
        return embed_openai(texts)
    else:
        return embed_local(texts)


# ── Vector Index ──────────────────────────────────────────────────────────────


class VectorIndex:
    """
    A simple but production-capable vector index using numpy.

    For production at scale you'd swap this for:
    - Pinecone / Qdrant / Weaviate (managed cloud vector DBs)
    - FAISS (Meta's ultra-fast local vector search)
    - pgvector (if you're already on Postgres)

    But for learning, numpy cosine similarity is PERFECT —
    you can see every single calculation.
    """

    def __init__(self):
        self.embeddings: Optional[np.ndarray] = None  # shape: (n_chunks, dim)
        self.chunks: List[dict] = []
        self.dim: int = 0

    def build(self, chunks_path: Path = CHUNKS_PATH):
        """Embed all chunks and store their vectors."""
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        print("📖 Loading chunks...")
        self.chunks = []
        with open(chunks_path, encoding="utf-8") as f:
            for line in f:
                self.chunks.append(json.loads(line.strip()))
        print(f"  Loaded {len(self.chunks)} chunks\n")

        texts = [c["text"] for c in self.chunks]

        print(f"🔢 Generating embeddings using '{EMBEDDING_PROVIDER}'...")
        self.embeddings = get_embeddings(texts)
        self.dim = self.embeddings.shape[1]

        print(f"\n  ✅ Embeddings shape: {self.embeddings.shape}")
        print(f"     Each chunk → {self.dim}-dimensional vector")
        print(f"     Memory usage: {self.embeddings.nbytes / 1024 / 1024:.1f} MB\n")

        self.save()
        return self

    def save(self):
        """Persist index to disk."""
        path = INDEX_DIR / "vector_index.pkl"
        with open(path, "wb") as f:
            pickle.dump({"embeddings": self.embeddings, "chunks": self.chunks}, f)
        print(f"✅ Vector index saved → {path}")

    def load(self):
        """Load index from disk."""
        path = INDEX_DIR / "vector_index.pkl"
        if not path.exists():
            raise FileNotFoundError("Vector index not found. Run build() first.")
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.embeddings = data["embeddings"]
        self.chunks = data["chunks"]
        self.dim = self.embeddings.shape[1]
        return self

    def search(self, query: str, top_k: int = 5) -> List[dict]:
        """
        Embed the query and find the top_k most similar chunks.

        🧮 The math (don't worry, it's just one line):
          cosine_similarity = dot(query_vec, chunk_vec) / (|query_vec| * |chunk_vec|)

          Normalizing first (dividing by length) → dot product IS cosine similarity.
          NumPy does this in milliseconds even for 10k chunks.
        """
        # Embed the query
        query_vec = get_embeddings([query])[0]  # shape: (dim,)

        # Normalize both query and all chunk vectors to unit length
        query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
        chunks_norm = self.embeddings / (
            np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-10
        )

        # Cosine similarities: one dot product per chunk (blazing fast with numpy)
        similarities = chunks_norm @ query_norm  # shape: (n_chunks,)

        # Get top-k
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            result = dict(self.chunks[idx])
            result["vector_score"] = float(similarities[idx])
            result["retrieval_method"] = "vector"
            results.append(result)

        return results


# ── Demo ──────────────────────────────────────────────────────────────────────


def print_results(query: str, results: List[dict], score_key: str = "vector_score"):
    print(f"\n{'═' * 60}")
    print(f'  Query: "{query}"')
    print(f"{'═' * 60}")
    for i, r in enumerate(results, 1):
        print(f"\n  [{i}] Score: {r[score_key]:.4f}")
        print(f"      Module  : {r['module_name']} → {r['section_title'][:50]}")
        print(f"      Preview : {r['text'][:180]}...")
    print()


if __name__ == "__main__":
    index = VectorIndex()

    index_path = INDEX_DIR / "vector_index.pkl"
    if index_path.exists():
        print("📦 Loading existing vector index...")
        index.load()
    else:
        print("🏗️  Building vector index (first time)...")
        index.build()

    # Same queries as BM25 — compare results side by side!
    test_queries = [
        "how to read a file in python",
        "json dumps indent",
        "serialize python objects to json",  # 👈 vector wins here
        "asyncio event loop",
        "list comprehension filter",
    ]

    print("\n\n🔍 VECTOR SEARCH RESULTS\n")
    for q in test_queries:
        results = index.search(q, top_k=3)
        print_results(q, results)

    print("""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🧪 COMPARE: Run bm25_index.py and vector_index.py with 
   the SAME queries. Write down which method wins for each.
   You'll discover the exact weakness of each that M3 fixes.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
