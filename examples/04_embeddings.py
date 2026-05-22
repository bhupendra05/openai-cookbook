"""
04_embeddings.py — Text embeddings for search, clustering, classification

Patterns:
  - Generate embeddings
  - Cosine similarity search
  - Semantic deduplication
  - Zero-shot classification via embeddings
  - Build a mini in-memory vector store
"""
import math
from openai import OpenAI

client = OpenAI()

EMBED_MODEL = "text-embedding-3-small"  # 1536-dim, cheap and fast
# EMBED_MODEL = "text-embedding-3-large" # 3072-dim, more accurate


# ── Core helpers ──────────────────────────────────────────────────────────────

def embed(texts: list[str] | str) -> list[list[float]]:
    """Embed one or more texts. Returns list of float vectors."""
    if isinstance(texts, str):
        texts = [texts]
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x ** 2 for x in a))
    norm_b = math.sqrt(sum(x ** 2 for x in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


# ── Pattern 1: Semantic search ────────────────────────────────────────────────

class VectorStore:
    """Minimal in-memory vector store."""

    def __init__(self) -> None:
        self._docs: list[dict] = []

    def add(self, texts: list[str], metadata: list[dict] | None = None) -> None:
        vectors = embed(texts)
        for i, (text, vector) in enumerate(zip(texts, vectors)):
            self._docs.append({
                "text": text,
                "vector": vector,
                "metadata": (metadata or [{}] * len(texts))[i],
            })

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        [query_vec] = embed([query])
        scored = [
            {**doc, "score": cosine_similarity(query_vec, doc["vector"])}
            for doc in self._docs
        ]
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]


# ── Pattern 2: Zero-shot classification ──────────────────────────────────────

def classify_zero_shot(text: str, labels: list[str]) -> dict:
    """Classify text into labels using embedding similarity — no training needed."""
    text_vec, *label_vecs = embed([text, *labels])
    scores = {
        label: cosine_similarity(text_vec, label_vec)
        for label, label_vec in zip(labels, label_vecs)
    }
    top_label = max(scores, key=lambda k: scores[k])
    return {"label": top_label, "scores": scores}


# ── Pattern 3: Semantic deduplication ────────────────────────────────────────

def find_duplicates(texts: list[str], threshold: float = 0.95) -> list[tuple[int, int, float]]:
    """Find semantically similar text pairs above the threshold."""
    vectors = embed(texts)
    pairs = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            sim = cosine_similarity(vectors[i], vectors[j])
            if sim >= threshold:
                pairs.append((i, j, sim))
    return sorted(pairs, key=lambda x: x[2], reverse=True)


# ── Demo ──────────────────────────────────────────────────────────────────────

DOCUMENTS = [
    "Python is a high-level programming language.",
    "FastAPI is a modern Python web framework.",
    "PostgreSQL is a powerful relational database.",
    "Redis is an in-memory key-value store.",
    "Docker containers package applications with dependencies.",
    "Kubernetes orchestrates containerized applications at scale.",
    "Machine learning models learn patterns from data.",
    "Transformers use attention mechanisms for NLP tasks.",
    "REST APIs use HTTP methods to expose functionality.",
    "GraphQL provides a flexible query language for APIs.",
]

if __name__ == "__main__":
    print("=== Semantic Search ===")
    store = VectorStore()
    store.add(DOCUMENTS)

    for query in ["how to build a web API", "container orchestration", "database storage"]:
        print(f"\nQuery: '{query}'")
        for r in store.search(query, top_k=3):
            print(f"  [{r['score']:.3f}] {r['text']}")

    print("\n=== Zero-Shot Classification ===")
    examples = [
        ("My app is crashing with a 500 error", ["bug report", "feature request", "documentation"]),
        ("Can you add dark mode to the UI?", ["bug report", "feature request", "documentation"]),
        ("How do I configure the database?", ["bug report", "feature request", "documentation"]),
    ]
    for text, labels in examples:
        result = classify_zero_shot(text, labels)
        print(f"\n  Text:  {text[:50]}")
        print(f"  Label: {result['label']}")
        scores_str = ", ".join(f"{k}={v:.3f}" for k, v in result["scores"].items())
        print(f"  Scores: {scores_str}")

    print("\n=== Semantic Deduplication ===")
    near_dupes = [
        "Python is great for data science.",
        "Python is excellent for data science and ML.",
        "PostgreSQL is a relational database.",
        "PostgreSQL is a powerful relational DB system.",
        "Docker simplifies deployment.",
    ]
    dupes = find_duplicates(near_dupes, threshold=0.90)
    if dupes:
        for i, j, sim in dupes:
            print(f"  [{sim:.3f}] '{near_dupes[i]}' ≈ '{near_dupes[j]}'")
    else:
        print("  No near-duplicates found above threshold.")
