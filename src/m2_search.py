"""Module 2: Hybrid Search — BM25 (Vietnamese) + Dense + RRF."""

import os, sys
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (QDRANT_HOST, QDRANT_PORT, COLLECTION_NAME, EMBEDDING_MODEL,
                    EMBEDDING_DIM, BM25_TOP_K, DENSE_TOP_K, HYBRID_TOP_K)


@dataclass
class SearchResult:
    text: str
    score: float
    metadata: dict
    method: str  # "bm25", "dense", "hybrid"


def segment_vietnamese(text: str) -> str:
    """Segment Vietnamese text into words using underthesea."""
    # Vietnamese word segmentation: "nghỉ phép" = 1 word, not 2
    from underthesea import word_tokenize
    return word_tokenize(text, format="text")


class BM25Search:
    def __init__(self) -> None:
        self.corpus_tokens: list[list[str]] = []
        self.documents: list[dict] = []
        self.bm25 = None

    def index(self, chunks: list[dict]) -> None:
        """Build BM25 index from chunks."""
        from rank_bm25 import BM25Okapi

        self.documents = chunks
        # Segment each chunk text using Vietnamese word tokenizer, then split into tokens
        self.corpus_tokens = [
            segment_vietnamese(chunk["text"]).split() for chunk in chunks
        ]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(self, query: str, top_k: int = BM25_TOP_K) -> list[SearchResult]:
        """Search using BM25."""
        if self.bm25 is None or not self.documents:
            return []

        # Segment query using Vietnamese word tokenizer
        tokenized_query = segment_vietnamese(query).split()
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices sorted by score descending
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]

        return [
            SearchResult(
                text=self.documents[i]["text"],
                score=float(scores[i]),
                metadata=self.documents[i].get("metadata", {}),
                method="bm25",
            )
            for i in top_indices
        ]


class DenseSearch:
    def __init__(self) -> None:
        from qdrant_client import QdrantClient
        self.client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        self._encoder = None

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(EMBEDDING_MODEL)
        return self._encoder

    def index(self, chunks: list[dict], collection: str = COLLECTION_NAME) -> None:
        """Index chunks into Qdrant."""
        from qdrant_client.models import Distance, VectorParams, PointStruct

        # Recreate collection with proper vector config
        self.client.recreate_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )

        # Encode all chunk texts
        texts = [c["text"] for c in chunks]
        vectors = self._get_encoder().encode(texts, show_progress_bar=True)

        # Create points and upsert into Qdrant
        points = [
            PointStruct(
                id=i,
                vector=vectors[i].tolist(),
                payload={**c.get("metadata", {}), "text": c["text"]},
            )
            for i, c in enumerate(chunks)
        ]
        # Upsert in batches of 100
        batch_size = 100
        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=collection,
                points=points[start:start + batch_size],
            )

    def search(self, query: str, top_k: int = DENSE_TOP_K, collection: str = COLLECTION_NAME) -> list[SearchResult]:
        """Search using dense vectors."""
        query_vector = self._get_encoder().encode(query).tolist()
        response = self.client.query_points(
            collection_name=collection,
            query=query_vector,
            limit=top_k,
            with_payload=True
        )

        # 🔥 handle mọi version
        if hasattr(response, "points"):
            hits = response.points
        elif isinstance(response, tuple):
            hits = response[0]
        else:
            hits = response  # fallback

        return [
            SearchResult(
                text=hit.payload.get("text", "") if hasattr(hit, "payload") else "",
                score=getattr(hit, "score", 0),
                metadata={k: v for k, v in getattr(hit, "payload", {}).items() if k != "text"},
                method="dense",
            )
            for hit in hits
        ]


def reciprocal_rank_fusion(results_list: list[list[SearchResult]], k: int = 60,
                           top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
    """Merge ranked lists using RRF: score(d) = Σ 1/(k + rank)."""
    # Track RRF scores and best result per document text
    rrf_scores: dict[str, dict] = {}

    for result_list in results_list:
        for rank, result in enumerate(result_list):
            doc_key = result.text
            if doc_key not in rrf_scores:
                rrf_scores[doc_key] = {"score": 0.0, "result": result}
            rrf_scores[doc_key]["score"] += 1.0 / (k + rank + 1)

    # Sort by RRF score descending
    sorted_docs = sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)

    # Return top-k with method="hybrid"
    return [
        SearchResult(
            text=doc["result"].text,
            score=doc["score"],
            metadata=doc["result"].metadata,
            method="hybrid",
        )
        for doc in sorted_docs[:top_k]
    ]


class HybridSearch:
    """Combines BM25 + Dense + RRF. (Đã implement sẵn — dùng classes ở trên)"""
    def __init__(self) -> None:
        self.bm25 = BM25Search()
        self.dense = DenseSearch()

    def index(self, chunks: list[dict]) -> None:
        self.bm25.index(chunks)
        self.dense.index(chunks)

    def search(self, query: str, top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
        bm25_results = self.bm25.search(query, top_k=BM25_TOP_K)
        dense_results = self.dense.search(query, top_k=DENSE_TOP_K)
        return reciprocal_rank_fusion([bm25_results, dense_results], top_k=top_k)


if __name__ == "__main__":
    print(f"Original:  Nhan vien duoc nghi phep nam")
    print(f"Segmented: {segment_vietnamese('Nhan vien duoc nghi phep nam')}")
