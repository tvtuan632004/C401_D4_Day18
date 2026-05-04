"""Module 3: Reranking — Cross-encoder top-20 → top-3 + latency benchmark."""

import os, sys, time
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RERANK_TOP_K


@dataclass
class RerankResult:
    text: str
    original_score: float
    rerank_score: float
    metadata: dict
    rank: int


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            # Try FlagReranker first, fallback to CrossEncoder
            try:
                from FlagEmbedding import FlagReranker
                self._model = FlagReranker(self.model_name, use_fp16=True)
                self._model_type = "flag"
            except (ImportError, Exception):
                try:
                    from sentence_transformers import CrossEncoder
                    self._model = CrossEncoder(self.model_name)
                    self._model_type = "cross_encoder"
                except Exception:
                    # Final fallback: use a lightweight cross-encoder model
                    from sentence_transformers import CrossEncoder
                    self._model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
                    self._model_type = "cross_encoder"
        return self._model

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        """Rerank documents: top-20 → top-k."""
        if not documents:
            return []

        model = self._load_model()

        # Create query-document pairs
        pairs = [(query, doc["text"]) for doc in documents]

        # Compute scores based on model type
        if self._model_type == "flag":
            try:
                scores = model.compute_score(pairs)
                # FlagReranker returns a single float for single pair, list for multiple
                if isinstance(scores, (int, float)):
                    scores = [scores]
            except AttributeError as e:
                # Some tokenizers (e.g., XLMRobertaTokenizer) lack
                # `prepare_for_model` which FlagReranker expects. Fall
                # back to a CrossEncoder implementation in that case.
                if "prepare_for_model" in str(e):
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(self.model_name)
                    self._model_type = "cross_encoder"
                    scores = self._model.predict(pairs)
                    if hasattr(scores, "tolist"):
                        scores = scores.tolist()
                    if isinstance(scores, (int, float)):
                        scores = [scores]
                else:
                    raise
        else:
            scores = model.predict(pairs)
            if hasattr(scores, 'tolist'):
                scores = scores.tolist()
            if isinstance(scores, (int, float)):
                scores = [scores]

        # Combine scores with documents and sort descending
        scored_docs = list(zip(scores, documents))
        scored_docs.sort(key=lambda x: x[0], reverse=True)

        # Return top-k RerankResult
        return [
            RerankResult(
                text=doc["text"],
                original_score=doc.get("score", 0.0),
                rerank_score=float(score),
                metadata=doc.get("metadata", {}),
                rank=i,
            )
            for i, (score, doc) in enumerate(scored_docs[:top_k])
        ]


class FlashrankReranker:
    """Lightweight alternative (<5ms). Optional."""
    def __init__(self) -> None:
        self._model = None

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        """Rerank using Flashrank lightweight model."""
        try:
            from flashrank import Ranker, RerankRequest

            if self._model is None:
                self._model = Ranker()

            passages = [{"text": d["text"]} for d in documents]
            request = RerankRequest(query=query, passages=passages)
            results = self._model.rerank(request)

            return [
                RerankResult(
                    text=r["text"],
                    original_score=documents[i].get("score", 0.0) if i < len(documents) else 0.0,
                    rerank_score=float(r.get("score", 0.0)),
                    metadata=documents[i].get("metadata", {}) if i < len(documents) else {},
                    rank=i,
                )
                for i, r in enumerate(results[:top_k])
            ]
        except ImportError:
            return []


def benchmark_reranker(reranker, query: str, documents: list[dict], n_runs: int = 5) -> dict:
    """Benchmark latency over n_runs."""
    times: list[float] = []
    for _ in range(n_runs):
        start = time.perf_counter()
        reranker.rerank(query, documents)
        elapsed_ms = (time.perf_counter() - start) * 1000
        times.append(elapsed_ms)

    return {
        "avg_ms": round(sum(times) / len(times), 2) if times else 0,
        "min_ms": round(min(times), 2) if times else 0,
        "max_ms": round(max(times), 2) if times else 0,
    }


if __name__ == "__main__":
    query = "Nhan vien duoc nghi phep bao nhieu ngay?"
    docs = [
        {"text": "Nhan vien duoc nghi 12 ngay/nam.", "score": 0.8, "metadata": {}},
        {"text": "Mat khau thay doi moi 90 ngay.", "score": 0.7, "metadata": {}},
        {"text": "Thoi gian thu viec la 60 ngay.", "score": 0.75, "metadata": {}},
    ]
    reranker = CrossEncoderReranker()
    for r in reranker.rerank(query, docs):
        print(f"[{r.rank}] {r.rerank_score:.4f} | {r.text}")
