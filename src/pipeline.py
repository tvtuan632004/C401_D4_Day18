"""Production RAG Pipeline — Bai tap NHOM: ghep M1+M2+M3+M4."""

import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.m1_chunking import load_documents, chunk_hierarchical
from src.m2_search import HybridSearch
from src.m3_rerank import CrossEncoderReranker
from src.m4_eval import load_test_set, evaluate_ragas, failure_analysis, save_report
from src.m5_enrichment import enrich_chunks
from config import RERANK_TOP_K, OPENAI_API_KEY


# Latency tracking
_latency: dict[str, float] = {}


def _get_openai_client():
    """Get OpenAI client if API key is available."""
    if OPENAI_API_KEY and OPENAI_API_KEY != "sk-placeholder" and len(OPENAI_API_KEY) > 10:
        try:
            from openai import OpenAI
            return OpenAI(api_key=OPENAI_API_KEY)
        except ImportError:
            return None
    return None


def build_pipeline():
    """Build production RAG pipeline."""
    print("=" * 60)
    print("PRODUCTION RAG PIPELINE")
    print("=" * 60)

    # Step 1: Load & Chunk (M1)
    print("\n[1/4] Chunking documents...")
    t0 = time.perf_counter()
    docs = load_documents()
    all_chunks = []
    for doc in docs:
        parents, children = chunk_hierarchical(doc["text"], metadata=doc["metadata"])
        for child in children:
            all_chunks.append({"text": child.text, "metadata": {**child.metadata, "parent_id": child.parent_id}})
    _latency["chunking"] = (time.perf_counter() - t0) * 1000
    print(f"  {len(all_chunks)} chunks from {len(docs)} documents ({_latency['chunking']:.0f}ms)")

    # Step 2: Enrichment (M5) — BONUS
    print("\n[2/4] Enriching chunks (M5)...")
    t0 = time.perf_counter()
    enriched = enrich_chunks(all_chunks, methods=["contextual", "hyqa", "metadata"])
    _latency["enrichment"] = (time.perf_counter() - t0) * 1000
    if enriched:
        # Use enriched text for indexing
        all_chunks = [{"text": e.enriched_text, "metadata": e.auto_metadata} for e in enriched]
        print(f"  Enriched {len(enriched)} chunks ({_latency['enrichment']:.0f}ms)")
    else:
        print("  [WARN] M5 not implemented -- using raw chunks (fallback)")

    # Step 3: Index (M2)
    print("\n[3/4] Indexing (BM25 + Dense)...")
    t0 = time.perf_counter()
    search = HybridSearch()
    search.index(all_chunks)
    _latency["indexing"] = (time.perf_counter() - t0) * 1000
    print(f"  Indexed ({_latency['indexing']:.0f}ms)")

    # Step 4: Reranker (M3)
    print("\n[4/4] Loading reranker...")
    t0 = time.perf_counter()
    reranker = CrossEncoderReranker()
    _latency["reranker_load"] = (time.perf_counter() - t0) * 1000

    return search, reranker


def run_query(query: str, search: HybridSearch, reranker: CrossEncoderReranker) -> tuple[str, list[str]]:
    """Run single query through pipeline."""
    # Search
    t0 = time.perf_counter()
    results = search.search(query)
    search_time = (time.perf_counter() - t0) * 1000

    # Rerank
    t0 = time.perf_counter()
    docs = [{"text": r.text, "score": r.score, "metadata": r.metadata} for r in results]
    reranked = reranker.rerank(query, docs, top_k=RERANK_TOP_K)
    rerank_time = (time.perf_counter() - t0) * 1000

    contexts = [r.text for r in reranked] if reranked else [r.text for r in results[:3]]

    # LLM Generation
    t0 = time.perf_counter()
    client = _get_openai_client()
    if client and contexts:
        try:
            context_str = "\n\n".join(contexts)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Tra loi CHI dua tren context. Neu khong co thong tin -> noi 'Khong tim thay thong tin.'"},
                    {"role": "user", "content": f"Context:\n{context_str}\n\nCau hoi: {query}"},
                ],
                max_tokens=300,
                temperature=0.1,
            )
            answer = resp.choices[0].message.content.strip()
        except Exception:
            answer = contexts[0] if contexts else "Khong tim thay thong tin."
    else:
        answer = contexts[0] if contexts else "Khong tim thay thong tin."
    generate_time = (time.perf_counter() - t0) * 1000

    return answer, contexts


def evaluate_pipeline(search: HybridSearch, reranker: CrossEncoderReranker):
    """Run evaluation on test set."""
    print("\n[Eval] Running queries...")
    test_set = load_test_set()
    questions, answers, all_contexts, ground_truths = [], [], [], []

    for i, item in enumerate(test_set):
        answer, contexts = run_query(item["question"], search, reranker)
        questions.append(item["question"])
        answers.append(answer)
        all_contexts.append(contexts)
        ground_truths.append(item["ground_truth"])
        print(f"  [{i+1}/{len(test_set)}] {item['question'][:50]}...")

    print("\n[Eval] Running RAGAS...")
    # Save evaluation inputs/outputs so we can run offline failure analysis
    try:
        import json
        with open("eval_outputs.json", "w", encoding="utf-8") as f:
            json.dump({
                "questions": questions,
                "answers": answers,
                "contexts": all_contexts,
                "ground_truths": ground_truths,
            }, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

    results = evaluate_ragas(questions, answers, all_contexts, ground_truths)

    print("\n" + "=" * 60)
    print("PRODUCTION RAG SCORES")
    print("=" * 60)
    for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        s = results.get(m, 0)
        status = "[PASS]" if s >= 0.75 else "[FAIL]"
        print(f"  {status} {m}: {s:.4f}")

    failures = failure_analysis(results.get("per_question", []))
    save_report(results, failures)

    # BONUS: Latency breakdown report
    print("\n" + "=" * 60)
    print("LATENCY BREAKDOWN")
    print("=" * 60)
    for step, ms in _latency.items():
        print(f"  {step:<20}: {ms:>8.0f} ms")
    total_latency = sum(_latency.values())
    print(f"  {'TOTAL':<20}: {total_latency:>8.0f} ms")

    return results


if __name__ == "__main__":
    start = time.time()
    search, reranker = build_pipeline()
    evaluate_pipeline(search, reranker)
    print(f"\nTotal: {time.time() - start:.1f}s")
