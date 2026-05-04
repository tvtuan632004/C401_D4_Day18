"""Module 4: RAGAS Evaluation — 4 metrics + failure analysis."""

import os, sys, json
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TEST_SET_PATH


@dataclass
class EvalResult:
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float


def load_test_set(path: str = TEST_SET_PATH) -> list[dict]:
    """Load test set from JSON. (Đã implement sẵn)"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate_ragas(questions: list[str], answers: list[str],
                   contexts: list[list[str]], ground_truths: list[str]) -> dict:
    """Run RAGAS evaluation with 4 metrics."""
    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
        from datasets import Dataset

        # Compatibility shim: some LangChain/OpenAI embeddings expose
        # `embed_documents`/`embed_texts` but not `embed_query` which
        # RAGAS (or other libs) expect. If OpenAIEmbeddings exists and
        # lacks `embed_query`, add thin wrappers that delegate to the
        # newer API to avoid AttributeError at runtime.
        try:
            # Try common import paths for OpenAIEmbeddings
            from langchain.embeddings.openai import OpenAIEmbeddings as _OAI
        except Exception:
            try:
                from langchain_openai.embeddings.base import OpenAIEmbeddings as _OAI
            except Exception:
                _OAI = None

        def _patch_class(cls):
            if not hasattr(cls, "embed_query"):
                def _embed_query(self, text: str, **kwargs):
                    if hasattr(self, "embed_documents"):
                        return self.embed_documents([text], **kwargs)[0]
                    if hasattr(self, "embed_texts"):
                        return list(self.embed_texts([text], **kwargs))[0]
                    raise AttributeError("No embedding method available to compute single-query embedding")

                async def _aembed_query(self, text: str, **kwargs):
                    if hasattr(self, "aembed_documents"):
                        return (await self.aembed_documents([text], **kwargs))[0]
                    if hasattr(self, "aembed_texts"):
                        return (await self.aembed_texts([text], **kwargs))[0]
                    return _embed_query(self, text, **kwargs)

                try:
                    setattr(cls, "embed_query", _embed_query)
                    setattr(cls, "aembed_query", _aembed_query)
                except Exception:
                    pass
            # Also ensure batch methods exist (embed_documents / aembed_documents)
            if not hasattr(cls, "embed_documents"):
                def _embed_documents(self, texts, **kwargs):
                    if hasattr(self, "embed_texts"):
                        return list(self.embed_texts(texts, **kwargs))
                    if hasattr(self, "embed_query"):
                        return [self.embed_query(t, **kwargs) for t in texts]
                    raise AttributeError("No embedding method available to compute document embeddings")

                async def _aembed_documents(self, texts, **kwargs):
                    if hasattr(self, "aembed_texts"):
                        return list(await self.aembed_texts(texts, **kwargs))
                    if hasattr(self, "aembed_query"):
                        results = []
                        for t in texts:
                            results.append(await self.aembed_query(t, **kwargs))
                        return results
                    # Fallback to sync wrapper
                    return _embed_documents(self, texts, **kwargs)

                try:
                    setattr(cls, "embed_documents", _embed_documents)
                    setattr(cls, "aembed_documents", _aembed_documents)
                except Exception:
                    pass

        # Patch known OpenAIEmbeddings classes if present
        if _OAI is not None:
            _patch_class(_OAI)

        # Also scan already-imported modules for other OpenAIEmbeddings definitions
        import sys, inspect
        for mod in list(sys.modules.values()):
            try:
                for name, obj in getattr(mod, "__dict__", {}).items():
                    if name == "OpenAIEmbeddings" and inspect.isclass(obj):
                        _patch_class(obj)
            except Exception:
                continue

        # Build dataset in RAGAS format
        dataset = Dataset.from_dict({
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        })

        # Run RAGAS evaluation
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        )

        # Extract per-question results from pandas DataFrame
        df = result.to_pandas()
        per_question: list[EvalResult] = []
        for _, row in df.iterrows():
            per_question.append(EvalResult(
                question=str(row.get("question", "")),
                answer=str(row.get("answer", "")),
                contexts=list(row.get("contexts", [])),
                ground_truth=str(row.get("ground_truth", "")),
                faithfulness=float(row.get("faithfulness", 0.0)),
                answer_relevancy=float(row.get("answer_relevancy", 0.0)),
                context_precision=float(row.get("context_precision", 0.0)),
                context_recall=float(row.get("context_recall", 0.0)),
            ))

        return {
            # Some RAGAS result objects don't implement `.get`; compute
            # aggregates from the DataFrame as a fallback.
            "faithfulness": float(result.get("faithfulness", 0.0)) if hasattr(result, "get") else float(df["faithfulness"].mean()) if "faithfulness" in df.columns else 0.0,
            "answer_relevancy": float(result.get("answer_relevancy", 0.0)) if hasattr(result, "get") else float(df["answer_relevancy"].mean()) if "answer_relevancy" in df.columns else 0.0,
            "context_precision": float(result.get("context_precision", 0.0)) if hasattr(result, "get") else float(df["context_precision"].mean()) if "context_precision" in df.columns else 0.0,
            "context_recall": float(result.get("context_recall", 0.0)) if hasattr(result, "get") else float(df["context_recall"].mean()) if "context_recall" in df.columns else 0.0,
            "per_question": per_question,
        }

    except ImportError:
        # Fallback: simple similarity-based evaluation when RAGAS is not installed
        print("  [WARN] RAGAS not installed, using simple fallback evaluation")
        return _fallback_evaluate(questions, answers, contexts, ground_truths)
    except Exception as e:
        print(f"  [WARN] RAGAS evaluation failed: {e}, using fallback")
        return _fallback_evaluate(questions, answers, contexts, ground_truths)


def _fallback_evaluate(questions: list[str], answers: list[str],
                       contexts: list[list[str]], ground_truths: list[str]) -> dict:
    """Simple fallback evaluation when RAGAS is not available."""
    per_question: list[EvalResult] = []

    for q, a, ctx, gt in zip(questions, answers, contexts, ground_truths):
        # Simple text overlap metrics
        gt_words = set(gt.lower().split())
        a_words = set(a.lower().split())
        ctx_text = " ".join(ctx).lower()
        ctx_words = set(ctx_text.split())

        # Faithfulness: how much of answer is in context
        if a_words:
            faith = len(a_words & ctx_words) / len(a_words)
        else:
            faith = 0.0

        # Answer Relevancy: overlap between answer and ground truth
        if gt_words:
            relevancy = len(a_words & gt_words) / len(gt_words)
        else:
            relevancy = 0.0

        # Context Precision: how much context is relevant to ground truth
        if ctx_words:
            precision = len(ctx_words & gt_words) / len(ctx_words)
        else:
            precision = 0.0

        # Context Recall: how much ground truth is in context
        if gt_words:
            recall = len(ctx_words & gt_words) / len(gt_words)
        else:
            recall = 0.0

        per_question.append(EvalResult(
            question=q, answer=a, contexts=ctx, ground_truth=gt,
            faithfulness=round(faith, 4),
            answer_relevancy=round(relevancy, 4),
            context_precision=round(precision, 4),
            context_recall=round(recall, 4),
        ))

    # Aggregate scores
    n = len(per_question) if per_question else 1
    return {
        "faithfulness": round(sum(r.faithfulness for r in per_question) / n, 4),
        "answer_relevancy": round(sum(r.answer_relevancy for r in per_question) / n, 4),
        "context_precision": round(sum(r.context_precision for r in per_question) / n, 4),
        "context_recall": round(sum(r.context_recall for r in per_question) / n, 4),
        "per_question": per_question,
    }


def failure_analysis(eval_results: list[EvalResult], bottom_n: int = 10) -> list[dict]:
    """Analyze bottom-N worst questions using Diagnostic Tree."""
    if not eval_results:
        return []

    # 1. Calculate average score for each result
    scored_results: list[tuple[float, EvalResult]] = []
    for result in eval_results:
        avg_score = (
            result.faithfulness
            + result.answer_relevancy
            + result.context_precision
            + result.context_recall
        ) / 4.0
        scored_results.append((avg_score, result))

    # 2. Sort by avg_score ascending (worst first) → take bottom_n
    scored_results.sort(key=lambda x: x[0])
    bottom = scored_results[:bottom_n]

    # 3. Diagnose each failed question using Diagnostic Tree
    failures: list[dict] = []
    for avg_score, result in bottom:
        # Find worst metric
        metrics = {
            "faithfulness": result.faithfulness,
            "answer_relevancy": result.answer_relevancy,
            "context_precision": result.context_precision,
            "context_recall": result.context_recall,
        }
        worst_metric = min(metrics, key=metrics.get)  # type: ignore[arg-type]
        worst_score = metrics[worst_metric]

        # Map worst metric to diagnosis and suggested fix
        diagnosis_map = {
            "faithfulness": (
                "LLM hallucinating",
                "Tighten prompt, lower temperature",
            ),
            "context_recall": (
                "Missing relevant chunks",
                "Improve chunking or add BM25 hybrid search",
            ),
            "context_precision": (
                "Too many irrelevant chunks",
                "Add reranking or metadata filter",
            ),
            "answer_relevancy": (
                "Answer doesn't match question",
                "Improve prompt template",
            ),
        }

        diagnosis, suggested_fix = diagnosis_map.get(
            worst_metric, ("Unknown issue", "Review pipeline")
        )

        failures.append({
            "question": result.question,
            "avg_score": round(avg_score, 4),
            "worst_metric": worst_metric,
            "score": round(worst_score, 4),
            "diagnosis": diagnosis,
            "suggested_fix": suggested_fix,
        })

    return failures


def save_report(results: dict, failures: list[dict], path: str = "ragas_report.json"):
    """Save evaluation report to JSON. (Đã implement sẵn)"""
    report = {
        "aggregate": {k: v for k, v in results.items() if k != "per_question"},
        "num_questions": len(results.get("per_question", [])),
        "failures": failures,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Report saved to {path}")


if __name__ == "__main__":
    test_set = load_test_set()
    print(f"Loaded {len(test_set)} test questions")
    print("Run pipeline.py first to generate answers, then call evaluate_ragas().")
