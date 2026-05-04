"""
Module 5: Enrichment Pipeline
==============================
Làm giàu chunks TRƯỚC khi embed: Summarize, HyQA, Contextual Prepend, Auto Metadata.

Test: pytest tests/test_m5.py
"""

import os, sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OPENAI_API_KEY


@dataclass
class EnrichedChunk:
    """Chunk đã được làm giàu."""
    original_text: str
    enriched_text: str
    summary: str
    hypothesis_questions: list[str]
    auto_metadata: dict
    method: str  # "contextual", "summary", "hyqa", "full"


def _get_openai_client():
    """Get OpenAI client if API key is available."""
    if OPENAI_API_KEY and OPENAI_API_KEY != "sk-placeholder" and len(OPENAI_API_KEY) > 10:
        try:
            from openai import OpenAI
            return OpenAI(api_key=OPENAI_API_KEY)
        except ImportError:
            return None
    return None


# ─── Technique 1: Chunk Summarization ────────────────────


def summarize_chunk(text: str) -> str:
    """
    Tạo summary ngắn cho chunk.
    Embed summary thay vì (hoặc cùng với) raw chunk → giảm noise.

    Args:
        text: Raw chunk text.

    Returns:
        Summary string (2-3 câu).
    """
    client = _get_openai_client()
    if client:
        # Option A: LLM summarization
        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Tom tat doan van sau trong 2-3 cau ngan gon bang tieng Viet."},
                    {"role": "user", "content": text},
                ],
                max_tokens=150,
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            pass

    # Option B: Extractive fallback (no API needed)
    sentences = text.split(". ")
    if len(sentences) >= 2:
        return ". ".join(sentences[:2]) + "."
    return text[:200] if len(text) > 200 else text


# ─── Technique 2: Hypothesis Question-Answer (HyQA) ─────


def generate_hypothesis_questions(text: str, n_questions: int = 3) -> list[str]:
    """
    Generate câu hỏi mà chunk có thể trả lời.
    Index cả questions lẫn chunk → query match tốt hơn (bridge vocabulary gap).

    Args:
        text: Raw chunk text.
        n_questions: Số câu hỏi cần generate.

    Returns:
        List of question strings.
    """
    client = _get_openai_client()
    if client:
        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": f"Dua tren doan van, tao {n_questions} cau hoi ma doan van co the tra loi. Tra ve moi cau hoi tren 1 dong."},
                    {"role": "user", "content": text},
                ],
                max_tokens=200,
            )
            questions = resp.choices[0].message.content.strip().split("\n")
            return [q.strip().lstrip("0123456789.-) ") for q in questions if q.strip()]
        except Exception:
            pass

    # Fallback: simple rule-based question generation
    questions = []
    if any(kw in text.lower() for kw in ["bao nhieu", "bao nhiêu", "so ngay", "số ngày", "ngay", "ngày"]):
        questions.append("Thoi gian/so luong quy dinh la bao nhieu?")
    if any(kw in text.lower() for kw in ["quy trinh", "quy trình", "buoc", "bước"]):
        questions.append("Quy trinh thuc hien nhu the nao?")
    if any(kw in text.lower() for kw in ["chinh sach", "chính sách", "quy dinh", "quy định"]):
        questions.append("Chinh sach/quy dinh cu the la gi?")
    if not questions:
        questions.append("Noi dung chinh cua doan van nay la gi?")
    return questions[:n_questions]


# ─── Technique 3: Contextual Prepend (Anthropic style) ──


def contextual_prepend(text: str, document_title: str = "") -> str:
    """
    Prepend context giải thích chunk nằm ở đâu trong document.
    Anthropic benchmark: giảm 49% retrieval failure (alone).

    Args:
        text: Raw chunk text.
        document_title: Tên document gốc.

    Returns:
        Text với context prepended.
    """
    client = _get_openai_client()
    if client:
        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "Viet 1 cau ngan mo ta doan van nay nam o dau trong tai lieu va noi ve chu de gi. Chi tra ve 1 cau."},
                    {"role": "user", "content": f"Tai lieu: {document_title}\n\nDoan van:\n{text}"},
                ],
                max_tokens=80,
            )
            context = resp.choices[0].message.content.strip()
            return f"{context}\n\n{text}"
        except Exception:
            pass

    # Fallback: prepend document title as context
    if document_title:
        context = f"Trich tu tai lieu: {document_title}."
        return f"{context}\n\n{text}"
    return text


# ─── Technique 4: Auto Metadata Extraction ──────────────


def extract_metadata(text: str) -> dict:
    """
    LLM extract metadata tự động: topic, entities, date_range, category.

    Args:
        text: Raw chunk text.

    Returns:
        Dict with extracted metadata fields.
    """
    import json as json_mod

    client = _get_openai_client()
    if client:
        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": 'Trich xuat metadata tu doan van. Tra ve JSON: {"topic": "...", "entities": ["..."], "category": "policy|hr|it|finance", "language": "vi|en"}'},
                    {"role": "user", "content": text},
                ],
                max_tokens=150,
            )
            content = resp.choices[0].message.content.strip()
            # Try to parse JSON from response
            if "{" in content:
                json_str = content[content.index("{"):content.rindex("}") + 1]
                return json_mod.loads(json_str)
        except Exception:
            pass

    # Fallback: simple keyword-based metadata extraction
    text_lower = text.lower()
    category = "policy"
    if any(kw in text_lower for kw in ["it", "vpn", "email", "password", "mat khau", "mật khẩu", "phan mem", "phần mềm"]):
        category = "it"
    elif any(kw in text_lower for kw in ["nhan vien", "nhân viên", "nghi phep", "nghỉ phép", "luong", "lương", "thai san", "thai sản"]):
        category = "hr"
    elif any(kw in text_lower for kw in ["tai chinh", "tài chính", "thanh toan", "thanh toán", "thue", "thuế", "hoa don", "hóa đơn"]):
        category = "finance"

    # Extract simple entities (capitalized words)
    words = text.split()
    entities = list(set(w for w in words if len(w) > 2 and w[0].isupper()))[:5]

    return {
        "topic": category,
        "entities": entities,
        "category": category,
        "language": "vi",
    }


# ─── Full Enrichment Pipeline ────────────────────────────


def enrich_chunks(
    chunks: list[dict],
    methods: list[str] | None = None,
) -> list[EnrichedChunk]:
    """
    Chạy enrichment pipeline trên danh sách chunks.

    Args:
        chunks: List of {"text": str, "metadata": dict}
        methods: List of methods to apply. Default: ["contextual", "hyqa", "metadata"]
                 Options: "summary", "hyqa", "contextual", "metadata", "full"

    Returns:
        List of EnrichedChunk objects.
    """
    if methods is None:
        methods = ["contextual", "hyqa", "metadata"]

    enriched: list[EnrichedChunk] = []

    for chunk in chunks:
        text = chunk["text"]
        chunk_meta = chunk.get("metadata", {})
        doc_title = chunk_meta.get("source", "")

        summary = ""
        questions: list[str] = []
        enriched_text = text
        auto_meta: dict = {}

        # Apply selected methods
        if "summary" in methods or "full" in methods:
            summary = summarize_chunk(text)

        if "hyqa" in methods or "full" in methods:
            questions = generate_hypothesis_questions(text)

        if "contextual" in methods or "full" in methods:
            enriched_text = contextual_prepend(text, doc_title)

        if "metadata" in methods or "full" in methods:
            auto_meta = extract_metadata(text)

        enriched.append(EnrichedChunk(
            original_text=text,
            enriched_text=enriched_text,
            summary=summary,
            hypothesis_questions=questions,
            auto_metadata={**chunk_meta, **auto_meta},
            method="+".join(methods),
        ))

    return enriched


# ─── Main ────────────────────────────────────────────────

if __name__ == "__main__":
    sample = "Nhan vien chinh thuc duoc nghi phep nam 12 ngay lam viec moi nam. So ngay nghi phep tang them 1 ngay cho moi 5 nam tham nien cong tac."

    print("=== Enrichment Pipeline Demo ===\n")
    print(f"Original: {sample}\n")

    s = summarize_chunk(sample)
    print(f"Summary: {s}\n")

    qs = generate_hypothesis_questions(sample)
    print(f"HyQA questions: {qs}\n")

    ctx = contextual_prepend(sample, "So tay nhan vien VinUni 2024")
    print(f"Contextual: {ctx}\n")

    meta = extract_metadata(sample)
    print(f"Auto metadata: {meta}")
