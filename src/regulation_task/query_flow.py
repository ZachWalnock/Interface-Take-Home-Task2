from __future__ import annotations

import re
from typing import Callable

from .llm_client import LLMClient, LLMQuotaError
from .models import (
    ComplianceAssessment,
    OCRDocument,
    QueryResult,
    RegulationChunk,
    SOPChunk,
)
from .retrieval import RegulationRetriever

CONTEXT_SYSTEM_PROMPT = """You are preparing contextual RAG chunks.
Given one SOP chunk and the broader SOP context, return strict JSON:
{
  "context_note": "2-4 sentences that situate the chunk in the full SOP"
}
Rules:
- Focus on process stage, purpose, dependencies, and safety intent.
- Do not repeat the chunk verbatim.
- Keep it factual and concise."""

ASSESS_SYSTEM_PROMPT = """You are a compliance analyst.
Given one SOP chunk and retrieved regulation text, decide if the SOP chunk appears to violate regulations.
Return strict JSON:
{
  "will_break_regulation": true,
  "severity": "high|medium|low|none",
  "summary": "short verdict",
  "rationale": "evidence-based explanation",
  "suggested_adjustment": "specific SOP change",
  "supporting_chunk_ids": ["id1", "id2"],
  "confidence": 0.0
}
Rules:
- Base judgment only on provided retrieved regulation chunks.
- If evidence is weak, set will_break_regulation false and severity none/low.
- supporting_chunk_ids must be from the provided retrieval lists."""


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", name.lower()).strip("-")
    return slug[:80]


def _split_text_words(text: str, max_words: int, overlap_words: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if max_words <= 0:
        raise ValueError("max_words must be greater than 0.")
    overlap_words = max(0, min(overlap_words, max_words - 1))
    step = max_words - overlap_words

    chunks: list[str] = []
    for start in range(0, len(words), step):
        end = start + max_words
        chunk_text = " ".join(words[start:end]).strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end >= len(words):
            break
    return chunks


def build_regulation_chunks(
    ocr_documents: list[OCRDocument],
    max_words: int = 220,
    overlap_words: int = 40,
) -> list[RegulationChunk]:
    chunks: list[RegulationChunk] = []
    for document in ocr_documents:
        doc_slug = _slugify(document.document_name)
        for page in document.pages:
            page_text = " ".join(page.text.split()).strip()
            if not page_text:
                continue
            page_chunks = _split_text_words(page_text, max_words, overlap_words)
            for chunk_index, chunk_text in enumerate(page_chunks, start=1):
                chunks.append(
                    RegulationChunk(
                        chunk_id=f"{doc_slug}-p{page.page_number}-ch{chunk_index}",
                        document_name=document.document_name,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        text=chunk_text,
                    )
                )
    return chunks


def _build_document_context(sop_chunks: list[SOPChunk], max_chars: int = 12000) -> str:
    lines = []
    current_section = None
    for chunk in sop_chunks:
        if chunk.section_id != current_section:
            current_section = chunk.section_id
            lines.append(f"Section {chunk.section_index}: {chunk.section_title}")
        lines.append(f"- {chunk.text}")
    context_text = "\n".join(lines)
    return context_text[:max_chars]


def contextualize_sop_chunks(
    llm: LLMClient,
    sop_chunks: list[SOPChunk],
    log: Callable[[str], None] | None = None,
) -> list[SOPChunk]:
    document_context = _build_document_context(sop_chunks)
    llm_available = True
    total = len(sop_chunks)
    for idx, chunk in enumerate(sop_chunks, start=1):
        if not llm_available:
            chunk.contextual_note = ""
            chunk.preprocessed_text = chunk.text
            if log:
                log(
                    f"[context {idx}/{total}] {chunk.chunk_id}: skipped "
                    "(LLM unavailable, using raw chunk)."
                )
            continue

        if log:
            log(f"[context {idx}/{total}] {chunk.chunk_id}: requesting contextual note...")
        user_prompt = (
            f"Full SOP context:\n{document_context}\n\n"
            f"SOP chunk to situate:\n"
            f"Section: {chunk.section_title}\n"
            f"Chunk Type: {chunk.chunk_type}\n"
            f"Chunk Text:\n{chunk.text}"
        )
        try:
            result = llm.json_completion(CONTEXT_SYSTEM_PROMPT, user_prompt)
            context_note = str(result.get("context_note", "")).strip()
            if log:
                note_preview = context_note[:90] + ("..." if len(context_note) > 90 else "")
                log(
                    f"[context {idx}/{total}] {chunk.chunk_id}: received note "
                    f"({len(context_note)} chars): {note_preview}"
                )
        except LLMQuotaError:
            llm_available = False
            context_note = ""
            if log:
                log(
                    f"[context {idx}/{total}] {chunk.chunk_id}: quota hit; "
                    "fallback to raw chunks for remaining items."
                )

        chunk.contextual_note = context_note
        if context_note:
            chunk.preprocessed_text = (
                f"Section: {chunk.section_title}\n"
                f"Context: {context_note}\n"
                f"Chunk:\n{chunk.text}"
            )
        else:
            chunk.preprocessed_text = chunk.text
    return sop_chunks


def _format_matches(name: str, matches) -> str:
    lines = [f"{name}:"]
    for match in matches:
        lines.append(
            f"- [{match.chunk_id}] {match.document_name} p.{match.page_number} "
            f"(score={match.score:.4f})"
        )
        lines.append(f"  {match.text}")
    return "\n".join(lines)


def _fallback_assessment(embedding_matches, bm25_matches) -> ComplianceAssessment:
    supporting = [m.chunk_id for m in embedding_matches[:2]] + [
        m.chunk_id for m in bm25_matches[:2]
    ]
    return ComplianceAssessment(
        will_break_regulation=False,
        severity="low",
        summary="Manual compliance review required",
        rationale=(
            "LLM analysis was unavailable. Review retrieved regulation chunks "
            "to determine compliance impact."
        ),
        suggested_adjustment="Manually compare SOP chunk with cited regulation text.",
        supporting_chunk_ids=supporting,
        confidence=0.05,
    )


def analyze_chunk_compliance(
    llm: LLMClient,
    chunk: SOPChunk,
    embedding_matches,
    bm25_matches,
    log: Callable[[str], None] | None = None,
) -> ComplianceAssessment:
    if log:
        log(
            f"[analysis] {chunk.chunk_id}: LLM compliance check with "
            f"{len(embedding_matches)} embedding + {len(bm25_matches)} BM25 matches."
        )
    user_prompt = (
        f"SOP chunk id: {chunk.chunk_id}\n"
        f"Section: {chunk.section_title}\n"
        f"Chunk text:\n{chunk.text}\n\n"
        f"Contextualized chunk:\n{chunk.preprocessed_text}\n\n"
        f"{_format_matches('Embedding Retrieval', embedding_matches)}\n\n"
        f"{_format_matches('BM25 Retrieval', bm25_matches)}"
    )

    try:
        result = llm.json_completion(ASSESS_SYSTEM_PROMPT, user_prompt)
    except LLMQuotaError:
        if log:
            log(f"[analysis] {chunk.chunk_id}: quota hit; returning manual-review fallback.")
        return _fallback_assessment(embedding_matches, bm25_matches)

    valid_ids = {m.chunk_id for m in embedding_matches} | {m.chunk_id for m in bm25_matches}
    supporting = [
        str(item) for item in result.get("supporting_chunk_ids", []) if str(item) in valid_ids
    ]

    assessment = ComplianceAssessment(
        will_break_regulation=bool(result.get("will_break_regulation", False)),
        severity=str(result.get("severity", "none")).lower(),
        summary=str(result.get("summary", "")).strip(),
        rationale=str(result.get("rationale", "")).strip(),
        suggested_adjustment=str(result.get("suggested_adjustment", "")).strip(),
        supporting_chunk_ids=supporting,
        confidence=float(result.get("confidence", 0.0) or 0.0),
    )
    if log:
        log(
            f"[analysis] {chunk.chunk_id}: result="
            f"{assessment.will_break_regulation}, severity={assessment.severity}, "
            f"confidence={assessment.confidence:.2f}"
        )
    return assessment


def run_query_flow(
    llm: LLMClient,
    retriever: RegulationRetriever,
    sop_chunks: list[SOPChunk],
    top_k: int = 5,
    log: Callable[[str], None] | None = None,
) -> list[QueryResult]:
    results: list[QueryResult] = []
    total = len(sop_chunks)
    for idx, chunk in enumerate(sop_chunks, start=1):
        if log:
            log(f"[query {idx}/{total}] {chunk.chunk_id}: running retrieval...")
        query_text = chunk.preprocessed_text or chunk.text
        embedding_matches = retriever.search_embedding(query_text, top_k=top_k)
        bm25_matches = retriever.search_bm25(query_text, top_k=top_k)
        if log:
            log(
                f"[query {idx}/{total}] {chunk.chunk_id}: "
                f"retrieved {len(embedding_matches)} embedding + {len(bm25_matches)} BM25."
            )
        assessment = analyze_chunk_compliance(
            llm=llm,
            chunk=chunk,
            embedding_matches=embedding_matches,
            bm25_matches=bm25_matches,
            log=log,
        )

        results.append(
            QueryResult(
                sop_chunk_id=chunk.chunk_id,
                section_id=chunk.section_id,
                section_index=chunk.section_index,
                section_title=chunk.section_title,
                chunk_type=chunk.chunk_type,
                chunk_text=chunk.text,
                contextual_note=chunk.contextual_note,
                preprocessed_chunk_text=chunk.preprocessed_text or chunk.text,
                embedding_matches=embedding_matches,
                bm25_matches=bm25_matches,
                assessment=assessment,
            )
        )
    return results
