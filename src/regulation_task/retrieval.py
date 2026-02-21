from __future__ import annotations

from collections import Counter
import math
import re
from typing import Sequence

from .llm_client import LLMClient, LLMQuotaError
from .models import RegulationChunk, RetrievalMatch


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(_dot(v, v))


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    denom = _norm(a) * _norm(b)
    if denom == 0:
        return 0.0
    return _dot(a, b) / denom


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z][a-zA-Z0-9]{1,}", text.lower())


class BM25Index:
    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = tokenized_docs
        self.k1 = k1
        self.b = b
        self.doc_freq: dict[str, int] = {}
        self.doc_term_freqs: list[Counter[str]] = []
        self.doc_lengths: list[int] = []

        for tokens in self.docs:
            tf = Counter(tokens)
            self.doc_term_freqs.append(tf)
            self.doc_lengths.append(len(tokens))
            for term in tf:
                self.doc_freq[term] = self.doc_freq.get(term, 0) + 1

        self.n_docs = len(self.docs)
        self.avgdl = (
            sum(self.doc_lengths) / self.n_docs if self.n_docs > 0 else 0.0
        )

    def _idf(self, term: str) -> float:
        n_qi = self.doc_freq.get(term, 0)
        if self.n_docs == 0:
            return 0.0
        return math.log(1 + (self.n_docs - n_qi + 0.5) / (n_qi + 0.5))

    def scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.n_docs
        unique_terms = set(query_tokens)
        for idx, tf in enumerate(self.doc_term_freqs):
            dl = self.doc_lengths[idx]
            norm = self.k1 * (1 - self.b + self.b * (dl / self.avgdl)) if self.avgdl else 0.0
            score = 0.0
            for term in unique_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self._idf(term)
                score += idf * (f * (self.k1 + 1)) / (f + norm)
            scores[idx] = score
        return scores


class RegulationRetriever:
    def __init__(self, llm: LLMClient, chunks: list[RegulationChunk]) -> None:
        self.llm = llm
        self.chunks = chunks
        self.embedding_enabled = True
        self.tokenized_chunks = [_tokenize(chunk.text) for chunk in chunks]
        self.bm25 = BM25Index(self.tokenized_chunks) if self.tokenized_chunks else None
        self._embed_chunks()

    def _embed_chunks(self, batch_size: int = 64) -> None:
        if not self.chunks:
            return
        try:
            for start in range(0, len(self.chunks), batch_size):
                batch = self.chunks[start : start + batch_size]
                embeddings = self.llm.embed_texts([chunk.text for chunk in batch])
                for chunk, embedding in zip(batch, embeddings):
                    chunk.embedding = embedding
        except LLMQuotaError:
            self.embedding_enabled = False
            for chunk in self.chunks:
                chunk.embedding = None

    def search_embedding(self, query_text: str, top_k: int = 5) -> list[RetrievalMatch]:
        if not self.chunks:
            return []
        if not self.embedding_enabled:
            return []
        try:
            query_embedding = self.llm.embed_texts([query_text])[0]
        except LLMQuotaError:
            self.embedding_enabled = False
            return []

        scored: list[tuple[float, RegulationChunk]] = []
        for chunk in self.chunks:
            if chunk.embedding is None:
                continue
            scored.append((_cosine_similarity(query_embedding, chunk.embedding), chunk))
        scored.sort(key=lambda item: item[0], reverse=True)

        return [
            RetrievalMatch(
                chunk_id=chunk.chunk_id,
                document_name=chunk.document_name,
                page_number=chunk.page_number,
                method="embedding",
                score=score,
                text=chunk.text,
            )
            for score, chunk in scored[:top_k]
        ]

    def search_bm25(self, query_text: str, top_k: int = 5) -> list[RetrievalMatch]:
        if not self.chunks or self.bm25 is None:
            return []

        query_tokens = _tokenize(query_text)
        if not query_tokens:
            return []

        raw_scores = self.bm25.scores(query_tokens)
        ranked = sorted(
            zip(raw_scores, self.chunks),
            key=lambda item: item[0],
            reverse=True,
        )

        return [
            RetrievalMatch(
                chunk_id=chunk.chunk_id,
                document_name=chunk.document_name,
                page_number=chunk.page_number,
                method="bm25",
                score=float(score),
                text=chunk.text,
            )
            for score, chunk in ranked[:top_k]
        ]
