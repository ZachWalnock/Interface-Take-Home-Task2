from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PageText:
    page_number: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OCRDocument:
    document_name: str
    pages: list[PageText]

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_name": self.document_name,
            "pages": [page.to_dict() for page in self.pages],
        }


@dataclass
class SOPPage:
    page_number: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SOPSection:
    section_id: str
    section_index: int
    title: str
    paragraphs: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RegulationChunk:
    chunk_id: str
    document_name: str
    page_number: int
    chunk_index: int
    text: str
    embedding: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SOPChunk:
    chunk_id: str
    section_id: str
    section_index: int
    section_title: str
    chunk_index: int
    chunk_type: str
    source_paragraph_indexes: list[int]
    text: str
    contextual_note: str = ""
    preprocessed_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalMatch:
    chunk_id: str
    document_name: str
    page_number: int
    method: str
    score: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ComplianceAssessment:
    will_break_regulation: bool
    severity: str
    summary: str
    rationale: str
    suggested_adjustment: str
    supporting_chunk_ids: list[str] = field(default_factory=list)
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QueryResult:
    sop_chunk_id: str
    section_id: str
    section_index: int
    section_title: str
    chunk_type: str
    chunk_text: str
    contextual_note: str
    preprocessed_chunk_text: str
    embedding_matches: list[RetrievalMatch] = field(default_factory=list)
    bm25_matches: list[RetrievalMatch] = field(default_factory=list)
    assessment: ComplianceAssessment | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sop_chunk_id": self.sop_chunk_id,
            "section_id": self.section_id,
            "section_index": self.section_index,
            "section_title": self.section_title,
            "chunk_type": self.chunk_type,
            "chunk_text": self.chunk_text,
            "contextual_note": self.contextual_note,
            "preprocessed_chunk_text": self.preprocessed_chunk_text,
            "embedding_matches": [match.to_dict() for match in self.embedding_matches],
            "bm25_matches": [match.to_dict() for match in self.bm25_matches],
            "assessment": self.assessment.to_dict() if self.assessment else None,
        }
