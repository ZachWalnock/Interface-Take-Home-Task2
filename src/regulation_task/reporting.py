from __future__ import annotations

import json
from pathlib import Path

from .models import QueryResult, RegulationChunk, SOPChunk, SOPSection


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_pipeline_artifacts(
    artifacts_dir: Path,
    ocr_docs: list[dict],
    sop_sections: list[SOPSection],
    sop_chunks: list[SOPChunk],
    regulation_chunks: list[RegulationChunk],
    query_results: list[QueryResult],
) -> None:
    write_json(artifacts_dir / "ocr_documents.json", ocr_docs)
    write_json(artifacts_dir / "sop_sections.json", [s.to_dict() for s in sop_sections])
    write_json(artifacts_dir / "sop_chunks.json", [chunk.to_dict() for chunk in sop_chunks])
    write_json(
        artifacts_dir / "regulation_chunks.json",
        [{**chunk.to_dict(), "embedding": None} for chunk in regulation_chunks],
    )
    write_json(
        artifacts_dir / "regulation_embeddings.json",
        [
            {"chunk_id": chunk.chunk_id, "embedding": chunk.embedding}
            for chunk in regulation_chunks
            if chunk.embedding is not None
        ],
    )
    write_json(
        artifacts_dir / "query_results.json",
        [result.to_dict() for result in query_results],
    )

    assessments = [
        result.assessment for result in query_results if result.assessment is not None
    ]
    write_json(
        artifacts_dir / "analysis_report.json",
        {
            "summary": {
                "total_ocr_documents": len(ocr_docs),
                "total_ocr_pages": sum(len(doc.get("pages", [])) for doc in ocr_docs),
                "total_sop_sections": len(sop_sections),
                "total_sop_chunks": len(sop_chunks),
                "total_regulation_chunks": len(regulation_chunks),
                "total_embedded_chunks": len(
                    [chunk for chunk in regulation_chunks if chunk.embedding is not None]
                ),
                "total_query_results": len(query_results),
                "potential_violations": len(
                    [a for a in assessments if a and a.will_break_regulation]
                ),
                "high_severity": len(
                    [a for a in assessments if a and a.severity == "high"]
                ),
                "medium_severity": len(
                    [a for a in assessments if a and a.severity == "medium"]
                ),
                "low_severity": len(
                    [a for a in assessments if a and a.severity == "low"]
                ),
            },
            "query_results": [result.to_dict() for result in query_results],
        },
    )
