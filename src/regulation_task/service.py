from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .config import AppConfig, PipelinePaths
from .docx_parser import build_sop_chunks, extract_sop_sections
from .document_ai_ocr import DocumentAIOCR
from .llm_client import LLMClient
from .models import OCRDocument, PageText
from .query_flow import build_regulation_chunks, contextualize_sop_chunks, run_query_flow
from .reporting import write_json, write_pipeline_artifacts
from .retrieval import RegulationRetriever


ProgressCallback = Callable[[float, str], None]
LogCallback = Callable[[str], None]


def _load_ocr_documents(path: Path) -> list[OCRDocument]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    docs: list[OCRDocument] = []
    for item in payload:
        pages = [
            PageText(page_number=int(page["page_number"]), text=str(page["text"]))
            for page in item.get("pages", [])
        ]
        docs.append(OCRDocument(document_name=str(item["document_name"]), pages=pages))
    return docs


def run_ocr_extraction(
    config: AppConfig,
    paths: PipelinePaths,
    progress: ProgressCallback | None = None,
) -> None:
    paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    regulation_pdfs = sorted(paths.regulations_dir.glob("*.pdf"))
    if not regulation_pdfs:
        raise FileNotFoundError(f"No regulatory PDFs found in {paths.regulations_dir}")

    ocr = DocumentAIOCR(
        processor_name=config.docai_processor_name,
        api_endpoint=config.docai_api_endpoint,
        max_pages_per_request=config.docai_max_pages_per_request,
        imageless_mode=config.docai_imageless_mode,
    )

    ocr_docs = []
    total = len(regulation_pdfs)
    for idx, pdf_path in enumerate(regulation_pdfs, start=1):
        if progress:
            progress(
                (idx - 1) / total * 100.0,
                f"OCR {idx}/{total}: processing {pdf_path.name}",
            )
        ocr_docs.append(ocr.process_pdf(pdf_path))
        if progress:
            progress(
                idx / total * 100.0,
                f"OCR {idx}/{total}: completed {pdf_path.name}",
            )

    write_json(paths.artifacts_dir / "ocr_documents.json", [doc.to_dict() for doc in ocr_docs])
    if progress:
        progress(100.0, "OCR extraction finished.")


def run_embedding_queries(
    config: AppConfig,
    paths: PipelinePaths,
    top_k: int = 5,
    progress: ProgressCallback | None = None,
    log: LogCallback | None = None,
) -> None:
    paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    ocr_docs = _load_ocr_documents(paths.artifacts_dir / "ocr_documents.json")
    if not ocr_docs:
        raise FileNotFoundError(
            "OCR artifacts missing. Run OCR extraction first to create artifacts/ocr_documents.json."
        )
    if not paths.sop_docx.exists():
        raise FileNotFoundError(f"SOP DOCX not found: {paths.sop_docx}")

    llm = LLMClient(
        api_key=config.openai_api_key,
        model=config.openai_model,
        embedding_model=config.openai_embedding_model,
    )
    if log:
        log(f"Loaded {len(ocr_docs)} OCR documents from artifacts.")
    if progress:
        progress(5.0, "Loaded OCR artifacts.")

    sop_sections = extract_sop_sections(paths.sop_docx, max_sections=6)
    sop_chunks = build_sop_chunks(sop_sections)
    if log:
        log(f"Parsed SOP into {len(sop_sections)} sections and {len(sop_chunks)} chunks.")
    if progress:
        progress(20.0, "Parsed SOP sections/chunks.")

    sop_chunks = contextualize_sop_chunks(llm, sop_chunks, log=log)
    if progress:
        progress(45.0, "Contextualized SOP chunks.")

    regulation_chunks = build_regulation_chunks(ocr_docs)
    retriever = RegulationRetriever(llm, regulation_chunks)
    if progress:
        progress(60.0, "Built retrieval indexes.")
    if log:
        mode = "enabled" if retriever.embedding_enabled else "disabled"
        log(f"Embedding retrieval is {mode}.")

    query_results = run_query_flow(llm, retriever, sop_chunks, top_k=top_k, log=log)
    if progress:
        progress(90.0, "Completed query flow.")

    write_pipeline_artifacts(
        artifacts_dir=paths.artifacts_dir,
        ocr_docs=[doc.to_dict() for doc in ocr_docs],
        sop_sections=sop_sections,
        sop_chunks=sop_chunks,
        regulation_chunks=regulation_chunks,
        query_results=query_results,
    )
    if progress:
        progress(100.0, "Query analysis artifacts written.")

