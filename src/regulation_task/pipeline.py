from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from .config import AppConfig, PipelinePaths
from .document_ai_ocr import DocumentAIOCR
from .docx_parser import build_sop_chunks, extract_sop_sections
from .llm_client import LLMClient
from .query_flow import (
    build_regulation_chunks,
    contextualize_sop_chunks,
    run_query_flow,
)
from .reporting import write_json, write_pipeline_artifacts
from .retrieval import RegulationRetriever


class CompliancePipeline:
    def __init__(self, config: AppConfig, paths: PipelinePaths) -> None:
        self.config = config
        self.paths = paths
        self.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)

        self.llm = LLMClient(
            api_key=config.openai_api_key,
            model=config.openai_model,
            embedding_model=config.openai_embedding_model,
        )
        self.ocr = DocumentAIOCR(
            processor_name=config.docai_processor_name,
            api_endpoint=config.docai_api_endpoint,
            max_pages_per_request=config.docai_max_pages_per_request,
            imageless_mode=config.docai_imageless_mode,
        )

    def run(self) -> None:
        regulation_pdfs = sorted(self.paths.regulations_dir.glob("*.pdf"))
        if not regulation_pdfs:
            raise FileNotFoundError(f"No regulatory PDFs found in {self.paths.regulations_dir}")
        if not self.paths.sop_docx.exists():
            raise FileNotFoundError(f"SOP DOCX not found: {self.paths.sop_docx}")

        ocr_docs = []
        for pdf_path in tqdm(regulation_pdfs, desc="OCR regulations"):
            ocr_docs.append(self.ocr.process_pdf(pdf_path))
        # Persist OCR output immediately so it is available even if later stages fail.
        write_json(
            self.paths.artifacts_dir / "ocr_documents.json",
            [doc.to_dict() for doc in ocr_docs],
        )

        sop_sections = extract_sop_sections(self.paths.sop_docx, max_sections=6)
        sop_chunks = build_sop_chunks(sop_sections)
        sop_chunks = contextualize_sop_chunks(self.llm, sop_chunks)
        regulation_chunks = build_regulation_chunks(ocr_docs)

        retriever = RegulationRetriever(self.llm, regulation_chunks)
        query_results = run_query_flow(
            llm=self.llm,
            retriever=retriever,
            sop_chunks=sop_chunks,
            top_k=5,
        )

        write_pipeline_artifacts(
            artifacts_dir=self.paths.artifacts_dir,
            ocr_docs=[doc.to_dict() for doc in ocr_docs],
            sop_sections=sop_sections,
            sop_chunks=sop_chunks,
            regulation_chunks=regulation_chunks,
            query_results=query_results,
        )

    @staticmethod
    def from_defaults() -> "CompliancePipeline":
        return CompliancePipeline(config=AppConfig.from_env(), paths=PipelinePaths.defaults())


def resolve_paths(
    sop_docx: str | Path | None = None,
    regulations_dir: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
) -> PipelinePaths:
    defaults = PipelinePaths.defaults()
    return PipelinePaths(
        sop_docx=Path(sop_docx) if sop_docx else defaults.sop_docx,
        regulations_dir=Path(regulations_dir) if regulations_dir else defaults.regulations_dir,
        artifacts_dir=Path(artifacts_dir) if artifacts_dir else defaults.artifacts_dir,
    )
