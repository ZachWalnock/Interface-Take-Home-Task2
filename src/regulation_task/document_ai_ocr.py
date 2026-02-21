from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re
import time

from google.api_core.exceptions import InvalidArgument, RetryError, ServiceUnavailable
from google.cloud import documentai
from google.api_core.client_options import ClientOptions

try:
    from pypdf import PdfReader, PdfWriter
except ImportError as exc:
    raise ImportError(
        "Missing dependency 'pypdf'. Install project dependencies with: "
        "pip install -r requirements.txt"
    ) from exc

from .models import OCRDocument, PageText


def _build_pdf_chunk(reader: PdfReader, start_idx: int, end_idx: int) -> bytes:
    writer = PdfWriter()
    for page_idx in range(start_idx, end_idx):
        writer.add_page(reader.pages[page_idx])
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _next_chunk_size_from_error(error_text: str, current_size: int) -> int:
    match = re.search(r"exceed the limit:\s*(\d+)\s*got\s*(\d+)", error_text, re.IGNORECASE)
    if match:
        parsed_limit = int(match.group(1))
        if 0 < parsed_limit < current_size:
            return parsed_limit
    return max(1, current_size // 2)


def _text_from_anchor(anchor: documentai.Document.TextAnchor, text: str) -> str:
    if not anchor.text_segments:
        return ""
    parts: list[str] = []
    for segment in anchor.text_segments:
        start_idx = int(segment.start_index) if segment.start_index else 0
        end_idx = int(segment.end_index)
        parts.append(text[start_idx:end_idx])
    return "".join(parts)


class DocumentAIOCR:
    def __init__(
        self,
        processor_name: str,
        api_endpoint: str | None = None,
        max_pages_per_request: int = 30,
        imageless_mode: bool = True,
    ) -> None:
        self.processor_name = processor_name
        self.api_endpoint = api_endpoint or "documentai.googleapis.com"
        self.max_pages_per_request = max_pages_per_request
        self.imageless_mode = imageless_mode
        self.client = documentai.DocumentProcessorServiceClient(
            client_options=ClientOptions(api_endpoint=self.api_endpoint)
        )

    def _process_chunk(self, pdf_chunk_bytes: bytes) -> documentai.Document:
        raw_document = documentai.RawDocument(
            content=pdf_chunk_bytes,
            mime_type="application/pdf",
        )
        request = documentai.ProcessRequest(
            name=self.processor_name,
            raw_document=raw_document,
        )
        if hasattr(request, "imageless_mode"):
            request.imageless_mode = self.imageless_mode
        for attempt in range(3):
            try:
                result = self.client.process_document(
                    request=request,
                    retry=None,
                    timeout=90.0,
                )
                return result.document
            except ServiceUnavailable as exc:
                error_text = str(exc)
                is_dns_error = (
                    "DNS resolution failed" in error_text
                    or "Could not contact DNS servers" in error_text
                )
                if is_dns_error:
                    raise RuntimeError(
                        "Document AI endpoint DNS resolution failed for "
                        f"{self.api_endpoint}. Check network/DNS access from this environment."
                    ) from exc
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
            except RetryError as exc:
                error_text = str(exc)
                if (
                    "DNS resolution failed" in error_text
                    or "Could not contact DNS servers" in error_text
                ):
                    raise RuntimeError(
                        "Document AI endpoint DNS resolution failed for "
                        f"{self.api_endpoint}. Check network/DNS access from this environment."
                    ) from exc
                raise

        raise RuntimeError("Unexpected OCR failure while processing PDF chunk.")

    def process_pdf(self, pdf_path: Path) -> OCRDocument:
        if self.max_pages_per_request <= 0:
            raise ValueError("max_pages_per_request must be greater than 0.")

        reader = PdfReader(str(pdf_path))
        total_pages = len(reader.pages)
        chunk_size = min(self.max_pages_per_request, total_pages)
        start_idx = 0

        pages: list[PageText] = []
        while start_idx < total_pages:
            current_size = min(chunk_size, total_pages - start_idx)
            end_idx = start_idx + current_size
            pdf_chunk_bytes = _build_pdf_chunk(reader, start_idx, end_idx)

            try:
                document = self._process_chunk(pdf_chunk_bytes)
            except InvalidArgument as exc:
                error_text = str(exc)
                is_page_limit = (
                    "PAGE_LIMIT_EXCEEDED" in error_text
                    or "pages exceed the limit" in error_text.lower()
                )
                if is_page_limit and current_size > 1:
                    chunk_size = _next_chunk_size_from_error(error_text, current_size)
                    if chunk_size >= current_size:
                        chunk_size = current_size - 1
                    continue
                raise

            for local_page_idx, page in enumerate(document.pages):
                page_text = _text_from_anchor(page.layout.text_anchor, document.text)
                pages.append(
                    PageText(
                        page_number=start_idx + local_page_idx + 1,
                        text=page_text.strip(),
                    )
                )
            start_idx = end_idx

        return OCRDocument(document_name=pdf_path.name, pages=pages)
