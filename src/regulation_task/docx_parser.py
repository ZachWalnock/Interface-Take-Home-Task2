from __future__ import annotations

from pathlib import Path
import re

import docx

from .models import SOPChunk, SOPPage, SOPSection


def _contains_page_break(paragraph: docx.text.paragraph.Paragraph) -> bool:
    for run in paragraph.runs:
        run_xml = run._element.xml
        if 'w:type="page"' in run_xml or "w:br" in run_xml and "page" in run_xml:
            return True
    return False


def _is_section_heading(text: str, style_name: str) -> bool:
    if not text:
        return False
    # Top-level headers in this SOP are CNXL1.
    if style_name == "CNXL1":
        return True
    # Fallback for generic DOCX heading styles.
    lowered = style_name.lower()
    return lowered.startswith("heading")


def _is_list_paragraph(text: str, style_name: str) -> bool:
    if not text:
        return False
    lowered_style = style_name.lower()
    if lowered_style.startswith("list") or style_name in {"CNXL4", "CNXL5"}:
        return True
    if re.match(r"^\d+[\.\)]\s+", text):
        return True
    if re.match(r"^[a-zA-Z][\.\)]\s+", text):
        return True
    if text.strip().startswith(("NOTE:", "Operator ", "Operator to ")):
        return True
    return False


def _group_sizes_for_list(n_items: int) -> list[int]:
    if n_items <= 0:
        return []
    sizes: list[int] = []
    remaining = n_items
    while remaining > 0:
        if remaining == 1:
            # Avoid 1-item chunk: attach to previous group.
            if sizes:
                sizes[-1] += 1
            else:
                sizes.append(1)
            break
        if remaining == 2:
            sizes.append(2)
            break
        if remaining == 4:
            sizes.extend([2, 2])
            break
        sizes.append(3)
        remaining -= 3
    return sizes


def extract_sop_sections(docx_path: Path, max_sections: int = 6) -> list[SOPSection]:
    document = docx.Document(docx_path)
    sections: list[SOPSection] = []
    current_title: str | None = None
    current_paragraphs: list[str] = []
    section_counter = 0

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        style_name = paragraph.style.name if paragraph.style else ""
        if not text:
            continue

        if _is_section_heading(text, style_name):
            if current_title and current_paragraphs:
                section_counter += 1
                sections.append(
                    SOPSection(
                        section_id=f"section-{section_counter}",
                        section_index=section_counter,
                        title=current_title,
                        paragraphs=current_paragraphs[:],
                    )
                )
            current_title = text
            current_paragraphs = []
            continue

        if current_title is None:
            # Ignore preface text before first real heading.
            continue

        current_paragraphs.append(text)

    if current_title and current_paragraphs:
        section_counter += 1
        sections.append(
            SOPSection(
                section_id=f"section-{section_counter}",
                section_index=section_counter,
                title=current_title,
                paragraphs=current_paragraphs,
            )
        )

    return sections[:max_sections]


def build_sop_chunks(sections: list[SOPSection]) -> list[SOPChunk]:
    chunks: list[SOPChunk] = []
    for section in sections:
        chunk_counter = 0
        idx = 0
        while idx < len(section.paragraphs):
            paragraph = section.paragraphs[idx]
            style_hint = "CNXL4" if paragraph.startswith(("NOTE:", "Operator")) else ""
            if not _is_list_paragraph(paragraph, style_hint):
                chunk_counter += 1
                chunks.append(
                    SOPChunk(
                        chunk_id=f"{section.section_id}-chunk-{chunk_counter}",
                        section_id=section.section_id,
                        section_index=section.section_index,
                        section_title=section.title,
                        chunk_index=chunk_counter,
                        chunk_type="paragraph",
                        source_paragraph_indexes=[idx + 1],
                        text=paragraph,
                    )
                )
                idx += 1
                continue

            run_start = idx
            run_items: list[str] = []
            while idx < len(section.paragraphs):
                candidate = section.paragraphs[idx]
                candidate_style_hint = (
                    "CNXL4" if candidate.startswith(("NOTE:", "Operator")) else ""
                )
                if not _is_list_paragraph(candidate, candidate_style_hint):
                    break
                run_items.append(candidate)
                idx += 1

            sizes = _group_sizes_for_list(len(run_items))
            pointer = 0
            for size in sizes:
                grouped = run_items[pointer : pointer + size]
                pointer += size
                chunk_counter += 1
                chunk_type = "list_group" if size in {2, 3} else "paragraph"
                if chunk_type == "list_group":
                    chunk_text = "\n".join(f"- {item}" for item in grouped)
                else:
                    chunk_text = " ".join(grouped)
                source_indexes = [
                    run_start + local_idx + 1
                    for local_idx in range(pointer - size, pointer)
                ]
                chunks.append(
                    SOPChunk(
                        chunk_id=f"{section.section_id}-chunk-{chunk_counter}",
                        section_id=section.section_id,
                        section_index=section.section_index,
                        section_title=section.title,
                        chunk_index=chunk_counter,
                        chunk_type=chunk_type,
                        source_paragraph_indexes=source_indexes,
                        text=chunk_text,
                    )
                )
    return chunks


def extract_sop_pages(docx_path: Path, fallback_word_chunk: int = 900) -> list[SOPPage]:
    """
    Extract page-like chunks from a DOCX.

    DOCX has no stable pagination; this method uses explicit page breaks when present,
    then falls back to fixed-size text chunks.
    """
    document = docx.Document(docx_path)

    raw_pages: list[str] = []
    current_lines: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            current_lines.append(text)
        if _contains_page_break(paragraph):
            page_text = "\n".join(current_lines).strip()
            if page_text:
                raw_pages.append(page_text)
            current_lines = []

    if current_lines:
        page_text = "\n".join(current_lines).strip()
        if page_text:
            raw_pages.append(page_text)

    if not raw_pages:
        return []

    # If explicit page breaks are absent, chunk by approximate size.
    if len(raw_pages) == 1:
        words = raw_pages[0].split()
        if len(words) > fallback_word_chunk:
            chunks: list[str] = []
            for idx in range(0, len(words), fallback_word_chunk):
                chunks.append(" ".join(words[idx : idx + fallback_word_chunk]))
            raw_pages = chunks

    pages: list[SOPPage] = []
    for idx, text in enumerate(raw_pages, start=1):
        pages.append(SOPPage(page_number=idx, text=text))
    return pages
