from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import re

from PyPDF2 import PdfReader


SECTION_KEYWORDS = [
    "abstract",
    "introduction",
    "problem statement",
    "methodology",
    "retrieval layer",
    "question answering layer",
    "dataset",
    "evaluation",
    "results",
    "limitations",
    "future work",
    "conclusion",
]


@dataclass(slots=True)
class DocumentChunk:
    chunk_id: int
    page_number: int | None
    section: str
    text: str
    word_count: int


def normalize_whitespace(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


def infer_title(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.lower().startswith("title:"):
            return stripped
        if stripped.lower().startswith("title:"):
            return stripped.split(":", 1)[1].strip()
    return "Untitled Document"


def extract_pdf_pages(handle: BytesIO) -> list[dict]:
    reader = PdfReader(handle)
    pages: list[dict] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = normalize_whitespace(page.extract_text() or "")
        if text:
            pages.append({"page_number": page_number, "text": text})
    return pages


def make_demo_pages(text: str) -> list[dict]:
    paragraphs = [normalize_whitespace(block) for block in text.split("\n\n") if block.strip()]
    pages: list[dict] = []
    bucket: list[str] = []
    page_number = 1
    running_words = 0
    for paragraph in paragraphs:
        words = paragraph.split()
        bucket.append(paragraph)
        running_words += len(words)
        if running_words >= 170:
            pages.append({"page_number": page_number, "text": "\n\n".join(bucket)})
            page_number += 1
            bucket = []
            running_words = 0
    if bucket:
        pages.append({"page_number": page_number, "text": "\n\n".join(bucket)})
    return pages


def detect_section(text: str) -> str:
    lowered = text.lower()
    for section in SECTION_KEYWORDS:
        if lowered.startswith(section) or f"\n{section}" in lowered or f" {section}" in lowered:
            return section.title()
    return "Body"


def chunk_pages(pages: list[dict], chunk_size: int, overlap: int) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    chunk_id = 1
    for page in pages:
        words = page["text"].split()
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            text = " ".join(words[start:end]).strip()
            if text:
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        page_number=page.get("page_number"),
                        section=detect_section(text),
                        text=text,
                        word_count=len(text.split()),
                    )
                )
                chunk_id += 1
            if end >= len(words):
                break
            start = max(end - overlap, start + 1)
    return chunks


def summarize_chunks(chunks: list[DocumentChunk], page_count: int) -> dict:
    avg_words = round(sum(chunk.word_count for chunk in chunks) / len(chunks)) if chunks else 0
    sections = {chunk.section for chunk in chunks}
    return {
        "pages": page_count,
        "chunks": len(chunks),
        "avg_chunk_words": avg_words,
        "section_count": len(sections),
    }
