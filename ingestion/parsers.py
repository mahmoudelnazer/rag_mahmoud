"""
Parse MD, PDF, and DOCX policy documents into a list of sections.
Each section: {section_title: str, text: str}
"""
from __future__ import annotations
import re
from pathlib import Path
from typing import List, Dict


def parse_markdown(path: Path) -> List[Dict]:
    text = path.read_text(encoding="utf-8")
    sections = []
    current_title = "Introduction"
    current_lines: list[str] = []

    for line in text.splitlines():
        heading = re.match(r"^(#{1,3})\s+(.+)", line)
        if heading:
            if current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append({"section_title": current_title, "text": body})
            current_title = heading.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append({"section_title": current_title, "text": body})

    return sections or [{"section_title": "Full Document", "text": text}]


def parse_pdf(path: Path) -> List[Dict]:
    import pdfplumber

    sections: list[Dict] = []
    current_title = "Introduction"
    current_lines: list[str] = []

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            for line in page_text.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                # Heuristic: short all-caps or title-case lines are headings
                if len(stripped) < 80 and (
                    stripped.isupper()
                    or re.match(r"^[A-Z][a-zA-Z\s\-–—:]{3,60}$", stripped)
                ):
                    if current_lines:
                        body = "\n".join(current_lines).strip()
                        if body:
                            sections.append({"section_title": current_title, "text": body})
                    current_title = stripped
                    current_lines = []
                else:
                    current_lines.append(stripped)

    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append({"section_title": current_title, "text": body})

    if not sections:
        # Fallback: return whole text as one section
        with pdfplumber.open(path) as pdf:
            full = "\n".join(
                p.extract_text() or "" for p in pdf.pages
            ).strip()
        sections = [{"section_title": "Full Document", "text": full}]

    return sections


def parse_docx(path: Path) -> List[Dict]:
    from docx import Document

    doc = Document(path)
    sections: list[Dict] = []
    current_title = "Introduction"
    current_lines: list[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = para.style.name if para.style else ""
        if "Heading" in style or style.startswith("Title"):
            if current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append({"section_title": current_title, "text": body})
            current_title = text
            current_lines = []
        else:
            current_lines.append(text)

    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append({"section_title": current_title, "text": body})

    return sections or [{"section_title": "Full Document", "text": "\n".join(
        p.text for p in Document(path).paragraphs if p.text.strip()
    )}]


def parse_document(path: Path) -> List[Dict]:
    suffix = path.suffix.lower()
    if suffix == ".md":
        return parse_markdown(path)
    elif suffix == ".pdf":
        return parse_pdf(path)
    elif suffix == ".docx":
        return parse_docx(path)
    else:
        raise ValueError(f"Unsupported format: {suffix}")
