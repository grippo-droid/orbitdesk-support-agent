"""Loads the supplied knowledge base and resolved cases into a flat list of
retrievable "chunks". Deterministic, dependency-light, no model calls here —
this is the "plain code" half of the retrieval responsibility; embedding and
similarity search live in retrieval.py.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class Chunk:
    source_id: str          # KB-004, CASE-1103, ...
    source_type: str        # "knowledge_base" | "resolved_case"
    title: str
    text: str
    status: str = "current"  # current | superseded | resolved | escalated
    section: str = ""        # heading the chunk was extracted from


_FRONT_MATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)
_DOC_ID_RE = re.compile(r"document_id:\s*(\S+)")
_TITLE_RE = re.compile(r"title:\s*(.+)")
_STATUS_RE = re.compile(r"status:\s*(\S+)")


def _parse_front_matter(raw: str):
    m = _FRONT_MATTER_RE.match(raw)
    if not m:
        return {}, raw
    fm_text, body = m.group(1), m.group(2)
    meta = {}
    doc_id = _DOC_ID_RE.search(fm_text)
    title = _TITLE_RE.search(fm_text)
    status = _STATUS_RE.search(fm_text)
    if doc_id:
        meta["document_id"] = doc_id.group(1).strip()
    if title:
        meta["title"] = title.group(1).strip()
    if status:
        meta["status"] = status.group(1).strip()
    return meta, body


def _split_by_heading(body: str) -> List[tuple[str, str]]:
    """Split a markdown body into (heading, section_text) pairs on '##' headings.

    The top-level '#' title line is dropped; everything before the first
    '##' heading (the intro paragraph) is kept as section "Overview".
    """
    lines = body.splitlines()
    sections: List[tuple[str, str]] = []
    current_heading = "Overview"
    current_lines: List[str] = []
    for line in lines:
        if line.startswith("# ") and not line.startswith("## "):
            continue  # document title, not a section
        if line.startswith("## "):
            if current_lines:
                sections.append((current_heading, "\n".join(current_lines).strip()))
            current_heading = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_heading, "\n".join(current_lines).strip()))
    return [(h, t) for h, t in sections if t]


def load_knowledge_base(kb_dir: Path) -> List[Chunk]:
    chunks: List[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta, body = _parse_front_matter(raw)
        doc_id = meta.get("document_id", path.stem)
        title = meta.get("title", path.stem)
        status = meta.get("status", "current")
        for heading, text in _split_by_heading(body):
            chunks.append(
                Chunk(
                    source_id=doc_id,
                    source_type="knowledge_base",
                    title=title,
                    text=text,
                    status=status,
                    section=heading,
                )
            )
    return chunks


def load_resolved_cases(cases_path: Path) -> List[Chunk]:
    data = json.loads(cases_path.read_text(encoding="utf-8"))
    chunks: List[Chunk] = []
    for case in data.get("cases", []):
        parts = [f"Title: {case['title']}"]
        if case.get("symptoms"):
            parts.append("Symptoms: " + "; ".join(case["symptoms"]))
        if case.get("resolution"):
            parts.append("Resolution steps: " + "; ".join(case["resolution"]))
        if case.get("important_limit"):
            parts.append("Important limit: " + case["important_limit"])
        if case.get("superseded_reason"):
            parts.append("Superseded reason: " + case["superseded_reason"])
        text = "\n".join(parts)
        chunks.append(
            Chunk(
                source_id=case["case_id"],
                source_type="resolved_case",
                title=case["title"],
                text=text,
                status=case.get("status", "resolved"),
                section="resolved_case",
            )
        )
    return chunks


def load_all_chunks(data_dir: Path) -> List[Chunk]:
    kb_chunks = load_knowledge_base(data_dir / "knowledge_base")
    case_chunks = load_resolved_cases(data_dir / "resolved_cases.json")
    return kb_chunks + case_chunks
