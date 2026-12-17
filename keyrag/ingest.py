"""Lightweight ingestion: clean -> structure -> leaf chunks -> distinctive keys.

Zero neural inference. PDFs go through PyMuPDF only; pages without a usable
text layer are flagged via ``extraction_quality`` and skipped as searchable
leaves by the builder (the OCR seam below is the future backup plan).
"""
from __future__ import annotations

import hashlib
import itertools
import math
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Protocol

from keyrag.db import (
    DocumentInput,
    ExactKeyInput,
    KeyRAGDB,
    NodeInput,
    content_hash,
    estimate_tokens,
    make_node_id,
)
from keyrag.formulae import detect_candidates_in_pdf, register_candidates

try:  # optional C++ kernels; pure-Python fallbacks below are the reference
    from keyrag import _native as _native_module
except Exception:  # pragma: no cover - exercised when .so is absent
    _native_module = None  # type: ignore[assignment]

MAX_FILE_BYTES = 200 * 1024 * 1024
MIN_CHUNK_CHARS = 300
TARGET_CHUNK_CHARS = 700
MAX_CHUNK_CHARS = 1200
MAX_DISTINCTIVE_KEYS = 32

STOPWORDS = frozenset(
    "the of and a an to in is are was were be been being for on with as at by from"
    " or that this that it its into over under between through during before after"
    " above below each other more most than then when where which while can could"
    " should would may might must shall will just also very such only even still"
    " because".split()
)

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_BAD_CHAR_RE = re.compile(r"[\ufffd\u0000-\u001f\u007f\ue000-\uf8ff]")


# ---------------------------------------------------------------------------
# OCR backup seam (intentionally unimplemented in the prototype)
# ---------------------------------------------------------------------------
class OCRProvider(Protocol):
    def ocr_page(self, page_image: bytes) -> str:
        """Return Markdown text for one rendered page image."""
        ...


class UnavailableOCRProvider:
    def ocr_page(self, page_image: bytes) -> str:
        raise RuntimeError(
            "OCR is not configured in this build; page was flagged extraction_degraded"
        )


# ---------------------------------------------------------------------------
# Text hygiene
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")  # soft hyphen
    text = re.sub(r"(?<=\w)-\r?\n(?=\w)", "", text)  # dehyphenate split words
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def extractive_summary(text: str, max_chars: int = 320) -> str:
    cleaned = " ".join(clean_text(text).split())
    if not cleaned:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", cleaned)
    summary = " ".join(s.strip() for s in sentences[:2] if s.strip())
    if len(summary) > max_chars:
        summary = summary[:max_chars].rsplit(" ", 1)[0]
    return summary.strip()


def page_text_quality(text: str) -> float:
    words = _WORD_RE.findall(text)
    if len(words) < 20:
        return 0.25
    bad_ratio = len(_BAD_CHAR_RE.findall(text)) / max(len(text), 1)
    alpha_tokens = [w for w in words if any(c in w.lower() for c in "aeiou")]
    alpha_ratio = len(alpha_tokens) / max(len(words), 1)
    if bad_ratio > 0.05:
        return 0.45
    if alpha_ratio < 0.5:
        return 0.65
    return 1.0


# ---------------------------------------------------------------------------
# Section inputs + parsers
# ---------------------------------------------------------------------------
@dataclass
class SectionInput:
    level: int
    title: str
    body: str = ""
    page_start: int | None = None
    page_end: int | None = None
    quality: float = 1.0


def parse_markdown_sections(text: str, default_title: str = "Overview") -> list[SectionInput]:
    sections: list[SectionInput] = []
    current: SectionInput | None = None
    buf: list[str] = []

    def flush() -> None:
        if current is not None:
            current.body = clean_text("\n".join(buf)).strip()
            if current.body or not sections:
                sections.append(current)

    for line in clean_text(text).splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match:
            flush()
            buf = []
            current = SectionInput(level=len(match.group(1)), title=match.group(2).strip())
        else:
            if current is None:
                if not line.strip():
                    continue
                current = SectionInput(level=1, title=default_title)
            buf.append(line)
    flush()
    if not sections:
        sections.append(SectionInput(level=1, title=default_title, body=""))
    return sections


_NUMBERED_HEADING_RE = re.compile(
    r"^(?:chapter|part|section|appendix)\b|^(\d+(?:\.\d+)*)\.?\s+\S", re.I
)


def _text_heading_level(line: str) -> int | None:
    stripped = line.strip()
    if len(stripped) < 3 or len(stripped) > 120 or stripped.endswith("."):
        return None
    match = _NUMBERED_HEADING_RE.match(stripped)
    if match:
        if match.group(1):
            return min(6, match.group(1).count(".") + 1)
        return 1
    if stripped.isupper() and 2 <= len(stripped.split()) <= 12:
        return 1
    return None


def parse_plain_text_sections(text: str, default_title: str = "Overview") -> list[SectionInput]:
    lines: list[str] = []
    for line in clean_text(text).splitlines():
        level = _text_heading_level(line)
        if level:
            lines.append("#" * level + " " + line.strip())
        else:
            lines.append(line)
    return parse_markdown_sections("\n".join(lines), default_title=default_title)


class _MarkdownHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip = 0
        self._heading: int | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "nav", "header", "footer", "aside"}:
            self._skip += 1
        elif not self._skip and re.fullmatch(r"h[1-6]", tag):
            self._heading = int(tag[1])
            self.out.append("\n")
        elif not self._skip and tag == "br":
            self.out.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "nav", "header", "footer", "aside"}:
            if self._skip:
                self._skip -= 1
        elif self._skip:
            return
        elif re.fullmatch(r"h[1-6]", tag) and self._heading is not None:
            self.out.append("\n\n")
            self._heading = None
        elif tag in {"p", "li", "pre", "blockquote", "tr", "div"}:
            self.out.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._heading is not None:
            if data.strip():
                self.out.append("#" * self._heading + " " + data.strip() + "\n")
                self._heading = None
        else:
            self.out.append(data)


def parse_html_sections(html: str, default_title: str = "Overview") -> list[SectionInput]:
    parser = _MarkdownHTMLParser()
    parser.feed(html)
    return parse_markdown_sections("".join(parser.out), default_title=default_title)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def _split_sentence_pieces(paragraph: str) -> list[str]:
    pieces = re.split(r"(?<=[.!?])\s+", paragraph)
    result: list[str] = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        while len(piece) > MAX_CHUNK_CHARS:
            cut = piece.rfind(" ", 0, MAX_CHUNK_CHARS)
            cut = cut if cut > MAX_CHUNK_CHARS // 2 else MAX_CHUNK_CHARS
            result.append(piece[:cut].strip())
            piece = piece[cut:].strip()
        if piece:
            result.append(piece)
    return result


def split_text_into_chunks(
    text: str,
    target_chars: int = TARGET_CHUNK_CHARS,
    max_chars: int = MAX_CHUNK_CHARS,
) -> list[str]:
    text = clean_text(text).strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    def add_piece(piece: str) -> None:
        nonlocal current
        piece = piece.strip()
        if not piece:
            return
        if current and len(current) + 1 + len(piece) > max_chars:
            flush()
        current = f"{current}\n{piece}" if current else piece
        if len(current) >= target_chars:
            flush()

    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) > max_chars:
            if current:
                flush()
            for piece in _split_sentence_pieces(paragraph):
                add_piece(piece)
            flush()
        else:
            add_piece(paragraph)
    flush()
    return chunks


# ---------------------------------------------------------------------------
# Keys: distinctive terms, identifiers, acronyms, aliases
# ---------------------------------------------------------------------------
def _candidate_terms(text: str) -> list[str]:
    terms: list[str] = []
    for token in _WORD_RE.findall(text.lower()):
        if len(token) >= 3 and token not in STOPWORDS:
            terms.append(token)
    return terms


def distinctive_terms(texts: list[str], max_keys: int = MAX_DISTINCTIVE_KEYS) -> list[list[str]]:
    """Two-pass DF/IDF key selection over one document's leaf texts."""
    if _native_module is not None:
        try:
            counts_list = [
                {str(term): int(count) for term, count in counts.items()}
                for counts in _native_module.term_counts(texts, STOPWORDS)
            ]
            native_doc_freq: Counter[str] = Counter()
            for counts in counts_list:
                native_doc_freq.update(counts.keys())
            native_n = max(len(texts), 1)
            native_result: list[list[str]] = []
            for counts in counts_list:
                scored_native: list[tuple[float, str]] = []
                for term, tf in counts.items():
                    idf = math.log((native_n + 1) / (native_doc_freq[term] + 0.5)) + 1.0
                    scored_native.append((tf * idf, term))
                scored_native.sort(key=lambda item: (-item[0], item[1]))
                native_result.append([term for _, term in scored_native[:max_keys]])
            return native_result
        except Exception:
            pass
    per_doc_terms = [_candidate_terms(t) for t in texts]
    doc_freq: Counter[str] = Counter()
    for terms in per_doc_terms:
        doc_freq.update(set(terms))
    n_docs = max(len(texts), 1)
    result: list[list[str]] = []
    for terms in per_doc_terms:
        counts = Counter(terms)
        scored: list[tuple[float, str]] = []
        for term, tf in counts.items():
            idf = math.log((n_docs + 1) / (doc_freq[term] + 0.5)) + 1.0
            scored.append((tf * idf, term))
        scored.sort(key=lambda item: (-item[0], item[1]))
        result.append([term for _, term in scored[:max_keys]])
    return result


_IDENTIFIER_PATTERNS: list[tuple[str, str]] = [
    (r"\bCVE-\d{4}-\d{4,7}\b", "entity"),
    (r"\bCWE-\d+\b", "entity"),
    (r"\bCAPEC-\d+\b", "entity"),
    (r"\bT\d{4}(?:\.\d{3})?\b|\bTA\d{4}\b|\bG\d{4}\b|\bS\d{4}\b", "entity"),
    (r"\bD3-[A-Z][A-Z0-9]*(?:-\d+)?\b", "entity"),
    (r"\b10\.\d{4,9}/[^\s<>\"']+", "entity"),
    (r"\$\$?[^\s$][^$]{0,300}\$\$?", "formula"),
    (r"\b[A-Za-z_][A-Za-z0-9_]*\s*\(", "code"),
    (r"\b[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+\b", "code"),
    (r"\b[a-z]+(?:[A-Z][A-Za-z0-9]*)+\b", "code"),
    (r"\b[A-Z]{2,}[0-9]{0,3}\b", "acronym"),
]


def extract_identifiers(text: str) -> list[tuple[str, str]]:
    # NOTE: a C++ std::regex implementation measured 2.6x slower than
    # Python's C re engine on this corpus, so this stays pure Python.
    found: dict[str, str] = {}
    for pattern, key_type in _IDENTIFIER_PATTERNS:
        for match in re.finditer(pattern, text):
            display = match.group(0).strip().rstrip(".,;:)")
            if key_type == "code":
                display = display.rstrip("(").strip()
            if key_type == "entity" and pattern.startswith(r"\b10\."):
                display = display.rstrip(".,;:)\"'")
            if len(display) < 2:
                continue
            found.setdefault(display.casefold(), (display, key_type))
            if key_type == "entity":
                found.setdefault(display, (display, key_type))
    # Preserve first-seen display form; drop pure stopword acronyms.
    return [(disp, typ) for disp, typ in found.values() if disp.casefold() not in STOPWORDS]


_ALIAS_PATTERNS = [
    re.compile(
        r"\b((?:[A-Z][A-Za-z0-9\-]+)(?:\s+(?:[A-Z][A-Za-z0-9\-]+)){1,5})\s*\(([A-Z]{2,}[A-Z0-9]{0,3})\)"
    ),
    re.compile(
        r"\b([A-Z]{2,}[A-Z0-9]{0,3})\s*\(((?:[A-Z][A-Za-z0-9\-]+)(?:\s+(?:[A-Z][A-Za-z0-9\-]+)){1,5})\)"
    ),
]


def extract_aliases(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pattern_index, pattern in enumerate(_ALIAS_PATTERNS):
        for match in pattern.finditer(text):
            first, second = match.group(1).strip(), match.group(2).strip()
            if pattern_index == 0:
                full_name, acronym = first, second
            else:
                acronym, full_name = first, second
            pair = (full_name, acronym)
            if pair not in seen and len(full_name) >= 4 and len(acronym) >= 2:
                seen.add(pair)
                pairs.append(pair)
    return pairs


# ---------------------------------------------------------------------------
# Document builder: sections -> tree nodes + leaf chunks
# ---------------------------------------------------------------------------
@dataclass
class _SectionNode:
    temp_id: str
    level: int
    title: str
    body: str
    page_start: int | None
    page_end: int | None
    quality: float
    children: list["_SectionNode"] = field(default_factory=list)


@dataclass
class _Record:
    temp_id: str
    parent_temp_id: str | None
    level: int
    order_index: int
    title: str
    title_path: str
    path_titles: tuple[str, ...]
    full_text: str
    summary_source: str
    page_start: int | None
    page_end: int | None
    quality: float
    searchable: bool
    prev_temp_id: str | None = None
    next_temp_id: str | None = None


def _build_section_tree(sections: list[SectionInput], counter) -> _SectionNode:
    root = _SectionNode("root", 0, "", "", None, None, 1.0)
    stack: list[_SectionNode] = [root]
    for section in sections:
        level = max(1, min(6, section.level))
        node = _SectionNode(
            temp_id=f"sec{next(counter)}",
            level=level,
            title=section.title.strip(),
            body=clean_text(section.body).strip(),
            page_start=section.page_start,
            page_end=section.page_end,
            quality=max(0.0, min(1.0, section.quality)),
        )
        while len(stack) > 1 and stack[-1].level >= level:
            stack.pop()
        stack[-1].children.append(node)
        stack.append(node)
    return root


def build_document_from_sections(
    doc_id: str,
    source_type: str,
    title: str,
    sections: list[SectionInput],
    source_ref: str = "",
    doc_content_hash: str | None = None,
) -> DocumentInput:
    counter = itertools.count()
    root = _build_section_tree(sections, counter)
    records: list[_Record] = []
    order_counter = itertools.count()

    def add_record(
        *,
        temp_id: str,
        parent_temp_id: str | None,
        level: int,
        title: str,
        path_titles: tuple[str, ...],
        full_text: str,
        summary_source: str,
        page_start: int | None,
        page_end: int | None,
        quality: float,
        searchable: bool,
    ) -> str:
        records.append(
            _Record(
                temp_id=temp_id,
                parent_temp_id=parent_temp_id,
                level=level,
                order_index=next(order_counter),
                title=title,
                title_path=" > ".join(path_titles),
                path_titles=path_titles,
                full_text=full_text,
                summary_source=summary_source,
                page_start=page_start,
                page_end=page_end,
                quality=quality,
                searchable=searchable,
            )
        )
        return temp_id

    doc_path = (title,) if title else ()
    add_record(
        temp_id="root",
        parent_temp_id=None,
        level=0,
        title=title,
        path_titles=doc_path,
        full_text="",
        summary_source="",
        page_start=None,
        page_end=None,
        quality=1.0,
        searchable=False,
    )

    def emit_section(section: _SectionNode, parent_temp: str, parent_path: tuple[str, ...]) -> str:
        path = parent_path + ((section.title,) if section.title and section.title not in parent_path[-1:] else ())
        chunks = split_text_into_chunks(section.body)
        has_children = bool(section.children)
        leaf_only = not has_children and len(chunks) <= 1
        if leaf_only:
            return add_record(
                temp_id=section.temp_id,
                parent_temp_id=parent_temp,
                level=section.level,
                title=section.title,
                path_titles=path,
                full_text=section.body,
                summary_source=section.body,
                page_start=section.page_start,
                page_end=section.page_end,
                quality=section.quality,
                searchable=True,
            )
        add_record(
            temp_id=section.temp_id,
            parent_temp_id=parent_temp,
            level=section.level,
            title=section.title,
            path_titles=path,
            full_text="",
            summary_source=section.body,
            page_start=section.page_start,
            page_end=section.page_end,
            quality=section.quality,
            searchable=False,
        )
        for idx, chunk in enumerate(chunks):
            add_record(
                temp_id=f"{section.temp_id}_p{idx}",
                parent_temp_id=section.temp_id,
                level=section.level + 1,
                title=section.title,
                path_titles=path,
                full_text=chunk,
                summary_source=chunk,
                page_start=section.page_start,
                page_end=section.page_end,
                quality=section.quality,
                searchable=True,
            )
        child_temps: list[str] = []
        for child in section.children:
            child_temps.append(emit_section(child, section.temp_id, path))
        by_temp = {r.temp_id: r for r in records}
        for i, temp in enumerate(child_temps):
            by_temp[temp].prev_temp_id = child_temps[i - 1] if i > 0 else None
            by_temp[temp].next_temp_id = child_temps[i + 1] if i + 1 < len(child_temps) else None
        return section.temp_id

    root_children: list[str] = []
    for child in root.children:
        root_children.append(emit_section(child, "root", doc_path))
    by_temp = {r.temp_id: r for r in records}
    for i, temp in enumerate(root_children):
        by_temp[temp].prev_temp_id = root_children[i - 1] if i > 0 else None
        by_temp[temp].next_temp_id = root_children[i + 1] if i + 1 < len(root_children) else None

    # Prev/next among searchable leaves (document order) — used at assembly.
    searchable_records = [r for r in records if r.searchable]
    for i, rec in enumerate(searchable_records):
        rec.prev_temp_id = searchable_records[i - 1].temp_id if i > 0 else None
        rec.next_temp_id = (
            searchable_records[i + 1].temp_id if i + 1 < len(searchable_records) else None
        )

    # Summaries: extractive; structural nodes fall back to first descendant leaf.
    for idx, rec in enumerate(records):
        source = rec.summary_source
        if not source.strip() and not rec.searchable:
            for later in records[idx + 1 :]:
                if later.searchable and later.full_text.strip():
                    source = later.full_text
                    break
        rec.summary_source = extractive_summary(source)

    distinctive = distinctive_terms([r.full_text for r in searchable_records])
    distinctive_by_temp = {
        rec.temp_id: terms for rec, terms in zip(searchable_records, distinctive)
    }

    nodes: list[NodeInput] = []
    for rec in records:
        exact_keys: list[ExactKeyInput] = []
        meta_keys: list[str] = []
        if rec.searchable:
            seen_meta: set[str] = set()

            def add_meta(term: str) -> None:
                key = term.casefold()
                if key and key not in seen_meta:
                    seen_meta.add(key)
                    meta_keys.append(term)

            for path_title in rec.path_titles:
                for token in _candidate_terms(path_title):
                    add_meta(token)
            for term in distinctive_by_temp.get(rec.temp_id, []):
                add_meta(term)
                exact_keys.append(ExactKeyInput(term, "term", 0.55))
            for display, key_type in extract_identifiers(rec.full_text):
                add_meta(re.sub(r"[^A-Za-z0-9_.\-]", " ", display).strip())
                exact_keys.append(ExactKeyInput(display, key_type, 1.0))
            for full_name, acronym in extract_aliases(rec.full_text):
                exact_keys.append(ExactKeyInput(full_name, "alias", 0.95))
                exact_keys.append(ExactKeyInput(acronym, "alias", 0.95))
                add_meta(acronym)
            for path_title in rec.path_titles[1:]:
                if path_title:
                    exact_keys.append(ExactKeyInput(path_title, "heading", 0.9))
            if rec.title:
                exact_keys.append(ExactKeyInput(rec.title, "heading", 0.95))

        nodes.append(
            NodeInput(
                temp_id=rec.temp_id,
                parent_temp_id=rec.parent_temp_id,
                prev_temp_id=rec.prev_temp_id,
                next_temp_id=rec.next_temp_id,
                level=rec.level,
                order_index=rec.order_index,
                title=rec.title,
                title_path=rec.title_path,
                summary=rec.summary_source,
                keys=meta_keys,
                full_text=rec.full_text,
                page_start=rec.page_start,
                page_end=rec.page_end,
                extraction_quality=rec.quality,
                searchable=rec.searchable,
                exact_keys=exact_keys,
                node_content_hash=content_hash(
                    rec.title_path + "\n" + (rec.full_text or rec.summary_source)
                ),
                token_est=estimate_tokens(rec.full_text or rec.summary_source),
            )
        )

    if doc_content_hash is None:
        digest = hashlib.sha256()
        digest.update(title.encode("utf-8"))
        for section in sections:
            digest.update(section.title.encode("utf-8"))
            digest.update(section.body.encode("utf-8"))
        doc_content_hash = digest.hexdigest()

    return DocumentInput(
        doc_id=doc_id,
        source_type=source_type,
        title=title,
        nodes=nodes,
        source_ref=source_ref,
        doc_content_hash=doc_content_hash,
    )


# ---------------------------------------------------------------------------
# PDF extraction (text layer only; OCR is a future provider)
# ---------------------------------------------------------------------------
def _pdf_page_lines(page) -> tuple[list[dict], float]:
    data = page.get_text("dict")
    sized_spans: list[tuple[float, int]] = []
    raw_blocks: list[list[dict]] = []
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        lines: list[dict] = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(span.get("text", "") for span in spans).strip()
            if not text:
                continue
            size = max(float(span.get("size", 0.0)) for span in spans)
            bold = any(int(span.get("flags", 0)) & 16 for span in spans)
            for span in spans:
                span_text = span.get("text", "").strip()
                if len(span_text) >= 3:
                    sized_spans.append((float(span.get("size", 0.0)), len(span_text)))
            bbox = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
            lines.append(
                {"text": " ".join(text.split()), "size": size, "bold": bold, "y0": float(bbox[1])}
            )
        if lines:
            raw_blocks.append(lines)
    if sized_spans:
        sizes: list[float] = []
        for size, weight in sized_spans:
            sizes.extend([size] * min(weight, 50))
        body_size = statistics.median(sizes) if sizes else 11.0
    else:
        body_size = 11.0
    flat: list[dict] = []
    for lines in raw_blocks:
        for line in lines:
            ratio = line["size"] / body_size if body_size else 1.0
            text = line["text"]
            is_heading = (
                len(text) <= 180
                and not text.endswith(".")
                and not text.isdigit()
                and (ratio >= 1.18 or (line["bold"] and ratio >= 1.08))
            )
            level = 1
            if is_heading:
                numbered = re.match(r"^(\d+(?:\.\d+)*)\.?\s+\S", text)
                if re.match(r"^(chapter|part|appendix)\b", text, re.I):
                    level = 1
                elif numbered:
                    level = min(6, numbered.group(1).count(".") + 1)
                elif ratio >= 1.55:
                    level = 1
                elif ratio >= 1.3:
                    level = 2
                else:
                    level = 3
            flat.append({**line, "heading_level": level if is_heading else None})
    return flat, body_size


def _strip_pdf_furniture(pages_lines: list[list[dict]]) -> list[list[dict]]:
    n_pages = len(pages_lines)
    if n_pages < 3:
        return pages_lines
    counts: Counter[str] = Counter()
    for lines in pages_lines:
        texts = [line["text"] for line in lines if line["text"].strip()]
        edge_texts = set(texts[:2] + texts[-2:])
        for text in edge_texts:
            if len(text) < 160:
                counts[text] += 1
    threshold = max(2, int(math.ceil(0.3 * n_pages)))
    furniture = {text for text, count in counts.items() if count > threshold}
    cleaned: list[list[dict]] = []
    for page_no, lines in enumerate(pages_lines, start=1):
        kept: list[dict] = []
        for line in lines:
            text = line["text"].strip()
            if text in furniture:
                continue
            if re.fullmatch(r"\d{1,4}", text) and (text == str(page_no) or len(lines) < 40):
                continue
            kept.append(line)
        cleaned.append(kept)
    return cleaned


_TOC_SKIP_TITLES = frozenset({"contents", "table of contents", "content"})


def _strip_plain_page_furniture(page_texts: list[str]) -> list[str]:
    if len(page_texts) < 3:
        return page_texts
    counts: Counter[str] = Counter()
    for text in page_texts:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line in set(lines[:2] + lines[-2:]):
            if len(line) < 160:
                counts[line] += 1
    threshold = max(2, int(math.ceil(0.3 * len(page_texts))))
    furniture = {line for line, count in counts.items() if count > threshold}
    cleaned: list[str] = []
    for page_no, text in enumerate(page_texts, start=1):
        kept: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped in furniture:
                continue
            if stripped.isdigit() and stripped == str(page_no):
                continue
            kept.append(line)
        cleaned.append("\n".join(kept))
    return cleaned


def _pdf_sections_from_toc(doc) -> list[SectionInput] | None:
    """Section slicing from the embedded PDF outline, if one is usable."""
    toc: list[tuple[int, str, int]] = []
    for level, title, page in doc.get_toc():
        clean_title = " ".join(str(title).split())
        page_no = int(page)
        if clean_title and 1 <= page_no <= doc.page_count:
            toc.append((max(1, min(6, int(level))), clean_title, page_no))
    if len(toc) < 2:
        return None

    page_texts = [page.get_text("text") for page in doc]
    qualities = [page_text_quality(text) for text in page_texts]
    clean_pages = _strip_plain_page_furniture(page_texts)

    def has_children(index: int) -> bool:
        level = toc[index][0]
        for entry in toc[index + 1 :]:
            if entry[0] > level:
                return True
            return False
        return False

    def heading_pos(text: str, heading_title: str, start: int = 0) -> int | None:
        pattern = r"\s+".join(
            re.escape(word).replace("'", "['\u2019\u2018]")
            for word in heading_title.split()
        )
        if not pattern:
            return None
        match = re.search(pattern, text[start:], re.I)
        return start + match.start() if match else None

    sections: list[SectionInput] = []
    first_page = toc[0][2]
    if first_page > 1:
        preface = "\n\n".join(clean_pages[: first_page - 1]).strip()
        if len(preface.split()) >= 50:
            sections.append(
                SectionInput(
                    level=1,
                    title="Overview",
                    body=clean_text(preface),
                    page_start=1,
                    page_end=first_page - 1,
                    quality=min(qualities[: first_page - 1]) if qualities else 1.0,
                )
            )
    for index, (level, title, page_start) in enumerate(toc):
        if title.casefold() in _TOC_SKIP_TITLES:
            continue
        next_page = toc[index + 1][2] if index + 1 < len(toc) else doc.page_count + 1
        next_title = toc[index + 1][1] if index + 1 < len(toc) else ""
        page_end = next_page - 1
        if page_end < page_start:
            # Next section starts on the same page: slice between headings.
            page_text = clean_pages[page_start - 1]
            start_pos = heading_pos(page_text, title)
            end_pos = (
                heading_pos(page_text, next_title, start_pos + 1)
                if start_pos is not None and next_title
                else None
            )
            if start_pos is not None and end_pos is not None and end_pos > start_pos:
                body = clean_text(page_text[start_pos:end_pos]).strip()
            elif start_pos is not None:
                body = clean_text(page_text[start_pos:]).strip()
            else:
                body = ""
            quality = qualities[page_start - 1]
            page_end = page_start
        else:
            parts: list[str] = []
            for page_no in range(page_start, page_end + 1):
                page_slice = clean_pages[page_no - 1]
                if page_no == page_start and index > 0 and toc[index - 1][2] == page_start:
                    pos = heading_pos(page_slice, title)
                    if pos is not None:
                        page_slice = page_slice[pos:]
                parts.append(page_slice)
            body = clean_text("\n\n".join(parts)).strip()
            quality = min(qualities[page_start - 1 : page_end])
        if not body and not has_children(index):
            continue
        sections.append(
            SectionInput(
                level=level,
                title=title,
                body=body,
                page_start=page_start,
                page_end=page_end,
                quality=quality,
            )
        )
    return sections or None


def pdf_sections(path: str | Path) -> tuple[str, list[SectionInput]]:
    try:
        import fitz  # PyMuPDF, optional dependency
    except ImportError as exc:  # pragma: no cover - exercised only without extra installed
        raise RuntimeError("PyMuPDF is required for PDF ingestion: pip install 'keyrag[pdf]'") from exc

    doc = fitz.open(str(path))
    try:
        pdf_title = str(doc.metadata.get("title") or "").strip() or Path(path).stem
        toc_sections = _pdf_sections_from_toc(doc)
        if toc_sections:
            return pdf_title, toc_sections
        pages_lines: list[list[dict]] = []
        qualities: list[float] = []
        for page in doc:
            lines, _ = _pdf_page_lines(page)
            pages_lines.append(lines)
            plain = "\n".join(line["text"] for line in lines)
            qualities.append(page_text_quality(plain))
        pages_lines = _strip_pdf_furniture(pages_lines)
        title = str(doc.metadata.get("title") or "").strip() or Path(path).stem

        sections: list[SectionInput] = []
        current: SectionInput | None = None
        body_lines: list[str] = []

        def flush() -> None:
            if current is not None:
                current.body = clean_text("\n".join(body_lines)).strip()
                sections.append(current)

        for page_idx, lines in enumerate(pages_lines):
            page_no = page_idx + 1
            quality = qualities[page_idx]
            for line in lines:
                if line["heading_level"]:
                    flush()
                    body_lines = []
                    current = SectionInput(
                        level=int(line["heading_level"]),
                        title=line["text"],
                        body="",
                        page_start=page_no,
                        page_end=page_no,
                        quality=quality,
                    )
                else:
                    if current is None:
                        current = SectionInput(
                            level=1,
                            title="Overview",
                            body="",
                            page_start=page_no,
                            page_end=page_no,
                            quality=quality,
                        )
                    body_lines.append(line["text"])
                    current.page_end = page_no
                    current.quality = min(current.quality, quality)
        flush()
        if not sections:
            sections.append(SectionInput(level=1, title="Overview", body="", quality=0.25))
        return title, sections
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# Public ingest entry points
# ---------------------------------------------------------------------------
def slugify_doc_id(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.:\-]+", "-", unicodedata.normalize("NFKC", name).strip())
    slug = slug.strip("-._") or "doc"
    return slug[:120]


def _file_content_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ingest_sections(
    db: KeyRAGDB,
    *,
    doc_id: str,
    source_type: str,
    title: str,
    sections: list[SectionInput],
    source_ref: str = "",
) -> dict:
    document = build_document_from_sections(
        doc_id=doc_id,
        source_type=source_type,
        title=title,
        sections=sections,
        source_ref=source_ref,
    )
    return db.replace_document(document)


def ingest_text(
    db: KeyRAGDB,
    *,
    doc_id: str,
    title: str,
    text: str,
    source_type: str = "web",
    source_ref: str = "",
) -> dict:
    sections = parse_markdown_sections(text, default_title=title or "Overview")
    return ingest_sections(
        db,
        doc_id=doc_id,
        source_type=source_type,
        title=title,
        sections=sections,
        source_ref=source_ref,
    )


def ingest_html(
    db: KeyRAGDB,
    *,
    doc_id: str,
    title: str,
    html: str,
    source_ref: str = "",
) -> dict:
    sections = parse_html_sections(html, default_title=title or "Overview")
    return ingest_sections(
        db,
        doc_id=doc_id,
        source_type="web",
        title=title,
        sections=sections,
        source_ref=source_ref,
    )


def ingest_file(
    db: KeyRAGDB,
    path: str | Path,
    *,
    doc_id: str | None = None,
    source_type: str | None = None,
    title: str | None = None,
    detect_formulae: bool = True,
) -> dict:
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    if file_path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB guard: {file_path}")
    suffix = file_path.suffix.lower()
    resolved_doc_id = slugify_doc_id(doc_id or file_path.stem)
    file_hash = _file_content_hash(file_path)

    if suffix == ".pdf":
        pdf_title, sections = pdf_sections(file_path)
        result = ingest_sections(
            db,
            doc_id=resolved_doc_id,
            source_type=source_type or "paper",
            title=title or pdf_title,
            sections=sections,
            source_ref=str(file_path),
        )
        if detect_formulae:
            # Detection only: registers pending crops. No OCR runs here.
            candidates = detect_candidates_in_pdf(file_path)
            result["formula_candidates"] = register_candidates(
                db, resolved_doc_id, candidates
            )
        return result
    if suffix in {".html", ".htm"}:
        html = file_path.read_text(encoding="utf-8", errors="ignore")
        return ingest_html(
            db,
            doc_id=resolved_doc_id,
            title=title or file_path.stem,
            html=html,
            source_ref=str(file_path),
        )
    if suffix in {".md", ".markdown"}:
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        sections = parse_markdown_sections(text, default_title=title or file_path.stem)
        return ingest_sections(
            db,
            doc_id=resolved_doc_id,
            source_type=source_type or "book",
            title=title or file_path.stem,
            sections=sections,
            source_ref=str(file_path),
        )
    if suffix in {".txt", ""}:
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        sections = parse_plain_text_sections(text, default_title=title or file_path.stem)
        return ingest_sections(
            db,
            doc_id=resolved_doc_id,
            source_type=source_type or "web",
            title=title or file_path.stem,
            sections=sections,
            source_ref=str(file_path),
        )
    raise ValueError(f"Unsupported file type: {suffix or '(no extension)'}")
