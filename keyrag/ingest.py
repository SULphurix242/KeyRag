"""Lightweight ingestion: clean -> structure -> leaf chunks -> distinctive keys.

Zero neural inference. PDFs go through PyMuPDF only; pages without a usable
text layer are flagged via ``extraction_quality`` and skipped as searchable
leaves by the builder (the OCR seam below is the future backup plan).
"""
from __future__ import annotations

import codecs
import hashlib
import importlib.util
import itertools
import math
import re
import shutil
import statistics
import subprocess
import tempfile
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Protocol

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

_WORD_RE = re.compile(r"[^\W\d_][^\W_]*", re.UNICODE)
_BAD_CHAR_RE = re.compile(r"[\ufffd\u0000-\u001f\u007f\ue000-\uf8ff]")


# ---------------------------------------------------------------------------
# OCR providers for pages without a usable text layer
# ---------------------------------------------------------------------------
class OCRProvider(Protocol):
    name: str
    model_version: str

    def ocr_page(self, page_image: bytes) -> str:
        """Return Markdown text for one rendered page image."""
        ...


class UnavailableOCRProvider:
    name = "unavailable"
    model_version = "0"
    available = False

    def ocr_page(self, page_image: bytes) -> str:
        raise RuntimeError(
            "OCR is not configured; install an OCR provider (for example "
            "'keyrag[ocr]') or pass an OCRProvider to ingest_file"
        )


class TesseractOCRProvider:
    """OCR via a local `tesseract` executable (system dependency)."""

    name = "tesseract"
    available = True

    def __init__(
        self,
        executable: str | Path = "tesseract",
        *,
        lang: str = "eng",
        psm: int = 3,
        timeout_seconds: float = 120.0,
    ) -> None:
        resolved = shutil.which(str(executable)) if not Path(executable).is_absolute() else str(executable)
        if not resolved or not Path(resolved).is_file():
            raise RuntimeError(
                "Tesseract executable not found; install tesseract or pass executable=..."
            )
        self.executable = str(resolved)
        self.lang = lang
        self.psm = int(psm)
        self.timeout_seconds = float(timeout_seconds)
        self.model_version = f"tesseract:{lang}"

    def ocr_page(self, page_image: bytes) -> str:
        if not page_image:
            return ""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            handle.write(page_image)
            image_path = handle.name
        try:
            result = subprocess.run(
                [
                    self.executable,
                    image_path,
                    "stdout",
                    "-l",
                    self.lang,
                    "--psm",
                    str(self.psm),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout_seconds,
                check=False,
            )
        finally:
            Path(image_path).unlink(missing_ok=True)
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Tesseract failed: {detail or result.returncode}")
        return result.stdout.decode("utf-8", errors="replace")


class RapidOCROCRProvider:
    """OCR via optional `rapidocr-onnxruntime` (lazy model initialization)."""

    name = "rapidocr"
    available = True

    def __init__(self, engine: Any = None) -> None:
        self._engine = engine
        self.model_version = "rapidocr"

    def _load_engine(self) -> Any:
        if self._engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
            except ImportError as exc:
                raise RuntimeError(
                    "RapidOCR is not installed; run pip install 'keyrag[ocr]'"
                ) from exc
            self._engine = RapidOCR()
        return self._engine

    def ocr_page(self, page_image: bytes) -> str:
        if not page_image:
            return ""
        engine = self._load_engine()
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            handle.write(page_image)
            image_path = handle.name
        try:
            result = engine(image_path)
        finally:
            Path(image_path).unlink(missing_ok=True)
        rows = result[0] if isinstance(result, tuple) and result else result
        if not rows:
            return ""
        normalized: list[tuple[float, float, str]] = []
        for row in rows:
            try:
                bbox, text = row[0], str(row[1])
                xs = [float(point[0]) for point in bbox]
                ys = [float(point[1]) for point in bbox]
                normalized.append((min(ys), min(xs), text.strip()))
            except Exception:
                continue
        normalized.sort(key=lambda item: (item[0], item[1]))
        return "\n".join(text for _, _, text in normalized if text)


def default_ocr_provider(kind: str = "auto", *, lang: str = "eng") -> OCRProvider:
    """Resolve an OCR provider by name without paying model-load costs upfront."""
    normalized = str(kind or "auto").casefold()
    if normalized in {"off", "none", "unavailable"}:
        return UnavailableOCRProvider()
    if normalized == "tesseract":
        return TesseractOCRProvider(lang=lang)
    if normalized == "rapidocr":
        return RapidOCROCRProvider()
    if normalized == "auto":
        if shutil.which("tesseract"):
            return TesseractOCRProvider(lang=lang)
        if importlib.util.find_spec("rapidocr_onnxruntime") is not None:
            return RapidOCROCRProvider()
        return UnavailableOCRProvider()
    raise ValueError(f"Unknown OCR provider: {kind}")


def _quality_flags(quality: float, extra: Iterable[str] = ()) -> list[str]:
    flags = {str(flag).strip() for flag in extra if str(flag).strip()}
    if quality < 0.3:
        flags.update({"very_low_quality", "extraction_degraded"})
    elif quality < 0.7:
        flags.update({"low_quality", "extraction_degraded"})
    return sorted(flags)


def decode_text_bytes(data: bytes) -> tuple[str, list[str]]:
    """Decode document bytes across common encodings/BOMs.

    UTF-8 is preferred; UTF-16 BOMs and declared HTML charsets are honored;
    cp1252 is a conservative fallback for legacy Western-European files.
    """
    flags: list[str] = []
    if data.startswith(codecs.BOM_UTF32_LE) or data.startswith(codecs.BOM_UTF32_BE):
        flags.append("encoding_bom")
        return data.decode("utf-32", errors="replace"), flags
    if data.startswith(codecs.BOM_UTF16_LE) or data.startswith(codecs.BOM_UTF16_BE):
        flags.append("encoding_bom")
        return data.decode("utf-16", errors="replace"), flags
    charset_match = re.search(
        rb"charset\s*=\s*['\"]?\s*([A-Za-z0-9._-]+)", data[:4096], re.I
    )
    candidates: list[str] = []
    if charset_match:
        declared = charset_match.group(1).decode("ascii", errors="ignore").strip()
        if declared:
            candidates.append(declared)
    candidates.extend(["utf-8-sig", "cp1252"])
    seen: set[str] = set()
    last_error: Exception | None = None
    for encoding in candidates:
        normalized = encoding.casefold().replace("_", "-")
        if normalized in seen:
            continue
        seen.add(normalized)
        try:
            return data.decode(encoding), flags
        except (LookupError, UnicodeDecodeError) as exc:
            last_error = exc
            continue
    flags.append("encoding_repaired")
    return data.decode("utf-8", errors="replace"), flags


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
    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9À-ÖØ-ÞЀ-ӿԀ-ԯ一-鿿぀-ヿ가-힯])", cleaned
    )
    summary = " ".join(s.strip() for s in sentences[:2] if s.strip())
    if len(summary) > max_chars:
        summary = summary[:max_chars].rsplit(" ", 1)[0]
    return summary.strip()


def page_text_quality(text: str) -> float:
    words = _WORD_RE.findall(text)
    letters = sum(1 for char in text if char.isalpha())
    if len(words) < 20 and letters < 80:
        return 0.25
    bad_ratio = len(_BAD_CHAR_RE.findall(text)) / max(len(text), 1)
    vowels = set("aeiouàáâãäæèéêëìíîïòóôõöøùúûüýÿаеёиоуыэюяαεηιουω")
    alpha_tokens = [w for w in words if any(c in w.casefold() for c in vowels)]
    alpha_ratio = len(alpha_tokens) / max(len(words), 1)
    # Scripts without a Latin-style vowel distinction should not be penalized
    # merely for lacking spaces/vowels a-z.
    cjk_ratio = (
        sum(1 for char in text if '\u4e00' <= char <= '\u9fff' or '\u3040' <= char <= '\u30ff')
        / max(letters, 1)
    )
    if bad_ratio > 0.05:
        return 0.45
    if cjk_ratio < 0.5 and alpha_ratio < 0.5:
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
    flags: list[str] = field(default_factory=list)


def parse_markdown_sections(text: str, default_title: str = "Overview") -> list[SectionInput]:
    sections: list[SectionInput] = []
    current: SectionInput | None = None
    buf: list[str] = []

    def flush() -> None:
        if current is not None:
            current.body = clean_text("\n".join(buf)).strip()
            if current.body or not sections:
                sections.append(current)

    in_fence = False
    fence_marker = ""
    for line in clean_text(text).splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            marker = stripped[:3]
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif stripped.startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            if current is None:
                current = SectionInput(level=1, title=default_title)
            buf.append(line)
            continue
        match = None if in_fence else re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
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


_HTML_SKIP_TAGS = frozenset(
    {
        "script",
        "style",
        "head",
        "nav",
        "header",
        "footer",
        "aside",
        "form",
        "button",
        "select",
        "textarea",
        "svg",
        "noscript",
        "iframe",
        "object",
        "embed",
    }
)
_HTML_BOILERPLATE_TOKENS = frozenset(
    {
        "nav",
        "navigation",
        "menu",
        "header",
        "footer",
        "sidebar",
        "cookie",
        "consent",
        "popup",
        "modal",
        "breadcrumb",
        "breadcrumbs",
        "share",
        "social",
        "promo",
        "promotion",
        "advert",
        "advertisement",
        "ad",
        "related",
        "recommendations",
        "newsletter",
        "signup",
        "login",
        "toolbar",
        "banner",
    }
)
_HTML_VOID_TAGS = frozenset({"br", "img", "input", "meta", "link", "hr", "source", "wbr"})


def _html_is_boilerplate(tag: str, attrs: list[tuple[str, str | None]]) -> bool:
    if tag in _HTML_SKIP_TAGS:
        return True
    attr_map = {name.casefold(): (value or "") for name, value in attrs}
    if "hidden" in attr_map or attr_map.get("aria-hidden", "").casefold() == "true":
        return True
    style = re.sub(r"\s+", "", attr_map.get("style", "").casefold())
    if "display:none" in style or "visibility:hidden" in style:
        return True
    tokens: set[str] = set()
    for field_name in ("class", "id", "role"):
        tokens.update(
            token
            for token in re.split(r"[^a-z0-9]+", attr_map.get(field_name, "").casefold())
            if token
        )
    if tokens & _HTML_BOILERPLATE_TOKENS:
        return True
    if attr_map.get("role", "").casefold() in {"navigation", "banner", "contentinfo", "complementary"}:
        return True
    return False


class _MarkdownHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip_stack: list[str] = []
        self._heading: int | None = None
        self._pre_depth = 0
        self._blockquote_depth = 0
        self._in_table = False
        self._table_header_done = False
        self._row_cells: list[str] | None = None
        self._row_is_header = False
        self._cell_parts: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skip_stack:
            if tag not in _HTML_VOID_TAGS:
                self._skip_stack.append(tag)
            return
        if _html_is_boilerplate(tag, attrs):
            if tag not in _HTML_VOID_TAGS:
                self._skip_stack.append(tag)
            return
        if tag == "pre":
            self._pre_depth += 1
            self.out.append("\n\n```\n")
        elif tag == "blockquote":
            self._blockquote_depth += 1
            self.out.append("\n\n")
        elif tag == "table":
            self._in_table = True
            self._table_header_done = False
            self.out.append("\n\n")
        elif tag == "tr" and self._in_table:
            self._row_cells = []
            self._row_is_header = False
        elif tag in {"td", "th"} and self._in_table:
            self._cell_parts = []
            if tag == "th":
                self._row_is_header = True
        elif tag == "img" and not self._pre_depth:
            alt = dict(attrs).get("alt", "")
            if alt and alt.strip():
                self.out.append(f"{alt.strip()} ")
        elif not self._pre_depth and re.fullmatch(r"h[1-6]", tag):
            self._heading = int(tag[1])
            self.out.append("\n")
        elif not self._pre_depth and tag == "br":
            self.out.append("\n")
        elif not self._pre_depth and tag == "li":
            self.out.append("\n- ")

    def handle_endtag(self, tag: str) -> None:
        if self._skip_stack:
            if tag in self._skip_stack:
                index = len(self._skip_stack) - 1 - self._skip_stack[::-1].index(tag)
                del self._skip_stack[index:]
            return
        if tag == "pre" and self._pre_depth:
            self._pre_depth -= 1
            self.out.append("\n```\n\n")
            return
        if tag in {"td", "th"} and self._cell_parts is not None:
            cell = " ".join("".join(self._cell_parts).split())
            if self._row_cells is not None:
                self._row_cells.append(cell)
            self._cell_parts = None
            return
        if tag == "tr" and self._in_table and self._row_cells is not None:
            cells = self._row_cells
            if any(cells):
                self.out.append(" | ".join(cells) + "\n")
                if self._row_is_header and not self._table_header_done and cells:
                    self.out.append(" | ".join("---" for _ in cells) + "\n")
                    self._table_header_done = True
            self._row_cells = None
            self._row_is_header = False
            return
        if tag == "table" and self._in_table:
            self._in_table = False
            self._cell_parts = None
            self._row_cells = None
            self.out.append("\n")
            return
        if tag == "blockquote" and self._blockquote_depth:
            self._blockquote_depth -= 1
            self.out.append("\n\n")
            return
        if re.fullmatch(r"h[1-6]", tag) and self._heading is not None:
            self.out.append("\n\n")
            self._heading = None
        elif tag in {"p", "li", "div", "section", "article", "main", "figure", "figcaption"}:
            self.out.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        if self._cell_parts is not None:
            self._cell_parts.append(data)
            return
        if self._pre_depth:
            self.out.append(data)
            return
        if self._heading is not None:
            if data.strip():
                self.out.append("#" * self._heading + " " + data.strip() + "\n")
                self._heading = None
            return
        if self._blockquote_depth and data.strip():
            self.out.append("> " + data.strip() + " ")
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


def _is_table_separator(line: str) -> bool:
    stripped = line.strip()
    return "|" in stripped and "-" in stripped and bool(
        re.fullmatch(r"\|?[\s:|-]+\|?", stripped)
    )


def _starts_table(lines: list[str], index: int) -> bool:
    return (
        index + 1 < len(lines)
        and "|" in lines[index]
        and _is_table_separator(lines[index + 1])
    )


def _split_text_blocks(text: str) -> list[tuple[str, str]]:
    """Split into prose/code/table/sidebar blocks without losing structure."""
    lines = text.splitlines()
    blocks: list[tuple[str, str]] = []
    index = 0
    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue
        line = lines[index]
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            fence = stripped[:3]
            start = index
            index += 1
            while index < len(lines):
                last = lines[index].lstrip()
                index += 1
                if last.startswith(fence):
                    break
            blocks.append(("\n".join(lines[start:index]).strip(), "code"))
            continue
        if _starts_table(lines, index):
            start = index
            index += 2
            while index < len(lines) and lines[index].strip() and "|" in lines[index]:
                index += 1
            blocks.append(("\n".join(lines[start:index]).strip(), "table"))
            continue
        if stripped.startswith(">"):
            start = index
            while index < len(lines) and lines[index].lstrip().startswith(">"):
                index += 1
            blocks.append(("\n".join(lines[start:index]).strip(), "sidebar"))
            continue
        if line.startswith(("    ", "\t")):
            start = index
            while index < len(lines) and lines[index].startswith(("    ", "\t")):
                index += 1
            blocks.append(("\n".join(lines[start:index]).strip(), "code"))
            continue
        start = index
        while index < len(lines) and lines[index].strip():
            if index > start and (
                lines[index].lstrip().startswith(("```", "~~~", ">"))
                or _starts_table(lines, index)
            ):
                break
            index += 1
        blocks.append(("\n".join(lines[start:index]).strip(), "prose"))
    return blocks


def _split_long_block(block: str, max_chars: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for raw_line in block.splitlines():
        line = raw_line.rstrip()
        while len(line) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            cut = line.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            chunks.append(line[:cut].strip())
            line = line[cut:].strip()
        if not line:
            continue
        candidate = f"{current}\n{line}" if current else line
        if current and len(candidate) > max_chars:
            chunks.append(current.strip())
            current = line
        else:
            current = candidate
    if current.strip():
        chunks.append(current.strip())
    return chunks


def split_text_into_chunks(
    text: str,
    target_chars: int = TARGET_CHUNK_CHARS,
    max_chars: int = MAX_CHUNK_CHARS,
) -> list[str]:
    text = clean_text(text).strip()
    if not text:
        return []
    blocks = _split_text_blocks(text)
    if len(text) <= max_chars and all(kind == "prose" for _, kind in blocks):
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

    for block, kind in blocks:
        if kind != "prose":
            if len(block) > max_chars:
                flush()
                chunks.extend(_split_long_block(block, max_chars))
            else:
                # Keep the block intact, but pack it with neighboring text when
                # it fits; splitting every block into a tiny chunk loses the
                # term co-occurrence that makes the surrounding section useful.
                add_piece(block)
            continue
        if len(block) > max_chars:
            if current:
                flush()
            for piece in _split_sentence_pieces(block):
                add_piece(piece)
            flush()
        else:
            add_piece(block)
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


def _content_flags(text: str) -> list[str]:
    mapping = {"code": "code_block", "table": "table", "sidebar": "sidebar"}
    return sorted(
        {
            mapping[kind]
            for _, kind in _split_text_blocks(text)
            if kind in mapping
        }
    )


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
    flags: list[str] = field(default_factory=list)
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
    flags: list[str]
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
            flags=list(section.flags),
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
    *,
    source_mtime: float = 0.0,
    source_size: int = 0,
    source_hash: str = "",
    extraction_flags: Iterable[str] = (),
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
        flags: Iterable[str] = (),
        searchable: bool = True,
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
                flags=sorted({str(flag).strip() for flag in flags if str(flag).strip()}),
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
                flags=[*section.flags, *_content_flags(section.body)],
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
            flags=list(section.flags),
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
                flags=[*section.flags, *_content_flags(chunk)],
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
                extraction_flags=_quality_flags(rec.quality, rec.flags),
                searchable=rec.searchable,
                exact_keys=exact_keys,
                node_content_hash=content_hash(
                    rec.title_path + "\n" + (rec.full_text or rec.summary_source)
                ),
                token_est=estimate_tokens(rec.full_text or rec.summary_source),
            )
        )

    document_flags = sorted(
        {
            str(flag).strip()
            for flag in extraction_flags
            if str(flag).strip()
        }
        | {
            flag
            for rec in records
            for flag in _quality_flags(rec.quality, rec.flags)
        }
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
        source_mtime=float(source_mtime),
        source_size=int(source_size),
        source_hash=source_hash,
        extraction_flags=document_flags,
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


def _coerce_ocr_provider(provider: Any) -> OCRProvider:
    if provider is None:
        return UnavailableOCRProvider()
    if isinstance(provider, str):
        return default_ocr_provider(provider)
    if callable(getattr(provider, "ocr_page", None)):
        return provider  # type: ignore[return-value]
    raise TypeError("ocr_provider must be a provider name or object with ocr_page()")


def _ocr_provider_available(provider: OCRProvider) -> bool:
    return not isinstance(provider, UnavailableOCRProvider) and bool(
        getattr(provider, "available", True)
    )


def _page_needs_ocr(text: str, quality: float) -> bool:
    words = _WORD_RE.findall(text)
    letters = sum(1 for char in text if char.isalpha())
    return quality < 0.7 or (len(words) < 20 and letters < 80)


def _ocr_rendered_page(page, provider: OCRProvider, dpi: int) -> str:
    pixmap = page.get_pixmap(dpi=int(dpi), alpha=False)
    return provider.ocr_page(pixmap.tobytes("png"))


def _pdf_sections_from_toc(
    doc, *, ocr_provider: OCRProvider | None = None, ocr_dpi: int = 200
) -> list[SectionInput] | None:
    """Section slicing from the embedded PDF outline, if one is usable."""
    toc: list[tuple[int, str, int]] = []
    for level, title, page in doc.get_toc():
        clean_title = " ".join(str(title).split())
        page_no = int(page)
        if clean_title and 1 <= page_no <= doc.page_count:
            toc.append((max(1, min(6, int(level))), clean_title, page_no))
    if len(toc) < 2:
        return None

    provider = ocr_provider or UnavailableOCRProvider()
    page_texts = [page.get_text("text") for page in doc]
    qualities = [page_text_quality(text) for text in page_texts]
    page_flags: list[list[str]] = []
    for page_index, page in enumerate(doc):
        text = page_texts[page_index]
        quality = qualities[page_index]
        flags: list[str] = []
        if _page_needs_ocr(text, quality):
            if _ocr_provider_available(provider):
                try:
                    ocr_text = _ocr_rendered_page(page, provider, ocr_dpi).strip()
                except Exception:
                    flags.append("ocr_failed")
                else:
                    if ocr_text:
                        ocr_quality = page_text_quality(ocr_text)
                        if len(ocr_text) > len(text.strip()) or ocr_quality > quality:
                            page_texts[page_index] = ocr_text
                            quality = max(quality, ocr_quality, 0.75)
                            qualities[page_index] = quality
                            flags.append("ocr")
                    else:
                        flags.append("ocr_failed")
            elif not text.strip():
                flags.append("no_text_layer")
        page_flags.append(_quality_flags(quality, flags))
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
                    flags=sorted({flag for flags in page_flags[: first_page - 1] for flag in flags}),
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
            section_flags = list(page_flags[page_start - 1])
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
            section_flags = sorted(
                {flag for flags in page_flags[page_start - 1 : page_end] for flag in flags}
            )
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
                flags=section_flags,
            )
        )
    return sections or None


def pdf_sections(
    path: str | Path,
    *,
    ocr_provider: Any = None,
    ocr_dpi: int = 200,
) -> tuple[str, list[SectionInput]]:
    try:
        import fitz  # PyMuPDF, optional dependency
    except ImportError as exc:  # pragma: no cover - exercised only without extra installed
        raise RuntimeError("PyMuPDF is required for PDF ingestion: pip install 'keyrag[pdf]'") from exc

    provider = _coerce_ocr_provider(ocr_provider)
    try:
        doc = fitz.open(str(path))
    except Exception as exc:
        raise ValueError(f"Malformed or unreadable PDF: {path}") from exc
    try:
        pdf_title = str(doc.metadata.get("title") or "").strip() or Path(path).stem
        toc_sections = _pdf_sections_from_toc(doc, ocr_provider=provider, ocr_dpi=ocr_dpi)
        if toc_sections:
            return pdf_title, toc_sections
        pages_lines: list[list[dict]] = []
        qualities: list[float] = []
        page_flags: list[list[str]] = []
        for page in doc:
            lines, body_size = _pdf_page_lines(page)
            plain = "\n".join(line["text"] for line in lines)
            quality = page_text_quality(plain)
            flags: list[str] = []
            if _page_needs_ocr(plain, quality):
                if _ocr_provider_available(provider):
                    try:
                        ocr_text = _ocr_rendered_page(page, provider, ocr_dpi).strip()
                    except Exception:
                        flags.append("ocr_failed")
                    else:
                        ocr_quality = page_text_quality(ocr_text) if ocr_text else quality
                        if ocr_text and (
                            len(ocr_text) > len(plain.strip()) or ocr_quality > quality
                        ):
                            quality = max(quality, ocr_quality, 0.75)
                            flags.append("ocr")
                            lines = [
                                {
                                    "text": text.strip(),
                                    "size": body_size,
                                    "bold": False,
                                    "y0": float(line_index),
                                    "heading_level": _text_heading_level(text),
                                }
                                for line_index, text in enumerate(ocr_text.splitlines())
                                if text.strip()
                            ]
                        elif not ocr_text:
                            flags.append("ocr_failed")
                elif not plain.strip():
                    flags.append("no_text_layer")
            pages_lines.append(lines)
            qualities.append(quality)
            page_flags.append(_quality_flags(quality, flags))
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
                        flags=list(page_flags[page_idx]),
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
                            flags=list(page_flags[page_idx]),
                        )
                    body_lines.append(line["text"])
                    current.page_end = page_no
                    current.quality = min(current.quality, quality)
                    current.flags = sorted(set(current.flags) | set(page_flags[page_idx]))
        flush()
        if not sections:
            sections.append(
                SectionInput(
                    level=1,
                    title="Overview",
                    body="",
                    quality=0.25,
                    flags=_quality_flags(0.25, ["no_text_layer"]),
                )
            )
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
    source_mtime: float = 0.0,
    source_size: int = 0,
    source_hash: str = "",
    extraction_flags: Iterable[str] = (),
) -> dict:
    document = build_document_from_sections(
        doc_id=doc_id,
        source_type=source_type,
        title=title,
        sections=sections,
        source_ref=source_ref,
        source_mtime=source_mtime,
        source_size=source_size,
        source_hash=source_hash,
        extraction_flags=extraction_flags,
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
    extraction_flags: Iterable[str] = (),
) -> dict:
    sections = parse_markdown_sections(text, default_title=title or "Overview")
    return ingest_sections(
        db,
        doc_id=doc_id,
        source_type=source_type,
        title=title,
        sections=sections,
        source_ref=source_ref,
        extraction_flags=extraction_flags,
    )


def ingest_html(
    db: KeyRAGDB,
    *,
    doc_id: str,
    title: str,
    html: str,
    source_ref: str = "",
    extraction_flags: Iterable[str] = (),
) -> dict:
    sections = parse_html_sections(html, default_title=title or "Overview")
    return ingest_sections(
        db,
        doc_id=doc_id,
        source_type="web",
        title=title,
        sections=sections,
        source_ref=source_ref,
        extraction_flags=extraction_flags,
    )


def ingest_file(
    db: KeyRAGDB,
    path: str | Path,
    *,
    doc_id: str | None = None,
    source_type: str | None = None,
    title: str | None = None,
    detect_formulae: bool = True,
    ocr_provider: Any = None,
    ocr_dpi: int = 200,
) -> dict:
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    stat = file_path.stat()
    if stat.st_size > MAX_FILE_BYTES:
        raise ValueError(f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB guard: {file_path}")
    suffix = file_path.suffix.lower()
    resolved_doc_id = slugify_doc_id(doc_id or file_path.stem)
    file_hash = _file_content_hash(file_path)
    source_metadata = {
        "source_mtime": float(stat.st_mtime),
        "source_size": int(stat.st_size),
        "source_hash": file_hash,
    }

    if suffix == ".pdf":
        pdf_title, sections = pdf_sections(
            file_path, ocr_provider=ocr_provider, ocr_dpi=ocr_dpi
        )
        result = ingest_sections(
            db,
            doc_id=resolved_doc_id,
            source_type=source_type or "paper",
            title=title or pdf_title,
            sections=sections,
            source_ref=str(file_path),
            **source_metadata,
        )
        if detect_formulae:
            # Detection only: registers pending crops. No OCR runs here.
            candidates = detect_candidates_in_pdf(file_path)
            result["formula_candidates"] = register_candidates(
                db, resolved_doc_id, candidates
            )
        return result
    if suffix in {".html", ".htm"}:
        html, decode_flags = decode_text_bytes(file_path.read_bytes())
        return ingest_sections(
            db,
            doc_id=resolved_doc_id,
            source_type="web",
            title=title or file_path.stem,
            sections=parse_html_sections(html, default_title=title or file_path.stem),
            source_ref=str(file_path),
            extraction_flags=decode_flags,
            **source_metadata,
        )
    if suffix in {".md", ".markdown"}:
        text, decode_flags = decode_text_bytes(file_path.read_bytes())
        sections = parse_markdown_sections(text, default_title=title or file_path.stem)
        return ingest_sections(
            db,
            doc_id=resolved_doc_id,
            source_type=source_type or "book",
            title=title or file_path.stem,
            sections=sections,
            source_ref=str(file_path),
            extraction_flags=decode_flags,
            **source_metadata,
        )
    if suffix in {".txt", ""}:
        text, decode_flags = decode_text_bytes(file_path.read_bytes())
        sections = parse_plain_text_sections(text, default_title=title or file_path.stem)
        return ingest_sections(
            db,
            doc_id=resolved_doc_id,
            source_type=source_type or "web",
            title=title or file_path.stem,
            sections=sections,
            source_ref=str(file_path),
            extraction_flags=decode_flags,
            **source_metadata,
        )
    raise ValueError(f"Unsupported file type: {suffix or '(no extension)'}")


# ---------------------------------------------------------------------------
# Incremental directory sync
# ---------------------------------------------------------------------------
SYNC_SUPPORTED_SUFFIXES = frozenset({".pdf", ".html", ".htm", ".md", ".markdown", ".txt", ""})
SYNC_IGNORED_DIRS = frozenset(
    {".git", ".hg", ".svn", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules", ".mypy_cache", ".tox"}
)


def _resolved_source_path(source_ref: str) -> Path | None:
    if not source_ref:
        return None
    path = Path(source_ref).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _iter_sync_files(root: Path, *, recursive: bool) -> list[Path]:
    files: list[Path] = []
    candidates = root.rglob("*") if recursive else root.iterdir()
    for candidate in candidates:
        if not candidate.is_file() or candidate.name.startswith("."):
            continue
        relative_parts = candidate.relative_to(root).parts
        if any(part in SYNC_IGNORED_DIRS or part.startswith(".") for part in relative_parts[:-1]):
            continue
        if candidate.suffix.lower() in SYNC_SUPPORTED_SUFFIXES:
            resolved = candidate.resolve()
            try:
                resolved.relative_to(root)
            except ValueError:
                continue
            files.append(resolved)
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def _sync_doc_id(relative: Path) -> str:
    stem = relative.with_suffix("") if relative.suffix else relative
    return slugify_doc_id(stem.as_posix().replace("/", "-"))


def sync_dir(
    db: KeyRAGDB,
    root: str | Path,
    *,
    recursive: bool = True,
    delete_removed: bool = True,
    dry_run: bool = False,
    detect_formulae: bool = True,
    ocr_provider: Any = None,
    ocr_dpi: int = 200,
) -> dict[str, Any]:
    """Synchronize supported files under ``root`` into the database.

    Existing documents are skipped when their recorded source hash (or, for
    legacy rows, mtime+size) still matches the file. Documents previously
    synced from files under ``root`` are removed when their source disappears,
    unless ``delete_removed`` is false. Per-file failures are reported without
    aborting the rest of the sync.
    """
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise NotADirectoryError(root_path)
    files = _iter_sync_files(root_path, recursive=recursive)
    existing_docs = db.list_documents()
    existing_by_id = {doc["doc_id"]: doc for doc in existing_docs}
    existing_by_source: dict[str, dict[str, Any]] = {}
    for doc in existing_docs:
        resolved = _resolved_source_path(doc["source_ref"])
        if resolved is not None:
            existing_by_source.setdefault(str(resolved), doc)

    assigned: dict[str, str] = {}
    taken_ids: set[str] = set()
    result: dict[str, Any] = {
        "root": str(root_path),
        "dry_run": bool(dry_run),
        "recursive": bool(recursive),
        "delete_removed": bool(delete_removed),
        "added": [],
        "updated": [],
        "skipped": [],
        "removed": [],
        "failed": [],
        "total_files": len(files),
    }

    for file_path in files:
        relative = file_path.relative_to(root_path)
        existing_same_source = existing_by_source.get(str(file_path))
        if existing_same_source is not None:
            candidate_id = str(existing_same_source["doc_id"])
        else:
            preferred = _sync_doc_id(relative)
            candidate_id = preferred
            suffix = hashlib.sha256(relative.as_posix().encode("utf-8")).hexdigest()[:8]
            counter = 0
            while candidate_id in taken_ids or (
                candidate_id in existing_by_id
                and _resolved_source_path(existing_by_id[candidate_id]["source_ref"]) != file_path
            ):
                counter += 1
                candidate_id = f"{preferred}-{suffix}" if counter == 1 else f"{preferred}-{suffix}-{counter}"
                candidate_id = slugify_doc_id(candidate_id)
        taken_ids.add(candidate_id)
        assigned[str(file_path)] = candidate_id

        try:
            stat = file_path.stat()
            if stat.st_size > MAX_FILE_BYTES:
                raise ValueError(
                    f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB guard: {file_path}"
                )
            existing = existing_by_id.get(candidate_id) or existing_same_source
            unchanged = False
            if existing is not None:
                same_source = _resolved_source_path(existing["source_ref"]) == file_path
                same_size = int(existing.get("source_size") or 0) == int(stat.st_size)
                if same_source and same_size:
                    if existing.get("source_hash"):
                        unchanged = _file_content_hash(file_path) == str(existing["source_hash"])
                    else:
                        unchanged = abs(float(existing.get("source_mtime") or 0.0) - float(stat.st_mtime)) < 1e-6
            if unchanged:
                result["skipped"].append(candidate_id)
                continue
            if dry_run:
                result["updated" if existing is not None else "added"].append(candidate_id)
                continue
            ingest_file(
                db,
                file_path,
                doc_id=candidate_id,
                detect_formulae=detect_formulae,
                ocr_provider=ocr_provider,
                ocr_dpi=ocr_dpi,
            )
            result["updated" if existing is not None else "added"].append(candidate_id)
        except Exception as exc:  # keep syncing the remaining files
            result["failed"].append(
                {"path": str(file_path), "doc_id": candidate_id, "error": str(exc)}
            )

    if delete_removed:
        current_paths = {str(path) for path in files}
        for doc in existing_docs:
            resolved = _resolved_source_path(doc["source_ref"])
            if resolved is None or str(resolved) in current_paths:
                continue
            if doc["doc_id"] in taken_ids:
                continue
            try:
                under_root = resolved.is_relative_to(root_path)
            except AttributeError:  # pragma: no cover - Python <3.9 fallback
                under_root = str(resolved).startswith(str(root_path) + "/")
            if not recursive and resolved.parent != root_path:
                under_root = False
            if not under_root:
                continue
            result["removed"].append(str(doc["doc_id"]))
            if not dry_run:
                db.delete_document(str(doc["doc_id"]))

    return result
