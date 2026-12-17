"""Targeted formula fallback for born-digital PDFs.

Native text is always extracted first (see ``ingest.py``). This module only
*detects* formula-like blocks whose 2D layout collapses in linear text
(symbol fonts, integral/fraction glyphs), registers them as pending crops,
and — when a provider is configured — OCRs just those crops to LaTeX.

No whole-page OCR, no model inference by default: detection is pure
PyMuPDF block statistics, and recognition runs only via an explicitly
configured provider (e.g. a RapidLaTeXOCR / UniMERNet-T ONNX runtime capped
at 4 threads, or an online math-OCR API) on viewed pages.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import select
import shutil
import subprocess
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from keyrag.db import KeyRAGDB

MATH_FONT_HINTS = (
    "symbol",
    "math",
    "txsys",
    "txmia",
    "cmmi",
    "cmsy",
    "cmex",
    "msam",
    "msbm",
    "eufm",
    "fences",
)
_BAD_CHARS = ("\ufffd",)
_DETECTION_THRESHOLD = 0.5


@dataclass
class FormulaCandidate:
    page_no: int
    bbox: tuple[float, float, float, float]
    reason: str
    score: float


@dataclass
class FormulaResult:
    latex: str
    confidence: float | None = None


class FormulaProvider(Protocol):
    name: str
    model_version: str

    def recognize(self, crop_png: bytes) -> FormulaResult:
        ...


class UnavailableFormulaProvider:
    name = "unavailable"
    model_version = "0"

    def recognize(self, crop_png: bytes) -> FormulaResult:
        raise RuntimeError(
            "No formula OCR provider configured; crops remain pending"
        )


def _cpuset_count(cpuset: str) -> int:
    count = 0
    for part in cpuset.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            count += int(hi) - int(lo) + 1
        else:
            count += 1
    return max(count, 1)


class RapidLaTeXSidecarProvider:
    """Offline RapidLaTeXOCR via a persistent subprocess in an isolated venv.

    The sidecar (Python <=3.12 venv, see README) owns strip-splitting and
    ONNX inference. This class owns CPU discipline:

    - one persistent process (model init once, not per crop)
    - ``taskset`` pinning to ``cpuset`` (default 2 logical CPUs ≈ ≤25% peak
      on a 4C/8T i5-10300H; pass ``cpuset="0-3"`` for speed at ≤50% peak)
    - ``nice -n 10`` below interactive work
    - strictly sequential requests (one crop at a time, strips inside the
      runner are sequential too)
    """

    name = "rapidlatex-sidecar"

    def __init__(
        self,
        python_executable: str | Path,
        *,
        runner_path: str | Path | None = None,
        cpuset: str = "0-1",
        timeout_seconds: float = 180.0,
        model_version: str = "0.0.9",
    ) -> None:
        executable = Path(python_executable).expanduser()
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise RuntimeError(
                f"Sidecar Python not found/executable: {executable} "
                "(create the py3.12 venv described in README)"
            )
        self._python = str(executable)
        self._runner = (
            Path(runner_path).expanduser()
            if runner_path is not None
            else Path(__file__).with_name("_rapidlatex_runner.py")
        )
        if not self._runner.is_file():
            raise RuntimeError(f"RapidLaTeX runner script missing: {self._runner}")
        self._cpuset = cpuset
        self._timeout = float(timeout_seconds)
        self.model_version = model_version
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._counter = 0

    def _ensure_process(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        command: list[str] = []
        if self._cpuset and shutil.which("taskset"):
            command += ["taskset", "-c", self._cpuset]
        if shutil.which("nice"):
            command += ["nice", "-n", "10"]
        command += [self._python, str(self._runner)]
        env = dict(os.environ)
        # The sidecar interpreter differs from the core interpreter; never
        # let the caller's PYTHONPATH leak foreign-version packages into it.
        env.pop("PYTHONPATH", None)
        env["PYTHONNOUSERSITE"] = "1"
        threads = str(_cpuset_count(self._cpuset) if self._cpuset else 2)
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[var] = threads
        self._proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        return self._proc

    def recognize(self, crop_png: bytes) -> FormulaResult:
        with self._lock:
            proc = self._ensure_process()
            assert proc.stdin is not None and proc.stdout is not None
            self._counter += 1
            request_id = self._counter
            payload = {
                "id": request_id,
                "png_b64": base64.b64encode(crop_png).decode("ascii"),
            }
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            ready, _, _ = select.select([proc.stdout], [], [], self._timeout)
            if not ready:
                self.close()
                raise TimeoutError(
                    f"RapidLaTeX sidecar timed out after {self._timeout:.0f}s"
                )
            line = proc.stdout.readline()
            if not line:
                self._proc = None
                raise RuntimeError("RapidLaTeX sidecar exited unexpectedly")
            response = json.loads(line)
            if response.get("id") != request_id or "error" in response:
                raise RuntimeError(
                    f"RapidLaTeX sidecar error: {response.get('error', 'id mismatch')}"
                )
            latex = str(response.get("latex", "")).strip()
            score = response.get("score")
            confidence = None
            if score is not None:
                # Runner returns worst-strip loss-like score (lower better).
                confidence = max(0.0, min(1.0, math.exp(-float(score))))
            return FormulaResult(latex=latex, confidence=confidence)

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    def __enter__(self) -> "RapidLaTeXSidecarProvider":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# LaTeX -> plain searchable text
# ---------------------------------------------------------------------------
_LATEX_WORDS = {
    "int": "integral ∫",
    "sum": "sum ∑",
    "prod": "product ∏",
    "sqrt": "sqrt √",
    "infty": "infinity ∞",
    "partial": "partial ∂",
    "nabla": "nabla ∇",
    "leq": "less equal ≤",
    "le": "less equal ≤",
    "geq": "greater equal ≥",
    "ge": "greater equal ≥",
    "neq": "not equal ≠",
    "ne": "not equal ≠",
    "approx": "approx ≈",
    "cdot": "cdot ·",
    "times": "times ×",
    "div": "div ÷",
    "alpha": "alpha α",
    "beta": "beta β",
    "gamma": "gamma γ",
    "delta": "delta δ",
    "epsilon": "epsilon ε",
    "theta": "theta θ",
    "lambda": "lambda λ",
    "mu": "mu μ",
    "pi": "pi π",
    "rho": "rho ρ",
    "sigma": "sigma σ",
    "tau": "tau τ",
    "phi": "phi φ",
    "omega": "omega ω",
    "rightarrow": "arrow →",
    "to": "arrow →",
    "frac": "frac fraction",
    "dfrac": "frac fraction",
    "log": "log",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "lim": "limit lim",
}


def latex_to_plain(latex: str) -> str:
    text = unicodedata.normalize("NFKC", latex)

    def replace_command(match: re.Match[str]) -> str:
        name = match.group(1)
        return " " + _LATEX_WORDS.get(name, name) + " "

    text = re.sub(r"\\([a-zA-Z]+)", replace_command, text)
    text = re.sub(r"[{}$^_~&#%\\]", " ", text)
    return " ".join(text.split())


def region_hash(doc_content_hash: str, page_no: int, bbox: tuple[float, ...]) -> str:
    rounded = ",".join(f"{float(v):.1f}" for v in bbox)
    material = f"{doc_content_hash}|{page_no}|{rounded}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Detection (no rendering, no OCR)
# ---------------------------------------------------------------------------
def _block_score(
    text: str, fonts: set[str]
) -> tuple[float, list[str]]:
    stripped = text.strip()
    if len(stripped) < 3:
        return 0.0, []
    score = 0.0
    reasons: list[str] = []
    lowered_fonts = {font.casefold() for font in fonts}
    if any(hint in font for font in lowered_fonts for hint in MATH_FONT_HINTS):
        score += 0.4
        reasons.append("math_font")
    symbol_count = sum(1 for ch in stripped if not ch.isalnum() and not ch.isspace())
    symbol_density = symbol_count / max(len(stripped), 1)
    if symbol_density >= 0.35:
        score += 0.45
        reasons.append("high_symbol_density")
    elif symbol_density >= 0.22:
        score += 0.25
        reasons.append("symbol_density")
    elif symbol_density >= 0.15:
        score += 0.1
        reasons.append("symbol_density")
    bad_count = sum(stripped.count(ch) for ch in _BAD_CHARS) + sum(
        1 for ch in stripped if 0xE000 <= ord(ch) <= 0xF8FF
    )
    if bad_count / max(len(stripped), 1) > 0.01:
        score += 0.25
        reasons.append("bad_glyphs")
    tokens = stripped.split()
    if len(tokens) >= 4:
        isolated = sum(1 for token in tokens if len(token) == 1) / len(tokens)
        if isolated >= 0.4:
            score += 0.15
            reasons.append("fragmented_glyphs")
    if "=" in stripped:
        score += 0.1
        reasons.append("equation_marker")
    return score, reasons


def _merge_overlaps(
    candidates: list[FormulaCandidate],
) -> list[FormulaCandidate]:
    def intersects(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
        if not (a[2] < b[0] - 4 or b[2] < a[0] - 4 or a[3] < b[1] - 4 or b[3] < a[1] - 4):
            return True
        # Merge vertically adjacent formula lines in the same column into
        # one display region (better OCR context, far fewer crops).
        overlap_x = min(a[2], b[2]) - max(a[0], b[0])
        narrower = min(a[2] - a[0], b[2] - b[0])
        vertical_gap = max(b[1] - a[3], a[1] - b[3])
        return overlap_x > 0.5 * max(narrower, 1.0) and vertical_gap < 20

    merged: list[FormulaCandidate] = []
    for cand in sorted(candidates, key=lambda c: (c.bbox[1], c.bbox[0])):
        placed = False
        for existing in merged:
            if intersects(existing.bbox, cand.bbox):
                existing.bbox = (
                    min(existing.bbox[0], cand.bbox[0]),
                    min(existing.bbox[1], cand.bbox[1]),
                    max(existing.bbox[2], cand.bbox[2]),
                    max(existing.bbox[3], cand.bbox[3]),
                )
                existing.score = max(existing.score, cand.score)
                if cand.reason not in existing.reason:
                    existing.reason = f"{existing.reason}+{cand.reason}"
                placed = True
                break
        if not placed:
            merged.append(FormulaCandidate(cand.page_no, cand.bbox, cand.reason, cand.score))
    return merged


def detect_candidates_on_page(page: Any, page_no: int, max_per_page: int = 16) -> list[FormulaCandidate]:
    candidates: list[FormulaCandidate] = []
    data = page.get_text("dict")
    for block in data.get("blocks", []):
        if block.get("type") == 1:
            # Raster image: only wide/short regions look like display equations.
            bbox = tuple(float(v) for v in block.get("bbox", (0, 0, 0, 0)))
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            page_area = float(page.rect.width * page.rect.height) or 1.0
            area = max(width * height, 0.0)
            if width >= 180 and height >= 12 and width >= 3 * height and area <= 0.45 * page_area:
                candidates.append(
                    FormulaCandidate(page_no, bbox, "raster_formula_like", 0.6)
                )
            continue
        if block.get("type") != 0:
            continue
        text_parts: list[str] = []
        fonts: set[str] = set()
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text_parts.append(span.get("text", ""))
                fonts.add(str(span.get("font", "")))
        text = "".join(text_parts)
        score, reasons = _block_score(text, fonts)
        if score >= _DETECTION_THRESHOLD:
            bbox = tuple(float(v) for v in block.get("bbox", (0, 0, 0, 0)))
            candidates.append(
                FormulaCandidate(page_no, bbox, "+".join(reasons), round(score, 3))
            )
    candidates = _merge_overlaps(candidates)
    candidates.sort(key=lambda c: -c.score)
    candidates = candidates[:max_per_page]
    candidates.sort(key=lambda c: (c.bbox[1], c.bbox[0]))
    return candidates


def detect_candidates_in_pdf(path: str | Path, max_per_page: int = 16) -> list[FormulaCandidate]:
    try:
        import fitz
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyMuPDF is required: pip install 'keyrag[pdf]'") from exc
    found: list[FormulaCandidate] = []
    doc = fitz.open(str(path))
    try:
        for index, page in enumerate(doc, start=1):
            found.extend(detect_candidates_on_page(page, index, max_per_page=max_per_page))
    finally:
        doc.close()
    return found


# ---------------------------------------------------------------------------
# Registration + lazy recognition with hash cache
# ---------------------------------------------------------------------------
def register_candidates(db: KeyRAGDB, doc_id: str, candidates: list[FormulaCandidate]) -> int:
    row = db.conn.execute(
        "SELECT doc_pk, content_hash FROM documents WHERE doc_id = ?", (doc_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"Unknown doc_id: {doc_id}")
    doc_pk, doc_hash = int(row[0]), str(row[1])
    inserted = 0
    with db.conn:
        for cand in candidates:
            node_row = db.conn.execute(
                "SELECT id FROM nodes WHERE doc_pk = ? AND searchable = 1"
                " AND page_start <= ? AND (page_end IS NULL OR page_end >= ?)"
                " ORDER BY order_index LIMIT 1",
                (doc_pk, cand.page_no, cand.page_no),
            ).fetchone()
            if node_row is None:
                node_row = db.conn.execute(
                    "SELECT id FROM nodes WHERE doc_pk = ? AND searchable = 1"
                    " AND page_start <= ? ORDER BY page_start DESC, order_index DESC LIMIT 1",
                    (doc_pk, cand.page_no),
                ).fetchone()
            if node_row is None:
                continue
            cursor = db.conn.execute(
                "INSERT OR IGNORE INTO formulae"
                " (node_pk, doc_pk, page_no, bbox, region_hash, status)"
                " VALUES (?,?,?,?,?,'detected')",
                (
                    int(node_row[0]),
                    doc_pk,
                    cand.page_no,
                    json.dumps([round(float(v), 2) for v in cand.bbox]),
                    region_hash(doc_hash, cand.page_no, cand.bbox),
                ),
            )
            inserted += int(cursor.rowcount > 0)
    return inserted


def render_crop(pdf_path: str | Path, page_no: int, bbox: tuple[float, ...], dpi: int = 200) -> bytes:
    try:
        import fitz
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyMuPDF is required: pip install 'keyrag[pdf]'") from exc
    doc = fitz.open(str(pdf_path))
    try:
        page = doc[page_no - 1]
        rect = fitz.Rect(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        rect.x0 = max(page.rect.x0, rect.x0 - 6)
        rect.y0 = max(page.rect.y0, rect.y0 - 6)
        rect.x1 = min(page.rect.x1, rect.x1 + 6)
        rect.y1 = min(page.rect.y1, rect.y1 + 6)
        zoom = dpi / 72.0
        pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=rect)
        return pixmap.tobytes("png")
    finally:
        doc.close()


def export_pending_crops(
    db: KeyRAGDB,
    out_dir: str | Path,
    *,
    doc_id: str | None = None,
    page_no: int | None = None,
    limit: int = 50,
    dpi: int = 300,
) -> list[dict[str, Any]]:
    """Render pending crops to PNGs + manifest for an external recognizer.

    This is the agent-vision bridge: a multimodal agent (or human) reads the
    PNG files, writes results JSON keyed by formula_pk, and
    ``import_formula_results`` applies them through the same update path a
    programmatic provider uses.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sql = (
        "SELECT f.formula_pk, f.page_no, f.bbox, f.region_hash, d.doc_id,"
        " d.source_ref, n.node_id FROM formulae f"
        " JOIN documents d ON d.doc_pk = f.doc_pk JOIN nodes n ON n.id = f.node_pk"
        " WHERE f.status = 'detected'"
    )
    params: list[Any] = []
    if doc_id is not None:
        sql += " AND d.doc_id = ?"
        params.append(doc_id)
    if page_no is not None:
        sql += " AND f.page_no = ?"
        params.append(page_no)
    sql += " ORDER BY f.doc_pk, f.page_no, f.formula_pk LIMIT ?"
    params.append(int(limit))
    rows = db.conn.execute(sql, tuple(params)).fetchall()

    manifest: list[dict[str, Any]] = []
    for row in rows:
        bbox = tuple(float(v) for v in json.loads(str(row["bbox"])))
        png = render_crop(str(row["source_ref"]), int(row["page_no"]), bbox, dpi=dpi)
        filename = f"{int(row['formula_pk'])}.png"
        (out_path / filename).write_bytes(png)
        manifest.append(
            {
                "formula_pk": int(row["formula_pk"]),
                "doc_id": str(row["doc_id"]),
                "node_id": str(row["node_id"]),
                "page_no": int(row["page_no"]),
                "bbox": [round(float(v), 2) for v in bbox],
                "region_hash": str(row["region_hash"]),
                "file": filename,
            }
        )
    (out_path / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def import_formula_results(
    db: KeyRAGDB,
    results_path: str | Path,
    *,
    provider_name: str = "agent-vision",
    model_version: str = "session-1",
) -> dict[str, int]:
    """Apply externally produced LaTeX results (keyed by formula_pk)."""
    data = json.loads(Path(results_path).read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = []
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, dict):
                entries.append({"formula_pk": int(key), **value})
            else:
                entries.append({"formula_pk": int(key), "latex": value})
    elif isinstance(data, list):
        entries = data
    else:
        raise ValueError("Results file must be a JSON object or list")

    stats = {"imported": 0, "skipped": 0}
    for entry in entries:
        latex = unicodedata.normalize("NFKC", str(entry.get("latex", ""))).strip()
        if not latex:
            stats["skipped"] += 1
            continue
        plain = latex_to_plain(latex)
        confidence = entry.get("confidence")
        with db.conn:
            cursor = db.conn.execute(
                "UPDATE formulae SET latex=?, plain_text=?, provider=?,"
                " model_version=?, confidence=?, status='recognized',"
                " updated_at=datetime('now')"
                " WHERE formula_pk=? AND status='detected'",
                (
                    latex,
                    plain,
                    provider_name,
                    model_version,
                    float(confidence) if confidence is not None else None,
                    int(entry["formula_pk"]),
                ),
            )
        if cursor.rowcount > 0:
            stats["imported"] += 1
        else:
            stats["skipped"] += 1
    return stats


def process_pending_formulae(
    db: KeyRAGDB,
    provider: FormulaProvider,
    *,
    doc_id: str | None = None,
    page_no: int | None = None,
    limit: int = 20,
    dpi: int = 200,
    min_confidence: float | None = None,
) -> dict[str, int]:
    """OCR pending crops lazily. Recognition is cached by region hash.

    With ``min_confidence`` set, results below the threshold stay
    ``detected`` (counted as ``low_confidence``) for agent/manual review
    instead of being stored as recognized evidence.
    """
    if isinstance(provider, UnavailableFormulaProvider):
        raise RuntimeError("No formula OCR provider configured")
    sql = (
        "SELECT f.formula_pk, f.doc_pk, f.page_no, f.bbox, f.region_hash,"
        " d.source_ref FROM formulae f JOIN documents d ON d.doc_pk = f.doc_pk"
        " WHERE f.status = 'detected'"
    )
    params: list[Any] = []
    if doc_id is not None:
        sql += " AND d.doc_id = ?"
        params.append(doc_id)
    if page_no is not None:
        sql += " AND f.page_no = ?"
        params.append(page_no)
    sql += " ORDER BY f.doc_pk, f.page_no, f.formula_pk LIMIT ?"
    params.append(int(limit))
    rows = db.conn.execute(sql, tuple(params)).fetchall()

    stats = {
        "considered": len(rows),
        "recognized": 0,
        "cached": 0,
        "failed": 0,
        "low_confidence": 0,
    }
    for row in rows:
        formula_pk = int(row["formula_pk"])
        region = str(row["region_hash"])
        source_ref = str(row["source_ref"] or "")
        cached = db.conn.execute(
            "SELECT latex, plain_text, confidence FROM formulae"
            " WHERE region_hash = ? AND provider = ? AND model_version = ?"
            " AND status = 'recognized' LIMIT 1",
            (region, provider.name, provider.model_version),
        ).fetchone()
        try:
            if cached is not None:
                latex = str(cached["latex"])
                plain = str(cached["plain_text"])
                confidence = cached["confidence"]
                stats["cached"] += 1
            else:
                if not source_ref.lower().endswith(".pdf"):
                    raise RuntimeError(f"Source is not a PDF file: {source_ref!r}")
                bbox = tuple(float(v) for v in json.loads(str(row["bbox"])))
                png = render_crop(source_ref, int(row["page_no"]), bbox, dpi=dpi)
                outcome = provider.recognize(png)
                latex = unicodedata.normalize("NFKC", outcome.latex).strip()
                if not latex:
                    raise RuntimeError("Provider returned empty LaTeX")
                plain = latex_to_plain(latex)
                confidence = outcome.confidence
                if (
                    min_confidence is not None
                    and confidence is not None
                    and float(confidence) < min_confidence
                ):
                    stats["low_confidence"] += 1
                    continue
            with db.conn:
                db.conn.execute(
                    "UPDATE formulae SET latex=?, plain_text=?, provider=?,"
                    " model_version=?, confidence=?, status='recognized',"
                    " updated_at=datetime('now') WHERE formula_pk=?",
                    (latex, plain, provider.name, provider.model_version, confidence, formula_pk),
                )
            stats["recognized"] += 1
        except Exception:
            with db.conn:
                db.conn.execute(
                    "UPDATE formulae SET provider=?, model_version=?, status='failed',"
                    " updated_at=datetime('now') WHERE formula_pk=?",
                    (provider.name, provider.model_version, formula_pk),
                )
            stats["failed"] += 1
    return stats
