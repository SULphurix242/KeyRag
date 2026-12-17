"""RapidLaTeXOCR sidecar runner (runs under the isolated py3.12 venv).

Protocol: one JSON object per line on stdin
  {"id": int, "png_b64": str}
Responses on stdout, one JSON object per line:
  {"id": int, "latex": str, "score": float}   score = worst strip loss (lower better)
  {"id": int, "error": str}

The multi-formula crop is split into single-formula strips by horizontal
ink projection (blank-row gaps), whitespace/item-number trimmed, then each
strip is recognized sequentially by the ONNX encoder-decoder.
"""
from __future__ import annotations

import base64
import io
import json
import sys

import numpy as np
from PIL import Image


def _ink_bands(arr: np.ndarray) -> list[tuple[int, int]]:
    ink = arr < 128
    row_ink = ink.sum(axis=1)
    gap = max(8, int(arr.shape[0] * 0.008))
    bands: list[tuple[int, int]] = []
    start: int | None = None
    last_ink = -10**9
    for y, count in enumerate(row_ink):
        if count > 0:
            if start is None:
                start = y
            last_ink = y
        elif start is not None and y - last_ink >= gap:
            bands.append((start, last_ink))
            start = None
    if start is not None:
        bands.append((start, last_ink))
    return bands


def _trim_and_drop_number(strip: Image.Image) -> Image.Image:
    gray = np.array(strip.convert("L"))
    ink = gray < 128
    if not ink.any():
        return strip
    rows = np.where(ink.any(axis=1))[0]
    cols = np.where(ink.any(axis=0))[0]
    y0, y1 = int(rows[0]), int(rows[-1])
    x0, x1 = int(cols[0]), int(cols[-1])
    pad = 8
    y0 = max(0, y0 - pad)
    y1 = min(gray.shape[0] - 1, y1 + pad)
    x0 = max(0, x0 - pad)
    x1 = min(gray.shape[1] - 1, x1 + pad)
    cropped = strip.crop((x0, y0, x1 + 1, y1 + 1))

    # Drop a leading item-number cluster ("11.") if separated from the
    # formula by a clear vertical white gap within the left quarter.
    arr = np.array(cropped.convert("L")) < 128
    col_ink = arr.sum(axis=0)
    width = arr.shape[1]
    blank_run = 0
    for x in range(int(width * 0.25)):
        if col_ink[x] == 0:
            blank_run += 1
            if blank_run >= 15 and x - blank_run <= int(width * 0.18):
                return cropped.crop((x - blank_run + 1, 0, width, cropped.height))
        else:
            blank_run = 0
    return cropped


def split_strips(png_bytes: bytes) -> list[Image.Image]:
    image = Image.open(io.BytesIO(png_bytes)).convert("L")
    arr = np.array(image)
    bands = _ink_bands(arr)
    if not bands:
        return [image]
    strips: list[Image.Image] = []
    for top, bottom in bands:
        strip = image.crop((0, top, image.width, bottom + 1))
        strips.append(_trim_and_drop_number(strip))
    return strips


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main() -> int:
    from rapid_latex_ocr import LaTeXOCR

    engine = LaTeXOCR()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            png_bytes = base64.b64decode(request["png_b64"])
            latex_parts: list[str] = []
            worst_score: float | None = None
            for strip in split_strips(png_bytes):
                latex, score = engine(_png_bytes(strip))
                latex_parts.append(str(latex).strip())
                value = float(score)
                worst_score = value if worst_score is None else max(worst_score, value)
            response = {
                "id": request_id,
                "latex": "\n".join(part for part in latex_parts if part),
                "score": worst_score,
            }
        except Exception as exc:  # keep the sidecar alive per-request
            response = {"id": request_id, "error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
