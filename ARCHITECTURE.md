# KeyRAG — Architecture Document

## Overview

KeyRAG is a **zero-neural hierarchical lexical RAG system** that enables GPU/LLM-free searching of books and papers. The core philosophy is: *SQLite is the librarian; the LLM is the reader.* Default retrieval is lexical/FTS5; no local embedding models are loaded unless the user opts into the gated semantic fallback (`QueryConfig.semantic_index`).

The system targets **<3% average CPU** on a 4C/8T i5-10300H laptop and **sub-20ms query latency** at 100k searchable nodes.

---

## High-Level Pipeline

```mermaid
flowchart TD
    A[Document Ingest / sync_dir] -->|PDF/HTML/MD/TXT| B[Decode + PyMuPDF / HTML Parser]
    B -->|textless PDF pages, opt-in| B2[OCR Provider]
    B2 --> C
    B --> C[Section Tree + Heading Hierarchy]
    C --> D[Leaf Chunking (700 char target, blocks intact)]
    D --> E[Distinctive Key Extraction]
    E -->|Formula blocks| F[Formula Detection (PyMuPDF stats)]
    F --> G[Hash-Cached Pending Crops (SQLite)]
    D & E & G --> H[DocumentInput (Node list + exact_keys)]
    H -->|atomic replace| I[SQLite FTS5 DB]
    I -->|Query| J[QueryEngine 3-Tier Waterfall]
    J -->|RRF Fusion| K[Ranked Hits + Context Packets]
    K -->|Evidence Packets| L[BYOK LLM / GPU Server]
```

---

## 1. Ingestion Pipeline (`keyrag/ingest.py`)

### 1.1 Document Format Support

| Format | Parser | Key Features |
|---|---|---|
| **PDF** (born-digital + scanned) | PyMuPDF (`fitz`) | TOC-first heading extraction, font-heuristic section parsing, formula block detection; per-page quality flags and opt-in OCR (Tesseract/RapidOCR/custom) for pages without usable text |
| **HTML** | Custom HTML parser (`_MarkdownHTMLParser`) | Boilerplate stripping (script/style/head/nav/header/footer/forms/hidden/cookie-promo classes), table→Markdown rows, `<pre>`→fenced code, blockquotes, alt text |
| **Markdown** | Markdown heading regex (fence-aware) | ATX/Setext headings, fenced-code preservation, body extraction |
| **Plain Text** | Numbered-heading regex + Markdown parser | Chapter/section numbering detection, uppercase heading detection, Unicode heading text |

Text files are decoded from bytes (`utf-16`/BOM, declared charset, UTF-8, then
cp1252 fallback). Ingestion records `extraction_quality` plus flags such as
`ocr`, `ocr_failed`, `no_text_layer`, `low_quality`, `encoding_bom`,
`encoding_repaired`, `code_block`, `table`, and `sidebar`.

### 1.2 Section Tree Building

1. Extract sections (TOC if available; otherwise font-size/bold heuristic)
2. Build a `_SectionNode` tree respecting heading levels (1-6)
3. Post-order traversal emits records:
   - **Structural nodes** (heading tree) — `searchable=0`, used for `title_path` and parent context
   - **Leaf chunks** — `searchable=1`, full-text indexed, distinctive keys attached
   - Adjacent leaves linked via `prev_id`/`next_id` for document-order traversal

### 1.3 Chunking (`split_text_into_chunks`)

- Target: 700 characters per chunk
- Max: 1200 characters
- Sentence-aware splitting with paragraph boundaries
- Fenced/indented code, tables, and blockquotes/sidebars are indivisible
  blocks (split only at line boundaries if a block exceeds the max), then
  packed with neighboring text when they fit
- Guarantees every leaf has >= 300 chars (minimum threshold)

### 1.4 Distinctive Key Extraction

Three classes of keys per leaf chunk:

| Key Type | Source | Weight |
|---|---|---|
| **meta keys** | Title path tokens + distinctive terms (DF/IDF over doc's own leaves) | 0.55 |
| **identifiers** | CVE/CWE/CAPEC codes, entity patterns, code patterns, acronyms | 1.0 |
| **aliases** | `FullName (AK)` patterns from prose | 0.95 |

The `distinctive_terms` function uses either C++ `term_counts` nanobind kernel (~1.7× faster) or pure-Python fallback.

### 1.5 Formula Detection (`keyrag/formulae.py`)

**Pure PyMuPDF block statistics — formula detection registers crops only and never OCRs them during ingest.** (Whole-page OCR for textless pages is the separate opt-in provider in §1.1.)

Per-block scoring combines:

| Feature | Contribution |
|---|---|
| Math font hints (symbol, txsi, cmmi, etc.) | +0.4 |
| Symbol density >= 0.35 | +0.45 |
| Symbol density 0.22–0.35 | +0.25 |
| Symbol density 0.15–0.22 | +0.10 |
| Bad glyphs (fffd, emoji blocks) | +0.25 |
| Fragmented glyphs (>=40% 1-char tokens) | +0.15 |
| Equation marker (`=`) | +0.1 |

Threshold: score >= 0.5 triggers registration as pending crop.

**Detection results are hash-cached** via `region_hash(doc_content_hash, page_no, bbox)` — deduplication across re-ingests.

**Pending crops are registered** in the `formulae` table with status `detected`. No OCR runs during ingest.

### 1.6 Public Ingest Entry Points

- `ingest_text(db, doc_id, title, text, source_type)` — Markdown-like text
- `ingest_html(db, doc_id, title, html)` — HTML pages
- `ingest_file(db, path, ocr_provider=None)` — PDF/HTML/MD/TXT from path; records source mtime/size/hash and decode/extraction flags; `ocr_provider="auto"|"tesseract"|"rapidocr"` or a provider object OCRs textless PDF pages
- `ingest_sections(db, doc_id, source_type, title, sections)` — pre-parsed sections
- `sync_dir(db, root)` / `KeyRAG.sync_dir` / `keyrag sync` — incremental directory sync keyed by source hash (mtime+size fallback), with dry-run, non-recursive, and keep-removed modes

All entry points call `db.replace_document(document)` for atomic replace-on-reingest.

---

## 2. Storage Layer (`keyrag/db.py`)

### 2.1 Schema (v4)

Core tables:

| Table | Purpose |
|---|---|
| `documents` | Document metadata (doc_pk, doc_id, source_type, title, source_ref, content_hash, source_mtime, source_size, source_hash, extraction_flags, version) |
| `nodes` | Leaf chunks + structural parents (id, node_id, doc_pk, level, order_index, title, title_path, summary, keys, full_text, content_hash, token_est, page_start/end, extraction_quality, extraction_flags, searchable) |
| `node_keys` | Exact-match side table (node_pk, key_display, key_raw_lower, key_alnum_compact, key_type, weight) — **immune to porter stemming** |
| `key_trigrams` | Trigram index for typo/prefix matching (trigram, node_pk) |
| `meta_fts` | FTS5 virtual table: keys + title_path + summary (tokenize=porter unicode61 remove_diacritics 2); BM25 column weights 6/3/1 |
| `body_fts` | FTS5 virtual table: full_text (same tokenizer) |
| `field_fts` | Combined fielded FTS5 external-content table: title_path + keys + summary + full_text (same tokenizer), trigger-synced for searchable rows |
| `meta_vocab` | `fts5vocab(meta_fts, 'row')` vocabulary view used for corpus-derived spell correction |
| `formulae` | Detected/recognized formula blocks (formula_pk, node_pk, doc_pk, page_no, bbox, region_hash, latex, plain_text, provider, model_version, confidence, status) |
| `formula_fts` | FTS5 on formulae.latex + plain_text, only status='recognized' rows |

**Triggers** keep FTS tables in sync on node insert/delete/update and formula status changes. Schema migrations run in place: v1→v2 adds the formula tables, v2→v3 adds `field_fts`/`meta_vocab` and rebuilds `field_fts` from `nodes`, v3→v4 adds source-metadata and extraction-flag columns. `KeyRAGDB(..., read_only=True)` opens an existing v4 file without creating or migrating it.

### 2.2 WAL Mode

- `PRAGMA journal_mode=WAL` — write-ahead log for concurrent readers
- `PRAGMA synchronous=NORMAL` — balance between safety and speed
- `PRAGMA foreign_keys=ON` — cascading delete on documents

### 2.3 Atomic Document Replace

`replace_document()`:

1. Delete existing nodes + triggers fire delete cascades
2. Insert new nodes + triggers fire insert cascades
3. Update exact_keys + key_trigrams (INSERT OR IGNORE)
4. All-or-nothing via `with self.conn:` transaction

---

## 3. Query Engine (`keyrag/query.py`)

### 3.1 3-Tier Waterfall Retrieval

#### Tier 1: Exact Key Matching

- Extract query IDs via `_ID_PATTERNS` (CVE, CWE, CAPEC, CAP codes, chapter/section patterns)
- Look up in `node_keys` by `key_raw_lower` or `key_alnum_compact`
- Return limited candidates (`candidate_limit=100`)
- **SKOG**: if exactly 1 hit with coverage >= 0.5 → skip Tier 2, label confidence "high"

#### Tier 2: Fielded Meta FTS5 BM25 + Gate

- Query `meta_fts` with AND operator (all query terms must appear); BM25
  column weights keys 6×, title_path 3×, summary 1×
- **Coverage gate**: fraction of query terms present in top candidate's meta fields
- **Margin ratio**: (2nd-best score - best score) / |best score|
- **Decision**: if coverage >= 0.75 **and** margin >= 0.15 → confidence "high", skip widening
- Otherwise → proceed to Tier 3 widening

#### Tier 3: Gated Widening + RRF

When Tier 2 doesn't achieve "high" confidence, the following sources are activated (all over the **same narrowed candidate pool**). Query tokens are alphanumeric (`[A-Za-z0-9]+`), so identifiers like `snake_case` names, paths, and flags split into matchable terms while exact identifiers also live in `node_keys`. Out-of-vocabulary query terms get corpus-derived spell corrections from `meta_vocab` (deletion-prefix match, edit distance ≤ 2, highest document frequency) added to OR-style widening only:

| Source | Operator | Weight (RRF) |
|---|---|---|
| `meta_or` | FTS5 OR (terms + spell corrections) | 0.7 |
| `body` | FTS5 AND then OR fallback | 0.9 |
| `field` | `field_fts` OR over combined title/keys/summary/body | 0.8 |
| `prefix` | FTS5 prefix on terms >= 4 chars | 0.5 |
| `trigram` | key_trigrams overlap (>= 35% of rare grams) | 0.6 |
| `formula` | `formula_fts` OR tokens | 1.2 |
| `static` | Potion embed dot-product (if enabled) | `static_weight` (default 1.0) |
| `arctic` | Arctic XS embed dot-product (if enabled) | `arctic_weight` (default 0.5) |
| `semantic` | Gated local ONNX embed (if enabled) | `semantic_weight` (default 2.5) |
| `fuzzy` | rapidfuzz whole-haystack ratio | 0.5 |
| `phrase` | Verbatim phrase in body (nanobind `count_phrase` or Python fallback) | 1.2 |

**Reciprocal Rank Fusion** merges all sources without score-scale normalization:

```
fused[pk] += weight * (1.0 / (60 + rank))
```

where `rank` is the 1-based position within each source's ranked list.

#### Head Reranker

After RRF, only the fused head (`rerank_pool=50`) is rescored with cheap
lexical features computed from already-fetched rows; the tail keeps RRF order:
normalized fused score + heading coverage (0.4) + body coverage (0.2) + term
proximity (0.1) + fuzzy heading trigram match (0.3) + verbatim phrase match
(weight 0.0 after tuning). Disable with `rerank=False`.

#### Gated Semantic Fallback (optional)

`QueryConfig.semantic_index` enables a local ONNX embedder (BGE-small or
E5-small, int8 CPU) that adds a `semantic` RRF source **only when** lexical
confidence is not high, coverage < `semantic_gate_coverage` (0.5), or exact
matches are ambiguous (`candidate_counts["exact"] >=
semantic_gate_exact_ambiguous`, default 10). It is never global dense fusion:
confident exact/lexical queries never invoke the embedder, and the lexical
path is unchanged when `semantic_index` is `None` (the default).

### 3.2 Phrase Matching

When widening is active AND (user quoted phrase OR small margin), verifies if any candidate's body contains the query phrase verbatim:

- Uses C++ `count_phrase` nanobind kernel (~2.9× faster) if available
- Pure-Python fallback: tokenize body with `builder_tokens`, count exact phrase matches
- If found: +1.2 RRF boost

### 3.3 Fuzzy Matching

When union of candidates is non-empty after widening:

- Token-level fuzzy match against title_path + keys + summary
- rapidfuzz ratio if available, else Python `difflib`
- +0.5 RRF boost

### 3.4 Context Assembly

After rerank, top-k hits are assembled into `ContextPacket` objects:

- Snippet around query terms (900 char max, preserves surrounding context)
- Parent summary (from heading tree) — token-budgeted
- Token budget: 2500 tokens total (configurable), enforced strictly before
  adding each packet/parent. `QueryConfig.token_counter` enables exact counts
  (e.g. `OnnxTextEmbedder.count_tokens`, WordPiece with CLS/SEP); otherwise a
  conservative estimate is used. Packets record both `tokens` (exact when
  available) and `token_est`.
- De-duplication by `content_hash`

---

## 4. Optional Widening Sources

### 4.1 Static Vectors (Potion) (`keyrag/static_vectors.py`)

- **Matrix**: 63,091 x 512 fp32 token->vector table (safetensors)
- **Encoding**: WordPiece tokenization + mean pooling + L2 normalization
- **Cost**: Pure NumPy — no transformer inference
- **Storage**: Sidecar memmap `<db>.static.npy` + JSON manifest keyed by node_pk
- **Scoring**: Dot-product over candidate pool only (not whole index)
- **Weight**: `static_weight` in QueryConfig (default 1.0)
- **Status**: Off by default after measured neutral-to-negative fusion results

### 4.2 Arctic XS (`keyrag/arctic_vectors.py`)

- **Model**: Snowflake `snowflake-arctic-embed-xs` int8 ONNX
- **Tokenization**: WordPiece over vocab.txt (pure Python or C++ native kernel)
- **Encoding**: Mean pooling with [CLS]/[SEP], capped at 256 tokens
- **Dim**: 384 (int8)
- **Query cache**: In-process LRU (up to 5000 entries)
- **Scoring**: Dot-product over candidate pool only
- **Weight**: `arctic_weight` in QueryConfig (default 0.5)
- **Status**: Off by default; scoped fusion at weight 0.5 preserves recall but doesn't rescue rephrase misses

### 4.3 Gated ONNX Semantics (`keyrag/onnx_embedder.py`)

- **Models**: `bge-small-en-v1.5` (CLS pooling, query prefix) and `e5-small-v2`
  (mean pooling, `query:` / `passage:` prefixes), int8 ONNX CPU
- **Index**: `StaticVectorIndex` sidecar vectors + manifest keyed by node_pk,
  rebuilt when searchable node content hashes change
- **Scoring**: dot-product over the narrowed candidate pool (or full index only
  when the pool is empty); RRF weight `semantic_weight=2.5`
- **Token counting**: `count_tokens()` returns exact WordPiece counts including
  CLS/SEP for strict context budgeting
- **Status**: Off by default; only enabled by passing `QueryConfig(semantic_index=...)`
  and only consulted through the semantic gate (low confidence, coverage
  < 0.5, or ≥10 ambiguous exact matches)

The static/arctic sources are **optional** behind `--static-model-dir` and `--arctic-model-dir` CLI flags. They activate only in the Tier3 widening stage and only over the already-narrowed candidate pool; the gated ONNX fallback follows the same scoped-fusion rule.

---

## 5. Formula Fallback Pipeline (`keyrag/formulae.py`)

### 5.1 Detection (Ingest-Only)

- PyMuPDF block statistics, no rendering
- Hash-cached region hashes for deduplication
- Registered as `status='detected'` in `formulae` table

### 5.2 Lazy Recognition

Two pathways:

| Pathway | Mechanism |
|---|---|
| **Agent-vision** | Multimodal agent reads PNG crops (via `export_pending_crops`) writes JSON results |
| **RapidLaTeX sidecar** | Persistent subprocess with ONNX inference, `taskset` CPU pinning, `nice` priority |

### 5.3 `export_pending_crops / import_formula_results` Bridge

- `export_pending_crops(db, out_dir)` — renders PNG crops + manifest.json
- Agent/manual reads PNGs, writes results keyed by `formula_pk`
- `import_formula_results(db, results_path)` — applies externally produced LaTeX results
- Updates `formulae` table: `latex`, `plain_text`, `provider`, `model_version`, `confidence`, `status='recognized'`

### 5.4 `process_pending_formulae`

- Lazily OCRs pending crops via a `FormulaProvider`
- **`min_confidence` gate**: results below threshold stay `detected` (counted as `low_confidence`) for manual review
- Cached by `region_hash + provider + model_version` — second+ recognition O(1)

### 5.5 Formula FTS Search

When `formula_fts` has recognized rows, queries can search by LaTeX or plain text:

```sql
SELECT ... FROM formula_fts MATCH 'integral' ORDER BY bm25(formula_fts, 2.0, 1.0)
```

---

## 6. Session / CPU Measurement (`keyrag/session.py`)

- Measures **retrieval-only** CPU (LLM generation excluded by design)
- Think-time sleeps are **idle wall time**; CPU measured with `time.process_time()`
- Reports:
  - `cpu_percent_of_system` — share of total system capacity (Task Manager style)
  - `cpu_percent_one_core_equivalent` — % of a single core busy
  - Per-query wall mean, CPU mean, CPU max
- **Baseline**: idle probe (5s bare DB connection) reports ~0.0002% system CPU

---

## 7. Golden Set and Benchmark Evaluation (`golden.py`, `compare.py`, `bench_corpus.py`)

- **Legacy golden set**: 42 queries across 5 classes from 3 local (non-distributed)
  PDFs: exact_id, heading, body_phrase, typo, and handwritten rephrase.
- **Public benchmark**: 130 handwritten queries over 10 pinned open documents
  (Python docs, RFCs, arXiv papers, Sherlock Holmes). `benchmarks/corpus_manifest.json`
  pins URLs + SHA-256; `scripts/build_bench_corpus.py` verifies downloads and
  builds a deterministic SQLite DB. Targets are section substrings resolved
  against `nodes.title_path`; the split is document-level (logging/sherlock held out).
- **Metrics**: recall@5 and MRR with bootstrap 95% CIs, per class and per split.
- **Baselines in `compare.py`**: raw FTS5 BM25, tuned fielded FTS5 (title weight,
  prefix, trigram, RRF), single-shot grep, BGE/E5 int8 ONNX dense, RRF hybrid,
  and gated semantic KeyRAG (`keyrag_semantic` over `StaticVectorIndex`).
- **Answer smoke metrics**: valid citation rate, lexical claim support,
  context/answer token counts (exact WordPiece counts when the ONNX embedder is
  loaded; extractive answerer or injected answer function).
- **Synthetic benchmark**: 100k nodes, overall p95 = 9.1 ms (heading 9.2 ms),
  all SLOs met

---

## 8. LLM Bridge (`keyrag/llm_bridge.py`)

- Injection-safe evidence packets (structured, citation-validated)
- BYOK chat client (API key only; no local LLM in steady state)
- Citation validation with empty-hit short-circuit

---

## 9. C++ Nanobind Kernels (`native/_native.cpp`)

| Kernel | Function | Measured Speedup |
|---|---|---|
| `basic_tokens` | ASCII tokenization (split on space/punct) | — (pure-Python fallback identical) |
| `term_counts` | Per-text term → DF counts (with stopword filter) | **1.7×** |
| `WordPieceTokenizer.make` | WP tokenizer construction | — |
| `WordPieceTokenizer.tokenize` | WP token → ID sequence | — |
| `WordPieceTokenizer.tokenize_batch` | Batch WP tokenization | — |
| `count_phrase` | Phrase occurrence count in token stream | **2.9×** |

All pure-Python fallbacks are **behaviorally identical** for ASCII/English corpora; only unicode edge cases may differ.

---

## 10. Publishing & Installation

### 10.1 Build System

- `pyproject.toml` — modern metadata, SPDX license expression, optional deps
- `setup.py` — nanobind + C++ extension (gates GCC flags to non-Windows)
- `MANIFEST.in` — sdist exclusions: no PDFs, no `.db`, no `.so`, no model files

### 10.2 Single-Command Install

```bash
pip install keyrag          # one command
# → builds _native.cpython-312-x86_64-linux-gnu.so if compiler present
# → pure-Python fallback otherwise (install never fails)
```

### 10.3 Optional Dependencies

```toml
[project.optional-dependencies]
pdf = ["PyMuPDF>=1.24"]
fuzzy = ["rapidfuzz>=3"]
static = ["numpy>=1.26"]
arctic = ["numpy>=1.26", "onnxruntime>=1.20"]
native = ["nanobind"]  # pulled in by setup.py
dev = ["pytest", "pytest-mock", "twine", "build"]
```

### 10.4 From GitHub (pre-PyPI)

```bash
pip install git+https://github.com/SULphurix242/KeyRag.git
# → same behavior: native when compiler available, pure-Python fallback
```

---

## System Requirements

| Component | Minimum | Recommended |
|---|---|---|
| Python | 3.11 | 3.12+ |
| RAM | 2 GB | 4+ GB (for 100k+ nodes) |
| CPU | 2 cores | 4C/8T (i5-10300H class) |
| Disk | 100 MB free | SSD preferred |
| Optional (PDF) | PyMuPDF | — |
| Optional (fuzzy) | rapidfuzz | — |
| Optional (static) | numpy + safetensors | — |
| Optional (Arctic) | numpy + onnxruntime | — |
| Optional (native) | C++ compiler + nanobind | — |
