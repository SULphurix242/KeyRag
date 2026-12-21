# Changelog

## Unreleased

## 0.2.0 — 2026-12-21

- M4 harness integration: dependency-free MCP server (`keyrag mcp --db docs.db`,
  also `keyrag-mcp`) over stdio JSON-RPC with versioned tool schemas
  (`keyrag.mcp/1`), read-only `retrieve`/`stats` by default, and opt-in
  `ingest_text`/`ingest_file`/`sync_dir`/`remove` with `--allow-ingest`
  (optional `--root` path confinement and `--semantic-model-dir`).
- `KeyRAG` API stabilization: read-only mode, per-thread SQLite connections
  for file databases (in-memory stays thread-bound), `reconfigure()`,
  `context_tokens`/`token_budget`/`schema_version` in retrieval payloads, and
  `asyncio.to_thread` wrappers plus an `AsyncKeyRAG` facade.
- CI: benchmark regression gate (`keyrag compare --baseline ...`), seeded
  fuzz/property tests for queries/ingest/sync, packaging smoke tests, and a
  Linux/macOS/Windows × Python 3.11–3.14 matrix. Release workflow also builds
  the pure-Python wheel fallback for macOS/Windows.
- M3 ingestion robustness: schema v4 stores source mtime/size/hash and
  extraction-quality flags on documents/nodes (v3→v4 migration). PDF pages
  without a usable text layer can use an opt-in OCR provider (Tesseract
  executable or RapidOCR via the new `ocr` extra); failures are flagged rather
  than silently indexed as good text.
- Structure-preserving ingestion: fenced/indented code, Markdown and HTML
  tables, and blockquotes/sidebars stay intact during chunking; the Markdown
  parser is fence-aware; HTML boilerplate (nav/header/footer/forms/hidden or
  cookie/promo/sidebar-classed blocks) is removed; text ingestion handles
  UTF-16 BOMs, declared charsets, cp1252 fallback, and Unicode/multilingual
  candidate terms and query tokens.
- Incremental sync: `KeyRAG.sync_dir(path)` and `keyrag sync` ingest changed
  files by source hash/mtime+size, skip unchanged files, remove vanished
  managed documents, support dry runs/non-recursive sync, and continue past
  per-file failures.
- Robustness tests for scanned PDFs (fake OCR provider), malformed PDFs, the
  file-size guard, messy HTML, and non-English UTF-16 text. Rebuilt the public
  benchmark on schema v4 (10/10 documents; 2,518 searchable nodes; DB
  `5222a1f1…0f5`): lexical 0.8615 recall@5 / 0.7415 MRR, gated BGE 0.9231 /
  0.8022, gated E5 0.9154 / 0.7915.
- M2 retrieval quality: schema v3 adds an external-content combined fielded
  FTS5 index (`field_fts`: title_path/keys/summary/body, porter) plus
  `meta_vocab` (`fts5vocab`) for corpus-derived spell correction of
  out-of-vocabulary terms; v2 databases migrate in place and rebuild
  `field_fts`; `integrity_check` covers it.
- Query engine: fielded BM25 source, weighted `meta_fts` BM25, lexical head
  reranker (heading/fuzzy-heading/body coverage + term proximity; phrase
  weight 0 after tuning), code-aware identifier keys/splitting, and optional
  **gated** semantic fallback (`QueryConfig.semantic_index`,
  `semantic_weight=2.5`) triggered only on low lexical confidence, coverage
  < 0.5, or ≥10 ambiguous exact matches — never global dense fusion.
- Exact token budgeting: `OnnxTextEmbedder.count_tokens()` (WordPiece with
  CLS/SEP) feeds `QueryConfig.token_counter`; `ContextPacket.tokens` and
  `assemble_context` enforce the budget with exact counts when available.
- `keyrag compare` gains the `keyrag_semantic` strategy and reports exact
  answer token counts. Updated public benchmark numbers (130 queries, 2,537
  searchable nodes, top-5, schema v3): KeyRAG lexical 0.8769 recall@5 / 0.7321
  MRR (up from 0.7846 / 0.5832); gated BGE semantic 0.9385 / 0.7846; gated E5
  semantic 0.9154 / 0.7681; BGE dense 0.8923 / 0.7605; raw FTS5 0.8154 /
  0.6788. Lexical p95 12.7 ms (benchmark) and 9.1 ms (100k synthetic).
- Add the reproducible public benchmark for M1: a pinned 10-document corpus
  (`benchmarks/corpus_manifest.json` + `scripts/build_bench_corpus.py`, with
  download SHA-256 verification and a deterministic DB), 130 handwritten
  queries split by document into dev (106) and holdout (24), and committed
  summary reports under `benchmarks/results/`.
- Upgrade `keyrag compare`: bootstrap 95% CIs, per-class and per-split
  breakdowns, tuned FTS5 (title weighting/prefix/trigram RRF), single-shot grep,
  BGE/E5 int8 ONNX dense baselines with correct prefixes, hybrid RRF,
  answer/citation smoke metrics (valid citation rate, unsupported claim rate,
  tokens), `--corpus` auto-build, and `--summary-only` reports.
- Publish the first public benchmark numbers: BGE-small dense 0.8923 recall@5 /
  0.7605 MRR, E5-small hybrid 0.8692 / 0.7736, raw FTS5 0.8154 / 0.6788, tuned
  FTS5 0.8077 / 0.7006, grep 0.8077 / 0.6337, KeyRAG 0.7846 / 0.5832 (130
  queries, 2,537 searchable nodes, top-5). KeyRAG's only clear class win is
  typos; this supersedes the earlier pilot and motivates M2.
- Add `KeyRAG` high-level in-process facade (`from keyrag import KeyRAG`) for
  agent-harness integration: `add_text`/`add_html`/`add_file`, `retrieve()`
  returning prompt-ready context + citations + JSON-serializable payload, and
  optional `answer()` with the existing LLM bridge.
- Document harness usage and the earlier pilot results (superseded by the public benchmark above): KeyRAG 0.9524
  recall@5 / 0.8393 MRR vs raw FTS5 0.5952 / 0.5464, Arctic dense 0.5000 /
  0.4286, and hybrid 0.6667 / 0.5083 (42 queries, 1,007 nodes, top-5).
  Label these as local pilot results and document the data caveats: 3 local
  gitignored PDFs, queries derived from the index, naive baselines, small N.
- Document macOS installation in the README and publishing guide: sdist-only
  install, Xcode Command Line Tools for native kernels, `KEYRAG_NO_NATIVE=1`
  pure-Python override, and the Homebrew venv requirement. Clarify that 0.1.0
  publishes Linux wheels only.

## 0.1.0 — 2026-12-19

Initial public release.

- Zero-neural hierarchical retrieval over SQLite FTS5: exact-key tier,
  metadata BM25 with coverage/margin gate, gated widening (OR, prefix,
  trigram, body FTS, exact-phrase, optional fuzzy), RRF fusion,
  parent/neighbor context expansion under a token budget.
- TOC-first PDF ingestion (PyMuPDF) with font-heuristic fallback; HTML,
  Markdown, and plain-text ingestion; DF-distinctive key extraction and
  acronym/alias learning; atomic per-document replace; schema migrations.
- Targeted formula fallback: math-font/symbol-density detection registers
  pending crops (hash-cached); offline RapidLaTeX sidecar provider and
  agent-vision import path share one `FormulaProvider` interface;
  recognized LaTeX is indexed in `formula_fts`.
- Optional static-vector (potion) and Arctic XS widening sources
  (off by default after measured neutral/negative fusion results).
- Optional C++ nanobind kernels (`term_counts`, WordPiece batch
  tokenization, phrase counting) with pure-Python fallbacks.
- BYOK/GPU LLM bridge with injection-safe evidence packets, empty-hit
  short-circuit, and citation validation.
- Golden-set evaluator and synthetic benchmark harness (100k-node SLOs);
  reading-session CPU measurement.
- Pip packaging: single-sourced version, `keyrag` / `keyrag-bench` /
  `keyrag-golden` / `keyrag-session` console scripts, `python -m keyrag`,
  optional-dependency extras, and `KEYRAG_NO_NATIVE=1` pure-Python builds.
- CI on Python 3.11–3.14 and trusted-publishing release workflow with
  cibuildwheel native wheels.
