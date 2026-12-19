# Changelog

## Unreleased

- Add `KeyRAG` high-level in-process facade (`from keyrag import KeyRAG`) for
  agent-harness integration: `add_text`/`add_html`/`add_file`, `retrieve()`
  returning prompt-ready context + citations + JSON-serializable payload, and
  optional `answer()` with the existing LLM bridge.
- Add `keyrag compare` / `keyrag-compare`: baseline comparison of KeyRAG vs raw
  SQLite FTS5 BM25, optional local dense embeddings (potion static or Arctic
  Embed XS), and a hybrid RRF baseline on the golden query set.
- Document harness usage and real-corpus baseline results: KeyRAG 0.9524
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
