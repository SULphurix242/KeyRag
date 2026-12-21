# KeyRAG 0.2 Plan — 6 weeks, 4 milestones

**Goal:** credible benchmark + semantic gap fix + robust ingestion + harness integration, then release 0.2.0.
**Non-goals:** no GUI/server, no new RAG platform layers, no global dense fusion.

## M1 — Evaluation foundation (Week 1)

- [x] `scripts/build_bench_corpus.py`: download pinned open corpus (Python docs, RFCs, 2–3 arXiv papers, 1 public-domain book), ingest with KeyRAG, record URLs + DB SHA256.
- [x] `benchmarks/queries.json`: ~120–150 handwritten queries authored independently of key extraction; targets by section; hold out 2 docs for generalization.
- [x] Upgrade `keyrag/compare.py`: bootstrap 95% CIs, per-class breakdown, answer/citation metrics (valid citation rate, unsupported claim rate, tokens/answer).
- [x] Tuned baselines: FTS5 with title weights/prefix/trigram; `bge-small`/`e5-small` ONNX dense + hybrid; agentic-grep baseline.
- [x] One-command report: `keyrag compare --corpus ... --queries ...`.

**Exit:** numbers reproducible on a clean checkout; 2-doc holdout reported; current pilot table demoted.

## M2 — Retrieval quality (Weeks 2–3)

- [x] Gated semantic fallback: new optional local embedder (ONNX, CPU, ~30–130 MB), triggered only when lexical coverage/confidence is low. Never global fusion.
- [x] Fielded BM25 weights (title/heading/keys/summary/body), code-aware tokenization (`snake_case`, paths, flags), corpus-derived spell correction.
- [x] Cheap top-k reranker (heading/exact-key match, term proximity, coverage).
- [x] Exact token counting; stricter budget enforcement in `assemble_context`.

**Exit:** paraphrase recall up on benchmark (target ≥0.85 on public set) with exact/typo/body recall not lower; lexical p95 still < 20 ms at 100k nodes.

**M2 result (2026-12-20):** lexical KeyRAG reaches 0.8769 recall@5 / 0.7321 MRR (natural 0.8539, identifier 0.9444, typo 1.0, p95 12.7 ms); gated BGE semantics raises overall to 0.9385 / 0.7846 (natural 0.9326, identifier 1.0, typo 1.0, p95 17.1 ms). The 100k synthetic run measures 9.1 ms overall p95 (heading 9.2 ms; 4-query rephrase class p95 63 ms). Honest caveat: tuned FTS5 still wins the heading class (1.0 vs. 0.9286) and phrase queries are only n=2.

## M3 — Ingestion for real documents (Weeks 3–4)

- [x] OCR provider behind existing protocol (optional extra, e.g. tesseract/rapidocr); extraction-quality flags in DB.
- [x] Preserve tables/sidebars/code blocks in chunking; HTML boilerplate removal; robust encoding/multilingual handling.
- [x] Incremental sync: `KeyRAG.sync_dir(path)` + `keyrag sync` using content hash/mtime; skip unchanged; delete removed.
- [x] Robustness tests: scanned PDF, malformed PDF, huge file guard, messy HTML, non-English docs.

**Exit:** 10+ public corpus docs ingest at >98% success; rerun benchmark on updated ingest.

**M3 result (2026-12-21):** all 10 pinned public documents rebuild successfully on schema v4 (2,969 nodes / 2,518 searchable; DB `5222a1f1…0f5`). Updated benchmark: lexical KeyRAG 0.8615 recall@5 / 0.7415 MRR; gated BGE 0.9231 / 0.8022; gated E5 0.9154 / 0.7915. The small lexical recall change from M2 (0.8769) is two natural queries moving outside the top five after HTML cleanup and protected-block chunk packing; CIs overlap, and gated semantic MRR improves on both backends.

## M4 — Harness integration + release (Weeks 5–6)

- [x] MCP server: `keyrag mcp --db docs.db` exposing `retrieve` (and optionally `ingest`) with versioned JSON schema; read-only default; works in a standard MCP client.
- [x] `KeyRAG` API stabilization: async wrapper (`asyncio.to_thread`), read-only mode, per-thread connection policy, context token count in payload.
- [x] CI: benchmark regression gates per class, fuzz/property tests for FTS query + ingest, packaging smoke tests (Linux/macOS/Windows, Python 3.11–3.14).
- [x] Prebuilt wheels (or pure wheel fallback); configure PyPI trusted publisher; bump to `0.2.0`; update README/CHANGELOG.

**Exit:** fresh `pip install keyrag` works on all 3 OSes; MCP demo works; 0.2.0 live; benchmark report + corpus checksums committed.

**M4 result (2026-12-21):** MCP server verified end-to-end over stdio (initialize/tools list/retrieve/stats; ingest tools only with `--allow-ingest`); `KeyRAG` gains read-only mode, per-thread connections, async wrappers/`AsyncKeyRAG`, and context token counts; CI now gates the pinned benchmark against the committed report and runs a multi-OS matrix plus packaging smoke tests. Version bumped to 0.2.0. Remaining manual step: push the `v0.2.0` tag to trigger the trusted-publishing release workflow.

## Order rationale

1. **M1 first** — without trustworthy evaluation, M2/M3/M4 can't be validated.
2. **M2 before M3** — retrieval changes need the benchmark; many docs amplify semantic gaps.
3. **M3 before M4** — harness users hit ingestion quality immediately; sync is required for real use.
4. **M4 last** — ship once the tool survives realistic corpora.

**Cut line if time slips:** defer agentic-grep baseline and OCR provider; keep M1, gated semantic fallback, sync, MCP server, and 0.2.0 release.
