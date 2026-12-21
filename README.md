# KeyRAG

Zero-neural hierarchical lexical retrieval for books, papers, and web pages —
designed as an in-process library for agent harnesses and local tools.

KeyRAG is a Python-first retrieval layer designed to run cool on a laptop CPU
and be embedded directly in a harness (no server, GUI, or background worker):

- **No local LLM or embedding-model inference** by default during ingestion or
  search. An optional local ONNX embedder can rescore results, but only as a
  gated fallback — never as global dense fusion.
- **SQLite (WAL) + FTS5** does all ranking in compiled code in one file.
- Search is a gated waterfall: exact keys → fielded BM25 → widened lexical
  search (OR / prefix / trigram / body FTS / corpus spell correction) → head
  rerank → Reciprocal Rank Fusion.
- A GPU-hosted or BYOK LLM receives small, cited evidence packets only at
  answer time. Search-only mode works with no LLM at all.

## Install

```bash
python -m pip install keyrag                 # core (no required dependencies)
python -m pip install "keyrag[pdf,fuzzy]"    # optional PDF/fuzzy extras
python -m pip install "keyrag[all]"          # every optional feature
```

The optional C++ kernels (`keyrag._native`) are compiled automatically when a
C++ compiler and `nanobind` are available; otherwise the pure-Python fallbacks
are used and installation still succeeds. Set `KEYRAG_NO_NATIVE=1` to force a
pure-Python install.

### Platform notes

**Linux** — Prebuilt manylinux and musllinux wheels (CPython 3.11–3.14,
x86_64) are published to PyPI, so `pip install keyrag` needs no compiler.

**macOS** — macOS installs from the sdist (no prebuilt wheel is published yet).
Intel and Apple Silicon are supported on Python 3.11–3.14:

```bash
python3 -m venv .venv && source .venv/bin/activate   # needed for Homebrew Python
xcode-select --install                               # optional; enables native kernels
python -m pip install keyrag
```

- With the Xcode Command Line Tools installed (`clang++` / `c++`), the optional
  C++ kernels compile automatically during `pip install`.
- Without them, `setup.py` detects that no compiler is available and installs
  the pure-Python fallbacks. To skip compilation explicitly (or if a native
  build fails on an unusual toolchain), run:

  ```bash
  KEYRAG_NO_NATIVE=1 python -m pip install keyrag
  ```

- For editable development installs, use the same venv and
  `python -m pip install -e ".[pdf,fuzzy,dev]"`, then `python -m pytest -q`.

**Windows** — Installs from the sdist; native compilation is untested there, so
the pure-Python fallback is used. Set `KEYRAG_NO_NATIVE=1` to skip the compiler
probe entirely.

### Development from a checkout (any OS)

```bash
git clone https://github.com/SULphurix242/KeyRag.git
cd KeyRag
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[pdf,fuzzy,dev]"
python -m pytest -q
```

## Quickstart

```bash
keyrag bench --db bench.db --docs 20 --nodes-per-doc 50
```

```python
from keyrag.db import KeyRAGDB
from keyrag.ingest import ingest_file
from keyrag.query import QueryEngine
from keyrag.llm_bridge import LLMConfig, answer_question

db = KeyRAGDB("data/keyrag.db")
ingest_file(db, "paper.pdf", doc_id="paper1", source_type="paper", title="My Paper")

engine = QueryEngine(db)
result = engine.search("CVE-2024-1234 scheduling", top_k=5)
for packet in result.packets:
    print(packet.node_id, packet.title_path, packet.page_start)

# BYOK / local OpenAI-compatible endpoint; key read from KEYRAG_LLM_API_KEY.
answer = answer_question(
    engine,
    "What does the paper say about CVE-2024-1234?",
    llm_config=LLMConfig(base_url="https://api.example.com/v1", model="your-model"),
)
print(answer.answer)
print("citations:", answer.valid_citations)
```

## Embedding in an agent harness

KeyRAG is intended to be imported into an agent harness or tool runtime and
called per turn, not run as a GUI or always-on service. The harness owns one
SQLite file and injects the returned context into its own prompt:

```python
from keyrag import KeyRAG

with KeyRAG("docs.db") as rag:
    rag.add_file("papers/paper.pdf", title="My Paper")  # or add_text / add_html
    payload = rag.retrieve(
        "how does the scheduler handle bursts?",
        top_k=5,
        token_budget=2500,
    )

# payload.context: prompt-injection-safe <source_data> blocks within budget
# payload.citations: node_ids to require/validate in the harness's own LLM step
# payload.to_dict(): JSON-serializable for tool results and event logs

prompt = f"{payload.context}\n\nQuestion: how does the scheduler handle bursts?"
```

- `retrieve()` is synchronous, deterministic, CPU-only, and never calls an LLM.
- `answer(question, llm=None)` gives search-only mode; pass `LLMConfig(...)` to
  use the built-in OpenAI-compatible bridge with citation validation.
- `payload.confidence_label` (`high`/`medium`/`low`/`none`) and
  `payload.tier_reached` let the harness gate or escalate without another model.
- Each `KeyRAG` instance owns one SQLite connection; use one per worker
  thread/process (SQLite WAL supports concurrent readers across processes).
- `rag.sync_dir("docs/")` or `keyrag sync --db docs.db docs/` incrementally
  syncs a directory by source hash/mtime, skipping unchanged files and
  deleting documents whose files disappeared. `add_file(..., ocr_provider="auto")`
  OCRs PDF pages that have no usable text layer when an OCR backend is present.
- `KeyRAG(path, read_only=True)` serves queries without write access;
  `AsyncKeyRAG` and the `a*` methods (`aretrieve`, `aanswer`, `aadd_file`, …)
  wrap the synchronous API with `asyncio.to_thread`. File-backed instances
  keep one SQLite connection per thread; `":memory:"` instances stay bound to
  their creating thread.

### MCP server

`keyrag mcp --db docs.db` serves retrieval to any MCP client over stdio
(no MCP SDK dependency). It is read-only by default: only `retrieve` and
`stats` are exposed. Pass `--allow-ingest` to add `ingest_text`, `ingest_file`,
`sync_dir`, and `remove`, optionally with `--root docs/` to confine file
paths. Tool payloads carry `"schema_version": "keyrag.mcp/1"`.

Example client configuration:

```json
{
  "mcpServers": {
    "keyrag": {
      "command": "keyrag",
      "args": ["mcp", "--db", "/path/to/docs.db"]
    }
  }
}
```

## Architecture (v1.1)

```text
Ingest (per document, atomic replace):
  PDF text layer (+ opt-in OCR for textless pages) / HTML / Markdown / TXT
  -> robust decode (UTF-8/16, declared charset, cp1252 fallback), NFKC,
     dehyphenation, running-header/boilerplate stripping
  -> heading tree -> bounded leaf chunks that keep code/tables/sidebars intact
  -> extractive summaries + DF-distinctive keys + exact keys/aliases
  -> SQLite: documents / nodes / node_keys / key_trigrams
             meta_fts (keys+title+summary) / body_fts (full_text)
             field_fts (title_path+keys+summary+body) / meta_vocab (vocabulary)
             source mtime/size/hash + extraction flags on documents/nodes

Query (cheap -> expensive, early exits):
  Tier 1 exact node_keys -> Tier 2 fielded BM25 + coverage gate
  -> Tier 3 widening (OR, prefix, trigram, body BM25, corpus spell correction,
     optional RapidFuzz) -> head rerank -> RRF
  -> optional gated semantic rescore (low confidence, low coverage, or
     ambiguous exact matches only)
  -> hash dedup -> parent cap -> token-capped packets
  -> LLM (BYOK) with citation validation, or empty-hit short-circuit
```

Storage invariants:

- Searchable rows are bounded leaf chunks; structural parents hold
  titles/summaries/pointers without duplicating prose.
- All three FTS5 tables are external-content and trigger-synced for searchable
  rows only; `meta_vocab` is an `fts5vocab` view over `meta_fts` used for
  corpus-derived spell correction.
- Re-ingesting a document replaces its nodes in one transaction.
- `PRAGMA user_version` tracks schema migrations from day one (currently
  schema v4: v2 databases migrate in place, rebuild `field_fts`, and gain
  source-metadata/extraction-flag columns).

## Benchmark (public corpus)

`keyrag compare` evaluates KeyRAG against raw and tuned SQLite FTS5, a
single-shot grep baseline, and optional local dense/hybrid baselines on a
pinned public corpus with a committed manifest
(`benchmarks/corpus_manifest.json`) and 130 handwritten queries
(`benchmarks/queries.json`).

The corpus is 10 open documents (Python docs for `sqlite3`, `argparse`,
`unittest`, `logging`; RFCs 9110/8446/8259; two arXiv papers; Sherlock
Holmes), ingested from pinned URLs: **2,969 nodes / 2,518 searchable**.
Downloads and the SQLite DB are cached under gitignored `benchmarks/corpus/`;
the build script verifies every file against the committed SHA-256 and the
resulting DB hash is recorded (`5222a1f1…0f5` for the current corpus,
schema v4).
`logging` and `sherlock` are held out (24 queries); the other 8 documents form
the dev split (106 queries). Splits are document-level: no document appears in
both.

```bash
# Optional: compare auto-builds benchmarks/corpus/keyrag.db if missing.
python scripts/build_bench_corpus.py
keyrag compare --corpus benchmarks/corpus --queries benchmarks/queries.json \
    --out report.json
# Dense/hybrid baselines and the gated semantic KeyRAG variant
# (downloads a ~34 MB quantized ONNX model once):
keyrag compare --corpus benchmarks/corpus --queries benchmarks/queries.json \
    --model-dir ~/.cache/keyrag/bge --dense-backend bge --download-model bge
```

Results after M3 (2026-12-21, `top_k=5`, 130 queries, reference VM/Python 3.14
host, 95% bootstrap CIs with 1,000 resamples and seed 0; BGE =
`bge-small-en-v1.5` int8 ONNX, E5 = `e5-small-v2` int8 ONNX):

| Strategy | recall@5 [95% CI] | MRR [95% CI] | p50 / p95 |
|---|---:|---:|---:|
| **KeyRAG + gated BGE semantic** | **0.9231** [0.8692, 0.9692] | **0.8022** [0.7417, 0.8596] | 8.5 / 17.6 ms |
| **KeyRAG + gated E5 semantic** | 0.9154 [0.8615, 0.9615] | 0.7915 [0.7310, 0.8509] | 8.6 / 17.6 ms |
| **KeyRAG lexical (no model)** | 0.8615 [0.8000, 0.9231] | 0.7415 [0.6765, 0.8099] | 6.0 / 13.1 ms |
| Raw SQLite FTS5 BM25 | 0.8154 [0.7462, 0.8769] | 0.6959 [0.6236, 0.7663] | 1.4 / 2.7 ms |
| Tuned FTS5 (title 3×, prefix, trigram) | 0.8154 [0.7462, 0.8846] | 0.7135 [0.6449, 0.7788] | 4.8 / 10.3 ms |
| Grep (single-shot) | 0.8077 [0.7385, 0.8769] | 0.6408 [0.5651, 0.7124] | 4.4 / 9.0 ms |
| BGE-small dense | 0.9000 [0.8462, 0.9462] | 0.7626 [0.7013, 0.8229] | 10.2 / 17.4 ms |
| BGE-small hybrid RRF | 0.8692 [0.8077, 0.9308] | 0.7622 [0.6954, 0.8246] | 14.2 / 30.2 ms |
| E5-small dense | 0.8846 [0.8308, 0.9385] | 0.7600 [0.6985, 0.8240] | 9.8 / 13.7 ms |
| E5-small hybrid RRF | 0.8615 [0.8000, 0.9231] | 0.7851 [0.7179, 0.8477] | 20.4 / 35.7 ms |

Dev vs. held-out documents (recall@5 / MRR):

| Strategy | dev (n=106) | holdout (n=24) |
|---|---:|---:|
| KeyRAG + gated BGE | 0.9151 / 0.8030 | 0.9583 / 0.7986 |
| KeyRAG + gated E5 | 0.9151 / 0.7962 | 0.9167 / 0.7708 |
| KeyRAG lexical | 0.8396 / 0.7310 | 0.9583 / 0.7882 |
| Raw FTS5 | 0.8302 / 0.6947 | 0.7500 / 0.7014 |
| Tuned FTS5 | 0.8208 / 0.7138 | 0.7917 / 0.7118 |
| Grep | 0.8208 / 0.6278 | 0.7500 / 0.6979 |
| BGE dense | 0.9057 / 0.7616 | 0.8750 / 0.7667 |
| BGE hybrid | 0.8774 / 0.7583 | 0.8333 / 0.7792 |
| E5 dense | 0.9151 / 0.7670 | 0.7500 / 0.7292 |
| E5 hybrid | 0.8774 / 0.7959 | 0.7917 / 0.7375 |

**What this says:** after the M3 ingestion rebuild, lexical KeyRAG still
beats raw/tuned FTS5 and grep overall and keeps perfect typo recall (1.00 vs.
0.43–0.57 for FTS5/grep), at 13.1 ms p95. With the gated BGE semantic fallback
it is again the strongest strategy overall (0.9231 recall@5 / 0.8022 MRR,
including 0.9213 natural recall); gated E5 is close (0.9154 / 0.7915) at
similar latency. Compared with the M2 ingest, lexical recall@5 moves
0.8769→0.8615 (two natural queries leave the top five) while MRR improves;
CIs overlap, and gated semantic MRR improves on both backends. The fallback
triggers only on low lexical confidence, coverage < 0.5, or ≥10 ambiguous
exact matches, so confident queries still pay no embedding cost. The holdout
split still flatters KeyRAG because many held-out targets are whole Sherlock
stories (dozens of chunks each), so treat dev as the informative split.
Phrase queries are only n=2 — do not read much into that class. Dense index
construction (~85 s here) is excluded from latency; lexical p95 stays under
the 20 ms target.

Optional gated semantic fallback usage:

```python
from keyrag.db import KeyRAGDB
from keyrag.onnx_embedder import OnnxTextEmbedder
from keyrag.query import QueryConfig, QueryEngine
from keyrag.static_vectors import StaticVectorIndex

db = KeyRAGDB("benchmarks/corpus/keyrag.db")
embedder = OnnxTextEmbedder("/path/to/bge-model", backend="bge")
index = StaticVectorIndex.load_or_build(db, embedder, "benchmarks/corpus/keyrag.db")
engine = QueryEngine(db, QueryConfig(semantic_index=index))
result = engine.search("how do HTTP caches store responses?", top_k=5)
```

Requires `numpy` + `onnxruntime` (included in `keyrag[all]`) and a model
directory, e.g. from `keyrag.onnx_embedder.download_onnx_model("bge", path)`.
`QueryConfig.semantic_weight` (default 2.5) controls the RRF weight when the
gate fires; `semantic_gate_coverage` (default 0.5) and
`semantic_gate_exact_ambiguous` (default 10) tune the gate. Passing
`token_counter=embedder.count_tokens` enables exact WordPiece token budgeting.
The benchmark's `keyrag_semantic` row uses this same gated path.

### Benchmark caveats

- **Section-level targets are generous.** A query is a hit anywhere in the
  matching section: the median target set is 3 nodes, but the largest is 70
  (a Sherlock story). The holdout split is only 2 documents / 24 queries.
- **Queries are handwritten but authored by this project.** They were written
  from document headings/prose independently of KeyRAG's key extraction, not
  by an external annotator.
- **Baselines are strong but not exhaustively tuned.** Dense models use the
  correct query/passage prefixes with int8 ONNX, but there is no reranker and
  the hybrid uses one fixed RRF weighting. Dense index build (~85 s here)
  is pure-Python WordPiece tokenization over 2,518 chunks; query latency
  includes encoding but not the build.
- **Answer metrics are a pipeline smoke test.** A deterministic extractive
  answerer produces valid-citation rate 1.0, unsupported-claim rate 0.0, and
  1,406 context tokens (p95 1,876, exact WordPiece counts) / 64 answer tokens
  per query on average. That checks citation plumbing, not the faithfulness of
  a real LLM.
- **Scope.** English technical docs and prose only in the public benchmark;
  ingestion now handles UTF-16/cp1252 and non-English text and can OCR
  textless PDF pages when a provider is configured, but OCR quality and
  multi-domain corpora are not benchmarked yet.

### Earlier local pilot (superseded)

An earlier comparison used 3 local, non-distributed copyrighted PDFs with 42
queries mostly derived from the index being tested and naive baselines
(KeyRAG 0.9524 recall@5 vs raw FTS5 0.5952, Arctic dense 0.5000, hybrid
0.6667). It is superseded by the public benchmark above and kept only in
`CHANGELOG.md`/git history: the corpus cannot be redistributed, and its setup
structurally favored KeyRAG.

To run the same comparison on your own corpus:

```bash
keyrag golden --build --db my.db --queries my_queries.json
keyrag compare --db my.db --queries my_queries.json --out report.json
```

## Benchmark

```bash
keyrag bench --db bench.db --docs 100 --nodes-per-doc 100 --per-class 25
keyrag bench --db bench.db --docs 1000 --nodes-per-doc 100 --cold --out bench-100k.json
```

Equivalent module form: `python -m keyrag.bench ...`.

Reports recall@5/MRR by query class (`exact_id`, `heading`, `body_phrase`,
`typo`, `rephrase`), p50/p95 wall and CPU time, index size, and node counts.
Cold mode uses a fresh DB connection per query (OS page cache may still be
warm; treat it as "cold connection", not a guaranteed cold filesystem cache).

SLO targets on an i5-10300H-class machine: exact lookup <5 ms; full waterfall
p95 <20 ms at 100k warm searchable nodes. Current synthetic run (schema v4,
100,000 searchable nodes, 104 queries): overall p50 2.71 ms / p95 9.08 ms;
exact_id p95 3.0 ms, heading p95 9.2 ms, body_phrase p95 0.3 ms; the 4-query
rephrase class is slower (p95 65 ms) and too small to treat as a stable
latency estimate.

Reference environment for all numbers in this README: VMware VM
(AMD Ryzen 5 5600X presented as 4 vCPUs / 2 sockets × 2 cores, 7.7 GiB RAM,
Kali GNU/Linux Rolling, Python 3.14). The i5-10300H (4C/8T) is the design
target, not the measurement host — re-run the bench/session commands above
on target hardware for sign-off figures (expect somewhat slower single-core
latency and roughly half the %-of-system CPU on 8 threads).

Reading-session CPU (retrieval only; LLM generation is GPU/BYOK):

```bash
keyrag session --db data/keyrag.db --queries golden/queries.json \
    --think-seconds 2 --rounds 1
```

On the 3-material corpus (42 queries, 2 s think time): 0.11 s total CPU over
an 84 s session (~0.03% of system capacity on a 4-logical-CPU host; idle
probe 0.0002%). Per-query CPU mean 2.6 ms, max 9 ms.

Ingestion (same host): the 447-page maths textbook takes ~1.1 s for core
extraction+indexing (0.62 s PyMuPDF/TOC slicing + 0.35 s chunking/keys/DB
insert, median of 3 fresh-DB runs), ~2.3 s total with default formula-crop
detection enabled (0.87 s detection + 0.30 s registration of 2,347 crops).

## Native port rule

Keep Python + SQLite while SLOs hold. Port only a measured pure-Python
hotspot (ingest key extraction / token-heavy loops / custom scoring) to a
C++ nanobind extension when it reproducibly breaches the gates above and is
expected to deliver >=2x on that stage with golden-set recall parity.
SQLite/FTS5, PyMuPDF, and any future ONNX/OCR engines stay native/library
components — they are not rewrite targets.

## Status / limitations

- PDF ingestion uses the embedded text layer first. Formula-like blocks
  (math/symbol fonts, high symbol density, broken glyphs) are detected per
  page and registered as pending crops in the `formulae` table (DB v2) —
  detection only, no OCR cost at ingest. A provider (RapidLaTeXOCR /
  UniMERNet-T ONNX capped at 4 threads, or an online math-OCR API) can later
  recognize just those crops via `keyrag.formulae.process_pending_formulae`;
  results are cached by region hash, indexed in `formula_fts` (LaTeX +
  normalized plain text), and surfaced as a `formula` ranking source.
  No formula provider is bundled: `UnavailableFormulaProvider` is the default.
  For whole pages, the embedded text layer is used first; pages without usable
  text are flagged (`no_text_layer`, `extraction_degraded`) in schema v4 and
  can be OCRed opt-in via `ingest_file(..., ocr_provider="auto"|"tesseract"|"rapidocr")`
  or a custom provider. OCR output is flagged `ocr`/`ocr_failed` so callers can
  decide how much to trust it.
- Heading detection for PDFs is heuristic (font size/bold/numbering).
- M2 semantic support is **off by default and gated**: pass
  `QueryConfig(semantic_index=...)` to enable the local ONNX fallback for low
  confidence, low coverage, or ambiguous exact matches. It is never global
  dense fusion, and the default lexical path needs no model file. The older
  potion-retrieval-32M static vectors (`--static-model-dir`) and Arctic Embed
  XS (`--arctic-model-dir`) sources remain optional and off by default.

## Offline formula OCR (optional)

Pending formula crops can be recognized fully offline with RapidLaTeXOCR
running as a sidecar in an isolated Python 3.12 venv (the package requires
<3.13; KeyRAG core runs on 3.11+):

```bash
uv venv --python 3.12 ~/.local/share/keyrag/rapidlatex-venv
uv pip install --python ~/.local/share/keyrag/rapidlatex-venv/bin/python \
    rapid-latex-ocr requests pillow "tokenizers==0.21.4"
# Models (~171 MB ONNX) download once on first use, then fully offline.
```

```python
from keyrag.db import KeyRAGDB
from keyrag.formulae import RapidLaTeXSidecarProvider, process_pending_formulae

db = KeyRAGDB("data/keyrag.db")
with RapidLaTeXSidecarProvider(
    "~/.local/share/keyrag/rapidlatex-venv/bin/python",
    cpuset="0-1",            # CPU cap: 2 logical CPUs
) as provider:
    stats = process_pending_formulae(
        db, provider, doc_id="maths_textbook", page_no=14, limit=20
    )
print(stats)  # {considered, recognized, cached, failed}
```

CPU discipline: one persistent sidecar process (model init once), `taskset`
pinning to the configured CPUs (default 2 logical CPUs ≈ ≤25% peak on a
4-core/8-thread i5-10300H; use `"0-3"` for ≤50% peak at ~2× speed),
`nice -n 10`, sequential strips, invoked only for viewed/queried pages —
never as a whole-book batch. Strip splitting (blank-row projection) and
item-number trimming happen inside the sidecar runner
(`keyrag/_rapidlatex_runner.py`); confidence is mapped from the engine
score as `exp(-score)` — treat low-confidence results as search tokens,
not trusted evidence, and fall back to agent/manual transcription for
those crops.

## Native kernels (C++, optional)

`keyrag/_native` (nanobind, source in `native/_native.cpp`) accelerates the
measured pure-Python hotspots. Every native path has a pure-Python fallback
with identical behavior; the module is simply absent if not built.

Build either way (needs a C++ compiler):

```bash
python3 -m pip install nanobind
bash native/build.sh          # direct g++ build into keyrag/
# or: python3 -m pip install .   (setup.py builds the extension when
#                                 nanobind + a compiler are available)
# pure-Python only: KEYRAG_NO_NATIVE=1 python3 -m pip install .
```

Converted kernels (measured on this corpus, 1,007 real chunks):

| Kernel | Python | Native | Speedup |
|---|---|---|---|
| `term_counts` (distinctive-key DF counting) | 33.4 ms | 19.4 ms | ~1.7× |
| WordPiece `tokenize_batch` (static encode) | 46.3 ms | 25.0 ms | ~1.9× |
| `count_phrase` (phrase source) | 4.6 ms | 1.6 ms | ~2.9× |

Identifier extraction deliberately stays Python: a C++ `std::regex`
implementation measured 2.6× *slower* than Python's C `re` engine
(280 ms vs 107 ms over the corpus) and was removed. SQLite FTS5/BM25,
PyMuPDF, and ONNX inference were already native and are not rewritten.

## Layout

```text
keyrag/
  api.py         high-level `KeyRAG` facade for agent-harness integration
  db.py          storage, migrations, FTS sync, atomic replace
  ingest.py      hygiene, structure/chunking, DF keys, aliases, PDF/HTML/MD/TXT
  formulae.py    formula-block detection, crop rendering, hash cache, OCR providers
  query.py       exact-ID extraction, waterfall, RRF, context assembly
  llm_bridge.py  evidence packets, BYOK chat client, citation validation
  bench.py       synthetic corpus + recall/latency harness
  compare.py       FTS5/grep/dense/hybrid baseline comparison + CIs
  bench_corpus.py  pinned public benchmark corpus builder
  sync.py          incremental directory sync CLI (`keyrag sync`)
  mcp.py           dependency-free MCP stdio server (`keyrag mcp`)
  onnx_embedder.py optional BGE/E5 ONNX dense baselines
tests/
```
