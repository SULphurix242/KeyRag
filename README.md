# KeyRAG

Zero-neural hierarchical lexical retrieval for books, papers, and web pages —
designed as an in-process library for agent harnesses and local tools.

KeyRAG is a Python-first retrieval layer designed to run cool on a laptop CPU
and be embedded directly in a harness (no server, GUI, or background worker):

- **No local LLM or embedding-model inference** during ingestion or search.
- **SQLite (WAL) + FTS5** does all ranking in compiled code in one file.
- Search is a gated waterfall: exact keys → metadata BM25 → widened lexical
  search (OR / prefix / trigram / body FTS) → Reciprocal Rank Fusion.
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

## Architecture (v1.1)

```text
Ingest (per document, atomic replace):
  PDF text layer / HTML / Markdown / TXT
  -> hygiene (NFKC, dehyphenation, running-header stripping)
  -> heading tree -> bounded leaf chunks (300-1200 chars)
  -> extractive summaries + DF-distinctive keys + exact keys/aliases
  -> SQLite: documents / nodes / node_keys / key_trigrams
             meta_fts (keys+title+summary) / body_fts (full_text)

Query (cheap -> expensive, early exits):
  Tier 1 exact node_keys -> Tier 2 meta BM25 + coverage gate
  -> Tier 3 widening (OR, prefix, trigram, body BM25, optional RapidFuzz)
  -> RRF -> hash dedup -> parent cap -> token-capped packets
  -> LLM (BYOK) with citation validation, or empty-hit short-circuit
```

Storage invariants:

- Searchable rows are bounded leaf chunks; structural parents hold
  titles/summaries/pointers without duplicating prose.
- Both FTS5 tables are external-content and trigger-synced for searchable
  rows only.
- Re-ingesting a document replaces its nodes in one transaction.
- `PRAGMA user_version` tracks schema migrations from day one.

## Comparison against baselines (pilot)

> **Status: local pilot, indicative only.** These numbers are a sanity check
> on a small, non-distributed corpus with naive baselines — not a published
> benchmark claim. See "Data and methodology caveats" below before citing them.

`keyrag compare` evaluates KeyRAG, raw SQLite FTS5 BM25 over the same leaf
chunks, and optional dense/hybrid baselines on a golden query set:

```bash
keyrag compare --db data/keyrag.db --queries golden/queries.json
# Optional dense + hybrid baselines (downloads model once):
keyrag compare --db data/keyrag.db --queries golden/queries.json \
    --model-dir ~/.cache/keyrag/arctic --dense-backend arctic
```

Pilot results (2026-12-19, 42 queries, 1,007 searchable nodes, `top_k=5`,
reference VM/Python 3.14 host, rapidfuzz installed):

| Strategy | recall@5 | MRR | p50 | p95 | Footprint / notes |
|---|---:|---:|---:|---:|---|
| **KeyRAG waterfall** | **0.9524** | **0.8393** | 0.98 ms | 7.12 ms | single SQLite DB; no model files |
| Raw SQLite FTS5 BM25 | 0.5952 | 0.5464 | 0.10 ms | 1.00 ms | naive OR query; no title weights/prefix/trigram/fuzzy |
| Arctic Embed XS int8 (dense) | 0.5000 | 0.4286 | 0.67 ms | 1.22 ms | 23 MB model + 1.48 MB vectors (17.6 s build); chunk-level, no rerank |
| Hybrid RRF (FTS5 + dense) | 0.6667 | 0.5083 | 1.00 ms | 3.16 ms | dense timings include query encoding; excludes model download/build |

Per class, KeyRAG's advantage is in exact IDs (1.0 vs 0.22 dense), typos
(1.0 vs 0.13), and body phrases (1.0 vs 0.43); all strategies sit at
0.67–0.78 recall@5 on the 9 handwritten paraphrases, which remains the known
ceiling. Full per-class output: `keyrag compare --out report.json`. Use
`--download-model potion|arctic --model-dir DIR` to fetch a supported local
embedder.

### Data and methodology caveats

- **Corpus is tiny and not distributed.** The pilot uses 3 local copyrighted
  PDFs (Bash scripting, engineering mathematics, quantum parallelism):
  1,143 nodes total / 1,007 searchable, 29,669 extracted keys, 2,366 formula
  crops, ~10.7 MB SQLite DB. The PDFs and `data/keyrag.db` are gitignored, so
  the committed `golden/queries.json` (which references that DB) cannot be
  reproduced from a clean checkout or from PyPI.
- **Queries are derived from the same index being tested.** `heading` targets
  are exact `title_path` matches, `exact_id` targets are rare keys extracted
  from the section, `body_phrase` targets are pulled from the node's own text,
  and `typo` targets are single-character deletions in that node. Only the 9
  `rephrase` queries are handwritten. This structurally favors KeyRAG's exact
  key/title/trigram tiers. Some `exact_id` queries are weak identifiers (short
  symbols like `AB`, `a2`, or a multi-line code snippet).
- **Baselines are deliberately naive, not best-in-class.** Raw FTS5 uses
  default `unicode61` tokenization with an OR of lowercased tokens (no title
  weighting, prefix, trigram, or fuzzy matching). The dense baseline uses
  chunk-level Arctic Embed XS int8 without query/passage prefixes, title/parent
  context, or reranking. A tuned FTS5 or a modern small embedding
  (`bge-small-en-v1.5`, `e5-small-v2`) hybrid would score higher.
- **Small sample, clean English technical documents only.** With 42 queries,
  one query moves recall@5 by ~2.4 points; no confidence intervals are
  reported. Web noise, OCR garbage, non-English text, and multi-domain
  personal corpora are not covered.
- **Latency scope.** Dense timings include per-query encoding after warmup but
  exclude model download and index construction; KeyRAG timings exclude index
  construction as well. Runs vary slightly across environments (e.g. optional
  `rapidfuzz` changes ranking).

**What a credible external benchmark needs:** a frozen, redistributable corpus
with a build script and DB hash; queries authored independently of key
extraction (held-out split); tuned FTS5 and dense/hybrid baselines with proper
model prefixes; answer/citation-level metrics; and a comparison against
agentic grep / long-context baselines.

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
p95 <20 ms at 100k warm searchable nodes.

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
  No provider is bundled: `UnavailableFormulaProvider` is the default.
  Pages without a usable text layer are flagged via `extraction_quality`;
  full-page OCR remains a future provider behind the seam in `keyrag/ingest.py`.
- Heading detection for PDFs is heuristic (font size/bold/numbering).
- Paraphrase recall is baseline-only in v1.1 by design. Two dense trials
  are implemented behind golden-CLI flags but stay **off by default** after
  measuring neutral-to-negative fusion effects on the real golden set:
  potion-retrieval-32M static vectors (`--static-model-dir`, pure-NumPy
  WordPiece + mean pooling verified against the reference ONNX graph;
  rephrase 0.78→0.67 at weight 1.0, parity at 0.3–0.6) and Arctic Embed XS
  int8 ONNX (`--arctic-model-dir`, own WordPiece implementation;
  rephrase unchanged 7/9 at weight 0.5 with typo/body preserved). Neither
  rescues the two remaining rephrase misses under scoped RRF fusion;
  global-blend experiments showed the same ceiling once lexical
  multi-source stacking is accounted for.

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
  compare.py     raw FTS5 / dense / hybrid baseline comparison
tests/
```
