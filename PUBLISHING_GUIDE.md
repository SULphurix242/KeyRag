# Publishing Guide for KeyRAG

## Status

The package builds as a standard PEP 517 project:

- `python -m build` produces an sdist and a wheel.
- `twine check` passes on both artifacts.
- `pip install keyrag` works from PyPI/TestPyPI, a wheel, or the sdist.
- The sdist compiles the optional C++ kernels when a compiler is present and
  falls back to pure Python otherwise.
- A portable `py3-none-any` wheel can be produced with `KEYRAG_NO_NATIVE=1`.

Version is single-sourced from `keyrag/__init__.py` (`__version__`); do not
edit a version in `pyproject.toml`.

---

## 1. Build and verify locally

```bash
# From the repository root, with a clean checkout
python -m pip install --upgrade build twine

# Recommended release artifacts: sdist + pure-Python wheel
KEYRAG_NO_NATIVE=1 python -m build --outdir /tmp/opencode/keyrag-dist
twine check /tmp/opencode/keyrag-dist/*
```

To test the native build locally (produces a `linux_x86_64` wheel, which is
for local testing only — **PyPI rejects `linux_x86_64` tags**):

```bash
python -m build --outdir /tmp/opencode/keyrag-dist-native
```

Install and smoke-test in a fresh environment:

```bash
python -m venv /tmp/opencode/keyrag-venv
/tmp/opencode/keyrag-venv/bin/pip install /tmp/opencode/keyrag-dist/*.whl
/tmp/opencode/keyrag-venv/bin/python -c "
from keyrag.db import KeyRAGDB
from keyrag.ingest import ingest_text
from keyrag.query import QueryEngine

db = KeyRAGDB(':memory:')
ingest_text(db, doc_id='demo', title='Demo', text='# Scheduling\n\nMLFQ scheduler handles bursts with quantum timers.')
r = QueryEngine(db).search('MLFQ scheduler quantum timers', top_k=3)
print('Smoke hits:', [(h.node_id, h.title_path) for h in r.hits])
db.close()
"
/tmp/opencode/keyrag-venv/bin/keyrag --version
```

Expected smoke output: `Smoke hits: [('demo:000001', 'Demo > Scheduling')]`.

---

## 2. Publish to TestPyPI (rehearsal)

```bash
twine upload --repository testpypi /tmp/opencode/keyrag-dist/*

python -m venv /tmp/opencode/testpypi-venv
/tmp/opencode/testpypi-venv/bin/pip install \
    --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ keyrag
/tmp/opencode/testpypi-venv/bin/keyrag --version
```

`--extra-index-url` is needed only because TestPyPI may not mirror optional
dependencies.

---

## 3. Publish to real PyPI

### 3.1 Automated release (recommended)

`.github/workflows/release.yml` builds the sdist, builds manylinux and
musllinux wheels with cibuildwheel, and publishes via **PyPI Trusted
Publishing** when a `v*` tag is pushed. macOS and Windows users install from
the sdist (native kernels compile locally when a compiler is present, else the
pure-Python fallback is used):

```bash
git tag v0.2.0
git push --follow-tags
```

One-time setup on PyPI:

1. PyPI → Account → Publishing → Add a new pending publisher.
2. Owner `SULphurix242`, repository `KeyRag`, workflow `release.yml`,
   environment `pypi`.
3. Create a `pypi` environment in the GitHub repository settings.

No API token is stored on your machine.

### 3.2 Manual upload

Only upload artifacts whose platform tags PyPI accepts (sdist, `py3-none-any`,
or manylinux/macOS wheels):

```bash
twine upload /tmp/opencode/keyrag-dist/*
```

**Name confirmed free**: `keyrag` returned 404 on the PyPI registry check
(audit date: 2026-12-17).

---

## 4. Post-publishing maintenance

### 4.1 CI

`.github/workflows/ci.yml` runs the test suite on Python 3.11–3.14 across
Linux, macOS, and Windows, gates the pinned benchmark against the committed
report (`keyrag compare --baseline ...`), and builds + smoke-tests the sdist
and pure wheel (`twine check` plus a fresh-venv install) on every push/PR.

### 4.2 Prebuilt native wheels

`[tool.cibuildwheel]` in `pyproject.toml` targets cp311–cp314 on Linux
(`manylinux` + `musllinux`, x86_64). To add macOS wheels, add `macos-13`
(Intel) and/or `macos-14` (Apple Silicon) to the release workflow's
`matrix.os`. Note that the macOS job was disabled for v0.1.0 because the
private repository's runner was cancelled while queued; re-enable it only once
a macOS runner is available. For Windows, verify native compilation and adjust
the `skip` list before enabling it.

macOS builds produced by cibuildwheel use standard `macosx_*` tags accepted by
PyPI. Locally built macOS wheels are also uploadable, but building both
architectures requires running on both runner types (or cross-compiling with
`ARCHFLAGS`).

### 4.3 Version bumping

1. Update `__version__` in `keyrag/__init__.py`.
2. Add a `CHANGELOG.md` entry.
3. Commit, tag `vX.Y.Z`, and push the tag.
4. The release workflow publishes automatically.

### 4.4 Pure-Python fallback

`setup.py` honors `KEYRAG_NO_NATIVE=1` to skip the C++ extension. Use it for
the portable wheel or when reproducing a pure-Python bug.

---

## 5. Known caveats (alpha-grade)

| Feature | Caveat |
|---|---|
| PDF heading detection | Heuristic when no embedded TOC exists; may miss or mis-detect sections |
| Formula OCR | Search-grade, not evidence-grade; confidence-gated by design (`min_confidence`) |
| Metrics measured on | VMware VM (AMD Ryzen 5 5600X, 4 vCPU, 7.7 GB RAM, Python 3.14) — i5-10300H is design target only |
| Rephrase ceiling | 0.78 real / 0.25 synthetic; dense-vector fusion stays off after measured trials |
| Windows native build | Untested; pure-Python fallback covers it, and cibuildwheel skips Windows |
| macOS wheels | No native macOS wheel; the pure-Python wheel (built by the release workflow) covers macOS/Windows, and sdist installs compile native kernels when Xcode Command Line Tools are present |
| C++ nanobind | Requires compiler; pure-Python fallback always available, install never fails |
| Local native wheel | `linux_x86_64` tag is rejected by PyPI; use cibuildwheel for native releases |
| Benchmark data | Public benchmark is reproducible from pinned URLs + SHA-256 hashes, but is a single VM run: 2-document holdout, section-level targets, and 130 queries give wide CIs. The earlier 3-PDF pilot is superseded |

---

## 6. Quick reference

```bash
# Build release artifacts
KEYRAG_NO_NATIVE=1 python -m build --outdir dist

# Verify metadata
twine check dist/*

# Install from sdist (compiles native automatically when possible)
pip install dist/keyrag-*.tar.gz

# Pure-Python install
KEYRAG_NO_NATIVE=1 pip install dist/keyrag-*.tar.gz

# macOS (from PyPI; uses Xcode Command Line Tools if installed)
xcode-select --install
python3 -m venv .venv && source .venv/bin/activate
python -m pip install keyrag
# force pure-Python on macOS
KEYRAG_NO_NATIVE=1 python -m pip install keyrag

# CLI
keyrag --version
keyrag bench --db bench.db --docs 20 --nodes-per-doc 50
keyrag golden --db data/keyrag.db --queries golden/queries.json
keyrag session --db data/keyrag.db --queries golden/queries.json --think-seconds 2
keyrag compare --db data/keyrag.db --queries golden/queries.json
keyrag sync --db data/keyrag.db docs/
keyrag mcp --db data/keyrag.db          # MCP stdio server (read-only)
python -m keyrag.bench --help   # module form still works

# From GitHub (pre-release)
pip install git+https://github.com/SULphurix242/KeyRag.git
```
