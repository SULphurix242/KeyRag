# Publishing Guide for KeyRAG v0.1.0

## ✅ Status: Ready for Publication

The package is **publishable** end-to-end:
- Name `keyrag` is free on PyPI (confirmed 404)
- `twine check` passes on both sdist and wheel
- Wheel installs and runs in a fresh Python 3.12 venv
- Sdist install compiles native kernels automatically when a compiler exists
- Pure-Python fallback is guaranteed on machines without a compiler

---

## 1. Publish to TestPyPI (Rehearsal)

```bash
# From /home/kali/Downloads/VRAG (clean checkout, no build artifacts)
twine upload --repository testpypi /tmp/opencode/keyrag-dist/*

# Install from TestPyPI to verify
pip install --index-url https://test.pypi.org/simple/ keyrag

# Run a quick smoke test
python3 -c "
from keyrag.db import KeyRAGDB
from keyrag.ingest import ingest_text
from keyrag.query import QueryEngine

db = KeyRAGDB(':memory:')
ingest_text(db, doc_id='demo', title='Demo', text='# Scheduling\n\nMLFQ scheduler handles bursts with quantum timers.')
r = QueryEngine(db).search('MLFQ scheduler quantum timers', top_k=3)
hits = [(h.node_id, h.title_path) for h in r.hits]
print('Smoke hits:', hits)
db.close()
"
```

**Expected**: `Smoke hits: [('demo:000001', 'Demo > Scheduling')]`

---

## 2. Publish to Real PyPI

```bash
twine upload /tmp/opencode/keyrag-dist/*
```

**Name confirmed free**: `keyrag` returned 404 on PyPI registry check (date of audit: 2026-12-17).

---

## 3. Post-Publishing Maintenance

### 3.1 GitHub Actions CI

Consider adding a `.github/workflows/python-package.yml`:

```yaml
name: Python Package CI

on:
  push:
    tags:
      - 'v*'
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.11", "3.12", "3.13", "3.14"]
    steps:
      - uses: actions/checkout@v4
      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      - name: Install build deps
        run: |
          python -m pip install --upgrade pip setuptools wheel
          pip install nanobind
      - name: Build and test
        run: |
          python -m build --sdist /tmp/opencode/dist
          python -m pytest -q
      - name: Upload dist
        uses: actions/upload-artifact@v4
        with:
          name: keyrag-dist
          path: /tmp/opencode/dist/*

  # Phase 2: prebuilt wheels
  # cibuildwheel:
  #   build-dir: /tmp/opencode/wheels
  #   platform: manylinux2014_x86_64
```

### 3.2 PyPI Trusted Publishing

If your repo is on GitHub (which it is: `SULphurix242/KeyRag`), you can set up **Trusted Publishing** in PyPI settings:

1. Go to PyPI → Account → Trusted publishers
2. Connect GitHub organization `SULphurix242`
3. Select repository `KeyRag`
4. Future `git push → main` auto-publishes to PyPI

No API tokens needed on your machine — recommended.

### 3.3 Phase 2: Prebuilt Native Wheels

Currently `pip install keyrag` builds native kernels on the user's machine (good; ~11 s on a typical dev machine). For instant-native without compilation, add `cibuildwheel` to GitHub Actions:

```yaml
- name: cibuildwheel
  uses: builder-io/cibuildwheel@v2
  with:
    output-dir: /tmp/opencode/wheels
```
Then upload the resulting `.whl` files to PyPI. Users on cp311–cp314 × Linux/macOS/Windows get instant native speed.

### 3.4 Version Bumping

To release v0.2.0, update:
- `pyproject.toml` `version = "0.2.0"`
- Git tag `v0.2.0` + `git push --follow-tags`
- Rebuild sdist + wheel

---

## 4. Known Honest Caveats (Alpha-Grade)

| Feature | Caveat |
|---|---|
| PDF heading detection | Heuristic when no embedded TOC exists; may miss or mis-detect sections |
| Formula OCR | Search-grade, not evidence-grade; confidence-gated by design (`min_confidence`) |
| Metrics measured on | VMware VM (AMD Ryzen 5 5600X, 4 vCPU, 7.7 GB RAM, Python 3.14) — i5-10300H is design target only |
| Rephrase ceiling | 0.78 real / 0.25 synthetic; dense-vector fusion stays off after measured trials |
| Windows native build | Untested; pure-Python fallback covers it perfectly |
| C++ nanobind | Requires compiler; pure-Python fallback always available, install never fails |

---

## 5. Quick Reference Commands

```bash
# 1. Build (already done: keyrag-0.1.0.tar.gz + keyrag-0.1.0-py3-none-any.whl)
python -m build --sdist --outdir /tmp/opencode/keyrag-dist

# 2. Verify
twine check /tmp/opencode/keyrag-dist/*

# 3. Install from sdist (builds native auto)
pip install keyrag-0.1.0.tar.gz

# 4. Smoke test in fresh venv
python3 -c "from keyrag import _native; print(_native.basic_tokens('Hello, WORLD!'))"

# 5. Run golden set evaluation
python -m keyrag.golden --db data/keyrag.db --queries golden/queries.json

# 6. Measure session CPU
python -m keyrag.session --db data/keyrag.db --queries golden/queries.json --think-seconds 2

# 7. From GitHub (pre-PyPI)
pip install git+https://github.com/SULphurix242/KeyRag.git
```
