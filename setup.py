"""Best-effort native extension build.

Metadata lives in pyproject.toml. If nanobind and a C++ compiler are
available, build keyrag._native; otherwise install pure-Python (the
fallbacks in keyrag/*.py are the reference implementations).

Set KEYRAG_NO_NATIVE=1 to force a pure-Python build (used for the
portable ``py3-none-any`` wheel and for reproducible sdist-only releases).
"""

import os
import shutil
import sys
from pathlib import Path

from setuptools import Extension, setup

ext_modules = []

if os.environ.get("KEYRAG_NO_NATIVE", "").strip().lower() in {"1", "true", "yes"}:
    print("KEYRAG_NO_NATIVE set: building pure-Python package", file=sys.stderr)
else:
    try:
        import nanobind

        if shutil.which("g++") or shutil.which("c++") or sys.platform == "win32":
            include_dir = Path(nanobind.include_dir())
            package_dir = include_dir.parent
            ext_modules = [
                Extension(
                    "keyrag._native",
                    sources=[
                        "native/_native.cpp",
                        str(package_dir / "src" / "nb_combined.cpp"),
                    ],
                    include_dirs=[
                        str(include_dir),
                        str(package_dir / "ext" / "robin_map" / "include"),
                    ],
                    extra_compile_args=(
                        ["-O3", "-std=c++17"] if sys.platform != "win32" else []
                    ),
                )
            ]
    except Exception as exc:  # pragma: no cover - depends on build host
        print(f"native extension disabled: {exc}", file=sys.stderr)
        ext_modules = []

setup(ext_modules=ext_modules)
