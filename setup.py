"""Best-effort native extension build.

Metadata lives in pyproject.toml. If nanobind and a C++ compiler are
available, build keyrag._native; otherwise install pure-Python (the
fallbacks in keyrag/*.py are the reference implementations).
"""

import shutil
import sys
from pathlib import Path

from setuptools import Extension, setup

ext_modules = []
try:
    import nanobind

    if shutil.which("g++") or shutil.which("c++"):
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
except Exception:
    ext_modules = []

setup(ext_modules=ext_modules)
