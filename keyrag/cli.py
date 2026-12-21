"""Unified command-line entry point for KeyRAG.

Examples::

    keyrag bench --db bench.db --docs 20
    keyrag golden --db data/keyrag.db --queries golden/queries.json
    keyrag session --db data/keyrag.db --queries golden/queries.json

The individual ``keyrag-bench``, ``keyrag-golden`` and ``keyrag-session``
scripts (and ``python -m keyrag.<module>``) remain available.
"""

from __future__ import annotations

import argparse
import sys

from . import __version__

_COMMANDS = {
    "bench": ("keyrag.bench", "Run the synthetic recall/latency benchmark"),
    "golden": ("keyrag.golden", "Evaluate the golden query set"),
    "session": ("keyrag.session", "Measure retrieval CPU for a reading session"),
    "compare": ("keyrag.compare", "Compare against FTS5, grep, and dense/hybrid baselines"),
    "sync": ("keyrag.sync", "Synchronize a directory into the database"),
    "mcp": ("keyrag.mcp", "Serve retrieval over MCP (stdio JSON-RPC)"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="keyrag",
        description="Zero-neural hierarchical lexical retrieval for documents.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    for name, (_, help_text) in _COMMANDS.items():
        subparsers.add_parser(name, help=help_text, add_help=False)

    args, rest = parser.parse_known_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command not in _COMMANDS:
        parser.error(f"unknown command: {args.command}")

    module_name = _COMMANDS[args.command][0]
    module = __import__(module_name, fromlist=["main"])
    return int(module.main(rest))


if __name__ == "__main__":
    sys.exit(main())
