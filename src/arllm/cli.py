"""Command-line entry point: ``arllm <command>``."""

from __future__ import annotations

import argparse
import sys

from arllm.explore import cli as explore_cli
from arllm.normalize import ScriptMode, normalize


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="arllm")
    sub = parser.add_subparsers(dest="command", required=True)

    p_norm = sub.add_parser("normalize", help="Normalize Arabic text from stdin to stdout")
    p_norm.add_argument("--mode", choices=[m.value for m in ScriptMode], default="imlai")

    explore_cli.add_parser(sub)

    args = parser.parse_args(argv)

    if args.command == "normalize":
        mode = ScriptMode(args.mode)
        for line in sys.stdin:
            sys.stdout.write(normalize(line.rstrip("\n"), mode=mode) + "\n")
        return 0
    if args.command == "explore":
        return explore_cli.run(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
