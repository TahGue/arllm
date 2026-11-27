"""Validate data/licenses.yaml. Run in CI; exits non-zero on any problem."""

from __future__ import annotations

import sys

from arllm.data import licenses


def main() -> int:
    try:
        sources = licenses.load()
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    unverified = [s.id for s in sources.values() if not s.verified]
    print(f"{len(sources)} sources, {len(sources) - len(unverified)} verified")
    if unverified:
        print("unverified (cannot be fetched yet): " + ", ".join(unverified))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
