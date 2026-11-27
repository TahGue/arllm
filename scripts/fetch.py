"""Download one file for a registered, verified source into data/raw/<id>/.

Usage:
    uv run python scripts/fetch.py <source_id> <direct-file-url>

Refuses sources that are missing from data/licenses.yaml or not yet verified.
Writes the file plus a MANIFEST.tsv line (filename, sha256, url, date).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from arllm.data import licenses

RAW_DIR = licenses.REGISTRY_PATH.parent / "raw"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source_id")
    ap.add_argument("url")
    ap.add_argument("--name", help="file name to save as (default: last useful URL segment)")
    args = ap.parse_args()

    sources = licenses.load()
    src = sources.get(args.source_id)
    if src is None:
        print(f"'{args.source_id}' is not in data/licenses.yaml; add it first.", file=sys.stderr)
        return 1
    if not src.verified:
        print(
            f"'{src.id}' is not verified. Read its license, fill the entry and set "
            "verified: true before downloading.",
            file=sys.stderr,
        )
        return 1

    # SourceForge links end in ".../<file>/download"; use the segment before it.
    parts = [p for p in urllib.parse.urlparse(args.url).path.split("/") if p]
    if parts and parts[-1] == "download":
        parts = parts[:-1]
    name = args.name or (parts[-1] if parts else "download")
    if Path(name).name != name or name in ("", ".", ".."):
        print(f"bad file name: {name!r}", file=sys.stderr)
        return 1
    out_dir = RAW_DIR / src.id
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / name

    sha = hashlib.sha256()
    with urllib.request.urlopen(args.url) as resp, out.open("wb") as f:
        while chunk := resp.read(1 << 20):
            sha.update(chunk)
            f.write(chunk)

    line = f"{name}\t{sha.hexdigest()}\t{args.url}\t{dt.date.today().isoformat()}\n"
    with (out_dir / "MANIFEST.tsv").open("a", encoding="utf-8") as m:
        m.write(line)
    print(f"saved {out} ({out.stat().st_size} bytes, sha256 {sha.hexdigest()[:12]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
