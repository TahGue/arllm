"""License registry loader and validator (MEGA_PLAN 10.2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REGISTRY_PATH = Path(__file__).resolve().parents[3] / "data" / "licenses.yaml"

KINDS = {"corpus", "tool", "lexicon", "speech", "benchmark"}
TRISTATE = {"yes", "no", "unknown"}
REQUIRED = (
    "id",
    "kind",
    "name",
    "url",
    "license",
    "can_train",
    "can_redistribute",
    "commercial",
    "verified",
)


@dataclass(frozen=True)
class Source:
    id: str
    kind: str
    name: str
    url: str
    license: str
    can_train: str
    can_redistribute: str
    commercial: str
    verified: bool
    reviewed_by: str = ""
    verified_by: str = ""
    notes: str = ""


TRISTATE_FIELDS = ("can_train", "can_redistribute", "commercial")


def _coerce(raw: dict[str, Any]) -> None:
    """YAML 1.1 reads bare yes/no as booleans; turn them back into "yes"/"no"."""
    for e in raw.get("sources") or []:
        if isinstance(e, dict):
            for k in TRISTATE_FIELDS:
                if isinstance(e.get(k), bool):
                    e[k] = "yes" if e[k] else "no"


def validate(raw: dict[str, Any]) -> list[str]:
    """Return a list of problems; empty means the registry is valid."""
    errors: list[str] = []
    entries = raw.get("sources")
    if not isinstance(entries, list):
        return ["top-level key 'sources' must be a list"]
    _coerce(raw)
    seen: set[str] = set()
    for i, e in enumerate(entries):
        where = f"sources[{i}] ({e.get('id', '?') if isinstance(e, dict) else '?'})"
        if not isinstance(e, dict):
            errors.append(f"{where}: must be a mapping")
            continue
        errors += [f"{where}: missing '{k}'" for k in REQUIRED if k not in e]
        if e.get("id") in seen:
            errors.append(f"{where}: duplicate id")
        seen.add(str(e.get("id")))
        if e.get("kind") not in KINDS:
            errors.append(f"{where}: kind must be one of {sorted(KINDS)}")
        for k in TRISTATE_FIELDS:
            if k in e and e[k] not in TRISTATE:
                errors.append(f"{where}: {k} must be yes/no/unknown")
        if not isinstance(e.get("verified"), bool):
            errors.append(f"{where}: verified must be true/false")
        if e.get("verified") is True:
            if str(e.get("license", "")).startswith("TODO"):
                errors.append(f"{where}: verified but license is still TODO")
            if "unknown" in (e.get("can_train"), e.get("can_redistribute")):
                errors.append(f"{where}: verified but can_train/can_redistribute is unknown")
    return errors


def load(path: Path = REGISTRY_PATH) -> dict[str, Source]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    errors = validate(raw)
    if errors:
        raise ValueError("invalid license registry:\n" + "\n".join(errors))
    fields = Source.__dataclass_fields__
    return {e["id"]: Source(**{k: v for k, v in e.items() if k in fields}) for e in raw["sources"]}
