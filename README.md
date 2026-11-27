# arllm — Arabic Phonetic LLM from Scratch

An Arabic-first language model whose unit is the **word slot**: each word is factored into
الجذر (root) + الوزن (pattern) + الزوائد (affixes), with a sound fallback and a word memory.
Spelling, vowelling and pronunciation are handled by a deterministic rule engine; only the
middle of the pipeline is learned.

See [MEGA_PLAN.md](MEGA_PLAN.md) for the full plan, specs and gates.

## Status

Phase 0, week 1: repository scaffold, license registry, normalizer.

## Setup

```powershell
uv sync --group dev
uv run pytest
```

Optional extras:

```powershell
uv sync --group dev --extra morph   # CAMeL Tools (Phase 0 analyzer candidate)
uv sync --group dev --extra train   # PyTorch (Phase 1+)
```

## Layout

| Path | Contents |
|---|---|
| `src/arllm/normalize` | Unicode cleanup, tatweel removal, diacritic ordering |
| `src/arllm/morph` | Analyzer wrapper, canonical analysis, pattern templates |
| `src/arllm/generator` | WordSlot → diacritized word |
| `src/arllm/phonetics` | Sun/moon letters, hamzat al-wasl, waqf, tajweed profile |
| `src/arllm/rhythm` | Arud tagger |
| `src/arllm/tokenizer` | WordSlot, vocabularies, routing |
| `src/arllm/model`, `train`, `eval` | Model, training, evaluation (Phase 1+) |
| `data/licenses.yaml` | License registry: every data source is recorded here before download |
| `docs/adr/` | Architecture decision records |
| `configs/` | One YAML per experiment |
| `scripts/` | CLI scripts (download, checks, reports) |

## Rules

- No data source is downloaded before it has an entry in `data/licenses.yaml`.
- Every deterministic component has unit tests, golden tests and a corpus round-trip report.
- Every design choice gets an ADR in `docs/adr/`.
