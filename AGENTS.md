# LocalModelService Agent Instructions

Concise engineering contract for code-changing agents working in `LocalModelService`. See `ARCHITECTURE.md` for the module map.

## Core Invariants & SSOT
- **Ollama boundary**: Only `src/core/` (`src/core/llm.py`, `src/core/config.py`) talks to Ollama. `modules/` may import `src/`; `src/` must never import `modules/`.
- **Model sizing SSOT**: `MODEL_SPECS` and `TIER_SPECS` (`ModelSpec`/`TierSpec` in `src/install/models.py`) are the single source of truth for params, RAM, disk, peak VRAM, and KV cache math; never duplicate model tables.
- **Zero import-time I/O**: Importing any module under `src/` or `modules/` must not perform network, subprocess, or config-write I/O.
- **Fail-closed bind & auth**: Default bind is `127.0.0.1`. Non-loopback binds without `OPENCLAW_API_KEY` must refuse to start across `src/main.py`, `cli.py`, and installer helpers; `/tools/*` requires separate `OPENCLAW_TOOLS_API_KEY`; sessions (`src/memory/manager.py`) stay owner-partitioned.

## Untrusted Boundaries
- Parse and narrow once at boundaries: HTTP API (`src/api/routes.py`, `src/api/auth.py`, `src/api/schemas.py`), Ollama HTTP/subprocess I/O (`src/core/llm.py`, `src/install/`), and external business adapters (`modules/whatsapp_cs/`).
- Business modules must return "not found" on unknown entities rather than fabricating data.
- Keep core domain logic free of bare `except Exception` swallows or redundant defensive wrappers.

## Testing Law
- Test HTTP auth, owner isolation, bind validation, and contracts using boundary stubs/fakes and `pytest.mark.parametrize`.
- Do not mock or patch private `_methods` on core agent, memory, or installer modules; never weaken existing assertions.

## Static Ratchets & Net LOC
- `scripts/check_ruff_baseline.py` enforces `E, F, I, UP, B, BLE001, C901` across `src/`, `modules/`, and `tests/`, plus `SLF001` on `src/` and `modules/`, against `scripts/ruff-baseline.json`.
- Never add `BLE001`, `C901`, or `SLF001` to global Ruff `ignore`; existing debt may only shrink monotonically.
- Review Net LOC on bugfixes and refactors (prefer shrinking or neutral diffs); minimize abstraction layers.
