# CLAUDE.md

## Build / Test / Lint

```bash
pip install -e ".[dev]"     # Install package + dev deps in editable mode
pytest -v                   # Run all tests (asyncio_mode=auto)
ruff check .                # Lint (E, F, I, N, W, UP rules, line-length=100)
mypy src/                   # Type check (strict mode, python 3.11)
python examples/demo.py     # Run the demo script
```

## Project Structure

```
src/agent_models/           # Package: pydantic v2 data models for AI agent systems
  __init__.py               # Re-exports all public symbols
  core.py                   # Message, Role, ToolDefinition, ToolCall, ToolResult (discriminated union)
  agent.py                  # AgentConfig, AgentState, LLMConfig, ReActStep
  rag.py                    # Document, Chunk, SearchQuery, SearchResult, SearchResponse, RAGConfig
tests/                      # pytest test suite (test_core.py, test_agent.py, test_rag.py)
examples/demo.py            # Runnable demo exercising all models + validation errors
```

## Architecture

Three domain modules, each self-contained with Pydantic v2 models:

- **core.py** — LLM conversation primitives. `Message` with `computed_field` token estimation. `ToolDefinition` with `model_dump_openai_schema()` for OpenAI function calling format. `ToolResult` is an `Annotated` discriminated union on `status` (`ToolSuccess` | `ToolError`).
- **agent.py** — Agent lifecycle. `AgentConfig` uses `validate_assignment=True` and cross-field validators (tools require "tool" mention in system_prompt). `LLMConfig` auto-sets `base_url` for DeepSeek via `model_validator`. `AgentState` tracks messages, ReAct steps, and enforces `is_complete → final_answer` invariant.
- **rag.py** — Retrieval pipeline. `RAGConfig` is `frozen=True` (immutable after creation). `SearchResult` uses `field_serializer` to round scores. `SearchResponse` has a `computed_field` for high-quality hit count.

## Key Patterns

- **Pydantic v2 only** — no v1 compatibility shims. Uses `field_validator`, `model_validator(mode="after")`, `computed_field`, `field_serializer`, `Annotated` discriminated unions.
- **src layout** — package under `src/`, installed editable via `pip install -e .`.
- **No service implementation** — this is a data model layer only (Phase 0). Models validate structure and invariants but contain no HTTP/db/LLM call logic.
- **Chinese-first** — all docstrings, field descriptions, and error messages are in Chinese. Validation error messages use `raise ValueError("中文消息")` rather than English.
- **Three-arg `Field(...)`** — uses `default`, then keyword args (`ge`, `le`, `min_length`, `pattern`, `description`) rather than positional.
