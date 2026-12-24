# LocalModelService (OpenClaw-CS)

[![CI](https://github.com/Jasonatafricanow/LocalModelService/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Jasonatafricanow/LocalModelService/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-%E2%89%A53.10-3776AB?logo=python&logoColor=white)
![Backend](https://img.shields.io/badge/backend-Ollama-555)

[LLM Guide (llms.txt)](llms.txt)

**A fail-closed, OpenAI-compatible FastAPI gateway in front of Ollama — giving your apps one stable, authenticated API with owner-isolated sessions instead of wiring business code directly to a local model process.**

<p align="center">
  <img src="docs/images/local-model-boundary.svg" width="880" alt="Direct Ollama coupling without auth vs LocalModelService fail-closed bearer auth, owner-partitioned sessions, and modular business adapters">
</p>

Local Ollama prototypes quickly turn messy when multiple scripts, tools, or business adapters share one unprotected port: any LAN peer can invoke private tools, chat sessions bleed across callers, and swapping models breaks every client. **LocalModelService** puts a clean, fail-closed service boundary in front of local inference.

---

## Why LocalModelService

| Pain Point in Raw Local LLM Scripts | What LocalModelService Enforces |
| :--- | :--- |
| **Exposed LAN port allows unauthenticated tool calls** | **Fails closed by default.** Loopback bind by default; refusing to boot on a public interface unless bearer auth is explicitly configured. |
| **Chat sessions leak across users or callers** | **Owner-partitioned sessions.** Protected API & tool surfaces require bearer auth and isolate sessions strictly per authenticated owner. |
| **Apps tightly coupled to Ollama quirks** | **Drop-in OpenAI-compatible surface.** Standard `/v1/chat/completions` (with streaming) + `/models`, alongside native `/chat`, `/chat/stream`, and `/tools`. |
| **Business glue pollutes model plumbing** | **Pluggable `modules/` adapters.** Integrations (e.g. WhatsApp, installer USB) register cleanly without coupling business logic to inference internals. |

---

## 30-Second Quickstart

Requires **Python 3.10+** and a running local **Ollama** instance:

```bash
python -m pip install -e .
cp config/agent_llm_config.example.json config/agent_llm_config.json
python src/main.py     # loopback-only by default
```

Run the regression test suite (auth enforcement, cross-owner session isolation, public-bind fail-closed checks):

```bash
python -m pip install -e ".[test]"
python -m pytest tests/ -q
```

---

## Honest Scope & Documentation

LocalModelService is a **bounded local model service**, not a multi-tenant fleet scheduler or omnichannel SaaS. Local Ollama inference keeps model prompts on-host, while optional external business adapters (e.g. WhatsApp) still talk to their configured external endpoints.

| Document | Contents |
| :--- | :--- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | One-page module map, interface contracts, and known pitfalls |
| [docs/TECHNICAL_NOTES.md](docs/TECHNICAL_NOTES.md) | Full Mermaid flow, P0 security audit hardening details, full HTTP surface table, non-claims, and repo layout |
| [DEVELOPMENT.md](DEVELOPMENT.md) | Evolution from initial feature prototype to hardened boundary |

Python 3.10+ · FastAPI · Uvicorn · LangChain/LangGraph · Ollama · pytest · MIT License ([LICENSE](LICENSE))
