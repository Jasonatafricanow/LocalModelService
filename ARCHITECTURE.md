# LocalModelService architecture (one-page map)

A short map for someone about to change the code: how `src/` and `modules/` depend on each other, the
HTTP contract applications rely on, and the mistakes already made once. Background is in the
[README](README.md) and [DEVELOPMENT.md](DEVELOPMENT.md).

Checked against `main` on 2026-12-05.

## 1. Core module dependencies

FastAPI service in front of Ollama. Arrows mean "imports".

```mermaid
flowchart TB
  MAIN["src/main.py<br/>validate_bind_security, start"] --> CORE
  SRV["src/server.py"] --> API & CORE & TOOLS
  API["src/api/<br/>routes.py, auth.py, schemas.py"] --> AG["src/agent/agent.py"] & MEM["src/memory/manager.py<br/>owner-partitioned sessions"] & TOOLS & CORE
  AG --> CORE & TOOLS
  TOOLS["src/tools/<br/>registry + builtin"]
  CORE["src/core/<br/>config.py, llm.py (Ollama)"] --> OL[("Ollama")]
  WA["modules/whatsapp_cs/<br/>optional business module"] --> CORE & I18N["src/i18n/"] & INST
  INST["src/install/<br/>hardware detect, model install"]
  CLI["cli.py"] --> MAIN
  USB["bootusb/<br/>installer image scripts"] -.-> SRV
```

| Part | Owns |
|---|---|
| [`src/core/`](src/core) | Config loading and the Ollama client; the only place that talks to the model process |
| [`src/api/`](src/api) | HTTP routes and the auth dependency ([`auth.py`](src/api/auth.py)) |
| [`src/agent/`](src/agent), [`src/tools/`](src/tools) | Agent loop and tool registry |
| [`src/memory/manager.py`](src/memory/manager.py) | Chat history keyed by authenticated owner and session |
| [`src/install/`](src/install) | GPU detection, Ollama and model installation helpers |
| [`modules/whatsapp_cs/`](modules/whatsapp_cs) | Optional WhatsApp customer-service module (intents, knowledge base, store API). It may send data to external services |
| [`bootusb/`](bootusb) | Unattended installer image (autoinstall, first boot) |

`modules/` depends on `src/`; `src/` never imports `modules/`.

## 2. Interface contracts

| Route | Auth | Contract |
|---|---|---|
| `GET /health` | none | Service and Ollama health, without an inference call |
| `GET /models` | API key | Local models |
| `POST /chat`, `POST /chat/stream` | API key | Native chat (SSE for stream); history is read and written under the caller's `owner_id` |
| `POST /v1/chat/completions` | API key | OpenAI-compatible chat, streaming or not |
| `GET /sessions`, `DELETE /sessions/{id}` | API key | Only the caller's own sessions |
| `GET /tools`, `POST /tools/{name}/invoke` | **tools** key | Separate key, so enabling chat does not grant tool use |

Keys: `OPENCLAW_API_KEY` (chat, sessions, models) and `OPENCLAW_TOOLS_API_KEY` (tools), sent as Bearer
tokens. Default bind is `127.0.0.1`; binding to any other host without `OPENCLAW_API_KEY` refuses to
start (`validate_bind_security` in [`src/main.py`](src/main.py)). The CLI uses the same check.

## 3. Pitfalls already hit

| What went wrong | Fix | Guard now |
|---|---|---|
| Private API and tool routes had no application auth, and sessions were not tied to a caller, so one client could read another's history. | [#2](https://github.com/Jasonatafricanow/LocalModelService/pull/2): Bearer auth, owner-partitioned sessions, loopback default, fail-closed public bind. | [`tests/test_server_security.py`](tests/test_server_security.py), [`tests/test_api.py`](tests/test_api.py) |
| The installer image shipped a public default account with SSH password login. It also wrote `host: 0.0.0.0` without an API key, so the bind check refused every start and the service crash-looped: images never actually ran. | [#3](https://github.com/Jasonatafricanow/LocalModelService/pull/3): per-machine random password and API keys from `init-credentials.sh`, read by the systemd unit. | Script run in a throwaway root container; no full ISO install test |
| `cli.py` defaulted to `0.0.0.0` and skipped the bind check. | [#3](https://github.com/Jasonatafricanow/LocalModelService/pull/3): `127.0.0.1` and the same check as `src/main.py`. | Tests in the same PR |
| The WhatsApp module let anyone who guessed an order number see that order, and answered unknown orders with a random made-up status marked `found: True`. | [#3](https://github.com/Jasonatafricanow/LocalModelService/pull/3): lookups bound to the asker's number; unknown → "not found". | [`tests/test_business_ops.py`](tests/test_business_ops.py) |
| The legacy installer interpolated configuration into code instead of passing it as data. | [#5](https://github.com/Jasonatafricanow/LocalModelService/pull/5) | [`tests/test_legacy_installer_security.py`](tests/test_legacy_installer_security.py) |

## 4. Rules a change must keep

- Only `src/core/` talks to Ollama.
- Every route except `/health` requires a key; tools use their own key.
- Session reads and writes are keyed by the authenticated owner, never by a client-supplied id alone.
- A non-loopback bind without a key must refuse to start, on every entry point (server, CLI, installer).
- A business module answers "not found" rather than inventing data.
