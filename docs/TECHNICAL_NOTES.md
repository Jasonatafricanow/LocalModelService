# LocalModelService — Security Boundary, API Surfaces & Scope

> Complete security-hardening audit record, bounded-completeness notes, full HTTP surface table, explicit non-claims, and repository layout moved from [README.md](../README.md).

---

## 1. Architecture Flow

```mermaid
flowchart TB
  C["client / business adapter<br/>(WhatsApp, installer USB, apps)"] --> A["authenticated FastAPI surface<br/>bearer token, loopback by default"]
  A --> O["OpenAI-compatible<br/>chat / streaming"]
  A --> N["native chat / tools"]
  O --> S["session ownership +<br/>agent / tool layer"]
  N --> S
  S --> OL[("Ollama")]
```

---

## 2. Security Boundary & Hardening Record

A post-prototype audit found that the initial service exposed private API/tool surfaces without an application authentication boundary and did not bind sessions strongly enough to an authenticated owner.

The repair (`fix: close public API and session ownership P0 (#2)`) redesigned the boundary rather than patching single endpoints:

- bearer authentication is required for protected API/tool access;
- sessions are strictly partitioned by authenticated owner;
- the default server bind is loopback (`127.0.0.1`);
- public binding fails closed unless application authentication is configured;
- deployment helpers (`install.sh` / `install.py`) preserve authentication requirements;
- regressions cover missing auth, cross-owner session access, and public-bind refusal.

Note: local Ollama inference keeps model prompts on your host, which does **not** mean optional external business adapters (such as WhatsApp integrations) stay offline — those transmit data to their configured external services.

---

## 3. HTTP Surfaces

| Surface | Purpose |
| :--- | :--- |
| `GET /health` | Service & Ollama liveness check |
| `GET /models` | Available local Ollama models |
| `POST /chat` | Native synchronous chat |
| `POST /chat/stream` | Native SSE streaming chat |
| `POST /v1/chat/completions` | OpenAI-compatible chat & streaming |
| `GET /tools` | Registered module tools |
| `POST /tools/{name}/invoke` | Explicit authenticated tool invocation |

---

## 4. Bounded Completeness & Explicit Non-Claims

LocalModelService owns:
- the application-facing HTTP / OpenAI-compatible surface;
- local Ollama invocation and SSE streaming adaptation;
- authenticated access to private API/tool surfaces;
- owner-partitioned session state;
- pluggable module/tool registration seams (`modules/`);
- fail-closed local/public binding checks.

It does **not** claim production-scale multi-tenancy, distributed inference scheduling, universal isolation for arbitrary third-party plugins, offline guarantees for external business adapters, or reliability across every Ollama model/hardware combination.

---

## 5. Repository Layout

```text
src/          service / API / agent implementation
modules/      optional business/tool adapters (e.g. WhatsApp, installer USB)
config/       example and runtime configuration
deploy/       deployment helpers
tests/        regression and service tests
tools/        supporting utilities
```

See [DEVELOPMENT.md](../DEVELOPMENT.md) for the transition from initial prototype to hardened service boundary.
