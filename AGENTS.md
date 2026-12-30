<!-- BEGIN:nextjs-agent-rules -->

## This is NOT the Next.js you know

This version has breaking changes — APIs, conventions, and file structure may all differ from your training data. Read the relevant guide in `node_modules/next/dist/docs/` (resolved from this file's directory; in monorepos the `next` package may not be visible from the repo root) before writing any code. Heed deprecation notices.

This block is written and re-added by `next dev` — verify at `node_modules/next/dist/server/lib/generate-agent-files.js`. Removing it from a diff only re-creates the uncommitted change; committing it with your work keeps the tree clean.

<!-- END:nextjs-agent-rules -->

## Project conventions

- `content/modules.ts` is the single source of truth for curriculum groups and modules. Planned topics are
  strings in a group's `upcoming` list, never routable `ModuleId`s.
- Shared tools such as the Prompt Studio are a group's `workspaces`: unnumbered, linked from the sidebar and
  the Learning Hub, never `ModuleId`s. Each workspace href must be a built route (tested).
- Pure logic lives in `lib/` with Vitest tests; `lib/` never imports from `components/`. Interaction state
  is a pure reducer with a derived view.
- Code shown on Implement pages comes from `// #region` blocks via `npm run snippets`; never paste code
  into lesson content.
- Do not use `any`, `eval`, `Function`, `Set` or `Map`, and do not add dependencies without approval.
- Never fabricate model responses, token counts, costs, latencies or verification results. No model API is
  called until a milestone explicitly approves it.

## Model integration

The design is in `docs/model-integration-architecture.md`.

- **Exists:** M1 (pure `lib/llm/`), M2 (Prompt Studio), M3 (secure backend in `lib/server/` and `app/api/llm/*`) and
  M4A (Anthropic adapter in `lib/server/llm/providers/`, `@anthropic-ai/sdk` pinned). See `docs/phase-02-m4-anthropic-integration-report.md`.
- **M4B is complete:** Production holds the credentials with `LLM_ENABLED=false`. Execution was enabled once for the
  controlled experiment and then disabled. Never enable it, and never make a live model call, without a new explicit
  approval. Activation follows `docs/phase-02-m4b-activation-report.md`, Production scope only.

- `lib/llm/` M1 modules stay pure: no environment, network, timers or UI imports (`lib/llm/boundaries.test.ts`).
- Server code lives in `lib/server/`. Every file starts with `import "server-only"`, and only `lib/server/config/env.ts` reads `process.env` (`lib/server/boundaries.test.ts`). Pages, components, `lib/studio` and `lib/llm` never import `lib/server`.
- Route files under `app/api/` only wire handlers; logic and dependencies live in `lib/server` and are injected, so tests run the full pipeline with `new Request(...)`.
- The test provider (`lib/server/llm/test-provider.ts`) is for tests only: never import it from a route or `runtime.ts`, and never expose its output as a model response.
- `lib/llm/models.ts` is the single source of truth for model capabilities. Settings a model does not list
  are rejected by validation and never shown as available in the Studio. Record the verification date and
  sources for every value; re-verify against the official docs before live execution.
- Only `lib/server/llm/providers/*` may import a provider SDK (boundary test). The SDK client is created
  lazily from configuration (`resolveProvider`), with `maxRetries: 0`, a fixed base URL, logging off, no
  OpenTelemetry and `guardRequests` on every outgoing request (exact endpoint, only our Bearer key, no beta
  headers, `redirect: "error"`); `ANTHROPIC_CUSTOM_HEADERS` is refused. Secrets are never `NEXT_PUBLIC_`, logged or returned.
- Streaming (M5, `docs/phase-02-m5-streaming-report.md`) runs through the same `POST /api/llm/generate` pipeline
  (never a second guard path), only when `LLM_STREAMING_ENABLED=true` and the model supports it. Errors before the
  provider's first event are HTTP errors; after `start`, exactly one terminal `done` or `error` event. The SSE body is
  a pull-based `ReadableStream`; `executeStream` owns deadline, idle timeout and cancellation, and the lease is released
  only when the provider settles. Provider events never reach the client; thinking is never forwarded; `done` text
  must equal the streamed text; usage comes only from the provider's final report. The client uses `fetch` (never
  `EventSource`), a streaming `TextDecoder`, the pure parser in `lib/llm/sse.ts`, and keeps partial text labelled.
- The Studio offers only what the server allows: `GET /api/llm/session` publishes `ExecutionLimits` (never
  secrets or throttling) while execution is available, and the Studio fits its draft to them visibly. These
  limits are for the UI only; the server checks every request against its full policy.
- A provider runs only when `LLM_PROVIDER` selects it and its key is set; an API key alone enables nothing, and
  `VERCEL_ENV=preview` never executes. Provider responses are untrusted: normalize text blocks only, never show
  thinking, never execute tool calls.
- `POST /api/llm/generate` checks, in order: method, kill switch and provider, origin, content type,
  session and revocation, rate limits (per access code, per instance), bounded body within the upload
  deadline, JSON and validation, policy, remaining budget, concurrency lease; the lease is released when the
  provider's work settles. One request deadline covers upload, validation and the provider call, which gets
  only the time left. Authorization lives in the handler pipeline, never in `proxy.ts`.
- Automatic model fallbacks stay disabled. SDK retries are off (`maxRetries: 0`); any future retry is bounded
  by the policy and the one deadline, and never follows a timeout or cancellation.
- `LLM_ENABLED` stays off until the live-execution gate in the architecture document is complete.
- Token usage is copied from the provider, never estimated; latency is measured and labelled with where it
  was measured. Model responses are shown only as live results, never saved into lessons.
- Tests never call a real provider. A live smoke test runs only with explicit approval.
