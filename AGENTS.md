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

- **Exists:** M1 (pure `lib/llm/`), M2 (Prompt Studio) and M3 (secure backend in `lib/server/` and `app/api/llm/*`, no provider wired in).
- **Until M4 is approved:** no provider SDK, no API keys and no model call. `lib/server/runtime.ts` keeps `provider: null`.

- `lib/llm/` M1 modules stay pure: no environment, network, timers or UI imports (`lib/llm/boundaries.test.ts`).
- Server code lives in `lib/server/`. Every file starts with `import "server-only"`, and only `lib/server/config/env.ts` reads `process.env` (`lib/server/boundaries.test.ts`). Pages, components, `lib/studio` and `lib/llm` never import `lib/server`.
- Route files under `app/api/` only wire handlers; logic and dependencies live in `lib/server` and are injected, so tests run the full pipeline with `new Request(...)`.
- The test provider (`lib/server/llm/test-provider.ts`) is for tests only: never import it from a route or `runtime.ts`, and never expose its output as a model response.
- `lib/llm/models.ts` is the single source of truth for model capabilities. Settings a model does not list
  are rejected by validation and never shown as available in the Studio. Record the verification date and
  sources for every value; re-verify against the official docs before live execution.
- From M4: only `lib/server/llm/providers/*` may import a provider SDK; server modules start with
  `import "server-only"`; secrets are never `NEXT_PUBLIC_`, logged or returned.
- `POST /api/llm/generate` checks, in order: method, kill switch and provider, origin, content type,
  session and revocation, rate limits (per access code, per instance), bounded body, JSON and validation,
  policy, concurrency lease; the lease is released when the provider's work settles. Authorization
  lives in the handler pipeline, never in `proxy.ts`.
- Automatic model fallbacks stay disabled. Provider retries are bounded by the policy and one deadline.
- `LLM_ENABLED` stays off until the live-execution gate in the architecture document is complete.
- Token usage is copied from the provider, never estimated; latency is measured and labelled with where it
  was measured. Model responses are shown only as live results, never saved into lessons.
- Tests never call a real provider. A live smoke test runs only with explicit approval.
