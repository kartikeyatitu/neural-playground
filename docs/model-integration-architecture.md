# Phase 02 · Model Integration Foundation: architecture

**Status (25 December 2026):**

- Revision 2. The architecture direction was accepted with eight amendments, and this revision incorporates them and the Figma design review.
- **M1 is merged** (PR #15): the contract, the capability registry, validation, policy and the bounded limiters, all pure `lib/llm/` code. Two review findings from PR #15 are fixed on `feature/prompt-studio` (see C4 and the Prompting Techniques report).
- **M2 is merged** (PR #16, live): the Prompt Studio frontend at `/playground/prompt-studio` (§11).
- **M3 is merged** (PR #17, live with execution disabled): the secure execution backend (§12 and `docs/phase-02-m3-secure-backend-report.md`).
- **M4A is merged** (PR #19, live with execution disabled): the Anthropic adapter on the official SDK, the M3 review corrections and the Studio's execution states (§13 and `docs/phase-02-m4-anthropic-integration-report.md`).
- Nothing calls a model. No deployment sets `LLM_PROVIDER` or a key, so the API answers "not available". M4B (credentials and one smoke test) needs explicit approval.

Branch: `feature/model-integration-foundation` (from `main` at `97e6c97`). The same branch closes
Prompting Techniques Milestone 02 (section 10).

## 1. Goal

Add real LLM calls to Neural Playground without changing what already works:

- A server-side path from the browser to one provider, with the key never leaving the server.
- A provider-neutral request and response contract, and a **model capability registry**, so later modules (Context Engineering, Model Parameters, Structured Outputs, Prompt Chaining, Evaluations, RAG, Agents) do not depend on one vendor's parameters.
- A shared **Prompt Studio** at `/playground/prompt-studio` that sends prompts built with the existing builders and shows the real response, the provider-reported usage and the measured latency.
- No unauthenticated billable endpoint at any point, and no live execution until a dedicated provider workspace with a verified spend limit exists.

Out of scope: databases, persistence of prompts or responses, agent frameworks, RAG infrastructure, tool
use, multiple providers, and automatic model fallbacks.

## 2. Amendments adopted in this revision

| # | Amendment | Where it is reflected |
| --- | --- | --- |
| 1 | Studio route `/playground/prompt-studio` | §3, C11, M2 |
| 2 | An unnumbered workspace within Prompt Engineering | §5 (navigation), C11 |
| 3 | Provider-neutral contract plus model capability registry; provider-specific parameters only in capability contracts and adapters | C1, C2 (implemented) |
| 4 | Anthropic first, with economically priced models for routine experiments; IDs and capabilities verified against official docs | C2, §6 |
| 5 | Automatic model fallbacks disabled | C7 |
| 6 | Stronger access-code revocation, request concurrency, retry limits, timeouts and limiter storage bounds | C3, C5, C6 (implemented: policy, concurrency, rate limiter) |
| 7 | A dedicated provider workspace with verified spend limits before live execution | §8, M4 gate |
| 8 | No provider SDK and no real model requests yet | M1 adds none; the boundary test enforces it |

## 3. Facts the design relies on

**Next.js 16.4.6** (from the bundled docs in `node_modules/next/dist/docs/`):

- Route Handlers use Web `Request`/`Response`, and `POST` handlers are never cached.
- With Cache Components on (as in this project), a `runtime` export is not allowed: handlers run on Node.js, and the Edge runtime is deprecated.
- Middleware is now **Proxy** (`proxy.ts`), meant for optimistic checks, not authorization.
- `maxDuration` caps a route's execution time.
- Only `NEXT_PUBLIC_*` variables reach the browser. `import "server-only"` fails the build if client code imports a module.

**Anthropic models**, verified 24 December 2026 against the official documentation:

- **Pages:** the models overview, pricing, effort, the per-model overviews and API versioning.
- **What M1 recorded:** the values in the next table are recorded in `lib/llm/models.ts` with their source links.
- **Re-verify:** they must be checked again before live execution.

| Model | API id | Status in docs | Context / max output | List price per MTok (input / output) | Effort | Thinking | Sampling parameters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Claude Haiku 5.5 | `claude-haiku-5-5` | Active (latest) | 1M / 128K | $0.10 / $0.50 for prompts ≤100K tokens; $0.50 / $2.50 above | low–max, default medium | Adaptive; can be disabled only at effort high or lower | Rejected (API version 2026-10-21: 400 on every model) |
| Claude Sonnet 5.6 | `claude-sonnet-5-6` | Active (latest) | 1M / 128K | $2 / $10 | low–max, default medium | Adaptive, always on | Rejected |

Also current, but not in the initial allowlist:

- Claude Opus 5.6 (`claude-opus-5-6`, $4 / $20), which the docs recommend as the general starting point.
- Claude Fable 5.2 (`claude-fable-5-2`, $8 / $40).

Revision 1 of this proposal named `claude-opus-5-5`; the docs now list it as legacy.

## 4. Architecture overview

```mermaid
flowchart LR
  subgraph Browser
    UI["Prompt Studio /playground/prompt-studio<br/>(Client Component)"]
    CT["client transport<br/>fetch + AbortController"]
    UI --> CT
  end

  subgraph Server["Next.js server (Node.js functions)"]
    RH["Route Handlers<br/>app/api/llm/*"]
    AC["access: signed session,<br/>revocation check"]
    LIM["limiters: rate + concurrency<br/>(lib/llm, pure, bounded)"]
    VA["parseLlmRequest + checkPolicy<br/>(lib/llm, pure)"]
    CAP["capability registry<br/>(lib/llm/models.ts)"]
    SV["LLM service: deadline,<br/>bounded retries, timing, logs"]
    AD["Anthropic adapter<br/>(only importer of the SDK)"]
    RH --> AC --> LIM --> VA --> SV --> AD
    CAP -.-> VA
    CAP -.-> AD
  end

  subgraph Provider["Anthropic API (dedicated workspace, spend cap)"]
    API["POST /v1/messages"]
  end

  CT -- "POST /api/llm/generate (same origin, cookie)" --> RH
  RH -- "normalized result / LlmError" --> CT
  AD -- "HTTPS, key from server env" --> API
  API -- "message, usage, request id" --> AD
```

| Layer | Runs in | Knows about |
| --- | --- | --- |
| Prompt Studio | Browser | Contract, registry (to render settings), client transport |
| Client transport | Browser | HTTP, cancellation |
| Route Handlers | Server | HTTP status codes, cookies, the checks, the service |
| Access, limiters, validation, policy | Server (limiters, validation, policy are pure and shared) | Contract, registry, policy |
| LLM service | Server | Adapter interface, deadline, retries, timing, logging |
| Provider adapter | Server | One provider's SDK; maps registry settings to provider parameters |

### 4.1 Request sequence (non-streaming)

```mermaid
sequenceDiagram
  autonumber
  participant B as Prompt Studio
  participant R as POST /api/llm/generate
  participant S as LLM service
  participant A as Anthropic adapter
  participant P as Anthropic API
  B->>B: parseLlmRequest (instant feedback), Run disabled while in flight
  B->>R: LlmRequest JSON + session cookie
  R->>R: origin, size, session + revocation, rate limit, concurrency lease
  R->>R: parseLlmRequest (authority), checkPolicy
  alt any check fails
    R-->>B: 4xx/503 LlmError (no provider call)
  end
  R->>S: generate(request, deadline signal)
  S->>A: attempt 1
  A->>P: messages.create (no fallbacks)
  alt retryable error and retries left and time left
    S->>A: attempt 2 (at most maxProviderRetries)
  end
  P-->>A: message + usage
  A-->>S: LlmResponse (usage as reported)
  S-->>R: response + measured totalMs
  R->>R: release lease
  R-->>B: 200 JSON
```

### 4.2 Streaming and cancellation (M5)

```mermaid
sequenceDiagram
  autonumber
  participant B as Prompt Studio
  participant R as POST /api/llm/generate (stream: true)
  participant S as LLM service
  participant P as Anthropic API
  B->>R: LlmRequest (stream: true), fetch with AbortController
  R->>R: same checks, streamingEnabled must be true
  R->>S: stream(request, signal)
  S->>P: messages.stream
  R-->>B: 200 text/event-stream
  loop deltas
    P-->>S: text delta
    S-->>B: event: delta (first one: time to first token measured)
  end
  alt user presses Cancel
    B->>B: abort(); keep partial text, label it incomplete
    R->>S: request.signal aborts → provider stream aborted, lease released
  else idle longer than streamIdleTimeoutMs
    S-->>B: event: error {timeout}
  else completes
    S-->>B: event: done {response with usage and timing}
  end
```

## 5. Prompt Studio design (from the approved Figma file)

Reviewed frames: 01 Desktop/1440, 02 Tablet/834, 03 Mobile/390, 04 Response interaction states, 05 UX
flow and engineering handoff, 06 Visual foundations.

- **Route and navigation.**
  - The route is `/playground/prompt-studio`.
  - In the sidebar, "Prompt Studio" is an unnumbered entry at the top of the Prompt Engineering group, above "01 Prompt Fundamentals".
  - The breadcrumb reads "Prompt Engineering / Prompt Studio".
  - The registry rule stands: it is not a `ModuleId` and not a numbered module.
- **Layouts.**
  - Desktop has three panels: Messages, Response, Model settings, with a request inspector below.
  - Tablet has two columns, with model settings in a drawer.
  - Mobile has tabs: Messages, Output, Settings.
- **Messages panel.**
  - SYSTEM and USER message cards with Move ↑/↓ and Remove, "+ Add message", "Run prompt" and "Reset".
  - The SYSTEM card maps to the contract's `system` field; the other cards map to `messages`.
- **Response panel states.**

  | State | Behaviour |
  | --- | --- |
  | Not run | "No model has been called." |
  | Submitting | Run disabled; Cancel shown when the request can be cancelled |
  | Streaming | — |
  | Completed | — |
  | Cancelled | Partial output kept and labelled incomplete |
  | Error | "Check access and configuration" |
  | Access blocked | Explains why generation is unavailable, without exposing the endpoint |

  - The previous result stays until the next successful run, and is marked stale once the request changes.
- **Execution details.** Input tokens, output tokens and latency, shown as "—" when not available.
- **Request inspector.** Tabs for Request JSON, Response JSON and Execution details. Request and response inspection stay separate, and sensitive headers are redacted.
- **Handoff.**
  - Drafts come from each Experiment via client state or bounded session storage; sensitive prompts never go in URLs.
  - The endpoint is `POST /api/llm/generate`, behind an authorized server adapter, returning a normalized result.
- **Acceptance criteria from the file:**
  - keyboard-accessible, labelled controls;
  - 40–44 px touch targets;
  - no horizontal overflow at 390 px;
  - honest latency;
  - no fake model output;
  - existing visual tokens (canvas `#0B1120`, surface `#17243A`, accent `#3B82F6`, Geist and Geist Mono);
  - tested failure states.

**Where the design and the accepted architecture differ.** The frontend milestone implements the
architecture's side, and I recommend updating the Figma file to match:

| Figma shows | Architecture decision | Studio behaviour |
| --- | --- | --- |
| Provider "OpenAI (proposed)" | Anthropic is the first provider (amendment 4) | Provider shown as "Anthropic", read-only, from the registry |
| Temperature field with value 0.2, and `"temperature": 0.2` in the request preview | No registry model accepts sampling parameters | The Temperature control appears disabled with the registry's reason ("Claude Haiku 5.5 does not accept temperature."), and the request JSON never contains it. The control stays visible because the design asks for "only if model supports it" and it teaches the point |
| No effort control | Both models support effort; the policy allows low, medium and high | An Effort control, defaulting to the model's default, limited to the allowed levels |
| Model "Select model" | Allowlist: Haiku 5.5 (default, economy), Sonnet 5.6 (balanced) | Model list from `DEFAULT_POLICY.allowedModels` with tier labels |
| Streaming toggle "Off" | Streaming arrives in M5 | Disabled with "Available in a later milestone" |
| Static example output labelled "Illustrative" | No fabricated output | Until the server milestone, the Studio has no output to show except the request preview; no example responses appear in the product |

## 6. Components

Each component lists the problem, design, concepts, alternatives, dependencies, security, testing, files
and acceptance criteria. **Implemented** marks M1 code.

### C1. Provider-neutral contract (implemented)

- **Problem.** One shape for requests, responses, errors and stream events, independent of any SDK.
- **Design.** `lib/llm/contract.ts`:
  - **`LlmRequest`** has `model`, optional `system`, `messages` (user and assistant only), `settings` and `stream`.
  - **`LlmSettings`** has `maxOutputTokens` (universal) and optional `effort`, `temperature`, `topP` and `topK`. The optional fields are present so the Studio can explain them; whether a model accepts each is decided by the registry, never assumed.
  - **`LlmResponse`** has the reported model, text, stop reason, usage (each count `number | null`, where null means not reported), server timing and the provider request id.
  - **`LlmError`** has a code union, a message, a retryable flag, an optional `retryAfterMs` and optional field errors.
  - **`LlmStreamEvent`** is a discriminated union of `start`, `delta`, `done` and `error`.
- **Concepts.**
  - `as const` tuples that give both a runtime list and a union type (`EFFORT_LEVELS` → `EffortLevel`).
  - `readonly` everywhere.
  - `null` (known absent) versus optional (not applicable).
  - Discriminated unions for events and results.
- **Alternatives.** SDK types everywhere (couples the app to one vendor); an OpenAI-style chat shape (another vendor's choices).
- **Dependencies.** None.
- **Security.** No field names a key, URL or provider, so a client cannot redirect a request.
- **Tests.** Exercised through C3 and C4; the boundary test checks the module has no I/O.
- **Acceptance.** No other module imports an SDK type; M1 adds no SDK at all.

### C2. Model capability registry (implemented)

- **Problem.** Models differ in what they accept, and recent Claude models reject sampling parameters. Settings must follow the model, not a fixed form.
- **Design.** `lib/llm/models.ts`:
  - `MODEL_REGISTRY` is data: id, provider, display name, tier, context window, max output, effort levels and default, thinking behaviour, accepted sampling parameters, prefill support, streaming, list prices by prompt-length tier, and verification date and sources.
  - `findModel` does exact, case-sensitive lookup.
  - `settingControls(model)` lists the settings the Studio shows, with a reason for each unavailable one.
  - `worstCaseCostUsd` is a labelled budgeting calculation from list prices; it is never shown as a measured cost.
- **Concepts.** Data-driven configuration; a capability object instead of `if (model === …)` branches; derived UI from data.
- **Alternatives.**
  - Query the provider's Models API at runtime. It is authoritative, but needs a key and a network call (M4+, possibly as a startup check that compares against the registry).
  - Hard-code per-model branches. Each new model would touch several files.
- **Dependencies.** None.
- **Security.** Unknown ids are rejected, and the allowlist (policy) is a separate, narrower gate.
- **Tests.** Verified facts, exact lookup (case variants and `toString` rejected), settings controls with reasons, and tiered worst-case cost.
- **Files.** `lib/llm/models.ts`, tested in `lib/llm/policy.test.ts`.

### C3. Runtime validation (implemented)

- **Problem.** Request bodies and handed-over drafts are untrusted `unknown`.
- **Design.** `parseLlmRequest(input: unknown, registry?)` returns `{ ok: true, value } | { ok: false, errors }`. It never throws.
  - **Plain objects only.** The prototype must be `Object.prototype` or `null`, so arrays, class instances and `Object.create(...)` objects are rejected.
  - **Strict keys.** Unknown own keys are rejected, including an own `__proto__` or `constructor` created by `JSON.parse`. Only own properties are read (`Object.hasOwn`), so inherited values are ignored.
  - **Model first.** The model is resolved before anything else, so settings and message rules follow its capabilities:
    - sampling parameters are accepted only if the model lists them;
    - effort must be a level the model supports;
    - `maxOutputTokens` must be at most the model's maximum.
  - **Conversation shape.** The first message is from the user, roles alternate, and the last message is from the user unless the model accepts prefill (none do).
  - **Text.** It must be well-formed UTF-16 (`isWellFormed`), contain no NUL characters, and not be blank.
  - **Bounded work.** Arrays over the hard message ceiling and strings over twice the character ceiling are rejected before being scanned. At most 20 errors are returned, and echoed key names are cut to 40 characters.
- **Concepts.** `unknown` and narrowing; type predicates (`value is Record<string, unknown>`); result unions; `Object.getPrototypeOf`; `Object.hasOwn`; conditional spread for optional fields under `exactOptionalPropertyTypes`.
- **Alternatives.** Zod or Valibot (declarative, but a dependency); JSON Schema with Ajv (heavier). Hand-written fits the project's no-dependency rule and the small, stable shape.
- **Dependencies.** None.
- **Security.** Size checks come first; messages name fields and never echo content.
- **Tests.**
  - Valid requests.
  - Capability rules, using test-only registry entries for a model that accepts sampling and one without effort.
  - Boundaries: 128,000 accepted, 128,001 rejected; 0, −1, 1.5, NaN, Infinity, `"1024"` and `null` rejected.
  - Case-variant and dated model ids rejected.
  - Conversation shape.
  - Adversarial input: `__proto__`/`constructor` keys, inherited properties, `Date` objects, lone surrogates, NUL, 101 messages, a 400,001-character string, 51 junk keys.
- **Files.** `lib/llm/validate.ts`, `lib/llm/validate.test.ts`.

### C4. Request policy and limits (implemented)

- **Problem.** Every allowed request costs money; limits must be bounded and impossible to misconfigure upward.
- **Design.** `lib/llm/policy.ts`:

  | Policy field | Default |
  | --- | --- |
  | `enabled` (kill switch) | off |
  | `allowedModels` | Haiku 5.5, Sonnet 5.6 |
  | `defaultModel` | Haiku 5.5 |
  | `allowedEffort` | low, medium, high (xhigh and max withheld) |
  | `maxMessages` | 20 |
  | `maxInputCharacters` | 20,000 |
  | `maxMessageCharacters` | 10,000 |
  | `maxOutputTokens` | 2,048 |
  | `streamingEnabled` | off |
  | `requestTimeoutMs` | 30 s, retries included |
  | `streamIdleTimeoutMs` | 15 s |
  | `maxProviderRetries` | 1 |
  | `maxConcurrentPerSession` | 1 |
  | `maxConcurrentPerInstance` | 8 |
  | `requestsPerMinute` | 10 |
  | `burst` | 3 |
  | `maxTrackedKeys` | 1,000 |

  - **Ceilings.** `POLICY_CEILINGS` are hard upper bounds that configuration can never exceed. For example: 16,000 output tokens, 2 retries, 120 s, 4 concurrent requests per session, 10,000 tracked keys.
  - **`validatePolicy`** returns every problem: unknown models, a default outside the allowlist, unknown effort levels, values outside their ranges, and broken relationships (message limit above total, burst above rate, idle timeout above deadline, instance concurrency below session concurrency). The server must keep generation disabled when it returns anything.
  - **`checkPolicy`** checks a parsed request (the kill switch, then `checkLimits`, which the Studio also uses for live feedback while execution is off):
    1. kill switch first, so a disabled deployment reveals nothing else;
    2. the allowlist;
    3. messages and characters, counted as code points by `codePointLength` without allocating;
    4. output tokens against `min(policy, model)`;
    5. allowed **effective** effort: the requested level, or the model's default when omitted (`effectiveEffort`). Review fix: an omitted effort can no longer select a default level the policy withholds;
    6. streaming.
  - **`limiterConfigs`** derives both limiter configurations from the policy. The concurrency lease lasts the deadline plus 5 s, so only crashed requests ever have their leases expire.
- **Worst case per request** with the defaults on Haiku 5.5 is about $0.003, from `worstCaseCostUsd`:
  - Input is up to 20,000 code points, and output up to 2,048 tokens.
  - The input token count is not known before sending. The figure assumes roughly one token per code point, which is not guaranteed, so it is an estimate.
  - With one retry, at most two attempts are billed.
- **Concepts.** Defence in depth; pure functions with injected configuration; fail closed.
- **Tests.** Default policy valid; each ceiling and relationship; NaN, 1.5, −1 and Infinity; disabled first; allowlist; code-point boundaries with emoji; every limit at and past its boundary; `codePointLength` equal to `Array.from(...).length` for lone surrogates and ZWJ sequences.
- **Files.** `lib/llm/policy.ts`, `lib/llm/policy.test.ts`.

### C5. Access control and revocation (M3, server; design strengthened)

- **Design.**
  - **Codes.** Named access codes `id:sha256hex`, each with an optional expiry, in `LLM_ACCESS_CODES`. Only hashes are stored. Comparison is constant-time.
  - **Session cookie.** `np_llm` holds `v1.<codeId>.<issuedAt>.<expiresAt>.<keyId>.<hmac>` (HMAC-SHA256). Flags: `HttpOnly; Secure; SameSite=Strict; Path=/api/llm`. The default lifetime is 2 hours and there is no sliding renewal.
  - **Revocation, checked on every request (not only at sign-in):**
    1. **Per code.** Removing a code, or listing its id in `LLM_REVOKED_CODE_IDS`, rejects that code's existing sessions on the next request, because the cookie names the code id and each request re-checks it against configuration.
    2. **Per point in time.** `LLM_SESSIONS_VALID_AFTER` (a timestamp) rejects every session issued before it.
    3. **Key rotation.** `LLM_SESSION_KEYS` holds `keyId:secret` pairs. New sessions are signed with the newest key; removing a key invalidates the sessions it signed, while sessions signed with the remaining keys continue.
    4. **Expiry.** The 2-hour lifetime limits how long a leaked cookie works even before revocation.
  - **Authorization in the handler,** not Proxy.
  - **CSRF.** `SameSite=Strict`, JSON-only bodies, and an `Origin` check.
  - **Sign-in attempts** are rate-limited per IP with the same bounded limiter.
- **Alternatives.** OAuth (GitHub) for real identities later; Vercel Deployment Protection (wrong for a public learning site); bring-your-own-key (would put user keys in transit through our server).
- **Tests (M3).** Signing and verification; expiry; tampering; unknown key id; revoked code id; issued before the valid-after time; constant-time comparison inputs; route rejections without calling the adapter.

### C6. Rate limiting and concurrency (implemented, pure)

- **Problem.** A valid session could loop requests or run many at once, and limiter memory must not grow with hostile traffic.
- **Rate limiter (`lib/llm/rate-limit.ts`).** A token bucket per key.
  - **Pure and deterministic.** `take(state, key, now, config)` returns the new state; there are no timers and the clock is passed in.
  - **Continuous refill,** capped at capacity. A clock that goes backwards grants nothing.
  - **Bounded storage.** At most `maxKeys` entries, and keys longer than `maxKeyLength` are refused.
  - **Eviction.** When the table is full, only buckets that have refilled completely are evicted. A full bucket behaves exactly like a missing one, so eviction never resets anyone's limit.
  - **Fails closed.** If nothing can be evicted, the new key is refused with `capacity` and a `retryAfterMs`.
  - **Cost.** Each call is O(n) in tracked keys, with n ≤ 1,000 by default. An array is used per project rules (no `Map`); at this size a linear scan is cheaper than the complexity of an index.
- **Concurrency (`lib/llm/concurrency.ts`).** Leases per session and per instance, each with an expiry.
  - `acquire` drops expired leases, then checks for duplicate ids, the per-session limit and the instance limit.
  - `release` is idempotent.
  - Storage is bounded by the instance limit.
  - The default of 1 concurrent request per session matches the design rule "disable Run while submitting", enforced on the server as well.
- **Honest limitation.** Serverless instances do not share memory, so both limits apply per instance (best effort). The hard global ceiling is the provider workspace spend cap (§8); a Vercel Firewall rate-limit rule is the second network-level layer, if the plan provides it.
- **Tests.**
  - Rate limiter: burst then refusal with an exact `retryAfterMs` (6,000 ms at 10 per minute); refill capped; independent keys; a backward clock; eviction of only full buckets; eviction cannot reset a limited key; invalid keys and configs; a 5,000-key flood stays within the bound.
  - Concurrency: session and instance busy; idempotent release; leaked-lease expiry at the exact boundary; duplicate ids; invalid input.
- **Files.** `lib/llm/rate-limit.ts`, `lib/llm/concurrency.ts`, `lib/llm/limits.test.ts`.

### C7. Provider adapter and the Anthropic adapter (M4; no SDK yet)

- **Interface.**
  ```ts
  interface LlmProvider {
    readonly id: "anthropic";
    generate(request: LlmRequest, model: ModelCapabilities, signal: AbortSignal): Promise<LlmResponse>;
    stream(request: LlmRequest, model: ModelCapabilities, signal: AbortSignal): AsyncIterable<LlmStreamEvent>;
  }
  ```
- **Mapping.**
  - `system` and `messages` map directly.
  - `maxOutputTokens` becomes `max_tokens`.
  - `effort` becomes `output_config.effort`, and is omitted when not set, so the model's default applies.
  - Sampling fields can never reach the adapter for current models (C3 rejects them). If a future registry model lists them, the adapter maps only what the registry allows.
  - Thinking is left at the model default. Text is taken from `text` blocks only, never from thinking blocks.
  - `stop_reason` is checked before reading content, and `refusal` maps to `stopReason: "refusal"`.
- **Fallbacks disabled.** No server-side fallback parameter and no client-side fallback middleware. A refusal is shown as a refusal.
- **Retries.** The SDK's automatic retries are turned off, so the service owns them. It retries only retryable errors (429 that is not a spend-cap refusal, 5xx, 529 and connection errors), at most `maxProviderRetries` times, honouring `retry-after`, and never past the request deadline.
- **Timeouts.** The service passes `AbortSignal.any([requestSignal, AbortSignal.timeout(requestTimeoutMs)])`. A timeout maps to `timeout`, a client disconnect to `cancelled`.
- **Errors.** Mapped from the SDK's typed exception classes, never by matching message text.
- **Dependency.** `@anthropic-ai/sdk`, to be approved before M4. The exact option names (retries, signal, `output_config`) will be checked against the installed SDK version then.
- **Tests (M4).** A fake client covering mapping, retries and deadline, each error class, and refusal. One manual live smoke test, run only with your explicit approval, reporting the provider's usage and the measured latency with the date.

### C8. LLM service (M3/M4)

- **Responsibilities.**
  - Run the deadline and retry loop.
  - Measure `totalMs` around the whole call, with retries reported as their own count.
  - Copy usage verbatim.
  - Emit one metadata-only log line per request: session code id, model, outcome, reported tokens and measured durations. Prompt and response text are never logged.
- **Tests.** With a fake provider and fake clock: timing, timeouts, retries stopping at the limit, no retry on 400, and that no prompt text appears in logs.

### C9. Route Handlers (M3)

- **Endpoints.**

  | Endpoint | Purpose |
  | --- | --- |
  | `POST /api/llm/generate` | The design's endpoint. `stream: false` returns JSON; `stream: true` (M5) returns `text/event-stream` |
  | `POST /api/llm/session`, `DELETE /api/llm/session` | Sign in and out |
  | `GET /api/llm/status` | Whether execution is enabled and whether the caller is signed in. No secrets, no endpoint details |

- **Order of checks:**
  1. method;
  2. `Content-Type` and `Origin`;
  3. body bytes (capped before parsing);
  4. session and revocation;
  5. rate limit;
  6. concurrency lease;
  7. `parseLlmRequest`;
  8. `checkPolicy`;
  9. the service.

  The lease is released in `finally`. Responses carry `Cache-Control: no-store`.
- **Segment config.** `maxDuration` is set to at least `requestTimeoutMs`. There is no `runtime` export, because Cache Components forbids it. Every existing page stays static.
- **Tests.** Each rejection path asserts the service was not called; the lease is released on success, error and abort.

### C10. Client transport (M2 interface, M3 network)

- `send(request, signal): Promise<LlmResponse | LlmError>`.
- `stream(request, signal): AsyncIterable<LlmStreamEvent>` in M5, an SSE decoder over `fetch` (since `EventSource` cannot `POST`).
- In M2 the Studio is built against this interface with no network implementation behind it, so no request can leave the browser yet.

### C11. Prompt Studio frontend (next milestone, M2)

- **Route and navigation.** `app/(workspace)/playground/prompt-studio/page.tsx`, as a static shell with a client island. The sidebar and breadcrumb follow §5. The registry change adds a non-module workspace entry to the Prompt Engineering group.
- **State.**
  - `lib/studio/studio-state.ts` holds a pure reducer and derived view.
  - The draft holds the system text, messages, model and settings.
  - The run status is a state machine: `idle | submitting | streaming | completed | cancelled | error | blocked`. The derived view includes `isStale` (the current draft differs from the last request) and the settings controls from `settingControls`.
- **Components.**
  - `components/studio/`: `MessageEditor`, `ResponsePanel`, `ModelSettings`, `RequestInspector`, `SettingsDrawer`, `MobileTabs`.
  - They reuse `Panel`, `Choice`, `CopyButton`, `useFocusAfterChange` and the Module 02 reordering pattern.
- **Draft handoff.** "Open in Prompt Studio" from the Experiments writes the draft to session storage under one key, bounded to the policy's character limits and validated with `parseLlmRequest` on arrival. Nothing goes in the URL.
- **Without the server (M2).**
  - Run explains "Model execution is not available yet." This is the design's access-blocked state.
  - The request inspector shows the exact provider-neutral JSON.
  - No output, token counts or latency are displayed or invented; execution details show "—".
- **Acceptance.** Figma acceptance criteria (§5); no new JavaScript on existing routes; the Studio loads only on its route.

### C12. Curriculum integration (M6)

- "Open in Prompt Studio" links from the Prompt Builder, the Message Builder and selected Prompting Techniques explorers.
- `createStudioModelFn(client)` adapts the transport to Module 03's `ModelFn`, so `runChain` can run the same plans against a real model later.

## 7. Milestones (revised)

| # | Milestone | Delivers | Calls a model | Dependency | Gate before starting |
| --- | --- | --- | --- | --- | --- |
| M1 | Contract and limits | C1–C4, C6 as pure `lib/llm/` modules with tests | No | None | Merged (PR #15); review fixes on `feature/prompt-studio` |
| M2 | Prompt Studio frontend | C11; the route, sidebar entry and Learning Hub card; all no-network Figma states | No | None | Merged (PR #16); live. The draft handoff from Experiments moves to M6 |
| M3 | Secure server skeleton | C5, C8, C9, and the C10 client. The test provider is injected by tests only and never wired into a route (the earlier "refused in production" idea was replaced by never wiring it) | No | None | Merged (PR #17); live with no provider wired |
| M4 | Anthropic adapter, non-streaming | C7 `generate`, wiring, the manual smoke test | Yes, after the gate | `@anthropic-ai/sdk` 1.25.0 | M4A merged (PR #19); live with execution disabled. M4B complete: pre-activation corrections (PR #21, §14); one controlled activation on 2026-12-28, then returned to disabled |
| M5 | Streaming and cancellation | C7 `stream`, SSE, idle timeout, end-to-end cancel | Yes, after a separate gate | None | Merged (PR #24, §15) and live with execution and streaming off (verified 2026-12-30); live streaming activation needs its own approval |
| M6 | Curriculum integration and hardening | C12; firewall rule; client-bundle secret check | Yes | None | M5 review |

## 8. Live-execution gate (amendment 7)

`LLM_ENABLED` may be set to `true` in any environment only after every item below has been checked and
recorded with the date. The checklist will live in `docs/` and the Development Journal.

1. A dedicated Anthropic workspace exists for Neural Playground, separate from any other use.
2. Its monthly spend limit is set, its amount is recorded, and the workspace's limits page has been seen to show it.
3. The API key belongs to that workspace only, is marked Sensitive in Vercel, and is set for Production only. Preview deployments have no key, so their switch stays off.
4. The model allowlist matches models re-verified against the official docs on that date.
5. `validatePolicy` returns no problems for the deployed configuration.
6. Access codes are issued, and revocation has been tested on a deployed preview with a test-only code: code revocation, valid-after time and key rotation.
7. The smoke test was run once with approval, and its reported usage was compared with the workspace's usage page.

## 9. Security summary

| Threat | Control |
| --- | --- |
| Key leaks to the browser | `server-only`; no `NEXT_PUBLIC_` secrets; client-bundle grep test; Sensitive env var |
| Anyone runs up the bill | Signed session checked in every handler; kill switch off by default; per-request caps; workspace spend cap |
| A leaked or former code keeps working | Per-request revocation by code id, valid-after time and signing-key rotation; 2-hour expiry |
| Request loops or parallel floods | Per-session rate limit and concurrency 1; instance concurrency cap; platform rate limit; spend cap |
| Limiter memory exhaustion | Bounded tables; fail closed at capacity; key length cap |
| Retry storms and hung requests | At most 1 retry, only for retryable errors; one deadline covering retries; stream idle timeout; leases that expire |
| CSRF | `SameSite=Strict`, JSON-only bodies, `Origin` check |
| Oversized or hostile bodies | Byte cap before parsing; strict plain-object validation; bounded validator work |
| Unsupported parameters reach the provider | Capability registry checked by validation; adapter maps only registry-allowed settings |
| Output treated as code or HTML | Rendered as text; nothing executes model output |
| Logs leak prompts | Metadata-only logs |
| Silent model substitution | Fallbacks disabled; the reported model is shown |

## 10. Milestone closure (Prompting Techniques, Milestone 02)

The four Implement lessons were outstanding on `main` and are completed on this branch:

| # | Lesson | New code | In-browser tests | Runner |
| --- | --- | --- | --- | --- |
| 11 | Decision rules as data | none | 6 | ticket routing |
| 12 | Reasoning prompts and answer extraction | none | 5 | answer extraction |
| 13 | Self-consistency and arithmetic checks | none | 7 | voting and expression |
| 14 | Async chains with an injected model | `lib/prompting/async-chain.ts`, `mock-model.ts`, `async-chain.test.ts` (12 tests) | 4 (synchronous parts) | none |

The closure's source and docs changes are also available as separate patches for review (paths in the
implementation report). They do not overlap with the M1 files: M1 adds only `lib/llm/*`.

Verification of the closure, on this branch:

- **Tests:** 2,075 tests in 112 files before M1.
- **Checks:** typecheck, lint, snippets, build and `git diff --check` all passed.
- **Browser:** all 14 lessons pass their tests and the 3 new runners return the expected rows; no overflow or console errors at 1440, 834 and 390 px; the layout checker found 0 problems.
- **JavaScript:** Implement route JS 516.9 → 533.1 KB and Experiment 564.7 → 566.8 KB; with prefetch, 631.9 → 650.3 KB. The other 32 routes are unchanged.

## 11. M2: Prompt Studio frontend (implemented, `feature/prompt-studio`)

**Files.**

| Area | Files |
| --- | --- |
| Route | `app/(workspace)/playground/prompt-studio/page.tsx` (static shell with metadata, breadcrumb and a "no model is called yet" note) |
| State | `lib/studio/studio-state.ts` (pure reducer, request builder, run evaluation, derived view), `lib/studio/studio-state.test.ts` |
| Example | `content/prompt-engineering/studio-presets.ts` (the PostgreSQL example from the design) |
| Components | `components/studio/`: `PromptStudio`, `MessageEditor`, `ModelSettings`, `ResponsePanel`, `RequestInspector`, `ui` (panel, accessible tabs, detail rows, 40 px controls) |
| Navigation | `content/modules.ts` gains `workspaces` per curriculum group. The sidebar lists Prompt Studio unnumbered above "01 Prompt Fundamentals"; the Learning Hub shows a Workspace card; the header shows "Prompt Studio" |

**Behaviour.**

- **Layouts.**
  - Desktop has three panels (Messages, Response, Model settings) with the inspector below.
  - Tablet has two columns, with Model settings in a native modal `<dialog>` drawer. Escape closes it, and focus returns to the button.
  - Mobile has Messages, Output and Settings tabs, built to the ARIA tabs pattern (arrow keys, Home and End). Running switches to Output.
- **Messages.**
  - The SYSTEM card maps to the request's `system` field and can be removed and re-added.
  - User and Assistant cards have a role select, Move ↑/↓ and Remove. Focus stays on the moved control, or goes to a neighbour after removal, with polite announcements.
  - "+ Add message" alternates roles, and Reset restores the example.
- **Model settings,** all from the registry and the policy:
  - Provider: Anthropic, read-only.
  - Model: the allowlist, showing tier and verification date.
  - Effort: "Model default (medium)" plus the levels both the model and the policy allow.
  - Maximum output tokens, bounded at 2,048.
  - Temperature: disabled, with the reason ("does not accept temperature, top P or top K, so they are never sent").
  - Streaming: off ("Available in a later milestone").
- **Run.** It applies `parseLlmRequest`, then `checkLimits`, then `checkPolicy`: the order the server will use. The outcome is either **Needs changes** (field errors, listed and marked inline with `aria-invalid`) or **Not sent** (the design's access-blocked state: "Model execution is not available yet", without naming the endpoint). Nothing leaves the page.
- **Stale output.** The outcome is kept, and labelled "The draft changed after this check" once the request differs.
- **Inspector.**
  - Request JSON is the exact provider-neutral body, with no headers or credentials, and can be copied.
  - Response JSON is an empty state: "No model has been called".
  - Execution details shows status, model, effective effort and input characters (code points, against the limit). Tokens and latency are "—", with who will report them.

**Differences from the Figma file** (architecture decisions; recommended updates to the design):

| Figma | Implemented | Why |
| --- | --- | --- |
| Provider "OpenAI (proposed)" | Anthropic (read-only) | Amendment 4 |
| Temperature 0.2 and `"temperature"` in the request preview | Temperature field disabled with the registry's reason; never in the request | No registry model accepts sampling parameters |
| No effort control | Effort select | Both models support effort; the policy allows low, medium and high |
| SYSTEM card has Move ↑/↓ | Remove only | The contract's `system` is a separate field, not a position in `messages` |
| Illustrative streaming and completed outputs | Not run, Needs changes and Not sent only | No model is called in M2; no example output is shown in the product |
| Request preview labelled "illustrative model settings" | Labelled "not sent · no headers or credentials" | The preview is the real request body |

**Verification (production build, headless Chrome):**

- **Pages:** 108 page loads (36 routes at 1440, 834 and 390 px) with no overflow and no console errors, and the Studio link in every sidebar.
  - All 36 internal links return 200.
  - `/playground`, `/playground/unknown`, `/playground/Prompt-Studio` and `/api/llm/generate` return 404.
- **Studio interactions:** run, invalid edit, stale label, limit message, reset, add with focus, keyboard move with focus and announcement, system removal with focus, inspector tabs with arrow keys, Home and End, model change, the tablet drawer (modal, focus inside, Escape, focus returned) and the mobile tabs.
- **Accessibility:** no touch target under 40 px. Every Tab stop shows a visible focus ring (19 stops on desktop, 33 on mobile). The layout checker reports 0 problems at three widths. Reduced motion: 0 animated elements.
- **Not tested:** screen readers, Safari, Firefox and touch devices.

**JavaScript** (full table in `docs/phase-02-prompt-studio-report.md`):

- Every existing route is within +0.3 KB of `main` (gzip +0.14 KB) in both route JS and prefetch-inclusive totals.
- The Studio route loads 498.5 KB of route JS, or 512.4 KB including prefetch.
- Workspace links use `prefetch={false}`. Without it, every page prefetched the Studio's client code (+37.4 KB).

## 12. M3: Secure execution backend (merged, PR #17)

The full report, with diagrams, excerpts, the threat model and the test evidence, is `docs/phase-02-m3-secure-backend-report.md`.

**Differences from the earlier sections of this document, as built:**

| Earlier design | Built | Why |
| --- | --- | --- |
| A test double refused when `NODE_ENV=production` | The test provider is injected by tests only; `lib/server/runtime.ts` wires `provider: null` | No configuration path can select it, which is stronger than a runtime refusal |
| `GET /api/llm/status` | `GET /api/llm/session` returns `{ executionAvailable, signedIn }` | One route for session concerns |
| Rate limit, then validation, then lease | Rate limit before reading the body; lease after policy | Floods don't buffer bodies; only valid requests hold capacity |
| `busy` = 429 | 429 for an access code's own request, 503 for instance capacity | The session can retry its own work; instance saturation is server-side |
| Retries in the service | None in M3 | No real provider to retry; M4 honours `maxProviderRetries` inside the deadline |
| Error codes | Adds `payload-too-large` (413), `unsupported-media-type` (415), `invalid-provider-response` (502); `cancelled` is 499 | The HTTP boundary needed them |
| Lease released after the response | Released when the provider's work settles (lease expiry as the bound) | Capacity must not be freed while uncancellable work still runs |

## 13. M4A: Anthropic adapter (merged, PR #19)

Full report: `docs/phase-02-m4-anthropic-integration-report.md`. Built as designed in C7, with these
decisions and differences:

- **Files:** `lib/server/llm/providers/anthropic.ts` (SDK client, single call, error classification) and
  `anthropic-mapping.ts` (pure request and response translation). Only `providers/*` may import the SDK.
- **Activation:** `LLM_PROVIDER=anthropic` must be set explicitly in addition to `LLM_ENABLED` and the key;
  `VERCEL_ENV=preview` never executes. `ExecutionDeps.provider` is resolved per request from configuration,
  and the SDK client is created lazily once per key.
- **SDK retries off** (`maxRetries: 0`), rather than "at most one retry" from C6: no retry is safe to automate
  yet, because a timed-out generation may still be billed. `maxProviderRetries` stays in the policy for a
  later, explicit retry design.
- **One request deadline** now covers the upload as well (M3 review): an upload deadline within it, the
  provider gets only the time left, and less than 1 s left means no call.
- **Errors:** provider-neutral categories (rejected, auth, account, rate-limited, overloaded, unavailable,
  timeout, cancelled, invalid-response). A new contract code, `provider-rate-limited` (503), separates
  provider throttling from the application's limits.
- **Responses:** text blocks only; thinking is never shown; any other block makes the response invalid; the
  returned model must equal the requested id; usage is null when missing.
- **Thinking:** `thinking` is omitted, so both models use adaptive thinking (Sonnet 5.6 cannot disable it).
  `max_tokens` includes thinking tokens.

## 14. M4B pre-activation corrections (merged, PR #21)

Full report: `docs/phase-02-m4b-activation-report.md`.

- **Redirects refused.** `guardRequests` sends every outbound request with `redirect: "error"`, so a 3xx
  answer fails the call instead of re-sending the prompt, and on the same origin the key, to a URL the
  guard never checked. Tested with Node's real `fetch` against loopback servers.
- **Published execution limits.** `GET /api/llm/session` returns `limits` while execution is available:
  `ExecutionLimits` in `lib/llm/policy.ts` (allowed models, default model, allowed effort, output cap,
  input sizes; never secrets or throttling). The Studio validates them (`parseExecutionLimits`), uses them
  as its local policy (`studioPolicy`), and fits the draft to them with a visible notice
  (`fitDraftToLimits`), never changing a run already sent. The server's full policy stays authoritative.
- **`LLM_ALLOWED_EFFORT`** narrows the effort levels (M4B uses `low`); `validatePolicy` refuses an empty list.

## 15. M5: Streaming (merged, PR #24; streaming off)

Full report: `docs/phase-02-m5-streaming-report.md`. As designed in §4.2 and the M4 report §16, with these
decisions: streaming is a branch of the existing generate pipeline after the lease (no second route); the
stream opens on the provider's first event, so earlier failures stay HTTP errors; the SSE body is a pull-based
`ReadableStream` (backpressure); adapters yield neutral `text` / `activity` / `final` events and the service
enforces the deadline, an idle timeout and cancellation; the client is `fetch` + a streaming `TextDecoder` + a
pure WHATWG SSE parser + a protocol state machine, with deltas batched per animation frame. `timeToFirstTokenMs`
is renamed `timeToFirstTextMs` (first visible text, not token timing). Off by default (`LLM_STREAMING_ENABLED`).
