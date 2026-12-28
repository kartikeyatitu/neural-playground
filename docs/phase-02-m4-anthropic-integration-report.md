# Phase 02 · Milestone M4: Anthropic model integration

**Status:** M4A is merged as PR #19 (`1c13a0d`, 26 December 2026) and deployed, built on
`feature/anthropic-model-integration` from `main` at `d5df89c`. Real execution is **disabled in every deployed
environment**: no deployment sets `LLM_PROVIDER` or a key, and production answers "not available". No API key
exists, no spending limit was changed, and no model has been called. M4B (credentials and one authorized smoke
test) needs separate, explicit approval (§15).

## 1. What changed

| Area | Before (M3) | After (M4A) |
| --- | --- | --- |
| Provider | `provider: null` in production; only the test provider in tests | An Anthropic adapter over the official SDK, created only when `LLM_PROVIDER=anthropic` and a key are configured |
| Deadline | The provider call had a deadline; the upload did not | One request deadline covers upload, validation, provider call and normalization; the upload has its own deadline within it |
| Cancellation | A pre-aborted request could still start a provider call | A pre-aborted, or aborted-while-queued, request never reaches the provider |
| Errors | rejected / unavailable | rejected, auth, account (billing, spend limits), rate-limited, overloaded, unavailable, timeout, cancelled, invalid-response |
| Studio | Execution states existed; the server always said unavailable | Real non-streaming runs: Ready, Generating, Completed with actual usage and measured duration, rate limits told apart by source, Timed out, Provider unavailable, Cancel everywhere |
| Logs | Metadata | Metadata plus provider request id and provider-reported token counts |

What deployed users see is unchanged: no deployment sets `LLM_PROVIDER`, so the API still answers "not
available", and the Studio says "Execution unavailable".

## 2. Architecture

```mermaid
flowchart TD
  B["Prompt Studio (client)"] -->|"POST /api/llm/generate · JSON · HttpOnly cookie"| R["app/api/llm/generate/route.ts (wiring only)"]
  R --> P["createGenerateHandler: method → enablement + provider → origin → content type → session → rate limits"]
  P --> V["bounded body within the upload deadline → JSON → parseLlmRequest → checkPolicy → registry"]
  V --> L["concurrency lease (per access code, per instance)"]
  L --> S["LLM service: remaining budget, abort, timing, output validation, error mapping"]
  S --> I["LlmProvider interface"]
  I --> A["Anthropic adapter (lib/server/llm/providers/anthropic.ts)"]
  A --> M["toAnthropicRequest / fromAnthropicMessage (anthropic-mapping.ts)"]
  A --> K["@anthropic-ai/sdk 1.25.0 · maxRetries 0 · fixed base URL · logging off"]
  K -->|"HTTPS · key from server env"| X["Anthropic Messages API"]
  X --> K --> A -->|"neutral output"| S -->|"LlmResponse or safe LlmError · no-store"| B
```

Only two files know Anthropic exists: `anthropic.ts` (client, call, errors) and `anthropic-mapping.ts`
(request and response shapes). A boundary test enforces that only `lib/server/llm/providers/*` imports a
provider SDK. The Studio, the transport, the contract, the pipeline and the service are provider-neutral.

### 2.1 Request lifecycle and timing

```mermaid
sequenceDiagram
  participant B as Studio
  participant H as Pipeline
  participant S as Service
  participant A as Adapter + SDK
  participant X as Anthropic
  B->>H: POST (t = 0, deadline = 30 s)
  H->>H: guards, session, rate limits
  H->>H: read body (≤ min(10 s, time left))
  H->>H: validate, policy, lease
  H->>S: executeGeneration(budget = time left)
  S->>S: aborted already? → cancelled, no call
  S->>A: generate(signal, timeoutMs = budget)
  A->>X: messages.create(params, {signal, timeout, maxRetries: 0})
  X-->>A: Message (+ request-id)
  A-->>S: neutral output (validated)
  S-->>H: LlmResponse (measured totalMs)
  H-->>B: 200 JSON · log: ids, model, tokens, duration
```

### 2.2 Provider-neutral request transformation

```mermaid
flowchart LR
  subgraph Neutral["LlmRequest (application contract)"]
    m1["model: 'claude-haiku-5-5'"]
    s1["system?: string"]
    ms["messages: {role, content}[]"]
    st["settings.maxOutputTokens / effort?"]
    sp["temperature? topP? topK?"]
    str["stream: false"]
  end
  subgraph Anthropic["MessageCreateParamsNonStreaming"]
    am["model: registry id"]
    as["system (top-level)"]
    amsg["messages (same order and roles)"]
    amt["max_tokens"]
    aoc["output_config.effort (effective level, models with effort only)"]
    ast["stream: false"]
  end
  m1 --> am
  s1 --> as
  ms --> amsg
  st --> amt
  st --> aoc
  str --> ast
  sp -.->|"rejected by validation; never sent (no field exists under API 2026-10-21)"| X((omitted))
```

### 2.3 Response normalization

```mermaid
flowchart LR
  R["Anthropic Message (untrusted unknown)"] --> T{"type = message, role = assistant?"}
  T -->|no| E1["invalid-response"]
  T -->|yes| Mo{"model === requested id?"}
  Mo -->|no| E2["invalid-response: unexpected-model"]
  Mo -->|yes| C{"each content block"}
  C -->|text| J["join text"]
  C -->|thinking / redacted_thinking| H["skip: never shown"]
  C -->|anything else, e.g. tool_use| E3["invalid-response"]
  J --> SR["stop_reason → end / max-tokens / refusal / other"]
  SR --> U["usage → counts or null (never 0 by default)"]
  U --> ID["_request_id → providerRequestId"]
  ID --> SV["service: re-validate, add measured totalMs → LlmResponse"]
```

### 2.4 Timeout and cancellation

```mermaid
flowchart TD
  D["Request deadline: policy.requestTimeoutMs (default 30 s, ≤ 55 s)"] --> U["Upload deadline: min(LLM_UPLOAD_TIMEOUT_MS = 10 s, time left)"]
  U -->|stalled / slow| U1["408 timeout · stream cancelled · no lease · no provider call"]
  U --> G{"time left ≥ 1 s?"}
  G -->|no| G1["504 deadline-before-provider · no provider call"]
  G -->|yes| SV["Service: timer = time left; one AbortController"]
  C["Browser Cancel / disconnect → request.signal"] --> SV
  SV -->|"aborted before the call starts"| N["cancelled · provider never invoked"]
  SV -->|"signal + timeout"| SDK["SDK: fetch aborted → APIUserAbortError / APIConnectionTimeoutError"]
  SV -->|"deadline reached"| T["504 at the deadline even if the provider ignores the signal"]
  SDK --> L["lease released when the provider's work settles (bounded by lease expiry)"]
```

### 2.5 Authentication and execution

```mermaid
sequenceDiagram
  participant B as Browser
  participant S as /api/llm/session
  participant G as /api/llm/generate
  B->>S: GET → {executionAvailable, signedIn}
  Note over S: available = LLM_ENABLED && not preview && LLM_PROVIDER && key && session config
  B->>S: POST {code} (origin, JSON, ≤ 1 KB, 5/min per address)
  S-->>B: Set-Cookie np_llm_session (HttpOnly, SameSite=Strict, Path=/api/llm, 2 h)
  B->>G: POST request + cookie
  Note over G: verify signature, expiry, revocation on every request; then limits, validation, policy, lease
  G-->>B: response or safe error
```

### 2.6 Future providers

```mermaid
flowchart LR
  S["LLM service"] --> I["LlmProvider interface: generate(call) → unknown"]
  I --> A["anthropic.ts + anthropic-mapping.ts (M4)"]
  I -.-> O["openai.ts + openai-mapping.ts (future, not built)"]
  I -.-> G["gemini.ts + gemini-mapping.ts (future, not built)"]
  R["models.ts registry: provider field per model"] --> A
  R -.-> O
  R -.-> G
  E["env.ts: LLM_PROVIDER selects one; each provider has its own key variable"] --> W["runtime.ts resolveProvider"]
  W --> A
```

A new provider means one adapter pair, registry entries with `provider: "<id>"`, a key variable and a branch
in `parseProvider` / `resolveProvider`. Nothing in the Studio, contract, pipeline or service changes. None is
built: speculative adapters are out of scope.

## 3. SDK versus REST, and how the SDK is configured

An **SDK** (software development kit) is a library that wraps an HTTP API in typed functions. Calling
`fetch("https://api.anthropic.com/v1/messages", …)` directly would mean writing the URL, the `anthropic-version`
header, the authentication header, JSON serialization, response parsing, error-status handling and request-id
extraction yourself. The official SDK does all of that, and its TypeScript types describe the current API:
under API version 2026-10-21 `MessageCreateParamsNonStreaming` has **no** `temperature` field, so the
compiler itself stops us from sending a removed parameter.

We use the **official** SDK (not LangChain, the Vercel AI SDK or a generic client) because this milestone is
about learning the real integration, and because it is maintained with the API: typed errors per status,
`_request_id`, abort-signal support and per-request timeouts.

What we **turn off or avoid**, and why (`createAnthropicMessagesApi`):

```ts
const client = new Anthropic({
  apiKey,
  baseURL: ANTHROPIC_API_URL,      // fixed: ANTHROPIC_BASE_URL in the environment could send the key elsewhere
  maxRetries: 0,                   // the SDK retries twice by default; each attempt can be billed
  timeout: CLIENT_TIMEOUT_MS,      // backstop; every call passes the request's remaining deadline
  logLevel: "off",                 // otherwise ANTHROPIC_LOG=debug would log requests
  openTelemetry: false,            // spans can carry prompt and response content
  fetch: guardRequests(apiKey, options.fetch ?? ((input, init) => fetch(input, init))),
});
```

**The request guard (PR #19 review).** The SDK merges `ANTHROPIC_CUSTOM_HEADERS` from the environment into
every request, unconditionally, and those headers take precedence over the configured key. A test reproduced
an env-supplied `x-api-key` and `authorization` replacing ours, which could bill a different workspace. There
are two defences now:

- configuration refuses to enable Anthropic while `ANTHROPIC_CUSTOM_HEADERS` is set;
- `guardRequests` checks every outgoing request before any byte leaves the server. It must go to
  `https://api.anthropic.com/v1/messages`, carry exactly `Authorization: Bearer <our key>` (how the SDK sends
  the key), and carry no `x-api-key` or `anthropic-beta` header. Anything else is refused with nothing sent,
  and classified as `auth` (a deployment problem).

Passing `apiKey` explicitly also stops the SDK from reading `ANTHROPIC_AUTH_TOKEN` or a credentials profile
(the SDK documents this precedence). A test stubs `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN` and
`ANTHROPIC_LOG=debug` and verifies the request still goes to `https://api.anthropic.com/v1/messages` with our
key, and that nothing is logged. The other variables the SDK reads (`ANTHROPIC_PROFILE`, `ANTHROPIC_CONFIG_DIR`,
the federation and identity-token variables, `ANTHROPIC_ORGANIZATION_ID`, `ANTHROPIC_WORKSPACE_ID` and
`ANTHROPIC_SCOPE`) only matter when no explicit credential is passed, and the guard would refuse any
credential they produced.

Unused SDK features: streaming, tools, prompt caching, batches, files, beta headers, server-side fallbacks,
structured outputs, `countTokens`.

**Dependency.** `@anthropic-ai/sdk` 1.25.0, pinned exactly (the current stable release on npm, 22 December
2026). It brings `@opentelemetry/api`, `json-schema-to-ts`, `standardwebhooks` and an optional `zod` peer
(already in the tree through eslint). It supports Node 20+ and TypeScript 5+, and refuses to run in browsers
unless `dangerouslyAllowBrowser` is set (it is not).

## 4. Configuration and secrets

| Variable | Purpose | Default |
| --- | --- | --- |
| `LLM_ENABLED` | Kill switch; must be exactly `true` | off |
| `LLM_PROVIDER` | `anthropic` or empty. Empty: no provider, execution unavailable | empty |
| `ANTHROPIC_API_KEY` | Server-only key; checked for shape (20–512 printable characters) | none |
| `LLM_SESSION_KEYS`, `LLM_ACCESS_CODES`, `LLM_REVOKED_CODE_IDS`, `LLM_SESSIONS_VALID_AFTER` | Sessions and revocation (M3) | none |
| `LLM_REQUEST_TIMEOUT_MS` | One deadline for the whole request; ≤ 55 000 | 30 000 |
| `LLM_UPLOAD_TIMEOUT_MS` | Upload deadline within it (1 000–30 000) | 10 000 |
| `LLM_ALLOWED_MODELS`, `LLM_MAX_OUTPUT_TOKENS`, rate and concurrency limits | Policy (M1/M3) | see `.env.example` |

Rules, each enforced by code or a test:

- **Three keys to turn it on:** `LLM_ENABLED=true`, `LLM_PROVIDER=anthropic` and a key, plus complete session
  settings. An API key on its own enables nothing (`runtime.test.ts`).
- **Preview never executes:** `VERCEL_ENV=preview` disables execution whatever else is set (`env.test.ts`).
- **Fails closed:** a missing or malformed setting gives "misconfigured", execution off; problems name
  variables, never values. `ANTHROPIC_CUSTOM_HEADERS` must not be set.
- **Read at request time:** `readServerConfig()` runs per request; the SDK client is created on the first
  request that needs it, once per key (`resolveProvider`). Builds and unrelated routes never touch credentials.
- **Never public:** no `NEXT_PUBLIC_` variable exists (boundary test). Next.js inlines only `NEXT_PUBLIC_`
  variables that code references, so even a mistakenly created `NEXT_PUBLIC_ANTHROPIC_API_KEY` would not be
  bundled; still, never create one.
- **Never leaves the server:** the key is only in `ServerConfig.provider.apiKey` and the SDK client. It is not
  logged, not returned, not in the inspector, not in Git or Notion. The client-bundle scan finds no SDK code,
  no `api.anthropic.com`, no `ANTHROPIC_API_KEY` and no `x-api-key` in any client chunk.

## 5. The adapter

```ts
export function createAnthropicProvider(api: MessagesApi): LlmProvider {
  return {
    id: "anthropic",
    async generate(call) {
      const problem = checkCall(call);   // defence in depth: model, stream, cap, effort, sampling
      if (problem !== null) throw new ProviderError("rejected", `Refused before sending: ${problem}.`);
      let raw: unknown;
      try {
        raw = await api.create(toAnthropicRequest(call), { signal: call.signal, timeout: Math.max(1, Math.floor(call.timeoutMs)), maxRetries: 0 });
      } catch (error) {
        throw classifyAnthropicError(error);
      }
      const mapped = fromAnthropicMessage(raw, call.model.id);
      if (!mapped.ok) throw new ProviderError("invalid-response", `Invalid Messages API response: ${mapped.problem}.`, …);
      return mapped.output;
    },
  };
}
```

- **Dependency injection:** the adapter receives a `MessagesApi` (one method). Production passes the real
  client; tests pass a double that records calls, or the real SDK with a fake `fetch`. No test makes a network
  request; the pipeline tests stub global `fetch` to fail and assert it was never called.
- **It cannot bypass anything:** it only ever receives calls from the service, which only receives requests
  that passed authentication, rate limits, validation, policy and the lease. It takes the model id from the
  registry entry, never from user text, and has no way to set a base URL or endpoint.

### 5.1 Request transformation (`toAnthropicRequest`)

| Neutral | Anthropic | Notes |
| --- | --- | --- |
| `system` | top-level `system` | Not a message; omitted when absent |
| `messages[]` | `messages[]` | Same order and roles; alternation and "starts with user" were validated |
| `model` | `model` | From the registry entry (`claude-haiku-5-5` or `claude-sonnet-5-6`) |
| `settings.maxOutputTokens` | `max_tokens` | Already capped by policy and the model; includes thinking tokens |
| `settings.effort` (or the model default) | `output_config.effort` | Effective level, only for models with effort |
| `temperature` / `topP` / `topK` | — | Rejected by validation; the SDK type has no such field |
| — | `thinking` omitted | Both models use adaptive thinking by default; Sonnet 5.6 cannot disable it. Thinking text is omitted by default |

Why a neutral representation at all: the Studio, validation, policy, logs and tests speak one format; each
provider's quirks (top-level `system` versus a system message, `max_tokens` versus `max_output_tokens`, effort
placement, sampling rules) stay in one file per provider; and the browser never learns which SDK is used.

### 5.2 Response normalization (`fromAnthropicMessage`)

Supported blocks in this text-only milestone: `text` (joined in order). `thinking` and `redacted_thinking`
are skipped: their text is omitted by default and they carry signatures that must never be shown or replayed.
Anything else (for example `tool_use`) cannot come from a request with no tools, so the whole response is
rejected as invalid instead of silently dropped. No tool call is ever executed.

| Anthropic `stop_reason` | Contract | Why |
| --- | --- | --- |
| `end_turn` | `end` | Finished |
| `max_tokens` | `max-tokens` | Hit the cap (thinking counts toward it) |
| `refusal` | `refusal` | Declined by a safety classifier |
| `model_context_window_exceeded`, `stop_sequence`, `tool_use`, `pause_turn`, `schema_enforcement_failed`, null | `other` | Not expected for this request shape; not mislabelled |

**Four kinds of numbers, never confused:**

- **Provider-reported measurements:** `usage.input_tokens`, `output_tokens`, `cache_read_input_tokens` and
  `cache_creation_input_tokens`, copied exactly. Missing means `null`, shown as "—", never `0`.
- **Application-measured timings:** `timing.totalMs` measured by the server around the provider call (monotonic
  clock), and the browser's own round-trip time, each labelled with where it was measured.
- **Estimated costs:** not displayed. The registry keeps list prices only for the documented worst-case
  calculation; a cost display needs verified pricing and an "estimate" label (deferred).
- **Actual billed cost:** only Anthropic's console and invoices know it (cache pricing, discounts, taxes,
  partial work on cancelled requests).

## 6. Retries

The SDK retries connection errors, timeouts, 408, 409, 429 and 5xx twice by default, with exponential backoff
(0.5–8 s) and `Retry-After`. **We disable this (`maxRetries: 0`)** for M4: each attempt of a generation can be
billed, a retry after a timeout or cancellation may duplicate work the provider is still doing, and SDK
retries would extend past our deadline.

- **No unbounded retries, no fallbacks, no retry after cancellation**, no retry of a request whose outcome is
  uncertain (a timeout may have generated tokens).
- **Retry-After is honoured by passing it on:** a provider 429 becomes `provider-rate-limited` (HTTP 503) with
  `Retry-After` (bounded to 1–60 s), and the Studio says "Try again in N seconds". The user decides.
- **Future strategy (not built):** at most one retry, only for 429/529/connection errors that happened
  before any response, within the same request deadline, with full jitter, and never for timeouts.

Concepts: **exponential backoff** doubles the wait after each failure so a struggling service is not hammered;
**jitter** randomizes it so many clients do not retry in lockstep; **idempotency** means repeating a request
has the same effect as doing it once. Generation is not idempotent in cost: two attempts are two bills, and
the outputs differ, which is why LLM retries need care.

## 7. Errors

| Failure | SDK signal | Category | Client sees |
| --- | --- | --- | --- |
| Invalid request, unknown or unavailable model, too large | 400 / 404 / 413 / 422 | rejected | 502 `provider-rejected` |
| Invalid key, permission | 401 / 403 | auth | 502 `provider-unavailable`, not retryable, "not available for this deployment" |
| Billing, spend limit | 402; `error_code` ending `spend_limit_reached` (429 tier cap, 400 workspace limit) | account | same as auth |
| Provider rate limit | 429 | rate-limited | 503 `provider-rate-limited` + Retry-After |
| Overloaded | 529 | overloaded | 502 `provider-unavailable`, retryable |
| Server error, network failure | 5xx, `APIConnectionError` | unavailable | 502 `provider-unavailable`, retryable |
| Timeout | 408 / 504, `APIConnectionTimeoutError`, our deadline | timeout | 504 `timeout` |
| Cancelled | `APIUserAbortError`, client abort | cancelled | 499 (nobody reads it) |
| Wrong model, tool block, malformed | adapter checks | invalid-response | 502 `invalid-provider-response` |

Classification uses the SDK's typed classes and status codes, never message wording. The provider's message,
body and headers stay in `cause` on the server; the client only ever gets the service's fixed wording plus our
`requestId`. The provider request id is logged for diagnostics. Application rate limits (429 `rate-limited`,
"this server's request limit") are distinct from provider throttling (503 `provider-rate-limited`, "the model
provider is limiting requests").

## 8. M3 review corrections

**8.1 Already-cancelled requests.** `executeGeneration` returns a cancellation immediately when the caller's
signal is already aborted, and checks again inside the queued microtask just before calling the provider:

```ts
if (callerSignal.aborted) return notStarted("cancelled");
if (!(budgetMs > 0)) return notStarted("timeout");
…
const work = Promise.resolve().then(() => {
  if (controller.signal.aborted) throw new NotStartedError();   // aborted while queued
  invoked = true;
  return options.provider.generate({ …, signal: controller.signal, timeoutMs });
});
```

Regression tests assert the provider's call count is **0** for both cases and that no timer is left. They fail
on the previous code.

**8.2 One request deadline.** The deadline starts when the request arrives. The body reader races every read
against `min(uploadTimeoutMs, time left)` and the request's signal, and cancels the stream when either wins.
Less than 1 s left after validation means 504 without a provider call; otherwise the provider gets exactly the
time left (`ProviderCall.timeoutMs`), which the adapter passes as the SDK timeout. The deadline is bounded below
the route's `maxDuration` (55 of 60 s; a test keeps the two in step).

Three different timeouts:

- **Request deadline (ours):** the whole request's budget, upload to response. It decides what the user sees.
- **HTTP timeout:** a transport limit on one connection or call. Examples are the platform's `maxDuration`,
  Node's fetch timeouts, and the SDK `timeout`, which we set to the time left.
- **Provider execution timeout:** how long the provider itself works on a generation. We cannot see or set it
  directly; cancelling the HTTP request asks it to stop.

Tests cover a stalled body (408, stream cancelled, no lease, no call), a slow upload (the provider receives
22 000 ms of a 30 000 ms deadline after an 8 s upload and the response comes at 30 s overall), an aborted upload
(499, stream cancelled), a deadline before the provider (504, no call), and a deadline during the call (504,
lease released when the work settles).

**8.2a Canonical session signatures (found by a flaky CI run).** The M3 verifier compared decoded bytes.
The last base64url character of a 32-byte HMAC carries two unused bits, so four spellings of one signature
were accepted, and a test that "tampered" with the last character occasionally produced a valid token. This
could not forge a session, but it was imprecise. The verifier now compares the canonical text in constant
time. The tamper test changes a character that carries signature bits, and a new test proves a re-spelled
signature is rejected (it fails on the old verifier).

**8.3 Limits, honestly stated.**

- In-memory rate limits are **per server instance**, not global: Vercel can run several instances.
- Concurrency leases do **not** enforce global concurrency across instances.
- Cancelling **does not guarantee** that generation or billing stops immediately: the provider may have done
  (and will bill) work before it sees the disconnect.
- A lease expiring is **not** proof that the provider stopped; it only bounds how long we hold capacity.
- None of these is a spending cap. The hard cap must be the Anthropic workspace's spend limit (§15).
- **When distributed limiting is needed:** as soon as more than a handful of trusted testers have codes, or
  traffic can reach several instances at once. It would be a shared store such as Redis or Upstash with atomic
  token buckets, which needs approval.

## 9. Prompt Studio

| State | When | What it shows |
| --- | --- | --- |
| Execution unavailable | Server says no provider or disabled | Run validates locally and ends "Not sent" |
| Access required | Available, not signed in (or session expired) | Sign-in form; code never stored |
| Ready | Available and signed in | "Run sends this request to Claude Haiku 5.5. It is a real model call…" |
| Needs changes / Not sent | Local validation or limits fail / unavailable | Field errors / reason |
| Generating | Request in flight | Run disabled ("Running…"); Cancel next to Run and in the panel; billing note |
| Completed | 200 | Plain-text response, model id, stop reason, provider tokens, server and browser durations, Copy |
| Rate limited | 429, or 503 `busy` / `provider-rate-limited` | Says whose limit, and when to retry |
| Cancelled | Browser abort | "No response was received. The provider may still count work it did." |
| Request rejected | Other 4xx | Server message and field errors |
| Provider unavailable | 502 provider codes | Message; whether retrying can help |
| Timed out | 504 or 408 | Message; suggests a shorter prompt or lower cap |

"Validating" has no separate visible state: browser validation is synchronous (it shows as Needs changes or
nothing), and server validation is part of Generating.

- **Async state:** the reducer stays pure. A run gets an `id` and a snapshot of the exact request
  (`requestJson`, also the body sent). The `remote` action carries the run id and is ignored unless that run is
  still generating, so a late or duplicate answer can never attach to another run, even after Reset (ids keep
  counting). `inFlight` (a ref holding the `AbortController`) prevents duplicate submissions; Cancel and
  unmounting abort it.
- **Safe rendering:** model text is a React text child in a `<pre>`. React escapes it, and no Markdown or HTML
  is interpreted, so no dependency is needed and no injected markup can run.
- **Inspector:** Draft request, Submitted request, Response JSON and Execution details are separate tabs. Only
  application JSON is shown; no headers, cookies, codes or keys reach the browser.

## 10. Figma and UX handoff

The Figma file was not edited in this milestone. Figma refused the write: the Figma MCP tool-call limit on
the account's Starter plan had been reached (25 December 2026). The handoff below gives frame-by-frame
changes for a designer, or for a later session once the limit resets, with screenshots from the local
production build (`m4-shots/`, listed in §13). Execution states other than
unavailable, access required and ready were rendered by intercepting `/api/llm/*` in the browser with
server-shaped answers. The "completed" text reads `[test double: not a model response]` and its token counts
are "—". No screenshot contains a model response or a made-up metric.

Frame changes, using the existing tokens (`bg-canvas`, `bg-content`, `border-line`, `text-fg`, `text-muted`,
`accent`; status tones emerald, blue, amber, rose):

1. **Desktop — ready:** status "Ready" (emerald). The body says "Run sends this request to {model}. It is a
   real model call…".
2. **Desktop — generating:** status "Generating" (blue). Run shows "Running…" and is disabled; Cancel replaces
   Reset; a "Cancel request" secondary button sits in the Response body; one line on billing after
   cancellation.
3. **Desktop — completed:** header row "Model response from `claude-haiku-5-5`" with Copy at the right; the
   monospace response; Execution details lists Stop reason, Input tokens (cache note when reported), Output
   tokens ("Includes the model's thinking") and Duration ("Measured on the server; N ms in your browser"); a
   stale badge when the draft changed.
4. **Access required:** password field, Sign in, inline error.
5. **Rate limited:** headline names the source ("This server's request limit was reached" or "The model
   provider is limiting requests"), then "Try again in N seconds".
6. **Provider unavailable:** headline, server message, and whether retrying helps.
7. **Cancelled:** "No response was received", with the billing caveat.
8. **Timed out:** amber; advice to shorten the prompt or lower the cap.
9. **Tablet:** the same states in the two-column layout; settings in the drawer.
10. **Mobile:** Run switches to the Output tab; Cancel request is in the Output tab; states stack.

**Corrections to the original design:** the provider is **Anthropic** (not "OpenAI (proposed)"); temperature is
**disabled with the reason** "does not accept temperature, top P or top K, so they are never sent" (not 0.2);
effort is a select of the server-allowed levels with "Model default (medium)"; streaming is off ("later
milestone"); the inspector has four tabs.

## 11. Logging and observability

One JSON line per request (`event: "llm-api"`): `requestId`, `route`, `status`, `outcome` (for example `ok`,
`body-timeout`, `deadline-before-provider`, `caller-aborted-before-start`, `provider-rate-limited`),
`codeId`, `model`, `provider`, `providerRequestId`, `inputTokens`, `outputTokens`, cache counts and `durationMs`.
Never logged: keys, access codes, cookies, prompts, responses.

How this supports debugging:

- A user reports "request failed". Their `requestId` finds our log line, and its `providerRequestId` finds the
  call in Anthropic's console.
- Token counts per access code show who is spending.
- Outcome counts separate "users are too fast" from "the provider is throttling us" from "uploads are stalling".

No monitoring platform was added.

## 12. Tests

Totals: 2,271 tests in 128 files pass (2,225 on `main`).

| Suite | What it proves |
| --- | --- |
| `providers/anthropic-mapping.test.ts` (11) | System, history, model, cap and effort mapping; no sampling, thinking or tools sent; multiple text blocks; thinking hidden; stop reasons; usage present, partial and missing (null, not 0); unexpected model; tool and malformed blocks rejected |
| `providers/anthropic.test.ts` (9) | One call with the request's signal, remaining deadline and `maxRetries: 0`; refuses calls that bypassed validation before sending; every SDK error class and status classified; Retry-After bounds; real SDK with fake fetch: fixed URL, Bearer key, env overrides ignored, nothing logged; `ANTHROPIC_CUSTOM_HEADERS` cannot replace the key or add a beta header (nothing sent); the request guard's endpoint and header rules; one attempt on 429/500/529; cancellation and SDK timeout |
| `service.test.ts` | Zero provider calls for pre-aborted and queued-then-aborted requests; no budget means no call; remaining budget passed; every failure category's code, wording and retry advice; provider message never leaks |
| `execution.test.ts` | Stalled, slow and aborted uploads; deadline before and during the call; full pipeline with the real adapter and an SDK double: valid requests reach it once, and disabled, preview, unauthorized, cross-site, invalid and disallowed requests never do; overload, throttling, spend-limit and auth errors make one attempt; timeouts and cancellations start no further call and release capacity; global fetch never called |
| `env.test.ts`, `runtime.test.ts` | Explicit provider selection, key shape, no key in problems, `ANTHROPIC_CUSTOM_HEADERS` refused, preview disabled, deadline bound; lazy client creation per key without network |
| `http.test.ts` | Upload deadline, client abort, broken stream |
| `transport.test.ts`, `studio-state.test.ts` | Status mapping including timed-out, provider-unavailable and rate-limit source; run ids, snapshot, duplicate prevention, stale detection, announcements, idle statuses |
| `boundaries.test.ts` | SDK only under providers; routes thin; `maxDuration` equals the deadline bound; no `NEXT_PUBLIC_`; production resolves the provider from configuration |

Each M3 regression test (seven) fails when run against the previous code.

## 13. Verification

| Check | Result |
| --- | --- |
| `npm run test` | exit 0 · 2,271 tests, 128 files |
| `npm run typecheck` | exit 0 |
| `npm run lint` | exit 0 |
| `npm run snippets` | exit 0 · no generated changes |
| `npm run build` (scratch copy) | exit 0 · 47 static pages; `/api/llm/*` dynamic; Studio static |
| `git diff --check` | exit 0 |
| Client bundle scan | 0 client files contain `@anthropic-ai`, `anthropic-version`, `api.anthropic.com`, `ANTHROPIC_API_KEY`, `createAnthropic`, `x-api-key`, `MessageCreateParams`, `LLM_SESSION_KEYS`, `timingSafeEqual`, `np_llm_session`, `server-only` or `test-provider`; the SDK is in server chunks only |

**Local production servers.**

- **:3107 (default configuration):** status `{false,false}`; generate 503 `disabled`; GET 405.
- **:3108 (execution enabled with throwaway session credentials, `LLM_PROVIDER=anthropic`, a dummy key, and
  outbound traffic routed to a dead proxy):** status `{true,false}`, then sign-in, then `{true,true}`, with
  the cookie not readable by scripts. Run was never pressed there: **0** generate requests reached it, and no
  provider call was made.

**Browser QA (headless Chrome).** 88 of 88 checks pass:

- unavailable, Not sent and status-request-only at 1440, 834 and 390 px;
- access required, sign-in and Ready;
- generating with Run disabled, a duplicate click sending nothing, and Cancel reachable on every layout;
- completed with the stale badge, the submitted request excluding a later edit, Copy, and "—" for unreported
  values;
- every error state;
- no credentials on the page, no overflow and no console errors.

The M2 suite still passes, with two labels updated deliberately. Regression: 108 page loads clean, 36 links
200, unknown paths 404, GET generate 405. Keyboard: 19 Tab stops on desktop and 33 on mobile, all with focus
rings.

**JavaScript against `main` (`d5df89c`):** every existing route is unchanged; the Studio is +5.7 KB route JS (§13.1).

Screenshots (28) are in the local scratch directory `m4-shots/`. They are not committed, because they include
test-double states.

### 13.1 JavaScript

Both builds were served with `next start` and measured in headless Chrome at 1440 × 900 with the cache
disabled: once with all requests (total, gzip) and once with RSC prefetch blocked (route JS).

| Routes | `main` (`d5df89c`) | This branch |
| --- | --- | --- |
| All 35 existing routes | — | unchanged: route, total and gzip Δ below 0.01 KB |
| `/playground/prompt-studio` route JS | 506.5 KB | 512.2 KB (+5.7) |
| `/playground/prompt-studio` total / gzip | 520.4 / 156.2 KB | 526.0 / 157.6 KB (+5.6 / +1.4) |

The SDK adds nothing to the browser; the Studio grows by its new states and inspector tab.

## 14. Known limitations

- **No real call has been made.** Response shapes, the returned model id and error codes are verified against
  the docs and the SDK types, not against a live response. M4B's smoke test is the first real check.
- **Limits are instance-local** (§8.3). The workspace spend limit is the only hard cap.
- **Cancellation is best effort:** usage before the disconnect is billed, and whether Vercel propagates client
  disconnects to `request.signal` is unverified (the deadline is the guarantee).
- **Thinking counts toward `max_tokens`:** with a small cap the model can stop at `max-tokens` with little or
  no text; the Studio explains this.
- **Exact model match:** if Anthropic ever answered with a dated snapshot id for these aliases, responses would
  be rejected as invalid until the registry lists the mapping.
- **Spend-limit detection relies on `error_code` ending `spend_limit_reached`.** Any other account error is
  classified by status.
- **The Studio's local checks use the default policy.** A server with a stricter `LLM_ALLOWED_MODELS` or cap
  rejects on the server (shown as Request rejected).
- **Figma** was not edited: the Figma MCP tool-call limit was reached (§10).
- **Untested:** screen readers, Safari, Firefox and touch devices.

## 15. M4B activation requirements and runbook

> **Superseded for activation by `docs/phase-02-m4b-activation-report.md`**, which adds two pre-activation
> corrections (outbound requests refuse redirects; the Studio follows the server's published limits), the
> `LLM_ALLOWED_EFFORT` setting, verified pricing, and step-by-step setup. The requirements below still apply.

**Approval gate.** Every item must be verified and approved by the project owner before any key exists:

1. A **dedicated Anthropic workspace** for Neural Playground (not the default workspace).
2. A **workspace spend limit** set and confirmed in the Console, at a monthly amount you approve. Per the docs, at
   a workspace or organization limit you set, "requests return HTTP 400". The docs do not state the enforcement
   precision, so treat small overage as possible and set the limit below the most you are willing to spend.
3. **Workspace rate limits** set low (for example, requests and tokens per minute well under the tier) and
   approved.
4. **Approved models:** `claude-haiku-5-5` (default, economy). `claude-sonnet-5-6` only if approved; otherwise
   set `LLM_ALLOWED_MODELS=claude-haiku-5-5`.
5. **Small output cap** for the first runs, for example `LLM_MAX_OUTPUT_TOKENS=512`.
6. **Restricted access codes:** one per trusted person, with an expiry. Codes travel out of band; only their
   SHA-256 hashes go into the environment.
7. **Production-only credentials;** Preview has none (and `VERCEL_ENV=preview` refuses anyway).
8. The **kill switch and revocation procedures** below have been read and rehearsed.

**Vercel environment variables** (Production scope only; values never in Git, chat or Notion):

```text
LLM_ENABLED=true
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=<key from the dedicated workspace>            # Sensitive
LLM_SESSION_KEYS=k1:<32+ random bytes, base64url>               # Sensitive
LLM_ACCESS_CODES=<id>:<sha256 hex>:<expiry unix seconds>        # Sensitive
LLM_ALLOWED_MODELS=claude-haiku-5-5
LLM_MAX_OUTPUT_TOKENS=512
LLM_REQUESTS_PER_MINUTE=5
LLM_BURST=2
LLM_INSTANCE_REQUESTS_PER_MINUTE=20
```

Mark each secret as Sensitive in Vercel. Setting variables does not change a running deployment: redeploy
Production after any change.

**Verification (the one authorized smoke test):**

1. `GET /api/llm/session` returns `{"executionAvailable":true,"signedIn":false}`.
2. Sign in with one access code in the Studio. Status: Ready.
3. Run the default PostgreSQL example once on Haiku 5.5 with max output 512. Expect Completed with
   `claude-haiku-5-5`, provider-reported tokens, measured durations and a provider request id.
4. Confirm the log line (`event: "llm-api"`, outcome `ok`, tokens) in Vercel logs. Confirm the request and
   its usage in the Anthropic Console under the dedicated workspace.
5. Confirm a Preview deployment still reports `executionAvailable: false`.

**Kill switch (seconds to minutes):** set `LLM_ENABLED=false` (or remove `LLM_PROVIDER`) in Production and
redeploy. The API answers 503 `disabled`, and the Studio shows Execution unavailable.

**Rollback:** promote the previous Production deployment in Vercel (instant), then fix forward.

**Credential revocation:**

- **API key:** disable or delete the key in the Anthropic Console. This takes effect at Anthropic regardless of
  our deployment, and requests then fail as `auth`. Then replace `ANTHROPIC_API_KEY` and redeploy.
- **One access code:** add its id to `LLM_REVOKED_CODE_IDS` and redeploy. Its sessions are rejected on the next
  request.
- **All sessions:** set `LLM_SESSIONS_VALID_AFTER` to the current Unix time, or rotate `LLM_SESSION_KEYS`.

**Emergency order:** first revoke the key in the Anthropic Console (it stops spend at the source), then the
kill switch, then investigate with the request ids.

## 16. Recommended M5: streaming

- **Transport:** Server-Sent Events over `fetch` (a POST body and the cookie, unlike `EventSource`). The route
  returns a `ReadableStream` of `text/event-stream` with the contract's `start`, `delta`, `done` and `error`
  events.
- **Adapter:** `client.messages.stream(params, { signal, timeout })`. Map `content_block_delta` text deltas to
  `delta`, skip thinking deltas, and build the final `LlmResponse` from the SDK's final message (usage arrives
  at the end). The service owns the overall deadline plus the existing `streamIdleTimeoutMs`; the SDK's
  `streamIdleTimeout` is set to it.
- **Cancellation:** browser abort → `request.signal` → controller → SDK stream abort. The lease is released when
  the stream settles. Write errors end the stream with an `error` event.
- **Client:** an incremental SSE decoder in `lib/studio` (pure, tested with chunk boundaries), appending
  deltas to the generating run by id. Time to first token is measured on the server and labelled.
- **Not in M5:** tools, RAG, agents.

## 17. Concepts, with this code

- **Provider interface, adapter and strategy:** `LlmProvider` is the interface. `createAnthropicProvider`
  adapts the SDK to it (adapter), and `resolveProvider` picks the implementation from configuration
  (strategy). The service depends on the interface only.
- **Dependency injection:** `ExecutionDeps.provider`, `MessagesApi` and the SDK `fetch` option are passed in.
  This is why the whole pipeline is tested with real `Request` objects and no network.
- **Interfaces and generics in TypeScript:** `MessagesApi` is a one-method interface. `PromiseLike<unknown>`
  forces runtime validation of the response. `Record<string, LlmStopReason>` is a lookup table, and the
  discriminated unions (`RemoteOutcome`, `ExecutionResult`, `MappedResponse`) make each case explicit.
- **Async/await and promises:** `executeGeneration` races the work against an abort promise, because
  `Promise.race` decides which result we use but does not stop the loser. `settled` tracks real completion for
  the lease.
- **AbortController:** one controller per call, aborted by the deadline timer or the caller. Its signal goes to
  the SDK, which aborts `fetch`.
- **Request deadlines:** one budget spent by every stage; a remaining-time function, not a fixed timeout per stage.
- **Error normalization:** SDK classes become provider-neutral `ProviderError` kinds, then contract `LlmError`s
  with fixed wording.
- **Runtime validation:** the request (`parseLlmRequest`), the provider response (`fromAnthropicMessage`, then
  `normalizeProviderOutput`) and the browser's view of server answers (`responseOf`, `errorOf`) are all checked
  field by field.
- **Capability registry:** `models.ts` decides which controls the Studio shows, what validation accepts and
  what the adapter may send.
- **React async state:** a pure reducer with run ids and snapshots; refs for the in-flight controller; no global
  store.
- **Next.js client/server boundary:** `import "server-only"` on every server module. Only the route handlers
  (Node runtime, dynamic) import `lib/server`, and the SDK never reaches a client chunk.
- **Serverless limits:** per-instance memory, cold starts, `maxDuration`, best-effort disconnect handling.
- **Token accounting:** input, output (thinking included) and cache read/write, copied from the provider; null
  when missing.
- **LLM security:** secrets server-only; three-key activation; sessions; CSRF layers; bounded input; no tools
  executed; model output treated as untrusted text.

**How it carries into the planned projects** (not built in M4):

- **Resume Parser and Support Ticket Classifier:** the same pipeline with a fixed system prompt and Haiku; the
  response validation pattern extends to structured outputs (JSON schema) in a later module.
- **AI SQL Generator and AI Schema Mapper:** model output stays untrusted text. Generated SQL is never executed;
  any execution would need a read-only, sandboxed validator.
- **AI Code Reviewer and OpenAPI Specification Generator:** long inputs make the request deadline, the output
  cap and the token logging matter. Streaming (M5) improves the wait.
