# Phase 02 · Model Integration M3: Secure model execution backend

**Status:** merged as PR #17 (`68bc098`, 25 December 2026), built on `feature/secure-model-execution` from `main` at `b2a01c7`. Live in production with no provider wired, so execution is unavailable.

**Not enabled anywhere.** No provider SDK is installed, no external model API is called, and no API key exists. Production wiring has `provider: null`, so even `LLM_ENABLED=true` with complete configuration answers "not available".

## 1. Summary

M3 adds the server half of the architecture in `docs/model-integration-architecture.md`:

- validated server-only configuration;
- access codes and signed sessions;
- HTTP guards;
- per-code, per-instance and sign-in rate limits;
- concurrency leases;
- a provider interface;
- the LLM service, with a deadline, cancellation and output validation;
- a deterministic test provider, injected by tests only;
- `POST /api/llm/generate` and `/api/llm/session`.

The Prompt Studio now asks the server whether execution is available. In production the answer is no, so the Studio behaves exactly as in M2.

## 2. Structure

```text
app/api/llm/
  generate/route.ts      POST only; wires createGenerateHandler(productionDeps)
  session/route.ts       GET status, POST sign-in, DELETE sign-out
lib/llm/                 pure, shared with the browser (M1; contract gains 3 error codes)
lib/server/              every file starts with import "server-only"
  config/env.ts          parseServerConfig(env) / readServerConfig()
  auth/session.ts        access codes, signed session tokens, cookie helpers
  auth/handlers.ts       /api/llm/session handlers
  http/request.ts        bounded body, JSON, content type, origin, client key
  http/response.ts       uncacheable JSON, error → status map, Retry-After
  llm/provider.ts        LlmProvider interface, ProviderError
  llm/service.ts         executeGeneration: deadline, cancellation, output validation
  llm/execution.ts       createGenerateHandler: the guard pipeline
  llm/test-provider.ts   deterministic scenarios (tests only)
  limiter-store.ts       per-instance state for the pure limiters
  runtime.ts             production dependencies (provider: null)
lib/studio/transport.ts  browser client with injected fetch
.env.example             placeholder names only
```

The brief suggested more files (`origin.ts`, `errors.ts`, `authorization.ts`, `infrastructure/`). They were merged where splitting added nothing: one request-guards module, one response module, one session module.

## 3. Architecture

```mermaid
flowchart LR
  subgraph Browser
    PS["Prompt Studio"] --> TR["lib/studio/transport.ts"]
  end
  subgraph Server["Next.js Node.js function (one instance)"]
    RG["app/api/llm/generate/route.ts"] --> EX["execution.ts pipeline"]
    RS["app/api/llm/session/route.ts"] --> HD["auth/handlers.ts"]
    EX --> CFG["config/env.ts"]
    EX --> SES["auth/session.ts"]
    EX --> HTTP["http/request.ts, response.ts"]
    EX --> LIB["lib/llm: validate, policy, models"]
    EX --> LS["limiter-store.ts (instance memory)"]
    EX --> SV["llm/service.ts"]
    SV --> PI["LlmProvider interface"]
    PI -.-> TP["test-provider.ts (tests only)"]
    PI -.-> AN["Anthropic adapter (M4, not built)"]
  end
  TR -- "GET /api/llm/session" --> RS
  TR -- "POST /api/llm/generate (cookie)" --> RG
```

### Request sequence

```mermaid
sequenceDiagram
  autonumber
  participant B as Prompt Studio
  participant R as route.ts
  participant P as execution pipeline
  participant L as limiter store
  participant S as LLM service
  participant T as provider
  B->>R: POST /api/llm/generate (Origin, JSON, cookie)
  R->>P: handle(request)
  P->>P: method → kill switch → origin → content type → session
  P->>L: take("session", code), take("instance")
  P->>P: bounded body → JSON → parseLlmRequest → checkPolicy
  P->>L: acquire lease (per code, per instance)
  P->>S: executeGeneration(request, model, request.signal)
  S->>T: generate({request, model, effort, signal})
  alt answers before the deadline
    T-->>S: raw output
    S->>S: validate + normalize, measure duration
  else deadline or client abort
    S-->>P: timeout / cancelled (provider signal aborted)
  end
  S-->>P: result
  P-->>B: 200 {response} or {error} (no-store, X-Request-Id)
  T-->>S: settles (maybe later)
  S->>L: release lease (idempotent)
```

## 4. Components

### Configuration (`lib/server/config/env.ts`)

- **What it does.** One place turns environment variables into a typed `ServerConfig`, or explains why execution is off.
- **Defaults.**
  - Execution is on only if `LLM_ENABLED` is exactly `"true"`.
  - Missing or malformed security settings return `{ enabled: false, reason: "misconfigured", problems }`. It fails closed.
  - Problems name variables and never include their values.
  - `readServerConfig()` runs per request, so a build never needs credentials.
- **Policy.** Overrides are applied to `DEFAULT_POLICY`, then `validatePolicy` enforces the M1 ceilings.
  - Streaming is forced off.
  - The stream idle timeout follows the request deadline while streaming is off.
- **Excerpt:**

  ```ts
  export function parseServerConfig(env: Env): ConfigResult {
    if (env.LLM_ENABLED !== "true") return { enabled: false, reason: "disabled", problems: [] };
    ...
    return problems.length > 0 ? { enabled: false, reason: "misconfigured", problems } : { enabled: true, config };
  }
  ```

- **Concepts.**
  - Environment variables are process configuration. Only `NEXT_PUBLIC_*` are inlined into browser bundles, and none are used here.
  - `import "server-only"` makes a client import a build error.
  - Parsing at the boundary yields typed values.
- **Alternatives.** Zod would describe the schema declaratively, but is a dependency. Throwing at startup would break static builds.

### Access codes and sessions (`lib/server/auth/session.ts`)

- **Authentication versus authorization.**
  - Authentication: "who is this?", answered by the access code at sign-in.
  - Authorization: "may this request run?", answered on every request by verifying the session and re-checking revocation.
- **Codes.**
  - Stored only as SHA-256.
  - The submitted code is hashed and compared with `timingSafeEqual` against every configured hash, with no early exit.
  - Expired and revoked codes never match.
  - Length is bounded (16–128) before hashing.
- **Sessions.**
  - Format: `v1.<codeId>.<iat>.<exp>.<kid>.<hmac>`, HMAC-SHA256 over the first five fields.
  - The token is **signed**: it can't be changed without the key. It is **not encrypted**: anyone can read it, which is fine because it holds only ids and times. Encryption would be needed only for secret contents.
  - HMAC is a shared-key signature: the server signs and verifies with the same secret. Digital signatures (RSA, Ed25519) use a private key to sign and a public key to verify, which helps only when other parties verify. They don't here.
- **Revocation, re-checked on every request:**
  - remove the code, or list it in `LLM_REVOKED_CODE_IDS`;
  - set `LLM_SESSIONS_VALID_AFTER`;
  - remove a signing key from `LLM_SESSION_KEYS` (rotation: a new key goes first, and sessions signed by older listed keys still verify).
- **Cookie.** `np_llm_session` with `HttpOnly` (scripts can't read it), `SameSite=Strict`, `Path=/api/llm`, `Max-Age` equal to the TTL (default 2 h), and `Secure` over HTTPS. Nothing goes in localStorage.
- **Excerpt:**

  ```ts
  const expected = Buffer.from(sign(key.secret, parts.slice(0, 5).join(".")), "base64url");
  const given = Buffer.from(signature, "base64url");
  if (expected.length !== given.length || !timingSafeEqual(expected, given)) return { ok: false, reason: "bad-signature" };
  ```

- **Why browser-side authorization is insufficient.** Anything in the browser can be changed by its user. Only the server's check of a key the browser never sees can authorize.
- **Limitations.**
  - A code is a shared secret per person or group; there are no identities, audit trail or per-user quotas.
  - Revocation takes effect when configuration changes, which needs a redeploy or an environment change.
  - Sessions are stateless, so a single session cannot be revoked without revoking its code.

### HTTP guards (`lib/server/http/request.ts`)

- **Bounded body.**
  - `Content-Length` is used only to refuse early. The stream is read chunk by chunk, bytes are counted, and reading is cancelled past `maxBodyBytes` (default 131,072).
  - A missing or understated header can't cause more to be read.
  - UTF-8 is decoded with `fatal: true`.
- **Content type.** Only `application/json`, optionally with `charset=utf-8`. Anything else is 415.
- **Same origin.** `Origin` must equal the request's own origin or a configured one, and `Sec-Fetch-Site`, when present, must be `same-origin`. A missing `Origin` is refused.
- **CSRF.** CSRF tricks a browser into sending a cookie-authenticated request from another site. Three layers stop it here:
  - `SameSite=Strict`: the cookie is not sent cross-site.
  - The origin check.
  - JSON-only bodies, which an HTML form cannot produce.

### Rate limits and concurrency (`lib/server/limiter-store.ts`)

- **Reuse.** The M1 pure `take`, `acquire` and `release` are reused unchanged. The store keeps one bounded table per namespace: `session` (per access code), `instance` and `access` (sign-in per client address).
- **Configured values:**

  | Limit | Value | Units |
  | --- | --- | --- |
  | Per access code | 10 requests per minute, burst 3 | Token bucket: capacity 3, refill 10 per 60,000 ms, so one token per 6,000 ms |
  | Per instance | 60 requests per minute | Capacity 60, refill 60 per minute |
  | Sign-in | 5 attempts per minute per client address | Capacity 5 |
  | Concurrency | 1 in flight per access code, 8 per instance | Lease lifetime = request deadline (30,000 ms) + 5,000 ms |
  | Limiter memory | 1,000 tracked keys per table | Keys over 128 characters (64 for sign-in) refused |

  The repository and the architecture document both say 10 per minute; no "five per minute" request limit exists. Five is the sign-in attempt limit.
- **Strategies:**
  - **Fixed window:** count per calendar minute; allows bursts at window edges.
  - **Sliding window:** count over the last 60 s; smoother, and needs timestamps per request.
  - **Token bucket** (used here): capacity plus continuous refill; allows a small burst, then a steady rate, with one number per key.
- **Instance-local versus distributed.**
  - Vercel runs many function instances, and each has its own memory, so N instances allow N × the limit.
  - Instances start cold, and an evicted instance loses its counts.
  - A global limit needs a shared store such as Redis, or a platform rule such as a Vercel Firewall rate limit.
  - These limits are therefore best-effort abuse protection, not a spending cap. The spending cap must be the provider's workspace limit (M4 gate).
- **Concurrency.**
  - JavaScript runs one callback at a time, so each limiter read-modify-write completes atomically within an instance. No locks are needed.
  - Requests still interleave at every `await`. Without leases, two requests from one code could both pass the checks and run at once.
  - A lease is a semaphore permit with an expiry.
- **Excerpt:**

  ```ts
  // The lease is released when the provider's work has really ended, not when the response is sent:
  // after a timeout a provider that ignores cancellation still holds capacity, until its lease expires.
  void execution.settled.finally(() => deps.store.release(requestId));
  ```

### Provider interface (`lib/server/llm/provider.ts`)

```ts
export interface LlmProvider {
  readonly id: string;
  generate(call: ProviderCall): Promise<unknown>;
}
```

- **Patterns.**
  - **Adapter:** each vendor SDK is wrapped to fit this interface.
  - **Strategy:** the pipeline works with any implementation.
  - **Dependency injection:** the implementation is passed in (`ExecutionDeps.provider`) rather than imported.
- **Why decoupled.** Application code never imports an SDK, so M4 adds `providers/anthropic.ts` without touching the pipeline. Swapping providers changes one wiring line.
- **Why `unknown`.** Provider output is untrusted until validated. It is non-streaming only; streaming waits for M5.

### LLM service (`lib/server/llm/service.ts`)

- **Responsibilities.** It runs one call with a deadline and the caller's cancellation, validates output (`normalizeProviderOutput`), measures duration itself (provider timing claims are ignored), and maps failures to safe contract errors with a diagnostic for logs.
- **What it does not do.** No retries, no fallbacks, and no authorization or policy. Those happen once, in the pipeline, so there is no second path around them.
- **Timeout versus cancellation.**
  - `Promise.race` decides which promise's result we *use*, but it does not stop the loser.
  - The service therefore aborts an `AbortController` whose signal the provider receives. That stops a well-behaved provider's network work.
  - Separately, `result` settles at the deadline even if the provider ignores the signal, while `settled` tracks when the work really ends.
  - Timing out the HTTP response is therefore not the same as stopping the operation. The lease bridges the gap.

### Pipeline (`lib/server/llm/execution.ts`)

The order, and why:

| # | Step | Why here | Failure status |
| --- | --- | --- | --- |
| 1 | Method | Cheapest | 405 |
| 2 | Kill switch, configuration and provider | Disabled deployments reveal nothing else | 503 |
| 3 | Origin | Refuse cross-site before touching cookies | 403 |
| 4 | Content type | Blocks form-based CSRF | 415 |
| 5 | Session | No unauthenticated work beyond this point | 401 |
| 6 | Rate limits | Before reading the body, so floods don't buffer bodies | 429 |
| 7 | Body | Bounded | 413 / 400 |
| 8 | JSON and `parseLlmRequest` | | 400 |
| 9 | `checkPolicy` | | 400 |
| 10 | Lease | Last, so only valid requests hold capacity | 429 for the access code, 503 for the instance |
| 11 | Service | | 502 / 504 / 499 |

Rate tokens are spent even by invalid requests. That is deliberate, because invalid requests also cost work.

### Error contract

| Condition | Code | Status |
| --- | --- | --- |
| Invalid JSON, request, settings, model or limits | `invalid-request` (with `fields`) | 400 |
| No or invalid session | `unauthenticated` | 401 |
| Cross-site | `forbidden` | 403 |
| Wrong method | `invalid-request` | 405 (`Allow: POST`) |
| Body too large | `payload-too-large` | 413 |
| Not JSON | `unsupported-media-type` | 415 |
| Rate limit | `rate-limited` | 429 + `Retry-After` |
| Access code already running a request | `busy` | 429 |
| Instance at capacity | `busy` | 503 + `Retry-After` |
| Client disconnected | `cancelled` | 499 (non-standard "client closed request"; nobody reads it) |
| Disabled or misconfigured | `disabled` | 503 |
| Provider rejected, unavailable or invalid output | `provider-*` / `invalid-provider-response` | 502 |
| Deadline | `timeout` | 504 |
| Anything unexpected | `internal` | 500 |

- Bodies are `{ error: { code, message, retryable, retryAfterMs?, fields?, requestId } }`.
- Messages are fixed strings. No stack traces, exception text, configuration or prompts appear in responses.
- Logs are one JSON line per request: request id, route, status, outcome, code id, model and duration.
- **Concepts.**
  - Discriminated unions (`ExecutionResult`, `SessionCheck`, `RemoteOutcome`) make TypeScript check every case.
  - `ProviderError` is a custom class so `instanceof` can tell expected provider failures from anything else.

### Test provider (`lib/server/llm/test-provider.ts`)

- **Scenarios:** success (optional delay), provider error (rejected or unavailable), unexpected error, invalid response, ignores cancellation, hang.
- **How it's isolated.**
  - There is no network use.
  - Output starts with `[test provider output: not a model response]`.
  - It is injected only by tests. `lib/server/boundaries.test.ts` fails if a route or the production wiring mentions it.
  - No request field or environment variable can select it.

### Prompt Studio integration

- **Transport.** `lib/studio/transport.ts` uses an injected `fetch`. `planRun` validates locally, then sends only if the server reports `executionAvailable` and `signedIn`.
- **New states**, all within the existing design:

  | State | When |
  | --- | --- |
  | Submitting | Run is disabled and Cancel is shown |
  | Access required | A sign-in form for the access code |
  | Request rejected | The server refused the request |
  | Rate limited | Shows the retry time |
  | Cancelled | Nothing was received (non-streaming, so no partial output) |
  | Server unavailable | The request could not complete |
  | Completed | Shows the model, text, reported tokens, and server and browser latency |

- **Production.** The status says unavailable, so Run stays "Not sent" and no generate request is made (verified in the browser).
- **Figma updates needed.**
  - an "Access required" state with an access-code field;
  - "Rate limited" with a retry time;
  - Cancel replacing Reset while submitting;
  - a "Server unavailable" label (the existing Error frame);
  - "Cancelled" for non-streaming runs shows no partial output.

## 5. Security threat model

| Threat | Protection | Test |
| --- | --- | --- |
| Unauthenticated billable calls | Kill switch, provider wiring, session on every request | execution.test.ts guards |
| Stolen or leaked session | 2 h expiry, code revocation, valid-after time, key rotation | session.test.ts |
| Guessing codes | High-entropy codes, 5 attempts per minute per address, constant-time compare | handlers.test.ts |
| CSRF | SameSite=Strict, Origin and Sec-Fetch-Site, JSON only | http.test.ts, execution.test.ts |
| Oversized or slow bodies | Byte-counted stream read, early Content-Length refusal | http.test.ts, execution.test.ts |
| Hostile JSON (prototype keys, sparse arrays, huge objects) | Plain-object and own-key checks, bounded key scan, index loop | validate.test.ts |
| Unsupported parameters | Capability registry in validation; policy | execution.test.ts |
| Request floods and parallelism | Token buckets, leases, bounded tables | limits.test.ts, execution.test.ts |
| Leaked capacity | Release on settle, lease expiry | execution.test.ts |
| Hung or uncancellable provider | Deadline, abort signal, lease held until settle | service.test.ts, execution.test.ts |
| Untrusted provider output | normalizeProviderOutput | service.test.ts |
| Secret exposure | server-only, no NEXT_PUBLIC_, problems name variables only, metadata-only logs | env.test.ts, boundaries.test.ts, client-bundle grep |
| Test output mistaken for real output | Test provider never wired; output prefixed | boundaries.test.ts |

## 6. Deployment on Vercel

- **Instances.** Each request runs in a function instance; instances are created and reclaimed on demand. Module state (`limiter-store`) lives per instance and disappears on cold start.
- **Scaling.** Horizontal scaling multiplies instance-local limits. They protect against loops and accidents, not determined abuse or spend.
- **Timeouts.** The route's `maxDuration = 60` s exceeds the 30 s request deadline, so the platform does not cut the function before the service answers.
- **Disconnects.** The Next.js docs do not guarantee when `request.signal` aborts on client disconnect. The pipeline combines it with its own deadline and never relies on it alone.
- **Before M4 enables anything**, separate approval of:
  - a dedicated provider workspace with an enforced spending limit;
  - approved models (re-verified);
  - Production-only credentials;
  - distributed rate limiting if needed;
  - a rollout and emergency shutdown procedure. Shutdown means setting `LLM_ENABLED=false` or removing `LLM_SESSION_KEYS`; either takes effect on the next request after the environment updates.

## 7. Verification

| Command | Exit code |
| --- | --- |
| `npm run test` | 0 (2,225 tests in 125 files; +75 in M3) |
| `npm run typecheck` | 0 |
| `npm run lint` | 0 |
| `npm run snippets` | 0 (no generated changes) |
| `npm run build` | 0. `/api/llm/generate` and `/api/llm/session` are dynamic (ƒ); every page, including the Studio, stays static |
| `git diff --check` | 0 |

**Further checks:**

- **Client bundles.** 0 files in `.next/static` contain `LLM_SESSION_KEYS`, `LLM_ACCESS_CODES`, `timingSafeEqual`, `createHmac`, `np_llm_session`, `readServerConfig`, `test-provider` or `server-only`.
- **API, on local production servers:**

  | Server | Status endpoint | Generate | Sign-in | GET generate | Log outcome |
  | --- | --- | --- | --- | --- | --- |
  | Default (disabled) | `{"executionAvailable":false,"signedIn":false}` | 503 `disabled` | 503 | 405 | — |
  | `LLM_ENABLED=true`, complete throwaway credentials | `{"executionAvailable":false,"signedIn":false}` | 503 | 503 | 405 | `no-provider` |

  All responses are `no-store` with `X-Request-Id`.
- **Browser.**
  - The Studio makes one API request (`GET /api/llm/session`); Run makes none. `document.cookie` is empty and storage is empty.
  - The M2 suite at 1440, 834 and 390 px: no overflow, no console errors, no touch target under 40 px, all interactions pass, every Tab stop shows a focus ring (19 on desktop, 33 on mobile), reduced motion 0.
- **Regression.**
  - 108 page loads with no problems; 36 links return 200.
  - Unknown paths return 404.
  - `GET /api/llm/generate` now returns 405, since the route exists and accepts only POST.

### JavaScript

The method is the same as earlier milestones: `main` (`b2a01c7`) against this branch, Chrome with the cache disabled, decoded KB, "route" with prefetch blocked.

| Route | Route JS | Total incl. prefetch | gzip total |
| --- | --- | --- | --- |
| `/`, `/learn` | 461.4 → 461.4 | 475.3 → 475.3 | 142.7 → 142.7 |
| `/learn/prompting-techniques` | 475.3 → 475.3 | 650.6 → 650.6 | 198.6 → 198.6 |
| All 35 existing routes | unchanged (max Δ 0.00) | unchanged | unchanged |
| `/playground/prompt-studio` | 498.8 → 506.5 | 512.7 → 520.4 | 153.4 → 156.2 |

The Studio's +7.7 KB is the transport, the new states and the sign-in form. Server code adds nothing to any client bundle.

### Screenshots

The production state looks as it did in M2, by design. Captures at 1440, 834 and 390 px are in the session scratchpad (`m3-shots/`); they are local QA artefacts and are not committed.

### PR #17 review fixes

| Finding (Vercel Agent) | Fix | Regression test |
| --- | --- | --- |
| Cancelling after the response headers but during the body download showed "Server unavailable" | `sendGenerate` returns "cancelled" whenever the signal has aborted, including during the body read | transport.test.ts "…while the body is downloading" fails without the fix |
| A slow upload backdated the concurrency lease, so it could expire while the provider was running and let a second request start | The lease is acquired with the current time, not the time before the body was read | execution.test.ts "…a slow upload cannot backdate it" fails without the fix |

## 8. Known limitations and risks

- Instance-local limits are not global. Distributed limits need approval of a shared store.
- Access codes are a temporary mechanism: no accounts, no per-user audit, and revocation depends on configuration updates.
- `request.signal` disconnect behaviour on Vercel is unverified; the deadline is the guarantee.
- A provider that ignores cancellation keeps working until its lease expires (deadline + 5 s). Its answer is discarded, but any cost it incurs is not prevented. M4 adapters must pass the signal to the SDK.
- The client key for sign-in limits trusts `x-forwarded-for`, which Vercel sets. Elsewhere it can be spoofed, so it only throttles and never authorizes.
- No retries yet: `maxProviderRetries` is honoured from M4, inside the same deadline.
- The 499 status is non-standard; clients never see it.
- Reading the body has no deadline of its own: a very slow upload is bounded only by the platform's `maxDuration` (60 s). The rate limit and the lease (taken after the body) keep it from consuming model capacity.
- Untested: real provider behaviour, Vercel cold starts and multi-instance behaviour, screen readers, Safari, Firefox and touch devices.

## 9. Next milestone

M4, after approval: the Anthropic adapter behind `LlmProvider`, wired in `lib/server/runtime.ts`. It depends on the approval gate above and on approval of the `@anthropic-ai/sdk` dependency.
