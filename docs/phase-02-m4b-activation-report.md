# Phase 02 · M4B: Controlled real model activation

**Status (2026-12-28): complete.** M4B activated real execution once, ran the first controlled
experiment, and returned Production to disabled.

- **Pre-activation corrections:** merged as PR #21 (`f9707dc`) and live.
- **Setup:** the owner completed the manual setup in §6:
  - a dedicated workspace with $5 of credits, auto-recharge off and a $1 monthly spend limit;
  - Haiku 5.5 rate limits;
  - a new key in that workspace, with the previously exposed key revoked;
  - 14 Production-only variables.
- **Activation:** on `dpl_6dtM5BpTo3zBFdRMada7Vh5TiDA9` (from 10:47 UTC), after all non-billable checks
  passed (§7).
- **Requests:** the owner reports **two intentional requests** to Claude Haiku 5.5. The approval covered
  one controlled run; the results below are from the first. The second request's values were not
  reported.
- **Shutdown:** `LLM_ENABLED=false` with session invalidation, redeployed as
  `dpl_2WecvjVWZNQmcCHHhfyRghhhTvgz` (live from 11:15:30 UTC). The disabled-mode checks pass (§7).

Related documents:

- M4A adapter and the original runbook: `docs/phase-02-m4-anthropic-integration-report.md` (§15).
- Design and live-execution gate: `docs/model-integration-architecture.md` (§8).

## 1. Pre-activation corrections

### 1.1 Outbound requests refuse redirects

**Defect.** The M4A request guard (`guardRequests` in `lib/server/llm/providers/anthropic.ts`) checked the
URL, the Bearer key, and the absence of other credentials and beta headers. It then passed the SDK's
fetch options through unchanged. Neither the SDK nor the guard set `redirect`, so `fetch` used its
default, `"follow"`. A 3xx answer would have sent a second request to a URL the guard never checked:

- **Same origin:** the second request carries the prompt and the Bearer key. A control test shows Node's
  `fetch` does this.
- **Another origin:** the second request carries the prompt. Node's `fetch` drops `Authorization` on a
  cross-origin redirect, and that was the only protection for the key.

**Fix.** The guard forces `redirect: "error"`. A redirect fails the call, the SDK reports a connection
error (classified `unavailable`), and no second request is made.

```ts
return inner(input, { ...init, redirect: "error" });
```

**Tests** (`anthropic.test.ts`, "Anthropic request guard and redirects"). They use Node's real `fetch`
against loopback servers on 127.0.0.1, so nothing leaves the machine, and count every request each
server receives:

- The guard always sends `redirect: "error"`, whatever the caller asked for.
- 301, 302, 303, 307 and 308 to another origin: exactly one request; the target receives nothing.
- A same-origin redirect to another path: exactly one request.
- Control: plain `fetch` follows the redirect and re-sends the Bearer key.

The first two tests fail on the previous code.

### 1.2 The Prompt Studio follows the server's published limits

**Defect.** The Studio checked drafts against the built-in `DEFAULT_POLICY`:

- both models;
- effort low, medium and high;
- up to 2,048 output tokens, with the example draft at 1,024.

Under the proposed M4B configuration (Haiku only, effort low, 512 tokens), the Studio offered settings
the server rejects. Its first Run would have failed with "outside the server limits".

**Server.**

- `GET /api/llm/session` adds `limits`, but only while execution is available. It holds the allowed
  models, the default model, the allowed effort levels, the output cap and the input sizes.
- Nothing secret, nothing about throttling. Rate, burst, concurrency and deadlines are not published.
- While execution is off or misconfigured, `limits` is `null`.

```ts
const status: SessionStatus = { executionAvailable: available, signedIn: available && signedIn, limits: available && loaded.enabled ? executionLimits(loaded.config.policy) : null };
```

**New setting: `LLM_ALLOWED_EFFORT`.**

- It narrows the effort levels, for example to `low`. Before this, the allowed levels were fixed at low,
  medium and high.
- An unknown level is a configuration problem, so execution stays off.
- `validatePolicy` now refuses an empty effort list.

**Studio** (`lib/studio`, pure and tested).

1. `parseExecutionLimits` checks the published limits field by field:
   - every model must be in this build's registry;
   - every effort level must be known;
   - every size must be a positive whole number;
   - the result must be a valid policy.

   An "available" status without valid limits is treated as unavailable.
2. `studioPolicy(execution)` is the server's limits once published. Until then it is the default policy,
   and Model settings labels it "Studio defaults while execution is unavailable".
3. When limits arrive or change, `fitDraftToLimits` fits the draft:
   - a disallowed model becomes the server's default model;
   - effort becomes the lowest allowed level when the current choice, or the model default, is not allowed;
   - an output cap above the limit is lowered;
   - messages are never edited.

   A visible notice in Model settings and an announcement say what changed, for example "Adjusted to this
   server's limits: effort low, maximum output 512 tokens."
4. A run in flight, or already sent, keeps exactly what it sent. The Submitted request tab still shows
   it, marked "the draft has changed since".
5. After a `rejected` or `unavailable` outcome, the Studio fetches the status again, so a policy change at
   a redeploy updates the settings offered. Nothing is resent automatically.
6. "Model default (medium)" is offered only when the model's default level is allowed.

The server remains the authority: every request is checked against its full policy. The integration test
`lib/server/llm/studio-limits.test.ts` drives the Studio's own transport, reducer and run plan through the
real session and generate handlers under the M4B configuration, with the test provider. It shows two
things:

- The fitted draft produces exactly one provider call, with Haiku 5.5, effort low and 512 tokens.
- Sonnet, 1,024 tokens, an omitted effort (Haiku's default, medium) and `high` are each refused with
  400 and the matching field, without calling the provider.

## 2. Verification

| Check | Result |
| --- | --- |
| `npm run test` | 2,297 tests in 129 files pass (2,271 on `main`) |
| `npm run typecheck`, `npm run lint`, `git diff --check` | Pass |
| `npm run snippets` | No changes |
| `npm run build` (scratch copy) | Pass. `/playground/prompt-studio` static; `/api/llm/*` dynamic |
| Client bundles | 0 files contain the SDK, `guardRequests`, `sk-ant-` or a secret variable name |
| New tests on the old code | The redirect tests fail on the previous guard |

**Browser QA: 44 of 44 checks pass.** Two local production servers ran at 1440, 834 and 390 px:

- **Default configuration:** execution unavailable, Studio defaults labelled as such, only the status
  request made.
- **Enabled configuration:** the M4B limits, a throwaway session key and access code, and a dummy
  provider key with outbound HTTP sent to a dead proxy. Run was never pressed. The Studio showed:
  - only Claude Haiku 5.5;
  - only `low` effort, with no "Model default" option;
  - 512 output tokens;
  - the visible adjustment notice;
  - a draft request carrying `low` and 512;
  - Ready after sign-in, with the settings unchanged;
  - no generate request, no readable cookie, no overflow and no console errors.
- **Policy change after a run (intercepted, test data):** the server rejects the run and then publishes a
  256 cap. Results:
  - the run stays "Request rejected", with no automatic retry;
  - the Submitted request tab still shows 512, marked as differing from the draft;
  - the draft is refitted to 256 with a visible notice.

## 3. Pricing, billing and cost

Verified against the official docs on 2026-12-27 (`platform.claude.com/docs`: pricing, models overview,
rate limits, workspaces, effort).

- **Claude Haiku 5.5** (`claude-haiku-5-5`):
  - current; retirement "not sooner than October 7, 2027";
  - 1M context, 128K maximum output;
  - effort `low` to `max`, default `medium`, set in `output_config.effort`.
- **Price per million tokens:** $0.10 input and $0.50 output for prompts up to 100,000 tokens; $0.50 and
  $2.50 above that.
- **Billing:**
  - The API is prepaid. "The Claude API has no free tier or self-serve trial, and new accounts don't
    include free credits."
  - The minimum credit purchase is $5.
  - Max, Ultra and Team plans include monthly API credits that can be claimed. A Pro subscription does
    not fund the API.
- **Thinking:** thinking "counts toward `max_tokens`". The pricing page does not say explicitly how
  thinking tokens are billed. Estimates here assume the worst case: every output token, thinking
  included, is billed at the output price.
- **First experiment, estimated:** about 100 input tokens (under 200 even allowing for the tokenizer) and
  at most 512 output tokens. 200 × $0.10/M + 512 × $0.50/M ≈ **$0.0003**. This is an estimate. The
  billed amount is what the Console reports.
- **Worst case per request** under the M4B limits:
  - 20,000 input characters (at most about 20,000 tokens) plus 512 output tokens ≈ $0.0023;
  - at the instance limit of 20 requests per minute, about $2.70 per hour per server instance.
  - The application's limits are per instance, so they are not a spending guarantee (§9). The workspace
    rate and spend limits are the backstop.

## 4. Proposed configuration

### 4.1 Anthropic (subject to the owner's separate approval)

| Setting | Proposed |
| --- | --- |
| Workspace | A dedicated workspace named "Neural Playground", not the default workspace |
| Credits | A one-time $5 purchase, with automatic recharge (auto-reload) **off** |
| Workspace monthly spend limit | **$1** |
| Workspace rate limits, Claude Haiku 5.5 | 5 requests per minute; 20,000 input tokens per minute; 4,000 output tokens per minute. If the Console does not accept these values, use the lowest values it allows and record them here. |
| API key | One key in that workspace, used only for Production |

**What a spend limit does.**

- At a limit the organization or workspace sets, requests return HTTP 400 ("You have reached your
  specified workspace API usage limits").
- At the usage tier's own monthly cap, requests return 429 with `enforced_spend_limit_reached`.
- The docs say limits "are intended to reduce unintentional overspend". They do not state how precisely
  spending is enforced, so treat a small overrun as possible.
- A limit is not a hard cap. The credit balance, with auto-reload off, bounds total exposure.

### 4.2 Vercel (Production only)

Names, formats and bounds checked against `lib/server/config/env.ts`. Settings not listed keep their
defaults, which include a 30 s request deadline and 5 sign-in attempts per minute.

| Variable | Value | Sensitive |
| --- | --- | --- |
| `LLM_ENABLED` | `false` until activation is approved, then `true` | No |
| `LLM_PROVIDER` | `anthropic` | No |
| `ANTHROPIC_API_KEY` | The key from the Neural Playground workspace | **Yes** |
| `LLM_SESSION_KEYS` | `k1:<32 random bytes, base64url>` | **Yes** |
| `LLM_ACCESS_CODES` | `owner:<sha256 hex of the code>:<expiry, Unix seconds, 7 days ahead>` | **Yes** |
| `LLM_ALLOWED_MODELS` | `claude-haiku-5-5` | No |
| `LLM_ALLOWED_EFFORT` | `low` | No |
| `LLM_MAX_OUTPUT_TOKENS` | `512` | No |
| `LLM_REQUESTS_PER_MINUTE` | `5` | No |
| `LLM_BURST` | `2` | No |
| `LLM_MAX_CONCURRENT_PER_SESSION` | `1` | No |
| `LLM_MAX_CONCURRENT_PER_INSTANCE` | `2` | No |
| `LLM_INSTANCE_REQUESTS_PER_MINUTE` | `20` | No |
| `LLM_SESSION_TTL_SECONDS` | `7200` (2 hours, the default) | No |

Preview and Development get none of these. A Preview deployment also refuses on its own
(`VERCEL_ENV=preview`).

## 5. Accounts, credentials and who does what

| Item | Who | Notes |
| --- | --- | --- |
| Anthropic Console organization (`platform.claude.com`) | Owner, as organization admin | Only admins can create workspaces |
| Credits, spend limit, rate limits, API key | Owner | No agent has Console access; none should |
| Vercel environment variables | Owner, in the dashboard | The Vercel connector used in this session cannot see this project, and the Vercel CLI is not installed |
| Session key and access code | Owner, in their own terminal | Generated locally (§6.3); the values never enter a chat, a commit or Notion |
| Code changes, tests, docs, PR | Agent | No merge without independent review |
| Activation and the one experiment | Owner approves; owner signs in; agent verifies | One Run, no automatic retry |

## 6. Manual setup

Do these only after this PR is merged and the budget is approved. Never paste a key or an access code into
a chat, an issue, a commit, Notion or a screenshot.

### 6.1 Anthropic Console

1. Sign in at `platform.claude.com` as an organization admin.
2. **Workspace:** Settings → Workspaces (`/settings/workspaces`) → **Create workspace**. Name it
   `Neural Playground`, pick a color, then confirm.
3. **Credits:** Billing (`/spending/billing`) → buy **$5** of credits. Confirm automatic recharge
   (auto-reload) is **off**.
   - If a Max, Ultra or Team plan includes monthly API credits, claim those instead, and record which
     you used.
4. **Spend limit:** Spend limits (`/spending/spend-limits`) → Workspace limits → Neural Playground →
   **Set limit** → **$1** per month. Reload the page and check it shows $1.
5. **Rate limits:** Rate limits (`/spending/rate-limits`) → choose the Neural Playground workspace →
   **Edit** next to Claude Haiku 5.5 → enter the values in §4.1.
6. **API key:** API keys → **Create key**. Select the **Neural Playground** workspace, name it
   `neural-playground-production`, then create it.
   - Copy it once, straight into §6.2 step 3. Do not save it anywhere else.
   - Check the key's workspace column says Neural Playground.

### 6.2 Vercel

1. Open the `neural-playground` project → Settings → Environment Variables.
2. Add each variable in §4.2:
   - environment **Production** only, with Preview and Development unticked;
   - **Sensitive** on for the three secrets;
   - `LLM_ENABLED=false` for now.
3. Paste the API key directly from the Console into `ANTHROPIC_API_KEY`.
4. Settings → Deployment Protection: check that Vercel Authentication (Standard Protection or stronger)
   covers deployment URLs (see §7, older deployments).
5. Deployments → the current Production deployment → ⋯ → **Redeploy**. Environment variables are fixed
   into a deployment when it is created, so nothing changes until a new deployment exists.

### 6.3 Session key and access code

Run this in your own terminal, **not** inside Claude Code, so the output never reaches the conversation:

```bash
node -e 'const c=require("crypto");const code=c.randomBytes(24).toString("base64url");const exp=Math.floor(Date.now()/1e3)+7*86400;console.log("ACCESS CODE (password manager only):",code);console.log("LLM_SESSION_KEYS=k1:"+c.randomBytes(32).toString("base64url"));console.log("LLM_ACCESS_CODES=owner:"+c.createHash("sha256").update(code,"utf8").digest("hex")+":"+exp)'
```

- Put the two variable values into Vercel.
- Keep the access code only in your password manager, then clear the terminal.
- The server stores only the hash. A leaked environment would not reveal the code.

### 6.4 Checks before activation (with `LLM_ENABLED=false`)

1. `GET /api/llm/session` on Production still returns
   `{"executionAvailable":false,"signedIn":false,"limits":null}`.
2. A Preview deployment returns the same.
3. In Vercel, the variable list shows each name with Production only, and the three secrets as Sensitive.

While `LLM_ENABLED` is off, the server does not parse the other settings. A malformed value is only found
at activation. It fails closed: the status stays unavailable and nothing is sent. The generator in §6.3
produces the expected formats.

## 7. Activation and shutdown

**Activation (only after explicit approval):**

1. Set `LLM_ENABLED=true` and redeploy.
2. `GET /api/llm/session` returns `executionAvailable: true` with the published `limits` (Haiku 5.5,
   `low`, 512).
3. An unauthenticated `POST /api/llm/generate` returns 401, and the provider is not called.
4. Open the Studio. It shows Access required, then Ready after the owner signs in.
   - Nothing runs on page load or sign-in.
5. Exactly one Run of the experiment in §8. If anything fails, stop and report; never retry automatically.

**Shutdown after the experiment** (performed on 2026-12-28; see "Shutdown verification" below):

1. Set `LLM_ENABLED=false` and redeploy. The API answers 503 `disabled`, and the Studio shows Execution
   unavailable.
2. Set `LLM_SESSIONS_VALID_AFTER` to the current Unix time, which invalidates every session.
3. Add `owner` to `LLM_REVOKED_CODE_IDS`, or let the 7-day expiry lapse.

**Older deployment URLs.** Each deployment keeps the variables it was built with. The deployment created
with `LLM_ENABLED=true` keeps execution on at its own unique URL, even after a newer deployment turns it
off. Close it in one of two ways:

- delete that deployment; or
- confirm Deployment Protection covers it, and rely on access codes and session invalidation.

**Shutdown verification (2026-12-28, 11:15 UTC):** the owner set `LLM_ENABLED=false`, configured
session invalidation and redeployed. On `dpl_2WecvjVWZNQmcCHHhfyRghhhTvgz`:

- `GET /api/llm/session` returns `{"executionAvailable":false,"signedIn":false,"limits":null}`,
  `no-store`.
- Generate and sign-in return 503 `disabled`, and GET generate returns 405.
- The `git-main` and project aliases redirect to Vercel sign-in.
- The pages return 200, and unknown paths return 404.

Session invalidation cannot be observed from outside while execution is off, because the server does not
read the session settings then. It takes effect if execution is ever enabled again. Still to do by the
owner:

- delete the activated deployment `dpl_6dtM5…`, or confirm its protection;
- optionally, disable the API key until the next approved use.

**Emergency order:**

1. Disable or delete the API key in the Anthropic Console. This stops spend at the source for every
   deployment, old ones included.
2. Turn the kill switch off and redeploy.
3. Invalidate sessions.
4. Investigate with the request ids in the `llm-api` log lines.

## 8. First experiment (2026-12-28)

**Setup:**

- Activated deployment: `dpl_6dtM5BpTo3zBFdRMada7Vh5TiDA9`, built from `main` at `be7f456` with
  `LLM_ENABLED=true`. It first served Production at 10:47 UTC.
- Before the run, every non-billable check passed (§7). The owner signed in in the Studio and pressed
  Run once.

**Inputs:**

- **System:** "You are a PostgreSQL expert. Generate only read-only SQL."
- **User:** "Schema: employees(id, name, department, salary). Generate a query to retrieve the names and
  IDs of employees in Engineering. Return only the SQL query."
- **Settings:** `claude-haiku-5-5`, effort `low`, at most 512 output tokens, no streaming.

**Results**, as shown in the Studio's Response panel and Execution details, and reported by the owner:

| Field | Value | Source |
| --- | --- | --- |
| Status | Completed | Server response (HTTP 200) |
| Model | `claude-haiku-5-5`, requested and returned | The provider's `model` field. The server rejects any other model (`unexpected-model`). |
| Input tokens | 85 | Provider-reported `usage.input_tokens` |
| Output tokens | 27 | Provider-reported `usage.output_tokens` |
| Stop reason | Finished (end of turn) | Provider `stop_reason: end_turn` |
| Server duration | 605 ms | Measured on the server, around the provider call |
| Browser duration | 988 ms | Measured in the browser, network included |
| Effort, output cap | `low`, 512 | The request as built from the published limits |

**Response:**

```sql
SELECT id, name FROM employees WHERE department = 'Engineering';
```

The SQL was not run against any database. It is read-only, and it returns only the requested columns.

**Cross-checks:**

- **Model:** the requested and returned model are the same. Automatic fallbacks are off, and any other
  model is refused.
- **Output cap:** 27 output tokens, well under the 512 cap, with stop reason `end_turn`. The cap was not
  reached.
- **One attempt:** one Run; SDK retries are off (`maxRetries: 0`); the Studio sends one request at a time
  and never resends. Before the run, every generate request in the checks had no session or came from
  another site, so it was refused before the provider.
- **Latency:** the browser figure (988 ms) is higher than the server figure (605 ms). The 383 ms
  difference is network and TLS to Vercel, platform routing and the response transfer.
- **Cost (estimated):** at list price, 85 × $0.10/M + 27 × $0.50/M ≈ **$0.000022**, about 0.002 cents.
  This is not the billed amount. The Console shows actual billing, which can include rounding and tax.
  The earlier estimate assumed at most about 200 input tokens and the full 512 output tokens.
- **To be confirmed by the owner:**
  - the Anthropic Console usage for the Neural Playground workspace (requests and tokens);
  - the Vercel `llm-api` log line (`outcome: "ok"`, 85 and 27 tokens, the provider request id);
  - the provider request id and the Submitted request tab, which were not part of the reported values.

  No agent in this project has access to the Console, the Vercel logs or the owner's browser.

## 9. Known limitations

- **Application limits are per server instance.** Rate limits, burst and concurrency are not shared
  between instances, so several instances multiply them. They are not a distributed spending guarantee.
  The workspace rate and spend limits are.
- **Spend limits** are not hard caps. Enforcement precision is not documented (§4.1).
- **Thinking billing** is not stated explicitly on the pricing page. Cost estimates assume the worst case.
- **Configuration is checked only when enabled** (§6.4).
- **Old deployment URLs** keep the configuration they were built with (§7).
- **Two requests were made against an approval for one** (§8). Both were intentional, per the owner.
  Future activations should record each request as it happens.
- **The Vercel connector in this session cannot read the project,** so the owner confirms the variable
  names and scopes in the dashboard.
- **Published limits are not authoritative.** They are shown before sign-in, because they are not secret
  and the Studio needs them to offer valid settings. The server still checks every request.

## 10. End-to-end walkthrough of the first run

Each step names the file that handled it, its input and output, the language feature it relies on, and
why it is built that way. The excerpts are from `main`.

1. **Draft and limits: Studio state** (`lib/studio/studio-state.ts`)
   - **What happens:** the page loads and asks `GET /api/llm/session` for the status. The answer includes
     the published limits, and `fitDraftToLimits` set effort `low` and the 512 cap, with a notice. The
     owner typed the prompts.
   - **Input and output:** the draft goes in; a provider-neutral request comes out of `buildStudioRequest`.
   - **Concept:** a pure reducer with a derived view, and discriminated unions (`RunOutcome`).
   - **Why:** the same functions run in the browser and on the server (`parseLlmRequest`,
     `checkLimits`), so feedback is instant and the server still decides.
2. **Run: Prompt Studio** (`components/studio/PromptStudio.tsx`)
   - **What happens:** `planRun` validates locally. Because the browser is signed in, it returns
     `send`. The run gets an id, and its exact request is recorded as a snapshot.

     ```ts
     void sendGenerate(plan.body, browserFetch, controller.signal, () => performance.now())
       .then((outcome) => { dispatch({ type: "remote", runId, outcome }); /* ... */ })
     ```

   - **Concept:** `AbortController` for Cancel, and run ids so a late answer can never attach to a newer
     run.
3. **HTTP: Studio transport** (`lib/studio/transport.ts`)
   - **What happens:** `POST /api/llm/generate` with the JSON body. The session cookie is HttpOnly and
     the browser attaches it itself. The browser duration (988 ms) is measured around this call.
   - **Concept:** injected `fetch`, and `unknown` narrowing of the answer (`responseOf`).
   - **Why:** every server answer maps to exactly one Studio outcome, and the mapping is unit-tested.
4. **Route** (`app/api/llm/generate/route.ts`)
   - **What happens:** it only wires the handler, with `export const maxDuration = 60` and only `POST`
     exported.
   - **Why:** logic in route files cannot be tested with plain `Request` objects.
5. **Pipeline** (`lib/server/llm/execution.ts`)
   - **What happens:** method → kill switch and provider → origin → content type → session (signature,
     expiry, revocation) → rate limits (per code, per instance) → bounded body within the upload deadline
     → `parseLlmRequest` → `checkPolicy` (Haiku only, `low`, at most 512) → concurrency lease → service.
   - **Concept:** early returns and dependency injection (`ExecutionDeps`).
   - **Why:** cheap checks first, and nothing billable before authorization and policy.
6. **Provider: runtime** (`lib/server/runtime.ts`)
   - **What happens:** `resolveProvider(config)` created the Anthropic adapter lazily, once per key.
     Nothing is created at import or build time.
7. **Service** (`lib/server/llm/service.ts`)
   - **What happens:** one deadline. The provider gets only the time left, plus an abort signal.

     ```ts
     return options.provider.generate({ request, model, effort: effectiveEffort(request, model), signal: controller.signal, timeoutMs });
     ```

   - **Concept:** promises, `setTimeout` with `AbortController`, and `try`/`finally`-style cleanup.
   - **Why:** a cancelled or late request never starts a call, and its lease is released only when the
     provider's work settles.
8. **Request mapping** (`lib/server/llm/providers/anthropic-mapping.ts`)
   - **What happens:** `toAnthropicRequest` builds
     `{ model: "claude-haiku-5-5", max_tokens: 512, system, messages, output_config: { effort: "low" }, stream: false }`.
   - **Concept:** SDK types (`MessageCreateParamsNonStreaming`).
   - **Why:** a field the API rejects cannot even be written.
9. **SDK call and guard** (`lib/server/llm/providers/anthropic.ts`)
   - **What happens:** one `client.messages.create(params, { signal, timeout, maxRetries: 0 })`.
     `guardRequests` checked the exact URL `https://api.anthropic.com/v1/messages` and exactly our
     Bearer key, and sent the request with `redirect: "error"`.
   - **Why:** nothing in the environment can redirect the key, add credentials or retry a billed call.
10. **Response mapping** (`anthropic-mapping.ts`)
    - **What happens:** `fromAnthropicMessage` treats the response as `unknown`:
      - text blocks are joined;
      - thinking blocks are skipped;
      - any other block is invalid;
      - the model must be `claude-haiku-5-5`;
      - `end_turn` becomes `end`;
      - usage of 85 and 27 is copied, never estimated.
11. **Normalization and log** (`service.ts`, then `execution.ts`)
    - **What happens:** `normalizeProviderOutput` validates once more, and the server duration (605 ms)
      is added. The pipeline returns `{ response }` with `no-store`.
    - **Log:** one `llm-api` line with ids, model, outcome, duration and tokens. Never the prompt or the
      response.
12. **Display** (`studio-state.ts`, `ResponsePanel.tsx`, `RequestInspector.tsx`)
    - **What happens:** the `remote` action for the matching run id stores the outcome. The text is
      rendered as plain text, and the Execution details tab shows the values in §8.

**Other providers later.** The pipeline, service, Studio and contract never name Anthropic. To add a
provider:

- **OpenAI or Gemini:** a new `lib/server/llm/providers/<name>.ts` implementing `LlmProvider`, its own
  mapping functions, registry entries in `lib/llm/models.ts`, and a new `LLM_PROVIDER` value.
- **Amazon Bedrock:** the same, with Bedrock's SDK and IAM credentials instead of an API key.
- **Local models** (for example an OpenAI-compatible local server): an adapter whose guard allows only
  the configured local URL.

Each adapter keeps the same rules: an outbound guard, no SDK retries, untrusted responses, and usage
copied from the provider.

## 11. Recommended M5 (not started)

M5 is streaming, as designed in `docs/phase-02-m4-anthropic-integration-report.md` §16:

- Server-Sent Events over `fetch`, with `start`, `delta`, `done` and `error` events.
- `client.messages.stream` in the adapter, with the same guard, deadline and idle timeout.
- Cancellation from browser to server to SDK.
- A pure incremental SSE decoder in `lib/studio`.
- Time to first token measured on the server.

It needs its own approval before any work starts. Execution stays disabled until a later activation is
approved separately.
