# Phase 02 · M5: Streaming LLM execution

**Status (2026-12-30): merged in PR #24 (`ce4cfbe`) and live, with execution and streaming off.**
Production serves deployment `dpl_D9Lek23vXocGyDppnWmJhoEWzdza`. The post-deployment verification is in
§12. Live streaming activation needs its own approval (§11).

- Streaming is off by default (`LLM_STREAMING_ENABLED` is unset), and Production execution stays disabled.
- No real provider was called during development. Every test and browser check uses deterministic
  doubles, labelled as test data.
- The non-streaming path is unchanged. Every existing test passes as before, apart from deliberate
  updates for the new fields, all listed in §8.

## 1. What M5 adds

- A provider-neutral **stream protocol** (`start`, `delta`, `done`, `error`) sent as Server-Sent Events
  by the existing `POST /api/llm/generate`, when a request asks for `stream: true`.
- **Server:**
  - `executeStream`: deadline, idle timeout, cancellation, lease retention and output validation;
  - a pull-based SSE response;
  - the Anthropic adapter's `stream()` on the official SDK, behind the same request guard.
- **Client:**
  - a pure SSE parser;
  - a `fetch`-based stream reader with a protocol state machine;
  - batched rendering;
  - Studio states for Waiting for response, Generating with incremental text, Completed, Cancelled,
    Timed out, Interrupted and Provider unavailable, with partial text kept and labelled.
- **Configuration:** `LLM_STREAMING_ENABLED` (off unless exactly `"true"`) and `LLM_STREAM_IDLE_TIMEOUT_MS`.
  The server publishes only a non-secret `streaming` flag in the session status's `limits`.

## 2. Architecture

```mermaid
flowchart LR
  subgraph Browser
    S["Prompt Studio<br/>reducer + view"] --> T["lib/studio/stream.ts<br/>fetch · reader · TextDecoder"]
    T --> P["lib/llm/sse.ts<br/>createSseParser"]
    P --> V["parseLlmStreamEvent<br/>createStreamProtocol"]
    V -->|"batched deltas · one outcome"| S
  end
  subgraph Server["Next.js Route Handler (Node.js)"]
    R["POST /api/llm/generate"] --> G["Pipeline guards (unchanged)<br/>origin · session · rate limits · body · validation · policy · lease"]
    G -->|"stream: true"| X["executeStream<br/>deadline · idle · cancel · settled"]
    X --> A["Anthropic adapter stream()<br/>event mapper"]
    A --> K["@anthropic-ai/sdk<br/>maxRetries 0 · guardRequests"]
    X --> E["sseResponse<br/>pull-based ReadableStream"]
  end
  T -->|"POST JSON + cookie"| R
  E -->|"text/event-stream"| T
  K -->|HTTPS| M["Messages API"]
```

### 2.1 Lifecycle of one streamed request

1. **Run.** `planRun` validates locally. With Streaming on and the server allowing it, the body has
   `stream: true`. The run gets an id, a snapshot of the request and an empty stream record, and the
   status is **Waiting for response**.
2. **Request.** `sendGenerateStream` POSTs with `Accept: text/event-stream`.
3. **Guards.** The pipeline runs exactly the M3/M4 guards. Any failure (401, 403, 415, 429, 400 with
   field errors, 503) is an ordinary JSON error, mapped as before.
4. **Policy.** `checkPolicy` allows `stream: true` only when `streamingEnabled` is set and the model's
   registry entry has `streaming: true`.
5. **Lease and service.** The concurrency lease is acquired, then `executeStream` starts the provider in
   a microtask. A request already cancelled, or with no time left, never reaches the provider.
6. **Open.** The pipeline awaits `opened`, which resolves on the provider's first event of any kind
   (`message_start` for Anthropic). A failure before that is still an HTTP error, with the right status
   and `Retry-After`. Only then does the response start: 200, `text/event-stream`.
7. **Events.** `start` goes first. Each provider text delta becomes a `delta`. Thinking, signatures,
   pings and block boundaries only reset the idle timer.
8. **End.** `message_stop` becomes one `done`, carrying the normalized response. Its text must equal
   the streamed text, its usage is the provider's final cumulative report, and its timing is measured
   by the server. A failure after `start` becomes one `error` event.
9. **Display.** The browser decodes the bytes, parses the frames, validates each event and enforces the
   order. Deltas are batched to one React update per animation frame. The status becomes
   **Generating** at the first text and **Completed** at `done`.
10. **Stopping early.** On cancel or disconnect, the browser aborts, the reader is released and the
    server's stream `cancel()` aborts the provider and closes its stream. The lease is released when
    the provider's work settles, and the text already received stays, labelled **Partial response**.
11. **Log.** One `llm-api` line is written per request when the stream ends (outcome, tokens,
    `stream: true`, `timeToFirstTextMs`), or `client-disconnected`. Never the prompt or the text.

## 3. The stream protocol

Defined in `lib/llm/contract.ts` as the `llm-contract-stream` region:

```ts
export type LlmStreamEvent =
  | { readonly type: "start"; readonly model: string; readonly requestId: string }
  | { readonly type: "delta"; readonly text: string }
  | { readonly type: "done"; readonly response: LlmResponse }
  | { readonly type: "error"; readonly error: LlmError };
```

- **Order:** exactly one `start`; zero or more `delta`; exactly one terminal event (`done` or `error`);
  then the stream closes. Nothing follows a terminal event.
- **Terminal semantics:**
  - `done.response.text` equals the deltas joined, and both server and client check this;
  - after an `error`, the delivered text is a partial answer;
  - a stream that closes without a terminal event is **interrupted**, and the client treats it as
    failed.
- **Errors before `start`** are HTTP errors, never events.
- **Encoding:** one frame per event, `event: <type>` followed by one `data:` line per line of the JSON
  (`encodeSseFrame`). JSON escapes line breaks, so in practice each frame has one data line.
- **Parsing** follows the WHATWG rules:
  - LF, CRLF and CR line endings, including a CR/LF pair split across chunks;
  - comments, the optional single space after the colon, and fields without a colon;
  - `id` and `retry` accepted and ignored; unknown fields ignored;
  - a leading BOM; multiple `data` lines;
  - frames without data are not dispatched;
  - an unfinished frame at the end is reported and discarded;
  - a 2,000,000-character bound per message.
- **Wire example:**

  ```text
  event: start
  data: {"type":"start","model":"claude-haiku-5-5","requestId":"…"}

  event: delta
  data: {"type":"delta","text":"SELECT id, name "}

  event: done
  data: {"type":"done","response":{"model":"claude-haiku-5-5","text":"SELECT id, name …","stopReason":"end","usage":{…},"timing":{"totalMs":…,"timeToFirstTextMs":…},"providerRequestId":"…"}}
  ```

- **Field renamed:** `LlmServerTiming.timeToFirstTokenMs` is now `timeToFirstTextMs`. The server
  measures from the start of the provider call to the first non-empty text delta it receives. It is the
  first *visible text*, not the first token: thinking tokens come before it, a delta can carry several
  tokens, and the provider reports no token timing. The browser measures its own first-text time
  separately, network included.

## 4. Source files

| File | Responsibility |
| --- | --- |
| `lib/llm/contract.ts` | Stream event types and ordering rules; `timeToFirstTextMs` |
| `lib/llm/sse.ts` (new, pure) | `encodeSseFrame`, `encodeLlmStreamEvent`, `createSseParser`, `SseLimitError` |
| `lib/llm/policy.ts` | `ExecutionLimits.streaming`; `checkPolicy` refuses streaming when disabled or unsupported by the model |
| `lib/server/config/env.ts` | `LLM_STREAMING_ENABLED` (exactly `"true"`), `LLM_STREAM_IDLE_TIMEOUT_MS` (1,000 to 55,000, default 15,000, never above the request deadline) |
| `lib/server/llm/provider.ts` | `ProviderStreamCall` (`idleTimeoutMs`), `ProviderStreamEvent` (`text`, `activity`, `final`), `LlmProvider.stream` |
| `lib/server/llm/providers/anthropic-mapping.ts` | `toAnthropicStreamRequest`; `createAnthropicStreamMapper`, which turns raw events into neutral events |
| `lib/server/llm/providers/anthropic.ts` | `stream()`: one guarded SDK call (`asResponse()`, `maxRetries: 0`), with the body read by our own SSE parser so that `ping` events count as activity. Error events inside the stream are classified by type, and the body is released in `finally`. |
| `lib/server/llm/service.ts` | `executeStream`: `opened`, `next`, `cancel`, `settled`, `timing` |
| `lib/server/http/sse.ts` (new) | `sseResponse`: pull-based `ReadableStream` (high-water mark 0) and the SSE headers |
| `lib/server/llm/execution.ts` | The `stream: true` branch after the lease; `start` and terminal mapping; one log line when the stream ends |
| `lib/server/llm/test-provider.ts` | Scripted streams for tests (text, activity, final, raw, fail, throw, hang, ignore-abort) |
| `lib/studio/stream.ts` (new) | `parseLlmStreamEvent`, `outcomeOfStreamError`, `createStreamProtocol`, `createTextBatcher`, `sendGenerateStream` |
| `lib/studio/transport.ts` | Shared `errorOf`, `responseOf`, `outcomeOfErrorResponse`; new `interrupted` outcome; `streaming` in parsed limits |
| `lib/studio/studio-state.ts` | Draft `stream`; run `stream` record; `delta` action; `waiting` status; `running`, `streamControl` and `streamed` in the view; streaming fitted to the limits |
| `components/studio/*` | The working Streaming control; streaming, partial and interrupted states; first-text rows |

## 5. Decisions

1. **The same route, not a new one.**
   - **Problem:** streaming must pass every guard that non-streaming does.
   - **Decision:** `stream: true` branches inside the existing pipeline after the lease, so a single
     path holds authentication, limits, validation, policy and concurrency.
   - **Alternative:** a separate `/api/llm/stream` route. It would duplicate or extract the guard
     sequence, and two copies of a security pipeline drift apart.
2. **Open on the first provider event, not before and not at the first text.**
   - **Problem:** once SSE headers are sent, the HTTP status is fixed at 200.
   - **Decision:** waiting for the provider's first event means early failures (rate limits,
     credentials, refusals) keep their HTTP status and `Retry-After`. Not waiting for the first *text*
     means a long thinking phase does not hold back the headers.
   - **Found during development:** an earlier version waited for the first text.
3. **Pull-based `ReadableStream` with high-water mark 0.**
   - **Decision:** the next event is produced only when the platform asks for more bytes. A slow
     client slows the provider read instead of filling server memory.
   - **Alternative:** pushing from `start()` in a loop (the Next.js guide's example), which buffers
     without limit.
   - **Test:** after the client has read two events, a 1,000-event provider has been read fewer than 10
     times.
4. **Neutral provider events with `activity`.**
   - **Decision:** the adapter hides provider specifics, and the service sees only `text`, `activity`
     and `final`. `activity` resets the idle timer while the model is thinking, so the idle timeout
     measures silence, not text.
   - **Alternative:** forwarding raw SDK events to the service. That would couple the service to
     Anthropic.
5. **Every wait raced against the abort.**
   - **Decision:** a provider that ignores its signal cannot hold a step open, so the terminal step comes
     at the deadline. `settled` still follows the provider's real end, so the lease is not released
     early. This mirrors the M3/M4 non-streaming design.
6. **The final text must equal the streamed text.** The server refuses a `final` that disagrees, and the
   client refuses a `done` that disagrees. The display can never silently change at the end.
7. **`fetch` and a reader, not `EventSource`.** `EventSource` sends only GET, with no body and no custom
   headers. It reconnects automatically, which for a billed generation would repeat a paid request.
8. **A streaming `TextDecoder`.** `decode(chunk, { stream: true })` keeps an incomplete UTF-8 sequence
   for the next chunk, and the final `decode()` flushes it. A test cuts the body at every byte boundary.
9. **A protocol state machine.** It is separate from parsing and validation, so order violations
   (`missing start`, `repeated start`, `event after the end`, text mismatch) are explicit. Any violation
   releases the connection.
10. **Batched rendering.** `createTextBatcher` coalesces deltas into one dispatch per
    `requestAnimationFrame`, and `flush()` runs before the outcome is dispatched. In the browser, 300
    deltas within about 100 ms produced 34 DOM mutations.
11. **Partial text belongs to the run.** The run's `stream` record keeps the text after cancellation,
    timeout or interruption. The view marks it `partial`, and the Response panel labels it "Partial
    response … not the full answer". Late deltas for a finished run are dropped.
12. **Separate feature flag.**
    - `LLM_STREAMING_ENABLED` is independent of `LLM_ENABLED`. Streaming needs both, and the
      default is off.
    - The client learns only the published `streaming` flag.
    - An "available" status without a valid `streaming` boolean is treated as unavailable.
13. **Reading the Anthropic stream ourselves (PR #24 review).**
    - **Problem:** the SDK's `Stream` drops `ping` events. During a long thinking phase, pings can be the
      only events, so the service's idle timer would end a healthy stream.
    - **Decision:** the adapter takes the raw response from the same guarded SDK call (`asResponse()`).
      HTTP errors still arrive as typed SDK errors before the body is read. The body is then read with
      the same pure SSE parser the browser uses: every event is JSON-parsed, a ping is activity, and an
      `error` event is classified by its type.
    - **Alternative:** relying on the SDK's own `streamIdleTimeout`. That would leave the
      provider-neutral idle rule depending on one SDK's internals.
14. **Cleanup on every abort (PR #24 review).** A deadline or idle timeout can fire while nobody is
    pulling: a connected client that has stopped reading. Every abort reason now closes the provider
    stream and settles at once, which releases the lease. The terminal step is still delivered exactly
    once, on the next read.
15. **Final stabilization (independent review of PR #24):**
    - **Rejecting provider cleanup.** `finish()` used `closing.finally(…)`. When the provider's
      `iterator.return()` rejected, `finally()` passed the rejection on to a new promise that nobody
      handled, so it became an unhandled rejection. Cleanup now observes both outcomes
      (`closing.then(settle, settle)`). Settlement still waits for the provider's work, cleanup still
      runs once (the `finished` guard), and cancellation and deadlines are unchanged.
    - **Cancellation race in the client.** An abort landing after `fetch` resolved, but before
      `sendGenerateStream` attached its abort listener, fired no listener, because a listener added to
      an already-aborted signal never fires. Where `fetch` does not error the body on abort, the read
      would then wait forever. The client now checks `signal.aborted` right after `fetch` resolves and
      releases the body. The JSON error-body read is raced against the abort.
16. **Bugs found by the new tests, fixed before this report:**
    - A client disconnect between two reads left the provider stream open and the lease held, because
      `cancel()` only aborted. It now also closes the provider and settles.
    - A `next()` racing `cancel()` returned no terminal step. It now returns exactly one.
    - While waiting for the first text, Run looked enabled, because the UI used the "generating" status.
      The view now derives `running`.
    - The client relied on `fetch` erroring the body on abort. It now releases the reader on the abort
      itself.

## 6. Core code

**Server, the step for each provider event** (`lib/server/llm/service.ts`):

```ts
if (event.type === "activity") return "continue";
if (event.type === "text") {
  // ... type and size checks ...
  text += event.text;
  if (firstTextMs === null) firstTextMs = elapsed();
  return { type: "delta", text: event.text };
}
if (event.type === "final") {
  const response = normalizeProviderOutput(event.output, elapsed());
  if (!response) return { type: "error", failure: invalidStream("invalid-output") };
  if (response.text !== text) return { type: "error", failure: invalidStream("stream-text-mismatch") };
  return { type: "done", response: { ...response, timing: { totalMs: response.timing.totalMs, timeToFirstTextMs: firstTextMs } } };
}
```

**Server, backpressure** (`lib/server/http/sse.ts`):

```ts
async pull(controller) {
  const event = await source.next();
  if (cancelled) return;
  if (event === null) { controller.close(); return; }
  controller.enqueue(encoder.encode(encodeLlmStreamEvent(event)));
},
// ...
{ highWaterMark: 0 },
```

**Client, decoding and parsing** (`lib/studio/stream.ts`):

```ts
const { value, done } = await reader.read();
const text = done ? decoder.decode() : decoder.decode(value, { stream: true });
for (const message of parser.push(text)) {
  const outcome = consume(message); // validate, enforce order, report text
  if (outcome !== undefined) { release(); return outcome; }
}
```

## 7. Concepts used

- **JavaScript:**
  - async generators (`async function*`, `yield*`) and `for await`;
  - `IteratorResult` and `iterator.return()` for cleanup;
  - `Promise.race` for timeouts without cancelling, and why the losing promise needs its own tracking
    (`settled`);
  - `AbortController` and `AbortSignal` propagation;
  - `setTimeout` deadlines and resettable idle timers;
  - `TextEncoder`, and `TextDecoder` in streaming mode;
  - surrogate pairs versus UTF-8 bytes.
- **Web Streams:**
  - `ReadableStream` with `pull` and `cancel`;
  - `highWaterMark` and backpressure;
  - `getReader()`, `read()` and `cancel()`;
  - locked streams.
- **TypeScript:**
  - discriminated unions for events, steps and outcomes;
  - `Extract<…>`, `satisfies` and exhaustive `switch`;
  - `unknown` narrowing of untrusted input.
- **React:**
  - a pure reducer with run ids against stale updates;
  - snapshots for the submitted request;
  - batching work outside React (one dispatch per animation frame);
  - `aria-busy` on growing text, so screen readers hear the state changes, not every delta.
- **Next.js:**
  - Route Handlers returning a streamed `Response`;
  - `maxDuration`;
  - buffering by proxies (`X-Accel-Buffering: no`) and by compression (`Cache-Control: no-transform`),
    from the bundled streaming guide.

## 8. Testing

| Check | Result |
| --- | --- |
| `npm run test` | 2,374 tests in 134 files pass (2,297 on `main`), including the PR #24 review and final-stabilization regressions |
| `npm run typecheck`, `npm run lint`, `git diff --check` | Pass |
| `npm run snippets` | No generated changes |
| `npm run build` (scratch copy) | Pass: `/playground/prompt-studio` static, `/api/llm/*` dynamic |
| Client bundles | 0 files contain the SDK, `guardRequests`, `executeStream`, the stream mapper, `sk-ant-` or a secret variable name |
| Forbidden constructs (`any`, `eval`, `Function`, `Map`, `Set`) | None in the new code |

New test files:

- `lib/llm/sse.test.ts` (9 tests): the parser at every cut position, line endings, field rules,
  limits and Unicode.
- `lib/studio/stream.test.ts` (15 tests):
  - event validation, protocol order and batching;
  - completion, and UTF-8 split at every byte;
  - HTTP errors before the stream and error events after it;
  - interruption, violations releasing the connection, cancellation, a single request.
- `lib/server/llm/service-stream.test.ts` (13 tests, fake timers):
  - success with timing, and empty answers;
  - not started when cancelled or out of time;
  - failure before and after the first event;
  - idle timeout, deadline, cancel, caller abort, and a provider ignoring its signal;
  - malformed, unknown, incomplete and mismatched output, and the size cap.
- `lib/server/llm/execution-stream.test.ts` (9 tests, real `Request` objects):
  - SSE headers and order, and one log line without the prompt;
  - disabled streaming, with JSON still working;
  - guards; HTTP error before the stream; error event after it;
  - client disconnect closing the provider and releasing the lease;
  - lease held while streaming; backpressure; the flag.
- `lib/server/llm/providers/anthropic-stream.test.ts` (11 tests):
  - the mapper: thinking hidden, cumulative usage, invalid blocks and deltas, unknown events;
  - the adapter with an injected API;
  - the **real SDK through `guardRequests`**, with a fake `fetch`: one request, `redirect: "error"`, an
    error event classified by its type, and no retry of a 429.
- Additions to the studio-state tests (6 tests), and to the configuration and policy tests.
- **PR #24 review regressions** (5 tests):
  - cleanup at the deadline and at the idle timeout while nobody is reading (both fail on the previous
    code);
  - activity alone keeps a stream alive;
  - pings counted as activity through the real SDK path (fails on the previous adapter);
  - a non-JSON frame rejected with the request id kept.
- **Final-stabilization regressions** (5 tests):
  - a provider whose `iterator.return()` rejects, on completion, on cancel (called twice) and at the
    deadline. Each case has no unhandled rejection, `settled` resolves, and `return()` is called once.
    All three fail on the previous code;
  - the pipeline still completes and releases the lease when the provider's cleanup throws;
  - an abort after `fetch` resolves but before reading starts ends as "cancelled" and releases the body,
    for both stream and JSON responses. It fails on the previous client.

**Deliberate updates to existing tests:** limits fixtures gain `streaming: false`; the run record gains
`stream`; the `lib/llm` module list gains `sse.ts`.

**Browser QA, 53 of 53 checks at 1440, 834 and 390 px.** Local production servers:

- **:3120:** the default configuration. Streaming disabled, with "Model execution is unavailable here."
- **:3121:** execution and streaming enabled, a throwaway code, a dummy key and a dead outbound proxy.
  Streaming was enabled by the published flag, and stream was on in the draft, then Ready after sign-in.
  Run was never pressed, and no generate request was sent.
- **An in-page `fetch` double** on :3120 streamed labelled frames on timers, through the real client
  code:
  - Waiting for response, with Run disabled and Cancel visible;
  - Generating, with the text growing in place;
  - Completed, with server and browser first-text rows;
  - exactly one request;
  - Cancelled, Timed out (error event) and Interrupted (closed without a terminal event), each with
    labelled partial text, and the stream released on cancel;
  - 300 deltas producing 34 DOM mutations.

**Route regression:** 108 page loads with 0 problems, all 36 links return 200, and unknown paths return
404.

## 9. Known limitations

- **Live behaviour is unverified.** No real streaming call has been made. Proxy and CDN buffering on
  Vercel, real chunk sizes and real idle gaps are not yet observed.
- **Cancellation does not guarantee zero billing.** Output generated before the abort may still be
  billed.
- **Usage is final-only.** Token counts appear only in `done`. Partial streams show no usage, because
  the provider's cumulative counts are not forwarded mid-stream and nothing is estimated.
- **Limits are per instance,** as in M3 and M4. They are not a distributed spending guarantee.
- **Unchecked environments:** Safari (which buffers the first 1,024 bytes), Firefox, screen readers and
  touch devices.
- **No keep-alive comments.** A very long silent thinking phase ends at the idle timeout (default 15 s).
- **Unrelated to M5, backlog:** the header brand truncates to "NEURAL PLAYGROU…" at 390 px since PR #22's
  `Brand.tsx` letter-spacing change. It is recorded in the `docs/project-report.md` V1.1 backlog and not
  changed here.
- **Figma:** the existing Response-states frame already shows Streaming, Completed and Error, plus the
  rule to keep partial output labelled. The labels differ ("Waiting for response", "Generating",
  "Interrupted"), the Streaming field's help text still reads "Enable only after streaming milestone",
  and the first-text metric is not drawn. The file was not edited.

## 10. Production configuration (future; not set)

Add the following, in addition to the M4B variables:

```text
LLM_STREAMING_ENABLED=true          # only with LLM_ENABLED=true; Production only
LLM_STREAM_IDLE_TIMEOUT_MS=15000    # optional; 1,000–55,000, never above LLM_REQUEST_TIMEOUT_MS
```

## 11. Controlled live streaming activation plan (needs separate approval)

Nothing below has been done. Each step needs the owner's explicit approval, and the agent never sees a
secret.

1. **Approval and budget.** Confirm the Neural Playground workspace still has credits and a $1 monthly
   spend limit, with auto-recharge off. Note today's Console usage for the later comparison.
2. **Credentials** (owner, in a private terminal; see the M4B report §6.3):
   - generate a new access code;
   - put its hash in `LLM_ACCESS_CODES` with a new id (for example `owner2`) and a 7-day expiry;
   - keep `owner` in `LLM_REVOKED_CODE_IDS`;
   - clear or move `LLM_SESSIONS_VALID_AFTER` only if the old cut-off should no longer apply. New
     sessions are issued after it anyway.
3. **Configuration** (owner, Vercel, Production only): set `LLM_STREAMING_ENABLED=true` and
   `LLM_ENABLED=true`. Keep every M4B limit: Haiku 5.5 only, effort `low`, 512 tokens, 5 requests per
   minute, burst 2, one concurrent request. `LLM_STREAM_IDLE_TIMEOUT_MS` can stay unset (15 s).
   Redeploy.
4. **Non-billable checks** (agent), on the new deployment:
   - `GET /api/llm/session` reports `executionAvailable: true` and `limits.streaming: true`, with the
     M4B limits;
   - `POST /api/llm/generate` with `stream: true` and no session returns 401 JSON, not a stream.
     Cross-site returns 403 and non-JSON returns 415;
   - older deployment URLs still require Vercel sign-in;
   - the live Studio shows the Streaming control enabled, with "Access required".
   - If any check fails, stop and switch execution back off.
5. **One streamed run** (owner):
   - sign in, set Streaming to On, and use the PostgreSQL experiment text from the M4B report §8;
   - press Run once;
   - watch for the statuses Waiting for response, then Generating (text growing), then Completed.
   Send the agent:
   - the response;
   - Execution details: model, stop reason, input and output tokens, server and browser durations,
     first text on the server and in the browser, provider request id;
   - the Submitted request tab, which should show `"stream": true`.

   No retries.
6. **Optional second run** (only if approved in advance; billed): cancel mid-stream, to verify the
   partial text and the `client-disconnected` log line.
7. **Cross-checks** (owner):
   - the Console usage shows the expected requests and tokens;
   - the Vercel `llm-api` line has `stream: true`, `outcome: "ok"`, the tokens and
     `timeToFirstTextMs`.
8. **Shutdown:**
   - set `LLM_ENABLED=false` and `LLM_STREAMING_ENABLED=false`;
   - set `LLM_SESSIONS_VALID_AFTER` to the current Unix time, and add the new code id to
     `LLM_REVOKED_CODE_IDS`;
   - redeploy;
   - the agent runs the disabled-mode checks;
   - the owner deletes the activated deployment;
   - optionally, disable the API key.

## 12. Post-deployment verification (2026-12-30)

PR #24 was merged manually as `ce4cfbe4d58c34aeb729c69b1c67752227a921bc` at 05:46 UTC. Vercel reports
"Deployment has completed" for that commit, and production serves `dpl_D9Lek23vXocGyDppnWmJhoEWzdza`,
its deployment.

| Check | Result |
| --- | --- |
| `GET /api/llm/session` | `{"executionAvailable":false,"signedIn":false,"limits":null}`, `no-store` |
| `POST /api/llm/generate` (JSON and `stream: true`) | 503 `disabled`, as JSON; no stream is opened |
| Sign-in (`POST /api/llm/session`) | 503 `disabled` |
| `GET /api/llm/generate` | 405 |
| Prompt Studio at 1440, 834 and 390 px (15 checks) | Streaming control disabled, with "Model execution is unavailable here."; status "Execution unavailable"; Run ends "Not sent"; only the status request; no cookie or storage; no overflow or console errors |
| Learning routes at 1440, 834 and 390 px | 108 page loads, 0 problems; all 36 internal links return 200; unknown paths return 404 |
| Older deployment URLs | The `git-main` alias, the project alias and branch previews redirect to Vercel sign-in |

**Execution and streaming flags.** They cannot be read without access to the Vercel project, and the
Vercel connector used here cannot see it. While `LLM_ENABLED` is off, the server publishes no limits, so
the `streaming` flag is not visible either. The observable behaviour above is what "off" means:

- the status says unavailable;
- every generate request, streaming or not, is refused before any provider call.

**The activated M4B deployment (`dpl_6dtM5…`).** Its unique URL is not recorded anywhere this agent can
read. The connector answers "not found" even for the current production deployment, so it cannot show
whether the deployment still exists.

- Every generated deployment URL tested is behind Vercel Authentication, which is a project-wide
  setting.
- Since the shutdown, its sessions are rejected (`LLM_SESSIONS_VALID_AFTER`) and its access code is
  revoked (`LLM_REVOKED_CODE_IDS`), but only on deployments built after those settings.
- **That deployment was built before them, so they do not apply to it.** It still has
  `LLM_ENABLED=true`, and a session issued on it before the shutdown stays valid until it expires (2
  hours from sign-in). Its access code also stays valid until its 7-day expiry, behind Vercel sign-in.

To close it fully, the owner should delete it in the Vercel dashboard (Deployments, the deployment from
10:47 UTC on 2026-12-28), or disable the API key in the Console.
