import "server-only";

/**
 * The Anthropic provider adapter: the only module that calls the Anthropic SDK. It implements the
 * provider-neutral LlmProvider interface, so the pipeline, the service and the Studio never learn
 * anything Anthropic-specific.
 *
 * One non-streaming Messages API call per request: no SDK retries, the request's remaining deadline
 * as the SDK timeout, and the request's abort signal passed through. The SDK client is configured
 * explicitly so nothing in the environment can redirect it (base URL), authenticate it differently
 * (auth tokens, profiles), make it log (ANTHROPIC_LOG) or export traces of prompts. The SDK also
 * merges ANTHROPIC_CUSTOM_HEADERS into every request, which could replace our key; configuration
 * refuses that variable, and a guard on the outgoing request refuses any request whose target or
 * credentials are not exactly ours (PR #19 review).
 */
import Anthropic, { type ClientOptions } from "@anthropic-ai/sdk";
import { ProviderError, type LlmProvider, type ProviderCall, type ProviderFailure, type ProviderStreamEvent } from "../provider";
import { createAnthropicStreamMapper, fromAnthropicMessage, toAnthropicRequest, toAnthropicStreamRequest } from "./anthropic-mapping";

// #region anthropic-client
/** The SDK calls the adapter uses, as an interface so tests can inject a network-free double. */
export interface MessagesApi {
  create(params: Anthropic.MessageCreateParamsNonStreaming, options: { readonly signal: AbortSignal; readonly timeout: number; readonly maxRetries: number }): PromiseLike<unknown>;
  /**
   * A streaming Messages API call. Resolves once the response headers have arrived, with the raw
   * event stream and the provider's request id (from the response headers).
   */
  stream(params: Anthropic.MessageCreateParamsStreaming, options: { readonly signal: AbortSignal; readonly timeout: number; readonly maxRetries: number; readonly streamIdleTimeout: number }): Promise<{ readonly events: AsyncIterable<unknown>; readonly requestId: string | null }>;
}

/** Fixed: an ANTHROPIC_BASE_URL in the environment must not be able to send the key elsewhere. */
export const ANTHROPIC_API_URL = "https://api.anthropic.com";
/** A backstop only: every call passes its own, shorter timeout (the request's remaining deadline). */
const CLIENT_TIMEOUT_MS = 55_000;

type Fetch = NonNullable<ClientOptions["fetch"]>;

/** Thrown by the request guard; nothing is sent. */
export class UnsafeRequestError extends Error {
  constructor(reason: string) {
    super(`Refused to send the Anthropic request: ${reason}.`);
    this.name = "UnsafeRequestError";
  }
}

/**
 * The last check before bytes leave the server: the request must go to the Messages endpoint, carry
 * exactly our key (the SDK sends it as a Bearer token), and no other credential or beta header. This
 * holds whatever headers the environment or a future SDK default tries to add.
 *
 * Redirects are refused (`redirect: "error"`, M4B review). `fetch` follows them by default, and the
 * checks above only see the first URL: a redirect would re-send the prompt, and on the same origin
 * the key too, to a URL nobody checked. With "error", a 3xx answer fails the call and no second
 * request is made; the SDK reports it as a connection error.
 */
export function guardRequests(apiKey: string, inner: Fetch): Fetch {
  return (input, init) => {
    const url = input instanceof Request ? input.url : String(input);
    const headers = new Headers(input instanceof Request ? input.headers : undefined);
    new Headers(init?.headers).forEach((value, name) => headers.set(name, value));
    if (url !== `${ANTHROPIC_API_URL}/v1/messages`) return Promise.reject(new UnsafeRequestError("unexpected target"));
    if (headers.get("authorization") !== `Bearer ${apiKey}` || headers.has("x-api-key")) return Promise.reject(new UnsafeRequestError("unexpected credentials"));
    if (headers.has("anthropic-beta")) return Promise.reject(new UnsafeRequestError("unexpected beta header"));
    return inner(input, { ...init, redirect: "error" });
  };
}

/**
 * The real SDK client, created on first use by the production wiring (never at import or build time),
 * with every option that could otherwise come from the environment set explicitly.
 */
export function createAnthropicMessagesApi(apiKey: string, options: { readonly fetch?: Fetch } = {}): MessagesApi {
  const client = new Anthropic({
    apiKey,
    baseURL: ANTHROPIC_API_URL,
    // Retries are the service's decision, not the SDK's: each attempt can be billed.
    maxRetries: 0,
    timeout: CLIENT_TIMEOUT_MS,
    // The SDK would otherwise read ANTHROPIC_LOG, and debug logging includes requests.
    logLevel: "off",
    // No OpenTelemetry spans: they can carry prompt and response content.
    openTelemetry: false,
    // Every request passes the guard; tests inject a fake fetch behind it.
    fetch: guardRequests(apiKey, options.fetch ?? ((input, init) => fetch(input, init))),
  });
  return {
    create: (params, requestOptions) => client.messages.create(params, requestOptions),
    // Same client, so the same fixed base URL, no retries, no logging and the request guard.
    async stream(params, requestOptions) {
      const { data, request_id } = await client.messages.create(params, requestOptions).withResponse();
      return { events: data, requestId: typeof request_id === "string" ? request_id : null };
    },
  };
}
// #endregion

// #region anthropic-adapter
/**
 * Defence in depth: the pipeline has already validated the request against the registry and the
 * policy, so these never fail in practice. If they ever do, nothing is sent.
 */
function checkCall(call: ProviderCall, mode: "generate" | "stream"): string | null {
  const { request, model, effort } = call;
  if (model.provider !== "anthropic") return "not an Anthropic model";
  if (request.model !== model.id) return "request and registry model differ";
  if (mode === "generate" && request.stream) return "a streaming request sent to generate()";
  if (mode === "stream" && (!request.stream || !model.streaming)) return "a non-streaming request sent to stream()";
  if (request.settings.maxOutputTokens > model.maxOutputTokens) return "output cap above the model maximum";
  if (effort !== undefined && !model.effort?.levels.includes(effort)) return "effort not supported by the model";
  const { temperature, topP, topK } = request.settings;
  if ((temperature !== undefined && !model.sampling.includes("temperature")) || (topP !== undefined && !model.sampling.includes("topP")) || (topK !== undefined && !model.sampling.includes("topK"))) return "sampling parameter not supported by the model";
  return null;
}

/** A classified error that keeps the provider request id when the SDK error itself had none. */
function classified(error: unknown, requestId: string | null): unknown {
  const e = classifyAnthropicError(error);
  if (!(e instanceof ProviderError) || e.providerRequestId !== undefined || requestId === null) return e;
  return new ProviderError(e.kind, e.message, { cause: e.cause, providerRequestId: requestId, ...(e.retryAfterMs === undefined ? {} : { retryAfterMs: e.retryAfterMs }) });
}

export function createAnthropicProvider(api: MessagesApi): LlmProvider {
  return {
    id: "anthropic",
    /**
     * One streaming call. Raw events go through the stream mapper one by one. The iteration stops at
     * `message_stop`, and the SDK stream is always closed (`return()`) in `finally`, which aborts the
     * HTTP request if it is still open, for example when the client went away.
     */
    async *stream(call): AsyncGenerator<ProviderStreamEvent, void, undefined> {
      const problem = checkCall(call, "stream");
      if (problem !== null) throw new ProviderError("rejected", `Refused before sending: ${problem}.`);
      let opened: { readonly events: AsyncIterable<unknown>; readonly requestId: string | null };
      try {
        opened = await api.stream(toAnthropicStreamRequest(call), { signal: call.signal, timeout: Math.max(1, Math.floor(call.timeoutMs)), maxRetries: 0, streamIdleTimeout: Math.max(1, Math.floor(call.idleTimeoutMs)) });
      } catch (error) {
        throw classifyAnthropicError(error);
      }
      const mapper = createAnthropicStreamMapper(call.model.id, opened.requestId);
      const iterator = opened.events[Symbol.asyncIterator]();
      const id = opened.requestId === null ? {} : { providerRequestId: opened.requestId };
      try {
        while (!mapper.finished()) {
          let step: IteratorResult<unknown>;
          try {
            step = await iterator.next();
          } catch (error) {
            throw classified(error, opened.requestId);
          }
          if (step.done === true) throw new ProviderError("invalid-response", "The Messages API stream ended before message_stop.", id);
          const mapped = mapper.push(step.value);
          if (!mapped.ok) throw new ProviderError("invalid-response", `Invalid Messages API stream: ${mapped.problem}.`, id);
          yield* mapped.events;
        }
      } finally {
        await iterator.return?.();
      }
    },
    async generate(call) {
      const problem = checkCall(call, "generate");
      if (problem !== null) throw new ProviderError("rejected", `Refused before sending: ${problem}.`);
      let raw: unknown;
      try {
        raw = await api.create(toAnthropicRequest(call), { signal: call.signal, timeout: Math.max(1, Math.floor(call.timeoutMs)), maxRetries: 0 });
      } catch (error) {
        throw classifyAnthropicError(error);
      }
      const mapped = fromAnthropicMessage(raw, call.model.id);
      if (!mapped.ok) {
        const id = typeof raw === "object" && raw !== null && "_request_id" in raw && typeof raw._request_id === "string" ? { providerRequestId: raw._request_id } : {};
        throw new ProviderError("invalid-response", `Invalid Messages API response: ${mapped.problem}.`, id);
      }
      return mapped.output;
    },
  };
}
// #endregion

// #region anthropic-errors
/** The longest provider Retry-After the server passes on; longer waits are capped, never extended. */
const MAX_RETRY_AFTER_MS = 60_000;

function retryAfterMs(headers: Headers | undefined): number | undefined {
  const raw = headers?.get("retry-after")?.trim() ?? "";
  if (!/^\d{1,6}$/.test(raw)) return undefined;
  return Math.min(MAX_RETRY_AFTER_MS, Math.max(1_000, Number(raw) * 1_000));
}

/** The HTTP status the docs give for each error type, for errors that arrive inside a stream. */
function statusOfType(type: string | null | undefined): number {
  switch (type) {
    case "invalid_request_error":
      return 400;
    case "authentication_error":
      return 401;
    case "billing_error":
      return 402;
    case "permission_error":
      return 403;
    case "not_found_error":
      return 404;
    case "rate_limit_error":
      return 429;
    case "timeout_error":
      return 504;
    case "overloaded_error":
      return 529;
    default:
      return 500;
  }
}

/** A failure category per HTTP status, for statuses with no more specific meaning below. */
function byStatus(status: number): ProviderFailure {
  if (status === 401 || status === 403) return "auth";
  if (status === 402) return "account";
  if (status === 408 || status === 504) return "timeout";
  if (status === 429) return "rate-limited";
  if (status === 529) return "overloaded";
  if (status >= 500) return "unavailable";
  if (status >= 400) return "rejected";
  return "unavailable";
}

/**
 * Translates an SDK error into a provider-neutral ProviderError, using the SDK's typed classes (never
 * the wording of messages). The SDK's message, body and headers stay in `cause` on the server; the
 * ProviderError's own message is fixed text, and the client only ever sees the service's wording.
 */
export function classifyAnthropicError(error: unknown): unknown {
  // The request guard refused to send: a deployment problem, never retried.
  const guard = error instanceof UnsafeRequestError ? error : error instanceof Error && error.cause instanceof UnsafeRequestError ? error.cause : null;
  if (guard) return new ProviderError("auth", "Anthropic request refused before sending.", { cause: guard });
  // APIUserAbortError: our signal aborted (deadline or client). Checked before APIConnectionError.
  if (error instanceof Anthropic.APIUserAbortError) return new ProviderError("cancelled", "Anthropic call aborted.", { cause: error });
  if (error instanceof Anthropic.APIConnectionTimeoutError) return new ProviderError("timeout", "Anthropic call timed out.", { cause: error });
  if (error instanceof Anthropic.APIConnectionError) return new ProviderError("unavailable", "Could not reach Anthropic.", { cause: error });
  if (error instanceof Anthropic.APIError) {
    // An error event inside a stream has no HTTP status of its own, only the error type.
    const status = typeof error.status === "number" ? error.status : statusOfType(error.type);
    const id = typeof error.requestID === "string" ? { providerRequestId: error.requestID } : {};
    // Spend limits: a tier cap answers 429 with this code; a limit the organization or workspace sets
    // answers 400. Both are account problems that retrying does not fix.
    const spend = typeof error.errorCode === "string" && error.errorCode.endsWith("spend_limit_reached");
    const kind: ProviderFailure = spend ? "account" : byStatus(status);
    const wait = kind === "rate-limited" ? retryAfterMs(error.headers) : undefined;
    return new ProviderError(kind, `Anthropic API error (HTTP ${status}).`, { cause: error, ...id, ...(wait === undefined ? {} : { retryAfterMs: wait }) });
  }
  // Not an SDK error: rethrown as is, so the service reports it as unexpected.
  return error;
}
// #endregion
