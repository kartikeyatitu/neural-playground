import "server-only";

/**
 * The two translations between the provider-neutral contract and Anthropic's Messages API, as pure
 * functions: no client, no network, no environment. The adapter (anthropic.ts) calls them around the
 * one SDK call; tests exercise them directly.
 *
 * Request: `LlmRequest` -> `MessageCreateParamsNonStreaming`, typed by the installed SDK, so a field
 * the API no longer accepts (e.g. `temperature` under API version 2026-10-21) cannot even be written.
 * Response: an Anthropic `Message`, treated as untrusted `unknown` and checked field by field, ->
 * the neutral provider output the service validates once more.
 */
import type Anthropic from "@anthropic-ai/sdk";
import type { LlmStopReason } from "../../../llm/contract";
import type { ProviderCall, ProviderStreamEvent } from "../provider";

// #region anthropic-request
/**
 * Builds the Messages API request for a call that has already passed validation and policy.
 *
 * - `system` is Anthropic's top-level system field (not a message with role "system").
 * - `messages` keep their order and roles; user/assistant alternation was validated upstream.
 * - `model` comes from the capability registry entry, never from user text.
 * - `max_tokens` is the validated, policy-capped maxOutputTokens. On these models it also covers
 *   thinking tokens, because adaptive thinking is on by default.
 * - Effort goes in `output_config.effort`, and only when the model has an effort setting. It is the
 *   effective level, so a provider default can never apply a level the policy withholds.
 * - `thinking` is omitted: both registry models then use adaptive thinking (their documented
 *   default; Sonnet 5.6 cannot turn it off), and its text is omitted from the response by default.
 * - No sampling parameters, tools, stop sequences, metadata, caching or beta features.
 */
export function toAnthropicRequest(call: ProviderCall): Anthropic.MessageCreateParamsNonStreaming {
  const { request, model, effort } = call;
  return {
    model: model.id,
    max_tokens: request.settings.maxOutputTokens,
    ...(request.system === undefined ? {} : { system: request.system }),
    messages: request.messages.map((m): Anthropic.MessageParam => ({ role: m.role, content: m.content })),
    ...(effort !== undefined && model.effort?.levels.includes(effort) ? { output_config: { effort } } : {}),
    stream: false,
  };
}

/** The same request with `stream: true`. Nothing else differs, so streaming cannot widen what is sent. */
export function toAnthropicStreamRequest(call: ProviderCall): Anthropic.MessageCreateParamsStreaming {
  return { ...toAnthropicRequest(call), stream: true };
}
// #endregion

// #region anthropic-response
/** The neutral output the adapter hands to the service (which validates it again). */
export interface ProviderOutput {
  readonly model: string;
  readonly text: string;
  readonly stopReason: LlmStopReason;
  readonly usage: { readonly inputTokens: number | null; readonly outputTokens: number | null; readonly cacheReadInputTokens: number | null; readonly cacheWriteInputTokens: number | null };
  readonly providerRequestId: string | null;
}

export type MappedResponse = { readonly ok: true; readonly output: ProviderOutput } | { readonly ok: false; readonly problem: string };

/**
 * Anthropic stop reasons in contract terms. `max_tokens` (the output cap, thinking included) is the
 * one learners need to recognise; reasons that cannot arise from a text-only request without stop
 * sequences or tools (stop_sequence, tool_use, pause_turn, schema_enforcement_failed) and the context
 * window limit are reported as "other" rather than mislabelled.
 */
const STOP_REASONS: Readonly<Record<string, LlmStopReason>> = { end_turn: "end", max_tokens: "max-tokens", refusal: "refusal" };

/**
 * Block types this text-only milestone understands. Text is the answer. Thinking and redacted
 * thinking are the model's reasoning: their text is omitted by default and they carry signatures, so
 * they are never shown or forwarded. Any other block (tool use, server tools...) cannot come from a
 * request that declares no tools, so it makes the whole response invalid rather than being dropped.
 */
const HIDDEN_BLOCKS: readonly string[] = ["thinking", "redacted_thinking"];

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
/** A token count as reported, or null when absent or not a count: never estimated, never zero by default. */
const tokens = (v: unknown): number | null => (typeof v === "number" && Number.isSafeInteger(v) && v >= 0 ? v : null);

export function fromAnthropicMessage(raw: unknown, expectedModel: string): MappedResponse {
  if (!isRecord(raw) || raw.type !== "message" || raw.role !== "assistant") return { ok: false, problem: "not-a-message" };
  // The approved model was requested by its exact id; anything else answering is not accepted.
  if (raw.model !== expectedModel) return { ok: false, problem: "unexpected-model" };
  if (!Array.isArray(raw.content)) return { ok: false, problem: "no-content" };
  const parts: string[] = [];
  for (const block of raw.content) {
    if (!isRecord(block) || typeof block.type !== "string") return { ok: false, problem: "malformed-block" };
    if (block.type === "text") {
      if (typeof block.text !== "string") return { ok: false, problem: "malformed-block" };
      parts.push(block.text);
    } else if (!HIDDEN_BLOCKS.includes(block.type)) {
      return { ok: false, problem: `unexpected-block:${block.type.slice(0, 40)}` };
    }
  }
  const usage = isRecord(raw.usage) ? raw.usage : {};
  const stopReason = typeof raw.stop_reason === "string" ? (STOP_REASONS[raw.stop_reason] ?? "other") : "other";
  return {
    ok: true,
    output: {
      model: expectedModel,
      // Consecutive text blocks are one answer split by the API (e.g. around citations); joined as is.
      text: parts.join(""),
      stopReason,
      usage: { inputTokens: tokens(usage.input_tokens), outputTokens: tokens(usage.output_tokens), cacheReadInputTokens: tokens(usage.cache_read_input_tokens), cacheWriteInputTokens: tokens(usage.cache_creation_input_tokens) },
      providerRequestId: typeof raw._request_id === "string" && raw._request_id.length <= 200 ? raw._request_id : null,
    },
  };
}
// #endregion

// #region anthropic-stream
/**
 * Translates the Messages API's raw stream events into provider-neutral stream events, one event at a
 * time, treating each one as untrusted `unknown`. The rules match fromAnthropicMessage:
 *
 * - `message_start` must come first and name exactly the requested model. Its usage holds the input
 *   tokens.
 * - Text blocks stream as `text`. Thinking and redacted-thinking blocks only show that the model is
 *   working (`activity`): with thinking display omitted they carry empty deltas and signatures, and
 *   they are never forwarded either way. Any other block type invalidates the stream.
 * - `message_delta` carries the stop reason and cumulative usage. The last report wins; nothing is
 *   estimated from the text.
 * - `message_stop` ends the stream with one `final` event. Its output has the same shape as the
 *   non-streaming response, and its text is exactly the text deltas joined.
 * - `ping` and unknown event types are only activity, as the docs require of clients ("handle unknown
 *   event types gracefully"). Events after `message_stop` are ignored.
 *
 * Error events never reach this function: the SDK turns them into thrown APIErrors.
 */
export interface AnthropicStreamMapper {
  push(raw: unknown): { readonly ok: true; readonly events: readonly ProviderStreamEvent[] } | { readonly ok: false; readonly problem: string };
  /** Whether `message_stop` has been seen. */
  readonly finished: () => boolean;
}

export function createAnthropicStreamMapper(expectedModel: string, providerRequestId: string | null): AnthropicStreamMapper {
  let started = false;
  let finished = false;
  // Block types by stream index; a plain array, because indexes are small and dense.
  const blocks: ("text" | "hidden")[] = [];
  const parts: string[] = [];
  let stopReason: LlmStopReason = "other";
  let usage = { inputTokens: null as number | null, outputTokens: null as number | null, cacheReadInputTokens: null as number | null, cacheWriteInputTokens: null as number | null };
  const activity: readonly ProviderStreamEvent[] = [{ type: "activity" }];
  const bad = (problem: string) => ({ ok: false as const, problem });
  const ok = (events: readonly ProviderStreamEvent[]) => ({ ok: true as const, events });
  const readUsage = (u: unknown) => {
    if (!isRecord(u)) return;
    // Cumulative counts: a later report replaces an earlier one; an absent or null field keeps it.
    usage = {
      inputTokens: tokens(u.input_tokens) ?? usage.inputTokens,
      outputTokens: tokens(u.output_tokens) ?? usage.outputTokens,
      cacheReadInputTokens: tokens(u.cache_read_input_tokens) ?? usage.cacheReadInputTokens,
      cacheWriteInputTokens: tokens(u.cache_creation_input_tokens) ?? usage.cacheWriteInputTokens,
    };
  };
  const indexOf = (v: unknown) => (typeof v === "number" && Number.isSafeInteger(v) && v >= 0 && v < 1_000 ? v : null);

  return {
    finished: () => finished,
    push(raw) {
      if (finished) return ok([]);
      if (!isRecord(raw) || typeof raw.type !== "string") return bad("malformed-event");
      if (!started) {
        if (raw.type === "ping") return ok(activity);
        if (raw.type !== "message_start") return bad("missing-message-start");
        const message = raw.message;
        if (!isRecord(message) || message.role !== "assistant") return bad("malformed-message-start");
        if (message.model !== expectedModel) return bad("unexpected-model");
        started = true;
        readUsage(message.usage);
        return ok(activity);
      }
      switch (raw.type) {
        case "content_block_start": {
          const index = indexOf(raw.index);
          const block = raw.content_block;
          if (index === null || blocks[index] !== undefined || !isRecord(block) || typeof block.type !== "string") return bad("malformed-block-start");
          if (block.type === "text") {
            if (typeof block.text !== "string") return bad("malformed-block-start");
            blocks[index] = "text";
            if (block.text === "") return ok(activity);
            parts.push(block.text);
            return ok([{ type: "text", text: block.text }]);
          }
          if (HIDDEN_BLOCKS.includes(block.type)) {
            blocks[index] = "hidden";
            return ok(activity);
          }
          return bad(`unexpected-block:${block.type.slice(0, 40)}`);
        }
        case "content_block_delta": {
          const index = indexOf(raw.index);
          const delta = raw.delta;
          const kind = index === null ? undefined : blocks[index];
          if (kind === undefined || !isRecord(delta) || typeof delta.type !== "string") return bad("malformed-block-delta");
          if (kind === "text" && delta.type === "text_delta") {
            if (typeof delta.text !== "string") return bad("malformed-block-delta");
            if (delta.text === "") return ok(activity);
            parts.push(delta.text);
            return ok([{ type: "text", text: delta.text }]);
          }
          // Citations on text are not shown in this milestone; reasoning deltas are never shown.
          if (kind === "text" && delta.type === "citations_delta") return ok(activity);
          if (kind === "hidden" && (delta.type === "thinking_delta" || delta.type === "signature_delta")) return ok(activity);
          return bad(`unexpected-delta:${delta.type.slice(0, 40)}`);
        }
        case "content_block_stop":
          return indexOf(raw.index) === null ? bad("malformed-block-stop") : ok(activity);
        case "message_delta": {
          const delta = raw.delta;
          if (isRecord(delta) && typeof delta.stop_reason === "string") stopReason = STOP_REASONS[delta.stop_reason] ?? "other";
          readUsage(raw.usage);
          return ok(activity);
        }
        case "message_stop": {
          finished = true;
          return ok([{ type: "final", output: { model: expectedModel, text: parts.join(""), stopReason, usage, providerRequestId: providerRequestId !== null && providerRequestId.length <= 200 ? providerRequestId : null } satisfies ProviderOutput }]);
        }
        case "message_start":
          return bad("repeated-message-start");
        default:
          // ping, and event types added after this code was written.
          return ok(activity);
      }
    },
  };
}
// #endregion
