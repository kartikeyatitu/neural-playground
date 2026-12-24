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
import type { ProviderCall } from "../provider";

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
