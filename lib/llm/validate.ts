/**
 * Runtime validation: turns untrusted `unknown` input (a parsed JSON body, or a draft handed from a
 * lesson) into an `LlmRequest`, or into field errors. It never throws on bad input and never echoes
 * large input back. Settings are checked against the chosen model's capabilities, so a setting the
 * model does not accept is rejected here rather than by the provider.
 *
 * Shape and capability only; size limits and the allowlist are the policy's job (policy.ts). Work is
 * bounded first by the hard ceilings, so hostile input cannot make validation itself expensive.
 */
import { EFFORT_LEVELS, type EffortLevel, type LlmFieldError, type LlmMessage, type LlmRequest, type LlmSettings } from "./contract";
import { findModel, type ModelCapabilities } from "./models";
import { POLICY_CEILINGS } from "./policy";

// #region validate-helpers
export type ParseResult = { readonly ok: true; readonly value: LlmRequest } | { readonly ok: false; readonly errors: readonly LlmFieldError[] };

const REQUEST_KEYS = ["model", "system", "messages", "settings", "stream"] as const;
const MESSAGE_KEYS = ["role", "content"] as const;
const SETTING_KEYS = ["maxOutputTokens", "effort", "temperature", "topP", "topK"] as const;
/** At most two UTF-16 units per code point, so this bounds any string before it is examined further. */
const MAX_STRING_UNITS = POLICY_CEILINGS.maxInputCharacters * 2;
const MAX_ERRORS = 20;
/** An object with more own keys than this is rejected as a whole, without listing each key. */
const MAX_OBJECT_KEYS = 32;
/** At most this many unknown keys are named individually per object. */
const MAX_NAMED_UNKNOWN_KEYS = 5;

/** A plain object: not null, not an array, and created as an object literal or by JSON.parse. */
function isRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const proto: unknown = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

/**
 * Reports own keys outside the allowed list (`Object.keys` includes an own "__proto__" key from
 * JSON.parse). Bounded: an object with very many keys gets one error, and at most a few unknown keys
 * are named, so hostile input cannot make validation build thousands of error objects.
 */
function reportUnknownKeys(record: Record<string, unknown>, allowed: readonly string[], prefix: string, errors: LlmFieldError[]): void {
  const keys = Object.keys(record);
  const at = (key: string) => (prefix === "" ? key.slice(0, 40) : `${prefix}.${key.slice(0, 40)}`);
  if (keys.length > MAX_OBJECT_KEYS) {
    errors.push({ path: prefix, message: `has ${keys.length} fields; at most ${MAX_OBJECT_KEYS} are read.` });
    return;
  }
  const unknown = keys.filter((k) => !allowed.includes(k));
  for (const key of unknown.slice(0, MAX_NAMED_UNKNOWN_KEYS)) errors.push({ path: at(key), message: "is not a known field." });
  if (unknown.length > MAX_NAMED_UNKNOWN_KEYS) errors.push({ path: prefix, message: `has ${unknown.length - MAX_NAMED_UNKNOWN_KEYS} more unknown fields.` });
}

/** Text the provider can accept: well-formed UTF-16 and no NUL characters. */
function textProblem(value: string): string | null {
  if (value.length > MAX_STRING_UNITS) return "is too long.";
  if (!value.isWellFormed()) return "contains an unpaired surrogate (malformed text).";
  if (value.includes("\u0000")) return "contains a NUL character.";
  return null;
}

/** Property read that ignores inherited properties such as `toString`. */
function own(record: Record<string, unknown>, key: string): unknown {
  return Object.hasOwn(record, key) ? record[key] : undefined;
}
// #endregion

// #region parse-settings
function parseSettings(value: unknown, model: ModelCapabilities | null, errors: LlmFieldError[]): LlmSettings | null {
  if (!isRecord(value)) {
    errors.push({ path: "settings", message: "settings must be an object." });
    return null;
  }
  reportUnknownKeys(value, SETTING_KEYS, "settings", errors);
  const max = own(value, "maxOutputTokens");
  const limit = model?.maxOutputTokens ?? POLICY_CEILINGS.maxOutputTokens;
  if (typeof max !== "number" || !Number.isSafeInteger(max) || max < 1 || max > limit) errors.push({ path: "settings.maxOutputTokens", message: `must be a whole number from 1 to ${limit}.` });

  let effort: EffortLevel | undefined;
  const rawEffort = own(value, "effort");
  if (rawEffort !== undefined) {
    const level = EFFORT_LEVELS.find((l) => l === rawEffort);
    if (!level) errors.push({ path: "settings.effort", message: `must be one of ${EFFORT_LEVELS.join(", ")}.` });
    else if (model && !model.effort) errors.push({ path: "settings.effort", message: `${model.displayName} has no effort setting.` });
    else if (model?.effort && !model.effort.levels.includes(level)) errors.push({ path: "settings.effort", message: `${model.displayName} does not support effort "${level}".` });
    else effort = level;
  }

  // Sampling parameters are accepted only when the model's capabilities list them.
  const sampling: { temperature?: number; topP?: number; topK?: number } = {};
  for (const key of ["temperature", "topP", "topK"] as const) {
    const raw = own(value, key);
    if (raw === undefined) continue;
    if (model && !model.sampling.includes(key)) {
      errors.push({ path: `settings.${key}`, message: `${model.displayName} does not accept ${key}; remove it.` });
      continue;
    }
    const valid = typeof raw === "number" && Number.isFinite(raw) && (key === "topK" ? Number.isSafeInteger(raw) && raw >= 1 : raw >= 0 && raw <= 1);
    if (!valid) errors.push({ path: `settings.${key}`, message: key === "topK" ? "must be a whole number of at least 1." : "must be a number from 0 to 1." });
    else sampling[key] = raw;
  }
  if (typeof max !== "number") return null;
  return { maxOutputTokens: max, ...(effort === undefined ? {} : { effort }), ...sampling };
}
// #endregion

// #region parse-request
function parseMessages(value: unknown, model: ModelCapabilities | null, errors: LlmFieldError[]): LlmMessage[] {
  if (!Array.isArray(value)) {
    errors.push({ path: "messages", message: "messages must be an array." });
    return [];
  }
  if (value.length === 0) errors.push({ path: "messages", message: "Add at least one message." });
  if (value.length > POLICY_CEILINGS.maxMessages) {
    errors.push({ path: "messages", message: `At most ${POLICY_CEILINGS.maxMessages} messages can be sent.` });
    return [];
  }
  const messages: LlmMessage[] = [];
  // An index loop, not forEach: forEach skips the holes of a sparse array, which would drop a message silently.
  for (let i = 0; i < value.length; i += 1) {
    const path = `messages[${i}]`;
    const item: unknown = i in value ? value[i] : undefined;
    if (!isRecord(item)) {
      errors.push({ path, message: i in value ? "must be an object with role and content." : "is missing (sparse array)." });
      continue;
    }
    reportUnknownKeys(item, MESSAGE_KEYS, path, errors);
    const role = own(item, "role");
    const content = own(item, "content");
    if (role !== "user" && role !== "assistant") errors.push({ path: `${path}.role`, message: 'must be "user" or "assistant". Put system instructions in "system".' });
    if (typeof content !== "string") errors.push({ path: `${path}.content`, message: "must be text." });
    else {
      const problem = content.trim() === "" ? "is empty." : textProblem(content);
      if (problem) errors.push({ path: `${path}.content`, message: problem });
    }
    if ((role === "user" || role === "assistant") && typeof content === "string") messages.push({ role, content });
  }
  // Conversation shape: starts with the user, alternates, and ends with the user unless the model accepts prefill.
  if (messages.length === value.length && messages.length > 0) {
    if (messages[0]?.role !== "user") errors.push({ path: "messages[0].role", message: "The first message must be from the user." });
    messages.forEach((m, i) => {
      if (i > 0 && messages[i - 1]?.role === m.role) errors.push({ path: `messages[${i}].role`, message: "Roles must alternate between user and assistant." });
    });
    const last = messages[messages.length - 1];
    if (last?.role === "assistant" && model && !model.assistantPrefill) errors.push({ path: `messages[${messages.length - 1}].role`, message: `${model.displayName} does not accept a final assistant message (prefill); end with a user message.` });
  }
  return messages;
}

/**
 * Parses an unknown value into an LlmRequest. The model is resolved first, so settings and message
 * rules can follow its capabilities; an unknown model still gets every other field checked.
 */
export function parseLlmRequest(input: unknown, registry?: readonly ModelCapabilities[]): ParseResult {
  const errors: LlmFieldError[] = [];
  if (!isRecord(input)) return { ok: false, errors: [{ path: "", message: "The request must be a JSON object." }] };
  reportUnknownKeys(input, REQUEST_KEYS, "", errors);

  const rawModel = own(input, "model");
  const model = typeof rawModel === "string" && rawModel.length <= 100 ? findModel(rawModel, registry) : null;
  if (typeof rawModel !== "string" || rawModel === "") errors.push({ path: "model", message: "Choose a model." });
  else if (!model) errors.push({ path: "model", message: "is not a known model." });

  const rawSystem = own(input, "system");
  let system: string | undefined;
  if (rawSystem !== undefined) {
    if (typeof rawSystem !== "string") errors.push({ path: "system", message: "must be text." });
    else {
      const problem = textProblem(rawSystem);
      if (problem) errors.push({ path: "system", message: problem });
      else if (rawSystem.trim() !== "") system = rawSystem;
    }
  }

  const messages = parseMessages(own(input, "messages"), model, errors);
  const settings = parseSettings(own(input, "settings"), model, errors);
  const stream = own(input, "stream");
  if (stream !== undefined && typeof stream !== "boolean") errors.push({ path: "stream", message: "must be true or false." });

  if (errors.length > 0 || !model || !settings) return { ok: false, errors: errors.slice(0, MAX_ERRORS) };
  return { ok: true, value: { model: model.id, ...(system === undefined ? {} : { system }), messages, settings, stream: stream === true } };
}
// #endregion
