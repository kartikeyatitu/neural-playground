/**
 * Prompt Studio state: a pure reducer and a derived view, no React. The draft is what the learner
 * edits; the request is derived from it every render and validated with the same functions the
 * server will use (parseLlmRequest, checkLimits, checkPolicy). This milestone has no network: a run
 * validates the request and records why it could not be sent. No response, token count or latency is
 * ever produced here.
 */
import { STUDIO_EXAMPLE } from "../../content/prompt-engineering/studio-presets";
import type { EffortLevel, LlmFieldError, LlmRole } from "../llm/contract";
import { findModel, settingControls, type ModelCapabilities, type SettingControl } from "../llm/models";
import { checkLimits, checkPolicy, codePointLength, effectiveEffort, type RequestPolicy } from "../llm/policy";
import { parseLlmRequest } from "../llm/validate";
import { moveItem, removeItem, updateItem } from "../prompting/list-ops";

// #region studio-state
export interface StudioMessage {
  readonly id: string;
  readonly role: LlmRole;
  readonly content: string;
}

/** Why the last run did not reach a model. There is no "completed" outcome in this milestone. */
export type RunOutcome =
  | { readonly kind: "invalid"; readonly errors: readonly LlmFieldError[] }
  | { readonly kind: "blocked"; readonly reason: string };

export interface StudioRun {
  readonly outcome: RunOutcome;
  /** The exact request JSON the run evaluated, so the view can tell when the draft has changed since. */
  readonly requestJson: string;
}

export interface StudioState {
  /** The SYSTEM card; null when the learner removed it. */
  readonly system: string | null;
  readonly messages: readonly StudioMessage[];
  readonly nextId: number;
  readonly model: string;
  /** Explicit effort, or null for "the model's default". */
  readonly effort: EffortLevel | null;
  /** Kept as typed text and parsed when the request is built, so bad input is reported, not lost. */
  readonly maxOutputTokens: string;
  readonly lastRun: StudioRun | null;
  readonly announcement: string;
}

export type StudioAction =
  | { type: "system"; content: string }
  | { type: "addSystem" }
  | { type: "removeSystem" }
  | { type: "add" }
  | { type: "edit"; id: string; content: string }
  | { type: "role"; id: string; role: LlmRole }
  | { type: "remove"; id: string }
  | { type: "move"; id: string; direction: -1 | 1 }
  | { type: "model"; model: string }
  | { type: "effort"; effort: EffortLevel | null }
  | { type: "maxOutputTokens"; value: string }
  | { type: "run"; policy: RequestPolicy }
  | { type: "reset"; defaultModel: string };

export const ROLE_NAMES: Readonly<Record<LlmRole, string>> = { user: "User", assistant: "Assistant" };

const messageId = (n: number) => `m${n}`;

export function initialStudioState(defaultModel: string): StudioState {
  return {
    system: STUDIO_EXAMPLE.system,
    messages: [{ id: messageId(1), role: "user", content: STUDIO_EXAMPLE.user }],
    nextId: 2,
    model: defaultModel,
    effort: null,
    maxOutputTokens: STUDIO_EXAMPLE.maxOutputTokens,
    lastRun: null,
    announcement: "",
  };
}
// #endregion

// #region studio-request
/**
 * The request the draft describes, exactly as it would be sent. A number field that is not a whole
 * number stays as text, so validation reports it instead of the Studio silently changing it.
 */
export function buildStudioRequest(state: StudioState): Record<string, unknown> {
  const max = /^\d{1,7}$/.test(state.maxOutputTokens.trim()) ? Number(state.maxOutputTokens.trim()) : state.maxOutputTokens;
  return {
    model: state.model,
    ...(state.system !== null && state.system.trim() !== "" ? { system: state.system } : {}),
    messages: state.messages.map((m) => ({ role: m.role, content: m.content })),
    settings: { maxOutputTokens: max, ...(state.effort === null ? {} : { effort: state.effort }) },
    stream: false,
  };
}

/** Validation, then limits, then the kill switch: the order the server will apply. */
export function evaluateRun(state: StudioState, policy: RequestPolicy): RunOutcome {
  const parsed = parseLlmRequest(buildStudioRequest(state));
  if (!parsed.ok) return { kind: "invalid", errors: parsed.errors };
  const limits = checkLimits(parsed.value, policy);
  if (limits.length > 0) return { kind: "invalid", errors: limits };
  const decision = checkPolicy(parsed.value, policy);
  if (!decision.allowed) return { kind: "blocked", reason: decision.disabled ? "Model execution is not available yet." : "The request is outside the server policy." };
  // A valid, allowed request: this milestone still has no transport, so nothing is sent.
  return { kind: "blocked", reason: "Sending requests arrives in a later milestone." };
}
// #endregion

// #region studio-reducer
const position = (messages: readonly StudioMessage[], id: string) => messages.findIndex((m) => m.id === id) + 1;
const other = (role: LlmRole): LlmRole => (role === "user" ? "assistant" : "user");

export function studioReducer(state: StudioState, action: StudioAction): StudioState {
  switch (action.type) {
    case "system":
      return { ...state, system: action.content, announcement: "" };
    case "addSystem":
      return state.system === null ? { ...state, system: "", announcement: "System message added." } : state;
    case "removeSystem":
      return { ...state, system: null, announcement: "System message removed." };
    case "add": {
      // Alternate automatically: the conversation must alternate, so the next role is predictable.
      const last = state.messages[state.messages.length - 1];
      const role = last ? other(last.role) : "user";
      const messages = [...state.messages, { id: messageId(state.nextId), role, content: "" }];
      return { ...state, messages, nextId: state.nextId + 1, announcement: `${ROLE_NAMES[role]} message added as message ${messages.length}.` };
    }
    case "edit":
      return { ...state, messages: updateItem(state.messages, action.id, (m) => ({ ...m, content: action.content })), announcement: "" };
    case "role":
      return { ...state, messages: updateItem(state.messages, action.id, (m) => ({ ...m, role: action.role })), announcement: `Message ${position(state.messages, action.id)} is now ${ROLE_NAMES[action.role]}.` };
    case "remove": {
      const messages = removeItem(state.messages, action.id);
      return { ...state, messages, announcement: `Message ${position(state.messages, action.id)} removed. ${messages.length} ${messages.length === 1 ? "message" : "messages"} left.` };
    }
    case "move": {
      const messages = moveItem(state.messages, action.id, action.direction);
      const from = position(state.messages, action.id);
      const to = position(messages, action.id);
      return { ...state, messages, announcement: from === to ? `Message ${from} cannot move further.` : `Message ${from} moved to position ${to} of ${messages.length}.` };
    }
    case "model": {
      // A different model may not support the chosen effort: fall back to its default.
      const model = findModel(action.model);
      const keep = state.effort !== null && model?.effort?.levels.includes(state.effort) === true;
      return { ...state, model: action.model, effort: keep ? state.effort : null, announcement: `Model set to ${model?.displayName ?? action.model}.` };
    }
    case "effort":
      return { ...state, effort: action.effort, announcement: "" };
    case "maxOutputTokens":
      return { ...state, maxOutputTokens: action.value, announcement: "" };
    case "run": {
      const outcome = evaluateRun(state, action.policy);
      const requestJson = JSON.stringify(buildStudioRequest(state));
      return { ...state, lastRun: { outcome, requestJson }, announcement: outcome.kind === "invalid" ? `The request has ${outcome.errors.length} ${outcome.errors.length === 1 ? "problem" : "problems"}.` : `Not sent. ${outcome.reason}` };
    }
    case "reset":
      return { ...initialStudioState(action.defaultModel), announcement: "Example request restored." };
  }
}
// #endregion

// #region studio-view
export type ResponseStatus = "not-run" | "invalid" | "blocked";

export interface StudioView {
  readonly requestJson: string;
  readonly model: ModelCapabilities | null;
  readonly controls: readonly SettingControl[];
  /** Effort levels offered: the model's levels that the policy allows. */
  readonly effortOptions: readonly EffortLevel[];
  /** The level that would run, explicit or the model's default. */
  readonly effectiveEffort: EffortLevel | null;
  readonly maxOutputCap: number;
  readonly inputCharacters: number;
  readonly status: ResponseStatus;
  /** The draft changed since the last run, so the shown outcome describes an older request. */
  readonly stale: boolean;
  /** Field errors of the current draft, shown after the first run (not while typing a new message). */
  readonly errors: readonly LlmFieldError[];
}

export function deriveStudioView(state: StudioState, policy: RequestPolicy): StudioView {
  const request = buildStudioRequest(state);
  const requestJson = JSON.stringify(request, null, 2);
  const model = findModel(state.model);
  const parsed = parseLlmRequest(request);
  const errors = parsed.ok ? checkLimits(parsed.value, policy) : parsed.errors;
  const lastRun = state.lastRun;
  return {
    requestJson,
    model,
    controls: model ? settingControls(model) : [],
    effortOptions: model?.effort ? model.effort.levels.filter((l) => policy.allowedEffort.includes(l)) : [],
    effectiveEffort: parsed.ok && model ? (effectiveEffort(parsed.value, model) ?? null) : (state.effort ?? model?.effort?.defaultLevel ?? null),
    maxOutputCap: Math.min(policy.maxOutputTokens, model?.maxOutputTokens ?? policy.maxOutputTokens),
    inputCharacters: codePointLength(state.system ?? "") + state.messages.reduce((n, m) => n + codePointLength(m.content), 0),
    status: lastRun ? lastRun.outcome.kind : "not-run",
    stale: lastRun !== null && lastRun.requestJson !== JSON.stringify(request),
    errors: lastRun ? errors : [],
  };
}

const SETTING_NAMES: Readonly<Record<string, string>> = { maxOutputTokens: "Maximum output tokens", effort: "Effort", temperature: "Temperature", topP: "Top P", topK: "Top K" };

/** A field error's path in words: "messages[1].content" becomes "Message 2". */
export function describePath(path: string): string {
  const message = /^messages\[(\d+)\]/.exec(path);
  if (message) return `Message ${Number(message[1]) + 1}`;
  if (path === "system") return "System message";
  if (path.startsWith("settings.")) return SETTING_NAMES[path.slice("settings.".length)] ?? path;
  if (path === "messages") return "Messages";
  if (path === "model") return "Model";
  return "Request";
}
// #endregion
