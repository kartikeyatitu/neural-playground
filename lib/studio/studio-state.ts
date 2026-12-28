/**
 * Prompt Studio state: a pure reducer and a derived view, no React. The draft is what the learner
 * edits; the request is derived from it every render and validated with the same functions the
 * server uses (parseLlmRequest, checkLimits). A run either ends locally (invalid, not sent) or sends
 * the request and waits for the server's outcome; responses, token counts and latency only ever come
 * from the server's answer, never from here.
 */
import { STUDIO_EXAMPLE } from "../../content/prompt-engineering/studio-presets";
import type { EffortLevel, LlmFieldError, LlmRole, LlmStopReason } from "../llm/contract";
import { findModel, settingControls, type ModelCapabilities, type SettingControl } from "../llm/models";
import { checkLimits, codePointLength, DEFAULT_POLICY, effectiveEffort, policyWithLimits, type ExecutionLimits, type RequestPolicy } from "../llm/policy";
import { parseLlmRequest } from "../llm/validate";
import { moveItem, removeItem, updateItem } from "../prompting/list-ops";
import type { ExecutionStatus, RemoteOutcome } from "./transport";

// #region studio-state
export interface StudioMessage {
  readonly id: string;
  readonly role: LlmRole;
  readonly content: string;
}

/**
 * The outcome of the last run. Local outcomes are decided in the browser before anything is sent
 * (invalid, blocked when execution is unavailable, access-required when not signed in); remote ones
 * come from the server (see transport.ts). "generating" is the in-flight state.
 */
export type RunOutcome =
  | { readonly kind: "invalid"; readonly errors: readonly LlmFieldError[] }
  | { readonly kind: "blocked"; readonly reason: string }
  | { readonly kind: "generating" }
  | RemoteOutcome;

export interface StudioRun {
  /** Identifies the run, so a late answer can never be attached to a newer one. */
  readonly id: number;
  readonly outcome: RunOutcome;
  /**
   * The exact request the run evaluated (and, when `sent`, the exact body sent), formatted. It is a
   * snapshot: editing the draft afterwards never changes what this run's response belongs to.
   */
  readonly requestJson: string;
  /** Whether the request left the browser. */
  readonly sent: boolean;
  /**
   * Streaming runs only (null otherwise): the answer text received so far, and when its first piece
   * arrived in this browser. It is kept after the run ends, so a cancelled or interrupted stream still
   * shows what arrived, marked as partial.
   */
  readonly stream: { readonly text: string; readonly firstTextMs: number | null } | null;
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
  /** Whether the request asks for a streamed response. Off unless the learner turns it on. */
  readonly stream: boolean;
  readonly lastRun: StudioRun | null;
  /** The id the next run will get. */
  readonly nextRunId: number;
  /** What the server said about execution; unavailable until it says otherwise. */
  readonly execution: ExecutionStatus;
  /**
   * Shown in Model settings when the draft's settings were changed to fit the server's limits, so the
   * change is never silent. Cleared when the learner changes a setting.
   */
  readonly settingsNotice: string | null;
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
  | { type: "stream"; on: boolean }
  /** Streamed text for the in-flight run `runId`; `atMs` is browser time since the request was sent. */
  | { type: "delta"; runId: number; text: string; atMs: number }
  | { type: "run"; policy: RequestPolicy }
  | { type: "execution"; status: ExecutionStatus }
  | { type: "remote"; runId: number; outcome: RemoteOutcome }
  | { type: "reset" };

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
    stream: false,
    lastRun: null,
    nextRunId: 1,
    execution: { executionAvailable: false, signedIn: false, limits: null },
    settingsNotice: null,
    announcement: "",
  };
}

/**
 * The policy the Studio checks drafts against: the server's published limits when it has sent them,
 * otherwise the default policy (execution is then unavailable and nothing can be sent anyway). Only
 * for offering settings and instant feedback; the server checks every request again.
 */
export function studioPolicy(execution: ExecutionStatus): RequestPolicy {
  return execution.limits ? policyWithLimits(DEFAULT_POLICY, execution.limits) : DEFAULT_POLICY;
}

/**
 * The effort a draft should hold for a model: the current choice while it is still offered, "model
 * default" when that default is allowed, otherwise the lowest offered level (the cheapest).
 */
function fitEffort(model: ModelCapabilities | null, effort: EffortLevel | null, allowed: readonly EffortLevel[]): EffortLevel | null {
  if (!model?.effort) return null;
  const offered = model.effort.levels.filter((l) => allowed.includes(l));
  if (effort !== null && offered.includes(effort)) return effort;
  if (offered.includes(model.effort.defaultLevel)) return null;
  return offered[0] ?? effort;
}

/**
 * Fits the draft's settings to published limits: a model the server does not allow becomes its
 * default model, effort follows fitEffort, and an output cap above the limit is lowered to it. The
 * messages are never touched, and neither is the last run: what was sent stays exactly as sent.
 * Returns the changes in words, so the caller can show them.
 */
export function fitDraftToLimits(state: StudioState, limits: ExecutionLimits): { readonly state: StudioState; readonly changes: readonly string[] } {
  const changes: string[] = [];
  const modelId = limits.allowedModels.includes(state.model) ? state.model : limits.defaultModel;
  const model = findModel(modelId);
  if (modelId !== state.model) changes.push(`model ${model?.displayName ?? modelId}`);
  const effort = fitEffort(model, state.effort, limits.allowedEffort);
  if (effort !== state.effort) changes.push(effort === null ? "effort: model default" : `effort ${effort}`);
  const cap = Math.min(limits.maxOutputTokens, model?.maxOutputTokens ?? limits.maxOutputTokens);
  const typed = state.maxOutputTokens.trim();
  const tooHigh = /^\d{1,7}$/.test(typed) && Number(typed) > cap;
  if (tooHigh) changes.push(`maximum output ${cap.toLocaleString("en-US")} tokens`);
  // Streaming stays on only where the server allows it and the model supports it.
  const stream = state.stream && limits.streaming && model?.streaming === true;
  if (stream !== state.stream) changes.push("streaming off");
  return { state: { ...state, model: modelId, effort, maxOutputTokens: tooHigh ? String(cap) : state.maxOutputTokens, stream }, changes };
}

const limitsNotice = (changes: readonly string[]) => (changes.length === 0 ? null : `Adjusted to this server's limits: ${changes.join(", ")}.`);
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
    stream: state.stream,
  };
}

export type RunPlan = { readonly kind: "local"; readonly outcome: RunOutcome } | { readonly kind: "send"; readonly body: Record<string, unknown> };

/** How requests are shown and snapshotted: formatted JSON, the same in the inspector and the run. */
export const formatRequest = (request: Record<string, unknown>) => JSON.stringify(request, null, 2);

/**
 * What Run should do. Validation and limits are checked in the browser first (instant feedback; the
 * server checks again and is the authority). Nothing is sent unless the server has said execution is
 * available and this browser is signed in.
 */
export function planRun(state: StudioState, policy: RequestPolicy): RunPlan {
  const body = buildStudioRequest(state);
  const parsed = parseLlmRequest(body);
  if (!parsed.ok) return { kind: "local", outcome: { kind: "invalid", errors: parsed.errors } };
  const limits = checkLimits(parsed.value, policy);
  if (limits.length > 0) return { kind: "local", outcome: { kind: "invalid", errors: limits } };
  if (!state.execution.executionAvailable) return { kind: "local", outcome: { kind: "blocked", reason: "Model execution is not available yet." } };
  if (!state.execution.signedIn) return { kind: "local", outcome: { kind: "access-required", message: "Sign in with an access code to run prompts." } };
  return { kind: "send", body };
}

/** The live-region sentence for an outcome. */
export function announceOutcome(outcome: RunOutcome): string {
  switch (outcome.kind) {
    case "invalid":
      return `The request has ${outcome.errors.length} ${outcome.errors.length === 1 ? "problem" : "problems"}.`;
    case "blocked":
      return `Not sent. ${outcome.reason}`;
    case "generating":
      return "Generating. The request was sent.";
    case "access-required":
      return "Access required. Sign in with an access code.";
    case "completed":
      return "The response arrived.";
    case "rejected":
      return `The server rejected the request. ${outcome.message}`;
    case "rate-limited":
      return `Rate limited${outcome.source === "provider" ? " by the model provider" : ""}. ${outcome.retryAfterSeconds === null ? "Try again shortly." : `Try again in ${outcome.retryAfterSeconds} seconds.`}`;
    case "cancelled":
      return "The request was cancelled.";
    case "timed-out":
      return `Timed out. ${outcome.message}`;
    case "provider-unavailable":
      return `Provider unavailable. ${outcome.message}`;
    case "unavailable":
      return `Not completed. ${outcome.message}`;
    case "interrupted":
      return `Interrupted. ${outcome.message}`;
  }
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
      // A different model may not offer the chosen effort: fall back to its default, or the lowest
      // level allowed when the default is not.
      const model = findModel(action.model);
      const effort = fitEffort(model, state.effort, studioPolicy(state.execution).allowedEffort);
      return { ...state, model: action.model, effort, stream: state.stream && model?.streaming === true, settingsNotice: null, announcement: `Model set to ${model?.displayName ?? action.model}.` };
    }
    case "effort":
      return { ...state, effort: action.effort, settingsNotice: null, announcement: "" };
    case "maxOutputTokens":
      return { ...state, maxOutputTokens: action.value, settingsNotice: null, announcement: "" };
    case "stream":
      return { ...state, stream: action.on, settingsNotice: null, announcement: action.on ? "Streaming on." : "Streaming off." };
    case "delta": {
      // Only the in-flight streaming run takes text; anything for another run is dropped.
      const run = state.lastRun;
      if (run?.outcome.kind !== "generating" || run.id !== action.runId || run.stream === null || action.text === "") return state;
      const stream = { text: run.stream.text + action.text, firstTextMs: run.stream.firstTextMs ?? action.atMs };
      // The first text changes the status from Waiting to Generating, which is announced once.
      return { ...state, lastRun: { ...run, stream }, announcement: run.stream.text === "" ? "Generating. Text is arriving." : state.announcement };
    }
    case "run": {
      // A second Run while one is in flight is ignored; the button is disabled too.
      if (state.lastRun?.outcome.kind === "generating") return state;
      const plan = planRun(state, action.policy);
      const outcome: RunOutcome = plan.kind === "local" ? plan.outcome : { kind: "generating" };
      const lastRun: StudioRun = { id: state.nextRunId, outcome, requestJson: formatRequest(buildStudioRequest(state)), sent: plan.kind === "send", stream: plan.kind === "send" && plan.body.stream === true ? { text: "", firstTextMs: null } : null };
      return { ...state, lastRun, nextRunId: state.nextRunId + 1, announcement: announceOutcome(outcome) };
    }
    case "remote":
      // Only the in-flight run can receive a server outcome; an answer for any other run is dropped.
      if (state.lastRun?.outcome.kind !== "generating" || state.lastRun.id !== action.runId) return state;
      return { ...state, lastRun: { ...state.lastRun, outcome: action.outcome }, execution: action.outcome.kind === "access-required" ? { ...state.execution, signedIn: false } : state.execution, announcement: announceOutcome(action.outcome) };
    case "execution": {
      // New or changed limits fit the draft to them, visibly; the last run (and a run still in
      // flight) keeps exactly what it sent. Unchanged limits leave the draft alone.
      const limits = action.status.limits;
      const changed = limits !== null && JSON.stringify(limits) !== JSON.stringify(state.execution.limits);
      const fitted = changed ? fitDraftToLimits(state, limits) : { state, changes: [] };
      const notice = changed ? limitsNotice(fitted.changes) : state.settingsNotice;
      const said = [action.status.signedIn && !state.execution.signedIn ? "Signed in." : "", changed && notice ? notice : ""].filter((t) => t !== "").join(" ");
      return { ...fitted.state, execution: action.status, settingsNotice: notice, announcement: said === "" ? state.announcement : said };
    }
    case "reset": {
      // Keeps the run counter, so an answer to a run from before the reset can never match.
      const limits = state.execution.limits;
      const fresh: StudioState = { ...initialStudioState(limits?.defaultModel ?? DEFAULT_POLICY.defaultModel), nextRunId: state.nextRunId, execution: state.execution };
      const fitted = limits ? fitDraftToLimits(fresh, limits) : { state: fresh, changes: [] };
      const notice = limitsNotice(fitted.changes);
      return { ...fitted.state, settingsNotice: notice, announcement: `Example request restored.${notice ? ` ${notice}` : ""}` };
    }
  }
}
// #endregion

// #region studio-view
/**
 * Before the first run the status says whether a run could execute ("ready"), needs a sign-in
 * ("access-required") or cannot execute on this deployment ("execution-unavailable"). After a run it
 * is that run's outcome. Validation is synchronous in the browser and on the server, so it has no
 * separate visible state: it is part of "generating" once the request is sent.
 */
export type ResponseStatus = "ready" | "execution-unavailable" | "waiting" | RunOutcome["kind"];

/** One label per status, shared by the Response panel and the request inspector. */
export const STATUS_LABELS: Readonly<Record<ResponseStatus, string>> = {
  ready: "Ready",
  "execution-unavailable": "Execution unavailable",
  invalid: "Needs changes",
  blocked: "Not sent",
  waiting: "Waiting for response",
  generating: "Generating",
  "access-required": "Access required",
  completed: "Completed",
  rejected: "Request rejected",
  "rate-limited": "Rate limited",
  cancelled: "Cancelled",
  "timed-out": "Timed out",
  "provider-unavailable": "Provider unavailable",
  unavailable: "Server unavailable",
  interrupted: "Interrupted",
};

/** Stop reasons in words, for the response metrics. */
export const STOP_REASON_LABELS: Readonly<Record<LlmStopReason, string>> = {
  end: "Finished (end of turn)",
  "max-tokens": "Reached the output-token limit",
  refusal: "Declined (refusal)",
  other: "Other",
};

export interface StudioView {
  readonly requestJson: string;
  readonly model: ModelCapabilities | null;
  readonly controls: readonly SettingControl[];
  /** Effort levels offered: the model's levels that the policy allows. */
  readonly effortOptions: readonly EffortLevel[];
  /** Whether "model default" may be offered: the model's default level is allowed (or still selected). */
  readonly offerModelDefault: boolean;
  /** Where the limits come from: the server's published limits, or the Studio's default policy. */
  readonly limitsSource: "server" | "studio-default";
  readonly settingsNotice: string | null;
  /** The level that would run, explicit or the model's default. */
  readonly effectiveEffort: EffortLevel | null;
  readonly maxOutputCap: number;
  readonly inputCharacters: number;
  readonly status: ResponseStatus;
  /** A request is in flight (Waiting for response or Generating): Run is disabled and Cancel is offered. */
  readonly running: boolean;
  /** The draft changed since the last run, so the shown outcome describes an older request. */
  readonly stale: boolean;
  /** The exact request the last run sent, or null when nothing has been sent. */
  readonly submittedJson: string | null;
  /** Field errors of the current draft, shown after the first run (not while typing a new message). */
  readonly errors: readonly LlmFieldError[];
  /** Whether the Streaming control can be used, and if not, why not. */
  readonly streamControl: { readonly available: boolean; readonly reason: string };
  /**
   * A streaming run's text, while it arrives and after it ends; null for non-streaming runs.
   * `partial` marks text from a stream that did not complete.
   */
  readonly streamed: { readonly text: string; readonly partial: boolean; readonly firstTextMs: number | null } | null;
}

export function deriveStudioView(state: StudioState, policy: RequestPolicy): StudioView {
  const request = buildStudioRequest(state);
  const requestJson = formatRequest(request);
  const model = findModel(state.model);
  const parsed = parseLlmRequest(request);
  const errors = parsed.ok ? checkLimits(parsed.value, policy) : parsed.errors;
  const lastRun = state.lastRun;
  return {
    requestJson,
    model,
    controls: model ? settingControls(model) : [],
    effortOptions: model?.effort ? model.effort.levels.filter((l) => policy.allowedEffort.includes(l)) : [],
    offerModelDefault: model?.effort ? policy.allowedEffort.includes(model.effort.defaultLevel) || state.effort === null : false,
    limitsSource: state.execution.limits ? "server" : "studio-default",
    settingsNotice: state.settingsNotice,
    effectiveEffort: parsed.ok && model ? (effectiveEffort(parsed.value, model) ?? null) : (state.effort ?? model?.effort?.defaultLevel ?? null),
    maxOutputCap: Math.min(policy.maxOutputTokens, model?.maxOutputTokens ?? policy.maxOutputTokens),
    inputCharacters: codePointLength(state.system ?? "") + state.messages.reduce((n, m) => n + codePointLength(m.content), 0),
    status: lastRun ? (lastRun.outcome.kind === "generating" && lastRun.stream?.text === "" ? "waiting" : lastRun.outcome.kind) : !state.execution.executionAvailable ? "execution-unavailable" : state.execution.signedIn ? "ready" : "access-required",
    running: lastRun?.outcome.kind === "generating",
    streamControl: !state.execution.limits ? { available: false, reason: "Model execution is unavailable here." } : !state.execution.limits.streaming ? { available: false, reason: "This server has not enabled streaming." } : model?.streaming !== true ? { available: false, reason: `${model?.displayName ?? "This model"} does not support streaming.` } : { available: true, reason: "" },
    streamed: lastRun?.stream ? { text: lastRun.stream.text, partial: lastRun.outcome.kind !== "completed" && lastRun.outcome.kind !== "generating" && lastRun.stream.text !== "", firstTextMs: lastRun.stream.firstTextMs } : null,
    stale: lastRun !== null && lastRun.requestJson !== requestJson,
    submittedJson: lastRun?.sent ? lastRun.requestJson : null,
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
