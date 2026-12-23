/**
 * State of the six Prompting Techniques explorers: one pure reducer per explorer and derived views.
 * No React here, so every transition is unit-tested. IDs come from counters kept in state, so they
 * are stable, never reused, and identical on the server and the client.
 */
import {
  CONFLICTING_DEMONSTRATION,
  DECOMPOSITION_PRESETS,
  DELIMITER_INPUT,
  PERSONAS,
  RESUME_FIELDS,
  SCIM_CONTRADICTION,
  SCIM_EXAMPLES,
  TICKET_DEMONSTRATIONS,
  TICKET_LABELS,
  TICKET_TASK,
  VERIFY_SCENARIOS,
  type VerifyScenarioId,
} from "../../content/prompt-engineering/techniques-presets";
import { buildContrastiveSection, findContrastiveIssues, type ContrastiveExample, type ExampleKind } from "./contrastive";
import { buildDecomposedPrompt, planMultiCall, type TaskStep } from "./decomposition";
import { findInjectionHints, formatDelimited, type DelimiterStyle } from "./delimiters";
import { activeDemonstrations, buildShotPrompt, findDemonstrationIssues, shotTechnique, type Demonstration, type ShotTechnique } from "./demonstrations";
import { moveItem, positionOf, removeItem, updateItem } from "./list-ops";
import { compareUnderPersonas, personaPlacements, type Persona } from "./personas";
import { buildPrompt, textStats } from "./prompt-builder";
import { runGenerateVerify, validateJsonFields, validateLabel, validateReadOnlySql, type ValidationResult } from "./verify";

const moved = (from: number, to: number, count: number, noun: string) =>
  from === to ? `${noun} ${from} cannot move further.` : `${noun} ${from} moved to position ${to} of ${count}.`;

// ── A. Shot comparison ──────────────────────────────────────────────────────

// #region shot-state
export interface ShotState {
  demonstrations: readonly Demonstration[];
  nextId: number;
  instruction: string;
  query: string;
  announcement: string;
}

export type ShotAction =
  | { type: "add" }
  | { type: "edit"; id: string; field: "input" | "output"; text: string }
  | { type: "toggle"; id: string }
  | { type: "remove"; id: string }
  | { type: "move"; id: string; direction: -1 | 1 }
  | { type: "mode"; technique: ShotTechnique }
  | { type: "instruction"; text: string }
  | { type: "query"; text: string }
  | { type: "addConflict" }
  | { type: "reset" };

export function initialShotState(): ShotState {
  return { demonstrations: TICKET_DEMONSTRATIONS, nextId: 7, instruction: TICKET_TASK.instruction, query: TICKET_TASK.query, announcement: "" };
}

/** A mode button only switches demonstrations on or off; the technique shown is always derived from the result. */
function applyMode(demonstrations: readonly Demonstration[], technique: ShotTechnique): Demonstration[] {
  const usable = (d: Demonstration) => d.input.trim() !== "" && d.output.trim() !== "";
  const firstUsable = demonstrations.find(usable)?.id;
  return demonstrations.map((d) => ({ ...d, enabled: technique === "few-shot" ? usable(d) : technique === "one-shot" ? d.id === firstUsable : false }));
}

export function shotReducer(state: ShotState, action: ShotAction): ShotState {
  switch (action.type) {
    case "add":
      return { ...state, demonstrations: [...state.demonstrations, { id: `d${state.nextId}`, input: "", output: "", enabled: true }], nextId: state.nextId + 1, announcement: `Example ${state.demonstrations.length + 1} added.` };
    case "edit":
      return { ...state, demonstrations: updateItem(state.demonstrations, action.id, (d) => ({ ...d, [action.field]: action.text })), announcement: "" };
    case "toggle":
      return { ...state, demonstrations: updateItem(state.demonstrations, action.id, (d) => ({ ...d, enabled: !d.enabled })), announcement: "" };
    case "remove": {
      const demonstrations = removeItem(state.demonstrations, action.id);
      return { ...state, demonstrations, announcement: `Example ${positionOf(state.demonstrations, action.id)} removed. ${demonstrations.length} left.` };
    }
    case "move": {
      const demonstrations = moveItem(state.demonstrations, action.id, action.direction);
      return { ...state, demonstrations, announcement: moved(positionOf(state.demonstrations, action.id), positionOf(demonstrations, action.id), demonstrations.length, "Example") };
    }
    case "mode": {
      const demonstrations = applyMode(state.demonstrations, action.technique);
      return { ...state, demonstrations, announcement: `${activeDemonstrations(demonstrations).length} examples active: ${shotTechnique(activeDemonstrations(demonstrations).length)}.` };
    }
    case "instruction":
      return { ...state, instruction: action.text };
    case "query":
      return { ...state, query: action.text };
    case "addConflict":
      return state.demonstrations.some((d) => d.id === CONFLICTING_DEMONSTRATION.id)
        ? state
        : { ...state, demonstrations: [...state.demonstrations, CONFLICTING_DEMONSTRATION], announcement: "A conflicting example was added." };
    case "reset":
      return { ...initialShotState(), announcement: "Examples restored." };
  }
}

export function deriveShotView(state: ShotState) {
  const active = activeDemonstrations(state.demonstrations);
  const prompt = (demonstrations: readonly Demonstration[]) => buildShotPrompt({ instruction: state.instruction, outputFormat: TICKET_TASK.outputFormat, demonstrations, query: state.query });
  const current = prompt(state.demonstrations);
  // The same task with no examples, for side-by-side comparison.
  const zeroShot = prompt([]);
  return {
    active,
    technique: shotTechnique(active.length),
    prompt: current,
    stats: textStats(current),
    zeroShot,
    zeroShotStats: textStats(zeroShot),
    issues: findDemonstrationIssues(state.demonstrations, TICKET_LABELS),
  };
}
// #endregion

// ── B. Role prompting ───────────────────────────────────────────────────────

export interface PersonaState {
  personas: readonly Persona[];
  /** The two personas compared side by side. */
  left: string;
  right: string;
}

export type PersonaAction = { type: "edit"; id: string; instruction: string } | { type: "select"; side: "left" | "right"; id: string } | { type: "reset" };

export function initialPersonaState(): PersonaState {
  return { personas: PERSONAS, left: "database", right: "security" };
}

export function personaReducer(state: PersonaState, action: PersonaAction): PersonaState {
  switch (action.type) {
    case "edit":
      return { ...state, personas: updateItem(state.personas, action.id, (p) => ({ ...p, instruction: action.instruction })) };
    case "select":
      return state.personas.some((p) => p.id === action.id) ? { ...state, [action.side]: action.id } : state;
    case "reset":
      return initialPersonaState();
  }
}

export function derivePersonaView(state: PersonaState, task: { task: string; context: string; outputFormat: string }) {
  const chosen = [state.left, state.right].map((id) => state.personas.find((p) => p.id === id)).filter((p): p is Persona => p !== undefined);
  const compared = compareUnderPersonas(chosen, task.task, task.context, task.outputFormat);
  const placements = chosen[0] ? personaPlacements(chosen[0], task.task) : null;
  return { compared, placements };
}

// ── C. Contrastive examples ─────────────────────────────────────────────────

export interface ContrastiveState {
  examples: readonly ContrastiveExample[];
  nextId: number;
  announcement: string;
}

export type ContrastiveAction =
  | { type: "add"; kind: ExampleKind }
  | { type: "edit"; id: string; field: "input" | "output" | "explanation"; text: string }
  | { type: "kind"; id: string; kind: ExampleKind }
  | { type: "remove"; id: string }
  | { type: "move"; id: string; direction: -1 | 1 }
  | { type: "addContradiction" }
  | { type: "reset" };

export function initialContrastiveState(): ContrastiveState {
  return { examples: SCIM_EXAMPLES, nextId: 6, announcement: "" };
}

export function contrastiveReducer(state: ContrastiveState, action: ContrastiveAction): ContrastiveState {
  switch (action.type) {
    case "add":
      return { ...state, examples: [...state.examples, { id: `c${state.nextId}`, kind: action.kind, input: "", output: "", explanation: "" }], nextId: state.nextId + 1, announcement: `${action.kind === "positive" ? "GOOD" : "AVOID"} example added.` };
    case "edit":
      return { ...state, examples: updateItem(state.examples, action.id, (e) => ({ ...e, [action.field]: action.text })), announcement: "" };
    case "kind":
      return { ...state, examples: updateItem(state.examples, action.id, (e) => ({ ...e, kind: action.kind })), announcement: "" };
    case "remove": {
      const examples = removeItem(state.examples, action.id);
      return { ...state, examples, announcement: `Example ${positionOf(state.examples, action.id)} removed. ${examples.length} left.` };
    }
    case "move": {
      const examples = moveItem(state.examples, action.id, action.direction);
      return { ...state, examples, announcement: moved(positionOf(state.examples, action.id), positionOf(examples, action.id), examples.length, "Example") };
    }
    case "addContradiction":
      return state.examples.some((e) => e.id === SCIM_CONTRADICTION.id) ? state : { ...state, examples: [...state.examples, SCIM_CONTRADICTION], announcement: "A contradicting example was added." };
    case "reset":
      return { ...initialContrastiveState(), announcement: "Examples restored." };
  }
}

export function deriveContrastiveView(state: ContrastiveState, task: { instruction: string; query: string }) {
  const prompt = [buildPrompt({ task: task.instruction, examples: buildContrastiveSection(state.examples) }), task.query.trim() ? `INPUT\n${task.query.trim()}` : ""].filter((p) => p !== "").join("\n\n");
  return { prompt, stats: textStats(prompt), issues: findContrastiveIssues(state.examples) };
}

// ── D. Delimiters ───────────────────────────────────────────────────────────

export interface DelimiterState {
  style: DelimiterStyle;
  instructions: string;
  title: string;
  content: string;
}

export type DelimiterAction = { type: "style"; style: DelimiterStyle } | { type: "edit"; field: "instructions" | "title" | "content"; text: string } | { type: "reset" };

export function initialDelimiterState(): DelimiterState {
  const doc = DELIMITER_INPUT.documents[0];
  return { style: "xml", instructions: DELIMITER_INPUT.instructions, title: doc?.title ?? "", content: doc?.content ?? "" };
}

export function delimiterReducer(state: DelimiterState, action: DelimiterAction): DelimiterState {
  switch (action.type) {
    case "style":
      return { ...state, style: action.style };
    case "edit":
      return { ...state, [action.field]: action.text };
    case "reset":
      return initialDelimiterState();
  }
}

export function deriveDelimiterView(state: DelimiterState) {
  const prompt = formatDelimited(state.style, { instructions: state.instructions, documents: [{ title: state.title, content: state.content }] });
  return { prompt, stats: textStats(prompt), hints: findInjectionHints(state.content) };
}

// ── E. Task decomposition ───────────────────────────────────────────────────

export interface DecompositionState {
  presetId: "openapi" | "sql";
  steps: readonly TaskStep[];
  nextId: number;
  announcement: string;
}

export type DecompositionAction =
  | { type: "preset"; presetId: "openapi" | "sql" }
  | { type: "add" }
  | { type: "edit"; id: string; field: "title" | "instruction"; text: string }
  | { type: "remove"; id: string }
  | { type: "move"; id: string; direction: -1 | 1 }
  | { type: "reset" };

const decompositionPreset = (id: "openapi" | "sql") => DECOMPOSITION_PRESETS.find((p) => p.id === id) ?? DECOMPOSITION_PRESETS[0];

export function initialDecompositionState(presetId: "openapi" | "sql" = "openapi"): DecompositionState {
  const preset = decompositionPreset(presetId);
  return { presetId, steps: preset?.steps ?? [], nextId: (preset?.steps.length ?? 0) + 1, announcement: "" };
}

export function decompositionReducer(state: DecompositionState, action: DecompositionAction): DecompositionState {
  switch (action.type) {
    case "preset":
      return initialDecompositionState(action.presetId);
    case "add":
      return { ...state, steps: [...state.steps, { id: `s${state.nextId}`, title: "", instruction: "" }], nextId: state.nextId + 1, announcement: `Step ${state.steps.length + 1} added.` };
    case "edit":
      return { ...state, steps: updateItem(state.steps, action.id, (s) => ({ ...s, [action.field]: action.text })), announcement: "" };
    case "remove": {
      const steps = removeItem(state.steps, action.id);
      return { ...state, steps, announcement: `Step ${positionOf(state.steps, action.id)} removed. ${steps.length} left.` };
    }
    case "move": {
      const steps = moveItem(state.steps, action.id, action.direction);
      return { ...state, steps, announcement: moved(positionOf(state.steps, action.id), positionOf(steps, action.id), steps.length, "Step") };
    }
    case "reset":
      return { ...initialDecompositionState(state.presetId), announcement: "Steps restored." };
  }
}

export function deriveDecompositionView(state: DecompositionState) {
  const preset = decompositionPreset(state.presetId);
  const goal = preset?.goal ?? "";
  const prompt = buildDecomposedPrompt(goal, state.steps, preset?.context ?? "", preset?.outputFormat ?? "");
  return { goal, prompt, stats: textStats(prompt), calls: planMultiCall(goal, state.steps) };
}

// ── F. Generate and verify ──────────────────────────────────────────────────

export interface VerifyState {
  scenarioId: VerifyScenarioId;
  candidates: readonly string[];
  maxAttempts: number;
}

export type VerifyAction = { type: "scenario"; id: VerifyScenarioId } | { type: "candidate"; index: number; text: string } | { type: "maxAttempts"; value: number } | { type: "reset" };

export const MAX_ATTEMPTS_LIMIT = 3;

export function initialVerifyState(scenarioId: VerifyScenarioId = "sql"): VerifyState {
  return { scenarioId, candidates: VERIFY_SCENARIOS.find((s) => s.id === scenarioId)?.candidates ?? [], maxAttempts: MAX_ATTEMPTS_LIMIT };
}

export function verifyReducer(state: VerifyState, action: VerifyAction): VerifyState {
  switch (action.type) {
    case "scenario":
      return initialVerifyState(action.id);
    case "candidate":
      return action.index >= 0 && action.index < state.candidates.length ? { ...state, candidates: state.candidates.map((c, i) => (i === action.index ? action.text : c)) } : state;
    case "maxAttempts":
      return { ...state, maxAttempts: Math.min(MAX_ATTEMPTS_LIMIT, Math.max(1, Math.round(action.value) || 1)) };
    case "reset":
      return initialVerifyState(state.scenarioId);
  }
}

export function validatorFor(id: VerifyScenarioId): (candidate: string) => ValidationResult {
  switch (id) {
    case "sql":
      return (c) => validateReadOnlySql(c, ["salary"]);
    case "resume":
      return (c) => validateJsonFields(c, RESUME_FIELDS);
    case "ticket":
      return (c) => validateLabel(c, TICKET_LABELS);
  }
}

export function deriveVerifyView(state: VerifyState) {
  return runGenerateVerify(state.candidates, validatorFor(state.scenarioId), state.maxAttempts);
}
