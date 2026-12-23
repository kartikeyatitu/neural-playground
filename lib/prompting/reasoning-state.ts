/**
 * State of Explorer G (reasoning and self-consistency): one pure reducer and a derived view. Only
 * what the learner typed or chose is stored; prompts, finances, votes and checks are derived. The
 * part being shown (prompts, calculation, votes, arithmetic) lives in the URL hash, not here.
 */
import {
  ACADEMY_DEFAULT_DRAFT,
  ACADEMY_INSTRUCTION,
  CALCULATION_EXAMPLES,
  FINANCE_WORKED_EXAMPLE,
  RESPONSES,
  VOTE_SCENARIOS,
  type CalculationExampleId,
  type VoteScenarioId,
} from "../../content/prompt-engineering/reasoning-chaining-presets";
import { academyQuestion, computeAcademyFinances, formatAmount, parseAcademyInputs, type AcademyDraft, type AcademyField, type AcademyFinances } from "./academy";
import { moveItem, positionOf, removeItem, updateItem } from "./list-ops";
import { textStats } from "./prompt-builder";
import { buildReasoningPrompt, extractFinalAnswer, normalizeAnswer, verifyCalculations, voteOnAnswers, type ReasoningMode } from "./reasoning";

// #region reasoning-state
export const REASONING_PARTS = [
  { id: "prompts", label: "G1 · Prompts" },
  { id: "calculation", label: "G2 · Calculation" },
  { id: "votes", label: "G3 · Self-consistency" },
  { id: "arithmetic", label: "G4 · Arithmetic checks" },
] as const;
export type ReasoningPart = (typeof REASONING_PARTS)[number]["id"];

export interface Candidate {
  readonly id: string;
  readonly text: string;
}

export interface ReasoningState {
  readonly mode: ReasoningMode;
  readonly draft: AcademyDraft;
  readonly candidates: readonly Candidate[];
  readonly nextId: number;
  readonly working: string;
  readonly announcement: string;
}

export type ReasoningAction =
  | { type: "mode"; mode: ReasoningMode }
  | { type: "input"; field: AcademyField; text: string }
  | { type: "resetInputs" }
  | { type: "addCandidate" }
  | { type: "editCandidate"; id: string; text: string }
  | { type: "removeCandidate"; id: string }
  | { type: "moveCandidate"; id: string; direction: -1 | 1 }
  | { type: "loadScenario"; id: VoteScenarioId }
  | { type: "working"; text: string }
  | { type: "loadWorking"; id: CalculationExampleId };
// #endregion

// #region reasoning-reducer
function scenarioCandidates(id: VoteScenarioId, firstId: number): { candidates: Candidate[]; nextId: number } {
  const keys = VOTE_SCENARIOS.find((s) => s.id === id)?.responses ?? [];
  return { candidates: keys.map((key, i) => ({ id: `r${firstId + i}`, text: RESPONSES[key] })), nextId: firstId + keys.length };
}

export function initialReasoningState(): ReasoningState {
  const { candidates, nextId } = scenarioCandidates("majority", 1);
  return { mode: "zero-shot-cot", draft: ACADEMY_DEFAULT_DRAFT, candidates, nextId, working: CALCULATION_EXAMPLES[0]?.text ?? "", announcement: "" };
}

export function reasoningReducer(state: ReasoningState, action: ReasoningAction): ReasoningState {
  switch (action.type) {
    case "mode":
      return { ...state, mode: action.mode, announcement: "" };
    case "input":
      return { ...state, draft: { ...state.draft, [action.field]: action.text }, announcement: "" };
    case "resetInputs":
      return { ...state, draft: ACADEMY_DEFAULT_DRAFT, announcement: "Inputs restored." };
    case "addCandidate":
      return { ...state, candidates: [...state.candidates, { id: `r${state.nextId}`, text: "" }], nextId: state.nextId + 1, announcement: `Response ${state.candidates.length + 1} added.` };
    case "editCandidate":
      return { ...state, candidates: updateItem(state.candidates, action.id, (c) => ({ ...c, text: action.text })), announcement: "" };
    case "removeCandidate": {
      const candidates = removeItem(state.candidates, action.id);
      return { ...state, candidates, announcement: `Response ${positionOf(state.candidates, action.id)} removed. ${candidates.length} left.` };
    }
    case "moveCandidate": {
      const candidates = moveItem(state.candidates, action.id, action.direction);
      const from = positionOf(state.candidates, action.id);
      const to = positionOf(candidates, action.id);
      return { ...state, candidates, announcement: from === to ? `Response ${from} cannot move further.` : `Response ${from} moved to position ${to} of ${candidates.length}.` };
    }
    case "loadScenario": {
      const { candidates, nextId } = scenarioCandidates(action.id, state.nextId);
      const label = VOTE_SCENARIOS.find((s) => s.id === action.id)?.label ?? action.id;
      return { ...state, candidates, nextId, announcement: `Loaded “${label}”: ${candidates.length} responses.` };
    }
    case "working":
      return { ...state, working: action.text, announcement: "" };
    case "loadWorking":
      return { ...state, working: CALCULATION_EXAMPLES.find((e) => e.id === action.id)?.text ?? state.working, announcement: "Example loaded." };
  }
}
// #endregion

// #region reasoning-view
/** What one candidate contributes: its extracted answer, its arithmetic, and whether it matches code. */
export interface CandidateView {
  readonly id: string;
  readonly answer: string | null;
  readonly failure: string | null;
  readonly calculations: { readonly correct: number; readonly wrong: number; readonly unreadable: number };
  /** null when there is no extracted answer or no computed value to compare with. */
  readonly matchesComputed: boolean | null;
}

export const FAILURE_TEXT = {
  empty: "empty response",
  missing: "no “Answer:” line",
  multiple: "several “Answer:” lines (ambiguous)",
  blank: "“Answer:” with nothing after it",
} as const;

export function deriveReasoningView(state: ReasoningState) {
  const parsed = parseAcademyInputs(state.draft);
  const finances: AcademyFinances | null = parsed.ok ? computeAcademyFinances(parsed.inputs) : null;
  const expected = finances ? normalizeAnswer(formatAmount(finances.annualProfit)) : null;
  const question = parsed.ok ? academyQuestion(parsed.inputs) : null;

  const promptFor = (mode: ReasoningMode) => (question ? buildReasoningPrompt({ instruction: ACADEMY_INSTRUCTION, question, mode, examples: [FINANCE_WORKED_EXAMPLE] }) : "");
  const prompt = promptFor(state.mode);
  const direct = promptFor("direct");

  const vote = voteOnAnswers(state.candidates.map((c) => c.text));
  const candidates: CandidateView[] = state.candidates.map((c) => {
    const extracted = extractFinalAnswer(c.text);
    const checks = verifyCalculations(c.text);
    const answer = extracted.ok ? normalizeAnswer(extracted.answer) : null;
    return {
      id: c.id,
      answer,
      failure: extracted.ok ? null : FAILURE_TEXT[extracted.reason],
      calculations: { correct: checks.filter((x) => x.status === "correct").length, wrong: checks.filter((x) => x.status === "wrong").length, unreadable: checks.filter((x) => x.status === "unreadable").length },
      matchesComputed: answer === null || expected === null ? null : answer === expected,
    };
  });
  const top = vote.tallies[0];
  const leader = vote.verdict.kind === "strict-majority" || vote.verdict.kind === "plurality" ? vote.verdict.answer : null;

  const workingChecks = verifyCalculations(state.working);
  const workingAnswer = extractFinalAnswer(state.working);

  return {
    errors: parsed.ok ? [] : parsed.errors,
    finances,
    expected,
    question,
    prompt,
    promptStats: textStats(prompt),
    direct,
    directStats: textStats(direct),
    vote,
    candidates,
    /** Share of all samples giving the most common answer. Describes these samples; not a confidence. */
    agreement: top && vote.total > 0 ? top.count / vote.total : 0,
    leaderMatchesComputed: leader === null || expected === null ? null : leader === expected,
    working: {
      checks: workingChecks,
      answer: workingAnswer.ok ? normalizeAnswer(workingAnswer.answer) : null,
      failure: workingAnswer.ok ? null : FAILURE_TEXT[workingAnswer.reason],
    },
  };
}
// #endregion
