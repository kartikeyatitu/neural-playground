/**
 * Reasoning guidance, final-answer extraction, self-consistency voting and independent arithmetic
 * checks. Pure functions; nothing here calls a model. Sample responses used with these functions
 * elsewhere in the app are written by hand and labelled as such.
 */
import { normalizeContent } from "./prompt-builder";

// #region reasoning-prompts
export type ReasoningMode = "direct" | "zero-shot-cot" | "few-shot-cot" | "structured" | "verify-steps";

/** A worked example for few-shot reasoning guidance: a question, visible working and the answer. */
export interface WorkedExample {
  readonly question: string;
  readonly working: string;
  readonly answer: string;
}

export interface ReasoningPromptInput {
  readonly instruction: string;
  readonly question: string;
  readonly mode: ReasoningMode;
  /** Used only in few-shot mode. */
  readonly examples?: readonly WorkedExample[];
}

/** The line every response must end with, so code can find the answer without reading the working. */
export const ANSWER_PREFIX = "Answer:";

const WORKING_GUIDANCE = `Show each calculation on its own line in the form "expression = result", then give the final answer on a separate last line starting with "${ANSWER_PREFIX}".`;
const DIRECT_GUIDANCE = `Reply with one line starting with "${ANSWER_PREFIX}".`;
const STRUCTURED_GUIDANCE = `First list the input values you will use, one per line as "name: value". Then show each calculation on its own line as "expression = result", using only + - × / and brackets. End with one line starting with "${ANSWER_PREFIX}".`;
const VERIFY_GUIDANCE = `${WORKING_GUIDANCE} Before the final line, recalculate each line once more and correct any line that does not match.`;

/** The guidance sentence each mode adds after the instruction. */
export const REASONING_GUIDANCE: Readonly<Record<ReasoningMode, string>> = {
  direct: DIRECT_GUIDANCE,
  "zero-shot-cot": WORKING_GUIDANCE,
  "few-shot-cot": WORKING_GUIDANCE,
  structured: STRUCTURED_GUIDANCE,
  "verify-steps": VERIFY_GUIDANCE,
};

/**
 * direct: the answer only. zero-shot-cot: ask for visible working, no examples. few-shot-cot: the
 * same request plus worked examples that show the format. structured: name the inputs, then working in
 * the checkable grammar. verify-steps: working plus an instruction to recheck it; the recheck is more
 * generated text, not verification. The working is for people and code to inspect; it is not a view of
 * how the model computed the answer.
 */
export function buildReasoningPrompt(input: ReasoningPromptInput): string {
  const parts = [normalizeContent(input.instruction), REASONING_GUIDANCE[input.mode]];
  if (input.mode === "few-shot-cot") {
    (input.examples ?? []).forEach((e, i) => {
      parts.push(`Example ${i + 1}\nQuestion: ${normalizeContent(e.question)}\n${normalizeContent(e.working)}\n${ANSWER_PREFIX} ${normalizeContent(e.answer)}`);
    });
  }
  parts.push(`Question: ${normalizeContent(input.question)}`);
  return parts.join("\n\n");
}
// #endregion

// #region extract-answer
export type ExtractionFailure = "empty" | "missing" | "multiple" | "blank";

export type Extraction = { readonly ok: true; readonly answer: string } | { readonly ok: false; readonly reason: ExtractionFailure };

const ANSWER_LINE = /^\s*answer\s*:(.*)$/i;

/**
 * Exactly one line starting with "Answer:" (any case) must exist, with a non-blank value after it.
 * No line: "missing". Several: "multiple" (ambiguous, never guessed). An empty response: "empty".
 */
export function extractFinalAnswer(response: string): Extraction {
  if (response.trim() === "") return { ok: false, reason: "empty" };
  const values = response
    .split(/\r?\n/)
    .map((line) => ANSWER_LINE.exec(line))
    .filter((m): m is RegExpExecArray => m !== null)
    .map((m) => (m[1] ?? "").trim());
  if (values.length === 0) return { ok: false, reason: "missing" };
  if (values.length > 1) return { ok: false, reason: "multiple" };
  const [value = ""] = values;
  return value === "" ? { ok: false, reason: "blank" } : { ok: true, answer: value };
}

/**
 * Canonical form for comparing answers: lower case, collapsed spaces, a trailing full stop removed,
 * and plain numbers rewritten ("20.60" and "20.6" agree; "1,200" and "1200" agree).
 */
export function normalizeAnswer(answer: string): string {
  const text = answer.normalize("NFC").trim().replace(/\s+/g, " ").replace(/\.$/, "").toLowerCase();
  if (/^-?\d{1,3}(,\d{3})+(\.\d+)?$|^-?\d+(\.\d+)?$/.test(text)) return String(Number(text.replace(/,/g, "")));
  return text;
}
// #endregion

// #region self-consistency
export interface Tally {
  readonly answer: string;
  readonly count: number;
  /** Zero-based positions of the samples that gave this answer. */
  readonly samples: readonly number[];
}

export type VoteVerdict =
  | { readonly kind: "no-valid-answers" }
  /** More than half of all samples (malformed ones included) agree. */
  | { readonly kind: "strict-majority"; readonly answer: string; readonly count: number }
  /** One answer has the most votes but not more than half of all samples. */
  | { readonly kind: "plurality"; readonly answer: string; readonly count: number }
  /** Several answers share the top count. Never resolved silently. */
  | { readonly kind: "tie"; readonly answers: readonly string[]; readonly count: number };

export interface VoteResult {
  readonly total: number;
  readonly invalid: readonly { readonly sample: number; readonly reason: ExtractionFailure }[];
  /** Answers by count, highest first; equal counts keep the order they first appeared. */
  readonly tallies: readonly Tally[];
  readonly verdict: VoteVerdict;
}

/**
 * Self-consistency: extract the final answer from each sampled response and count agreement.
 * Majority is measured against all samples, so malformed responses count against it. The share of
 * agreeing samples describes these samples only; it is not a calibrated confidence.
 */
export function voteOnAnswers(responses: readonly string[]): VoteResult {
  const tallies: { answer: string; count: number; samples: number[] }[] = [];
  const invalid: { sample: number; reason: ExtractionFailure }[] = [];
  responses.forEach((response, sample) => {
    const extracted = extractFinalAnswer(response);
    if (!extracted.ok) {
      invalid.push({ sample, reason: extracted.reason });
      return;
    }
    const answer = normalizeAnswer(extracted.answer);
    const existing = tallies.find((t) => t.answer === answer);
    if (existing) {
      existing.count += 1;
      existing.samples.push(sample);
    } else tallies.push({ answer, count: 1, samples: [sample] });
  });
  // Array.prototype.sort is stable, so equal counts keep first-appearance order.
  const sorted = [...tallies].sort((a, b) => b.count - a.count);
  const total = responses.length;
  const top = sorted[0];
  let verdict: VoteVerdict;
  if (!top) verdict = { kind: "no-valid-answers" };
  else {
    const leaders = sorted.filter((t) => t.count === top.count);
    if (leaders.length > 1) verdict = { kind: "tie", answers: leaders.map((t) => t.answer), count: top.count };
    else if (top.count * 2 > total) verdict = { kind: "strict-majority", answer: top.answer, count: top.count };
    else verdict = { kind: "plurality", answer: top.answer, count: top.count };
  }
  return { total, invalid, tallies: sorted, verdict };
}
// #endregion

// #region arithmetic
/**
 * A deliberately small arithmetic grammar, parsed by recursive descent (no eval, no Function):
 *
 *   expression := term (("+" | "-") term)*
 *   term       := factor (("*" | "×" | "/" | "÷") factor)*
 *   factor     := "-" factor | "(" expression ")" | number
 *   number     := digits ("," digits)* ("." digits)?     thousands commas allowed in groups of 3
 *
 * Anything else (letters, %, ^, exponents such as 1e3, functions, unbalanced brackets) is rejected
 * with a message. Limits: at most MAX_EXPRESSION_LENGTH characters and MAX_NESTING levels of
 * brackets or unary minus, so a hostile input cannot exhaust the call stack.
 */
export const MAX_EXPRESSION_LENGTH = 200;
export const MAX_NESTING = 12;

export type Evaluation = { readonly ok: true; readonly value: number } | { readonly ok: false; readonly error: string };

type Token = { kind: "number"; value: number } | { kind: "op"; value: string } | { kind: "paren"; value: "(" | ")" };

function tokenize(source: string): Token[] | string {
  const tokens: Token[] = [];
  let i = 0;
  while (i < source.length) {
    const ch = source[i] ?? "";
    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }
    const number = /^(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?/.exec(source.slice(i));
    if (number) {
      tokens.push({ kind: "number", value: Number(number[0].replace(/,/g, "")) });
      i += number[0].length;
      continue;
    }
    if ("+-*×/÷".includes(ch)) tokens.push({ kind: "op", value: ch });
    else if (ch === "(" || ch === ")") tokens.push({ kind: "paren", value: ch });
    else return `Unexpected character "${ch}" at position ${i + 1}.`;
    i += 1;
  }
  return tokens;
}

export function evaluateArithmetic(source: string): Evaluation {
  if (source.length > MAX_EXPRESSION_LENGTH) return { ok: false, error: `The expression is longer than ${MAX_EXPRESSION_LENGTH} characters.` };
  const tokens = tokenize(source);
  if (typeof tokens === "string") return { ok: false, error: tokens };
  if (tokens.length === 0) return { ok: false, error: "The expression is empty." };
  let pos = 0;
  let depth = 0;
  const peek = () => tokens[pos];
  const fail = (error: string): never => {
    throw new SyntaxError(error);
  };

  /** Brackets and unary minus recurse; each level is counted so nesting stays bounded. */
  function nested<T>(read: () => T): T {
    depth += 1;
    if (depth > MAX_NESTING) fail(`Brackets or minus signs are nested more than ${MAX_NESTING} levels deep.`);
    const value = read();
    depth -= 1;
    return value;
  }

  function factor(): number {
    const t = peek();
    if (!t) return fail("The expression ends too early.");
    if (t.kind === "op" && t.value === "-") {
      pos += 1;
      return -nested(factor);
    }
    if (t.kind === "paren" && t.value === "(") {
      pos += 1;
      const value = nested(expression);
      const close = peek();
      if (!close || close.kind !== "paren" || close.value !== ")") return fail("A bracket is not closed.");
      pos += 1;
      return value;
    }
    if (t.kind === "number") {
      pos += 1;
      return t.value;
    }
    return fail(`Unexpected "${t.value}".`);
  }

  function term(): number {
    let value = factor();
    for (let t = peek(); t && t.kind === "op" && "*×/÷".includes(t.value); t = peek()) {
      pos += 1;
      const right = factor();
      if (t.value === "/" || t.value === "÷") {
        if (right === 0) fail("Division by zero.");
        value /= right;
      } else value *= right;
    }
    return value;
  }

  function expression(): number {
    let value = term();
    for (let t = peek(); t && t.kind === "op" && (t.value === "+" || t.value === "-"); t = peek()) {
      pos += 1;
      value = t.value === "+" ? value + term() : value - term();
    }
    return value;
  }

  try {
    const value = expression();
    const rest = peek();
    if (rest) return { ok: false, error: `Unexpected "${rest.value}" after the end of the expression.` };
    return Number.isFinite(value) ? { ok: true, value } : { ok: false, error: "The result is not a finite number." };
  } catch (error) {
    return { ok: false, error: error instanceof SyntaxError ? error.message : "The expression could not be read." };
  }
}

/**
 * Floating-point policy: two numbers agree when they are equal after rounding to `decimals` places
 * (default 2, the precision of money). So 0.1 + 0.2 agrees with 0.3, and 20.6 does not agree with 20.61.
 */
export function sameNumber(a: number, b: number, decimals = 2): boolean {
  const scale = 10 ** decimals;
  return Math.round(a * scale) === Math.round(b * scale);
}
// #endregion

// #region verify-calculations
export interface CalculationCheck {
  readonly line: number;
  readonly expression: string;
  readonly claimed: number;
  /** Null when the expression could not be evaluated. */
  readonly computed: number | null;
  readonly status: "correct" | "wrong" | "unreadable";
  readonly error?: string;
}

const CALCULATION = /([\d\s.,()+\-*×/÷]*\d[\d\s.,()+\-*×/÷]*?)\s*=\s*(-?\d[\d,]*(?:\.\d+)?)\s*\.?\s*$/;

/**
 * Finds lines of the form "... expression = number" and recomputes each expression independently.
 * Only arithmetic written with the grammar above is checked; prose claims are not. A line counts as
 * a calculation only if its left side contains an operator, so "Squad = 24" is ignored.
 */
export function verifyCalculations(response: string, decimals = 2): CalculationCheck[] {
  const checks: CalculationCheck[] = [];
  response.split(/\r?\n/).forEach((text, index) => {
    const m = CALCULATION.exec(text);
    if (!m) return;
    const expression = (m[1] ?? "").trim().replace(/^[,.)\s]+/, "");
    if (!/[+\-*×/÷]/.test(expression.replace(/^-/, ""))) return;
    const claimed = Number((m[2] ?? "").replace(/,/g, ""));
    const evaluated = evaluateArithmetic(expression);
    if (!evaluated.ok) checks.push({ line: index + 1, expression, claimed, computed: null, status: "unreadable", error: evaluated.error });
    else checks.push({ line: index + 1, expression, claimed, computed: evaluated.value, status: sameNumber(evaluated.value, claimed, decimals) ? "correct" : "wrong" });
  });
  return checks;
}
// #endregion
