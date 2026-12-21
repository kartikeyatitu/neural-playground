/**
 * Turning one row of logits into the next token. Every function is pure and validates its input:
 *
 *   logits ─ repetition penalty ─ suppression mask ─┬─ greedy: argmax over allowed tokens (no temperature, no randomness)
 *                                                   └─ sample: ÷ temperature → softmax over ALLOWED tokens → top-k → top-p
 *                                                              → renormalise → inverse-CDF draw
 *
 * Suppression is applied in logit space (softmax over the allowed tokens only), so a suppressed
 * token with a huge logit cannot underflow every other probability to 0. Filters never keep a
 * token whose probability is 0, and top-p always keeps at least one token.
 *
 * Greedy decoding is a separate strategy, not "temperature 0": dividing by 0 is undefined, so a
 * temperature must be > 0. After any filter the kept probabilities are renormalised to sum to 1.
 * Conventions follow Hugging Face transformers' logits processors (temperature, then top-k, then
 * top-p; repetition penalty as in Keskar et al. 2019, CTRL). References: Holtzman et al. (2020) for
 * top-p (nucleus) sampling; Fan et al. (2018) for top-k.
 */
import type { Vector } from "../embeddings/vector-math";
import { AttentionError } from "../attention/errors";
import { softmax } from "../attention/softmax";

/** Probabilities are compared with this tolerance (they are sums of rounded doubles). */
export const PROBABILITY_TOLERANCE = 1e-9;

function assertLogits(logits: Vector, name = "The logits"): void {
  if (logits.length === 0) throw new AttentionError("empty-vector", `${name} have no values.`);
  if (!logits.every((v) => Number.isFinite(v))) throw new AttentionError("non-finite", `${name} must be finite numbers.`);
}

// #region assert-distribution
/** A probability vector: non-negative, finite, summing to 1 within a small tolerance. */
export function assertDistribution(probabilities: Vector, name = "The probabilities"): void {
  if (probabilities.length === 0) throw new AttentionError("empty-vector", `${name} have no values.`);
  if (!probabilities.every((p) => Number.isFinite(p) && p >= 0)) throw new AttentionError("non-finite", `${name} must be finite and non-negative.`);
  const total = probabilities.reduce((sum, p) => sum + p, 0);
  if (Math.abs(total - 1) > 1e-6) throw new AttentionError("invalid-scale", `${name} must sum to 1, not ${total}.`);
}
// #endregion

// #region logits-to-probabilities
/** The model's distribution over the vocabulary: a numerically stable softmax of the logits. */
export function logitsToProbabilities(logits: Vector): number[] {
  assertLogits(logits);
  return softmax(logits); // exp(zᵢ − max z) / Σ exp(zⱼ − max z)
}
// #endregion

// #region greedy
/** Greedy decoding: the index of the largest logit (the first on a tie), among allowed tokens. No randomness. */
export function greedyToken(logits: Vector, allowed?: readonly boolean[]): number {
  assertLogits(logits);
  let best = -1;
  for (let i = 0; i < logits.length; i++) {
    if (allowed && !allowed[i]) continue;
    if (best < 0 || (logits[i] ?? -Infinity) > (logits[best] ?? -Infinity)) best = i;
  }
  if (best < 0) throw new AttentionError("fully-masked", "Every token is suppressed, so none can be chosen.");
  return best;
}
// #endregion

// #region temperature
/** zᵢ / T. T < 1 sharpens the distribution, T > 1 flattens it. T must be > 0: use greedy for "T = 0". */
export function applyTemperature(logits: Vector, temperature: number): number[] {
  assertLogits(logits);
  if (!Number.isFinite(temperature) || temperature <= 0) {
    throw new AttentionError("invalid-scale", `The temperature must be a finite number above 0, not ${temperature}. For deterministic output use greedy decoding.`);
  }
  const scaled = logits.map((z) => z / temperature);
  if (!scaled.every((z) => Number.isFinite(z))) {
    throw new AttentionError("invalid-scale", `Dividing these logits by T = ${temperature} overflows to ±∞; use a larger temperature, or greedy decoding.`);
  }
  return scaled;
}
// #endregion

// #region suppression
/** One flag per vocabulary entry: false for the ids in `suppressTokens`. Refuses unknown ids and a fully suppressed vocabulary. */
export function suppressionMask(vocabularySize: number, suppressTokens: readonly number[]): boolean[] {
  for (const id of suppressTokens) {
    if (!Number.isInteger(id) || id < 0 || id >= vocabularySize) throw new AttentionError("shape-mismatch", `Suppressed token id ${id} is not in the vocabulary of ${vocabularySize}.`);
  }
  const allowed = Array.from({ length: vocabularySize }, (_, i) => !suppressTokens.includes(i));
  if (!allowed.some(Boolean)) throw new AttentionError("fully-masked", "Every token is suppressed, so none can be generated.");
  return allowed;
}

/**
 * softmax over the allowed tokens only; suppressed tokens get exactly 0. Equal to “softmax, then
 * zero and renormalise”, but computed from the logits, so it stays exact when a suppressed token's
 * logit is so large that the others would underflow to 0 in the full softmax.
 */
export function allowedProbabilities(logits: Vector, allowed: readonly boolean[]): number[] {
  assertLogits(logits);
  if (allowed.length !== logits.length) throw new AttentionError("shape-mismatch", "Give one allowed flag per token.");
  const ids = logits.flatMap((_, i) => (allowed[i] ? [i] : []));
  if (ids.length === 0) throw new AttentionError("fully-masked", "Every token is suppressed, so none can be generated.");
  const p = softmax(ids.map((i) => logits[i] ?? 0)); // stable softmax of the allowed logits
  const out = logits.map(() => 0);
  ids.forEach((id, k) => {
    out[id] = p[k] ?? 0;
  });
  return out;
}
// #endregion

/** Indices sorted by probability, largest first; equal probabilities keep vocabulary order. */
export function rankTokens(probabilities: Vector): number[] {
  return [...probabilities.keys()].sort((a, b) => (probabilities[b] ?? 0) - (probabilities[a] ?? 0) || a - b);
}

// #region renormalise
/** Keeps the probabilities where `keep` is true, zeroes the rest, and rescales the kept ones to sum to 1. */
export function renormalise(probabilities: Vector, keep: readonly boolean[]): number[] {
  if (keep.length !== probabilities.length) throw new AttentionError("shape-mismatch", "Give one keep flag per token.");
  const total = probabilities.reduce((sum, p, i) => sum + (keep[i] ? p : 0), 0);
  if (!(total > 0)) throw new AttentionError("fully-masked", "Every kept token has probability 0, so nothing can be sampled.");
  return probabilities.map((p, i) => (keep[i] ? p / total : 0));
}
// #endregion

// #region top-k
/**
 * Top-k: keep the k most probable tokens (ties broken by vocabulary order), renormalised. Tokens
 * with probability 0 (for example suppressed ones) are never kept, so k ≥ the number of possible
 * tokens keeps exactly those.
 */
export function topKFilter(probabilities: Vector, k: number): { kept: boolean[]; probabilities: number[] } {
  assertDistribution(probabilities);
  if (!Number.isInteger(k) || k < 1) throw new AttentionError("invalid-dimension", `k must be a whole number of at least 1, not ${k}.`);
  const keepSet = rankTokens(probabilities)
    .filter((i) => (probabilities[i] ?? 0) > 0)
    .slice(0, k);
  const kept = probabilities.map((_, i) => keepSet.includes(i));
  return { kept, probabilities: renormalise(probabilities, kept) };
}
// #endregion

// #region top-p
/**
 * Top-p (nucleus): walk tokens from most to least probable, keeping each one, and stop as soon as
 * the kept mass reaches p — so the token that crosses p is kept, and at least one token is kept
 * for any p > 0. Tokens with probability 0 are never kept. Then renormalise. p = 1 keeps every
 * token that has probability above 0.
 */
export function topPFilter(probabilities: Vector, p: number): { kept: boolean[]; probabilities: number[]; mass: number } {
  assertDistribution(probabilities);
  if (!Number.isFinite(p) || p <= 0 || p > 1) throw new AttentionError("invalid-scale", `p must be in (0, 1], not ${p}.`);
  const kept = probabilities.map(() => false);
  let mass = 0;
  for (const index of rankTokens(probabilities)) {
    const probability = probabilities[index] ?? 0;
    if (probability === 0) break; //                 sorted: every later token is 0 too
    kept[index] = true; //                           kept, even if it crosses p
    mass += probability;
    if (mass >= p - PROBABILITY_TOLERANCE) break; // reached p: stop after the crossing token
  }
  return { kept, probabilities: renormalise(probabilities, kept), mass };
}
// #endregion

// #region repetition-penalty
/**
 * Repetition penalty (CTRL, Keskar et al. 2019; Hugging Face's RepetitionPenaltyLogitsProcessor):
 * for every token already in `history`, a positive logit is DIVIDED by the penalty and a negative
 * logit is MULTIPLIED by it, so the token always becomes less likely when penalty > 1. Each token is
 * penalised once, however often it appeared. penalty = 1 changes nothing; it must be > 0.
 */
export function applyRepetitionPenalty(logits: Vector, history: readonly number[], penalty: number): number[] {
  assertLogits(logits);
  if (!Number.isFinite(penalty) || penalty <= 0) throw new AttentionError("invalid-scale", `The repetition penalty must be a finite number above 0, not ${penalty}.`);
  for (const id of history) {
    if (!Number.isInteger(id) || id < 0 || id >= logits.length) throw new AttentionError("shape-mismatch", `Token id ${id} is not in the vocabulary of ${logits.length}.`);
  }
  return logits.map((z, i) => (history.includes(i) ? (z > 0 ? z / penalty : z * penalty) : z));
}
// #endregion

// #region sample-index
/**
 * Inverse-CDF sampling: with u uniform in [0, 1), return the first token whose cumulative
 * probability exceeds u. Tokens with probability 0 are never returned.
 */
export function sampleIndex(probabilities: Vector, u: number): number {
  assertDistribution(probabilities);
  if (!Number.isFinite(u) || u < 0 || u >= 1) throw new AttentionError("invalid-scale", `u must be in [0, 1), not ${u}.`);
  let cumulative = 0;
  let last = -1;
  for (let i = 0; i < probabilities.length; i++) {
    const p = probabilities[i] ?? 0;
    if (p === 0) continue;
    cumulative += p;
    last = i;
    if (u < cumulative) return i;
  }
  return last; // u is just below 1 and rounding left the total a hair under it
}
// #endregion

// #region decoding-strategy
export type DecodingStrategy = { kind: "greedy" } | { kind: "sample"; temperature: number; topK?: number; topP?: number };

export interface DecodingOptions {
  strategy: DecodingStrategy;
  /** 1 (or absent) = no penalty. */
  repetitionPenalty?: number;
  /**
   * Token ids that may never be generated, such as <pad> and <bos> (Hugging Face's suppress_tokens).
   * Which tokens to suppress depends on the model and the task.
   */
  suppressTokens?: readonly number[];
}

/** The keep flags of each filtering stage; null when the stage did not run. */
export interface FilterStages {
  /** Not suppressed. */
  allowed: boolean[];
  /** Inside the top k (sampling with topK only). */
  topK: boolean[] | null;
  /** Inside the nucleus (sampling with topP only). */
  topP: boolean[] | null;
}

/** Every intermediate of one choice, for display and tests. */
export interface TokenChoice {
  logits: number[];
  /** After the repetition penalty (equal to logits without one). */
  penalised: number[];
  /** After ÷ temperature; null for greedy. */
  scaled: number[] | null;
  /** The model's distribution before suppression and filtering: softmax of `scaled` (sampling) or of `penalised` (greedy, for reference). */
  probabilities: number[];
  /** Eligible tokens: allowed AND inside the top k AND inside the nucleus (each stage that ran). For greedy: allowed. */
  kept: boolean[];
  stages: FilterStages;
  /** The distribution actually sampled from (one-hot on the choice for greedy). */
  final: number[];
  /** The uniform number used; null for greedy. */
  u: number | null;
  token: number;
}
// #endregion

// #region choose-next-token
/** One decoding step on one row of logits. `random` supplies u in [0, 1) and is not called for greedy. */
export function chooseNextToken(logits: Vector, history: readonly number[], options: DecodingOptions, random: () => number): TokenChoice {
  const penalised = applyRepetitionPenalty(logits, history, options.repetitionPenalty ?? 1);
  const allowed = suppressionMask(penalised.length, options.suppressTokens ?? []);
  const { strategy } = options;
  if (strategy.kind === "greedy") {
    const token = greedyToken(penalised, allowed);
    const final = penalised.map((_, i) => (i === token ? 1 : 0));
    return { logits: [...logits], penalised, scaled: null, probabilities: logitsToProbabilities(penalised), kept: allowed, stages: { allowed, topK: null, topP: null }, final, u: null, token };
  }
  const scaled = applyTemperature(penalised, strategy.temperature);
  const probabilities = logitsToProbabilities(scaled);
  let final = allowedProbabilities(scaled, allowed); // suppressed tokens get exactly 0
  let topK: boolean[] | null = null;
  let topP: boolean[] | null = null;
  if (strategy.topK !== undefined) ({ kept: topK, probabilities: final } = topKFilter(final, strategy.topK));
  if (strategy.topP !== undefined) ({ kept: topP, probabilities: final } = topPFilter(final, strategy.topP));
  const kept = allowed.map((ok, i) => ok && (topK?.[i] ?? true) && (topP?.[i] ?? true));
  const u = random();
  return { logits: [...logits], penalised, scaled, probabilities, kept, stages: { allowed, topK, topP }, final, u, token: sampleIndex(final, u) };
}
// #endregion
