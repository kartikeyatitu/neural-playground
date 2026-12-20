/**
 * State and views of the LLM Inference Lab. Every view runs lib/inference on the synthetic
 * decoder-only model of Module 07 (content/llm-inference/example-data.ts); components only render.
 * Reducers ignore input that is not yet valid (a half-typed number), so state is always valid.
 */
import { decoderOnlyForward } from "../../../lib/architectures/architectures";
import { generationMultiplications, illustrativeTimeline, kvCacheBytes, latencyMetrics, stepMultiplications, type DecoderCostConfig, type TimelineModel } from "../../../lib/inference/cost";
import { MAX_CONTEXT, generate } from "../../../lib/inference/generate";
import { decodeStep, prefill, type KvCache } from "../../../lib/inference/kv-cache";
import { applyRepetitionPenalty, applyTemperature, logitsToProbabilities, rankTokens, renormalise, sampleIndex, topKFilter, topPFilter, type DecodingStrategy } from "../../../lib/inference/sampling";
import { EOS, MODEL, NEXT_LOGITS, SUPPRESS, VOCAB, decoding, ids, words } from "../../../content/llm-inference/example-data";
import { clampIndex, compute, editEntry, type Computed } from "../self-attention/matrix-edit";

export { VOCAB };
export const LOGIT_LIMIT = 2000;
const round2 = (v: number) => Math.round(v * 100) / 100;
const ALLOWED = VOCAB.map((_, i) => !SUPPRESS.includes(i));
const parseWhole = (raw: string, min: number, max: number) => (/^\s*\d+\s*$/.test(raw) && Number(raw) >= min && Number(raw) <= max ? Number(raw) : null);
const parseReal = (raw: string, min: number, max: number) => {
  if (!/^\s*-?\d+(\.\d+)?\s*$/.test(raw)) return null;
  const v = Number(raw);
  return Number.isFinite(v) && v >= min && v <= max ? v : null;
};

// ── Prompts shared by several explorers ─────────────────────────────────────────

export const PROMPTS = [
  { id: "cat", label: "<bos> the cat", words: ["<bos>", "the", "cat"] },
  { id: "dog", label: "<bos> a dog", words: ["<bos>", "a", "dog"] },
  { id: "bos", label: "<bos>", words: ["<bos>"] },
  { id: "long", label: "<bos> the cat sat on the", words: ["<bos>", "the", "cat", "sat", "on", "the"] },
] as const;
export type PromptId = (typeof PROMPTS)[number]["id"];
export const promptIds = (id: PromptId) => ids(PROMPTS.find((p) => p.id === id)?.words ?? ["<bos>"]);
export const nextLogits = (prompt: readonly number[]) => decoderOnlyForward(prompt, MODEL).logits[prompt.length - 1] ?? [];

// ── 1. Logits, softmax and temperature ──────────────────────────────────────────

export const LOGIT_PRESETS = [
  { id: "model", label: "Model: <bos> the cat", description: "The synthetic model's real logits for the token after “<bos> the cat”.", logits: NEXT_LOGITS.map(round2) },
  { id: "confident", label: "Confident", description: "One logit far above the rest: almost all probability on one token.", logits: [-2, -2, -1, 0, 1, 0, 0, 8, 1, 0, -1, 0] },
  { id: "flat", label: "Uncertain", description: "Logits within 0.5 of each other: a nearly uniform distribution.", logits: [0, 0, 0.2, 0.1, 0.4, 0.3, 0.5, 0.2, 0.1, 0.3, 0.4, 0] },
  { id: "huge", label: "Huge logits (+1000)", description: "The model's logits plus 1000. A naive exp would overflow; the stable softmax gives the same distribution.", logits: NEXT_LOGITS.map((z) => round2(z + 1000)) },
] as const;
export const TEMPERATURES = [0.25, 0.5, 0.75, 1, 1.5, 2, 3] as const;

export interface SoftmaxState {
  logits: number[];
  temperature: number;
  preset: string | null;
  selected: number;
}
export const INITIAL_SOFTMAX: SoftmaxState = { logits: [...LOGIT_PRESETS[0].logits], temperature: 1, preset: "model", selected: 7 };
export type SoftmaxAction = { type: "edit"; index: number; raw: string } | { type: "temperature"; value: number } | { type: "preset"; id: string } | { type: "select"; index: number } | { type: "reset" };
export function softmaxReducer(state: SoftmaxState, action: SoftmaxAction): SoftmaxState {
  switch (action.type) {
    case "edit": {
      const logits = editEntry(state.logits, action.index, action.raw, LOGIT_LIMIT);
      return logits ? { ...state, logits, preset: null, selected: action.index } : state;
    }
    case "temperature":
      return TEMPERATURES.some((t) => t === action.value) ? { ...state, temperature: action.value } : state;
    case "preset": {
      const preset = LOGIT_PRESETS.find((p) => p.id === action.id);
      return preset ? { ...state, logits: [...preset.logits], preset: preset.id } : state;
    }
    case "select":
      return { ...state, selected: clampIndex(action.index, state.logits.length) };
    case "reset":
      return INITIAL_SOFTMAX;
  }
}
export const entropyBits = (p: readonly number[]) => -p.reduce((s, v) => s + (v > 0 ? v * Math.log2(v) : 0), 0);
export const softmaxView = (state: SoftmaxState) =>
  compute(() => {
    const max = Math.max(...state.logits);
    const shifted = state.logits.map((z) => z - max);
    const exps = shifted.map((v) => Math.exp(v));
    const p1 = logitsToProbabilities(state.logits);
    const scaled = applyTemperature(state.logits, state.temperature);
    const pT = logitsToProbabilities(scaled);
    return { max, shifted, exps, total: exps.reduce((a, b) => a + b, 0), p1, scaled, pT, entropy1: entropyBits(p1), entropyT: entropyBits(pT), ranking: rankTokens(pT) };
  });

// ── 2. Greedy versus sampling ───────────────────────────────────────────────────

export interface StrategyState {
  prompt: PromptId;
  temperature: number;
  topP: number;
  seed: number;
}
export const INITIAL_STRATEGY: StrategyState = { prompt: "cat", temperature: 1, topP: 1, seed: 3 };
export type StrategyAction = { type: "prompt"; id: PromptId } | { type: "temperature"; value: number } | { type: "topP"; value: number } | { type: "seed"; raw: string } | { type: "reseed"; delta: number } | { type: "reset" };
export function strategyReducer(state: StrategyState, action: StrategyAction): StrategyState {
  switch (action.type) {
    case "prompt":
      return { ...state, prompt: action.id };
    case "temperature":
      return TEMPERATURES.some((t) => t === action.value) ? { ...state, temperature: action.value } : state;
    case "topP":
      return action.value > 0 && action.value <= 1 ? { ...state, topP: action.value } : state;
    case "seed": {
      const seed = parseWhole(action.raw, 0, 99_999);
      return seed === null ? state : { ...state, seed };
    }
    case "reseed":
      return { ...state, seed: Math.min(99_999, Math.max(0, state.seed + action.delta)) };
    case "reset":
      return INITIAL_STRATEGY;
  }
}
export const strategyView = (state: StrategyState) =>
  compute(() => {
    const prompt = promptIds(state.prompt);
    const sample: DecodingStrategy = { kind: "sample", temperature: state.temperature, ...(state.topP < 1 ? { topP: state.topP } : {}) };
    const run = (strategy: DecodingStrategy, seed: number) => generate(prompt, MODEL, { decoding: decoding(strategy), maxNewTokens: 8, seed, cache: true, eosToken: EOS });
    return { prompt, greedy: run({ kind: "greedy" }, 0), sampled: run(sample, state.seed), others: [1, 2, 3].map((d) => ({ seed: state.seed + d, run: run(sample, state.seed + d) })) };
  });

// ── 3. Top-k and top-p ──────────────────────────────────────────────────────────

export interface FilterState {
  prompt: PromptId;
  temperature: number;
  k: number;
  p: number;
  u: number;
}
export const INITIAL_FILTER: FilterState = { prompt: "cat", temperature: 1, k: 12, p: 0.9, u: 0.5 };
export type FilterAction = { type: "prompt"; id: PromptId } | { type: "temperature"; value: number } | { type: "k"; value: number } | { type: "p"; raw: string } | { type: "u"; raw: string } | { type: "reset" };
export function filterReducer(state: FilterState, action: FilterAction): FilterState {
  switch (action.type) {
    case "prompt":
      return { ...state, prompt: action.id };
    case "temperature":
      return TEMPERATURES.some((t) => t === action.value) ? { ...state, temperature: action.value } : state;
    case "k":
      return Number.isInteger(action.value) && action.value >= 1 && action.value <= VOCAB.length ? { ...state, k: action.value } : state;
    case "p": {
      const p = parseReal(action.raw, 0.01, 1);
      return p === null ? state : { ...state, p };
    }
    case "u": {
      const u = parseReal(action.raw, 0, 0.999);
      return u === null ? state : { ...state, u };
    }
    case "reset":
      return INITIAL_FILTER;
  }
}
export const filterView = (state: FilterState) =>
  compute(() => {
    const logits = nextLogits(promptIds(state.prompt));
    const base = renormalise(logitsToProbabilities(applyTemperature(logits, state.temperature)), ALLOWED);
    const afterK = topKFilter(base, state.k);
    const afterP = topPFilter(afterK.probabilities, state.p);
    const kept = afterK.kept.map((k, i) => k && (afterP.kept[i] ?? false));
    const final = afterP.probabilities;
    return { base, afterK, afterP, kept, final, keptMass: base.reduce((s, v, i) => s + (kept[i] ? v : 0), 0), token: sampleIndex(final, state.u) };
  });

// ── 4. Repetition penalty ───────────────────────────────────────────────────────

export const PENALTIES = [1, 1.2, 1.5, 2, 3, 5] as const;
export interface PenaltyState {
  prompt: PromptId;
  seen: boolean[];
  penalty: number;
}
const seenOf = (prompt: readonly number[]) => VOCAB.map((_, i) => prompt.includes(i));
export const INITIAL_PENALTY: PenaltyState = { prompt: "cat", seen: seenOf(promptIds("cat")), penalty: 2 };
export type PenaltyAction = { type: "prompt"; id: PromptId } | { type: "toggle"; index: number } | { type: "penalty"; value: number } | { type: "reset" };
export function penaltyReducer(state: PenaltyState, action: PenaltyAction): PenaltyState {
  switch (action.type) {
    case "prompt":
      return { ...state, prompt: action.id, seen: seenOf(promptIds(action.id)) };
    case "toggle":
      return action.index >= 0 && action.index < VOCAB.length ? { ...state, seen: state.seen.map((s, i) => (i === action.index ? !s : s)) } : state;
    case "penalty":
      return PENALTIES.some((p) => p === action.value) ? { ...state, penalty: action.value } : state;
    case "reset":
      return INITIAL_PENALTY;
  }
}
export const penaltyView = (state: PenaltyState) =>
  compute(() => {
    const prompt = promptIds(state.prompt);
    const logits = nextLogits(prompt);
    const history = state.seen.flatMap((s, i) => (s ? [i] : []));
    const penalised = applyRepetitionPenalty(logits, history, state.penalty);
    const before = renormalise(logitsToProbabilities(logits), ALLOWED);
    const after = renormalise(logitsToProbabilities(penalised), ALLOWED);
    const greedy = (penalty: number) => generate(prompt, MODEL, { decoding: decoding({ kind: "greedy" }, penalty), maxNewTokens: 8, seed: 0, cache: true, eosToken: EOS });
    return { logits, penalised, before, after, history, without: greedy(1), with: greedy(state.penalty) };
  });

// ── 5. The generation loop ──────────────────────────────────────────────────────

export interface LoopState {
  prompt: PromptId;
  strategy: "greedy" | "sample";
  temperature: number;
  topP: number;
  seed: number;
  maxNewTokens: number;
  eos: boolean;
  step: number;
}
export const INITIAL_LOOP: LoopState = { prompt: "cat", strategy: "sample", temperature: 2, topP: 1, seed: 3, maxNewTokens: 8, eos: true, step: 0 };
export type LoopAction =
  | { type: "prompt"; id: PromptId }
  | { type: "strategy"; value: "greedy" | "sample" }
  | { type: "temperature"; value: number }
  | { type: "topP"; value: number }
  | { type: "seed"; raw: string }
  | { type: "max"; raw: string }
  | { type: "eos"; value: boolean }
  | { type: "step"; value: number }
  | { type: "reset" };
export function loopReducer(state: LoopState, action: LoopAction): LoopState {
  const fresh = { ...state, step: 0 };
  switch (action.type) {
    case "prompt":
      return { ...fresh, prompt: action.id };
    case "strategy":
      return { ...fresh, strategy: action.value };
    case "temperature":
      return TEMPERATURES.some((t) => t === action.value) ? { ...fresh, temperature: action.value } : state;
    case "topP":
      return action.value > 0 && action.value <= 1 ? { ...fresh, topP: action.value } : state;
    case "seed": {
      const seed = parseWhole(action.raw, 0, 99_999);
      return seed === null ? state : { ...fresh, seed };
    }
    case "max": {
      const max = parseWhole(action.raw, 1, 16);
      return max === null ? state : { ...fresh, maxNewTokens: max };
    }
    case "eos":
      return { ...fresh, eos: action.value };
    case "step":
      return { ...state, step: Math.max(0, Math.min(action.value, 16)) };
    case "reset":
      return INITIAL_LOOP;
  }
}
export const loopView = (state: LoopState) =>
  compute(() => {
    const strategy: DecodingStrategy = state.strategy === "greedy" ? { kind: "greedy" } : { kind: "sample", temperature: state.temperature, ...(state.topP < 1 ? { topP: state.topP } : {}) };
    const run = generate(promptIds(state.prompt), MODEL, { decoding: decoding(strategy), maxNewTokens: state.maxNewTokens, seed: state.seed, cache: true, ...(state.eos ? { eosToken: EOS } : {}) });
    const step = clampIndex(state.step, run.steps.length);
    return { run, step, current: run.steps[step], words: words([...run.prompt, ...run.generated]) };
  });

// ── 6. KV cache ─────────────────────────────────────────────────────────────────

export interface CacheState {
  prompt: PromptId;
  newTokens: number;
  step: number;
  layer: number;
}
export const INITIAL_CACHE: CacheState = { prompt: "cat", newTokens: 6, step: 2, layer: 0 };
export type CacheAction = { type: "prompt"; id: PromptId } | { type: "newTokens"; raw: string } | { type: "step"; value: number } | { type: "layer"; value: number } | { type: "reset" };
export function cacheReducer(state: CacheState, action: CacheAction): CacheState {
  switch (action.type) {
    case "prompt":
      return { ...state, prompt: action.id, step: 0 };
    case "newTokens": {
      const n = parseWhole(action.raw, 1, 12);
      return n === null ? state : { ...state, newTokens: n, step: Math.min(state.step, n - 1) };
    }
    case "step":
      return { ...state, step: Math.max(0, Math.min(action.value, state.newTokens - 1)) };
    case "layer":
      return { ...state, layer: clampIndex(action.value, MODEL.decoderOnly.length) };
    case "reset":
      return INITIAL_CACHE;
  }
}
export interface CacheStepView {
  token: number;
  position: number;
  cacheLength: number;
  keys: readonly (readonly number[])[];
  weights: readonly (readonly number[])[];
  cachedLogits: number[];
  uncachedLogits: number[];
  maxDifference: number;
  cachedMultiplications: number;
  uncachedMultiplications: number;
}
const TINY: DecoderCostConfig = { dModel: 8, dFf: 16, layers: MODEL.decoderOnly.length, vocabSize: VOCAB.length };
export const cacheView = (state: CacheState) =>
  compute(() => {
    const prompt = promptIds(state.prompt);
    const run = generate(prompt, MODEL, { decoding: decoding({ kind: "greedy" }, 5), maxNewTokens: state.newTokens, seed: 0, cache: true });
    const first = prefill(prompt, MODEL);
    let cache: KvCache = first.cache;
    const steps: CacheStepView[] = [];
    run.generated.slice(0, -1).forEach((token, i) => {
      const position = prompt.length + i;
      const decoded = decodeStep(token, cache, MODEL);
      cache = decoded.cache;
      const sequence = [...prompt, ...run.generated.slice(0, i + 1)];
      const uncached = decoderOnlyForward(sequence, MODEL).logits[position] ?? [];
      const t = position + 1;
      steps.push({
        token,
        position,
        cacheLength: t,
        keys: cache.layers[state.layer]?.keys ?? [],
        weights: decoded.layers[state.layer]?.heads[0]?.weights ?? [],
        cachedLogits: decoded.logits,
        uncachedLogits: uncached,
        maxDifference: Math.max(...decoded.logits.map((v, j) => Math.abs(v - (uncached[j] ?? 0)))),
        cachedMultiplications: stepMultiplications(t, TINY, true),
        uncachedMultiplications: stepMultiplications(t, TINY, false),
      });
    });
    return { prompt, generated: run.generated, prefillKeys: first.cache.layers[state.layer]?.keys ?? [], steps, sequence: words([...prompt, ...run.generated]) };
  });

// ── 7. Cost, memory and latency ─────────────────────────────────────────────────

export const MODEL_PRESETS = [
  { id: "gpt2", label: "GPT-2 small", description: "12 layers, d_model 768, 12 heads of 64, standard FFN 3,072, V 50,257 (Radford et al., 2019).", layers: 12, dModel: 768, kvHeads: 12, headDim: 64, dFf: 3072, vocab: 50257, swiglu: false },
  { id: "llama7", label: "LLaMA 2 7B", description: "32 layers, d_model 4,096, 32 heads of 128, SwiGLU 11,008, V 32,000 (Touvron et al., 2023).", layers: 32, dModel: 4096, kvHeads: 32, headDim: 128, dFf: 11008, vocab: 32000, swiglu: true },
  { id: "llama70", label: "LLaMA 2 70B (GQA)", description: "80 layers, d_model 8,192, 64 query heads but only 8 KV heads of 128, SwiGLU 28,672, V 32,000.", layers: 80, dModel: 8192, kvHeads: 8, headDim: 128, dFf: 28672, vocab: 32000, swiglu: true },
] as const;
export const PRECISIONS = [
  { value: 4, label: "fp32 (4 B)" },
  { value: 2, label: "fp16 / bf16 (2 B)" },
  { value: 1, label: "int8 (1 B)" },
] as const;

export interface PerformanceState {
  model: (typeof MODEL_PRESETS)[number]["id"];
  promptLength: number;
  newTokens: number;
  batch: number;
  bytesPerValue: number;
  timing: TimelineModel;
}
export const INITIAL_PERFORMANCE: PerformanceState = { model: "llama7", promptLength: 1024, newTokens: 256, batch: 1, bytesPerValue: 2, timing: { prefillMsPerToken: 0.05, decodeMsPerStep: 20, decodeMsPerContextToken: 0.002 } };
export type PerformanceAction =
  | { type: "model"; id: PerformanceState["model"] }
  | { type: "field"; field: "promptLength" | "newTokens" | "batch"; raw: string }
  | { type: "precision"; value: number }
  | { type: "timing"; field: keyof TimelineModel; raw: string }
  | { type: "reset" };
const FIELD_LIMITS = { promptLength: [1, 131_072], newTokens: [1, 4096], batch: [1, 256] } as const;
export function performanceReducer(state: PerformanceState, action: PerformanceAction): PerformanceState {
  switch (action.type) {
    case "model":
      return MODEL_PRESETS.some((m) => m.id === action.id) ? { ...state, model: action.id } : state;
    case "field": {
      const [min, max] = FIELD_LIMITS[action.field];
      const v = parseWhole(action.raw, min, max);
      return v === null ? state : { ...state, [action.field]: v };
    }
    case "precision":
      return PRECISIONS.some((p) => p.value === action.value) ? { ...state, bytesPerValue: action.value } : state;
    case "timing": {
      const v = parseReal(action.raw, 0, 1000);
      return v === null ? state : { ...state, timing: { ...state.timing, [action.field]: v } };
    }
    case "reset":
      return INITIAL_PERFORMANCE;
  }
}
export const performanceView = (state: PerformanceState) =>
  compute(() => {
    const m = MODEL_PRESETS.find((p) => p.id === state.model) ?? MODEL_PRESETS[0];
    const config: DecoderCostConfig = { dModel: m.dModel, dFf: m.dFf, layers: m.layers, vocabSize: m.vocab, kvDim: m.kvHeads * m.headDim, ffnMatrices: m.swiglu ? 3 : 2 };
    const tokens = state.promptLength + state.newTokens;
    const cacheBytes = kvCacheBytes({ layers: m.layers, kvHeads: m.kvHeads, headDim: m.headDim, tokens, batch: state.batch, bytesPerValue: state.bytesPerValue });
    const perToken = kvCacheBytes({ layers: m.layers, kvHeads: m.kvHeads, headDim: m.headDim, tokens: 1, bytesPerValue: state.bytesPerValue });
    const totals = generationMultiplications(state.promptLength, Math.min(state.newTokens, 1024), config);
    const times = illustrativeTimeline(state.promptLength, state.newTokens, state.timing);
    const metrics = latencyMetrics(times);
    return { model: m, cacheBytes, perToken, totals, totalsCapped: state.newTokens > 1024, times, metrics, firstStep: stepMultiplications(state.promptLength + 1, config, true), lastStep: stepMultiplications(tokens, config, true) };
  });

export const LIMITS = { MAX_CONTEXT };
export type { Computed };
