/**
 * Everything that runs in the LLM Inference Implement lessons: reference tests of lib/inference,
 * a runner per lesson for typed input, and the "find the correct implementation" exercises. The
 * model is the synthetic decoder-only model of Module 07; its outputs carry no meaning.
 */
import { EOS, MODEL, NEXT_LOGITS, PROMPT, SUPPRESS, VOCAB, decoding, ids, words } from "../../content/llm-inference/example-data";
import { buildModel } from "../../content/transformer-architectures/model-data";
import { decoderOnlyForward } from "../architectures/architectures";
import { parseTokens } from "../architectures-course/registry";
import { AttentionError } from "../attention/errors";
import { scaledDotProductAttention } from "../attention/scaled-dot-product";
import { num, parseWhole, row, shape, type Parsed } from "../attention-course/runtime";
import type { CandidateExercise, CourseTest, RunnerOutput, RunnerSpec } from "../course/course-tests";
import { illustrativeTimeline, kvCacheBytes, latencyMetrics, stepMultiplications } from "../inference/cost";
import { MAX_CONTEXT, generate } from "../inference/generate";
import { appendToCache, cacheLength, createKvCache, decodeStep, prefill } from "../inference/kv-cache";
import { allowedProbabilities, applyRepetitionPenalty, applyTemperature, chooseNextToken, greedyToken, logitsToProbabilities, rankTokens, sampleIndex, topKFilter, topPFilter } from "../inference/sampling";
import { seededRandom } from "../transformer/random";
import {
  appendV1,
  appendV2,
  appendV3,
  cacheBytesV1,
  cacheBytesV2,
  cacheBytesV3,
  cachedHeadV1,
  cachedHeadV2,
  cachedHeadV3,
  greedyV1,
  greedyV2,
  greedyV3,
  loopV1,
  loopV2,
  loopV3,
  penaltyV1,
  penaltyV2,
  penaltyV3,
  sampleV1,
  sampleV2,
  sampleV3,
  softmaxV1,
  softmaxV2,
  softmaxV3,
  temperatureV1,
  temperatureV2,
  temperatureV3,
  topKV1,
  topKV2,
  topKV3,
  topPV1,
  topPV2,
  topPV3,
  tpotV1,
  tpotV2,
  tpotV3,
  type CacheShape,
} from "./candidates";

export const LI_COURSE_LESSON_IDS = ["softmax", "greedy", "temperature", "top-k", "top-p", "sampling", "repetition-penalty", "generation-loop", "kv-cache", "cached-attention", "cost", "latency"] as const;
export type LiCourseLessonId = (typeof LI_COURSE_LESSON_IDS)[number];

type Rows = readonly (readonly number[])[];
const ALLOWED = VOCAB.map((_, i) => !SUPPRESS.includes(i));
const close = (a: readonly number[], b: readonly number[], tolerance = 1e-10) => a.length === b.length && a.every((v, i) => Math.abs(v - (b[i] ?? Number.NaN)) < tolerance);
const sum = (v: readonly number[]) => v.reduce((a, b) => a + b, 0);
const BOS_ONLY = ids(["<bos>"]);
const greedyRun = (prompt: readonly number[], maxNewTokens: number, extra: { eosToken?: number; cache?: boolean } = {}) => generate(prompt, MODEL, { decoding: decoding({ kind: "greedy" }), maxNewTokens, seed: 0, cache: extra.cache ?? true, ...(extra.eosToken === undefined ? {} : { eosToken: extra.eosToken }) });
const FIRST_GREEDY = greedyRun(PROMPT, 1).generated[0] ?? 0;
const TINY = { dModel: 8, dFf: 16, layers: 2, vocabSize: 12 };
const fullLogits = (sequence: readonly number[]) => decoderOnlyForward(sequence, MODEL).logits;
const MAX_ALLOWED = NEXT_LOGITS.reduce((best, z, i) => (ALLOWED[i] && z > (NEXT_LOGITS[best] ?? -Infinity) ? i : best), ALLOWED.indexOf(true));

export const LI_COURSE_TESTS: Readonly<Record<LiCourseLessonId, readonly CourseTest[]>> = {
  softmax: [
    { call: "logitsToProbabilities([0, ln 3])", expected: { kind: "value", value: [0.25, 0.75] }, why: "e⁰ : e^(ln 3) = 1 : 3.", run: () => logitsToProbabilities([0, Math.log(3)]) },
    { call: "logitsToProbabilities([1000, 1001])", expected: { kind: "value", value: logitsToProbabilities([0, 1]) }, why: "Only differences matter; nothing overflows.", run: () => logitsToProbabilities([1000, 1001]) },
    { call: "logitsToProbabilities([2, 2, 2, 2])", expected: { kind: "value", value: [0.25, 0.25, 0.25, 0.25] }, why: "Equal logits, equal probabilities.", run: () => logitsToProbabilities([2, 2, 2, 2]) },
    { call: "logitsToProbabilities([7])", expected: { kind: "value", value: [1] }, why: "One token takes all the mass.", run: () => logitsToProbabilities([7]) },
    { call: "the model's next-token probabilities sum to 1", expected: { kind: "value", value: true }, why: "A distribution over 12 tokens.", run: () => Math.abs(sum(logitsToProbabilities(NEXT_LOGITS)) - 1) < 1e-12 },
    { call: "softmax keeps the ranking", expected: { kind: "value", value: true }, why: "exp is increasing.", run: () => JSON.stringify(rankTokens(logitsToProbabilities(NEXT_LOGITS))) === JSON.stringify(rankTokens(NEXT_LOGITS)) },
    { call: "logitsToProbabilities([])", expected: { kind: "throws", problem: "empty-vector" }, why: "No tokens.", run: () => logitsToProbabilities([]) },
    { call: "logitsToProbabilities([1, NaN])", expected: { kind: "throws", problem: "non-finite" }, why: "Logits must be finite.", run: () => logitsToProbabilities([1, Number.NaN]) },
    { call: "logitsToProbabilities([Infinity, 0])", expected: { kind: "throws", problem: "non-finite" }, why: "+∞ would give ∞/∞.", run: () => logitsToProbabilities([Infinity, 0]) },
  ],
  greedy: [
    { call: "greedyToken([0.1, 3, -2])", expected: { kind: "value", value: 1 }, why: "The largest logit.", run: () => greedyToken([0.1, 3, -2]) },
    { call: "greedyToken([3, 1, 3])", expected: { kind: "value", value: 0 }, why: "On a tie, the first index.", run: () => greedyToken([3, 1, 3]) },
    { call: "greedyToken([5, 1, 3], [false, true, true])", expected: { kind: "value", value: 2 }, why: "Suppressed tokens are skipped.", run: () => greedyToken([5, 1, 3], [false, true, true]) },
    { call: "greedy on the model, <pad> and <bos> suppressed", expected: { kind: "value", value: MAX_ALLOWED }, why: "The largest allowed logit.", run: () => greedyToken(NEXT_LOGITS, ALLOWED) },
    { call: "chooseNextToken(…, greedy).u", expected: { kind: "value", value: null }, why: "Greedy draws no random number.", run: () => chooseNextToken([1, 2], [], { strategy: { kind: "greedy" } }, () => 0.5).u },
    { call: "greedy is unchanged by temperature", expected: { kind: "value", value: true }, why: "Dividing by T > 0 keeps the order.", run: () => [0.3, 1, 4].every((t) => greedyToken(applyTemperature(NEXT_LOGITS, t)) === greedyToken(NEXT_LOGITS)) },
    { call: "greedyToken([])", expected: { kind: "throws", problem: "empty-vector" }, why: "No tokens.", run: () => greedyToken([]) },
    { call: "greedyToken([1, 2], [false, false])", expected: { kind: "throws", problem: "fully-masked" }, why: "Every token is suppressed.", run: () => greedyToken([1, 2], [false, false]) },
  ],
  temperature: [
    { call: "applyTemperature([2, -4], 2)", expected: { kind: "value", value: [1, -2] }, why: "z / T.", run: () => applyTemperature([2, -4], 2) },
    { call: "applyTemperature([1, 2, 3], 1)", expected: { kind: "value", value: [1, 2, 3] }, why: "T = 1 changes nothing.", run: () => applyTemperature([1, 2, 3], 1) },
    { call: "T = 0.5 sharpens", expected: { kind: "value", value: true }, why: "The top token gains probability.", run: () => Math.max(...logitsToProbabilities(applyTemperature(NEXT_LOGITS, 0.5))) > Math.max(...logitsToProbabilities(NEXT_LOGITS)) },
    { call: "T = 1000 is almost uniform", expected: { kind: "value", value: true }, why: "Differences shrink by 1000×.", run: () => { const p = logitsToProbabilities(applyTemperature(NEXT_LOGITS, 1000)); return Math.max(...p) - Math.min(...p) < 0.01; } },
    { call: "softmax(z / 3) sums to 1", expected: { kind: "value", value: true }, why: "Still a distribution.", run: () => Math.abs(sum(logitsToProbabilities(applyTemperature(NEXT_LOGITS, 3))) - 1) < 1e-12 },
    { call: "applyTemperature(z, 0)", expected: { kind: "throws", problem: "invalid-scale" }, why: "Division by 0: use greedy decoding.", run: () => applyTemperature([1, 2], 0) },
    { call: "applyTemperature(z, -1)", expected: { kind: "throws", problem: "invalid-scale" }, why: "A negative T would invert the ranking.", run: () => applyTemperature([1, 2], -1) },
    { call: "applyTemperature(z, NaN)", expected: { kind: "throws", problem: "invalid-scale" }, why: "T must be a finite number.", run: () => applyTemperature([1, 2], Number.NaN) },
  ],
  "top-k": [
    { call: "topKFilter([0.5, 0.2, 0.2, 0.1], 2).kept", expected: { kind: "value", value: [true, true, false, false] }, why: "The two largest; the tie goes to the lower index.", run: () => topKFilter([0.5, 0.2, 0.2, 0.1], 2).kept },
    { call: "topKFilter([0.5, 0.2, 0.2, 0.1], 2).probabilities", expected: { kind: "value", value: [5 / 7, 2 / 7, 0, 0] }, why: "Divided by the kept mass 0.7.", run: () => topKFilter([0.5, 0.2, 0.2, 0.1], 2).probabilities },
    { call: "topKFilter([0.25, 0.75], 1).probabilities", expected: { kind: "value", value: [0, 1] }, why: "k = 1 is greedy.", run: () => topKFilter([0.25, 0.75], 1).probabilities },
    { call: "topKFilter(p, 99) keeps everything", expected: { kind: "value", value: [true, true, true] }, why: "k ≥ V: no filtering.", run: () => topKFilter([0.2, 0.3, 0.5], 99).kept },
    { call: "the filtered probabilities sum to 1", expected: { kind: "value", value: true }, why: "Renormalised.", run: () => Math.abs(sum(topKFilter(logitsToProbabilities(NEXT_LOGITS), 3).probabilities) - 1) < 1e-12 },
    { call: "topKFilter(p, 0)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "Keep at least one token.", run: () => topKFilter([0.5, 0.5], 0) },
    { call: "topKFilter(p, 1.5)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "k is a whole number.", run: () => topKFilter([0.5, 0.5], 1.5) },
    { call: "topKFilter([0.5, 0.6], 1)", expected: { kind: "throws", problem: "invalid-scale" }, why: "Not a distribution (sums to 1.1).", run: () => topKFilter([0.5, 0.6], 1) },
  ],
  "top-p": [
    { call: "topPFilter([0.5, 0.3, 0.15, 0.05], 0.6).kept", expected: { kind: "value", value: [true, true, false, false] }, why: "0.5 < 0.6, so 0.3 is added: it crosses p and is kept.", run: () => topPFilter([0.5, 0.3, 0.15, 0.05], 0.6).kept },
    { call: "…its mass", expected: { kind: "value", value: 0.8 }, why: "0.5 + 0.3.", run: () => topPFilter([0.5, 0.3, 0.15, 0.05], 0.6).mass },
    { call: "…its probabilities", expected: { kind: "value", value: [0.625, 0.375, 0, 0] }, why: "Divided by 0.8.", run: () => topPFilter([0.5, 0.3, 0.15, 0.05], 0.6).probabilities },
    { call: "topPFilter(p, 0.5).kept", expected: { kind: "value", value: [true, false, false, false] }, why: "The first token already reaches 0.5.", run: () => topPFilter([0.5, 0.3, 0.15, 0.05], 0.5).kept },
    { call: "topPFilter(p, 1).kept", expected: { kind: "value", value: [true, true, true, true] }, why: "p = 1 keeps everything.", run: () => topPFilter([0.5, 0.3, 0.15, 0.05], 1).kept },
    { call: "topPFilter([0.1, 0.6, 0.3], 0.7).kept", expected: { kind: "value", value: [false, true, true] }, why: "Sorted first: 0.6, then 0.3 crosses 0.7.", run: () => topPFilter([0.1, 0.6, 0.3], 0.7).kept },
    { call: "topPFilter([0.9, 0.1], 0.01).kept", expected: { kind: "value", value: [true, false] }, why: "At least one token always survives.", run: () => topPFilter([0.9, 0.1], 0.01).kept },
    { call: "topPFilter(p, 0)", expected: { kind: "throws", problem: "invalid-scale" }, why: "p is in (0, 1].", run: () => topPFilter([1], 0) },
    { call: "topPFilter(p, 1.5)", expected: { kind: "throws", problem: "invalid-scale" }, why: "p is in (0, 1].", run: () => topPFilter([1], 1.5) },
  ],
  sampling: [
    { call: "sampleIndex([0.5, 0, 0.5], 0.49)", expected: { kind: "value", value: 0 }, why: "0.49 < 0.5, the first running total.", run: () => sampleIndex([0.5, 0, 0.5], 0.49) },
    { call: "sampleIndex([0.5, 0, 0.5], 0.5)", expected: { kind: "value", value: 2 }, why: "0.5 is not below 0.5; token 1 has probability 0; the total passes 0.5 at token 2.", run: () => sampleIndex([0.5, 0, 0.5], 0.5) },
    { call: "sampleIndex([0.5, 0, 0.5], 0)", expected: { kind: "value", value: 0 }, why: "The smallest u picks the first non-zero token.", run: () => sampleIndex([0.5, 0, 0.5], 0) },
    { call: "a zero-probability token is never drawn", expected: { kind: "value", value: true }, why: "Its interval is empty.", run: () => Array.from({ length: 100 }, (_, i) => sampleIndex([0.5, 0, 0.5], i / 100)).every((t) => t !== 1) },
    { call: "seededRandom(7) repeats", expected: { kind: "value", value: true }, why: "Same seed, same sequence.", run: () => { const a = seededRandom(7); const b = seededRandom(7); return [0, 1, 2].every(() => a() === b()); } },
    { call: "frequencies match the probabilities", expected: { kind: "value", value: true }, why: "5,000 seeded draws from [0.1, 0.6, 0.3], each within 0.03.", run: () => { const r = seededRandom(11); const c = [0, 0, 0]; for (let i = 0; i < 5000; i++) { const t = sampleIndex([0.1, 0.6, 0.3], r()); c[t] = (c[t] ?? 0) + 1; } return c.every((n, i) => Math.abs(n / 5000 - ([0.1, 0.6, 0.3][i] ?? 0)) < 0.03); } },
    { call: "sampleIndex(p, 1)", expected: { kind: "throws", problem: "invalid-scale" }, why: "u is in [0, 1).", run: () => sampleIndex([1], 1) },
    { call: "sampleIndex(p, -0.1)", expected: { kind: "throws", problem: "invalid-scale" }, why: "u is in [0, 1).", run: () => sampleIndex([1], -0.1) },
    { call: "sampleIndex([0.7, 0.7], 0.1)", expected: { kind: "throws", problem: "invalid-scale" }, why: "Not a distribution.", run: () => sampleIndex([0.7, 0.7], 0.1) },
  ],
  "repetition-penalty": [
    { call: "applyRepetitionPenalty([2, -2, 1], [0, 1, 1], 2)", expected: { kind: "value", value: [1, -4, 1] }, why: "2 ÷ 2; −2 × 2; token 2 unseen.", run: () => applyRepetitionPenalty([2, -2, 1], [0, 1, 1], 2) },
    { call: "θ = 1", expected: { kind: "value", value: [2, -2, 1] }, why: "No change.", run: () => applyRepetitionPenalty([2, -2, 1], [0, 1], 1) },
    { call: "applyRepetitionPenalty([4], [0, 0, 0], 2)", expected: { kind: "value", value: [2] }, why: "Once per token, not per occurrence.", run: () => applyRepetitionPenalty([4], [0, 0, 0], 2) },
    { call: "an unseen token keeps its logit", expected: { kind: "value", value: 3 }, why: "Only history is penalised.", run: () => applyRepetitionPenalty([3, 3], [0], 2)[1] },
    { call: "a seen token becomes less likely", expected: { kind: "value", value: true }, why: "Whatever the sign of its logit.", run: () => [0, 2].every((id) => (logitsToProbabilities(applyRepetitionPenalty([2, -2, 1], [id], 1.5))[id] ?? 1) < (logitsToProbabilities([2, -2, 1])[id] ?? 0)) },
    { call: "applyRepetitionPenalty(z, h, 0)", expected: { kind: "throws", problem: "invalid-scale" }, why: "θ must be above 0.", run: () => applyRepetitionPenalty([1], [0], 0) },
    { call: "applyRepetitionPenalty([1], [3], 1.2)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Id 3 is not in a vocabulary of 1.", run: () => applyRepetitionPenalty([1], [3], 1.2) },
    { call: "applyRepetitionPenalty([NaN], [], 1.2)", expected: { kind: "throws", problem: "non-finite" }, why: "Logits must be finite.", run: () => applyRepetitionPenalty([Number.NaN], [], 1.2) },
  ],
  "generation-loop": [
    { call: "cached and uncached greedy loops agree", expected: { kind: "value", value: true }, why: "Same tokens either way.", run: () => JSON.stringify(greedyRun(PROMPT, 6).generated) === JSON.stringify(greedyRun(PROMPT, 6, { cache: false }).generated) },
    { call: "maxNewTokens = 3: length and stop reason", expected: { kind: "value", value: [3, "max-tokens"] }, why: "The budget ends the loop.", run: () => { const r = greedyRun(PROMPT, 3); return [r.generated.length, r.stopReason]; } },
    { call: "EOS = the first greedy token", expected: { kind: "value", value: [[FIRST_GREEDY], "eos"] }, why: "Generation stops as soon as EOS is chosen; it is kept.", run: () => { const r = greedyRun(PROMPT, 10, { eosToken: FIRST_GREEDY }); return [r.generated, r.stopReason]; } },
    { call: "a huge budget stops at the context limit", expected: { kind: "value", value: [MAX_CONTEXT, "context-full"] }, why: `At most ${MAX_CONTEXT} tokens in total.`, run: () => { const r = greedyRun(PROMPT, 100); return [r.prompt.length + r.generated.length, r.stopReason]; } },
    { call: "step 2 sees the prompt plus token 1", expected: { kind: "value", value: true }, why: "Each output is fed back.", run: () => { const r = greedyRun(PROMPT, 3); return JSON.stringify(r.steps[1]?.context) === JSON.stringify([...PROMPT, r.generated[0]]); } },
    { call: "sampling with the same seed repeats", expected: { kind: "value", value: true }, why: "Seeded draws.", run: () => { const g = (s: number) => generate(PROMPT, MODEL, { decoding: decoding({ kind: "sample", temperature: 1.5 }), maxNewTokens: 8, seed: s, cache: true }).generated; return JSON.stringify(g(4)) === JSON.stringify(g(4)); } },
    { call: "greedy ignores the seed", expected: { kind: "value", value: true }, why: "No randomness.", run: () => JSON.stringify(generate(PROMPT, MODEL, { decoding: decoding({ kind: "greedy" }), maxNewTokens: 5, seed: 1, cache: true }).generated) === JSON.stringify(generate(PROMPT, MODEL, { decoding: decoding({ kind: "greedy" }), maxNewTokens: 5, seed: 2, cache: true }).generated) },
    { call: "generate([], …)", expected: { kind: "throws", problem: "too-long" }, why: "A prompt needs at least <bos>.", run: () => greedyRun([], 3) },
    { call: "generate(prompt, …, maxNewTokens 0)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "Generate at least one token.", run: () => greedyRun(PROMPT, 0) },
  ],
  "kv-cache": [
    { call: "createKvCache(2)", expected: { kind: "value", value: [2, 0] }, why: "Two empty layers.", run: () => { const c = createKvCache(2); return [c.layers.length, cacheLength(c)]; } },
    { call: "appendToCache(empty, 0, [1, 2], [3, 4]).layers[0].keys", expected: { kind: "value", value: [[1, 2]] }, why: "One key row.", run: () => appendToCache(createKvCache(2), 0, [1, 2], [3, 4]).layers[0]?.keys },
    { call: "the old cache is unchanged", expected: { kind: "value", value: 0 }, why: "A new cache is returned.", run: () => { const c = createKvCache(1); appendToCache(c, 0, [1], [1]); return c.layers[0]?.keys.length; } },
    { call: "other layers are unchanged", expected: { kind: "value", value: [] }, why: "Only `layer` grows.", run: () => appendToCache(createKvCache(2), 0, [1, 2], [3, 4]).layers[1]?.keys },
    { call: "prefill(<bos> the cat): cache length", expected: { kind: "value", value: 3 }, why: "One row per prompt token.", run: () => cacheLength(prefill(PROMPT, MODEL).cache) },
    { call: "prefill keys = the forward pass's K", expected: { kind: "value", value: true }, why: "Copied from block 1's packed keys.", run: () => JSON.stringify(prefill(PROMPT, MODEL).cache.layers[0]?.keys) === JSON.stringify(decoderOnlyForward(PROMPT, MODEL).blocks[0]?.attention.projected.key) },
    { call: "appendToCache(cache with width 2, 0, [1], [1])", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Every row has the same width.", run: () => appendToCache(appendToCache(createKvCache(1), 0, [1, 2], [1, 2]), 0, [1], [1]) },
    { call: "appendToCache(cache, 5, …)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "No layer 5.", run: () => appendToCache(createKvCache(2), 5, [1], [1]) },
    { call: "createKvCache(0)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "At least one layer.", run: () => createKvCache(0) },
  ],
  "cached-attention": [
    { call: "decodeStep(“sat”) logits = full forward at position 3", expected: { kind: "value", value: true }, why: "The cache changes the work, not the result (within 1e-10).", run: () => close(decodeStep(ids(["sat"])[0] ?? 0, prefill(PROMPT, MODEL).cache, MODEL).logits, fullLogits(ids(["<bos>", "the", "cat", "sat"]))[3] ?? []) },
    { call: "cache length after one step", expected: { kind: "value", value: 4 }, why: "3 + 1.", run: () => cacheLength(decodeStep(6, prefill(PROMPT, MODEL).cache, MODEL).cache) },
    { call: "the new query's weights", expected: { kind: "value", value: [1, 4] }, why: "One query, all 4 keys: the whole context.", run: () => { const w = decodeStep(6, prefill(PROMPT, MODEL).cache, MODEL).layers[0]?.heads[0]?.weights ?? []; return [w.length, w[0]?.length]; } },
    { call: "the weights sum to 1", expected: { kind: "value", value: true }, why: "Softmax over the cached keys.", run: () => Math.abs(sum(decodeStep(6, prefill(PROMPT, MODEL).cache, MODEL).layers[1]?.heads[1]?.weights[0] ?? []) - 1) < 1e-12 },
    { call: "every step of a 7-token sequence agrees", expected: { kind: "value", value: true }, why: "Prefill <bos>, then six cached steps.", run: () => { const seq = ids(["<bos>", "the", "cat", "sat", "on", "the", "mat"]); const full = fullLogits(seq); let c = prefill(seq.slice(0, 1), MODEL).cache; return seq.slice(1).every((id, i) => { const s = decodeStep(id, c, MODEL); c = s.cache; return close(s.logits, full[i + 1] ?? []); }); } },
    { call: "Post-LN model agrees too", expected: { kind: "value", value: true }, why: "Both arrangements are cached.", run: () => { const post = buildModel("post"); return close(decodeStep(6, prefill(PROMPT, post).cache, post).logits, decoderOnlyForward(ids(["<bos>", "the", "cat", "sat"]), post).logits[3] ?? []); } },
    { call: "decodeStep(3, createKvCache(5), MODEL)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "The cache must have one layer per block (2).", run: () => decodeStep(3, createKvCache(5), MODEL) },
    { call: "decodeStep(99, cache, MODEL)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Id 99 is not in the vocabulary.", run: () => decodeStep(99, prefill(PROMPT, MODEL).cache, MODEL) },
  ],
  cost: [
    { call: "kvCacheBytes(LLaMA 2 7B, 4,096 tokens, fp16)", expected: { kind: "value", value: 2 * 1024 ** 3 }, why: "2 × 32 × 32 × 128 × 4,096 × 2 B = 2 GiB.", run: () => kvCacheBytes({ layers: 32, kvHeads: 32, headDim: 128, tokens: 4096 }) },
    { call: "…with 8 KV heads (GQA)", expected: { kind: "value", value: 512 * 1024 ** 2 }, why: "4× fewer KV heads, 4× less memory.", run: () => kvCacheBytes({ layers: 32, kvHeads: 8, headDim: 128, tokens: 4096 }) },
    { call: "…batch 4", expected: { kind: "value", value: 8 * 1024 ** 3 }, why: "Linear in the batch.", run: () => kvCacheBytes({ layers: 32, kvHeads: 32, headDim: 128, tokens: 4096, batch: 4 }) },
    { call: "…fp32", expected: { kind: "value", value: 4 * 1024 ** 3 }, why: "4 bytes per value.", run: () => kvCacheBytes({ layers: 32, kvHeads: 32, headDim: 128, tokens: 4096, bytesPerValue: 4 }) },
    { call: "an empty cache", expected: { kind: "value", value: 0 }, why: "0 tokens.", run: () => kvCacheBytes({ layers: 1, kvHeads: 1, headDim: 1, tokens: 0 }) },
    { call: "stepMultiplications(10, tiny, cached)", expected: { kind: "value", value: 2 * (256 + 256 + 160) + 96 }, why: "Per layer 4·64 + 2·8·16 + 2·10·8, plus 8·12 for the head.", run: () => stepMultiplications(10, TINY, true) },
    { call: "stepMultiplications(10, tiny, uncached)", expected: { kind: "value", value: 2 * (10 * 512 + 2 * 100 * 8) + 96 }, why: "All 10 positions recomputed, attention 2·t²·d.", run: () => stepMultiplications(10, TINY, false) },
    { call: "cached step at t = 20 minus t = 10", expected: { kind: "value", value: 2 * 2 * 10 * 8 }, why: "Attention over the cache still grows with t.", run: () => stepMultiplications(20, TINY, true) - stepMultiplications(10, TINY, true) },
    { call: "kvCacheBytes(layers 0, …)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "At least one layer.", run: () => kvCacheBytes({ layers: 0, kvHeads: 1, headDim: 1, tokens: 1 }) },
    { call: "kvCacheBytes(…, bytesPerValue 0)", expected: { kind: "throws", problem: "invalid-scale" }, why: "Values take space.", run: () => kvCacheBytes({ layers: 1, kvHeads: 1, headDim: 1, tokens: 1, bytesPerValue: 0 }) },
  ],
  latency: [
    { call: "latencyMetrics([200, 250, 300, 350])", expected: { kind: "value", value: { ttftMs: 200, tpotMs: 50, totalMs: 350, tokensPerSecond: 4 / 0.35 } }, why: "TTFT 200; three gaps of 50; 4 tokens in 0.35 s.", run: () => latencyMetrics([200, 250, 300, 350]) },
    { call: "latencyMetrics([120]).tpotMs", expected: { kind: "value", value: null }, why: "One token has no gaps.", run: () => latencyMetrics([120]).tpotMs },
    { call: "latencyMetrics([1000, 2000]).tokensPerSecond", expected: { kind: "value", value: 1 }, why: "2 tokens in 2 s.", run: () => latencyMetrics([1000, 2000]).tokensPerSecond },
    { call: "illustrativeTimeline(100, 3, …)", expected: { kind: "value", value: [120, 150.1, 180.3] }, why: "20 + 100·1 ms, then 20 + 101·0.1, then 20 + 102·0.1.", run: () => illustrativeTimeline(100, 3, { prefillMsPerToken: 1, decodeMsPerStep: 20, decodeMsPerContextToken: 0.1 }) },
    { call: "a longer prompt raises TTFT", expected: { kind: "value", value: true }, why: "Prefill covers the whole prompt.", run: () => { const m = { prefillMsPerToken: 0.05, decodeMsPerStep: 20, decodeMsPerContextToken: 0.002 }; return latencyMetrics(illustrativeTimeline(4096, 4, m)).ttftMs > latencyMetrics(illustrativeTimeline(256, 4, m)).ttftMs; } },
    { call: "latencyMetrics([])", expected: { kind: "throws", problem: "empty-vector" }, why: "No tokens.", run: () => latencyMetrics([]) },
    { call: "latencyMetrics([100, 90])", expected: { kind: "throws", problem: "invalid-scale" }, why: "Times cannot go backwards.", run: () => latencyMetrics([100, 90]) },
    { call: "illustrativeTimeline(…, negative timing)", expected: { kind: "throws", problem: "invalid-scale" }, why: "Durations are at least 0.", run: () => illustrativeTimeline(10, 2, { prefillMsPerToken: -1, decodeMsPerStep: 1, decodeMsPerContextToken: 0 }) },
  ],
};

// ── Runners ─────────────────────────────────────────────────────────────────

function attempt(calculate: () => { label: string; value: string }[]): RunnerOutput {
  try {
    return { ok: true, rows: calculate() };
  } catch (error) {
    if (!(error instanceof AttentionError)) throw error;
    return { ok: true, rows: [{ label: "refused", value: `✗ ${error.problem}: ${error.message}` }] };
  }
}

/** Up to `max` numbers separated by spaces or commas (logit rows here have 12). */
export function parseNumbers(text: string, name: string, max = 12): Parsed<number[]> {
  const pieces = text.trim().split(/[\s,]+/).filter((p) => p !== "");
  if (pieces.length === 0) return { ok: false, message: `${name} need at least one number.` };
  if (pieces.length > max) return { ok: false, message: `${name}: use at most ${max} numbers here.` };
  const values: number[] = [];
  for (const piece of pieces) {
    const v = /^-?(\d+\.?\d*|\.\d+)(e-?\d+)?$/i.test(piece) ? Number(piece) : Number.NaN;
    if (!Number.isFinite(v)) return { ok: false, message: `${name}: “${piece}” is not a number.` };
    values.push(v);
  }
  return { ok: true, value: values };
}
const parseDecimal = (text: string) => (/^\s*-?\d+(\.\d+)?\s*$/.test(text) ? Number(text) : null);
const LOGITS_TEXT = NEXT_LOGITS.map((z) => num(Math.round(z * 100) / 100).replace("−", "-")).join(" ");
const pct = (p: readonly number[]) => `[${p.map((v) => `${(100 * v).toFixed(1)}%`).join(", ")}]`;

export const LI_RUNNERS: Readonly<Record<LiCourseLessonId, RunnerSpec>> = {
  softmax: {
    intro: "Type up to 12 logits. The runner shows the stable softmax's working.",
    inputs: [{ label: "Logits", defaultValue: "2 1 0" }],
    samples: [
      { label: "Small", values: ["2 1 0"] },
      { label: "Huge", values: ["1000 1001 1002"] },
      { label: "Model", values: [LOGITS_TEXT] },
    ],
    run: ([text = ""]) => {
      const z = parseNumbers(text, "The logits");
      if (!z.ok) return z;
      return attempt(() => {
        const max = Math.max(...z.value);
        const exps = z.value.map((v) => Math.exp(v - max));
        return [
          { label: "max z", value: num(max) },
          { label: "exp(z − max)", value: row(exps) },
          { label: "Σ", value: num(sum(exps)) },
          { label: "p", value: row(logitsToProbabilities(z.value)) },
        ];
      });
    },
  },
  greedy: {
    intro: "Type logits and, optionally, token indices to suppress. The runner returns the greedy choice.",
    inputs: [
      { label: "Logits", defaultValue: "1 4 2 4" },
      { label: "Suppress (indices, optional)", defaultValue: "" },
    ],
    samples: [
      { label: "Tie", values: ["1 4 2 4", ""] },
      { label: "Suppress 1", values: ["1 4 2 4", "1"] },
      { label: "All suppressed", values: ["1 2", "0 1"] },
    ],
    run: ([text = "", suppress = ""]) => {
      const z = parseNumbers(text, "The logits");
      if (!z.ok) return z;
      const s = suppress.trim() === "" ? { ok: true as const, value: [] } : parseNumbers(suppress, "The suppressed indices");
      if (!s.ok) return s;
      return attempt(() => {
        const allowed = z.value.map((_, i) => !s.value.includes(i));
        const token = greedyToken(z.value, allowed);
        return [{ label: "greedy token (index)", value: String(token) }, { label: "its logit", value: num(z.value[token] ?? 0) }, { label: "its probability", value: `${(100 * (allowedProbabilities(z.value, allowed)[token] ?? 0)).toFixed(1)}%` }];
      });
    },
  },
  temperature: {
    intro: "Type logits and a temperature T > 0.",
    inputs: [
      { label: "Logits", defaultValue: "2 1 0" },
      { label: "Temperature", defaultValue: "0.5" },
    ],
    samples: [
      { label: "Sharp", values: ["2 1 0", "0.5"] },
      { label: "Flat", values: ["2 1 0", "3"] },
      { label: "T = 0", values: ["2 1 0", "0"] },
    ],
    run: ([text = "", t = ""]) => {
      const z = parseNumbers(text, "The logits");
      if (!z.ok) return z;
      const temperature = parseDecimal(t);
      if (temperature === null) return { ok: false, message: "The temperature must be a number, such as 0.7." };
      return attempt(() => [
        { label: "z / T", value: row(applyTemperature(z.value, temperature)) },
        { label: "p at T", value: pct(logitsToProbabilities(applyTemperature(z.value, temperature))) },
        { label: "p at T = 1", value: pct(logitsToProbabilities(z.value)) },
      ]);
    },
  },
  "top-k": {
    intro: "Type logits (they become probabilities by softmax) and k.",
    inputs: [
      { label: "Logits", defaultValue: "2 1 1 0" },
      { label: "k", defaultValue: "2" },
    ],
    samples: [
      { label: "k = 2", values: ["2 1 1 0", "2"] },
      { label: "k = 1 (greedy)", values: ["2 1 1 0", "1"] },
      { label: "k = 0", values: ["2 1 1 0", "0"] },
    ],
    run: ([text = "", kText = ""]) => {
      const z = parseNumbers(text, "The logits");
      if (!z.ok) return z;
      const k = parseWhole(kText, 0, 1000);
      if (k === null) return { ok: false, message: "k must be a whole number." };
      return attempt(() => {
        const p = logitsToProbabilities(z.value);
        const r = topKFilter(p, k);
        return [{ label: "p", value: pct(p) }, { label: "kept", value: r.kept.map((x) => (x ? "✓" : "✗")).join(" ") }, { label: "renormalised", value: pct(r.probabilities) }];
      });
    },
  },
  "top-p": {
    intro: "Type logits and p in (0, 1]. The runner sorts, accumulates and keeps the crossing token.",
    inputs: [
      { label: "Logits", defaultValue: "2 1.5 0.5 -1" },
      { label: "p", defaultValue: "0.8" },
    ],
    samples: [
      { label: "p = 0.8", values: ["2 1.5 0.5 -1", "0.8"] },
      { label: "Model, p = 0.9", values: [LOGITS_TEXT, "0.9"] },
      { label: "p = 1.5", values: ["2 1", "1.5"] },
    ],
    run: ([text = "", pText = ""]) => {
      const z = parseNumbers(text, "The logits");
      if (!z.ok) return z;
      const p = parseDecimal(pText);
      if (p === null) return { ok: false, message: "p must be a number such as 0.9." };
      return attempt(() => {
        const probs = logitsToProbabilities(z.value);
        const r = topPFilter(probs, p);
        let running = 0;
        const order = rankTokens(probs).map((i) => {
          running += probs[i] ?? 0;
          return `${i}: ${(100 * (probs[i] ?? 0)).toFixed(1)}% (Σ ${(100 * running).toFixed(1)}%)`;
        });
        return [{ label: "sorted", value: order.join(", ") }, { label: "kept", value: r.kept.map((x) => (x ? "✓" : "✗")).join(" ") }, { label: "mass", value: num(r.mass) }, { label: "renormalised", value: pct(r.probabilities) }];
      });
    },
  },
  sampling: {
    intro: "Type logits and a seed. The runner draws five tokens with seeded u values by inverse CDF.",
    inputs: [
      { label: "Logits", defaultValue: "1 2 0" },
      { label: "Seed", defaultValue: "7" },
    ],
    samples: [
      { label: "Seed 7", values: ["1 2 0", "7"] },
      { label: "Seed 8", values: ["1 2 0", "8"] },
      { label: "Bad seed", values: ["1 2 0", "x"] },
    ],
    run: ([text = "", seedText = ""]) => {
      const z = parseNumbers(text, "The logits");
      if (!z.ok) return z;
      const seed = parseWhole(seedText, 0, 99_999);
      if (seed === null) return { ok: false, message: "The seed must be a whole number from 0 to 99,999." };
      return attempt(() => {
        const p = logitsToProbabilities(z.value);
        const random = seededRandom(seed);
        const draws = Array.from({ length: 5 }, () => {
          const u = random();
          return `u ${u.toFixed(3)} → ${sampleIndex(p, u)}`;
        });
        return [{ label: "p", value: pct(p) }, { label: "draws", value: draws.join("; ") }];
      });
    },
  },
  "repetition-penalty": {
    intro: "Type logits, the indices already in the context, and θ > 0.",
    inputs: [
      { label: "Logits", defaultValue: "2 -2 1" },
      { label: "Seen indices", defaultValue: "0 1" },
      { label: "θ", defaultValue: "2" },
    ],
    samples: [
      { label: "θ = 2", values: ["2 -2 1", "0 1", "2"] },
      { label: "Repeated", values: ["4 1", "0 0 0", "2"] },
      { label: "θ = 0", values: ["1 1", "0", "0"] },
    ],
    run: ([text = "", seenText = "", thetaText = ""]) => {
      const z = parseNumbers(text, "The logits");
      if (!z.ok) return z;
      const seen = seenText.trim() === "" ? { ok: true as const, value: [] } : parseNumbers(seenText, "The seen indices", 32);
      if (!seen.ok) return seen;
      const theta = parseDecimal(thetaText);
      if (theta === null) return { ok: false, message: "θ must be a number such as 1.2." };
      return attempt(() => {
        const penalised = applyRepetitionPenalty(z.value, seen.value, theta);
        return [{ label: "penalised", value: row(penalised) }, { label: "p before", value: pct(logitsToProbabilities(z.value)) }, { label: "p after", value: pct(logitsToProbabilities(penalised)) }];
      });
    },
  },
  "generation-loop": {
    intro: "Type a prompt from the vocabulary, a temperature (0 = greedy), a seed and a token budget. <pad> and <bos> are suppressed; <eos> stops.",
    inputs: [
      { label: "Prompt", defaultValue: "<bos> the cat" },
      { label: "Temperature (0 = greedy)", defaultValue: "1.5" },
      { label: "Seed", defaultValue: "3" },
      { label: "Max new tokens", defaultValue: "8" },
    ],
    samples: [
      { label: "Sampled", values: ["<bos> the cat", "1.5", "3", "8"] },
      { label: "Greedy", values: ["<bos> the cat", "0", "3", "8"] },
      { label: "Stops at <eos>", values: ["<bos> the cat", "2", "3", "8"] },
    ],
    run: ([promptText = "", tText = "", seedText = "", maxText = ""]) => {
      const prompt = parseTokens(promptText, "The prompt");
      if (!prompt.ok) return prompt;
      const t = parseDecimal(tText);
      const seed = parseWhole(seedText, 0, 99_999);
      const max = parseWhole(maxText, 0, 16);
      if (t === null || t < 0) return { ok: false, message: "The temperature must be 0 (greedy) or a positive number." };
      if (seed === null) return { ok: false, message: "The seed must be a whole number." };
      if (max === null) return { ok: false, message: "Max new tokens must be a whole number up to 16." };
      return attempt(() => {
        const r = generate(prompt.value, MODEL, { decoding: decoding(t === 0 ? { kind: "greedy" } : { kind: "sample", temperature: t }), maxNewTokens: max, seed, cache: true, eosToken: EOS });
        return [{ label: "generated", value: words(r.generated).join(" ") }, { label: "stopped by", value: r.stopReason }, { label: "draws (u)", value: r.steps.map((s) => (s.choice.u === null ? "—" : s.choice.u.toFixed(3))).join(" ") }];
      });
    },
  },
  "kv-cache": {
    intro: "Type a prompt. The runner prefills it and shows the cache of each layer.",
    inputs: [{ label: "Prompt", defaultValue: "<bos> the cat" }],
    samples: [
      { label: "Three tokens", values: ["<bos> the cat"] },
      { label: "One token", values: ["<bos>"] },
      { label: "Unknown word", values: ["<bos> bird"] },
    ],
    run: ([text = ""]) => {
      const prompt = parseTokens(text, "The prompt");
      if (!prompt.ok) return prompt;
      return attempt(() => {
        const { cache } = prefill(prompt.value, MODEL);
        return [
          { label: "positions cached", value: String(cacheLength(cache)) },
          ...cache.layers.map((l, i) => ({ label: `layer ${i + 1} K / V`, value: `${shape(l.keys)} / ${shape(l.values)}` })),
          { label: "layer 1, last key", value: row(cache.layers[0]?.keys[cacheLength(cache) - 1] ?? []) },
        ];
      });
    },
  },
  "cached-attention": {
    intro: "Type a prompt and one next word. The runner runs one cached step and compares it with a full recompute.",
    inputs: [
      { label: "Prompt", defaultValue: "<bos> the cat" },
      { label: "Next word", defaultValue: "sat" },
    ],
    samples: [
      { label: "sat", values: ["<bos> the cat", "sat"] },
      { label: "Short prompt", values: ["<bos>", "a"] },
      { label: "Two words", values: ["<bos>", "a dog"] },
    ],
    run: ([promptText = "", nextText = ""]) => {
      const prompt = parseTokens(promptText, "The prompt");
      if (!prompt.ok) return prompt;
      const next = parseTokens(nextText, "The next word");
      if (!next.ok) return next;
      if (next.value.length !== 1) return { ok: false, message: "Type exactly one next word." };
      return attempt(() => {
        const step = decodeStep(next.value[0] ?? 0, prefill(prompt.value, MODEL).cache, MODEL);
        const sequence = [...prompt.value, ...next.value];
        const full = decoderOnlyForward(sequence, MODEL).logits[sequence.length - 1] ?? [];
        return [
          { label: "new query's weights (layer 1, head 1)", value: row(step.layers[0]?.heads[0]?.weights[0] ?? []) },
          { label: "cached logits", value: row(step.logits) },
          { label: "max |cached − full|", value: Math.max(...step.logits.map((v, i) => Math.abs(v - (full[i] ?? 0)))).toExponential(1) },
          { label: "greedy next token", value: VOCAB[greedyToken(step.logits, ALLOWED)] ?? "?" },
        ];
      });
    },
  },
  cost: {
    intro: "Type a cache's shape. The runner computes its size and the cost of one cached decoding step for the lesson model.",
    inputs: [
      { label: "layers kvHeads headDim", defaultValue: "32 32 128" },
      { label: "tokens batch", defaultValue: "4096 1" },
      { label: "bytes per value", defaultValue: "2" },
    ],
    samples: [
      { label: "LLaMA 2 7B", values: ["32 32 128", "4096 1", "2"] },
      { label: "LLaMA 2 70B (GQA)", values: ["80 8 128", "4096 1", "2"] },
      { label: "Zero layers", values: ["0 8 128", "4096 1", "2"] },
    ],
    run: ([a = "", b = "", c = ""]) => {
      const shapeIn = parseNumbers(a, "The shape", 3);
      if (!shapeIn.ok) return shapeIn;
      const tb = parseNumbers(b, "Tokens and batch", 2);
      if (!tb.ok) return tb;
      const bytesPerValue = parseDecimal(c);
      if (bytesPerValue === null) return { ok: false, message: "Bytes per value must be a number." };
      const [layers = 0, kvHeads = 0, headDim = 0] = shapeIn.value;
      const [tokens = 0, batch = 1] = tb.value;
      return attempt(() => {
        const total = kvCacheBytes({ layers, kvHeads, headDim, tokens, batch, bytesPerValue });
        return [
          { label: "bytes", value: total.toLocaleString("en-US") },
          { label: "GiB", value: (total / 1024 ** 3).toFixed(3) },
          { label: "per token", value: `${(total / Math.max(1, tokens * batch) / 1024).toFixed(1)} KiB` },
        ];
      });
    },
  },
  latency: {
    intro: "Type the arrival time (ms after the request) of each output token.",
    inputs: [{ label: "Arrival times (ms)", defaultValue: "200 250 300 350" }],
    samples: [
      { label: "Steady", values: ["200 250 300 350"] },
      { label: "One token", values: ["120"] },
      { label: "Backwards", values: ["100 90"] },
    ],
    run: ([text = ""]) => {
      const times = parseNumbers(text, "The arrival times", 32);
      if (!times.ok) return times;
      return attempt(() => {
        const m = latencyMetrics(times.value);
        return [
          { label: "TTFT", value: `${num(m.ttftMs)} ms` },
          { label: "TPOT", value: m.tpotMs === null ? "— (one token)" : `${num(m.tpotMs)} ms` },
          { label: "total", value: `${num(m.totalMs)} ms` },
          { label: "throughput", value: `${num(m.tokensPerSecond)} tok/s` },
        ];
      });
    },
  },
};

// ── Exercises ───────────────────────────────────────────────────────────────

const v = (a: readonly unknown[], i: number) => a[i] as number[];
const n = (a: readonly unknown[], i: number) => a[i] as number;
const m = (a: readonly unknown[], i: number) => a[i] as Rows;
const KEYS = [
  [1, 0],
  [0, 1],
  [1, 1],
];
const VALUES = [
  [1, 2],
  [3, 4],
  [5, 6],
];
const reference = (q: readonly number[], keys: Rows, values: Rows) => scaledDotProductAttention([q], keys, values).output[0] ?? [];
const shapeOf = (a: readonly unknown[]) => a[0] as CacheShape;
const appendCase = (fn: typeof appendV1) => {
  const old = { keys: [[1, 1]], values: [[2, 2]] };
  const next = fn(old, [3, 3], [4, 4]);
  return [old.keys.length, next.keys.length, next.values[1] ?? null];
};

export const LI_EXERCISES: Readonly<Record<LiCourseLessonId, CandidateExercise>> = {
  softmax: {
    prompt: "Three versions of softmax(z). Only one subtracts the maximum AND divides by the sum.",
    cases: [
      { call: "softmax([0, ln 3])", args: [[0, Math.log(3)]], expected: { kind: "value", value: [0.25, 0.75] }, why: "1 : 3." },
      { call: "softmax([1000, 1001])", args: [[1000, 1001]], expected: { kind: "value", value: logitsToProbabilities([0, 1]) }, why: "No overflow." },
      { call: "softmax([5, 5])", args: [[5, 5]], expected: { kind: "value", value: [0.5, 0.5] }, why: "Equal halves." },
    ],
    candidates: [
      { id: "v1", snippet: "softmax-v1", run: (a) => softmaxV1(v(a, 0)), bug: "Exponentiates the raw logits: exp(1000) overflows to ∞ and ∞/∞ is NaN." },
      { id: "v2", snippet: "softmax-v2", run: (a) => softmaxV2(v(a, 0)), bug: null },
      { id: "v3", snippet: "softmax-v3", run: (a) => softmaxV3(v(a, 0)), bug: "Never divides by the sum: the largest entry is always 1 and the values do not sum to 1." },
    ],
  },
  greedy: {
    prompt: "Three versions of greedy(logits): the INDEX of the largest logit, the first one on a tie.",
    cases: [
      { call: "greedy([0.1, 3, -2])", args: [[0.1, 3, -2]], expected: { kind: "value", value: 1 }, why: "Index 1." },
      { call: "greedy([3, 1, 3])", args: [[3, 1, 3]], expected: { kind: "value", value: 0 }, why: "First on a tie." },
      { call: "greedy([-5])", args: [[-5]], expected: { kind: "value", value: 0 }, why: "One token." },
    ],
    candidates: [
      { id: "v1", snippet: "greedy-v1", run: (a) => greedyV1(v(a, 0)), bug: "Returns the largest logit's VALUE, not its index." },
      { id: "v2", snippet: "greedy-v2", run: (a) => greedyV2(v(a, 0)), bug: "Uses ≥, so a tie goes to the LAST index: results depend on vocabulary order in a surprising way." },
      { id: "v3", snippet: "greedy-v3", run: (a) => greedyV3(v(a, 0)), bug: null },
    ],
  },
  temperature: {
    prompt: "Three versions of probabilities(z, T) = softmax(z / T).",
    cases: [
      { call: "probabilities([2, 0], 2)", args: [[2, 0], 2], expected: { kind: "value", value: logitsToProbabilities([1, 0]) }, why: "z / 2 = [1, 0]." },
      { call: "probabilities([1, 0], 1)", args: [[1, 0], 1], expected: { kind: "value", value: logitsToProbabilities([1, 0]) }, why: "T = 1 is plain softmax." },
      { call: "probabilities([0, 0], 0.5)", args: [[0, 0], 0.5], expected: { kind: "value", value: [0.5, 0.5] }, why: "Equal logits stay equal." },
    ],
    candidates: [
      { id: "v1", snippet: "temperature-v1", run: (a) => temperatureV1(v(a, 0), n(a, 1)), bug: null },
      { id: "v2", snippet: "temperature-v2", run: (a) => temperatureV2(v(a, 0), n(a, 1)), bug: "Multiplies by T: a high temperature SHARPENS the distribution, the opposite of what T means." },
      { id: "v3", snippet: "temperature-v3", run: (a) => temperatureV3(v(a, 0), n(a, 1)), bug: "Divides the probabilities by T after softmax: the result no longer sums to 1." },
    ],
  },
  "top-k": {
    prompt: "Three versions of topK(p, k): keep the k MOST PROBABLE tokens and renormalise.",
    cases: [
      { call: "topK([0.5, 0.2, 0.2, 0.1], 2)", args: [[0.5, 0.2, 0.2, 0.1], 2], expected: { kind: "value", value: [5 / 7, 2 / 7, 0, 0] }, why: "Kept mass 0.7." },
      { call: "topK([0.1, 0.2, 0.7], 1)", args: [[0.1, 0.2, 0.7], 1], expected: { kind: "value", value: [0, 0, 1] }, why: "The most probable is last." },
    ],
    candidates: [
      { id: "v1", snippet: "top-k-v1", run: (a) => topKV1(v(a, 0), n(a, 1)), bug: "Forgets to renormalise: the kept probabilities sum to less than 1." },
      { id: "v2", snippet: "top-k-v2", run: (a) => topKV2(v(a, 0), n(a, 1)), bug: null },
      { id: "v3", snippet: "top-k-v3", run: (a) => topKV3(v(a, 0), n(a, 1)), bug: "Keeps the first k tokens of the vocabulary instead of the k most probable." },
    ],
  },
  "top-p": {
    prompt: "Three versions of topP(p, threshold): which tokens survive? Sort by probability and keep the token that crosses the threshold.",
    cases: [
      { call: "topP([0.5, 0.3, 0.15, 0.05], 0.6)", args: [[0.5, 0.3, 0.15, 0.05], 0.6], expected: { kind: "value", value: [true, true, false, false] }, why: "0.3 crosses 0.6 and is kept." },
      { call: "topP([0.1, 0.6, 0.3], 0.7)", args: [[0.1, 0.6, 0.3], 0.7], expected: { kind: "value", value: [false, true, true] }, why: "Sorted: 0.6, then 0.3." },
      { call: "topP([0.9, 0.1], 0.01)", args: [[0.9, 0.1], 0.01], expected: { kind: "value", value: [true, false] }, why: "At least one token." },
      { call: "topP([0.6, 0.4], 1e-12)", args: [[0.6, 0.4], 1e-12], expected: { kind: "value", value: [true, false] }, why: "Even a tiny p keeps the top token." },
    ],
    candidates: [
      { id: "v1", snippet: "top-p-v1", run: (a) => topPV1(v(a, 0), n(a, 1)), bug: "Stops BEFORE the crossing token: the kept mass can stay below p, and a tiny p keeps nothing." },
      { id: "v2", snippet: "top-p-v2", run: (a) => topPV2(v(a, 0), n(a, 1)), bug: "Walks tokens in vocabulary order instead of sorting them by probability." },
      { id: "v3", snippet: "top-p-v3", run: (a) => topPV3(v(a, 0), n(a, 1)), bug: null },
    ],
  },
  sampling: {
    prompt: "Three versions of sample(p, u): return the first token whose RUNNING TOTAL exceeds u.",
    cases: [
      { call: "sample([0.5, 0, 0.5], 0.49)", args: [[0.5, 0, 0.5], 0.49], expected: { kind: "value", value: 0 }, why: "0.49 < 0.5." },
      { call: "sample([0.5, 0, 0.5], 0.5)", args: [[0.5, 0, 0.5], 0.5], expected: { kind: "value", value: 2 }, why: "0.5 is not below 0.5; token 1 has no mass." },
      { call: "sample([0.2, 0.3, 0.5], 0.4)", args: [[0.2, 0.3, 0.5], 0.4], expected: { kind: "value", value: 1 }, why: "Totals 0.2, 0.5: 0.4 < 0.5 at token 1." },
    ],
    candidates: [
      { id: "v1", snippet: "sample-v1", run: (a) => sampleV1(v(a, 0), n(a, 1)), bug: null },
      { id: "v2", snippet: "sample-v2", run: (a) => sampleV2(v(a, 0), n(a, 1)), bug: "Uses ≤: at a boundary it returns the earlier token, so each token's interval is shifted (and u = 0 could pick a zero-probability first token)." },
      { id: "v3", snippet: "sample-v3", run: (a) => sampleV3(v(a, 0), n(a, 1)), bug: "Compares u with each probability instead of the running total: later tokens are drawn too rarely." },
    ],
  },
  "repetition-penalty": {
    prompt: "Three versions of penalty(z, history, θ): positive logits of seen tokens ÷ θ, negative × θ, once per token.",
    cases: [
      { call: "penalty([2, -2, 1], [0, 1], 2)", args: [[2, -2, 1], [0, 1], 2], expected: { kind: "value", value: [1, -4, 1] }, why: "Both seen tokens move down." },
      { call: "penalty([4], [0, 0], 2)", args: [[4], [0, 0], 2], expected: { kind: "value", value: [2] }, why: "Once, not twice." },
    ],
    candidates: [
      { id: "v1", snippet: "penalty-v1", run: (a) => penaltyV1(v(a, 0), v(a, 1), n(a, 2)), bug: "Divides every seen logit: a negative logit moves UP, making the repeated token more likely." },
      { id: "v2", snippet: "penalty-v2", run: (a) => penaltyV2(v(a, 0), v(a, 1), n(a, 2)), bug: null },
      { id: "v3", snippet: "penalty-v3", run: (a) => penaltyV3(v(a, 0), v(a, 1), n(a, 2)), bug: "Applies the penalty once per OCCURRENCE: a token seen twice is penalised θ² times." },
    ],
  },
  "generation-loop": {
    prompt: "Three versions of a greedy loop: choose, append, feed back; stop at EOS or after maxNewTokens.",
    cases: [
      { call: "loop([<bos>], 5, <eos>)", args: [BOS_ONLY, 5, EOS], expected: { kind: "value", value: greedyRun(BOS_ONLY, 5, { eosToken: EOS }).generated }, why: "The library's generate (greedy)." },
      { call: "loop(<bos> the cat, 3, <eos>)", args: [PROMPT, 3, EOS], expected: { kind: "value", value: greedyRun(PROMPT, 3, { eosToken: EOS }).generated }, why: "Exactly 3 tokens." },
      { call: "loop(<bos> the cat, 9, first greedy token)", args: [PROMPT, 9, FIRST_GREEDY], expected: { kind: "value", value: [FIRST_GREEDY] }, why: "Stops at EOS, keeping it." },
    ],
    candidates: [
      { id: "v1", snippet: "loop-v1", run: (a) => loopV1(v(a, 0), n(a, 1), n(a, 2)), bug: "Never appends the chosen token to the input: every step sees the original prompt and repeats the same choice." },
      { id: "v2", snippet: "loop-v2", run: (a) => loopV2(v(a, 0), n(a, 1), n(a, 2)), bug: "Uses ≤ in the loop condition: it generates maxNewTokens + 1 tokens." },
      { id: "v3", snippet: "loop-v3", run: (a) => loopV3(v(a, 0), n(a, 1), n(a, 2)), bug: null },
    ],
  },
  "kv-cache": {
    prompt: "Three versions of append(cache, key, value): return a NEW layer cache with one more row, leaving the old one unchanged.",
    cases: [
      { call: "append({[1,1]}, [3,3], [4,4]) → [old length, new length, new value row]", args: [], expected: { kind: "value", value: [1, 2, [4, 4]] }, why: "Old: 1 row; new: 2 rows; the value row is [4, 4]." },
    ],
    candidates: [
      { id: "v1", snippet: "append-v1", run: () => appendCase(appendV1), bug: null },
      { id: "v2", snippet: "append-v2", run: () => appendCase(appendV2), bug: "Pushes into the old arrays: the previous cache changes too, so earlier steps can no longer be inspected (and shared caches break)." },
      { id: "v3", snippet: "append-v3", run: () => appendCase(appendV3), bug: "Replaces the cache instead of appending: the new token can only attend to itself." },
    ],
  },
  "cached-attention": {
    prompt: "Three versions of one cached attention head: the new query against EVERY cached key, scaled by 1/√d_k.",
    cases: [
      { call: "head([1, 0], 3 cached keys, values)", args: [[1, 0], KEYS, VALUES], expected: { kind: "value", value: reference([1, 0], KEYS, VALUES) }, why: "softmax(q·Kᵀ/√2)·V over all three rows." },
      { call: "head([0, 2], …)", args: [[0, 2], KEYS, VALUES], expected: { kind: "value", value: reference([0, 2], KEYS, VALUES) }, why: "Another query." },
    ],
    candidates: [
      { id: "v1", snippet: "cached-head-v1", run: (a) => cachedHeadV1(v(a, 0), m(a, 1), m(a, 2)), bug: "Attends only to the newest key: the cache is stored but the context is thrown away." },
      { id: "v2", snippet: "cached-head-v2", run: (a) => cachedHeadV2(v(a, 0), m(a, 1), m(a, 2)), bug: null },
      { id: "v3", snippet: "cached-head-v3", run: (a) => cachedHeadV3(v(a, 0), m(a, 1), m(a, 2)), bug: "Uses scale 1 instead of 1/√d_k: cached and uncached results no longer agree." },
    ],
  },
  cost: {
    prompt: "Three versions of cacheBytes(shape): 2 (K and V) × layers × KV heads × head size × tokens × bytes.",
    cases: [
      { call: "LLaMA 2 7B, 4,096 tokens, fp16", args: [{ layers: 32, queryHeads: 32, kvHeads: 32, headDim: 128, tokens: 4096, bytesPerValue: 2 }], expected: { kind: "value", value: 2 * 1024 ** 3 }, why: "2 GiB." },
      { call: "LLaMA 2 70B (64 query, 8 KV heads)", args: [{ layers: 80, queryHeads: 64, kvHeads: 8, headDim: 128, tokens: 4096, bytesPerValue: 2 }], expected: { kind: "value", value: kvCacheBytes({ layers: 80, kvHeads: 8, headDim: 128, tokens: 4096 }) }, why: "Only KV heads are cached." },
    ],
    candidates: [
      { id: "v1", snippet: "cache-bytes-v1", run: (a) => cacheBytesV1(shapeOf(a)), bug: "Forgets the factor 2: counts keys but not values." },
      { id: "v2", snippet: "cache-bytes-v2", run: (a) => cacheBytesV2(shapeOf(a)), bug: "Uses the number of QUERY heads: with grouped-query attention only the KV heads are cached." },
      { id: "v3", snippet: "cache-bytes-v3", run: (a) => cacheBytesV3(shapeOf(a)), bug: null },
    ],
  },
  latency: {
    prompt: "Three versions of timePerOutputToken(times): the average gap between output tokens after the first.",
    cases: [
      { call: "tpot([200, 250, 300, 350])", args: [[200, 250, 300, 350]], expected: { kind: "value", value: 50 }, why: "Three gaps of 50 ms." },
      { call: "tpot([1000, 1010])", args: [[1000, 1010]], expected: { kind: "value", value: 10 }, why: "One gap; the 1,000 ms TTFT is not part of it." },
    ],
    candidates: [
      { id: "v1", snippet: "tpot-v1", run: (a) => tpotV1(v(a, 0)), bug: null },
      { id: "v2", snippet: "tpot-v2", run: (a) => tpotV2(v(a, 0)), bug: "Divides by N instead of N − 1: N tokens have N − 1 gaps." },
      { id: "v3", snippet: "tpot-v3", run: (a) => tpotV3(v(a, 0)), bug: "Divides the total time by N: it mixes the prefill (TTFT) into the per-token time." },
    ],
  },
};
