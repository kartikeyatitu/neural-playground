/**
 * Everything that runs in the Multi-Head Attention Implement lessons, per lesson: reference tests of
 * the lib/attention functions, a runner for learner input, and the "find the correct
 * implementation" exercise. Expected values are worked out by hand in each test's `why`. The maths
 * lives in lib/attention; this file only calls it and formats the results.
 */
import { MULTI_HEAD_WEIGHTS, MULTI_HEAD_X } from "../../content/multi-head-attention/example-data";
import { AttentionError } from "../attention/errors";
import { createCausalMask, createPaddingMask, combineMasks, findFullyMaskedRows } from "../attention/masks";
import { concatenateHeads, headWeights, multiHeadAttention, resolveMultiHeadConfig, splitHeads, validateMultiHeadConfig, type MultiHeadWeights } from "../attention/multi-head";
import { multiHeadAttentionCost, multiHeadMemoryEstimate, multiHeadParameterCount } from "../attention/multi-head-cost";
import { createQueryKeyValue, linearProjection } from "../attention/projection";
import { maskedSoftmaxRows, scaledDotProductAttention } from "../attention/scaled-dot-product";
import { addPositions, applyRotaryPositions } from "../attention/self-attention";
import { softmax } from "../attention/softmax";
import type { CandidateExercise, CourseTest, RunnerOutput, RunnerSpec } from "../course/course-tests";
import { matrix, num, parseFlags, parseMatrix, parseRow, parseWhole, row, shape } from "../attention-course/runtime";
import {
  attendHeadsV1,
  attendHeadsV2,
  attendHeadsV3,
  concatV1,
  concatV2,
  concatV3,
  headMaskV1,
  headMaskV2,
  headMaskV3,
  headProjectionV1,
  headProjectionV2,
  headProjectionV3,
  multiHeadV1,
  multiHeadV2,
  multiHeadV3,
  outputProjectionV1,
  outputProjectionV2,
  outputProjectionV3,
  packedV1,
  packedV2,
  packedV3,
  parametersV1,
  parametersV2,
  parametersV3,
  resolveV1,
  resolveV2,
  resolveV3,
  ropeHeadsV1,
  ropeHeadsV2,
  ropeHeadsV3,
  safeRowV1,
  safeRowV2,
  safeRowV3,
  splitV1,
  splitV2,
  splitV3,
} from "./candidates";

/** Lessons with code, tests and an exercise, in course order. */
export const MULTI_HEAD_COURSE_LESSON_IDS = [
  "configuration",
  "split-heads",
  "head-projections",
  "packed-projections",
  "attention-per-head",
  "masks",
  "positions",
  "concatenation",
  "output-projection",
  "complete-layer",
  "cost",
  "edge-cases",
] as const;
export type MultiHeadCourseLessonId = (typeof MULTI_HEAD_COURSE_LESSON_IDS)[number];

// ── The worked example (the Learn lesson's): X [3 × 8], two heads of 4 ───────

type Rows = readonly (readonly number[])[];
const X: Rows = MULTI_HEAD_X;
const W: MultiHeadWeights = MULTI_HEAD_WEIGHTS;
const CONFIG = { dModel: 8, heads: 2 } as const;
/** Write each row of X as [a | b] (first and last four numbers). Wq = I, so Q = X. */
const A_HALF: Rows = [
  [1, 0, 1, 0],
  [0, 1, 0, 1],
  [1, 1, 0, 0],
];
const B_HALF: Rows = [
  [0, 1, 0, 1],
  [1, 0, 0, 1],
  [0, 0, 1, 1],
];
/** K₁ = a with neighbouring pairs swapped: [a₁, a₀, a₃, a₂]. */
const K1: Rows = [
  [0, 1, 0, 1],
  [1, 0, 1, 0],
  [1, 1, 0, 0],
];
/** S₁ = a · K₁ᵀ and S₂ = b · bᵀ, worked out by hand (e.g. S₁[0][1] = [1,0,1,0]·[1,0,1,0] = 2). */
const S1: Rows = [
  [0, 2, 1],
  [2, 0, 1],
  [1, 1, 2],
];
const S2: Rows = [
  [2, 1, 1],
  [1, 2, 1],
  [1, 1, 2],
];
const e = Math.exp;
const soft3 = (a: number, b: number, c: number) => {
  const total = e(a) + e(b) + e(c);
  return [e(a) / total, e(b) / total, e(c) / total];
};
/** Causal t₀ sees only itself: head₁ = V₁[0] = b₀ = [0,1,0,1], head₂ = V₂[0] = a₀ = [1,0,1,0]; W_O gives [h₁+h₂ | h₁−h₂]. */
const CAUSAL_T0 = [1, 1, 1, 1, -1, 1, -1, 1];
const I2 = [
  [1, 0],
  [0, 1],
];
const SMALL_X: Rows = [
  [1, 0, 2, 1],
  [0, 1, 1, 0],
  [2, 1, 0, 1],
];
const SMALL_W: Rows = [
  [1, 0, 0, 1],
  [0, 1, -1, 0],
  [1, 1, 0, 0],
  [0, -1, 1, 1],
];
/** SMALL_X · SMALL_W by hand: row 0 = 1·[1,0,0,1] + 2·[1,1,0,0] + 1·[0,−1,1,1] = [3, 1, 1, 2]. */
const SMALL_PRODUCT: Rows = [
  [3, 1, 1, 2],
  [1, 2, -1, 0],
  [2, 0, 0, 3],
];
const maxDifference = (a: readonly Rows[], b: readonly Rows[]) => Math.max(...a.flatMap((m, h) => m.flatMap((r, i) => r.map((v, j) => Math.abs(v - (b[h]?.[i]?.[j] ?? Number.NaN))))));

// ── Reference tests ──────────────────────────────────────────────────────────

export const MULTI_HEAD_COURSE_TESTS: Readonly<Record<MultiHeadCourseLessonId, readonly CourseTest[]>> = {
  configuration: [
    { call: "resolveMultiHeadConfig({ dModel: 8, heads: 2 })", expected: { kind: "value", value: { dModel: 8, heads: 2, dK: 4, dV: 4 } }, why: "d_k = d_v = d_model / h = 8 / 2 = 4.", run: () => resolveMultiHeadConfig(CONFIG) },
    { call: "resolveMultiHeadConfig({ dModel: 512, heads: 8 })", expected: { kind: "value", value: { dModel: 512, heads: 8, dK: 64, dV: 64 } }, why: "The original Transformer: 512 / 8 = 64 per head.", run: () => resolveMultiHeadConfig({ dModel: 512, heads: 8 }) },
    { call: "resolveMultiHeadConfig({ dModel: 10, heads: 3, dK: 4, dV: 6 })", expected: { kind: "value", value: { dModel: 10, heads: 3, dK: 4, dV: 6 } }, why: "Explicit widths need not divide d_model, and d_k may differ from d_v.", run: () => resolveMultiHeadConfig({ dModel: 10, heads: 3, dK: 4, dV: 6 }) },
    { call: "resolveMultiHeadConfig({ dModel: 4096, heads: 32 }).dK", expected: { kind: "value", value: 128 }, why: "Resolving has no size limit, so full-size models can be described.", run: () => resolveMultiHeadConfig({ dModel: 4096, heads: 32 }).dK },
    { call: "resolveMultiHeadConfig({ dModel: 8, heads: 3 })", expected: { kind: "throws", problem: "invalid-heads" }, why: "8 / 3 is not whole, so the default width does not exist.", run: () => resolveMultiHeadConfig({ dModel: 8, heads: 3 }) },
    { call: "resolveMultiHeadConfig({ dModel: 8, heads: 0 })", expected: { kind: "throws", problem: "invalid-heads" }, why: "At least one head.", run: () => resolveMultiHeadConfig({ dModel: 8, heads: 0 }) },
    { call: "resolveMultiHeadConfig({ dModel: 8, heads: 2.5 })", expected: { kind: "throws", problem: "invalid-heads" }, why: "A head count is a whole number.", run: () => resolveMultiHeadConfig({ dModel: 8, heads: 2.5 }) },
    { call: "resolveMultiHeadConfig({ dModel: 0, heads: 1 })", expected: { kind: "throws", problem: "invalid-dimension" }, why: "A model width of 0 has nothing to split.", run: () => resolveMultiHeadConfig({ dModel: 0, heads: 1 }) },
    { call: "validateMultiHeadConfig({ dModel: 65, heads: 65 })", expected: { kind: "throws", problem: "invalid-heads" }, why: "Valid maths, but above this library's limit of 64 heads.", run: () => validateMultiHeadConfig({ dModel: 65, heads: 65 }) },
    { call: "validateMultiHeadConfig({ dModel: 8, heads: 2, dK: 1024 })", expected: { kind: "throws", problem: "invalid-dimension" }, why: "The packed width h·d_k = 2048 exceeds the 1,024-column limit.", run: () => validateMultiHeadConfig({ dModel: 8, heads: 2, dK: 1024 }) },
  ],
  "split-heads": [
    { call: "splitHeads(K, 2)  (the worked example's keys)", expected: { kind: "value", value: [K1, B_HALF] }, why: "Head 1 takes columns 0–3 (a with pairs swapped), head 2 columns 4–7 (b).", run: () => splitHeads(createQueryKeyValue(X, W).key, 2) },
    { call: "splitHeads([[1,2,3,4,5,6]], 3)", expected: { kind: "value", value: [[[1, 2]], [[3, 4]], [[5, 6]]] }, why: "Width 6 / 3 heads = 2 columns each, in order.", run: () => splitHeads([[1, 2, 3, 4, 5, 6]], 3) },
    { call: "splitHeads([[1,2],[3,4]], 1)", expected: { kind: "value", value: [[[1, 2], [3, 4]]] }, why: "One head takes everything.", run: () => splitHeads([[1, 2], [3, 4]], 1) },
    { call: "splitHeads([[1,2,3,4]], 4)", expected: { kind: "value", value: [[[1]], [[2]], [[3]], [[4]]] }, why: "As many heads as columns: d = 1 each.", run: () => splitHeads([[1, 2, 3, 4]], 4) },
    { call: "concatenateHeads(splitHeads(X, 2))", expected: { kind: "value", value: X }, why: "Splitting and concatenating are inverses: no number is changed.", run: () => concatenateHeads(splitHeads(X, 2)) },
    { call: "splitHeads([[1,2,3]], 2)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "3 columns cannot be cut into 2 equal blocks.", run: () => splitHeads([[1, 2, 3]], 2) },
    { call: "splitHeads([[1,2]], 0)", expected: { kind: "throws", problem: "invalid-heads" }, why: "At least one head.", run: () => splitHeads([[1, 2]], 0) },
    { call: "splitHeads([[1,2],[3]], 2)", expected: { kind: "throws", problem: "ragged-matrix" }, why: "Rows of different lengths have no column blocks.", run: () => splitHeads([[1, 2], [3]], 2) },
    { call: "splitHeads([], 2)", expected: { kind: "throws", problem: "empty-matrix" }, why: "Nothing to split.", run: () => splitHeads([], 2) },
  ],
  "head-projections": [
    { call: "headWeights(W, config, 0).wk", expected: { kind: "value", value: W.wk.map((r) => r.slice(0, 4)) }, why: "Head 1's own Wk₁ is columns 0–3 of the packed Wk: [8 × 4].", run: () => headWeights(W, CONFIG, 0).wk },
    { call: "linearProjection(X, headWeights(W, config, 0).wk)", expected: { kind: "value", value: K1 }, why: "X·Wk₁ = a with neighbouring pairs swapped.", run: () => linearProjection(X, headWeights(W, CONFIG, 0).wk) },
    { call: "linearProjection(X, headWeights(W, config, 1).wq)", expected: { kind: "value", value: B_HALF }, why: "Head 2's queries read b, the last four numbers of each row.", run: () => linearProjection(X, headWeights(W, CONFIG, 1).wq) },
    { call: "linearProjection(X, headWeights(W, config, 0).wv)", expected: { kind: "value", value: B_HALF }, why: "Head 1's values are b (Wv swaps the halves).", run: () => linearProjection(X, headWeights(W, CONFIG, 0).wv) },
    { call: "linearProjection(X, headWeights(W, config, 1).wv)", expected: { kind: "value", value: A_HALF }, why: "…and head 2's values are a.", run: () => linearProjection(X, headWeights(W, CONFIG, 1).wv) },
    { call: "headWeights({ …W, bk: [1,…,8] }, config, 1).bk", expected: { kind: "value", value: [5, 6, 7, 8] }, why: "A packed bias is cut like the columns: head 2 takes entries 4–7.", run: () => headWeights({ ...W, bk: [1, 2, 3, 4, 5, 6, 7, 8] }, CONFIG, 1).bk },
    { call: "headWeights(W, config, 2)", expected: { kind: "throws", problem: "invalid-heads" }, why: "Two heads are numbered 0 and 1.", run: () => headWeights(W, CONFIG, 2) },
    { call: "headWeights({ …W, wq: Wq without its last column }, config, 0)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Wq must be [d_model × h·d_k] = [8 × 8].", run: () => headWeights({ ...W, wq: W.wq.map((r) => r.slice(0, 7)) }, CONFIG, 0) },
    { call: "linearProjection(X, [[1],[1]])", expected: { kind: "throws", problem: "shape-mismatch" }, why: "A weight matrix needs one row per input column (8).", run: () => linearProjection(X, [[1], [1]]) },
  ],
  "packed-projections": [
    { call: "linearProjection(SMALL_X, SMALL_W)", expected: { kind: "value", value: SMALL_PRODUCT }, why: "Row 0 = 1·[1,0,0,1] + 2·[1,1,0,0] + 1·[0,−1,1,1] = [3, 1, 1, 2].", run: () => linearProjection(SMALL_X, SMALL_W) },
    { call: "splitHeads(SMALL_X·SMALL_W, 2)", expected: { kind: "value", value: [SMALL_PRODUCT.map((r) => r.slice(0, 2)), SMALL_PRODUCT.map((r) => r.slice(2))] }, why: "Head 1 gets columns 0–1 of the product, head 2 columns 2–3.", run: () => splitHeads(linearProjection(SMALL_X, SMALL_W), 2) },
    {
      call: "packed-then-split vs separate products (worked example, Q, K and V)",
      expected: { kind: "value", value: 0 },
      why: "Column c of X·W depends only on column c of W, so both routes give identical numbers.",
      run: () => {
        const packed = createQueryKeyValue(X, W);
        const separate = [0, 1].map((h) => createQueryKeyValue(X, headWeights(W, CONFIG, h)));
        return Math.max(
          maxDifference(splitHeads(packed.query, 2), separate.map((s) => s.query)),
          maxDifference(splitHeads(packed.key, 2), separate.map((s) => s.key)),
          maxDifference(splitHeads(packed.value, 2), separate.map((s) => s.value)),
        );
      },
    },
    { call: "createQueryKeyValue(X, W).query", expected: { kind: "value", value: X }, why: "Wq is the identity, so Q = X: every head's queries in one [3 × 8] matrix.", run: () => createQueryKeyValue(X, W).query },
    { call: "createQueryKeyValue(X, { …W, bq: [1,0,0,0,0,0,0,0] }).query[0]", expected: { kind: "value", value: [2, 0, 1, 0, 0, 1, 0, 1] }, why: "A packed bias is added to every row once: only column 0 (head 1) changes.", run: () => createQueryKeyValue(X, { ...W, bq: [1, 0, 0, 0, 0, 0, 0, 0] }).query[0] },
    { call: "shape of the packed K and V", expected: { kind: "value", value: [3, 8, 3, 8] }, why: "[n × h·d_k] and [n × h·d_v] = [3 × 8] each.", run: () => { const p = createQueryKeyValue(X, W); return [p.key.length, p.key[0]?.length, p.value.length, p.value[0]?.length]; } },
    { call: "createQueryKeyValue([[1,2]], { wq: [[1],[1]], wk: [[1,1],[1,1]], wv: [[1],[1]] })", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Packed Q (width 1) and K (width 2) could never be compared.", run: () => createQueryKeyValue([[1, 2]], { wq: [[1], [1]], wk: [[1, 1], [1, 1]], wv: [[1], [1]] }) },
    { call: "createQueryKeyValue([[NaN, 0]], …)", expected: { kind: "throws", problem: "non-finite" }, why: "Inputs are checked before any multiplication.", run: () => createQueryKeyValue([[Number.NaN, 0]], { wq: I2, wk: I2, wv: I2 }) },
  ],
  "attention-per-head": [
    { call: "multiHeadAttention(X, W, config).heads[0].scores", expected: { kind: "value", value: S1 }, why: "S₁ = Q₁·K₁ᵀ; e.g. S₁[0][1] = [1,0,1,0]·[1,0,1,0] = 2.", run: () => multiHeadAttention(X, W, CONFIG).heads[0]?.scores },
    { call: "multiHeadAttention(X, W, config).heads[1].scores", expected: { kind: "value", value: S2 }, why: "S₂ = b·bᵀ: each token's b scores 2 against itself.", run: () => multiHeadAttention(X, W, CONFIG).heads[1]?.scores },
    { call: "scale of each head", expected: { kind: "value", value: [0.5, 0.5] }, why: "1/√d_k = 1/√4 per head, not 1/√8 for the packed width.", run: () => multiHeadAttention(X, W, CONFIG).heads.map((h) => h.scale) },
    { call: "heads[0].weights[0]", expected: { kind: "value", value: soft3(0, 1, 0.5) }, why: "softmax(0.5 × [0, 2, 1]) = softmax([0, 1, 0.5]).", run: () => multiHeadAttention(X, W, CONFIG).heads[0]?.weights[0] },
    { call: "heads[1].weights[0]", expected: { kind: "value", value: soft3(1, 0.5, 0.5) }, why: "The same query t₀ in head 2: softmax([1, 0.5, 0.5]), a different distribution.", run: () => multiHeadAttention(X, W, CONFIG).heads[1]?.weights[0] },
    { call: "every row of every head sums to 1", expected: { kind: "value", value: true }, why: "One softmax per query in each head.", run: () => multiHeadAttention(X, W, CONFIG).heads.every((h) => h.weights.every((r) => Math.abs(r.reduce((a, b) => a + b, 0) - 1) < 1e-12)) },
    { call: "scaledDotProductAttention(Q₁, K₁, V₁) equals heads[0]", expected: { kind: "value", value: true }, why: "A head is ordinary single-head attention on its own slices.", run: () => { const r = multiHeadAttention(X, W, CONFIG); const h = r.heads[0]; return h ? JSON.stringify(scaledDotProductAttention(h.query, h.key, h.value).output) === JSON.stringify(h.output) : false; } },
    { call: "scaledDotProductAttention([[1,2]], [[1,2,3]], [[1]])", expected: { kind: "throws", problem: "shape-mismatch" }, why: "A head's queries and keys must share d_k.", run: () => scaledDotProductAttention([[1, 2]], [[1, 2, 3]], [[1]]) },
    { call: "multiHeadAttention(X, W, { dModel: 8, heads: 3 })", expected: { kind: "throws", problem: "invalid-heads" }, why: "Checked before any head runs.", run: () => multiHeadAttention(X, W, { dModel: 8, heads: 3 }) },
  ],
  masks: [
    { call: "createCausalMask(3)", expected: { kind: "value", value: [[true, false, false], [true, true, false], [true, true, true]] }, why: "Query i may see keys j ≤ i.", run: () => createCausalMask(3) },
    { call: "createPaddingMask([true, true, false], 2)", expected: { kind: "value", value: [[true, true, false], [true, true, false]] }, why: "Padding key 2 is blocked for every query.", run: () => createPaddingMask([true, true, false], 2) },
    { call: "combineMasks(causal 3, padding [false, true, true])", expected: { kind: "value", value: [[false, false, false], [false, true, false], [false, true, true]] }, why: "AND: allowed only if both allow it. Row 0 allows nothing.", run: () => combineMasks(createCausalMask(3), createPaddingMask([false, true, true], 3)) },
    { call: "findFullyMaskedRows(that mask)", expected: { kind: "value", value: [true, false, false] }, why: "t₀ may only see itself, and it is padding.", run: () => findFullyMaskedRows(combineMasks(createCausalMask(3), createPaddingMask([false, true, true], 3))) },
    { call: "multiHeadAttention(X, W, config, { causal: true }).output[0]", expected: { kind: "value", value: CAUSAL_T0 }, why: "t₀ attends only to itself in both heads: [h₁ + h₂ | h₁ − h₂] with h₁ = [0,1,0,1], h₂ = [1,0,1,0].", run: () => multiHeadAttention(X, W, CONFIG, { causal: true }).output[0] },
    { call: "the same allowed mask in every head (causal)", expected: { kind: "value", value: true }, why: "The mask is applied identically to every head.", run: () => { const r = multiHeadAttention(X, W, CONFIG, { causal: true }); return JSON.stringify(r.heads[0]?.allowed) === JSON.stringify(r.heads[1]?.allowed); } },
    { call: "fully masked t₀: weights and outputs in every head", expected: { kind: "value", value: [[0, 0, 0], [0, 0, 0, 0], [0, 0, 0], [0, 0, 0, 0]] }, why: "The library's policy: zero weights and a zero output, never NaN.", run: () => { const r = multiHeadAttention(X, W, CONFIG, { causal: true, keyPadding: [false, true, true] }); return r.heads.flatMap((h) => [h.weights[0], h.output[0]]); } },
    { call: "maskedSoftmaxRows([[−∞, −∞]], [[false, false]])", expected: { kind: "value", value: { weights: [[0, 0]], fullyMaskedRows: [true] } }, why: "The row is detected before softmax, so 0 / 0 is never computed.", run: () => maskedSoftmaxRows([[-Infinity, -Infinity]], [[false, false]]) },
    { call: "multiHeadAttention(X, W, config, { keyPadding: [true, true] })", expected: { kind: "throws", problem: "invalid-mask" }, why: "One padding flag per key: 3 keys need 3 flags.", run: () => multiHeadAttention(X, W, CONFIG, { keyPadding: [true, true] }) },
    { call: "createCausalMask(0)", expected: { kind: "throws", problem: "too-long" }, why: "A sequence has at least one position.", run: () => createCausalMask(0) },
  ],
  positions: [
    { call: "addPositions([[1, 2]], { method: \"learned\", table: [[10, 20], [30, 40]] }).input", expected: { kind: "value", value: [[11, 22]] }, why: "Added once to X, before the projections: row p gets table row p.", run: () => addPositions([[1, 2]], { method: "learned", table: [[10, 20], [30, 40]] }).input },
    { call: "addPositions([[0, 0], [0, 0]], { method: \"sinusoidal\" }).input", expected: { kind: "value", value: [[0, 1], [Math.sin(1), Math.cos(1)]] }, why: "PE(p) = [sin p, cos p] for d_model = 2: position 0 → [0, 1].", run: () => addPositions([[0, 0], [0, 0]], { method: "sinusoidal" }).input },
    { call: "addPositions(X, { method: \"rope\" }).input", expected: { kind: "value", value: X }, why: "RoPE adds nothing to X; it acts inside each head.", run: () => addPositions(X, { method: "rope" }).input },
    { call: "applyRotaryPositions([[1,0],[1,0]], [[1,0],[1,0]], rope).query", expected: { kind: "value", value: [[1, 0], [Math.cos(1), Math.sin(1)]] }, why: "Row p of a head of width 2 is turned by p radians; row 0 is unchanged.", run: () => applyRotaryPositions([[1, 0], [1, 0]], [[1, 0], [1, 0]], { method: "rope" })?.query },
    { call: "RoPE per head leaves V unchanged", expected: { kind: "value", value: true }, why: "Only Q_i and K_i are rotated.", run: () => { const r = multiHeadAttention(X, W, CONFIG, { position: { method: "rope" } }); return r.heads.every((h, i) => JSON.stringify(h.value) === JSON.stringify(splitHeads(r.projected.value, 2)[i])); } },
    { call: "RoPE uses each head's own width (rotate after the split)", expected: { kind: "value", value: true }, why: "Rotating the packed [n × 8] Q would use 8-wide frequencies; each head must use its own 4.", run: () => { const r = multiHeadAttention(X, W, CONFIG, { position: { method: "rope" } }); const head2 = r.heads[1]; const packedRotated = applyRotaryPositions(r.projected.query, r.projected.key, { method: "rope" })?.query.map((row) => row.slice(4)); return JSON.stringify(head2?.rotatedQuery) !== JSON.stringify(packedRotated); } },
    { call: "applyRotaryPositions([[1,2,3]], [[1,2,3]], rope)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "Rotations act on pairs: d_k must be even.", run: () => applyRotaryPositions([[1, 2, 3]], [[1, 2, 3]], { method: "rope" }) },
    { call: "multiHeadAttention(X, W, { dModel: 8, heads: 8 }, rope)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "Eight heads of d_k = 1 cannot be rotated.", run: () => multiHeadAttention(X, { ...W }, { dModel: 8, heads: 8 }, { position: { method: "rope" } }) },
    { call: "addPositions(X, learned table with 2 rows)", expected: { kind: "throws", problem: "too-long" }, why: "A learned table needs a row for every position.", run: () => addPositions(X, { method: "learned", table: [[0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]] }) },
  ],
  concatenation: [
    { call: "concatenateHeads([[[1,2]], [[3,4]]])", expected: { kind: "value", value: [[1, 2, 3, 4]] }, why: "Row 0 of head 1, then row 0 of head 2.", run: () => concatenateHeads([[[1, 2]], [[3, 4]]]) },
    { call: "concatenateHeads([[[1],[2]], [[3],[4]], [[5],[6]]])", expected: { kind: "value", value: [[1, 3, 5], [2, 4, 6]] }, why: "Three heads of width 1: each output row has one number from each head, in head order.", run: () => concatenateHeads([[[1], [2]], [[3], [4]], [[5], [6]]]) },
    { call: "concatenateHeads(heads of the worked example)[2]", expected: { kind: "value", value: multiHeadAttention(X, W, CONFIG).heads.flatMap((h) => h.output[2] ?? []) }, why: "Token t₂'s row: head 1's four numbers, then head 2's.", run: () => concatenateHeads(multiHeadAttention(X, W, CONFIG).heads.map((h) => h.output))[2] },
    { call: "splitHeads(concatenateHeads(H), 2) gives H back", expected: { kind: "value", value: [[[1, 2]], [[3, 4]]] }, why: "The inverse of splitting: nothing is added or averaged.", run: () => splitHeads(concatenateHeads([[[1, 2]], [[3, 4]]]), 2) },
    { call: "width of Concat for the worked example", expected: { kind: "value", value: 8 }, why: "h·d_v = 2 × 4.", run: () => multiHeadAttention(X, W, CONFIG).concatenated[0]?.length },
    { call: "concatenateHeads([[[1,2]], [[3]]])", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Every head must have the same shape.", run: () => concatenateHeads([[[1, 2]], [[3]]]) },
    { call: "concatenateHeads([[[1]], [[2],[3]]])", expected: { kind: "throws", problem: "shape-mismatch" }, why: "…including the same number of rows (tokens).", run: () => concatenateHeads([[[1]], [[2], [3]]]) },
    { call: "concatenateHeads([])", expected: { kind: "throws", problem: "invalid-heads" }, why: "At least one head.", run: () => concatenateHeads([]) },
  ],
  "output-projection": [
    { call: "linearProjection([[1, 2]], [[1, 0, 1], [0, 1, -1]])", expected: { kind: "value", value: [[1, 2, -1]] }, why: "1·[1,0,1] + 2·[0,1,−1] = [1, 2, −1].", run: () => linearProjection([[1, 2]], [[1, 0, 1], [0, 1, -1]]) },
    { call: "linearProjection([[1, 2]], [[1, 0], [0, 1]], [10, -10])", expected: { kind: "value", value: [[11, -8]] }, why: "b_O adds one value per output column.", run: () => linearProjection([[1, 2]], [[1, 0], [0, 1]], [10, -10]) },
    { call: "multiHeadAttention(X, W, config, { causal: true }).output[0]", expected: { kind: "value", value: CAUSAL_T0 }, why: "W_O maps Concat = [0,1,0,1 | 1,0,1,0] to [h₁ + h₂ | h₁ − h₂].", run: () => multiHeadAttention(X, W, CONFIG, { causal: true }).output[0] },
    { call: "W_O = I gives output = Concat", expected: { kind: "value", value: true }, why: "The identity mixes nothing.", run: () => { const r = multiHeadAttention(X, { ...W, wo: Array.from({ length: 8 }, (_, i) => Array.from({ length: 8 }, (_, j) => (i === j ? 1 : 0))) }, CONFIG); return JSON.stringify(r.output) === JSON.stringify(r.concatenated); } },
    { call: "fully masked t₀ with b_O = [1,…,8]: output[0]", expected: { kind: "value", value: [1, 2, 3, 4, 5, 6, 7, 8] }, why: "Its concatenated row is all 0, so Concat·W_O + b_O = b_O.", run: () => multiHeadAttention(X, { ...W, bo: [1, 2, 3, 4, 5, 6, 7, 8] }, CONFIG, { causal: true, keyPadding: [false, true, true] }).output[0] },
    { call: "multiHeadAttention(X, { …W, wo: 4 × 8 }, config)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "W_O must be [h·d_v × d_model] = [8 × 8].", run: () => multiHeadAttention(X, { ...W, wo: W.wo.slice(0, 4) }, CONFIG) },
    { call: "multiHeadAttention(X, { …W, bo: [0, 0] }, config)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "b_O needs d_model = 8 values.", run: () => multiHeadAttention(X, { ...W, bo: [0, 0] }, CONFIG) },
    { call: "multiHeadAttention(X, { …W, bo: [NaN, …] }, config)", expected: { kind: "throws", problem: "non-finite" }, why: "A NaN bias would poison a whole column.", run: () => multiHeadAttention(X, { ...W, bo: [Number.NaN, 0, 0, 0, 0, 0, 0, 0] }, CONFIG) },
  ],
  "complete-layer": [
    { call: "multiHeadAttention(X, W, config, { causal: true }).output[0]", expected: { kind: "value", value: CAUSAL_T0 }, why: "The whole pipeline on the worked example, checked by hand for t₀.", run: () => multiHeadAttention(X, W, CONFIG, { causal: true }).output[0] },
    { call: "output shape", expected: { kind: "value", value: [3, 8] }, why: "[n × d_model]: the shape of X.", run: () => { const r = multiHeadAttention(X, W, CONFIG); return [r.output.length, r.output[0]?.length]; } },
    { call: "output[2][0] (no mask)", expected: { kind: "value", value: (() => { const [a = 0, b = 0, c = 0] = soft3(0.5, 0.5, 1); return a * 0 + b * 1 + c * 0 + (a * 1 + b * 0 + c * 1); })() }, why: "t₂: head 1 weights softmax([0.5,0.5,1]) over V₁ column 0 = [0,1,0]; head 2 the same weights over V₂ column 0 = [1,0,1]; o₀ = h₁ + h₂.", run: () => multiHeadAttention(X, W, CONFIG).output[2]?.[0] },
    { call: "every intermediate result is returned", expected: { kind: "value", value: ["concatenated", "config", "embeddings", "fullyMaskedRows", "heads", "input", "method", "output", "positions", "projected"] }, why: "So lessons and labs can show each stage.", run: () => Object.keys(multiHeadAttention(X, W, CONFIG)).sort() },
    { call: "inputs are not modified", expected: { kind: "value", value: true }, why: "Pure function: new arrays out, inputs untouched.", run: () => { const x = X.map((r) => [...r]); const before = JSON.stringify(x); multiHeadAttention(x, W, CONFIG, { position: { method: "sinusoidal" } }); return JSON.stringify(x) === before; } },
    { call: "one head of width 8 = single-head attention + W_O", expected: { kind: "value", value: true }, why: "h = 1 is ordinary self-attention followed by the output projection.", run: () => { const r = multiHeadAttention(X, W, { dModel: 8, heads: 1 }); const h = r.heads[0]; return h ? JSON.stringify(linearProjection(h.output, W.wo)) === JSON.stringify(r.output) : false; } },
    { call: "multiHeadAttention([[1, 2]], W, config)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Each embedding must have d_model = 8 values.", run: () => multiHeadAttention([[1, 2]], W, CONFIG) },
    { call: "multiHeadAttention(513 tokens, …)", expected: { kind: "throws", problem: "too-long" }, why: "Checked before any matrix is allocated.", run: () => multiHeadAttention(Array.from({ length: 513 }, () => [0, 0, 0, 0, 0, 0, 0, 0]), W, CONFIG) },
    { call: "multiHeadAttention([], W, config)", expected: { kind: "throws", problem: "empty-matrix" }, why: "No tokens.", run: () => multiHeadAttention([], W, CONFIG) },
  ],
  cost: [
    { call: "multiHeadParameterCount({ dModel: 8, heads: 2 }).total", expected: { kind: "value", value: 288 }, why: "4 · 8² weights + 3·8 + 8 biases = 256 + 32.", run: () => multiHeadParameterCount(CONFIG).total },
    { call: "multiHeadParameterCount({ dModel: 512, heads: 8 }, { bias: false }).total", expected: { kind: "value", value: 4 * 512 * 512 }, why: "4 · d_model², whatever h is.", run: () => multiHeadParameterCount({ dModel: 512, heads: 8 }, { bias: false }).total },
    { call: "same weights for h = 1, 2, 4, 8 (d_model = 64)", expected: { kind: "value", value: [16384, 16384, 16384, 16384] }, why: "More heads means narrower heads, not more parameters.", run: () => [1, 2, 4, 8].map((h) => multiHeadParameterCount({ dModel: 64, heads: h }, { bias: false }).total) },
    { call: "multiHeadAttentionCost(3, config).totalMultiplications", expected: { kind: "value", value: 912 }, why: "Projections 2·3·8·12 = 576, scores and A·V 2·9·(4+4) = 144, W_O 3·8·8 = 192.", run: () => multiHeadAttentionCost(3, CONFIG).totalMultiplications },
    { call: "attention matrix entries for n = 1024, h = 16", expected: { kind: "value", value: 16 * 1024 * 1024 }, why: "h · n²: the part that grows quadratically.", run: () => multiHeadAttentionCost(1024, { dModel: 1024, heads: 16 }).attentionMatrixEntries },
    { call: "doubling n: attention multiplications ×4, projections ×2", expected: { kind: "value", value: [4, 2] }, why: "n² against n.", run: () => { const a = multiHeadAttentionCost(256, { dModel: 64, heads: 4 }); const b = multiHeadAttentionCost(512, { dModel: 64, heads: 4 }); return [b.attentionMultiplications / a.attentionMultiplications, b.projectionMultiplications / a.projectionMultiplications]; } },
    { call: "multiHeadMemoryEstimate(3, config).activationBytes", expected: { kind: "value", value: 552 }, why: "Q, K, V 72 + weights 18 + concat and output 48 = 138 numbers × 4 bytes.", run: () => multiHeadMemoryEstimate(3, CONFIG).activationBytes },
    { call: "multiHeadAttentionCost(4, { dModel: 8, heads: 3 })", expected: { kind: "throws", problem: "invalid-heads" }, why: "The configuration is resolved first.", run: () => multiHeadAttentionCost(4, { dModel: 8, heads: 3 }) },
    { call: "multiHeadMemoryEstimate(4, config, { batch: 0 })", expected: { kind: "throws", problem: "invalid-dimension" }, why: "A batch holds at least one sequence.", run: () => multiHeadMemoryEstimate(4, CONFIG, { batch: 0 }) },
  ],
  "edge-cases": [
    { call: "softmax([1000, 999, 998])", expected: { kind: "value", value: soft3(2, 1, 0) }, why: "Subtracting the maximum gives softmax([2, 1, 0]): no overflow.", run: () => softmax([1000, 999, 998]) },
    { call: "softmax([-1000, -1001])", expected: { kind: "value", value: [1 / (1 + e(-1)), e(-1) / (1 + e(-1))] }, why: "No underflow to 0/0 either: the largest term is exactly 1.", run: () => softmax([-1000, -1001]) },
    { call: "large scores in every head stay finite", expected: { kind: "value", value: true }, why: "X × 100 gives scores near 10,000; every weight is still a number.", run: () => multiHeadAttention(X.map((r) => r.map((v) => v * 100)), W, CONFIG).heads.every((h) => h.weights.flat().every(Number.isFinite)) },
    { call: "fully masked row in every head → no NaN anywhere", expected: { kind: "value", value: false }, why: "The flagged row is zero, not NaN.", run: () => multiHeadAttention(X, W, CONFIG, { causal: true, keyPadding: [false, true, true] }).output.flat().some(Number.isNaN) },
    { call: "fullyMaskedRows (left padding + causal)", expected: { kind: "value", value: [true, false, false] }, why: "Reported once for the layer; it is the same in every head.", run: () => multiHeadAttention(X, W, CONFIG, { causal: true, keyPadding: [false, true, true] }).fullyMaskedRows },
    { call: "results agree within 1e-9 when the heads are computed separately", expected: { kind: "value", value: true }, why: "Floating-point results are compared with a tolerance, not ===.", run: () => { const r = multiHeadAttention(X, W, CONFIG); return r.heads.every((h, i) => { const s = scaledDotProductAttention(linearProjection(X, headWeights(W, CONFIG, i).wq), linearProjection(X, headWeights(W, CONFIG, i).wk), linearProjection(X, headWeights(W, CONFIG, i).wv)); return s.output.every((row, a) => row.every((v, b) => Math.abs(v - (h.output[a]?.[b] ?? Number.NaN)) <= 1e-9)); }); } },
    { call: "softmax([Infinity, 0])", expected: { kind: "throws", problem: "non-finite" }, why: "+∞ is not a score; only the mask creates −∞.", run: () => softmax([Infinity, 0]) },
    { call: "softmax([−∞, −∞])", expected: { kind: "throws", problem: "fully-masked" }, why: "Called directly on a fully masked row, softmax refuses instead of returning NaN.", run: () => softmax([-Infinity, -Infinity]) },
    { call: "multiHeadAttention([[Infinity, 0, 0, 0, 0, 0, 0, 0]], W, config)", expected: { kind: "throws", problem: "non-finite" }, why: "Inputs must be finite.", run: () => multiHeadAttention([[Infinity, 0, 0, 0, 0, 0, 0, 0]], W, CONFIG) },
  ],
};

// ── Runners: the lesson's code on the learner's input ──────────────────────────

const LESSON_X = "1 0 1 0 0 1 0 1; 0 1 0 1 1 0 0 1; 1 1 0 0 0 0 1 1";
const SMALL_X_TEXT = "1 0 2 1; 0 1 1 0; 2 1 0 1";
const SMALL_W_TEXT = "1 0 0 1; 0 1 -1 0; 1 1 0 0; 0 -1 1 1";

/** Runs a calculation; a refusal by the library becomes a result row, never a crash. */
function attempt(calculate: () => { label: string; value: string }[]): RunnerOutput {
  try {
    return { ok: true, rows: calculate() };
  } catch (error) {
    if (!(error instanceof AttentionError)) throw error;
    return { ok: true, rows: [{ label: "refused", value: `✗ ${error.problem}: ${error.message}` }] };
  }
}

const optionalWhole = (text: string, name: string): { ok: true; value: number | undefined } | { ok: false; message: string } => {
  if (text.trim() === "" || /^(default|-)$/i.test(text.trim())) return { ok: true, value: undefined };
  const value = parseWhole(text, 1, 100_000);
  return value === null ? { ok: false, message: `${name} must be a whole number from 1 to 100,000, or blank for the default.` } : { ok: true, value };
};

const heads = (text: string): number | null => parseWhole(text, 1, 64);
const yes = (text: string): boolean | null => (/^(yes|y|true|1|on|causal)$/i.test(text.trim()) ? true : /^(no|n|false|0|off|none)$/i.test(text.trim()) ? false : null);

export const MULTI_HEAD_RUNNERS: Readonly<Record<MultiHeadCourseLessonId, RunnerSpec>> = {
  configuration: {
    intro: "Type d_model, the number of heads, and optionally d_k and d_v (leave blank for d_model / h). The library resolves the widths, then checks this site's size limits.",
    inputs: [
      { label: "d_model", defaultValue: "8" },
      { label: "heads h", defaultValue: "2" },
      { label: "d_k (blank = default)", defaultValue: "" },
      { label: "d_v (blank = default)", defaultValue: "" },
    ],
    samples: [
      { label: "Lesson", values: ["8", "2", "", ""] },
      { label: "Base Transformer", values: ["512", "8", "", ""] },
      { label: "Does not divide", values: ["10", "3", "", ""] },
      { label: "Explicit widths", values: ["10", "3", "4", "6"] },
      { label: "65 heads", values: ["65", "65", "", ""] },
    ],
    run: ([d = "", h = "", k = "", v = ""]) => {
      const dModel = parseWhole(d, 1, 100_000);
      const count = parseWhole(h, 1, 100_000);
      if (dModel === null) return { ok: false, message: "d_model must be a whole number from 1 to 100,000." };
      if (count === null) return { ok: false, message: "heads must be a whole number from 1 to 100,000." };
      const dK = optionalWhole(k, "d_k");
      const dV = optionalWhole(v, "d_v");
      if (!dK.ok) return dK;
      if (!dV.ok) return dV;
      const config = { dModel, heads: count, ...(dK.value !== undefined ? { dK: dK.value } : {}), ...(dV.value !== undefined ? { dV: dV.value } : {}) };
      return attempt(() => {
        const resolved = resolveMultiHeadConfig(config);
        const rows = [
          { label: "resolved", value: `d_k = ${resolved.dK}, d_v = ${resolved.dV}` },
          { label: "packed widths", value: `h·d_k = ${count * resolved.dK}, h·d_v = ${count * resolved.dV}` },
          { label: "parameters", value: multiHeadParameterCount(config).total.toLocaleString("en-US") },
        ];
        try {
          validateMultiHeadConfig(config);
          rows.push({ label: "buildable here", value: "✓ within this library's limits" });
        } catch (error) {
          if (!(error instanceof AttentionError)) throw error;
          rows.push({ label: "buildable here", value: `✗ ${error.problem}: ${error.message}` });
        }
        return rows;
      });
    },
  },
  "split-heads": {
    intro: "Type a packed matrix (rows separated by “;”) and a number of heads. splitHeads cuts every row into equal column blocks.",
    inputs: [
      { label: "Packed matrix", defaultValue: "0 1 0 1 0 1 0 1; 1 0 1 0 1 0 0 1; 1 1 0 0 0 0 1 1" },
      { label: "Heads h", defaultValue: "2" },
    ],
    samples: [
      { label: "Lesson K", values: ["0 1 0 1 0 1 0 1; 1 0 1 0 1 0 0 1; 1 1 0 0 0 0 1 1", "2"] },
      { label: "Four heads", values: ["1 2 3 4 5 6 7 8", "4"] },
      { label: "Uneven", values: ["1 2 3", "2"] },
    ],
    run: ([text = "", h = ""]) => {
      const parsed = parseMatrix(text, "The packed matrix");
      if (!parsed.ok) return parsed;
      const count = heads(h);
      if (count === null) return { ok: false, message: "Heads must be a whole number from 1 to 64." };
      return attempt(() => {
        const parts = splitHeads(parsed.value, count);
        return [
          { label: "input", value: `${shape(parsed.value)} → ${count} × ${shape(parts[0] ?? [[]])}` },
          ...parts.map((part, i) => ({ label: `head ${i + 1}`, value: matrix(part) })),
          { label: "concatenated back", value: matrix(concatenateHeads(parts)) },
        ];
      });
    },
  },
  "head-projections": {
    intro: "Type X, a packed weight matrix, the number of heads and a head. headWeights cuts that head's d_k = width / h columns out of W; the runner multiplies X by them.",
    inputs: [
      { label: "X", defaultValue: SMALL_X_TEXT },
      { label: "Packed W", defaultValue: SMALL_W_TEXT },
      { label: "Heads h", defaultValue: "2" },
      { label: "Head (1-based)", defaultValue: "2" },
    ],
    samples: [
      { label: "Head 1 of 2", values: [SMALL_X_TEXT, SMALL_W_TEXT, "2", "1"] },
      { label: "Head 2 of 2", values: [SMALL_X_TEXT, SMALL_W_TEXT, "2", "2"] },
      { label: "Head 3 of 2", values: [SMALL_X_TEXT, SMALL_W_TEXT, "2", "3"] },
      { label: "Wrong rows", values: ["1 2 3", SMALL_W_TEXT, "2", "1"] },
    ],
    run: ([xText = "", wText = "", hText = "", headText = ""]) => {
      const x = parseMatrix(xText, "X");
      if (!x.ok) return x;
      const w = parseMatrix(wText, "W");
      if (!w.ok) return w;
      const count = heads(hText);
      const head = parseWhole(headText, 1, 64);
      if (count === null || head === null) return { ok: false, message: "Heads and head must be whole numbers from 1 to 64." };
      return attempt(() => {
        const dModel = x.value[0]?.length ?? 0;
        const width = (w.value[0]?.length ?? 0) / count;
        const config = { dModel, heads: count, dK: width, dV: width };
        const zeros = Array.from({ length: count * width }, () => Array.from({ length: dModel }, () => 0));
        const weights = headWeights({ wq: w.value, wk: w.value, wv: w.value, wo: zeros }, config, head - 1);
        return [
          { label: "d_k", value: `${w.value[0]?.length ?? 0} packed columns / ${count} heads = ${width}` },
          { label: `columns of head ${head}`, value: `${(head - 1) * width} … ${head * width - 1}` },
          { label: `W_${head}`, value: matrix(weights.wq) },
          { label: `X·W_${head}`, value: matrix(linearProjection(x.value, weights.wq)) },
        ];
      });
    },
  },
  "packed-projections": {
    intro: "Type X, a packed weight matrix and a number of heads. The runner computes one packed product and splits it, then each head's product separately, and compares the two.",
    inputs: [
      { label: "X", defaultValue: SMALL_X_TEXT },
      { label: "Packed W", defaultValue: SMALL_W_TEXT },
      { label: "Heads h", defaultValue: "2" },
    ],
    samples: [
      { label: "Two heads", values: [SMALL_X_TEXT, SMALL_W_TEXT, "2"] },
      { label: "Four heads", values: [SMALL_X_TEXT, SMALL_W_TEXT, "4"] },
      { label: "Three heads", values: [SMALL_X_TEXT, SMALL_W_TEXT, "3"] },
    ],
    run: ([xText = "", wText = "", h = ""]) => {
      const x = parseMatrix(xText, "X");
      if (!x.ok) return x;
      const w = parseMatrix(wText, "W");
      if (!w.ok) return w;
      const count = heads(h);
      if (count === null) return { ok: false, message: "Heads must be a whole number from 1 to 64." };
      return attempt(() => {
        const packed = linearProjection(x.value, w.value);
        const split = splitHeads(packed, count);
        const width = (w.value[0]?.length ?? 0) / count;
        const config = { dModel: x.value[0]?.length ?? 0, heads: count, dK: width, dV: width };
        const zeros = Array.from({ length: count * width }, () => Array.from({ length: config.dModel }, () => 0));
        const separate = split.map((_, i) => linearProjection(x.value, headWeights({ wq: w.value, wk: w.value, wv: w.value, wo: zeros }, config, i).wq));
        return [
          { label: "X·W (packed)", value: matrix(packed) },
          ...split.map((part, i) => ({ label: `split → head ${i + 1}`, value: matrix(part) })),
          { label: "largest difference", value: `${num(maxDifference(split, separate))} (separate products X·W_i)` },
        ];
      });
    },
  },
  "attention-per-head": {
    intro: "Type packed Q, K and V and a number of heads. Each head runs scaled dot-product attention on its own slices, with its own scale 1/√d_k.",
    inputs: [
      { label: "Packed Q", defaultValue: LESSON_X },
      { label: "Packed K", defaultValue: "0 1 0 1 0 1 0 1; 1 0 1 0 1 0 0 1; 1 1 0 0 0 0 1 1" },
      { label: "Packed V", defaultValue: "0 1 0 1 1 0 1 0; 1 0 0 1 0 1 0 1; 0 0 1 1 1 1 0 0" },
      { label: "Heads h", defaultValue: "2" },
    ],
    samples: [
      { label: "Lesson", values: [LESSON_X, "0 1 0 1 0 1 0 1; 1 0 1 0 1 0 0 1; 1 1 0 0 0 0 1 1", "0 1 0 1 1 0 1 0; 1 0 0 1 0 1 0 1; 0 0 1 1 1 1 0 0", "2"] },
      { label: "One head", values: [LESSON_X, "0 1 0 1 0 1 0 1; 1 0 1 0 1 0 0 1; 1 1 0 0 0 0 1 1", "0 1 0 1 1 0 1 0; 1 0 0 1 0 1 0 1; 0 0 1 1 1 1 0 0", "1"] },
      { label: "Mismatched", values: ["1 0", "1 0 0", "1", "1"] },
    ],
    run: ([qText = "", kText = "", vText = "", h = ""]) => {
      const q = parseMatrix(qText, "Q");
      if (!q.ok) return q;
      const k = parseMatrix(kText, "K");
      if (!k.ok) return k;
      const v = parseMatrix(vText, "V");
      if (!v.ok) return v;
      const count = heads(h);
      if (count === null) return { ok: false, message: "Heads must be a whole number from 1 to 64." };
      return attempt(() => {
        const qs = splitHeads(q.value, count);
        const ks = splitHeads(k.value, count);
        const vs = splitHeads(v.value, count);
        return qs.flatMap((qHead, i) => {
          const result = scaledDotProductAttention(qHead, ks[i] ?? [], vs[i] ?? []);
          return [
            { label: `head ${i + 1} scale`, value: num(result.scale) },
            { label: `head ${i + 1} scores`, value: matrix(result.scores) },
            { label: `head ${i + 1} weights`, value: matrix(result.weights) },
            { label: `head ${i + 1} output`, value: matrix(result.output) },
          ];
        });
      });
    },
  },
  masks: {
    intro: "Type which keys are real tokens (1) or padding (0), and whether the mask is causal. The runner builds the shared mask and runs the worked example through it.",
    inputs: [
      { label: "Real tokens (3 flags)", defaultValue: "0 1 1" },
      { label: "Causal (yes/no)", defaultValue: "yes" },
    ],
    samples: [
      { label: "Left padding + causal", values: ["0 1 1", "yes"] },
      { label: "Right padding", values: ["1 1 0", "no"] },
      { label: "Causal only", values: ["1 1 1", "yes"] },
      { label: "All padding", values: ["0 0 0", "no"] },
    ],
    run: ([flagText = "", causalText = ""]) => {
      const padding = parseFlags(flagText, "The flags");
      if (!padding.ok) return padding;
      const causal = yes(causalText);
      if (causal === null) return { ok: false, message: "Causal must be yes or no." };
      return attempt(() => {
        const result = multiHeadAttention(X, W, CONFIG, { causal, keyPadding: padding.value });
        const allowed = result.heads[0]?.allowed ?? [];
        return [
          { label: "allowed (every head)", value: allowed.map((r) => r.map((ok) => (ok ? "✓" : "✗")).join(" ")).join("  ") },
          { label: "fullyMaskedRows", value: `[${result.fullyMaskedRows.join(", ")}]` },
          ...result.heads.map((h) => ({ label: `head ${h.head + 1} weights`, value: matrix(h.weights) })),
          { label: "output", value: matrix(result.output) },
        ];
      });
    },
  },
  positions: {
    intro: "Type token embeddings with d_model = 8 and a position method (none, sinusoidal or rope). Added positions change X once; RoPE rotates each head's Q and K.",
    inputs: [
      { label: "Embeddings (d_model = 8)", defaultValue: LESSON_X },
      { label: "Method", defaultValue: "rope" },
    ],
    samples: [
      { label: "RoPE", values: [LESSON_X, "rope"] },
      { label: "Sinusoidal", values: [LESSON_X, "sinusoidal"] },
      { label: "None", values: [LESSON_X, "none"] },
    ],
    run: ([xText = "", methodText = ""]) => {
      const x = parseMatrix(xText, "The embeddings");
      if (!x.ok) return x;
      const method = methodText.trim().toLowerCase();
      if (method !== "none" && method !== "sinusoidal" && method !== "rope") return { ok: false, message: "Method must be none, sinusoidal or rope." };
      return attempt(() => {
        const r = multiHeadAttention(x.value, W, CONFIG, { position: { method } });
        return [
          { label: "X after positions", value: matrix(r.input) },
          ...r.heads.map((h) => ({ label: `Q_${h.head + 1} scored`, value: matrix(h.rotatedQuery ?? h.query) })),
          { label: "V_1 (never rotated)", value: matrix(r.heads[0]?.value ?? []) },
          { label: "output", value: matrix(r.output) },
        ];
      });
    },
  },
  concatenation: {
    intro: "Type two head outputs of the same shape. concatenateHeads joins row i of head 1 and row i of head 2; nothing is added.",
    inputs: [
      { label: "Head 1 output", defaultValue: "1 2; 3 4" },
      { label: "Head 2 output", defaultValue: "5 6; 7 8" },
    ],
    samples: [
      { label: "Two rows", values: ["1 2; 3 4", "5 6; 7 8"] },
      { label: "Different widths", values: ["1 2", "3"] },
      { label: "Opposites", values: ["1 -1", "-1 1"] },
    ],
    run: ([a = "", b = ""]) => {
      const h1 = parseMatrix(a, "Head 1");
      if (!h1.ok) return h1;
      const h2 = parseMatrix(b, "Head 2");
      if (!h2.ok) return h2;
      return attempt(() => {
        const joined = concatenateHeads([h1.value, h2.value]);
        return [
          { label: "Concat", value: `${matrix(joined)}  ${shape(joined)}` },
          { label: "average (not used)", value: matrix(h1.value.map((r, i) => r.map((v, c) => (v + (h2.value[i]?.[c] ?? 0)) / 2))) },
        ];
      });
    },
  },
  "output-projection": {
    intro: "Type a concatenated matrix, W_O and an optional bias (blank for none). The runner computes Concat·W_O + b_O.",
    inputs: [
      { label: "Concat", defaultValue: "0 1 1 0; 1 0 0 0" },
      { label: "W_O", defaultValue: "1 0 1 0; 0 1 0 1; 1 0 -1 0; 0 1 0 -1" },
      { label: "b_O (optional)", defaultValue: "0.5 0 0 -0.5" },
    ],
    samples: [
      { label: "Sum and difference", values: ["0 1 1 0; 1 0 0 0", "1 0 1 0; 0 1 0 1; 1 0 -1 0; 0 1 0 -1", ""] },
      { label: "With bias", values: ["0 1 1 0; 0 0 0 0", "1 0 1 0; 0 1 0 1; 1 0 -1 0; 0 1 0 -1", "0.5 0 0 -0.5"] },
      { label: "Wrong W_O", values: ["0 1 1 0", "1 0; 0 1", ""] },
    ],
    run: ([cText = "", wText = "", bText = ""]) => {
      const concat = parseMatrix(cText, "Concat");
      if (!concat.ok) return concat;
      const wo = parseMatrix(wText, "W_O");
      if (!wo.ok) return wo;
      const bias = bText.trim() === "" ? null : parseRow(bText, "b_O");
      if (bias && !bias.ok) return bias;
      return attempt(() => {
        const output = linearProjection(concat.value, wo.value, bias?.value);
        return [
          { label: "Concat·W_O", value: matrix(linearProjection(concat.value, wo.value)) },
          ...(bias ? [{ label: "+ b_O", value: row(bias.value) }] : []),
          { label: "output", value: matrix(output) },
        ];
      });
    },
  },
  "complete-layer": {
    intro: "Type token embeddings (d_model = 8) and a mask. The complete layer runs with the worked example's weights and two heads.",
    inputs: [
      { label: "Embeddings (d_model = 8)", defaultValue: LESSON_X },
      { label: "Causal (yes/no)", defaultValue: "no" },
    ],
    samples: [
      { label: "Lesson", values: [LESSON_X, "no"] },
      { label: "Causal", values: [LESSON_X, "yes"] },
      { label: "Wrong width", values: ["1 2 3", "no"] },
    ],
    run: ([xText = "", causalText = ""]) => {
      const x = parseMatrix(xText, "The embeddings");
      if (!x.ok) return x;
      const causal = yes(causalText);
      if (causal === null) return { ok: false, message: "Causal must be yes or no." };
      return attempt(() => {
        const r = multiHeadAttention(x.value, W, CONFIG, { causal });
        return [
          ...r.heads.map((h) => ({ label: `head ${h.head + 1} output`, value: matrix(h.output) })),
          { label: "Concat", value: matrix(r.concatenated) },
          { label: "output = Concat·W_O", value: matrix(r.output) },
        ];
      });
    },
  },
  cost: {
    intro: "Type a sequence length, d_model, the number of heads and a batch size. The counts are simplified: multiplications and stored numbers, not measured speed.",
    inputs: [
      { label: "n", defaultValue: "512" },
      { label: "d_model", defaultValue: "512" },
      { label: "heads h", defaultValue: "8" },
      { label: "batch", defaultValue: "1" },
    ],
    samples: [
      { label: "Lesson", values: ["3", "8", "2", "1"] },
      { label: "Base Transformer", values: ["512", "512", "8", "1"] },
      { label: "Long context", values: ["8192", "4096", "32", "1"] },
      { label: "Does not divide", values: ["4", "8", "3", "1"] },
    ],
    run: ([nText = "", dText = "", hText = "", bText = ""]) => {
      const n = parseWhole(nText, 1, 1_000_000);
      const dModel = parseWhole(dText, 1, 100_000);
      const count = parseWhole(hText, 1, 100_000);
      const batch = parseWhole(bText, 1, 100_000);
      if (n === null || dModel === null || count === null || batch === null) return { ok: false, message: "Every field must be a whole number of at least 1." };
      return attempt(() => {
        const config = { dModel, heads: count };
        const cost = multiHeadAttentionCost(n, config);
        const memory = multiHeadMemoryEstimate(n, config, { batch });
        const f = (v: number) => v.toLocaleString("en-US");
        return [
          { label: "parameters", value: f(multiHeadParameterCount(config).total) },
          { label: "multiplications", value: `${f(cost.totalMultiplications)} (projections ${f(cost.projectionMultiplications)}, n² terms ${f(cost.attentionMultiplications)}, W_O ${f(cost.outputProjectionMultiplications)})` },
          { label: "attention matrices", value: `${f(cost.attentionMatrixEntries)} numbers (h·n²)` },
          { label: "activations", value: `${f(memory.activationValues)} numbers = ${f(memory.activationBytes)} bytes at 4 bytes each` },
        ];
      });
    },
  },
  "edge-cases": {
    intro: "Type one row of scores and which keys are allowed (1/0). The runner shows what the library does: the stable softmax, or the fully masked policy.",
    inputs: [
      { label: "Scores", defaultValue: "1000 999 998" },
      { label: "Allowed", defaultValue: "1 1 0" },
    ],
    samples: [
      { label: "Large scores", values: ["1000 999 998", "1 1 1"] },
      { label: "One blocked", values: ["1000 999 998", "1 1 0"] },
      { label: "Fully masked", values: ["2 1 0", "0 0 0"] },
      { label: "NaN", values: ["nan 1 0", "1 1 1"] },
    ],
    run: ([sText = "", aText = ""]) => {
      const scores = parseRow(sText, "The scores");
      if (!scores.ok) return scores;
      const allowed = parseFlags(aText, "Allowed");
      if (!allowed.ok) return allowed;
      if (allowed.value.length !== scores.value.length) return { ok: false, message: "Give one allowed flag per score." };
      return attempt(() => {
        if (!scores.value.every(Number.isFinite)) throw new AttentionError("non-finite", "Scores must be finite numbers; only the mask creates −∞.");
        const masked = scores.value.map((s, j) => (allowed.value[j] ? s : -Infinity));
        const result = maskedSoftmaxRows([masked], [allowed.value]);
        const naive = scores.value.map((s) => Math.exp(s));
        return [
          { label: "masked scores", value: row(masked) },
          { label: "naive exp(s)", value: row(naive) },
          { label: "weights", value: row(result.weights[0] ?? []) },
          { label: "fullyMaskedRows", value: `[${result.fullyMaskedRows.join(", ")}]` },
        ];
      });
    },
  },
};

// ── Exercises: find the correct implementation ─────────────────────────────────

const m = (a: readonly unknown[], i: number) => a[i] as Rows;
const ms = (a: readonly unknown[], i: number) => a[i] as readonly Rows[];
const n_ = (a: readonly unknown[], i: number) => a[i] as number;

export const MULTI_HEAD_EXERCISES: Readonly<Record<MultiHeadCourseLessonId, CandidateExercise>> = {
  configuration: {
    prompt: "Three versions of resolveWidths(dModel, heads, dK?, dV?). Only one uses d_model / h when the widths are left out, refuses a head count that does not divide d_model, and accepts explicit widths that do not divide it.",
    cases: [
      { call: "resolveWidths(8, 2)", args: [8, 2], expected: { kind: "value", value: { dK: 4, dV: 4 } }, why: "8 / 2 = 4." },
      { call: "resolveWidths(512, 8)", args: [512, 8], expected: { kind: "value", value: { dK: 64, dV: 64 } }, why: "The base Transformer." },
      { call: "resolveWidths(10, 3)", args: [10, 3], expected: { kind: "throws" }, why: "10 / 3 is not whole: there is no default width." },
      { call: "resolveWidths(10, 3, 4, 6)", args: [10, 3, 4, 6], expected: { kind: "value", value: { dK: 4, dV: 6 } }, why: "Explicit widths are used as given." },
    ],
    candidates: [
      { id: "v1", snippet: "resolve-v1", run: (a) => resolveV1(n_(a, 0), n_(a, 1), a[2] as number | undefined, a[3] as number | undefined), bug: "Rounds d_model / h down instead of refusing it: 10 heads of 3 silently become width 3, and 3 × 3 = 9 columns lose one feature." },
      { id: "v2", snippet: "resolve-v2", run: (a) => resolveV2(n_(a, 0), n_(a, 1), a[2] as number | undefined, a[3] as number | undefined), bug: "Demands that d_model divide by h even when d_k and d_v are given explicitly, so a valid explicit configuration is refused." },
      { id: "v3", snippet: "resolve-v3", run: (a) => resolveV3(n_(a, 0), n_(a, 1), a[2] as number | undefined, a[3] as number | undefined), bug: null },
    ],
  },
  "split-heads": {
    prompt: "Three versions of split(packed, heads). Only one gives head h the contiguous block of columns h·d … (h+1)·d − 1 of every row.",
    cases: [
      { call: "split([[1,2,3,4],[5,6,7,8]], 2)", args: [[[1, 2, 3, 4], [5, 6, 7, 8]], 2], expected: { kind: "value", value: [[[1, 2], [5, 6]], [[3, 4], [7, 8]]] }, why: "Head 1: columns 0–1 of both rows; head 2: columns 2–3." },
      { call: "split([[1,2,3,4,5,6]], 3)", args: [[[1, 2, 3, 4, 5, 6]], 3], expected: { kind: "value", value: [[[1, 2]], [[3, 4]], [[5, 6]]] }, why: "Three blocks of 2." },
      { call: "split([[1,2,3]], 2)", args: [[[1, 2, 3]], 2], expected: { kind: "throws" }, why: "3 columns cannot be split evenly in 2." },
    ],
    candidates: [
      { id: "v1", snippet: "split-v1", run: (a) => splitV1(m(a, 0), n_(a, 1)), bug: "Splits the ROWS (tokens) between the heads instead of the columns: each head would see only some tokens, with every feature." },
      { id: "v2", snippet: "split-v2", run: (a) => splitV2(m(a, 0), n_(a, 1)), bug: null },
      { id: "v3", snippet: "split-v3", run: (a) => splitV3(m(a, 0), n_(a, 1)), bug: "Deals columns out in turn (c mod h) instead of in blocks: head 1 gets columns 0 and 2, which belong to two different heads' weights." },
    ],
  },
  "head-projections": {
    prompt: "Three versions of headProjection(x, packedW, head, dK): head `head`'s own projection X·W_i, with W_i cut from the packed weights.",
    cases: [
      { call: "headProjection(SMALL_X, SMALL_W, 0, 2)", args: [SMALL_X, SMALL_W, 0, 2], expected: { kind: "value", value: SMALL_PRODUCT.map((r) => r.slice(0, 2)) }, why: "Columns 0–1 of X·W." },
      { call: "headProjection(SMALL_X, SMALL_W, 1, 2)", args: [SMALL_X, SMALL_W, 1, 2], expected: { kind: "value", value: SMALL_PRODUCT.map((r) => r.slice(2, 4)) }, why: "Columns 2–3 of X·W." },
      { call: "headProjection([[1, 1]], [[1, 2], [3, 4]], 0, 1)", args: [[[1, 1]], [[1, 2], [3, 4]], 0, 1], expected: { kind: "value", value: [[4]] }, why: "Column 0 of W: 1·1 + 1·3." },
    ],
    candidates: [
      { id: "v1", snippet: "head-projection-v1", run: (a) => headProjectionV1(m(a, 0), m(a, 1), n_(a, 2), n_(a, 3)), bug: null },
      { id: "v2", snippet: "head-projection-v2", run: (a) => headProjectionV2(m(a, 0), m(a, 1), n_(a, 2), n_(a, 3)), bug: "Cuts ROWS of W instead of columns: W_i would have d_k rows and still the full width, so X·W_i has the wrong shape and mixes every head." },
      { id: "v3", snippet: "head-projection-v3", run: (a) => headProjectionV3(m(a, 0), m(a, 1), n_(a, 2), n_(a, 3)), bug: "Off by one: the block starts one column late, taking the next head's first column and dropping its own." },
    ],
  },
  "packed-projections": {
    prompt: "Three versions of packedThenSplit(x, packedW, heads): one packed product X·W, then each head's block of columns.",
    cases: [
      { call: "packedThenSplit(SMALL_X, SMALL_W, 2)", args: [SMALL_X, SMALL_W, 2], expected: { kind: "value", value: [SMALL_PRODUCT.map((r) => r.slice(0, 2)), SMALL_PRODUCT.map((r) => r.slice(2))] }, why: "Two blocks of the [3 × 4] product." },
      { call: "packedThenSplit([[1, 2]], [[1,0,0,1,0,0],[0,1,0,0,1,0]], 2)", args: [[[1, 2]], [[1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0]], 2], expected: { kind: "value", value: [[[1, 2, 0]], [[1, 2, 0]]] }, why: "X·W = [1, 2, 0, 1, 2, 0]: width 6 / 2 heads = 3 each. d_model = 2 is not the packed width." },
      { call: "packedThenSplit([[1, 0, 0]], I₃ with 6 columns, 3)", args: [[[1, 0, 0]], [[1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]], 3], expected: { kind: "value", value: [[[1, 2]], [[3, 4]], [[5, 6]]] }, why: "Three heads of width 2." },
    ],
    candidates: [
      { id: "v1", snippet: "packed-v1", run: (a) => packedV1(m(a, 0), m(a, 1), n_(a, 2)), bug: "Takes the head width from X (d_model / h) instead of from the product (h·d_k / h). They agree only when h·d_k = d_model." },
      { id: "v2", snippet: "packed-v2", run: (a) => packedV2(m(a, 0), m(a, 1), n_(a, 2)), bug: "Uses the number of heads as the block width. That is right only when d_k happens to equal h." },
      { id: "v3", snippet: "packed-v3", run: (a) => packedV3(m(a, 0), m(a, 1), n_(a, 2)), bug: null },
    ],
  },
  "attention-per-head": {
    prompt: "Three versions of attendHeads(qHeads, kHeads, vHeads): scaled dot-product attention in every head, each with its own weights and scale.",
    cases: [
      { call: "attendHeads(worked example heads)", args: [[A_HALF, B_HALF], [K1, B_HALF], [B_HALF, A_HALF]], expected: { kind: "value", value: multiHeadAttention(X, W, CONFIG).heads.map((h) => h.output) }, why: "Each head uses scale 1/√4 and its own softmax." },
      { call: "attendHeads one head [[1,0]] / [[1,0],[0,1]] / [[1],[2]]", args: [[[[1, 0]]], [[[1, 0], [0, 1]]], [[[1], [2]]]], expected: { kind: "value", value: [[[(1 * e(1 / Math.SQRT2) + 2) / (e(1 / Math.SQRT2) + 1)]]] }, why: "Scores [1, 0] × 1/√2, softmax, then mix values 1 and 2." },
    ],
    candidates: [
      { id: "v1", snippet: "attend-heads-v1", run: (a) => attendHeadsV1(ms(a, 0), ms(a, 1), ms(a, 2)), bug: "Scales by 1/√(h·d_k), the packed width, instead of each head's 1/√d_k: scores are too small and the weights too flat." },
      { id: "v2", snippet: "attend-heads-v2", run: (a) => attendHeadsV2(ms(a, 0), ms(a, 1), ms(a, 2)), bug: null },
      { id: "v3", snippet: "attend-heads-v3", run: (a) => attendHeadsV3(ms(a, 0), ms(a, 1), ms(a, 2)), bug: "Computes head 1's weights and reuses them for every head: the heads differ only in their values, not in where they look." },
    ],
  },
  masks: {
    prompt: "Three versions of headMask(n, causal, realTokens): the one mask every head receives. true = may attend.",
    cases: [
      { call: "headMask(3, true, [true, true, true])", args: [3, true, [true, true, true]], expected: { kind: "value", value: [[true, false, false], [true, true, false], [true, true, true]] }, why: "Causal: keys j ≤ i, including the token itself." },
      { call: "headMask(3, false, [true, true, false])", args: [3, false, [true, true, false]], expected: { kind: "value", value: [[true, true, false], [true, true, false], [true, true, false]] }, why: "Padding key 2 is blocked for everyone." },
      { call: "headMask(3, true, [false, true, true])", args: [3, true, [false, true, true]], expected: { kind: "value", value: [[false, false, false], [false, true, false], [false, true, true]] }, why: "Both: row 0 is fully masked." },
    ],
    candidates: [
      { id: "v1", snippet: "head-mask-v1", run: (a) => headMaskV1(n_(a, 0), a[1] as boolean, a[2] as boolean[]), bug: "Combines the masks with OR: a key is allowed if EITHER mask allows it, so future tokens leak through padding and padding through causality." },
      { id: "v2", snippet: "head-mask-v2", run: (a) => headMaskV2(n_(a, 0), a[1] as boolean, a[2] as boolean[]), bug: "Uses j < i, so a token may not attend to itself; with causality the first token has no key at all." },
      { id: "v3", snippet: "head-mask-v3", run: (a) => headMaskV3(n_(a, 0), a[1] as boolean, a[2] as boolean[]), bug: null },
    ],
  },
  positions: {
    prompt: "Three versions of ropeHeads(q, k, v, heads): split the packed Q, K, V into heads and apply RoPE where it belongs.",
    cases: (() => {
      const r = multiHeadAttention(X, W, CONFIG, { position: { method: "rope" } });
      const expected = { q: r.heads.map((h) => h.rotatedQuery), k: r.heads.map((h) => h.rotatedKey), v: r.heads.map((h) => h.value) };
      return [
        { call: "ropeHeads(worked example Q, K, V, 2)", args: [r.projected.query, r.projected.key, r.projected.value, 2], expected: { kind: "value", value: expected }, why: "Each head's Q_i and K_i rotated with its own width d_k = 4; V_i unchanged." },
        { call: "ropeHeads([[1,0],[1,0]] ×3, 1)", args: [[[1, 0], [1, 0]], [[1, 0], [1, 0]], [[1, 0], [1, 0]], 1], expected: { kind: "value", value: { q: [[[1, 0], [Math.cos(1), Math.sin(1)]]], k: [[[1, 0], [Math.cos(1), Math.sin(1)]]], v: [[[1, 0], [1, 0]]] } }, why: "Position 1 turns (1, 0) by 1 radian; values stay." },
      ];
    })(),
    candidates: [
      { id: "v1", snippet: "rope-heads-v1", run: (a) => ropeHeadsV1(m(a, 0), m(a, 1), m(a, 2), n_(a, 3)), bug: "Rotates V too. RoPE should change only which keys a query prefers; rotated values change what is mixed into the output." },
      { id: "v2", snippet: "rope-heads-v2", run: (a) => ropeHeadsV2(m(a, 0), m(a, 1), m(a, 2), n_(a, 3)), bug: "Rotates the packed Q and K before splitting, using frequencies for width h·d_k: head 2's coordinates get the slow frequencies meant for the end of one wide vector, not its own." },
      { id: "v3", snippet: "rope-heads-v3", run: (a) => ropeHeadsV3(m(a, 0), m(a, 1), m(a, 2), n_(a, 3)), bug: null },
    ],
  },
  concatenation: {
    prompt: "Three versions of concat(heads): join the heads' outputs so row i holds head 1's row i, then head 2's, and so on.",
    cases: [
      { call: "concat([[[1,2],[3,4]], [[5,6],[7,8]]])", args: [[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]], expected: { kind: "value", value: [[1, 2, 5, 6], [3, 4, 7, 8]] }, why: "Each token's row: head 1's block, then head 2's." },
      { call: "concat([[[1]], [[2]], [[3]]])", args: [[[[1]], [[2]], [[3]]]], expected: { kind: "value", value: [[1, 2, 3]] }, why: "Three heads of width 1." },
    ],
    candidates: [
      { id: "v1", snippet: "concat-v1", run: (a) => concatV1(ms(a, 0)), bug: "Stacks the heads' rows underneath each other: the result has h·n rows, as if each head were more tokens." },
      { id: "v2", snippet: "concat-v2", run: (a) => concatV2(ms(a, 0)), bug: null },
      { id: "v3", snippet: "concat-v3", run: (a) => concatV3(ms(a, 0)), bug: "Interleaves the heads' columns (h₁c₀, h₂c₀, h₁c₁, …): the right numbers in the wrong order, so W_O's rows no longer line up with the heads." },
    ],
  },
  "output-projection": {
    prompt: "Three versions of outputProjection(concat, wO, bO?): Concat·W_O plus an optional bias b_O with one value per output feature.",
    cases: [
      { call: "outputProjection([[1, 2]], [[1, 0], [0, 1]])", args: [[[1, 2]], [[1, 0], [0, 1]]], expected: { kind: "value", value: [[1, 2]] }, why: "The identity, no bias." },
      { call: "outputProjection([[1, 2], [3, 4]], I₂, [10, 20])", args: [[[1, 2], [3, 4]], [[1, 0], [0, 1]], [10, 20]], expected: { kind: "value", value: [[11, 22], [13, 24]] }, why: "b_O[j] is added to column j of every row." },
    ],
    candidates: [
      { id: "v1", snippet: "output-projection-v1", run: (a) => outputProjectionV1(m(a, 0), m(a, 1), a[2] as number[] | undefined), bug: "Adds b_O[0] to every column instead of b_O[j] to column j." },
      { id: "v2", snippet: "output-projection-v2", run: (a) => outputProjectionV2(m(a, 0), m(a, 1), a[2] as number[] | undefined), bug: "Indexes the bias by ROW (token) instead of by column: token i gets b_O[i] on every feature." },
      { id: "v3", snippet: "output-projection-v3", run: (a) => outputProjectionV3(m(a, 0), m(a, 1), a[2] as number[] | undefined), bug: null },
    ],
  },
  "complete-layer": {
    prompt: "Three versions of the complete layer on the worked example's weights: project, split, attend per head, combine, project with W_O.",
    cases: [
      { call: "multiHead(X, W, 2)", args: [X, W, 2], expected: { kind: "value", value: multiHeadAttention(X, W, CONFIG).output }, why: "The library's result for the worked example." },
      { call: "multiHead(X, W, 1)", args: [X, W, 1], expected: { kind: "value", value: multiHeadAttention(X, W, { dModel: 8, heads: 1 }).output }, why: "One head of width 8." },
    ],
    candidates: [
      { id: "v1", snippet: "multi-head-v1", run: (a) => multiHeadV1(m(a, 0), a[1] as MultiHeadWeights, n_(a, 2)), bug: null },
      { id: "v2", snippet: "multi-head-v2", run: (a) => multiHeadV2(m(a, 0), a[1] as MultiHeadWeights, n_(a, 2)), bug: "Averages the heads instead of concatenating them: the result has width d_v, not h·d_v, so it cannot even be multiplied by W_O correctly, and the heads can no longer be told apart." },
      { id: "v3", snippet: "multi-head-v3", run: (a) => multiHeadV3(m(a, 0), a[1] as MultiHeadWeights, n_(a, 2)), bug: "Concatenates the heads in reverse order: W_O's first rows, learned for head 1, now multiply head 2's numbers." },
    ],
  },
  cost: {
    prompt: "Three versions of parameters(dModel, heads, dK, dV): the learned numbers of one layer, including bq, bk, bv and b_O.",
    cases: [
      { call: "parameters(8, 2, 4, 4)", args: [8, 2, 4, 4], expected: { kind: "value", value: 288 }, why: "192 + 64 + 24 + 8." },
      { call: "parameters(512, 8, 64, 64)", args: [512, 8, 64, 64], expected: { kind: "value", value: 1_050_624 }, why: "The base Transformer's attention layer." },
      { call: "parameters(96, 6, 16, 24)", args: [96, 6, 16, 24], expected: { kind: "value", value: 96 * 6 * 56 + 6 * 24 * 96 + 6 * 56 + 96 }, why: "Explicit widths: W_O is [h·d_v × d_model] = [144 × 96]." },
    ],
    candidates: [
      { id: "v1", snippet: "parameters-v1", run: (a) => parametersV1(n_(a, 0), n_(a, 1), n_(a, 2), n_(a, 3)), bug: "Assumes W_O is d_model × d_model. That holds only when h·d_v = d_model." },
      { id: "v2", snippet: "parameters-v2", run: (a) => parametersV2(n_(a, 0), n_(a, 1), n_(a, 2), n_(a, 3)), bug: null },
      { id: "v3", snippet: "parameters-v3", run: (a) => parametersV3(n_(a, 0), n_(a, 1), n_(a, 2), n_(a, 3)), bug: "Counts the biases as 4·d_model, which is right only when h·d_k = h·d_v = d_model." },
    ],
  },
  "edge-cases": {
    prompt: "Three versions of safeRow(scores, allowed): softmax over the allowed keys that never overflows and returns zero weights and a flag for a fully masked row.",
    cases: [
      { call: "safeRow([0, 2, 1.5], all allowed)", args: [[0, 2, 1.5], [true, true, true]], expected: { kind: "value", value: { weights: soft3(0, 2, 1.5), fullyMasked: false } }, why: "An ordinary row." },
      { call: "safeRow([1000, 999, 998], all allowed)", args: [[1000, 999, 998], [true, true, true]], expected: { kind: "value", value: { weights: soft3(2, 1, 0), fullyMasked: false } }, why: "exp(1000) overflows; subtracting the maximum does not." },
      { call: "safeRow([2, 1], none allowed)", args: [[2, 1], [false, false]], expected: { kind: "value", value: { weights: [0, 0], fullyMasked: true } }, why: "The library's policy for a row with no valid key." },
    ],
    candidates: [
      { id: "v1", snippet: "safe-row-v1", run: (a) => safeRowV1(a[0] as number[], a[1] as boolean[]), bug: "Exponentiates raw scores: exp(1000) = ∞ and ∞/∞ = NaN. A fully masked row gives 0/0 = NaN too." },
      { id: "v2", snippet: "safe-row-v2", run: (a) => safeRowV2(a[0] as number[], a[1] as boolean[]), bug: "Masks with −1e9 instead of excluding the keys: a fully masked row gets equal weights on every (blocked!) key instead of zeros." },
      { id: "v3", snippet: "safe-row-v3", run: (a) => safeRowV3(a[0] as number[], a[1] as boolean[]), bug: null },
    ],
  },
};
