/**
 * Everything that runs in the Self-Attention Implement lessons, per lesson: reference tests of the
 * lib/attention functions, a runner for learner input, and the "find the correct implementation"
 * exercise. Expected values are worked out by hand in each test's `why`. The maths lives in
 * lib/attention; this file only calls it and formats the results.
 */
import { EXAMPLE_WEIGHTS, EXAMPLE_X } from "../../content/self-attention/example-data";
import { aggregateValues, valueContributions, weightedSum } from "../attention/aggregation";
import { attentionCost } from "../attention/complexity";
import { applyAttentionMask, combineMasks, createCausalMask, createPaddingMask, findFullyMaskedRows, maskToBias } from "../attention/masks";
import { matrixMultiply, transposeMatrix } from "../attention/matrix";
import { createQueryKeyValue, linearProjection } from "../attention/projection";
import { resolveAttentionMask, scaledDotProductAttention } from "../attention/scaled-dot-product";
import { calculateAttentionScores, defaultAttentionScale, multiplyScores, scaleAttentionScores } from "../attention/scores";
import { addPositions, applyRotaryPositions, selfAttention, selfAttentionWithPositions } from "../attention/self-attention";
import { softmax, softmaxRows, softmaxWorking } from "../attention/softmax";
import type { PositionOption } from "../attention/types";
import { assertDimension, assertMatrix, assertMatrixShape, assertSequenceLength } from "../attention/validate";
import type { CandidateExercise, CourseTest, RunnerSpec } from "../course/course-tests";
import { applyRoPE } from "../positional/rope";
import {
  attentionV1,
  attentionV2,
  attentionV3,
  causalV1,
  causalV2,
  causalV3,
  maskedRowV1,
  maskedRowV2,
  maskedRowV3,
  matmulV1,
  matmulV2,
  matmulV3,
  paddingMaskV1,
  paddingMaskV2,
  paddingMaskV3,
  projectionV1,
  projectionV2,
  projectionV3,
  qkvV1,
  qkvV2,
  qkvV3,
  ropeAttentionV1,
  ropeAttentionV2,
  ropeAttentionV3,
  scaleV1,
  scaleV2,
  scaleV3,
  scoresV1,
  scoresV2,
  scoresV3,
  selfAttentionV1,
  selfAttentionV2,
  selfAttentionV3,
  shapeV1,
  shapeV2,
  shapeV3,
  softmaxV1,
  softmaxV2,
  softmaxV3,
  transposeV1,
  transposeV2,
  transposeV3,
  weightedSumV1,
  weightedSumV2,
  weightedSumV3,
} from "./candidates";
import { flags, matrix, num, parseFlags, parseMatrix, parseRow, parseWhole, refused, row, shape } from "./runtime";

/** Lessons with code, tests and an exercise, in course order. */
export const COURSE_LESSON_IDS = [
  "data-types",
  "transpose",
  "matrix-multiply",
  "linear-projection",
  "query-key-value",
  "attention-scores",
  "scaling",
  "softmax",
  "causal-mask",
  "padding-mask",
  "weighted-sum",
  "scaled-dot-product",
  "self-attention",
  "positions",
  "edge-cases",
] as const;
export type CourseLessonId = (typeof COURSE_LESSON_IDS)[number];

// ── Shared example values (the lesson's worked example) ─────────────────────

type Rows = readonly (readonly number[])[];
const X = EXAMPLE_X;
const W = EXAMPLE_WEIGHTS;
/** Q, K, V of the worked example, worked out by hand (row 1 of X is [0, 2, 0], so its rows are 2 × row 1 of W). */
const Q: Rows = [
  [1, 1, 1, 1],
  [-2, 0, 2, 0],
  [0, 0, 2, 1],
];
const K: Rows = [
  [-1, -1, 1, 1],
  [2, 0, 2, 0],
  [1, -1, 2, 1],
];
const V: Rows = [
  [0, 3],
  [4, 2],
  [2, 3],
];
/** S = QKᵀ by hand: e.g. S[0][1] = [1,1,1,1]·[2,0,2,0] = 4. */
const S: Rows = [
  [0, 4, 3],
  [4, 0, 2],
  [3, 4, 5],
];
const e = Math.exp;
/** softmax of [a, b, c] written out: exp(x) / Σ exp. */
const soft3 = (a: number, b: number, c: number) => {
  const total = e(a) + e(b) + e(c);
  return [e(a) / total, e(b) / total, e(c) / total];
};
/** Row 0 of A: softmax of the scaled scores [0, 2, 1.5]. */
const A0 = soft3(0, 2, 1.5);
const ALL_ALLOWED = [
  [true, true, true],
  [true, true, true],
  [true, true, true],
];
/** −∞ as the text “−∞”: the shared checker compares numbers by their difference, which is NaN for −∞ − (−∞). */
const showInfinity = (rows: Rows) => rows.map((r) => r.map((value) => (value === -Infinity ? "−∞" : value)));
const CAUSAL3 = [
  [true, false, false],
  [true, true, false],
  [true, true, true],
];

// ── Reference tests ──────────────────────────────────────────────────────────

export const COURSE_TESTS: Readonly<Record<CourseLessonId, readonly CourseTest[]>> = {
  "data-types": [
    { call: "assertMatrixShape([[1,2,3],[4,5,6]], \"X\")", expected: { kind: "value", value: { rows: 2, columns: 3 } }, why: "Two rows of three numbers: shape [2, 3].", run: () => assertMatrixShape([[1, 2, 3], [4, 5, 6]], "X") },
    { call: "assertMatrix(X, \"X\")", expected: { kind: "value", value: { rows: 3, columns: 3 } }, why: "The worked example's X: three tokens, d_model = 3.", run: () => assertMatrix(X, "X") },
    { call: "assertMatrixShape([[1, -Infinity]], \"S\")", expected: { kind: "value", value: { rows: 1, columns: 2 } }, why: "The shape check reads only the shape; −∞ is a value, checked separately.", run: () => assertMatrixShape([[1, -Infinity]], "S") },
    { call: "assertMatrixShape([], \"X\")", expected: { kind: "throws", problem: "empty-matrix" }, why: "A matrix needs at least one row.", run: () => assertMatrixShape([], "X") },
    { call: "assertMatrixShape([[]], \"X\")", expected: { kind: "throws", problem: "empty-matrix" }, why: "…and at least one column.", run: () => assertMatrixShape([[]], "X") },
    { call: "assertMatrixShape([[1,2],[3]], \"X\")", expected: { kind: "throws", problem: "ragged-matrix" }, why: "Every row must have the same length, or the shape is not defined.", run: () => assertMatrixShape([[1, 2], [3]], "X") },
    { call: "assertMatrix([[1, NaN]], \"X\")", expected: { kind: "throws", problem: "non-finite" }, why: "NaN would spread through every product it touches.", run: () => assertMatrix([[1, Number.NaN]], "X") },
    { call: "assertMatrix([[Infinity]], \"X\")", expected: { kind: "throws", problem: "non-finite" }, why: "Inputs must be finite; only the mask may create −∞.", run: () => assertMatrix([[Infinity]], "X") },
    { call: "assertSequenceLength(513)", expected: { kind: "throws", problem: "too-long" }, why: "512 positions is this library's educational limit, not a Transformer limit.", run: () => assertSequenceLength(513) },
    { call: "assertDimension(0, \"d_k\")", expected: { kind: "throws", problem: "invalid-dimension" }, why: "A width of 0 has no numbers to compare.", run: () => assertDimension(0, "d_k") },
    { call: "resolveAttentionMask({}, 1, 2)", expected: { kind: "value", value: [[true, true]] }, why: "No mask given: true everywhere, because true means “may attend”.", run: () => resolveAttentionMask({}, 1, 2) },
  ],
  transpose: [
    { call: "transposeMatrix([[1,2,3],[4,5,6]])", expected: { kind: "value", value: [[1, 4], [2, 5], [3, 6]] }, why: "Row 0 [1, 2, 3] becomes column 0. Shape [2, 3] → [3, 2].", run: () => transposeMatrix([[1, 2, 3], [4, 5, 6]]) },
    { call: "transposeMatrix([[1,2],[3,4]])", expected: { kind: "value", value: [[1, 3], [2, 4]] }, why: "Square: the diagonal stays, the other entries swap.", run: () => transposeMatrix([[1, 2], [3, 4]]) },
    { call: "transposeMatrix([[1,2,3]])", expected: { kind: "value", value: [[1], [2], [3]] }, why: "A row vector [1 × 3] becomes a column vector [3 × 1].", run: () => transposeMatrix([[1, 2, 3]]) },
    { call: "transposeMatrix([[7]])", expected: { kind: "value", value: [[7]] }, why: "A single number is its own transpose.", run: () => transposeMatrix([[7]]) },
    { call: "transposeMatrix(K)", expected: { kind: "value", value: [[-1, 2, 1], [-1, 0, -1], [1, 2, 2], [1, 0, 1]] }, why: "The worked example's Kᵀ: column j is key j.", run: () => transposeMatrix(K) },
    { call: "transposeMatrix(transposeMatrix(X))", expected: { kind: "value", value: [[1, 0, 1], [0, 2, 0], [1, 1, 0]] }, why: "Transposing twice gives the original matrix back.", run: () => transposeMatrix(transposeMatrix(X)) },
    { call: "transposeMatrix([])", expected: { kind: "throws", problem: "empty-matrix" }, why: "Nothing to transpose.", run: () => transposeMatrix([]) },
    { call: "transposeMatrix([[1,2],[3]])", expected: { kind: "throws", problem: "ragged-matrix" }, why: "Column 1 would have a hole in row 1.", run: () => transposeMatrix([[1, 2], [3]]) },
    { call: "transposeMatrix([[NaN]])", expected: { kind: "throws", problem: "non-finite" }, why: "Inputs are checked before anything is built.", run: () => transposeMatrix([[Number.NaN]]) },
  ],
  "matrix-multiply": [
    { call: "matrixMultiply([[1,2,3],[4,5,6]], [[7,8],[9,10],[11,12]])", expected: { kind: "value", value: [[58, 64], [139, 154]] }, why: "[1,2,3]·[7,9,11] = 7 + 18 + 33 = 58; [4,5,6]·[8,10,12] = 32 + 50 + 72 = 154.", run: () => matrixMultiply([[1, 2, 3], [4, 5, 6]], [[7, 8], [9, 10], [11, 12]]) },
    { call: "matrixMultiply([[1,2]], [[3],[4]])", expected: { kind: "value", value: [[11]] }, why: "[1 × 2] · [2 × 1] → [1 × 1]: 1·3 + 2·4 = 11.", run: () => matrixMultiply([[1, 2]], [[3], [4]]) },
    { call: "matrixMultiply(X, Wq)", expected: { kind: "value", value: Q }, why: "The worked example's queries: [3 × 3] · [3 × 4] → [3 × 4].", run: () => matrixMultiply(X, W.wq) },
    { call: "matrixMultiply([[0,1],[1,0]], [[1,2],[3,4]])", expected: { kind: "value", value: [[3, 4], [1, 2]] }, why: "Row 0 [0, 1] picks row 1 of B; row 1 [1, 0] picks row 0: the rows swap.", run: () => matrixMultiply([[0, 1], [1, 0]], [[1, 2], [3, 4]]) },
    { call: "matrixMultiply([[1,2],[3,4]], [[0,1],[1,0]])", expected: { kind: "value", value: [[2, 1], [4, 3]] }, why: "In the other order the columns swap instead: A·B ≠ B·A.", run: () => matrixMultiply([[1, 2], [3, 4]], [[0, 1], [1, 0]]) },
    { call: "matrixMultiply([[1,2,3]], [[1],[2]])", expected: { kind: "throws", problem: "shape-mismatch" }, why: "[1 × 3] · [2 × 1]: inner sizes 3 and 2 differ.", run: () => matrixMultiply([[1, 2, 3]], [[1], [2]]) },
    { call: "matrixMultiply([[1e200]], [[1e200]])", expected: { kind: "throws", problem: "non-finite" }, why: "1e400 overflows to ∞; the product is refused rather than returned.", run: () => matrixMultiply([[1e200]], [[1e200]]) },
    { call: "matrixMultiply([[1]], [[1,2],[3]])", expected: { kind: "throws", problem: "ragged-matrix" }, why: "The right matrix has rows of different lengths.", run: () => matrixMultiply([[1]], [[1, 2], [3]]) },
    { call: "matrixMultiply([], [[1]])", expected: { kind: "throws", problem: "empty-matrix" }, why: "An empty matrix has no shape.", run: () => matrixMultiply([], [[1]]) },
  ],
  "linear-projection": [
    { call: "linearProjection([[1,2],[3,0]], [[1,0,2],[0,1,-1]])", expected: { kind: "value", value: [[1, 2, 0], [3, 0, 6]] }, why: "[1,2]·W = 1·[1,0,2] + 2·[0,1,−1] = [1, 2, 0]; [3,0]·W = [3, 0, 6].", run: () => linearProjection([[1, 2], [3, 0]], [[1, 0, 2], [0, 1, -1]]) },
    { call: "linearProjection([[1],[2]], [[1,1]], [10,-10])", expected: { kind: "value", value: [[11, -9], [12, -8]] }, why: "The bias [10, −10] is added to every row.", run: () => linearProjection([[1], [2]], [[1, 1]], [10, -10]) },
    { call: "linearProjection(X, Wv)", expected: { kind: "value", value: V }, why: "The worked example's values: [3 × 3] · [3 × 2] → [3 × 2].", run: () => linearProjection(X, W.wv) },
    { call: "linearProjection(X, Wv, [0, 0])", expected: { kind: "value", value: V }, why: "A zero bias changes nothing.", run: () => linearProjection(X, W.wv, [0, 0]) },
    { call: "linearProjection([[1,0,1]], Wq)", expected: { kind: "value", value: [[1, 1, 1, 1]] }, why: "One token: row 0 of Wq plus row 2 of Wq.", run: () => linearProjection([[1, 0, 1]], W.wq) },
    { call: "linearProjection([[1]], [[1,1]], [1])", expected: { kind: "throws", problem: "shape-mismatch" }, why: "The bias needs one value per output column (2).", run: () => linearProjection([[1]], [[1, 1]], [1]) },
    { call: "linearProjection([[1]], [[1,1]], [])", expected: { kind: "throws", problem: "empty-vector" }, why: "An empty bias is not a bias.", run: () => linearProjection([[1]], [[1, 1]], []) },
    { call: "linearProjection([[1]], [[1,1]], [1, NaN])", expected: { kind: "throws", problem: "non-finite" }, why: "A NaN bias would make a whole column NaN.", run: () => linearProjection([[1]], [[1, 1]], [1, Number.NaN]) },
    { call: "linearProjection([[1,2,3]], [[1],[1]])", expected: { kind: "throws", problem: "shape-mismatch" }, why: "W needs one row per input column (3), not 2.", run: () => linearProjection([[1, 2, 3]], [[1], [1]]) },
  ],
  "query-key-value": [
    { call: "createQueryKeyValue(X, W).query", expected: { kind: "value", value: Q }, why: "X·Wq. Row t₁ = 2 × row 1 of Wq = [−2, 0, 2, 0].", run: () => createQueryKeyValue(X, W).query },
    { call: "createQueryKeyValue(X, W).key", expected: { kind: "value", value: K }, why: "X·Wk. Row t₀ = row 0 + row 2 of Wk = [−1, −1, 1, 1].", run: () => createQueryKeyValue(X, W).key },
    { call: "createQueryKeyValue(X, W).value", expected: { kind: "value", value: V }, why: "X·Wv, with only 2 columns: dᵥ = 2.", run: () => createQueryKeyValue(X, W).value },
    { call: "widths of Q, K, V", expected: { kind: "value", value: [4, 4, 2] }, why: "dₖ = 4 for queries and keys; dᵥ = 2 is independent.", run: () => { const r = createQueryKeyValue(X, W); return [r.query[0]?.length, r.key[0]?.length, r.value[0]?.length]; } },
    { call: "createQueryKeyValue([[1,0]], { …identity, bk: [5,5] }).key", expected: { kind: "value", value: [[6, 5]] }, why: "Only the key bias is set, so only K changes.", run: () => createQueryKeyValue([[1, 0]], { wq: [[1, 0], [0, 1]], wk: [[1, 0], [0, 1]], wv: [[1, 0], [0, 1]], bk: [5, 5] }).key },
    { call: "createQueryKeyValue(X, { wq: Wq, wk: Wq, wv: Wv }).key", expected: { kind: "value", value: Q }, why: "With Wk = Wq the keys equal the queries: separate matrices are what make them differ.", run: () => createQueryKeyValue(X, { wq: W.wq, wk: W.wq, wv: W.wv }).key },
    { call: "createQueryKeyValue([[1]], { wq: [[1,2]], wk: [[1,2,3]], wv: [[1]] })", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Queries (width 2) and keys (width 3) could never be compared.", run: () => createQueryKeyValue([[1]], { wq: [[1, 2]], wk: [[1, 2, 3]], wv: [[1]] }) },
    { call: "createQueryKeyValue(513 tokens, …)", expected: { kind: "throws", problem: "too-long" }, why: "Checked before any multiplication.", run: () => createQueryKeyValue(Array.from({ length: 513 }, () => [1]), { wq: [[1]], wk: [[1]], wv: [[1]] }) },
    { call: "createQueryKeyValue([[NaN]], …)", expected: { kind: "throws", problem: "non-finite" }, why: "Inputs must be finite numbers.", run: () => createQueryKeyValue([[Number.NaN]], { wq: [[1]], wk: [[1]], wv: [[1]] }) },
  ],
  "attention-scores": [
    { call: "calculateAttentionScores(Q, K)", expected: { kind: "value", value: S }, why: "S[0][1] = [1,1,1,1]·[2,0,2,0] = 4; S[2][2] = [0,0,2,1]·[1,−1,2,1] = 5.", run: () => calculateAttentionScores(Q, K) },
    { call: "S[1][2] and S[2][1]", expected: { kind: "value", value: [2, 4] }, why: "q₁·k₂ = 2 but q₂·k₁ = 4: separate projections make S asymmetric.", run: () => { const s = calculateAttentionScores(Q, K); return [s[1]?.[2], s[2]?.[1]]; } },
    { call: "calculateAttentionScores(Q, Q)", expected: { kind: "value", value: [[4, 0, 3], [0, 8, 4], [3, 4, 5]] }, why: "With keys equal to queries, S = QQᵀ is symmetric.", run: () => calculateAttentionScores(Q, Q) },
    { call: "calculateAttentionScores([[3,4]], [[1,2]])", expected: { kind: "value", value: [[11]] }, why: "One query, one key: 3·1 + 4·2 = 11.", run: () => calculateAttentionScores([[3, 4]], [[1, 2]]) },
    { call: "calculateAttentionScores([[1,0],[0,1]], [[1,1],[2,0],[0,-1]])", expected: { kind: "value", value: [[1, 2, 0], [1, 0, -1]] }, why: "2 queries, 3 keys: S is [2 × 3]; scores can be negative.", run: () => calculateAttentionScores([[1, 0], [0, 1]], [[1, 1], [2, 0], [0, -1]]) },
    { call: "calculateAttentionScores([[1,2]], [[1,2,3]])", expected: { kind: "throws", problem: "shape-mismatch" }, why: "A width-2 query cannot be dotted with a width-3 key.", run: () => calculateAttentionScores([[1, 2]], [[1, 2, 3]]) },
    { call: "calculateAttentionScores([], K)", expected: { kind: "throws", problem: "empty-matrix" }, why: "No queries.", run: () => calculateAttentionScores([], K) },
    { call: "calculateAttentionScores([[NaN, 0]], [[1, 0]])", expected: { kind: "throws", problem: "non-finite" }, why: "A NaN query would make its whole row NaN.", run: () => calculateAttentionScores([[Number.NaN, 0]], [[1, 0]]) },
  ],
  scaling: [
    { call: "defaultAttentionScale(4)", expected: { kind: "value", value: 0.5 }, why: "1/√4 = 1/2.", run: () => defaultAttentionScale(4) },
    { call: "defaultAttentionScale(64)", expected: { kind: "value", value: 0.125 }, why: "1/√64 = 1/8, the original Transformer's per-head value.", run: () => defaultAttentionScale(64) },
    { call: "scaleAttentionScores(S, 4)", expected: { kind: "value", value: [[0, 2, 1.5], [2, 0, 1], [1.5, 2, 2.5]] }, why: "Every score halved.", run: () => scaleAttentionScores(S, 4) },
    { call: "multiplyScores([[2, -4]], 0.25)", expected: { kind: "value", value: [[0.5, -1]] }, why: "An explicit multiplier: the scale multiplies, it does not divide.", run: () => multiplyScores([[2, -4]], 0.25) },
    { call: "multiplyScores(S, 1)", expected: { kind: "value", value: S }, why: "scale = 1 is unscaled dot-product attention.", run: () => multiplyScores(S, 1) },
    { call: "scaleAttentionScores(S, 3) equals multiplyScores(S, 1/√3)", expected: { kind: "value", value: true }, why: "One code path, so the default and an explicit 1/√dₖ agree bit for bit.", run: () => JSON.stringify(scaleAttentionScores(S, 3)) === JSON.stringify(multiplyScores(S, 1 / Math.sqrt(3))) },
    { call: "multiplyScores(S, 0)", expected: { kind: "throws", problem: "invalid-scale" }, why: "A zero scale would make every weight equal, silently.", run: () => multiplyScores(S, 0) },
    { call: "multiplyScores(S, -1)", expected: { kind: "throws", problem: "invalid-scale" }, why: "A negative scale would reverse the ranking of keys.", run: () => multiplyScores(S, -1) },
    { call: "multiplyScores(S, NaN)", expected: { kind: "throws", problem: "invalid-scale" }, why: "Not a number.", run: () => multiplyScores(S, Number.NaN) },
    { call: "defaultAttentionScale(0)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "dₖ is at least 1.", run: () => defaultAttentionScale(0) },
    { call: "multiplyScores([[1e300]], 1e10)", expected: { kind: "throws", problem: "non-finite" }, why: "The product overflows to ∞.", run: () => multiplyScores([[1e300]], 1e10) },
  ],
  softmax: [
    { call: "softmax([0, 2, 1.5])", expected: { kind: "value", value: A0, display: "[e⁰, e², e^1.5] / (e⁰ + e² + e^1.5) ≈ [0.0777, 0.5741, 0.3482]" }, why: "Row t₀ of the worked example's scaled scores.", run: () => softmax([0, 2, 1.5]) },
    { call: "softmax([2, 2])", expected: { kind: "value", value: [0.5, 0.5] }, why: "Equal scores, equal weights.", run: () => softmax([2, 2]) },
    { call: "softmax([5])", expected: { kind: "value", value: [1] }, why: "A single score gets all the weight.", run: () => softmax([5]) },
    { call: "softmax([1000, 999])", expected: { kind: "value", value: [1 / (1 + e(-1)), e(-1) / (1 + e(-1))], display: "[1/(1+e⁻¹), e⁻¹/(1+e⁻¹)] ≈ [0.7311, 0.2689]" }, why: "exp(1000) is ∞, but after subtracting 1000 the exponents are 0 and −1.", run: () => softmax([1000, 999]) },
    { call: "softmax([-1000, -1001])", expected: { kind: "value", value: [1 / (1 + e(-1)), e(-1) / (1 + e(-1))], display: "≈ [0.7311, 0.2689]" }, why: "exp(−1000) underflows to 0; subtracting −1000 keeps it at e⁰ = 1.", run: () => softmax([-1000, -1001]) },
    { call: "softmax([1, -Infinity, 1])", expected: { kind: "value", value: [0.5, 0, 0.5] }, why: "−∞ marks a masked entry: exp(−∞) = 0.", run: () => softmax([1, -Infinity, 1]) },
    { call: "softmaxWorking([1, 3]).shifted", expected: { kind: "value", value: [-2, 0] }, why: "The maximum (3) is subtracted from every score.", run: () => softmaxWorking([1, 3]).shifted },
    { call: "softmaxRows([[0, 0], [0, Math.log(3)]])", expected: { kind: "value", value: [[0.5, 0.5], [0.25, 0.75]] }, why: "Each row on its own: e^(ln 3) = 3, so the second row is 1/4 and 3/4.", run: () => softmaxRows([[0, 0], [0, Math.log(3)]]) },
    { call: "softmax([])", expected: { kind: "throws", problem: "empty-vector" }, why: "No scores to normalize.", run: () => softmax([]) },
    { call: "softmax([-Infinity, -Infinity])", expected: { kind: "throws", problem: "fully-masked" }, why: "Every exponential is 0, so 0/0: the attention code handles such rows before calling softmax.", run: () => softmax([-Infinity, -Infinity]) },
    { call: "softmax([1, NaN])", expected: { kind: "throws", problem: "non-finite" }, why: "NaN is never a valid score.", run: () => softmax([1, Number.NaN]) },
    { call: "softmax([1, Infinity])", expected: { kind: "throws", problem: "non-finite" }, why: "+∞ − ∞ would be NaN.", run: () => softmax([1, Infinity]) },
  ],
  "causal-mask": [
    { call: "createCausalMask(1)", expected: { kind: "value", value: [[true]] }, why: "One token attends to itself.", run: () => createCausalMask(1) },
    { call: "createCausalMask(3)", expected: { kind: "value", value: CAUSAL3 }, why: "allowed[i][j] = j ≤ i: lower triangle including the diagonal.", run: () => createCausalMask(3) },
    { call: "every diagonal entry of createCausalMask(8)", expected: { kind: "value", value: true }, why: "Each token may always attend to itself.", run: () => createCausalMask(8).every((r, i) => r[i] === true) },
    { call: "allowed cells in createCausalMask(6)", expected: { kind: "value", value: 21 }, why: "1 + 2 + … + 6 = 21 of 36.", run: () => createCausalMask(6).flat().filter(Boolean).length },
    { call: "applyAttentionMask([[1,2],[3,4]], createCausalMask(2))", expected: { kind: "value", value: [[1, "−∞"], [3, 4]] }, why: "The future key of query 0 becomes −∞ before softmax.", run: () => showInfinity(applyAttentionMask([[1, 2], [3, 4]], createCausalMask(2))) },
    { call: "maskToBias(createCausalMask(2))", expected: { kind: "value", value: [[0, "−∞"], [0, 0]] }, why: "The additive form M: 0 where allowed, −∞ where blocked.", run: () => showInfinity(maskToBias(createCausalMask(2))) },
    { call: "createCausalMask(0)", expected: { kind: "throws", problem: "too-long" }, why: "A sequence has at least one position.", run: () => createCausalMask(0) },
    { call: "createCausalMask(2.5)", expected: { kind: "throws", problem: "too-long" }, why: "Positions are whole numbers.", run: () => createCausalMask(2.5) },
    { call: "applyAttentionMask([[1, 2]], [[true]])", expected: { kind: "throws", problem: "invalid-mask" }, why: "The mask must have one entry per key.", run: () => applyAttentionMask([[1, 2]], [[true]]) },
  ],
  "padding-mask": [
    { call: "createPaddingMask([true, true, false], 2)", expected: { kind: "value", value: [[true, true, false], [true, true, false]] }, why: "Key 2 is padding: blocked for every query.", run: () => createPaddingMask([true, true, false], 2) },
    { call: "combineMasks(createCausalMask(3), createPaddingMask([false,true,true], 3))", expected: { kind: "value", value: [[false, false, false], [false, true, false], [false, true, true]] }, why: "AND: a key is allowed only if both masks allow it.", run: () => combineMasks(createCausalMask(3), createPaddingMask([false, true, true], 3)) },
    { call: "findFullyMaskedRows(that mask)", expected: { kind: "value", value: [true, false, false] }, why: "Left padding plus causal: query 0 may see only key 0, which is padding.", run: () => findFullyMaskedRows(combineMasks(createCausalMask(3), createPaddingMask([false, true, true], 3))) },
    { call: "resolveAttentionMask({ causal: true, keyPadding: [true,true,false] }, 3, 3)", expected: { kind: "value", value: [[true, false, false], [true, true, false], [true, true, false]] }, why: "The options combined into the one mask that is applied.", run: () => resolveAttentionMask({ causal: true, keyPadding: [true, true, false] }, 3, 3) },
    { call: "createPaddingMask([true, 1], 2)", expected: { kind: "throws", problem: "invalid-mask" }, why: "Only true and false: 1 is not this library's convention.", run: () => createPaddingMask([true, 1 as unknown as boolean], 2) },
    { call: "combineMasks(createCausalMask(2), createCausalMask(3))", expected: { kind: "throws", problem: "invalid-mask" }, why: "Masks of different shapes cannot be combined.", run: () => combineMasks(createCausalMask(2), createCausalMask(3)) },
    { call: "combineMasks()", expected: { kind: "throws", problem: "invalid-mask" }, why: "Nothing to combine.", run: () => combineMasks() },
    { call: "resolveAttentionMask({ causal: true }, 2, 3)", expected: { kind: "throws", problem: "invalid-mask" }, why: "A causal mask needs as many queries as keys.", run: () => resolveAttentionMask({ causal: true }, 2, 3) },
    { call: "resolveAttentionMask({ keyPadding: [true] }, 2, 2)", expected: { kind: "throws", problem: "invalid-mask" }, why: "One padding flag per key.", run: () => resolveAttentionMask({ keyPadding: [true] }, 2, 2) },
  ],
  "weighted-sum": [
    { call: "weightedSum([0.5, 0.25, 0.25], V)", expected: { kind: "value", value: [1.5, 2.75] }, why: "0.5·[0,3] + 0.25·[4,2] + 0.25·[2,3] = [0, 1.5] + [1, 0.5] + [0.5, 0.75].", run: () => weightedSum([0.5, 0.25, 0.25], V) },
    { call: "weightedSum([0, 1, 0], V)", expected: { kind: "value", value: [4, 2] }, why: "All the weight on key 1: its value, copied.", run: () => weightedSum([0, 1, 0], V) },
    { call: "weightedSum([0, 0, 0], V)", expected: { kind: "value", value: [0, 0] }, why: "All-zero weights (a fully masked query) give a zero output.", run: () => weightedSum([0, 0, 0], V) },
    { call: "valueContributions([0.5, 0.25, 0.25], V)", expected: { kind: "value", value: [[0, 1.5], [1, 0.5], [0.5, 0.75]] }, why: "Each wⱼ · vⱼ before they are added up.", run: () => valueContributions([0.5, 0.25, 0.25], V) },
    { call: "aggregateValues([[1,0,0],[0.5,0.5,0]], V)", expected: { kind: "value", value: [[0, 3], [2, 2.5]] }, why: "O = A·V: row 0 copies v₀; row 1 averages v₀ and v₁.", run: () => aggregateValues([[1, 0, 0], [0.5, 0.5, 0]], V) },
    { call: "aggregateValues(A, V) equals matrixMultiply(A, V)", expected: { kind: "value", value: true }, why: "The weighted sums are exactly the matrix product A·V.", run: () => JSON.stringify(aggregateValues([[0.2, 0.3, 0.5]], V)) === JSON.stringify(matrixMultiply([[0.2, 0.3, 0.5]], V)) },
    { call: "weightedSum([0.5, 0.5], V)", expected: { kind: "throws", problem: "shape-mismatch" }, why: "One weight per value row: 2 weights, 3 values.", run: () => weightedSum([0.5, 0.5], V) },
    { call: "weightedSum([], V)", expected: { kind: "throws", problem: "empty-vector" }, why: "No weights.", run: () => weightedSum([], V) },
    { call: "weightedSum([NaN, 0, 1], V)", expected: { kind: "throws", problem: "non-finite" }, why: "A NaN weight would poison the output.", run: () => weightedSum([Number.NaN, 0, 1], V) },
  ],
  "scaled-dot-product": [
    { call: "scaledDotProductAttention(Q, K, V).weights[0]", expected: { kind: "value", value: A0, display: "softmax([0, 2, 1.5]) ≈ [0.0777, 0.5741, 0.3482]" }, why: "Scores [0, 4, 3] scaled by 1/√4.", run: () => scaledDotProductAttention(Q, K, V).weights[0] },
    { call: "scaledDotProductAttention(Q, K, V).output[0]", expected: { kind: "value", value: [4 * (A0[1] ?? 0) + 2 * (A0[2] ?? 0), 3 * (A0[0] ?? 0) + 2 * (A0[1] ?? 0) + 3 * (A0[2] ?? 0)], display: "a₀·[0,3] + a₁·[4,2] + a₂·[2,3] ≈ [2.9928, 2.4259]" }, why: "The weighted sum of the value rows.", run: () => scaledDotProductAttention(Q, K, V).output[0] },
    { call: "… { causal: true }).output[0]", expected: { kind: "value", value: [0, 3] }, why: "Query 0 may only see key 0: weight 1, output v₀ = [0, 3].", run: () => scaledDotProductAttention(Q, K, V, { causal: true }).output[0] },
    { call: "… { causal: true }).weights[1]", expected: { kind: "value", value: [1 / (1 + e(-2)), e(-2) / (1 + e(-2)), 0], display: "[1/(1+e⁻²), e⁻²/(1+e⁻²), 0] ≈ [0.8808, 0.1192, 0]" }, why: "Scaled scores [2, 0, −∞]: renormalized over the two allowed keys.", run: () => scaledDotProductAttention(Q, K, V, { causal: true }).weights[1] },
    { call: "… { scale: 1 }).scaledScores", expected: { kind: "value", value: S }, why: "scale is a multiplier on QKᵀ; 1 leaves the scores unchanged.", run: () => scaledDotProductAttention(Q, K, V, { scale: 1 }).scaledScores },
    { call: "scaledDotProductAttention([[2,-1]], [[0.5,3]], [[7,8,9]]).output", expected: { kind: "value", value: [[7, 8, 9]] }, why: "One token: weight 1 on itself, so the output is its value.", run: () => scaledDotProductAttention([[2, -1]], [[0.5, 3]], [[7, 8, 9]]).output },
    { call: "shape of 2 queries × 5 keys, dᵥ = 3", expected: { kind: "value", value: { nQueries: 2, nKeys: 5, dK: 1, dV: 3 } }, why: "n_q may differ from n_k: the shape of cross-attention.", run: () => scaledDotProductAttention([[1], [2]], [[1], [0], [1], [0], [1]], [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [0, 0, 0]]).shape },
    { call: "scaledDotProductAttention(Q, K, V.slice(0, 2))", expected: { kind: "throws", problem: "shape-mismatch" }, why: "V needs one row per key (3).", run: () => scaledDotProductAttention(Q, K, V.slice(0, 2)) },
    { call: "scaledDotProductAttention([[1,0]], K2, V, { causal: true })", expected: { kind: "throws", problem: "invalid-mask" }, why: "A causal mask needs as many queries as keys.", run: () => scaledDotProductAttention([[1, 0]], [[1, 0], [0, 1], [1, 1]], V, { causal: true }) },
    { call: "scaledDotProductAttention(Q, K, V, { scale: 0 })", expected: { kind: "throws", problem: "invalid-scale" }, why: "The scale must be a finite number above 0.", run: () => scaledDotProductAttention(Q, K, V, { scale: 0 }) },
  ],
  "self-attention": [
    { call: "selfAttention(X, W).query", expected: { kind: "value", value: Q }, why: "Q is made from X inside the function.", run: () => selfAttention(X, W).query },
    { call: "selfAttention(X, W).scores", expected: { kind: "value", value: S }, why: "Then every query is compared with every key.", run: () => selfAttention(X, W).scores },
    { call: "selfAttention(X, W, { causal: true }).output[0]", expected: { kind: "value", value: [0, 3] }, why: "The first token copies its own value under a causal mask.", run: () => selfAttention(X, W, { causal: true }).output[0] },
    { call: "selfAttention(X, W).output equals SDPA(XWq, XWk, XWv).output", expected: { kind: "value", value: true }, why: "Self-attention is scaled dot-product attention on three projections of the same X.", run: () => JSON.stringify(selfAttention(X, W).output) === JSON.stringify(scaledDotProductAttention(Q, K, V).output) },
    { call: "selfAttention([[1,0,1]], W).output", expected: { kind: "value", value: [[0, 3]] }, why: "One token: its value [1,0,1]·Wv = [0, 3].", run: () => selfAttention([[1, 0, 1]], W).output },
    { call: "selfAttention(X, { …W, bv: [1, 1] }).output[0]", expected: { kind: "value", value: [1, 4], display: "row t₀ of the causal output plus the bias: [0, 3] + [1, 1]" }, why: "A value bias shifts every value row, and so every weighted average, by the same amount.", run: () => selfAttention(X, { ...W, bv: [1, 1] }, { causal: true }).output[0] },
    { call: "selfAttention(X, W, { keyPadding: [true, true, false] }).weights[0][2]", expected: { kind: "value", value: 0 }, why: "The padding key gets weight 0 for every query.", run: () => selfAttention(X, W, { keyPadding: [true, true, false] }).weights[0]?.[2] },
    { call: "selfAttention(X, { wq: Wq, wk: Wv, wv: Wv })", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Wq gives width 4, Wk width 2: queries and keys could not be compared.", run: () => selfAttention(X, { wq: W.wq, wk: W.wv, wv: W.wv }) },
    { call: "selfAttention([[1,2],[3]], …)", expected: { kind: "throws", problem: "ragged-matrix" }, why: "X must be rectangular.", run: () => selfAttention([[1, 2], [3]], { wq: [[1], [1]], wk: [[1], [1]], wv: [[1], [1]] }) },
    { call: "selfAttention(513 tokens, …)", expected: { kind: "throws", problem: "too-long" }, why: "Checked before any matrix is built.", run: () => selfAttention(Array.from({ length: 513 }, () => [1]), { wq: [[1]], wk: [[1]], wv: [[1]] }) },
  ],
  positions: [
    { call: "addPositions([[0,0],[0,0]], { method: \"sinusoidal\" }).input", expected: { kind: "value", value: [[0, 1], [Math.sin(1), Math.cos(1)]], display: "[[sin 0, cos 0], [sin 1, cos 1]]" }, why: "d = 2: position p adds [sin p, cos p]; zero embeddings show P itself.", run: () => addPositions([[0, 0], [0, 0]], { method: "sinusoidal" }).input },
    { call: "addPositions([[1,1],[1,1]], { method: \"learned\", table: [[0.1,0],[0,0.2],[9,9]] }).input", expected: { kind: "value", value: [[1.1, 1], [1, 1.2]] }, why: "Rows 0 and 1 of the table are added; row 2 is unused.", run: () => addPositions([[1, 1], [1, 1]], { method: "learned", table: [[0.1, 0], [0, 0.2], [9, 9]] }).input },
    { call: "addPositions(X, { method: \"rope\" }).input", expected: { kind: "value", value: [[1, 0, 1], [0, 2, 0], [1, 1, 0]] }, why: "RoPE adds nothing to X: it acts on Q and K later.", run: () => addPositions(X, { method: "rope" }).input },
    { call: "applyRotaryPositions(Q, K, { method: \"rope\" }).query[0]", expected: { kind: "value", value: [1, 1, 1, 1] }, why: "Position 0 is not rotated.", run: () => applyRotaryPositions(Q, K, { method: "rope" })?.query[0] },
    { call: "applyRotaryPositions(Q, K, rope).key[1]", expected: { kind: "value", value: applyRoPE([2, 0, 2, 0], 1), display: "k₁ rotated by position 1 (pair 0 by 1 rad, pair 1 by 0.01 rad)" }, why: "Each key is turned by its own position.", run: () => applyRotaryPositions(Q, K, { method: "rope" })?.key[1] },
    { call: "applyRotaryPositions(Q, K, { method: \"sinusoidal\" })", expected: { kind: "value", value: null }, why: "Only RoPE rotates; other methods were applied to X already.", run: () => applyRotaryPositions(Q, K, { method: "sinusoidal" }) },
    { call: "selfAttentionWithPositions(X, W, rope).value equals V", expected: { kind: "value", value: true }, why: "RoPE never rotates the values.", run: () => JSON.stringify(selfAttentionWithPositions(X, W, { method: "rope" }).value) === JSON.stringify(V) },
    { call: "selfAttentionWithPositions(X, W, { method: \"none\" }).output equals selfAttention(X, W).output", expected: { kind: "value", value: true }, why: "No position: plain self-attention.", run: () => JSON.stringify(selfAttentionWithPositions(X, W, { method: "none" }).output) === JSON.stringify(selfAttention(X, W).output) },
    { call: "applyRotaryPositions([[1,2,3]], [[1,2,3]], rope)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "Rotations act on pairs: dₖ must be even.", run: () => applyRotaryPositions([[1, 2, 3]], [[1, 2, 3]], { method: "rope" }) },
    { call: "addPositions(X, { method: \"learned\", table: [[0,0,0]] })", expected: { kind: "throws", problem: "too-long" }, why: "A learned table has no vector past its last row.", run: () => addPositions(X, { method: "learned", table: [[0, 0, 0]] }) },
    { call: "addPositions(X, { method: \"sinusoidal\", base: 1 })", expected: { kind: "throws", problem: "invalid-position" }, why: "The frequency base must be above 1.", run: () => addPositions(X, { method: "sinusoidal", base: 1 }) },
  ],
  "edge-cases": [
    { call: "left padding + causal: weights[0]", expected: { kind: "value", value: [0, 0, 0] }, why: "Query 0 may attend to no key: zero weights instead of 0/0.", run: () => scaledDotProductAttention(Q, K, V, { causal: true, keyPadding: [false, true, true] }).weights[0] },
    { call: "… fullyMaskedRows", expected: { kind: "value", value: [true, false, false] }, why: "The flag says which rows carry no information.", run: () => scaledDotProductAttention(Q, K, V, { causal: true, keyPadding: [false, true, true] }).fullyMaskedRows },
    { call: "… output[0]", expected: { kind: "value", value: [0, 0] }, why: "A zero output, never NaN.", run: () => scaledDotProductAttention(Q, K, V, { causal: true, keyPadding: [false, true, true] }).output[0] },
    { call: "every key padding: output", expected: { kind: "value", value: [[0, 0], [0, 0], [0, 0]] }, why: "Every row fully masked.", run: () => scaledDotProductAttention(Q, K, V, { keyPadding: [false, false, false] }).output },
    { call: "input not changed", expected: { kind: "value", value: true }, why: "The functions return new arrays and never modify their inputs.", run: () => { const q = Q.map((r) => [...r]); scaledDotProductAttention(q, K, V, { causal: true }); return JSON.stringify(q) === JSON.stringify(Q); } },
    { call: "attentionCost(3, 3, 4, 2)", expected: { kind: "value", value: { projectionMultiplications: 90, scoreMultiplications: 36, aggregationMultiplications: 18, attentionMultiplications: 54, totalMultiplications: 144, attentionMatrixEntries: 9 } }, why: "3·3·(2·4+2) = 90; 3²·4 = 36; 3²·2 = 18; 3² = 9 matrix entries.", run: () => attentionCost(3, 3, 4, 2) },
    { call: "attention multiplications when n doubles", expected: { kind: "value", value: 4 }, why: "Score and aggregation counts grow with n².", run: () => attentionCost(200, 64, 16, 16).attentionMultiplications / attentionCost(100, 64, 16, 16).attentionMultiplications },
    { call: "scaledDotProductAttention([[-Infinity, 0]], …)", expected: { kind: "throws", problem: "non-finite" }, why: "−∞ is allowed only where the mask puts it, never in the inputs.", run: () => scaledDotProductAttention([[-Infinity, 0]], [[1, 0]], [[1]]) },
    { call: "scaledDotProductAttention([[NaN, 0]], …)", expected: { kind: "throws", problem: "non-finite" }, why: "NaN is refused at the door.", run: () => scaledDotProductAttention([[Number.NaN, 0]], [[1, 0]], [[1]]) },
    { call: "attentionCost(1e9, 1e6, 1e6, 1e6)", expected: { kind: "throws", problem: "too-large" }, why: "A count too large to represent exactly is refused.", run: () => attentionCost(1e9, 1e6, 1e6, 1e6) },
  ],
};

// ── Runners ──────────────────────────────────────────────────────────────────

const LESSON_X = "1 0 1; 0 2 0; 1 1 0";
const LESSON_Q = "1 1 1 1; -2 0 2 0; 0 0 2 1";
const LESSON_K = "-1 -1 1 1; 2 0 2 0; 1 -1 2 1";
const LESSON_V = "0 3; 4 2; 2 3";

/** Runs a calculation on parsed inputs; library refusals become a result row, other errors are real bugs. */
function attempt(rows: { label: string; value: string }[], calculate: () => { label: string; value: string }[]) {
  try {
    return { ok: true as const, rows: [...rows, ...calculate()] };
  } catch (error) {
    return refused(error, rows);
  }
}

function maskOption(text: string): { causal: boolean } | null {
  const word = text.trim().toLowerCase();
  if (word === "none" || word === "") return { causal: false };
  if (word === "causal") return { causal: true };
  return null;
}

export const RUNNERS: Readonly<Record<CourseLessonId, RunnerSpec>> = {
  "data-types": {
    intro: "Type a matrix (rows separated by “;”). The validators report its shape or the exact reason it is refused. “nan”, “inf” and “-inf” are accepted as text so you can see them refused.",
    inputs: [{ label: "Matrix", defaultValue: LESSON_X }],
    samples: [
      { label: "X", values: [LESSON_X] },
      { label: "Ragged", values: ["1 2 3; 4 5"] },
      { label: "NaN", values: ["1 nan; 0 1"] },
      { label: "Row vector", values: ["1 2 3 4"] },
    ],
    run: ([text = ""]) => {
      const parsed = parseMatrix(text, "The matrix");
      if (!parsed.ok) return { ok: false, message: parsed.message };
      return attempt([], () => {
        const shapeOnly = assertMatrixShape(parsed.value, "The matrix");
        const full = assertMatrix(parsed.value, "The matrix");
        return [
          { label: "assertMatrixShape", value: `✓ ${shapeOnly.rows} rows × ${shapeOnly.columns} columns` },
          { label: "assertMatrix", value: `✓ every value finite: shape [${full.rows} × ${full.columns}]` },
        ];
      });
    },
  },
  transpose: {
    intro: "Transposes your matrix: row i becomes column i, and the shape [r × c] becomes [c × r].",
    inputs: [{ label: "Matrix", defaultValue: "1 2 3; 4 5 6" }],
    samples: [
      { label: "[2 × 3]", values: ["1 2 3; 4 5 6"] },
      { label: "Square", values: ["1 2; 3 4"] },
      { label: "K of the lesson", values: [LESSON_K] },
      { label: "Ragged", values: ["1 2; 3"] },
    ],
    run: ([text = ""]) => {
      const parsed = parseMatrix(text, "The matrix");
      if (!parsed.ok) return { ok: false, message: parsed.message };
      return attempt([{ label: "input", value: `${shape(parsed.value)}  ${matrix(parsed.value)}` }], () => {
        const t = transposeMatrix(parsed.value);
        return [
          { label: "transposeMatrix", value: `${shape(t)}  ${matrix(t)}` },
          ...t.map((r, j) => ({ label: `row ${j} = column ${j} of input`, value: row(r) })),
        ];
      });
    },
  },
  "matrix-multiply": {
    intro: "Multiplies A · B and works out entry [0][0] term by term. The inner sizes must match: [r × m] · [m × c].",
    inputs: [
      { label: "A", defaultValue: "1 2 3; 4 5 6" },
      { label: "B", defaultValue: "7 8; 9 10; 11 12" },
    ],
    samples: [
      { label: "Hand example", values: ["1 2 3; 4 5 6", "7 8; 9 10; 11 12"] },
      { label: "X · Wq", values: [LESSON_X, "1 0 1 1; -1 0 1 0; 0 1 0 0"] },
      { label: "Swap rows", values: ["0 1; 1 0", "1 2; 3 4"] },
      { label: "Mismatch", values: ["1 2 3", "1; 2"] },
    ],
    run: ([aText = "", bText = ""]) => {
      const a = parseMatrix(aText, "A");
      const b = parseMatrix(bText, "B");
      if (!a.ok) return { ok: false, message: a.message };
      if (!b.ok) return { ok: false, message: b.message };
      return attempt([{ label: "shapes", value: `${shape(a.value)} · ${shape(b.value)}` }], () => {
        const product = matrixMultiply(a.value, b.value);
        const first = a.value[0] ?? [];
        const terms = first.map((x, k) => `${num(x)}·${num(b.value[k]?.[0] ?? 0)}`).join(" + ");
        return [
          { label: "A · B", value: `${shape(product)}  ${matrix(product)}` },
          { label: "[0][0]", value: `row 0 of A · column 0 of B = ${terms} = ${num(product[0]?.[0] ?? 0)}` },
        ];
      });
    },
  },
  "linear-projection": {
    intro: "Computes X · W (+ b). Leave the bias empty for none; otherwise give one value per column of W.",
    inputs: [
      { label: "X", defaultValue: LESSON_X },
      { label: "W", defaultValue: "0 2; 2 1; 0 1" },
      { label: "Bias (optional)", defaultValue: "" },
    ],
    samples: [
      { label: "V = X·Wv", values: [LESSON_X, "0 2; 2 1; 0 1", ""] },
      { label: "With bias", values: ["1; 2", "1 1", "10 -10"] },
      { label: "Bias too short", values: ["1; 2", "1 1", "10"] },
      { label: "W too short", values: ["1 2 3", "1; 1", ""] },
    ],
    run: ([xText = "", wText = "", bText = ""]) => {
      const x = parseMatrix(xText, "X");
      const w = parseMatrix(wText, "W");
      if (!x.ok) return { ok: false, message: x.message };
      if (!w.ok) return { ok: false, message: w.message };
      const bias = bText.trim() === "" ? null : parseRow(bText, "The bias");
      if (bias && !bias.ok) return { ok: false, message: bias.message };
      return attempt([{ label: "shapes", value: `X ${shape(x.value)} · W ${shape(w.value)}${bias?.ok ? ` + b [${bias.value.length}]` : ""}` }], () => {
        const out = linearProjection(x.value, w.value, bias?.ok ? bias.value : undefined);
        return [{ label: "result", value: `${shape(out)}  ${matrix(out)}` }];
      });
    },
  },
  "query-key-value": {
    intro: "Projects your X with the lesson's Wq, Wk (3 × 4) and your own Wv, showing that dᵥ is independent of dₖ.",
    inputs: [
      { label: "X (3 columns)", defaultValue: LESSON_X },
      { label: "Wv (3 rows)", defaultValue: "0 2; 2 1; 0 1" },
    ],
    samples: [
      { label: "Lesson", values: [LESSON_X, "0 2; 2 1; 0 1"] },
      { label: "dᵥ = 1", values: [LESSON_X, "1; 1; 1"] },
      { label: "One token", values: ["1 0 1", "0 2; 2 1; 0 1"] },
      { label: "Wrong width", values: ["1 0", "0 2; 2 1; 0 1"] },
    ],
    run: ([xText = "", vText = ""]) => {
      const x = parseMatrix(xText, "X");
      const wv = parseMatrix(vText, "Wv");
      if (!x.ok) return { ok: false, message: x.message };
      if (!wv.ok) return { ok: false, message: wv.message };
      return attempt([], () => {
        const r = createQueryKeyValue(x.value, { wq: W.wq, wk: W.wk, wv: wv.value });
        return [
          { label: `Q ${shape(r.query)}`, value: matrix(r.query) },
          { label: `K ${shape(r.key)}`, value: matrix(r.key) },
          { label: `V ${shape(r.value)}`, value: matrix(r.value) },
          { label: "widths", value: `dₖ = ${r.query[0]?.length}, dᵥ = ${r.value[0]?.length}` },
        ];
      });
    },
  },
  "attention-scores": {
    intro: "Computes S = QKᵀ and reports whether it is symmetric. Queries and keys need the same width, not the same count.",
    inputs: [
      { label: "Q", defaultValue: LESSON_Q },
      { label: "K", defaultValue: LESSON_K },
    ],
    samples: [
      { label: "Lesson", values: [LESSON_Q, LESSON_K] },
      { label: "K = Q", values: [LESSON_Q, LESSON_Q] },
      { label: "2 × 3", values: ["1 0; 0 1", "1 1; 2 0; 0 -1"] },
      { label: "Width mismatch", values: ["1 2", "1 2 3"] },
    ],
    run: ([qText = "", kText = ""]) => {
      const q = parseMatrix(qText, "Q");
      const k = parseMatrix(kText, "K");
      if (!q.ok) return { ok: false, message: q.message };
      if (!k.ok) return { ok: false, message: k.message };
      return attempt([], () => {
        const s = calculateAttentionScores(q.value, k.value);
        const square = s.length === (s[0]?.length ?? 0);
        const symmetric = square && s.every((r, i) => r.every((value, j) => value === s[j]?.[i]));
        return [
          { label: `Kᵀ ${shape(transposeMatrix(k.value))}`, value: matrix(transposeMatrix(k.value)) },
          { label: `S = QKᵀ ${shape(s)}`, value: matrix(s) },
          ...s.map((r, i) => ({ label: `query ${i}`, value: row(r) })),
          { label: "symmetric?", value: square ? (symmetric ? "yes" : "no") : "not square" },
        ];
      });
    },
  },
  scaling: {
    intro: "Scales a score matrix by 1/√dₖ, or by an explicit multiplier if you give one.",
    inputs: [
      { label: "Scores S", defaultValue: "0 4 3; 4 0 2; 3 4 5" },
      { label: "dₖ", defaultValue: "4" },
      { label: "Scale (optional)", defaultValue: "" },
    ],
    samples: [
      { label: "Lesson, dₖ = 4", values: ["0 4 3; 4 0 2; 3 4 5", "4", ""] },
      { label: "dₖ = 64", values: ["12 4 -8", "64", ""] },
      { label: "Scale 1", values: ["0 4 3", "4", "1"] },
      { label: "Scale 0", values: ["0 4 3", "4", "0"] },
    ],
    run: ([sText = "", dText = "", scaleText = ""]) => {
      const s = parseMatrix(sText, "S");
      if (!s.ok) return { ok: false, message: s.message };
      const dK = parseWhole(dText, 1, 4096);
      if (dK === null) return { ok: false, message: "dₖ must be a whole number from 1 to 4096." };
      const explicit = scaleText.trim() === "" ? null : parseRow(scaleText, "The scale");
      if (explicit && !explicit.ok) return { ok: false, message: explicit.message };
      return attempt([], () => {
        const scale = explicit?.ok ? (explicit.value[0] ?? Number.NaN) : defaultAttentionScale(dK);
        const scaled = multiplyScores(s.value, scale);
        return [
          { label: "scale", value: explicit?.ok ? `${num(scale)} (explicit)` : `1/√${dK} = ${num(scale)}` },
          { label: "S × scale", value: matrix(scaled) },
        ];
      });
    },
  },
  softmax: {
    intro: "Softmax of one row of scores, step by step. Type “-inf” for a masked entry, or “nan” / “inf” to see them refused.",
    inputs: [{ label: "Scores", defaultValue: "0, 2, 1.5" }],
    samples: [
      { label: "Lesson row", values: ["0, 2, 1.5"] },
      { label: "Huge", values: ["1000, 999, 998"] },
      { label: "Masked", values: ["1, -inf, 1"] },
      { label: "All masked", values: ["-inf, -inf"] },
    ],
    run: ([text = ""]) => {
      const parsed = parseRow(text, "The scores");
      if (!parsed.ok) return { ok: false, message: parsed.message };
      return attempt([{ label: "naive exp(x)", value: row(parsed.value.map((x) => Math.exp(x))) }], () => {
        const w = softmaxWorking(parsed.value);
        return [
          { label: "max", value: num(w.max) },
          { label: "x − max", value: row(w.shifted) },
          { label: "exp(x − max)", value: row(w.exponentials) },
          { label: "total", value: num(w.total) },
          { label: "weights", value: row(w.weights) },
          { label: "sum of weights", value: num(w.weights.reduce((a, b) => a + b, 0)) },
        ];
      });
    },
  },
  "causal-mask": {
    intro: "Builds the causal mask for n positions (1 to 8): ✓ may attend, ✗ blocked.",
    inputs: [{ label: "n", defaultValue: "4" }],
    samples: [
      { label: "n = 1", values: ["1"] },
      { label: "n = 4", values: ["4"] },
      { label: "n = 8", values: ["8"] },
      { label: "n = 0", values: ["0"] },
    ],
    run: ([text = ""]) => {
      const n = parseWhole(text, 0, 8);
      if (n === null) return { ok: false, message: "n must be a whole number from 0 to 8 here." };
      return attempt([], () => {
        const mask = createCausalMask(n);
        return [
          ...mask.map((r, i) => ({ label: `query ${i}`, value: `${r.map((ok) => (ok ? "✓" : "✗")).join(" ")}   keys 0…${i}` })),
          { label: "allowed cells", value: `${mask.flat().filter(Boolean).length} of ${n * n}` },
        ];
      });
    },
  },
  "padding-mask": {
    intro: "Combines a key padding mask (1 = real token, 0 = padding) with an optional causal mask, and finds fully masked rows.",
    inputs: [
      { label: "Real tokens (1/0)", defaultValue: "0 1 1" },
      { label: "Causal (yes/no)", defaultValue: "yes" },
    ],
    samples: [
      { label: "Left padding + causal", values: ["0 1 1", "yes"] },
      { label: "Right padding", values: ["1 1 1 0 0", "no"] },
      { label: "No padding", values: ["1 1 1", "yes"] },
      { label: "All padding", values: ["0 0", "no"] },
    ],
    run: ([padText = "", causalText = ""]) => {
      const padding = parseFlags(padText, "The padding flags");
      if (!padding.ok) return { ok: false, message: padding.message };
      const causal = parseFlags(causalText.replace(/yes/i, "1").replace(/no/i, "0"), "Causal");
      if (!causal.ok) return { ok: false, message: causal.message };
      return attempt([], () => {
        const n = padding.value.length;
        const allowed = resolveAttentionMask({ causal: causal.value[0] ?? false, keyPadding: padding.value }, n, n);
        return [
          { label: "padding mask", value: flags(createPaddingMask(padding.value, n)) },
          ...(causal.value[0] ? [{ label: "causal mask", value: flags(createCausalMask(n)) }] : []),
          { label: "applied (AND)", value: flags(allowed) },
          { label: "fullyMaskedRows", value: `[${findFullyMaskedRows(allowed).join(", ")}]` },
        ];
      });
    },
  },
  "weighted-sum": {
    intro: "One query's output: each value row times its weight, then the sum.",
    inputs: [
      { label: "Weights", defaultValue: "0.5, 0.25, 0.25" },
      { label: "V", defaultValue: LESSON_V },
    ],
    samples: [
      { label: "Mixed", values: ["0.5, 0.25, 0.25", LESSON_V] },
      { label: "One-hot", values: ["0, 1, 0", LESSON_V] },
      { label: "Masked row", values: ["0, 0, 0", LESSON_V] },
      { label: "Too few weights", values: ["0.5, 0.5", LESSON_V] },
    ],
    run: ([wText = "", vText = ""]) => {
      const weights = parseRow(wText, "The weights");
      const values = parseMatrix(vText, "V");
      if (!weights.ok) return { ok: false, message: weights.message };
      if (!values.ok) return { ok: false, message: values.message };
      return attempt([{ label: "sum of weights", value: num(weights.value.reduce((a, b) => a + b, 0)) }], () => {
        const contributions = valueContributions(weights.value, values.value);
        return [
          ...contributions.map((c, j) => ({ label: `w${j} · v${j}`, value: `${num(weights.value[j] ?? 0)} · ${row(values.value[j] ?? [])} = ${row(c)}` })),
          { label: "output", value: row(weightedSum(weights.value, values.value)) },
        ];
      });
    },
  },
  "scaled-dot-product": {
    intro: "Runs scaledDotProductAttention on your Q, K and V, with no mask or a causal mask, and prints every step.",
    inputs: [
      { label: "Q", defaultValue: LESSON_Q },
      { label: "K", defaultValue: LESSON_K },
      { label: "V", defaultValue: LESSON_V },
      { label: "Mask (none/causal)", defaultValue: "none" },
    ],
    samples: [
      { label: "Lesson", values: [LESSON_Q, LESSON_K, LESSON_V, "none"] },
      { label: "Causal", values: [LESSON_Q, LESSON_K, LESSON_V, "causal"] },
      { label: "One token", values: ["2 -1", "0.5 3", "7 8 9", "none"] },
      { label: "V too short", values: [LESSON_Q, LESSON_K, "0 3; 4 2", "none"] },
    ],
    run: ([qText = "", kText = "", vText = "", maskText = ""]) => {
      const q = parseMatrix(qText, "Q");
      const k = parseMatrix(kText, "K");
      const v = parseMatrix(vText, "V");
      if (!q.ok) return { ok: false, message: q.message };
      if (!k.ok) return { ok: false, message: k.message };
      if (!v.ok) return { ok: false, message: v.message };
      const option = maskOption(maskText);
      if (!option) return { ok: false, message: "Mask must be “none” or “causal”." };
      return attempt([], () => {
        const r = scaledDotProductAttention(q.value, k.value, v.value, option);
        return [
          { label: `S = QKᵀ ${shape(r.scores)}`, value: matrix(r.scores) },
          { label: `× ${num(r.scale)}`, value: matrix(r.scaledScores) },
          { label: "+ M", value: matrix(r.maskedScores) },
          { label: `A ${shape(r.weights)}`, value: matrix(r.weights) },
          { label: `O = AV ${shape(r.output)}`, value: matrix(r.output) },
        ];
      });
    },
  },
  "self-attention": {
    intro: "Runs selfAttention on your X with the lesson's Wq, Wk and Wv (X needs 3 columns).",
    inputs: [
      { label: "X (3 columns)", defaultValue: LESSON_X },
      { label: "Mask (none/causal)", defaultValue: "none" },
    ],
    samples: [
      { label: "Lesson", values: [LESSON_X, "none"] },
      { label: "Causal", values: [LESSON_X, "causal"] },
      { label: "Four tokens", values: ["1 0 1; 0 2 0; 1 1 0; 0 1 1", "causal"] },
      { label: "Wrong width", values: ["1 0", "none"] },
    ],
    run: ([xText = "", maskText = ""]) => {
      const x = parseMatrix(xText, "X");
      if (!x.ok) return { ok: false, message: x.message };
      const option = maskOption(maskText);
      if (!option) return { ok: false, message: "Mask must be “none” or “causal”." };
      return attempt([], () => {
        const r = selfAttention(x.value, W, option);
        return [
          { label: `Q ${shape(r.query)}`, value: matrix(r.query) },
          { label: `K ${shape(r.key)}`, value: matrix(r.key) },
          { label: `V ${shape(r.value)}`, value: matrix(r.value) },
          { label: `A ${shape(r.weights)}`, value: matrix(r.weights) },
          { label: `O ${shape(r.output)}`, value: matrix(r.output) },
        ];
      });
    },
  },
  positions: {
    intro: "Self-attention on your token embeddings with one positional method: none, learned (a hand-made table), sinusoidal or rope.",
    inputs: [
      { label: "Embeddings E (3 columns)", defaultValue: LESSON_X },
      { label: "Method", defaultValue: "rope" },
    ],
    samples: [
      { label: "None", values: [LESSON_X, "none"] },
      { label: "Sinusoidal", values: [LESSON_X, "sinusoidal"] },
      { label: "Learned", values: [LESSON_X, "learned"] },
      { label: "RoPE", values: [LESSON_X, "rope"] },
    ],
    run: ([eText = "", methodText = ""]) => {
      const embeddings = parseMatrix(eText, "E");
      if (!embeddings.ok) return { ok: false, message: embeddings.message };
      const method = methodText.trim().toLowerCase();
      const table: Rows = Array.from({ length: 8 }, (_, p) => [0.1 * ((p % 3) - 1), 0.05 * p, -0.05 * p]);
      const options: Record<string, PositionOption> = {
        none: { method: "none" },
        learned: { method: "learned", table },
        sinusoidal: { method: "sinusoidal" },
        rope: { method: "rope" },
      };
      const position = Object.hasOwn(options, method) ? options[method] : undefined;
      if (!position) return { ok: false, message: "Method must be none, learned, sinusoidal or rope." };
      return attempt([], () => {
        const r = selfAttentionWithPositions(embeddings.value, W, position);
        return [
          { label: "X fed to the projections", value: matrix(r.input) },
          { label: "position vectors added", value: r.positions ? matrix(r.positions) : "none" },
          { label: "rotated Q", value: r.rotatedQuery ? matrix(r.rotatedQuery) : "not rotated" },
          { label: "V", value: `${matrix(r.value)}  (never rotated)` },
          { label: "S", value: matrix(r.scores) },
          { label: "O", value: matrix(r.output) },
        ];
      });
    },
  },
  "edge-cases": {
    intro: "Attention on the lesson's Q, K and V with your own padding flags and mask: watch fully masked rows get zero weights and a flag.",
    inputs: [
      { label: "Real tokens (1/0)", defaultValue: "0 1 1" },
      { label: "Mask (none/causal)", defaultValue: "causal" },
    ],
    samples: [
      { label: "Left padding + causal", values: ["0 1 1", "causal"] },
      { label: "All padding", values: ["0 0 0", "none"] },
      { label: "No padding", values: ["1 1 1", "none"] },
      { label: "Wrong length", values: ["1 1", "none"] },
    ],
    run: ([padText = "", maskText = ""]) => {
      const padding = parseFlags(padText, "The padding flags");
      if (!padding.ok) return { ok: false, message: padding.message };
      const option = maskOption(maskText);
      if (!option) return { ok: false, message: "Mask must be “none” or “causal”." };
      return attempt([], () => {
        const r = scaledDotProductAttention(Q, K, V, { ...option, keyPadding: padding.value });
        return [
          { label: "allowed", value: flags(r.allowed) },
          { label: "weights", value: matrix(r.weights) },
          { label: "output", value: matrix(r.output) },
          { label: "fullyMaskedRows", value: `[${r.fullyMaskedRows.join(", ")}]` },
          { label: "any NaN?", value: [...r.weights.flat(), ...r.output.flat()].some(Number.isNaN) ? "yes" : "no" },
        ];
      });
    },
  },
};

// ── "Find the correct implementation" exercises ─────────────────────────────

const m = (a: readonly unknown[], i: number) => a[i] as Rows;

export const EXERCISES: Readonly<Record<CourseLessonId, CandidateExercise>> = {
  "data-types": {
    prompt: "Three versions of shapeOf(matrix), which returns [rows, columns]. Only one returns them in that order and refuses empty and ragged matrices.",
    cases: [
      { call: "shapeOf([[1,2,3],[4,5,6]])", args: [[[1, 2, 3], [4, 5, 6]]], expected: { kind: "value", value: [2, 3] }, why: "2 rows, 3 columns." },
      { call: "shapeOf([[1],[2],[3]])", args: [[[1], [2], [3]]], expected: { kind: "value", value: [3, 1] }, why: "A column vector: 3 rows, 1 column." },
      { call: "shapeOf([[1,2],[3]])", args: [[[1, 2], [3]]], expected: { kind: "throws" }, why: "Ragged rows have no single width." },
      { call: "shapeOf([[]])", args: [[[]]], expected: { kind: "throws" }, why: "A row with no columns is not a matrix." },
    ],
    candidates: [
      { id: "v1", snippet: "shape-v1", run: (a) => shapeV1(m(a, 0)), bug: "Returns [columns, rows]: the order is swapped, so a [2 × 3] matrix is reported as [3 × 2]. It also misses ragged and empty rows." },
      { id: "v2", snippet: "shape-v2", run: (a) => shapeV2(m(a, 0)), bug: "Reads the width from the first row only: [[1, 2], [3]] is reported as [2 × 2], and [[]] as [1 × 0], instead of being refused." },
      { id: "v3", snippet: "shape-v3", run: (a) => shapeV3(m(a, 0)), bug: null },
    ],
  },
  transpose: {
    prompt: "Three versions of transpose. Only one turns an [r × c] matrix into a [c × r] one with Aᵀ[j][i] = A[i][j].",
    cases: [
      { call: "transpose([[1,2],[3,4]])", args: [[[1, 2], [3, 4]]], expected: { kind: "value", value: [[1, 3], [2, 4]] }, why: "Square: off-diagonal entries swap." },
      { call: "transpose([[1,2,3],[4,5,6]])", args: [[[1, 2, 3], [4, 5, 6]]], expected: { kind: "value", value: [[1, 4], [2, 5], [3, 6]] }, why: "[2 × 3] → [3 × 2]." },
      { call: "transpose([[1,2,3]])", args: [[[1, 2, 3]]], expected: { kind: "value", value: [[1], [2], [3]] }, why: "A row becomes a column." },
    ],
    candidates: [
      { id: "v1", snippet: "transpose-v1", run: (a) => transposeV1(m(a, 0)), bug: "Reads matrix[i][j] into position [i][j]: it copies the matrix instead of transposing it." },
      { id: "v2", snippet: "transpose-v2", run: (a) => transposeV2(m(a, 0)), bug: "Uses the number of rows for both sizes, so it only works for square matrices: a [2 × 3] matrix loses its third column." },
      { id: "v3", snippet: "transpose-v3", run: (a) => transposeV3(m(a, 0)), bug: null },
    ],
  },
  "matrix-multiply": {
    prompt: "Three versions of matrix multiplication. Only one computes row i of A · column j of B, and refuses mismatched inner sizes.",
    cases: [
      { call: "matmul([[1,2,3],[4,5,6]], [[7,8],[9,10],[11,12]])", args: [[[1, 2, 3], [4, 5, 6]], [[7, 8], [9, 10], [11, 12]]], expected: { kind: "value", value: [[58, 64], [139, 154]] }, why: "Worked out in the lesson." },
      { call: "matmul([[1,2]], [[3],[4]])", args: [[[1, 2]], [[3], [4]]], expected: { kind: "value", value: [[11]] }, why: "1·3 + 2·4." },
      { call: "matmul([[1,2,3]], [[1],[2]])", args: [[[1, 2, 3]], [[1], [2]]], expected: { kind: "throws" }, why: "Inner sizes 3 and 2 differ." },
    ],
    candidates: [
      { id: "v1", snippet: "matmul-v1", run: (a) => matmulV1(m(a, 0), m(a, 1)), bug: "Multiplies each row of A by each row of B, which is A·Bᵀ, not A·B: the shapes only happen to work for some inputs." },
      { id: "v2", snippet: "matmul-v2", run: (a) => matmulV2(m(a, 0), m(a, 1)), bug: null },
      { id: "v3", snippet: "matmul-v3", run: (a) => matmulV3(m(a, 0), m(a, 1)), bug: "Never checks the inner sizes: missing entries silently count as 0, so [1 × 3] · [2 × 1] returns a number instead of an error." },
    ],
  },
  "linear-projection": {
    prompt: "Three versions of X · W + b. Only one multiplies by W itself and adds bias[j] to column j of every row.",
    cases: [
      { call: "project([[1],[2]], [[1,1]], [10,-10])", args: [[[1], [2]], [[1, 1]], [10, -10]], expected: { kind: "value", value: [[11, -9], [12, -8]] }, why: "Each row gets [+10, −10]." },
      { call: "project([[1,2]], [[1,0],[1,1]], [0,0])", args: [[[1, 2]], [[1, 0], [1, 1]], [0, 0]], expected: { kind: "value", value: [[3, 2]] }, why: "1·[1,0] + 2·[1,1] = [3, 2]." },
      { call: "project([[1]], [[1,1]], [1])", args: [[[1]], [[1, 1]], [1]], expected: { kind: "throws" }, why: "The bias needs 2 values." },
    ],
    candidates: [
      { id: "v1", snippet: "projection-v1", run: (a) => projectionV1(m(a, 0), m(a, 1), a[2] as number[]), bug: "Adds bias[i] (the row's index) instead of bias[j] (the column's): the bias belongs to an output feature, not to a token." },
      { id: "v2", snippet: "projection-v2", run: (a) => projectionV2(m(a, 0), m(a, 1), a[2] as number[]), bug: "Multiplies by Wᵀ instead of W: for a square W the numbers are wrong, and for any other shape the inner sizes no longer match." },
      { id: "v3", snippet: "projection-v3", run: (a) => projectionV3(m(a, 0), m(a, 1), a[2] as number[]), bug: null },
    ],
  },
  "query-key-value": {
    prompt: "Three versions of building Q, K and V from X. Only one uses Wq for queries, Wk for keys and Wv for values.",
    cases: [
      { call: "qkv(X, W).query", args: [X, W, "query"], expected: { kind: "value", value: Q }, why: "X · Wq." },
      { call: "qkv(X, W).key", args: [X, W, "key"], expected: { kind: "value", value: K }, why: "X · Wk." },
      { call: "qkv(X, W).value", args: [X, W, "value"], expected: { kind: "value", value: V }, why: "X · Wv, width 2." },
    ],
    candidates: [
      { id: "v1", snippet: "qkv-v1", run: (a) => qkvV1(m(a, 0), a[1] as typeof W)[a[2] as "query"], bug: "Builds the keys with Wq: keys equal queries, so S = QQᵀ is symmetric and the separate key projection is lost." },
      { id: "v2", snippet: "qkv-v2", run: (a) => qkvV2(m(a, 0), a[1] as typeof W)[a[2] as "query"], bug: null },
      { id: "v3", snippet: "qkv-v3", run: (a) => qkvV3(m(a, 0), a[1] as typeof W)[a[2] as "query"], bug: "Swaps Wk and Wv: the keys have width dᵥ = 2, so they cannot be compared with width-4 queries, and the values come from the key projection." },
    ],
  },
  "attention-scores": {
    prompt: "Three versions of the score matrix. Only one puts qᵢ · kⱼ at row i, column j.",
    cases: [
      { call: "scores(Q, K)", args: [Q, K], expected: { kind: "value", value: S }, why: "Rows are queries, columns are keys." },
      { call: "scores([[1,0],[0,1]], [[1,1],[2,0],[0,-1]])", args: [[[1, 0], [0, 1]], [[1, 1], [2, 0], [0, -1]]], expected: { kind: "value", value: [[1, 2, 0], [1, 0, -1]] }, why: "2 queries × 3 keys." },
      { call: "scores([[1,2]], [[1,2,3]])", args: [[[1, 2]], [[1, 2, 3]]], expected: { kind: "throws" }, why: "Widths differ." },
    ],
    candidates: [
      { id: "v1", snippet: "scores-v1", run: (a) => scoresV1(m(a, 0), m(a, 1)), bug: "Computes K·Qᵀ: the matrix is transposed, so row i holds key i's scores, and the shape is [n_k × n_q]. It also skips the width check." },
      { id: "v2", snippet: "scores-v2", run: (a) => scoresV2(m(a, 0), m(a, 1)), bug: null },
      { id: "v3", snippet: "scores-v3", run: (a) => scoresV3(m(a, 0), m(a, 1)), bug: "Compares the queries with themselves (Q·Qᵀ) and ignores K entirely." },
    ],
  },
  scaling: {
    prompt: "Three versions of scaling. Only one multiplies by 1/√dₖ by default, accepts an explicit multiplier, and refuses a scale that is not a finite number above 0.",
    cases: [
      { call: "scale([[0,4,3]], 4)", args: [[[0, 4, 3]], 4], expected: { kind: "value", value: [[0, 2, 1.5]] }, why: "Halved: 1/√4." },
      { call: "scale([[8]], 64)", args: [[[8]], 64], expected: { kind: "value", value: [[1]] }, why: "8 × 1/√64 = 1." },
      { call: "scale([[2,-4]], 4, 0.25)", args: [[[2, -4]], 4, 0.25], expected: { kind: "value", value: [[0.5, -1]] }, why: "An explicit multiplier." },
      { call: "scale([[1]], 4, 0)", args: [[[1]], 4, 0], expected: { kind: "throws" }, why: "A zero scale makes every weight equal." },
    ],
    candidates: [
      { id: "v1", snippet: "scale-v1", run: (a) => (a.length > 2 ? scaleV1(m(a, 0), a[1] as number, a[2] as number) : scaleV1(m(a, 0), a[1] as number)), bug: null },
      { id: "v2", snippet: "scale-v2", run: (a) => (a.length > 2 ? scaleV2(m(a, 0), a[1] as number, a[2] as number) : scaleV2(m(a, 0), a[1] as number)), bug: "Divides by dₖ instead of √dₖ: the scores shrink far too much as dₖ grows, flattening every row towards equal weights." },
      { id: "v3", snippet: "scale-v3", run: (a) => (a.length > 2 ? scaleV3(m(a, 0), a[1] as number, a[2] as number) : scaleV3(m(a, 0), a[1] as number)), bug: "Never validates the scale: 0 or a negative multiplier is accepted silently." },
    ],
  },
  softmax: {
    prompt: "Three versions of softmax for one row. Only one subtracts the maximum, gives masked (−∞) entries weight 0, and refuses NaN, +∞ and a row that is entirely −∞.",
    cases: [
      { call: "softmax([2, 2])", args: [[2, 2]], expected: { kind: "value", value: [0.5, 0.5] }, why: "Equal scores." },
      { call: "softmax([1000, 999])", args: [[1000, 999]], expected: { kind: "value", value: [1 / (1 + e(-1)), e(-1) / (1 + e(-1))], display: "≈ [0.7311, 0.2689]" }, why: "Stable for huge scores." },
      { call: "softmax([1, -Infinity, 1])", args: [[1, -Infinity, 1]], expected: { kind: "value", value: [0.5, 0, 0.5] }, why: "A masked entry gets 0." },
      { call: "softmax([-Infinity, -Infinity])", args: [[-Infinity, -Infinity]], expected: { kind: "throws" }, why: "0/0 is undefined." },
    ],
    candidates: [
      { id: "v1", snippet: "softmax-v1", run: (a) => softmaxV1(a[0] as number[]), bug: "Exponentiates the raw scores: exp(1000) is ∞ and ∞/∞ is NaN, so large scores break it. An all −∞ row gives 0/0 = NaN instead of an error." },
      { id: "v2", snippet: "softmax-v2", run: (a) => softmaxV2(a[0] as number[]), bug: null },
      { id: "v3", snippet: "softmax-v3", run: (a) => softmaxV3(a[0] as number[]), bug: "Stable for finite scores, but never checks for a row that is entirely −∞: max is −∞ and −∞ − (−∞) is NaN, so it returns NaN weights instead of refusing." },
    ],
  },
  "causal-mask": {
    prompt: "Three versions of the causal mask. Only one lets query i attend to keys 0 … i: itself and earlier positions.",
    cases: [
      { call: "causal(1)", args: [1], expected: { kind: "value", value: [[true]] }, why: "A token may always attend to itself." },
      { call: "causal(3)", args: [3], expected: { kind: "value", value: CAUSAL3 }, why: "Lower triangle with the diagonal." },
    ],
    candidates: [
      { id: "v1", snippet: "causal-v1", run: (a) => causalV1(a[0] as number), bug: "Uses j < i, which blocks the diagonal: the first token can attend to nothing, a fully masked row on every sequence." },
      { id: "v2", snippet: "causal-v2", run: (a) => causalV2(a[0] as number), bug: "Uses j ≥ i, the upper triangle: each token sees itself and the future, which is exactly what a causal mask must forbid." },
      { id: "v3", snippet: "causal-v3", run: (a) => causalV3(a[0] as number), bug: null },
    ],
  },
  "padding-mask": {
    prompt: "Three versions of a combined mask from key padding flags (true = real token) and an optional causal mask. Only one blocks padding keys, keeps the causal rule, and requires both.",
    cases: [
      { call: "mask([true, true, false], false)", args: [[true, true, false], false], expected: { kind: "value", value: [[true, true, false], [true, true, false], [true, true, false]] }, why: "Key 2 blocked for every query." },
      { call: "mask([false, true, true], true)", args: [[false, true, true], true], expected: { kind: "value", value: [[false, false, false], [false, true, false], [false, true, true]] }, why: "Causal AND padding: query 0 is fully masked." },
    ],
    candidates: [
      { id: "v1", snippet: "padding-v1", run: (a) => paddingMaskV1(a[0] as boolean[], a[1] as boolean), bug: "Combines with OR: whenever the causal mask allows a key it is allowed even if it is padding, so with left padding query 0 still attends to the padding key. A key must be allowed by both masks (AND)." },
      { id: "v2", snippet: "padding-v2", run: (a) => paddingMaskV2(a[0] as boolean[], a[1] as boolean), bug: "Reads the padding flag of the query (row i) instead of the key (column j): padded queries lose every key while padding keys stay visible to real queries." },
      { id: "v3", snippet: "padding-v3", run: (a) => paddingMaskV3(a[0] as boolean[], a[1] as boolean), bug: null },
    ],
  },
  "weighted-sum": {
    prompt: "Three versions of one query's output from its weights and the values. Only one computes Σⱼ wⱼ · vⱼ.",
    cases: [
      { call: "weightedSum([0.5, 0.25, 0.25], V)", args: [[0.5, 0.25, 0.25], V], expected: { kind: "value", value: [1.5, 2.75] }, why: "Worked out in the lesson." },
      { call: "weightedSum([0, 1, 0], V)", args: [[0, 1, 0], V], expected: { kind: "value", value: [4, 2] }, why: "All weight on key 1." },
    ],
    candidates: [
      { id: "v1", snippet: "weighted-sum-v1", run: (a) => weightedSumV1(a[0] as number[], m(a, 1)), bug: null },
      { id: "v2", snippet: "weighted-sum-v2", run: (a) => weightedSumV2(a[0] as number[], m(a, 1)), bug: "Ignores the weights and takes the plain average of the values: every query gets the same output." },
      { id: "v3", snippet: "weighted-sum-v3", run: (a) => weightedSumV3(a[0] as number[], m(a, 1)), bug: "Uses weights[c], the weight indexed by the value column, instead of weights[j] for value row j." },
    ],
  },
  "scaled-dot-product": {
    prompt: "Three versions of masked scaled dot-product attention. Only one masks before softmax and normalizes each query's row over the keys.",
    cases: [
      { call: "attention(Q, K, V, all allowed)[0]", args: [Q, K, V, ALL_ALLOWED, 0], expected: { kind: "value", value: scaledDotProductAttention(Q, K, V).output[0] ?? [], display: "≈ [2.9928, 2.4259]" }, why: "The lesson's output row t₀." },
      { call: "attention(Q, K, V, causal)[1]", args: [Q, K, V, CAUSAL3, 1], expected: { kind: "value", value: [4 * (e(-2) / (1 + e(-2))), 3 / (1 + e(-2)) + 2 * (e(-2) / (1 + e(-2)))], display: "0.8808·[0,3] + 0.1192·[4,2] ≈ [0.4768, 2.8808]" }, why: "Renormalized over keys 0 and 1." },
    ],
    candidates: [
      { id: "v1", snippet: "attention-v1", run: (a) => attentionV1(m(a, 0), m(a, 1), m(a, 2), a[3] as boolean[][])[a[4] as number], bug: "Masks after softmax by zeroing weights: the remaining weights no longer sum to 1, so the output shrinks towards 0." },
      { id: "v2", snippet: "attention-v2", run: (a) => attentionV2(m(a, 0), m(a, 1), m(a, 2), a[3] as boolean[][])[a[4] as number], bug: null },
      { id: "v3", snippet: "attention-v3", run: (a) => attentionV3(m(a, 0), m(a, 1), m(a, 2), a[3] as boolean[][])[a[4] as number], bug: "Applies softmax down each column (over the queries) instead of along each row (over the keys): a query's weights no longer sum to 1." },
    ],
  },
  "self-attention": {
    prompt: "Three versions of self-attention on X. Only one projects X three times, with Wq, Wk and Wv.",
    cases: [
      { call: "selfAttention(X, W)[0]", args: [X, W, 0], expected: { kind: "value", value: selfAttention(X, W).output[0] ?? [], display: "≈ [2.9928, 2.4259]" }, why: "The lesson's output row t₀." },
      { call: "selfAttention(X, W)[1]", args: [X, W, 1], expected: { kind: "value", value: selfAttention(X, W).output[1] ?? [], display: "≈ [0.8496, 2.9100]" }, why: "The lesson's output row t₁." },
    ],
    candidates: [
      { id: "v1", snippet: "self-attention-v1", run: (a) => selfAttentionV1(m(a, 0), a[1] as typeof W)[a[2] as number], bug: "Mixes X itself instead of V = X·Wv: the output has d_model columns, and the value projection is skipped." },
      { id: "v2", snippet: "self-attention-v2", run: (a) => selfAttentionV2(m(a, 0), a[1] as typeof W)[a[2] as number], bug: "Uses the queries as keys: the scores become QQᵀ, symmetric, and Wk is never used." },
      { id: "v3", snippet: "self-attention-v3", run: (a) => selfAttentionV3(m(a, 0), a[1] as typeof W)[a[2] as number], bug: null },
    ],
  },
  positions: {
    prompt: "Three versions of RoPE self-attention. Only one rotates queries and keys by their positions, leaves V alone, and adds no other position information.",
    cases: [
      { call: "ropeAttention(X, W)[0]", args: [X, W, 0], expected: { kind: "value", value: selfAttentionWithPositions(X, W, { method: "rope" }).output[0] ?? [] }, why: "The library's RoPE output, row t₀." },
      { call: "ropeAttention(X, W)[2]", args: [X, W, 2], expected: { kind: "value", value: selfAttentionWithPositions(X, W, { method: "rope" }).output[2] ?? [] }, why: "Row t₂." },
    ],
    candidates: [
      { id: "v1", snippet: "positions-v1", run: (a) => ropeAttentionV1(m(a, 0), a[1] as typeof W)[a[2] as number], bug: "Adds sinusoidal vectors to X and then also applies RoPE: position is applied twice, in two different ways." },
      { id: "v2", snippet: "positions-v2", run: (a) => ropeAttentionV2(m(a, 0), a[1] as typeof W)[a[2] as number], bug: null },
      { id: "v3", snippet: "positions-v3", run: (a) => ropeAttentionV3(m(a, 0), a[1] as typeof W)[a[2] as number], bug: "Rotates the values too. RoPE acts only on queries and keys, so that scores depend on the offset; rotating V changes what is passed on." },
    ],
  },
  "edge-cases": {
    prompt: "Three ways to turn one masked row into weights. Only one returns zero weights and a flag when every key is blocked, and a normal softmax otherwise.",
    cases: [
      { call: "row([1, 2], [true, true])", args: [[1, 2], [true, true]], expected: { kind: "value", value: { weights: [1 / (1 + e(1)), e(1) / (1 + e(1))], fullyMasked: false }, display: "{ weights ≈ [0.2689, 0.7311], fullyMasked: false }" }, why: "Nothing masked." },
      { call: "row([1, 2], [true, false])", args: [[1, 2], [true, false]], expected: { kind: "value", value: { weights: [1, 0], fullyMasked: false } }, why: "One allowed key gets all the weight." },
      { call: "row([1, 2], [false, false])", args: [[1, 2], [false, false]], expected: { kind: "value", value: { weights: [0, 0], fullyMasked: true } }, why: "Fully masked: zeros and the flag, never NaN or made-up weights." },
    ],
    candidates: [
      { id: "v1", snippet: "masked-row-v1", run: (a) => maskedRowV1(a[0] as number[], a[1] as boolean[]), bug: "Uses −1e9 instead of −∞: a fully masked row gets equal weights over every blocked key, as if it could attend to all of them." },
      { id: "v2", snippet: "masked-row-v2", run: (a) => maskedRowV2(a[0] as number[], a[1] as boolean[]), bug: null },
      { id: "v3", snippet: "masked-row-v3", run: (a) => maskedRowV3(a[0] as number[], a[1] as boolean[]), bug: "Never detects a fully masked row: −∞ − (−∞) is NaN, so the weights are NaN and the flag is wrong." },
    ],
  },
};
