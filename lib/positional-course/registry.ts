/**
 * Everything that runs in the Positional Encoding Implement lessons, per lesson: reference
 * tests, a runner for learner input, and the "find the correct implementation" exercise.
 * Expected values are worked out by hand in each test's `why`. The maths itself lives in
 * lib/positional; this file only calls it and formats the results.
 */
import {
  ORDER_VOCABULARY,
  ORDER_VOCABULARY_EMBEDDINGS,
  PIPELINE_WK,
  PIPELINE_WQ,
  ROPE_4D,
  type OrderVocabularyToken,
} from "../../content/positional-encoding/example-data";
import type { CandidateExercise, CourseTest, RunnerOutput, RunnerSpec } from "../course/course-tests";
import { parseVectorText, formatWorking } from "../embeddings-course/runtime";
import { dot, formatVector, norm, type Matrix, type Vector } from "../embeddings/vector-math";
import { compareMethods, isShiftInvariant } from "../positional/compare";
import { PositionalError } from "../positional/errors";
import { INITIAL_SCALE, addPositionToEmbedding, createLearnedPositionTable, lookupPosition, updatePositionRow } from "../positional/learned";
import { isPositionMethod, projectRows, runPositionalPipeline, tokenIds, type PipelineModel } from "../positional/pipeline";
import {
  applyRoPE,
  applyRoPEToQueryKey,
  calculateAttentionScore,
  ropeAngles,
  ropeAttentionScore,
  ropeFrequencies,
  ropePairs,
  ropeShiftCheck,
  ropeWorking,
  rotateVectorPair,
  scoresMatch,
  toSplitHalfLayout,
} from "../positional/rope";
import {
  angularFrequency,
  createPositionalEncodingMatrix,
  createSinusoidalEncoding,
  describeSinusoidalValue,
  dimensionRole,
  getPositionVector,
  sinusoidalValue,
} from "../positional/sinusoidal";
import { MAX_SEQUENCE_LENGTH } from "../positional/validate";
import { addPositionalEncodings, createPositionVector, positionIndices } from "../positional/vectors";
import {
  addEncodingsV1,
  addEncodingsV2,
  addEncodingsV3,
  createPositionVectorV1,
  createPositionVectorV2,
  createPositionVectorV3,
  encodingMatrixV1,
  encodingMatrixV2,
  encodingMatrixV3,
  lookupV1,
  lookupV2,
  lookupV3,
  ropeScoresV1,
  ropeScoresV2,
  ropeScoresV3,
  ropeScoreV1,
  ropeScoreV2,
  ropeScoreV3,
  ropeV1,
  ropeV2,
  ropeV3,
  rotateV1,
  rotateV2,
  rotateV3,
  sameScoreV1,
  sameScoreV2,
  sameScoreV3,
  sinusoidalV1,
  sinusoidalV2,
  sinusoidalV3,
} from "./candidates";

/** Lessons with code, tests and an exercise, in course order. */
export const COURSE_LESSON_IDS = [
  "position-vectors",
  "sinusoidal",
  "encoding-matrix",
  "adding-positions",
  "learned-positions",
  "rotation",
  "rope",
  "rope-query-key",
  "relative-position",
  "pipeline",
] as const;
export type CourseLessonId = (typeof COURSE_LESSON_IDS)[number];

// ── Shared example values ────────────────────────────────────────────────────

const embed = (token: OrderVocabularyToken): Vector => ORDER_VOCABULARY_EMBEDDINGS[token];
const DOG = embed("dog");
const BITES = embed("bites");
const THE = embed("the");
const SENTENCE: readonly OrderVocabularyToken[] = ["the", "dog", "bites", "the", "man"];
const sin = Math.sin;
const cos = Math.cos;

/** Every complete (sin, cos) pair of a vector lies on the unit circle. */
const pairsOnUnitCircle = (v: Vector) =>
  Array.from({ length: Math.floor(v.length / 2) }, (_, i) => (v[2 * i] ?? 0) ** 2 + (v[2 * i + 1] ?? 0) ** 2).every(
    (r) => Math.abs(r - 1) < 1e-12,
  );

// ── Shared example values for lessons 5–10 ──────────────────────────────────

/** A hand-made 3-row learned table (d = 2), small enough to check by hand. */
const T3: Matrix = [
  [0.1, -0.2],
  [0.05, 0.3],
  [-0.1, 0],
];
/** Lesson 5's illustrative learned table: 6 positions × d = 4, seeded initial values. */
const LEARNED = createLearnedPositionTable(6, 4);
const Q4: Vector = ROPE_4D.query;
const K4: Vector = ROPE_4D.key;
/** Large example vectors, whose scores are in the millions: absolute tolerances break here. */
const BIG_Q: Vector = [3000, -1200, 2500, 4000];
const BIG_K: Vector = [-2200, 3100, 1800, 2700];
const close = (a: readonly number[], b: readonly number[], tolerance = 1e-12) => a.length === b.length && a.every((value, i) => Math.abs(value - (b[i] ?? Number.NaN)) <= tolerance);
const PI = Math.PI;

/** Lesson 10's example model: the five-word vocabulary, hand-made Wq and Wk (4 × 2), and an 8-row learned table. */
export const PIPELINE_MODEL: PipelineModel = {
  vocabulary: ORDER_VOCABULARY,
  embeddings: ORDER_VOCABULARY.map((token) => ORDER_VOCABULARY_EMBEDDINGS[token]),
  wq: PIPELINE_WQ,
  wk: PIPELINE_WK,
  learnedTable: createLearnedPositionTable(8, 4),
};

// ── Reference tests ──────────────────────────────────────────────────────────

export const COURSE_TESTS: Readonly<Record<CourseLessonId, readonly CourseTest[]>> = {
  "position-vectors": [
    { call: "positionIndices(5)", expected: { kind: "value", value: [0, 1, 2, 3, 4] }, why: "Five tokens; counting starts at 0, so the last position is 4.", run: () => positionIndices(5) },
    { call: "positionIndices(1)", expected: { kind: "value", value: [0] }, why: "A single token sits at position 0.", run: () => positionIndices(1) },
    {
      call: "createPositionVector([0.05, 0, 0.1, -0.05], 4)",
      expected: { kind: "value", value: [0.05, 0, 0.1, -0.05] },
      why: "Four finite numbers for d_model = 4: accepted and copied unchanged.",
      run: () => createPositionVector([0.05, 0, 0.1, -0.05], 4),
    },
    {
      call: "createPositionVector([1, 2, 3], 4)",
      expected: { kind: "throws", problem: "length-mismatch" },
      why: "Three components cannot be added to a 4-dimensional token embedding.",
      run: () => createPositionVector([1, 2, 3], 4),
    },
    { call: "createPositionVector([], 2)", expected: { kind: "throws", problem: "empty-vector" }, why: "An empty list is not a vector.", run: () => createPositionVector([], 2) },
    {
      call: "createPositionVector([1, NaN], 2)",
      expected: { kind: "throws", problem: "non-finite" },
      why: "NaN would turn every sum it touches into NaN.",
      run: () => createPositionVector([1, Number.NaN], 2),
    },
    { call: "createPositionVector([1], 0)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "d_model is at least 1.", run: () => createPositionVector([1], 0) },
    { call: "positionIndices(0)", expected: { kind: "throws", problem: "invalid-position" }, why: "A sequence has at least one token.", run: () => positionIndices(0) },
    { call: "positionIndices(2.5)", expected: { kind: "throws", problem: "invalid-position" }, why: "Tokens are counted in whole numbers.", run: () => positionIndices(2.5) },
  ],
  sinusoidal: [
    { call: "angularFrequency(0, 4)", expected: { kind: "value", value: 1 }, why: "Pair 0: 10000^(−0/4) = 10000⁰ = 1 radian per position.", run: () => angularFrequency(0, 4) },
    { call: "angularFrequency(1, 4)", expected: { kind: "value", value: 0.01 }, why: "Pair 1: 10000^(−2/4) = 1/√10000 = 1/100.", run: () => angularFrequency(1, 4) },
    { call: "createSinusoidalEncoding(0, 4)", expected: { kind: "value", value: [0, 1, 0, 1] }, why: "At position 0 every angle is 0: sin 0 = 0 and cos 0 = 1.", run: () => createSinusoidalEncoding(0, 4) },
    {
      call: "createSinusoidalEncoding(1, 2)",
      expected: { kind: "value", value: [sin(1), cos(1)], display: "[sin 1, cos 1] ≈ [0.8415, 0.5403]" },
      why: "d = 2 has one pair with ω = 1, so the angle is 1 × 1 = 1 radian.",
      run: () => createSinusoidalEncoding(1, 2),
    },
    {
      call: "createSinusoidalEncoding(2, 4)",
      expected: { kind: "value", value: [sin(2), cos(2), sin(0.02), cos(0.02)], display: "≈ [0.9093, −0.4161, 0.02, 0.9998]" },
      why: "Pair 0 turns 2 × 1 = 2 radians; pair 1 only 2 × 0.01 = 0.02.",
      run: () => createSinusoidalEncoding(2, 4),
    },
    {
      call: "createSinusoidalEncoding(1, 3)",
      expected: { kind: "value", value: [sin(1), cos(1), sin(10000 ** (-2 / 3))], display: "≈ [0.8415, 0.5403, 0.0022]" },
      why: "Odd d: pair 1 has ω = 10000^(−2/3) ≈ 0.00215, and only its sine fits in 3 dimensions.",
      run: () => createSinusoidalEncoding(1, 3),
    },
    {
      call: "sinusoidalValue(5, 7, 16)",
      expected: { kind: "value", value: cos(5 / 10000 ** (6 / 16)), display: "cos(5 / 10000^(6/16)) ≈ 0.9875" },
      why: "Dimension 7 is odd, so it is the cosine of pair 3, with exponent 2·3/16 = 6/16.",
      run: () => sinusoidalValue(5, 7, 16),
    },
    { call: "dimensionRole(5, 8)", expected: { kind: "value", value: { pair: 2, fn: "cos" } }, why: "5 = 2·2 + 1: the cosine of pair 2.", run: () => dimensionRole(5, 8) },
    {
      call: "every pair of createSinusoidalEncoding(37, 64) has sin² + cos² = 1",
      expected: { kind: "value", value: true },
      why: "Each pair is a point on the unit circle, whatever the position.",
      run: () => pairsOnUnitCircle(createSinusoidalEncoding(37, 64)),
    },
    { call: "createSinusoidalEncoding(0, 0)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "A vector needs at least one dimension.", run: () => createSinusoidalEncoding(0, 0) },
    { call: "createSinusoidalEncoding(-1, 4)", expected: { kind: "throws", problem: "invalid-position" }, why: "Positions start at 0.", run: () => createSinusoidalEncoding(-1, 4) },
    { call: "angularFrequency(2, 4)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "d = 4 has pairs 0 and 1 only.", run: () => angularFrequency(2, 4) },
  ],
  "encoding-matrix": [
    { call: "createPositionalEncodingMatrix(1, 4)", expected: { kind: "value", value: [[0, 1, 0, 1]] }, why: "One row, for position 0.", run: () => createPositionalEncodingMatrix(1, 4) },
    {
      call: "createPositionalEncodingMatrix(3, 2)",
      expected: { kind: "value", value: [[0, 1], [sin(1), cos(1)], [sin(2), cos(2)]], display: "[[0, 1], [sin 1, cos 1], [sin 2, cos 2]]" },
      why: "Row p is PE(p); with d = 2 the only pair has ω = 1.",
      run: () => createPositionalEncodingMatrix(3, 2),
    },
    {
      call: "shape of createPositionalEncodingMatrix(6, 8)",
      expected: { kind: "value", value: { rows: 6, columns: 8, sameWidth: true } },
      why: "Rows are positions (6), columns are dimensions (8), and every row has the same width.",
      run: () => {
        const m = createPositionalEncodingMatrix(6, 8);
        return { rows: m.length, columns: m[0]?.length ?? 0, sameWidth: m.every((row) => row.length === 8) };
      },
    },
    {
      call: "createPositionalEncodingMatrix(6, 8)[5][3]",
      expected: { kind: "value", value: cos(0.5), display: "cos 0.5 ≈ 0.8776" },
      why: "Row 5, column 3: the cosine of pair 1, whose ω = 10000^(−2/8) = 0.1, so cos(5 × 0.1).",
      run: () => createPositionalEncodingMatrix(6, 8)[5]?.[3],
    },
    {
      call: "every row p equals createSinusoidalEncoding(p, 8)",
      expected: { kind: "value", value: true },
      why: "The matrix is just the position vectors stacked in order.",
      run: () => createPositionalEncodingMatrix(10, 8).every((row, p) => JSON.stringify(row) === JSON.stringify(createSinusoidalEncoding(p, 8))),
    },
    {
      call: "column 0 is sin(p) for every row p",
      expected: { kind: "value", value: true },
      why: "Dimension 0 is the sine of pair 0, which turns 1 radian per position.",
      run: () => createPositionalEncodingMatrix(10, 4).every((row, p) => row[0] === sin(p)),
    },
    {
      call: "getPositionVector(createPositionalEncodingMatrix(3, 2), 2)",
      expected: { kind: "value", value: [sin(2), cos(2)], display: "[sin 2, cos 2]" },
      why: "Row 2 is the last row of a 3-row table.",
      run: () => getPositionVector(createPositionalEncodingMatrix(3, 2), 2),
    },
    {
      call: "getPositionVector(createPositionalEncodingMatrix(3, 2), 3)",
      expected: { kind: "throws", problem: "too-long" },
      why: "A 3-row table covers positions 0 to 2.",
      run: () => getPositionVector(createPositionalEncodingMatrix(3, 2), 3),
    },
    { call: "createPositionalEncodingMatrix(0, 4)", expected: { kind: "throws", problem: "invalid-position" }, why: "A sequence has at least one position.", run: () => createPositionalEncodingMatrix(0, 4) },
    { call: "createPositionalEncodingMatrix(2.5, 4)", expected: { kind: "throws", problem: "invalid-position" }, why: "Sequence lengths are whole numbers.", run: () => createPositionalEncodingMatrix(2.5, 4) },
    {
      call: `createPositionalEncodingMatrix(${MAX_SEQUENCE_LENGTH + 1}, 4)`,
      expected: { kind: "throws", problem: "too-long" },
      why: `This lab builds tables of at most ${MAX_SEQUENCE_LENGTH.toLocaleString("en-US")} positions.`,
      run: () => createPositionalEncodingMatrix(MAX_SEQUENCE_LENGTH + 1, 4),
    },
  ],
  "adding-positions": [
    {
      call: "addPositionToEmbedding(dog, PE(0))",
      expected: { kind: "value", value: [0.9, 1.1, 0.3, 0.8] },
      why: "[0.9, 0.1, 0.3, −0.2] + [0, 1, 0, 1], component by component.",
      run: () => addPositionToEmbedding(DOG, createSinusoidalEncoding(0, 4)),
    },
    { call: "addPositionToEmbedding([1, 2], [0.5, -1])", expected: { kind: "value", value: [1.5, 1] }, why: "[1 + 0.5, 2 − 1].", run: () => addPositionToEmbedding([1, 2], [0.5, -1]) },
    {
      call: "addPositionalEncodings([dog, bites], PE(2, 4))[1]",
      expected: { kind: "value", value: [-0.1 + sin(1), 0.8 + cos(1), -0.3 + sin(0.01), 0.4 + cos(0.01)], display: "≈ [0.7415, 1.3403, −0.29, 1.4]" },
      why: "bites is at position 1: [−0.1 + sin 1, 0.8 + cos 1, −0.3 + sin 0.01, 0.4 + cos 0.01].",
      run: () => addPositionalEncodings([DOG, BITES], createPositionalEncodingMatrix(2, 4))[1],
    },
    {
      call: "X[0] equals X[3] for “the dog bites the man”",
      expected: { kind: "value", value: false },
      why: "Both are “the”, with the same E row, but PE(0) ≠ PE(3).",
      run: () => {
        const X = addPositionalEncodings(SENTENCE.map(embed), createPositionalEncodingMatrix(5, 4));
        return JSON.stringify(X[0]) === JSON.stringify(X[3]);
      },
    },
    {
      call: "E is unchanged after the addition",
      expected: { kind: "value", value: true },
      why: "The functions return new vectors; the embedding table itself is never modified.",
      run: () => {
        const before = JSON.stringify(THE);
        addPositionalEncodings([THE, THE], createPositionalEncodingMatrix(2, 4));
        return JSON.stringify(THE) === before;
      },
    },
    {
      call: "addPositionToEmbedding([1, 2], [1, 2, 3])",
      expected: { kind: "throws", problem: "length-mismatch" },
      why: "The third component has no partner.",
      run: () => addPositionToEmbedding([1, 2], [1, 2, 3]),
    },
    { call: "addPositionToEmbedding([], [])", expected: { kind: "throws", problem: "empty-vector" }, why: "There is nothing to add.", run: () => addPositionToEmbedding([], []) },
    {
      call: "addPositionalEncodings(3 tokens, PE(2, 4))",
      expected: { kind: "throws", problem: "too-long" },
      why: "Position 2 has no row in a 2-row matrix.",
      run: () => addPositionalEncodings([DOG, BITES, THE], createPositionalEncodingMatrix(2, 4)),
    },
    { call: "addPositionalEncodings([], PE(2, 4))", expected: { kind: "throws", problem: "empty-sequence" }, why: "No tokens, no inputs.", run: () => addPositionalEncodings([], createPositionalEncodingMatrix(2, 4)) },
    {
      call: "addPositionalEncodings([[1, 2]], [[1, 2, 3]])",
      expected: { kind: "throws", problem: "length-mismatch" },
      why: "A 2-dimensional token and a 3-dimensional position vector cannot be added.",
      run: () => addPositionalEncodings([[1, 2]], [[1, 2, 3]]),
    },
  ],
  "learned-positions": [
    {
      call: "shape of createLearnedPositionTable(6, 4)",
      expected: { kind: "value", value: { rows: 6, columns: 4, small: true } },
      why: `One row per supported position (6), one column per dimension (4), every value within ±${INITIAL_SCALE} before training.`,
      run: () => {
        const table = createLearnedPositionTable(6, 4);
        return { rows: table.length, columns: table[0]?.length ?? 0, small: table.every((row) => row.length === 4 && row.every((v) => Math.abs(v) <= INITIAL_SCALE)) };
      },
    },
    {
      call: "createLearnedPositionTable(4, 3, 7) is the same on every call",
      expected: { kind: "value", value: true },
      why: "The illustrative values come from a seeded generator, so the same seed gives the same table.",
      run: () => JSON.stringify(createLearnedPositionTable(4, 3, 7)) === JSON.stringify(createLearnedPositionTable(4, 3, 7)),
    },
    { call: "lookupPosition(T, 1)", expected: { kind: "value", value: [0.05, 0.3] }, why: "T = [[0.1, −0.2], [0.05, 0.3], [−0.1, 0]]; row 1 is the second row.", run: () => lookupPosition(T3, 1) },
    { call: "lookupPosition(T, 0)", expected: { kind: "value", value: [0.1, -0.2] }, why: "Position 0 reads the first row.", run: () => lookupPosition(T3, 0) },
    {
      call: "addPositionToEmbedding([1, 2], lookupPosition(T, 1))",
      expected: { kind: "value", value: [1.05, 2.3] },
      why: "[1 + 0.05, 2 + 0.3]: a learned vector is added exactly like a sinusoidal one.",
      run: () => addPositionToEmbedding([1, 2], lookupPosition(T3, 1)),
    },
    {
      call: "updatePositionRow(T, 1, [0.5, -1], 0.1)",
      expected: { kind: "value", value: [[0.1, -0.2], [0, 0.4], [-0.1, 0]] },
      why: "Row 1 moves by −0.1 × [0.5, −1] = [−0.05, 0.1]; rows 0 and 2 were not used and stay the same.",
      run: () => updatePositionRow(T3, 1, [0.5, -1], 0.1),
    },
    {
      call: "addPositionalEncodings(5 tokens, 6-row table) has 5 rows",
      expected: { kind: "value", value: 5 },
      why: "Each of the 5 tokens takes the row of its own position; row 5 is not needed.",
      run: () => addPositionalEncodings(SENTENCE.map(embed), LEARNED).length,
    },
    { call: "lookupPosition(T, 3)", expected: { kind: "throws", problem: "too-long" }, why: "A 3-row table has rows for positions 0, 1 and 2 only: this is the maximum length.", run: () => lookupPosition(T3, 3) },
    {
      call: "addPositionalEncodings(7 tokens, 6-row table)",
      expected: { kind: "throws", problem: "too-long" },
      why: "Position 6 has no learned row, so a 7-token sequence cannot be encoded.",
      run: () => addPositionalEncodings([...SENTENCE, "big", "dog"].map((t) => embed(t as OrderVocabularyToken)), LEARNED),
    },
    { call: "lookupPosition(T, -1)", expected: { kind: "throws", problem: "invalid-position" }, why: "Positions start at 0.", run: () => lookupPosition(T3, -1) },
    { call: "lookupPosition(T, 1.5)", expected: { kind: "throws", problem: "invalid-position" }, why: "There is no position between 1 and 2.", run: () => lookupPosition(T3, 1.5) },
    {
      call: "updatePositionRow(T, 0, [1, 1], 0)",
      expected: { kind: "throws", problem: "invalid-learning-rate" },
      why: "A learning rate of 0 would not change anything; it must be above 0.",
      run: () => updatePositionRow(T3, 0, [1, 1], 0),
    },
  ],
  rotation: [
    { call: "rotateVectorPair(1, 0, π/2)", expected: { kind: "value", value: [0, 1] }, why: "A quarter turn anticlockwise takes the x-axis to the y-axis: cos(π/2) = 0, sin(π/2) = 1.", run: () => rotateVectorPair(1, 0, PI / 2) },
    { call: "rotateVectorPair(0, 1, π/2)", expected: { kind: "value", value: [-1, 0] }, why: "x′ = 0 · 0 − 1 · 1 = −1, y′ = 0 · 1 + 1 · 0 = 0.", run: () => rotateVectorPair(0, 1, PI / 2) },
    { call: "rotateVectorPair(1, 0, −π/2)", expected: { kind: "value", value: [0, -1] }, why: "A negative angle turns clockwise: sin(−π/2) = −1.", run: () => rotateVectorPair(1, 0, -PI / 2) },
    {
      call: "rotateVectorPair(2, 1, 0.5)",
      expected: { kind: "value", value: [2 * Math.cos(0.5) - Math.sin(0.5), 2 * Math.sin(0.5) + Math.cos(0.5)], display: "[2 cos 0.5 − sin 0.5, 2 sin 0.5 + cos 0.5] ≈ [1.2757, 1.8364]" },
      why: "x′ = x cos θ − y sin θ and y′ = x sin θ + y cos θ with x = 2, y = 1, θ = 0.5.",
      run: () => rotateVectorPair(2, 1, 0.5),
    },
    { call: "rotateVectorPair(3, 4, 0)", expected: { kind: "value", value: [3, 4] }, why: "cos 0 = 1 and sin 0 = 0: the identity.", run: () => rotateVectorPair(3, 4, 0) },
    {
      call: "length of rotateVectorPair(3, 4, 1.234)",
      expected: { kind: "value", value: 5 },
      why: "Rotation changes direction only: √(3² + 4²) = 5 before and after.",
      run: () => Math.hypot(...rotateVectorPair(3, 4, 1.234)),
    },
    {
      call: "rotating by 0.4 and then by 1.1 equals rotating by 1.5",
      expected: { kind: "value", value: true },
      why: "Rotations compose by adding their angles: R(b) R(a) = R(a + b).",
      run: () => close(rotateVectorPair(...rotateVectorPair(0.8, -1.3, 0.4), 1.1), rotateVectorPair(0.8, -1.3, 1.5)),
    },
    {
      call: "rotating by 2π returns the starting point",
      expected: { kind: "value", value: true },
      why: "A full turn: cos 2π = 1, sin 2π = 0 (up to rounding).",
      run: () => close(rotateVectorPair(0.8, -1.3, 2 * PI), [0.8, -1.3]),
    },
    {
      call: "two vectors turned by the same angle keep their dot product",
      expected: { kind: "value", value: true },
      why: "Both turn together, so the angle between them, and their lengths, are unchanged: [1, 2] · [−0.5, 0.25] = 0 before and after.",
      run: () => {
        const [ax, ay] = rotateVectorPair(1, 2, 0.9);
        const [bx, by] = rotateVectorPair(-0.5, 0.25, 0.9);
        return Math.abs(ax * bx + ay * by - 0) < 1e-12;
      },
    },
    { call: "rotateVectorPair(1, 0, NaN)", expected: { kind: "throws", problem: "non-finite" }, why: "NaN has no cosine; the result would be meaningless.", run: () => rotateVectorPair(1, 0, Number.NaN) },
    { call: "rotateVectorPair(Infinity, 0, 1)", expected: { kind: "throws", problem: "non-finite" }, why: "Infinity is not a coordinate.", run: () => rotateVectorPair(Number.POSITIVE_INFINITY, 0, 1) },
  ],
  rope: [
    { call: "ropeFrequencies(8)", expected: { kind: "value", value: [1, 0.1, 0.01, 0.001] }, why: "θᵢ = 10000^(−2i/8) for i = 0 … 3: 10000⁰, 10000^(−1/4), 10000^(−1/2), 10000^(−3/4).", run: () => ropeFrequencies(8) },
    {
      call: "ropeFrequencies(8, 100)",
      expected: { kind: "value", value: [1, 100 ** -0.25, 0.1, 100 ** -0.75], display: "[1, 100^(−1/4), 0.1, 100^(−3/4)] ≈ [1, 0.3162, 0.1, 0.0316]" },
      why: "A smaller base makes the slow pairs turn faster: the last pair is 100^(−3/4) instead of 10000^(−3/4).",
      run: () => ropeFrequencies(8, 100),
    },
    { call: "ropeAngles(3, 8)", expected: { kind: "value", value: [3, 0.3, 0.03, 0.003] }, why: "Each pair's angle is the position times its frequency: 3 × θᵢ.", run: () => ropeAngles(3, 8) },
    { call: "ropePairs(6)", expected: { kind: "value", value: [[0, 1], [2, 3], [4, 5]] }, why: "Interleaved: pair i is dimensions (2i, 2i + 1).", run: () => ropePairs(6) },
    { call: "ropePairs(6, \"split-half\")", expected: { kind: "value", value: [[0, 3], [1, 4], [2, 5]] }, why: "Split-half: pair i is dimensions (i, i + d/2).", run: () => ropePairs(6, "split-half") },
    {
      call: "applyRoPE([1, 0, 1, 0], 1)",
      expected: { kind: "value", value: [Math.cos(1), Math.sin(1), Math.cos(0.01), Math.sin(0.01)], display: "[cos 1, sin 1, cos 0.01, sin 0.01]" },
      why: "d = 4: pair 0 turns by 1 × 1 radian, pair 1 by 1 × 0.01. A point (1, 0) turned by φ lands on (cos φ, sin φ).",
      run: () => applyRoPE([1, 0, 1, 0], 1),
    },
    { call: "applyRoPE([0.3, -0.7, 1.2, 0.5], 0)", expected: { kind: "value", value: [0.3, -0.7, 1.2, 0.5] }, why: "At position 0 every angle is 0, so nothing moves.", run: () => applyRoPE([0.3, -0.7, 1.2, 0.5], 0) },
    {
      call: "length of applyRoPE([1, 2, 3, 4], 37)",
      expected: { kind: "value", value: Math.sqrt(30), display: "√30 ≈ 5.4772" },
      why: "Each pair keeps its length, so the whole vector does: √(1 + 4 + 9 + 16).",
      run: () => norm(applyRoPE([1, 2, 3, 4], 37)),
    },
    {
      call: "split-half on reordered coordinates = interleaved, reordered",
      expected: { kind: "value", value: true },
      why: "The two layouts are the same rotations applied to coordinates stored in a different order.",
      run: () => close(applyRoPE(toSplitHalfLayout([1, 2, 3, 4, 5, 6]), 7, { pairing: "split-half" }), toSplitHalfLayout(applyRoPE([1, 2, 3, 4, 5, 6], 7))),
    },
    { call: "applyRoPE([1, 2, 3], 1)", expected: { kind: "throws", problem: "odd-dimension" }, why: "Rotations act on pairs; 3 dimensions leave one coordinate without a partner.", run: () => applyRoPE([1, 2, 3], 1) },
    { call: "applyRoPE([1, 2], -1)", expected: { kind: "throws", problem: "invalid-position" }, why: "Positions start at 0.", run: () => applyRoPE([1, 2], -1) },
    { call: "ropeFrequencies(4, 1)", expected: { kind: "throws", problem: "invalid-base" }, why: "With base 1 every pair would have frequency 1; the base must be above 1.", run: () => ropeFrequencies(4, 1) },
  ],
  "rope-query-key": [
    { call: "calculateAttentionScore([1, 2], [3, 4])", expected: { kind: "value", value: 11 }, why: "1 × 3 + 2 × 4.", run: () => calculateAttentionScore([1, 2], [3, 4]) },
    {
      call: "calculateAttentionScore([1, 2, 3, 4], [1, 1, 1, 1], { scaled: true })",
      expected: { kind: "value", value: 5 },
      why: "The dot product is 10; d_k = 4, so it is divided by √4 = 2.",
      run: () => calculateAttentionScore([1, 2, 3, 4], [1, 1, 1, 1], { scaled: true }),
    },
    {
      call: "applyRoPEToQueryKey([1, 0], [1, 0], 0, 3)",
      expected: { kind: "value", value: { query: [1, 0], key: [Math.cos(3), Math.sin(3)] }, display: "{ query: [1, 0], key: [cos 3, sin 3] }" },
      why: "The query is at position 0 and does not move; the key is at 3 and turns by 3 radians.",
      run: () => applyRoPEToQueryKey([1, 0], [1, 0], 0, 3),
    },
    { call: "ropeAttentionScore([1, 0], [1, 0], 0, 3)", expected: { kind: "value", value: Math.cos(3), display: "cos 3 ≈ −0.99" }, why: "[1, 0] · [cos 3, sin 3] = cos 3.", run: () => ropeAttentionScore([1, 0], [1, 0], 0, 3) },
    {
      call: "ropeAttentionScore([1, 0], [0, 1], 0, 1)",
      expected: { kind: "value", value: -Math.sin(1), display: "−sin 1 ≈ −0.8415" },
      why: "The key [0, 1] turned by 1 radian is [−sin 1, cos 1]; its dot product with [1, 0] is −sin 1.",
      run: () => ropeAttentionScore([1, 0], [0, 1], 0, 1),
    },
    {
      call: "ropeAttentionScore([1, 0], [1, 0], 0, 1, { scaled: true })",
      expected: { kind: "value", value: Math.cos(1) / Math.SQRT2, display: "cos 1 / √2 ≈ 0.3821" },
      why: "The rotated dot product cos 1, divided by √d_k = √2.",
      run: () => ropeAttentionScore([1, 0], [1, 0], 0, 1, { scaled: true }),
    },
    {
      call: "ropeAttentionScore(q, k, 2, 2) equals q · k",
      expected: { kind: "value", value: true },
      why: "At the same position both vectors turn by the same angles, which leaves their dot product unchanged.",
      run: () => scoresMatch(ropeAttentionScore(Q4, K4, 2, 2), calculateAttentionScore(Q4, K4)),
    },
    {
      call: "RoPE keeps |q| and |k|",
      expected: { kind: "value", value: true },
      why: "Rotation changes direction only, so the score changes because the angle between q and k changes, not their lengths.",
      run: () => {
        const rotated = applyRoPEToQueryKey(Q4, K4, 7, 11);
        return Math.abs(norm(rotated.query) - norm(Q4)) < 1e-12 && Math.abs(norm(rotated.key) - norm(K4)) < 1e-12;
      },
    },
    { call: "ropeAttentionScore([1, 0, 0, 0], [1, 0], 0, 1)", expected: { kind: "throws", problem: "length-mismatch" }, why: "A query and a key must have the same d_k to be compared.", run: () => ropeAttentionScore([1, 0, 0, 0], [1, 0], 0, 1) },
    { call: "calculateAttentionScore([], [])", expected: { kind: "throws", problem: "empty-vector" }, why: "There is nothing to compare.", run: () => calculateAttentionScore([], []) },
    { call: "ropeAttentionScore([1, 0], [1, 0], 0, -2)", expected: { kind: "throws", problem: "invalid-position" }, why: "The key's position must be a whole number from 0.", run: () => ropeAttentionScore([1, 0], [1, 0], 0, -2) },
  ],
  "relative-position": [
    { call: "ropeShiftCheck(q, k, 0, 1, 10).offset", expected: { kind: "value", value: 1 }, why: "The key is one position after the query: n − m = 1 − 0.", run: () => ropeShiftCheck(Q4, K4, 0, 1, 10).offset },
    { call: "ropeShiftCheck(q, k, 0, 1, 10).matches", expected: { kind: "value", value: true }, why: "Positions (0, 1) and (10, 11) have the same offset, so RoPE gives the same score.", run: () => ropeShiftCheck(Q4, K4, 0, 1, 10).matches },
    {
      call: "ropeShiftCheck(q, k, 3, 0, 5): offset and match",
      expected: { kind: "value", value: { offset: -3, matches: true } },
      why: "A key before the query gives a negative offset; (3, 0) and (8, 5) share it.",
      run: () => {
        const check = ropeShiftCheck(Q4, K4, 3, 0, 5);
        return { offset: check.offset, matches: check.matches };
      },
    },
    {
      call: "ropeShiftCheck(q, k, 0, 1, 500).difference < 1e-12",
      expected: { kind: "value", value: true },
      why: "In exact arithmetic the difference is 0; in floating point it is at most a rounding error.",
      run: () => ropeShiftCheck(Q4, K4, 0, 1, 500).difference < 1e-12,
    },
    {
      call: "score(0, 1) and score(0, 2) match",
      expected: { kind: "value", value: false },
      why: "Different offsets (1 and 2) turn the pairs by different relative angles, so the scores differ.",
      run: () => scoresMatch(ropeAttentionScore(Q4, K4, 0, 1), ropeAttentionScore(Q4, K4, 0, 2)),
    },
    {
      call: "moving only the key: score(0, 1) and score(0, 6) match",
      expected: { kind: "value", value: false },
      why: "Shifting one position changes the offset from 1 to 6. Only a shift of both positions keeps the score.",
      run: () => scoresMatch(ropeAttentionScore(Q4, K4, 0, 1), ropeAttentionScore(Q4, K4, 0, 6)),
    },
    {
      call: "large vectors, shift 500: matches, and the difference exceeds 1e-9",
      expected: { kind: "value", value: { matches: true, aboveAbsolute: true } },
      why: "Scores near 4 million carry rounding errors near 1e-9, so the tolerance must grow with the size of the scores.",
      run: () => {
        const check = ropeShiftCheck(BIG_Q, BIG_K, 0, 1, 500);
        return { matches: check.matches, aboveAbsolute: check.difference > 1e-9 };
      },
    },
    { call: "scoresMatch(0.5, 0.5 + 1e-12)", expected: { kind: "value", value: true }, why: "A difference of 1e-12 is far below the tolerance of 1e-9.", run: () => scoresMatch(0.5, 0.5 + 1e-12) },
    { call: "scoresMatch(0.5, 0.51)", expected: { kind: "value", value: false }, why: "0.01 is a real difference, not rounding.", run: () => scoresMatch(0.5, 0.51) },
    {
      call: "shift invariance: RoPE vs added sinusoids (compareMethods)",
      expected: { kind: "value", value: { rope: true, sinusoidal: false } },
      why: "Only RoPE's score depends on the offset alone; with added sinusoids, cross terms such as e · PE(n) depend on the absolute positions.",
      run: () => {
        const results = compareMethods(Q4, K4, 1, 3, 20, createLearnedPositionTable(32, 4)).results;
        const of = (method: string) => {
          const result = results.find((r) => r.method === method);
          return result ? isShiftInvariant(result) : null;
        };
        return { rope: of("rope"), sinusoidal: of("sinusoidal") };
      },
    },
    { call: "ropeShiftCheck(q, k, 0, 1, -1)", expected: { kind: "throws", problem: "invalid-position" }, why: "Shifting by −1 would move position 0 to −1, which does not exist.", run: () => ropeShiftCheck(Q4, K4, 0, 1, -1) },
    { call: "ropeShiftCheck(q, [1, 2], 0, 1, 1)", expected: { kind: "throws", problem: "length-mismatch" }, why: "The query has 4 dimensions and the key 2.", run: () => ropeShiftCheck(Q4, [1, 2], 0, 1, 1) },
  ],
  pipeline: [
    { call: "tokenIds([the, dog, bites, the, man], vocabulary)", expected: { kind: "value", value: [0, 1, 2, 0, 3] }, why: `The vocabulary is [${ORDER_VOCABULARY.join(", ")}]; both “the” tokens get ID 0.`, run: () => tokenIds(SENTENCE, ORDER_VOCABULARY) },
    { call: "projectRows([[1, 0, 0, 0]], Wq)", expected: { kind: "value", value: [[0.5, 0.1]] }, why: "[1, 0, 0, 0] · Wq selects the first row of Wq: [n, d_model] · [d_model, d_k] = [1, 2].", run: () => projectRows([[1, 0, 0, 0]], PIPELINE_WQ) },
    {
      call: "runPositionalPipeline([dog], model, \"rope\").scores",
      expected: { kind: "value", value: [[0.116 / Math.SQRT2]], display: "[[0.116 / √2]] ≈ [[0.082]]" },
      why: "q = dog · Wq = [0.36, 0.31], k = dog · Wk = [0.46, −0.16]; at position 0 nothing rotates; (0.1656 − 0.0496) / √2.",
      run: () => runPositionalPipeline(["dog"], PIPELINE_MODEL, "rope").scores,
    },
    {
      call: "shapes for 5 tokens: X, Q, scores",
      expected: { kind: "value", value: { X: [5, 4], Q: [5, 2], scores: [5, 5] } },
      why: "X is [n, d_model], Q = X · Wq is [n, d_k], and there is one score for every (query, key) pair: [n, n].",
      run: () => {
        const r = runPositionalPipeline(SENTENCE, PIPELINE_MODEL, "rope");
        return { X: [r.inputs.length, r.dModel], Q: [r.queries.length, r.dK], scores: [r.scores.length, r.scores[0]?.length ?? 0] };
      },
    },
    {
      call: "\"none\": the two “the” rows of the score matrix are equal",
      expected: { kind: "value", value: true },
      why: "Without position information, both “the” tokens have the same X row, so the same q and k.",
      run: () => {
        const { scores } = runPositionalPipeline(SENTENCE, PIPELINE_MODEL, "none");
        return close(scores[0] ?? [], scores[3] ?? []);
      },
    },
    {
      call: "\"sinusoidal\": X[1] = E[dog] + PE(1)",
      expected: { kind: "value", value: true },
      why: "Additive methods change the input before the projections.",
      run: () => close(runPositionalPipeline(SENTENCE, PIPELINE_MODEL, "sinusoidal").inputs[1] ?? [], addPositionToEmbedding(DOG, createSinusoidalEncoding(1, 4))),
    },
    {
      call: "\"rope\": X = E (nothing is added)",
      expected: { kind: "value", value: true },
      why: "RoPE leaves the input alone and rotates q and k inside attention.",
      run: () => {
        const r = runPositionalPipeline(SENTENCE, PIPELINE_MODEL, "rope");
        return JSON.stringify(r.inputs) === JSON.stringify(r.embeddings);
      },
    },
    {
      call: "\"rope\": scores[1][4] = ropeAttentionScore(Q[1], K[4], 1, 4, scaled)",
      expected: { kind: "value", value: true },
      why: "The score matrix is lesson 8's score for every (query, key) pair, each rotated for its own position.",
      run: () => {
        const r = runPositionalPipeline(SENTENCE, PIPELINE_MODEL, "rope");
        return scoresMatch(r.scores[1]?.[4] ?? Number.NaN, ropeAttentionScore(r.queries[1] ?? [], r.keys[4] ?? [], 1, 4, { scaled: true }));
      },
    },
    {
      call: "\"rope\": dog→bites at (0, 1) and at (2, 3) score the same",
      expected: { kind: "value", value: true },
      why: "Same tokens, same offset of 1: lesson 9's property, now through the projections.",
      run: () =>
        scoresMatch(
          runPositionalPipeline(["dog", "bites", "man"], PIPELINE_MODEL, "rope").scores[0]?.[1] ?? Number.NaN,
          runPositionalPipeline(["man", "big", "dog", "bites"], PIPELINE_MODEL, "rope").scores[2]?.[3] ?? Number.NaN,
        ),
    },
    { call: "tokenIds([the, cat], vocabulary)", expected: { kind: "throws", problem: "unknown-token" }, why: "“cat” has no ID, so it has no embedding.", run: () => tokenIds(["the", "cat"], ORDER_VOCABULARY) },
    { call: "projectRows([[1, 2, 3]], Wq)", expected: { kind: "throws", problem: "length-mismatch" }, why: "Wq has 4 rows, so it needs inputs of 4 numbers.", run: () => projectRows([[1, 2, 3]], PIPELINE_WQ) },
    {
      call: "\"learned\" with 9 tokens and an 8-row table",
      expected: { kind: "throws", problem: "too-long" },
      why: "Position 8 has no learned row.",
      run: () => runPositionalPipeline(["the", "big", "dog", "bites", "the", "big", "man", "the", "dog"], PIPELINE_MODEL, "learned"),
    },
    { call: "runPositionalPipeline([], model, \"none\")", expected: { kind: "throws", problem: "empty-sequence" }, why: "No tokens, nothing to score.", run: () => runPositionalPipeline([], PIPELINE_MODEL, "none") },
  ],
};

// ── Runners: the lesson's code on the learner's input ────────────────────────

const wholeNumber = (text: string): number | null => (/^\s*\d+\s*$/.test(text) ? Number(text) : null);
const fail = (error: unknown): RunnerOutput => ({ ok: false, message: error instanceof Error ? error.message : String(error) });
const words = (text: string) => text.trim().toLowerCase().split(/\s+/).filter((word) => word !== "");
const isVocabularyToken = (word: string): word is OrderVocabularyToken => (ORDER_VOCABULARY as readonly string[]).includes(word);
const fmt = (v: Vector) => formatVector(v, 4);

/** Largest number of tokens a runner accepts, to keep the output readable. */
const MAX_RUNNER_TOKENS = 12;
/** Largest d_model the sinusoidal runner prints dimension by dimension. */
const MAX_PRINTED_D = 16;
/** Largest number of matrix values printed row by row. */
const MAX_PRINTED_VALUES = 128;
/** Largest learned table the runner prints row by row. */
const MAX_PRINTED_ROWS = 16;
/** Most tokens the pipeline runner accepts: one more than its learned table, so the limit can be seen. */
const MAX_PIPELINE_TOKENS = 10;
const degrees = (radians: number) => (radians * 180) / Math.PI;
/** Rounding residue such as cos(π/2) ≈ 6e−17, shown as 0 in the rotation working. */
const tidy = (value: number) => (Math.abs(value) < 1e-12 ? 0 : value);
/** Every digit JavaScript stores, with a typographic minus: used where rounding is the point. */
const allDigits = (value: number) => String(value).replace("-", "−");

/** The words of a sentence, if every one is in the example vocabulary. */
function vocabularyTokens(sentence: string, max = MAX_RUNNER_TOKENS): { ok: true; tokens: OrderVocabularyToken[] } | { ok: false; message: string } {
  const tokens = words(sentence);
  if (tokens.length === 0) return { ok: false, message: "Type at least one word." };
  if (tokens.length > max) return { ok: false, message: `Use at most ${max} words.` };
  const unknown = tokens.find((token) => !isVocabularyToken(token));
  if (unknown !== undefined) return { ok: false, message: `“${unknown}” has no example embedding. Use: ${ORDER_VOCABULARY.join(", ")}.` };
  return { ok: true, tokens: tokens.filter(isVocabularyToken) };
}

/** A positive decimal such as 10000 or 0.5; null otherwise. */
function positiveNumber(text: string): number | null {
  const trimmed = text.trim().replaceAll(",", "");
  if (!/^\d+(\.\d+)?$/.test(trimmed)) return null;
  const value = Number(trimmed);
  return value > 0 && Number.isFinite(value) ? value : null;
}

/**
 * An angle in radians: a decimal ("0.5", "−1.2") or a multiple of π ("pi", "pi/2", "-3pi/4",
 * "2π"). Parsed by pattern, never evaluated.
 */
export function parseAngle(text: string): number | null {
  const trimmed = text.trim().toLowerCase().replace("−", "-").replaceAll(" ", "");
  const decimal = /^-?(\d+(\.\d+)?|\.\d+)$/;
  if (decimal.test(trimmed)) return Number(trimmed);
  const match = /^(-)?(\d+(?:\.\d+)?)?\*?(?:pi|π)(?:\/(\d+))?$/.exec(trimmed);
  if (!match) return null;
  const [, minus, factor, divisor] = match;
  if (divisor !== undefined && Number(divisor) === 0) return null;
  return (minus ? -1 : 1) * Number(factor ?? 1) * Math.PI / Number(divisor ?? 1);
}

export const RUNNERS: Readonly<Record<CourseLessonId, RunnerSpec>> = {
  "position-vectors": {
    intro: "Numbers the tokens of a sentence from 0, then checks whether the vector you type is a valid position vector for the d_model you choose.",
    inputs: [
      { label: "Sentence", defaultValue: "the dog bites the man" },
      { label: "Position vector", defaultValue: "0.05, 0, 0.1, -0.05" },
      { label: "d_model", defaultValue: "4" },
    ],
    samples: [
      { label: "Valid", values: ["the dog bites the man", "0.05, 0, 0.1, -0.05", "4"] },
      { label: "Too short", values: ["dog bites man", "0.05, 0, 0.1", "4"] },
      { label: "Too long", values: ["man bites dog", "1, 2, 3", "2"] },
      { label: "d_model = 1", values: ["hello", "0.5", "1"] },
    ],
    run: ([sentence = "", vectorText = "", dText = ""]) => {
      const tokens = words(sentence);
      if (tokens.length === 0) return { ok: false, message: "Type a sentence of at least one word." };
      if (tokens.length > MAX_RUNNER_TOKENS) return { ok: false, message: `Use at most ${MAX_RUNNER_TOKENS} words.` };
      const d = wholeNumber(dText);
      if (d === null) return { ok: false, message: "d_model must be a whole number, for example 4." };
      const rows = [
        { label: "sequence length", value: String(tokens.length) },
        { label: "positionIndices", value: `[${positionIndices(tokens.length).join(", ")}]` },
        ...tokens.map((token, position) => ({ label: `position ${position}`, value: token })),
      ];
      const parsed = parseVectorText(vectorText);
      if (!parsed.ok) return { ok: true, rows: [...rows, { label: "position vector", value: `✗ ${parsed.detail}` }] };
      try {
        const vector = createPositionVector(parsed.vector, d);
        return {
          ok: true,
          rows: [
            ...rows,
            { label: "createPositionVector", value: `✓ ${vector.length} components for d_model = ${d}: ${fmt(vector)}` },
            ...vector.map((value, i) => ({ label: `component ${i}`, value: formatWorking(value) })),
          ],
        };
      } catch (error) {
        if (!(error instanceof PositionalError)) throw error;
        return { ok: true, rows: [...rows, { label: "createPositionVector", value: `✗ ${error.problem}: ${error.message}` }] };
      }
    },
  },
  sinusoidal: {
    intro: `Builds PE(pos) one dimension at a time and shows each frequency, angle, sine or cosine. Up to d_model = ${MAX_PRINTED_D}.`,
    inputs: [
      { label: "Position pos", defaultValue: "2" },
      { label: "d_model", defaultValue: "4" },
    ],
    samples: [
      { label: "pos 0", values: ["0", "4"] },
      { label: "pos 2, d 4", values: ["2", "4"] },
      { label: "Odd d = 5", values: ["2", "5"] },
      { label: "pos 100, d 8", values: ["100", "8"] },
    ],
    run: ([posText = "", dText = ""]) => {
      const position = wholeNumber(posText);
      const d = wholeNumber(dText);
      if (position === null || d === null) return { ok: false, message: "Use whole numbers: a position from 0 and a d_model of at least 1." };
      if (d > MAX_PRINTED_D) return { ok: false, message: `Use a d_model of at most ${MAX_PRINTED_D} here, so every dimension can be printed.` };
      try {
        const encoding = createSinusoidalEncoding(position, d);
        const steps = encoding.map((_, dimension) => {
          const w = describeSinusoidalValue(position, dimension, d);
          return {
            label: `dim ${dimension}: ${w.fn}, pair ${w.pair}`,
            value: `ω = 10000^(−${2 * w.pair}/${d}) = ${formatWorking(w.frequency)} · angle = ${position} × ω = ${formatWorking(w.angle)} · ${w.fn}(angle) = ${formatWorking(w.value)}`,
          };
        });
        const rows = [...steps, { label: `PE(${position})`, value: fmt(encoding) }];
        if (d % 2 === 1) rows.push({ label: "odd d_model", value: `Dimension ${d - 1} is a sine whose cosine partner would be dimension ${d}, outside the vector.` });
        return { ok: true, rows };
      } catch (error) {
        return fail(error);
      }
    },
  },
  "encoding-matrix": {
    intro: "Generates the full L × d matrix, prints its rows when it is small, and shows the working behind the cell you select.",
    inputs: [
      { label: "Sequence length L", defaultValue: "6" },
      { label: "d_model", defaultValue: "8" },
      { label: "Cell (position, dimension)", defaultValue: "5, 3" },
    ],
    samples: [
      { label: "6 × 8", values: ["6", "8", "5, 3"] },
      { label: "One row", values: ["1", "4", "0, 1"] },
      { label: "Odd d", values: ["4", "5", "3, 4"] },
      { label: "Cell outside", values: ["3", "2", "3, 0"] },
      { label: "Large (size only)", values: ["2048", "512", "2047, 511"] },
    ],
    run: ([lText = "", dText = "", cellText = ""]) => {
      const length = wholeNumber(lText);
      const d = wholeNumber(dText);
      if (length === null || d === null) return { ok: false, message: "L and d_model must be whole numbers." };
      if (length * d > 2_000_000) return { ok: false, message: "Keep L × d_model at or below 2,000,000 values in this lab." };
      try {
        const matrix = createPositionalEncodingMatrix(length, d);
        const rows = [{ label: "shape", value: `${length.toLocaleString("en-US")} × ${d.toLocaleString("en-US")} (${(length * d).toLocaleString("en-US")} values)` }];
        if (length * d <= MAX_PRINTED_VALUES) {
          matrix.forEach((row, position) => rows.push({ label: `row ${position} = PE(${position})`, value: formatVector(row, 3) }));
        } else {
          rows.push({ label: "row 0 = PE(0)", value: `${formatVector((matrix[0] ?? []).slice(0, 8), 3)}${d > 8 ? " …" : ""}` });
          rows.push({ label: `row ${length - 1}`, value: `${formatVector((matrix[length - 1] ?? []).slice(0, 8), 3)}${d > 8 ? " …" : ""}` });
          rows.push({ label: "other rows", value: `Too many to print (more than ${MAX_PRINTED_VALUES} values).` });
        }
        const cell = cellText.split(/[\s,]+/).filter((piece) => piece !== "").map(wholeNumber);
        const [position, dimension] = cell;
        if (cell.length !== 2 || position == null || dimension == null) {
          rows.push({ label: "selected cell", value: "Type the cell as two whole numbers: position, dimension." });
          return { ok: true, rows };
        }
        try {
          const row = getPositionVector(matrix, position);
          if (dimension >= row.length) throw new PositionalError("invalid-dimension", `Columns run from 0 to ${d - 1}; there is no column ${dimension}.`);
          const w = describeSinusoidalValue(position, dimension, d);
          rows.push({
            label: `M[${position}][${dimension}]`,
            value: `${w.fn} of pair ${w.pair}: ${w.fn}(${position} / 10000^(${2 * w.pair}/${d})) = ${w.fn}(${formatWorking(w.angle)}) = ${formatWorking(row[dimension] ?? 0)}`,
          });
        } catch (error) {
          if (!(error instanceof PositionalError)) throw error;
          rows.push({ label: "selected cell", value: `✗ ${error.message}` });
        }
        return { ok: true, rows };
      } catch (error) {
        return fail(error);
      }
    },
  },
  "adding-positions": {
    intro: `Looks up each word's example embedding (d = 4; vocabulary: ${ORDER_VOCABULARY.join(", ")}) and adds its sinusoidal position vector: X = E + PE.`,
    inputs: [{ label: "Sentence", defaultValue: "the dog bites the man" }],
    samples: [
      { label: "Repeated “the”", values: ["the dog bites the man"] },
      { label: "Reordered", values: ["man bites dog"] },
      { label: "Same word three times", values: ["dog dog dog"] },
      { label: "Unknown word", values: ["the cat bites"] },
    ],
    run: ([sentence = ""]) => {
      const tokens = words(sentence);
      if (tokens.length === 0) return { ok: false, message: "Type at least one word." };
      if (tokens.length > MAX_RUNNER_TOKENS) return { ok: false, message: `Use at most ${MAX_RUNNER_TOKENS} words.` };
      const unknown = tokens.find((token) => !isVocabularyToken(token));
      if (unknown !== undefined) return { ok: false, message: `“${unknown}” has no example embedding. Use: ${ORDER_VOCABULARY.join(", ")}.` };
      try {
        const known = tokens.filter(isVocabularyToken);
        const E: Matrix = known.map(embed);
        const PE = createPositionalEncodingMatrix(known.length, 4);
        const X = addPositionalEncodings(E, PE);
        const rows = known.flatMap((token, position) => [
          { label: `${position} ${token}: E`, value: fmt(E[position] ?? []) },
          { label: `${position} ${token}: + PE(${position})`, value: fmt(PE[position] ?? []) },
          { label: `${position} ${token}: = X`, value: fmt(X[position] ?? []) },
        ]);
        known.forEach((token, i) => {
          const j = known.indexOf(token, i + 1);
          if (j !== -1) rows.push({ label: `“${token}” at ${i} and ${j}`, value: "Same E row, different X: the position vectors differ." });
        });
        return { ok: true, rows };
      } catch (error) {
        return fail(error);
      }
    },
  },
  "learned-positions": {
    intro: `Builds an illustrative learned table (seeded starting values, not trained ones) with the number of rows you choose, looks up each word's row and adds it to the word's example embedding (d = 4; vocabulary: ${ORDER_VOCABULARY.join(", ")}).`,
    inputs: [
      { label: "Sentence", defaultValue: "the dog bites the man" },
      { label: "Table rows (maximum length)", defaultValue: "6" },
      { label: "Seed", defaultValue: "1" },
    ],
    samples: [
      { label: "Fits in the table", values: ["the dog bites the man", "6", "1"] },
      { label: "Longer than the table", values: ["the big dog bites the man", "4", "1"] },
      { label: "Another seed", values: ["the dog bites the man", "6", "2"] },
      { label: "One row only", values: ["dog", "1", "1"] },
    ],
    run: ([sentence = "", rowsText = "", seedText = ""]) => {
      const tokens = vocabularyTokens(sentence);
      if (!tokens.ok) return { ok: false, message: tokens.message };
      const rows = wholeNumber(rowsText);
      const seed = wholeNumber(seedText);
      if (rows === null || seed === null) return { ok: false, message: "The table size and the seed must be whole numbers." };
      if (rows > MAX_PRINTED_ROWS) return { ok: false, message: `Use at most ${MAX_PRINTED_ROWS} rows here, so the table can be printed.` };
      try {
        const table = createLearnedPositionTable(rows, 4, seed);
        const out: { label: string; value: string }[] = [
          { label: "table shape", value: `${rows} × 4: ${rows * 4} values that training would adjust (illustrative starting values)` },
          ...table.map((row, p) => ({ label: `P[${p}]`, value: fmt(row) })),
        ];
        for (let p = 0; p < tokens.tokens.length; p += 1) {
          const token = tokens.tokens[p] ?? "the";
          try {
            const position = lookupPosition(table, p);
            out.push({ label: `${p} ${token}: E + P[${p}]`, value: `${fmt(embed(token))} + ${fmt(position)} = ${fmt(addPositionToEmbedding(embed(token), position))}` });
          } catch (error) {
            if (!(error instanceof PositionalError)) throw error;
            out.push({ label: `${p} ${token}`, value: `✗ ${error.problem}: ${error.message}` });
            break;
          }
        }
        return { ok: true, rows: out };
      } catch (error) {
        return fail(error);
      }
    },
  },
  rotation: {
    intro: "Rotates the point (x, y) by θ radians, anticlockwise for positive θ, and shows the rotation matrix and every product. Angles can be decimals or multiples of π, such as pi/2 or -pi/4.",
    inputs: [
      { label: "Point (x, y)", defaultValue: "2, 1" },
      { label: "Angle θ", defaultValue: "pi/2" },
    ],
    samples: [
      { label: "Quarter turn", values: ["1, 0", "pi/2"] },
      { label: "Negative angle", values: ["1, 0", "-pi/2"] },
      { label: "θ = 0.5", values: ["2, 1", "0.5"] },
      { label: "Full turn", values: ["0.8, -1.3", "2pi"] },
    ],
    run: ([pointText = "", angleText = ""]) => {
      const parsed = parseVectorText(pointText);
      if (!parsed.ok) return { ok: false, message: parsed.detail };
      if (parsed.vector.length !== 2) return { ok: false, message: `A 2D point has 2 coordinates, not ${parsed.vector.length}.` };
      const theta = parseAngle(angleText);
      if (theta === null) return { ok: false, message: "Type the angle as a number of radians (0.5, -1.2) or a multiple of π (pi/2, -pi/4, 2pi)." };
      const [x = 0, y = 0] = parsed.vector;
      try {
        const [rawX, rawY] = rotateVectorPair(x, y, theta);
        // cos(π/2) is computed as 6.1e−17, not 0, because π/2 is itself rounded. Show such
        // rounding residue as 0, and say so.
        const raw = [Math.cos(theta), Math.sin(theta), rawX, rawY];
        const [c = 0, s = 0, rx = 0, ry = 0] = raw.map(tidy);
        const w = formatWorking;
        const tidied = raw.some((value) => value !== 0 && tidy(value) === 0);
        return {
          ok: true,
          rows: [
            { label: "θ", value: `${w(theta)} rad = ${w(degrees(theta))}° (${theta > 0 ? "anticlockwise" : theta < 0 ? "clockwise" : "no turn"})` },
            { label: "cos θ, sin θ", value: `${w(c)}, ${w(s)}` },
            { label: "R(θ)", value: `[[cos θ, −sin θ], [sin θ, cos θ]] = [[${w(c)}, ${w(-s)}], [${w(s)}, ${w(c)}]]` },
            { label: "x′ = x cos θ − y sin θ", value: `${w(x)} × ${w(c)} − ${w(y)} × ${w(s)} = ${w(rx)}` },
            { label: "y′ = x sin θ + y cos θ", value: `${w(x)} × ${w(s)} + ${w(y)} × ${w(c)} = ${w(ry)}` },
            { label: "rotated point", value: `(${w(rx)}, ${w(ry)})` },
            { label: "length", value: `${w(Math.hypot(x, y))} before, ${w(Math.hypot(rx, ry))} after` },
            { label: "direction", value: `${w(degrees(Math.atan2(y, x)))}° before, ${w(degrees(Math.atan2(ry, rx)))}° after (measured from the x-axis, −180° to 180°)` },
            ...(tidied
              ? [{ label: "rounding", value: `Values smaller than 10⁻¹² are shown as 0. Floating point cannot store π exactly, so cos(π/2) comes out as about 6.1 × 10⁻¹⁷ rather than 0.` }]
              : []),
          ],
        };
      } catch (error) {
        return fail(error);
      }
    },
  },
  rope: {
    intro: "Applies RoPE to a vector for one position, pair by pair: each pair's frequency θᵢ = base^(−2i/d), its angle m · θᵢ, and the pair before and after. Even length, up to 8 numbers.",
    inputs: [
      { label: "Vector (even length)", defaultValue: "1, 0, 1, 0" },
      { label: "Position m", defaultValue: "1" },
      { label: "Base", defaultValue: "10000" },
      { label: "Pairing (interleaved or split-half)", defaultValue: "interleaved" },
    ],
    samples: [
      { label: "d = 4, m = 1", values: ["1, 0, 1, 0", "1", "10000", "interleaved"] },
      { label: "Position 0", values: ["0.3, -0.7, 1.2, 0.5", "0", "10000", "interleaved"] },
      { label: "d = 8, m = 3", values: ["1, 0, 1, 0, 1, 0, 1, 0", "3", "10000", "interleaved"] },
      { label: "Split-half", values: ["1, 1, 0, 0", "1", "10000", "split-half"] },
      { label: "Base 500,000", values: ["1, 0, 1, 0", "100", "500000", "interleaved"] },
      { label: "Odd length", values: ["1, 2, 3", "1", "10000", "interleaved"] },
    ],
    run: ([vectorText = "", positionText = "", baseText = "", pairingText = ""]) => {
      const parsed = parseVectorText(vectorText);
      if (!parsed.ok) return { ok: false, message: parsed.detail };
      const position = wholeNumber(positionText);
      if (position === null) return { ok: false, message: "The position must be a whole number from 0." };
      const base = positiveNumber(baseText);
      if (base === null) return { ok: false, message: "The base must be a positive number, such as 10000." };
      const pairing = pairingText.trim().toLowerCase();
      if (pairing !== "interleaved" && pairing !== "split-half") return { ok: false, message: "Pairing must be “interleaved” or “split-half”." };
      try {
        const v = parsed.vector;
        const rotated = applyRoPE(v, position, { base, pairing });
        const thetas = ropeFrequencies(v.length, base);
        const d = v.length;
        const w = formatWorking;
        const pairRows = ropePairs(d, pairing).map(([a, b], i) => {
          const theta = thetas[i] ?? 0;
          const angle = position * theta;
          return {
            label: `pair ${i}: dims ${a}, ${b}`,
            value: `θ${i} = ${w(base)}^(−${2 * i}/${d}) = ${w(theta)} · angle = ${position} × θ${i} = ${w(angle)} rad (${w(degrees(angle))}°) · [${w(v[a] ?? 0)}, ${w(v[b] ?? 0)}] → [${w(rotated[a] ?? 0)}, ${w(rotated[b] ?? 0)}]`,
          };
        });
        return {
          ok: true,
          rows: [
            { label: "d, pairs", value: `${d} dimensions, ${d / 2} pairs (${pairing})` },
            ...pairRows,
            { label: `RoPE(v, ${position})`, value: fmt(rotated) },
            { label: "length", value: `${w(norm(v))} before, ${w(norm(rotated))} after` },
          ],
        };
      } catch (error) {
        return fail(error);
      }
    },
  },
  "rope-query-key": {
    intro: "Rotates a query for its position m and a key for its position n, then compares the attention score before and after rotation, with and without the 1/√d_k scaling. Values are not rotated.",
    inputs: [
      { label: "Query q", defaultValue: "1, 0.5, 0.2, -0.4" },
      { label: "Key k", defaultValue: "0.8, 0.6, -0.3, 0.5" },
      { label: "Query position m", defaultValue: "2" },
      { label: "Key position n", defaultValue: "5" },
    ],
    samples: [
      { label: "m = 2, n = 5", values: ["1, 0.5, 0.2, -0.4", "0.8, 0.6, -0.3, 0.5", "2", "5"] },
      { label: "Same position", values: ["1, 0.5, 0.2, -0.4", "0.8, 0.6, -0.3, 0.5", "3", "3"] },
      { label: "Key before query", values: ["1, 0.5, 0.2, -0.4", "0.8, 0.6, -0.3, 0.5", "5", "2"] },
      { label: "2D, three apart", values: ["1, 0", "1, 0", "0", "3"] },
    ],
    run: ([queryText = "", keyText = "", mText = "", nText = ""]) => {
      const q = parseVectorText(queryText);
      if (!q.ok) return { ok: false, message: `Query: ${q.detail}` };
      const k = parseVectorText(keyText);
      if (!k.ok) return { ok: false, message: `Key: ${k.detail}` };
      const m = wholeNumber(mText);
      const n = wholeNumber(nText);
      if (m === null || n === null) return { ok: false, message: "Positions must be whole numbers from 0." };
      try {
        const working = ropeWorking(q.vector, k.vector, m, n);
        const dK = q.vector.length;
        const w = formatWorking;
        return {
          ok: true,
          rows: [
            { label: "d_k, √d_k", value: `${dK}, ${w(Math.sqrt(dK))}` },
            { label: "q · k (no rotation)", value: `${w(working.plainScore)}; scaled: ${w(working.plainScore)} / ${w(Math.sqrt(dK))} = ${w(working.plainScore / Math.sqrt(dK))}` },
            { label: `q′ = R(${m}) q`, value: fmt(working.query) },
            { label: `k′ = R(${n}) k`, value: fmt(working.key) },
            ...working.pairs.map((pair) => ({
              label: `pair ${pair.pair}: θ = ${w(pair.theta)}`,
              value: `q turns ${w(pair.queryAngle)} rad, k turns ${w(pair.keyAngle)} rad; difference ${w(pair.keyAngle - pair.queryAngle)} rad; contribution q′ · k′ = ${w(pair.contribution)}`,
            })),
            { label: "q′ · k′", value: `${w(working.score)} (the sum of the pair contributions)` },
            { label: "scaled score", value: `q′ · k′ / √d_k = ${w(working.score)} / ${w(Math.sqrt(dK))} = ${w(working.score / Math.sqrt(dK))}` },
            { label: "offset n − m", value: formatWorking(working.offset) },
            { label: "value vector", value: "Not rotated. In standard RoPE only q and k turn; v is used unchanged to build the output (Module 04)." },
          ],
        };
      } catch (error) {
        return fail(error);
      }
    },
  },
  "relative-position": {
    intro: "Computes the RoPE score for a query at m and a key at n, then again with both moved by the same shift, and compares them with a relative tolerance. It also moves only the key, for contrast.",
    inputs: [
      { label: "Query q", defaultValue: "1, 0.5, 0.2, -0.4" },
      { label: "Key k", defaultValue: "0.8, 0.6, -0.3, 0.5" },
      { label: "Query position m", defaultValue: "2" },
      { label: "Key position n", defaultValue: "5" },
      { label: "Shift", defaultValue: "100" },
    ],
    samples: [
      { label: "Shift 100", values: ["1, 0.5, 0.2, -0.4", "0.8, 0.6, -0.3, 0.5", "2", "5", "100"] },
      { label: "Shift 4000", values: ["1, 0.5, 0.2, -0.4", "0.8, 0.6, -0.3, 0.5", "0", "1", "4000"] },
      { label: "Key before query", values: ["1, 0.5, 0.2, -0.4", "0.8, 0.6, -0.3, 0.5", "5", "2", "10"] },
      { label: "Large vectors", values: ["3000, -1200, 2500, 4000", "-2200, 3100, 1800, 2700", "0", "1", "500"] },
    ],
    run: ([queryText = "", keyText = "", mText = "", nText = "", shiftText = ""]) => {
      const q = parseVectorText(queryText);
      if (!q.ok) return { ok: false, message: `Query: ${q.detail}` };
      const k = parseVectorText(keyText);
      if (!k.ok) return { ok: false, message: `Key: ${k.detail}` };
      const m = wholeNumber(mText);
      const n = wholeNumber(nText);
      const shift = wholeNumber(shiftText);
      if (m === null || n === null || shift === null) return { ok: false, message: "Positions and the shift must be whole numbers from 0." };
      try {
        const check = ropeShiftCheck(q.vector, k.vector, m, n, shift);
        const keyOnly = ropeAttentionScore(q.vector, k.vector, m, n + shift);
        const w = formatWorking;
        const sameOffset = [0, 10, 100, 1000].map((start) => start + check.offset < 0 ? `(${start}, ${formatWorking(start + check.offset)}): no such position` : `(${start}, ${start + check.offset}): ${w(ropeAttentionScore(q.vector, k.vector, start, start + check.offset))}`);
        return {
          ok: true,
          rows: [
            { label: "offset n − m", value: formatWorking(check.offset) },
            { label: `score(${m}, ${n})`, value: allDigits(check.score) },
            { label: `score(${m + shift}, ${n + shift})`, value: allDigits(check.shiftedScore) },
            { label: "difference", value: check.difference === 0 ? "0 (identical bits)" : `${check.difference.toExponential(2).replace("e-", " × 10^−")} (rounding error)` },
            { label: "match (relative tolerance 1e-9)", value: check.matches ? "✓ same score: it depends only on the offset" : "✗ different scores" },
            { label: `only the key moves: score(${m}, ${n + shift})`, value: `${w(keyOnly)}: ${scoresMatch(check.score, keyOnly) ? "same (the pairs happen to line up)" : "different, because the offset changed"}` },
            { label: `same offset, other places`, value: sameOffset.join(" · ") },
          ],
        };
      } catch (error) {
        return fail(error);
      }
    },
  },
  pipeline: {
    intro: `Runs every step for one attention head: token → ID → embedding → position → Q and K → (RoPE) → scaled scores. Vocabulary: ${ORDER_VOCABULARY.join(", ")}; d_model = 4, d_k = 2; hand-made Wq and Wk. Methods: none, learned, sinusoidal, rope.`,
    inputs: [
      { label: "Sentence", defaultValue: "the dog bites the man" },
      { label: "Method", defaultValue: "rope" },
      { label: "Score to explain (query i, key j)", defaultValue: "1, 4" },
    ],
    samples: [
      { label: "No position", values: ["the dog bites the man", "none", "0, 3"] },
      { label: "Learned", values: ["the dog bites the man", "learned", "1, 4"] },
      { label: "Sinusoidal", values: ["the dog bites the man", "sinusoidal", "1, 4"] },
      { label: "RoPE", values: ["the dog bites the man", "rope", "1, 4"] },
      { label: "Too long for learned", values: ["the big dog bites the big man the dog", "learned", "0, 1"] },
    ],
    run: ([sentence = "", methodText = "", pairText = ""]) => {
      const tokens = vocabularyTokens(sentence, MAX_PIPELINE_TOKENS);
      if (!tokens.ok) return { ok: false, message: tokens.message };
      const method = methodText.trim().toLowerCase();
      if (!isPositionMethod(method)) return { ok: false, message: "Method must be none, learned, sinusoidal or rope." };
      try {
        const r = runPositionalPipeline(tokens.tokens, PIPELINE_MODEL, method);
        const w = formatWorking;
        const rows: { label: string; value: string }[] = [
          { label: "token IDs", value: r.tokens.map((token, p) => `${token} → ${r.ids[p]}`).join(", ") },
          { label: "shapes", value: `X [${r.inputs.length}, ${r.dModel}] · Wq [${r.dModel}, ${r.dK}] → Q [${r.queries.length}, ${r.dK}]; scores [${r.scores.length}, ${r.scores.length}]` },
        ];
        r.tokens.forEach((token, p) => {
          const position = r.positions?.[p];
          rows.push({ label: `${p} ${token}: X`, value: position ? `${fmt(r.embeddings[p] ?? [])} + ${fmt(position)} = ${fmt(r.inputs[p] ?? [])}` : `${fmt(r.inputs[p] ?? [])} (= E, nothing added)` });
          rows.push({ label: `${p} ${token}: q, k`, value: `${fmt(r.queries[p] ?? [])}, ${fmt(r.keys[p] ?? [])}` });
          if (r.rotatedQueries && r.rotatedKeys) rows.push({ label: `${p} ${token}: RoPE q′, k′`, value: `${fmt(r.rotatedQueries[p] ?? [])}, ${fmt(r.rotatedKeys[p] ?? [])} (turned ${p} rad)` });
        });
        r.scores.forEach((row, i) => rows.push({ label: `scores row ${i} (${r.tokens[i]})`, value: formatVector(row, 3) }));
        const [i, j] = pairText.split(/[\s,]+/).filter((piece) => piece !== "").map(wholeNumber);
        if (i == null || j == null || i >= r.tokens.length || j >= r.tokens.length) {
          rows.push({ label: "selected score", value: `Type two token indices from 0 to ${r.tokens.length - 1}, such as 1, 4.` });
        } else {
          const q = r.rotatedQueries?.[i] ?? r.queries[i] ?? [];
          const k = r.rotatedKeys?.[j] ?? r.keys[j] ?? [];
          rows.push({
            label: `score[${i}][${j}] (${r.tokens[i]} → ${r.tokens[j]})`,
            value: `${fmt(q)} · ${fmt(k)} / √${r.dK} = ${w(dot(q, k))} / ${w(Math.sqrt(r.dK))} = ${w(r.scores[i]?.[j] ?? 0)}`,
          });
        }
        return { ok: true, rows };
      } catch (error) {
        return fail(error);
      }
    },
  },
};

// ── Exercises: find the correct implementation ───────────────────────────────

const vectors = (a: readonly unknown[]) => [a[0] as Matrix, a[1] as Matrix] as const;

export const EXERCISES: Readonly<Record<CourseLessonId, CandidateExercise>> = {
  "position-vectors": {
    prompt: "Three versions of createPositionVector. Only one accepts exactly d_model finite numbers and refuses everything else. Pick one and run the tests.",
    cases: [
      { call: "create([0.05, 0, 0.1, -0.05], 4)", args: [[0.05, 0, 0.1, -0.05], 4], expected: { kind: "value", value: [0.05, 0, 0.1, -0.05] }, why: "Four finite numbers for d_model = 4." },
      { call: "create([1, 2, 3], 4)", args: [[1, 2, 3], 4], expected: { kind: "throws" }, why: "Too short: the fourth dimension would have nothing to add." },
      { call: "create([1, 2, 3, 4, 5], 4)", args: [[1, 2, 3, 4, 5], 4], expected: { kind: "throws" }, why: "Too long for d_model = 4." },
      { call: "create([1, NaN], 2)", args: [[1, Number.NaN], 2], expected: { kind: "throws" }, why: "NaN is not a usable number." },
    ],
    candidates: [
      { id: "v1", snippet: "position-vector-v1", run: (a) => createPositionVectorV1(a[0] as number[], a[1] as number), bug: "Only refuses vectors that are too long: a 3-component vector slips through for d_model = 4, and NaN is never checked." },
      { id: "v2", snippet: "position-vector-v2", run: (a) => createPositionVectorV2(a[0] as number[], a[1] as number), bug: null },
      { id: "v3", snippet: "position-vector-v3", run: (a) => createPositionVectorV3(a[0] as number[], a[1] as number), bug: "Checks the length but not the values: [1, NaN] is accepted and would poison every sum." },
    ],
  },
  sinusoidal: {
    prompt: "Three versions of the sinusoidal encoding. Only one gives each sine/cosine pair a shared frequency, with sine in the even dimensions.",
    cases: [
      { call: "pe(0, 4)", args: [0, 4], expected: { kind: "value", value: [0, 1, 0, 1] }, why: "sin 0 = 0 in even dimensions, cos 0 = 1 in odd ones." },
      { call: "pe(1, 4)", args: [1, 4], expected: { kind: "value", value: [sin(1), cos(1), sin(0.01), cos(0.01)], display: "[sin 1, cos 1, sin 0.01, cos 0.01]" }, why: "Dimensions 0 and 1 share ω = 1; dimensions 2 and 3 share ω = 0.01." },
      { call: "pe(3, 5)", args: [3, 5], expected: { kind: "value", value: createSinusoidalEncoding(3, 5), display: "≈ [0.1411, −0.99, 0.0753, 0.9972, 0.0019]" }, why: "Odd d: dimension 4 is the sine of pair 2, ω = 10000^(−4/5)." },
    ],
    candidates: [
      { id: "v1", snippet: "sinusoidal-v1", run: (a) => sinusoidalV1(a[0] as number, a[1] as number), bug: "Uses the dimension index in the exponent instead of 2i: dimension 1 gets 10000^(−1/4) rather than sharing pair 0's frequency, so sine and cosine no longer pair up." },
      { id: "v2", snippet: "sinusoidal-v2", run: (a) => sinusoidalV2(a[0] as number, a[1] as number), bug: "Swaps sine and cosine: even dimensions must be sines (PE(0) starts [0, 1, …], not [1, 0, …])." },
      { id: "v3", snippet: "sinusoidal-v3", run: (a) => sinusoidalV3(a[0] as number, a[1] as number), bug: null },
    ],
  },
  "encoding-matrix": {
    prompt: "Three versions of building the matrix. Only one puts positions 0 … L − 1 in rows and dimensions in columns, and refuses an empty sequence.",
    cases: [
      { call: "matrix(1, 2)", args: [1, 2], expected: { kind: "value", value: [[0, 1]] }, why: "One row, PE(0) = [sin 0, cos 0]." },
      { call: "matrix(3, 2)", args: [3, 2], expected: { kind: "value", value: [[0, 1], [sin(1), cos(1)], [sin(2), cos(2)]], display: "[[0, 1], [sin 1, cos 1], [sin 2, cos 2]]" }, why: "Rows 0, 1 and 2 are PE(0), PE(1) and PE(2)." },
      { call: "matrix(0, 4)", args: [0, 4], expected: { kind: "throws" }, why: "A sequence has at least one position." },
    ],
    candidates: [
      { id: "v1", snippet: "matrix-v1", run: (a) => encodingMatrixV1(a[0] as number, a[1] as number), bug: "Transposed: it builds d rows of L values, so row p is a dimension, not a position. It also returns empty rows for L = 0 instead of refusing it." },
      { id: "v2", snippet: "matrix-v2", run: (a) => encodingMatrixV2(a[0] as number, a[1] as number), bug: "Counts positions from 1: the first row is PE(1), so every token gets the next position's vector. It also returns [] for L = 0." },
      { id: "v3", snippet: "matrix-v3", run: (a) => encodingMatrixV3(a[0] as number, a[1] as number), bug: null },
    ],
  },
  "adding-positions": {
    prompt: "Three versions of X = E + PE for a whole sequence. Only one adds row i of PE to token i, component by component, and checks the shapes.",
    cases: [
      { call: "add([[1, 2], [3, 4]], [[0.5, 0.1], [0, 0.5]])", args: [[[1, 2], [3, 4]], [[0.5, 0.1], [0, 0.5]]], expected: { kind: "value", value: [[1.5, 2.1], [3, 4.5]] }, why: "Token 0 + [0.5, 0.1]; token 1 + [0, 0.5]." },
      { call: "add([[0.9, 0.1]], [[0, 1], [0.84, 0.54]])", args: [[[0.9, 0.1]], [[0, 1], [0.84, 0.54]]], expected: { kind: "value", value: [[0.9, 1.1]] }, why: "One token uses only row 0; extra rows are ignored." },
      { call: "add(3 tokens, 2 rows)", args: [[[1], [2], [3]], [[0], [0]]], expected: { kind: "throws" }, why: "Position 2 has no row in PE." },
    ],
    candidates: [
      { id: "v1", snippet: "add-encodings-v1", run: (a) => addEncodingsV1(...vectors(a)), bug: "Indexes PE as pe[k][i] (dimension, then position): the matrix is read transposed, and missing rows silently become 0." },
      { id: "v2", snippet: "add-encodings-v2", run: (a) => addEncodingsV2(...vectors(a)), bug: null },
      { id: "v3", snippet: "add-encodings-v3", run: (a) => addEncodingsV3(...vectors(a)), bug: "Multiplies instead of adding: a position value of 0 wipes out the token's information, and missing rows silently become 0." },
    ],
  },
  "learned-positions": {
    prompt: "Three versions of looking up a learned position vector. Only one returns row p for position p and refuses every position the table does not cover.",
    cases: [
      { call: "lookup(T, 0)", args: [T3, 0], expected: { kind: "value", value: [0.1, -0.2] }, why: "Position 0 is the first row." },
      { call: "lookup(T, 2)", args: [T3, 2], expected: { kind: "value", value: [-0.1, 0] }, why: "Position 2 is the last row of a 3-row table." },
      { call: "lookup(T, 3)", args: [T3, 3], expected: { kind: "throws" }, why: "Past the maximum length there is no learned vector; reusing another row would hide the problem." },
      { call: "lookup(T, -1)", args: [T3, -1], expected: { kind: "throws" }, why: "Positions start at 0." },
    ],
    candidates: [
      { id: "v1", snippet: "lookup-v1", run: (a) => lookupV1(a[0] as Matrix, a[1] as number), bug: "Counts positions from 1: position 0 reads table[−1], which does not exist, and every other position reads the previous row." },
      { id: "v2", snippet: "lookup-v2", run: (a) => lookupV2(a[0] as Matrix, a[1] as number), bug: "Clamps instead of refusing: positions past the end silently reuse the last row, so tokens 3, 4, 5 … all get the same position vector." },
      { id: "v3", snippet: "lookup-v3", run: (a) => lookupV3(a[0] as Matrix, a[1] as number), bug: null },
    ],
  },
  rotation: {
    prompt: "Three versions of rotating (x, y) by θ. Only one turns anticlockwise for a positive angle, using the original x and y in both lines.",
    cases: [
      { call: "rotate(1, 0, π/2)", args: [1, 0, PI / 2], expected: { kind: "value", value: [0, 1] }, why: "A quarter turn anticlockwise takes (1, 0) to (0, 1)." },
      { call: "rotate(0, 1, π/2)", args: [0, 1, PI / 2], expected: { kind: "value", value: [-1, 0] }, why: "x′ = 0 · 0 − 1 · 1 = −1, y′ = 0 · 1 + 1 · 0 = 0." },
      { call: "rotate(3, 4, 0)", args: [3, 4, 0], expected: { kind: "value", value: [3, 4] }, why: "An angle of 0 changes nothing." },
      { call: "rotate(1, 0, NaN)", args: [1, 0, Number.NaN], expected: { kind: "throws" }, why: "NaN is not an angle." },
    ],
    candidates: [
      { id: "v1", snippet: "rotate-v1", run: (a) => rotateV1(a[0] as number, a[1] as number, a[2] as number), bug: "The signs of the sin θ terms are swapped: this is R(−θ), which turns clockwise, so (1, 0) goes to (0, −1)." },
      { id: "v2", snippet: "rotate-v2", run: (a) => rotateV2(a[0] as number, a[1] as number, a[2] as number), bug: "Overwrites x before computing y, so y′ uses the new x instead of the original. Both formulas must read the original coordinates." },
      { id: "v3", snippet: "rotate-v3", run: (a) => rotateV3(a[0] as number, a[1] as number, a[2] as number), bug: null },
    ],
  },
  rope: {
    prompt: "Three versions of RoPE for one vector (interleaved pairs, base 10000). Only one turns pair i by m · 10000^(−2i/d) and refuses an odd dimension.",
    cases: [
      { call: "rope([1, 0], 0)", args: [[1, 0], 0], expected: { kind: "value", value: [1, 0] }, why: "Position 0: every angle is 0." },
      {
        call: "rope([1, 0, 1, 0], 1)",
        args: [[1, 0, 1, 0], 1],
        expected: { kind: "value", value: [Math.cos(1), Math.sin(1), Math.cos(0.01), Math.sin(0.01)], display: "[cos 1, sin 1, cos 0.01, sin 0.01]" },
        why: "θ = [1, 0.01] for d = 4, so pair 0 turns 1 radian and pair 1 turns 0.01.",
      },
      {
        call: "rope([0, 1, 0, 1, 0, 1], 2)",
        args: [[0, 1, 0, 1, 0, 1], 2],
        expected: { kind: "value", value: applyRoPE([0, 1, 0, 1, 0, 1], 2), display: "pair i turned by 2 · 10000^(−2i/6)" },
        why: "d = 6: θ = [1, 10000^(−1/3), 10000^(−2/3)] ≈ [1, 0.0464, 0.00215].",
      },
      { call: "rope([1, 2, 3], 1)", args: [[1, 2, 3], 1], expected: { kind: "throws" }, why: "An odd dimension cannot be split into pairs." },
    ],
    candidates: [
      { id: "v1", snippet: "rope-v1", run: (a) => ropeV1(a[0] as number[], a[1] as number), bug: "Uses 10000^(−i/d) instead of 10000^(−2i/d): pair 1 of a 4-dimensional vector turns at 0.1 radian per position instead of 0.01. It also accepts an odd dimension." },
      { id: "v2", snippet: "rope-v2", run: (a) => ropeV2(a[0] as number[], a[1] as number), bug: "Turns every pair by the position itself, forgetting the frequency schedule: all pairs rotate at 1 radian per position, so slow pairs no longer exist. It also accepts an odd dimension." },
      { id: "v3", snippet: "rope-v3", run: (a) => ropeV3(a[0] as number[], a[1] as number), bug: null },
    ],
  },
  "rope-query-key": {
    prompt: "Three versions of the scaled RoPE attention score for a query at m and a key at n. Only one rotates each vector for its own position and divides by √d_k.",
    cases: [
      { call: "score([1, 0], [1, 0], 0, 0)", args: [[1, 0], [1, 0], 0, 0], expected: { kind: "value", value: 1 / Math.SQRT2, display: "1 / √2 ≈ 0.7071" }, why: "No rotation; the dot product 1 divided by √2." },
      {
        call: "score([1, 0], [0, 1], 0, 1)",
        args: [[1, 0], [0, 1], 0, 1],
        expected: { kind: "value", value: -Math.sin(1) / Math.SQRT2, display: "−sin 1 / √2 ≈ −0.595" },
        why: "The key at position 1 turns to [−sin 1, cos 1]; its dot product with [1, 0] is −sin 1.",
      },
      { call: "score([0.6, 0.8, 0, 0], [0.6, 0.8, 0, 0], 5, 5)", args: [[0.6, 0.8, 0, 0], [0.6, 0.8, 0, 0], 5, 5], expected: { kind: "value", value: 0.5 }, why: "Same position: the dot product stays 1, divided by √4 = 2." },
    ],
    candidates: [
      { id: "v1", snippet: "rope-score-v1", run: (a) => ropeScoreV1(a[0] as number[], a[1] as number[], a[2] as number, a[3] as number), bug: "Swaps the positions: the query is turned for n and the key for m, so the score belongs to offset m − n instead of n − m." },
      { id: "v2", snippet: "rope-score-v2", run: (a) => ropeScoreV2(a[0] as number[], a[1] as number[], a[2] as number, a[3] as number), bug: "Divides by d_k instead of √d_k, shrinking every score far more than scaled dot-product attention does." },
      { id: "v3", snippet: "rope-score-v3", run: (a) => ropeScoreV3(a[0] as number[], a[1] as number[], a[2] as number, a[3] as number), bug: null },
    ],
  },
  "relative-position": {
    prompt: "Three ways to check that two RoPE scores are the same. Only one accepts rounding differences of any size of score and still tells genuinely different scores apart.",
    cases: [
      {
        call: "same(score(0, 1), score(500, 501))",
        args: [ropeAttentionScore(Q4, K4, 0, 1), ropeAttentionScore(Q4, K4, 500, 501)],
        expected: { kind: "value", value: true },
        why: `Same offset, so the same score in exact arithmetic. In floating point they differ by ${Math.abs(ropeAttentionScore(Q4, K4, 0, 1) - ropeAttentionScore(Q4, K4, 500, 501)).toExponential(1)}.`,
      },
      {
        call: "same(big score(0, 1), big score(500, 501))",
        args: [ropeAttentionScore(BIG_Q, BIG_K, 0, 1), ropeAttentionScore(BIG_Q, BIG_K, 500, 501)],
        expected: { kind: "value", value: true },
        why: `Scores near ${Math.round(ropeAttentionScore(BIG_Q, BIG_K, 0, 1) / 1e6)} million differ by ${Math.abs(ropeAttentionScore(BIG_Q, BIG_K, 0, 1) - ropeAttentionScore(BIG_Q, BIG_K, 500, 501)).toExponential(1)}: rounding, relative to their size.`,
      },
      { call: "same(score(0, 1), score(0, 2))", args: [ropeAttentionScore(Q4, K4, 0, 1), ropeAttentionScore(Q4, K4, 0, 2)], expected: { kind: "value", value: false }, why: "Different offsets give genuinely different scores." },
      { call: "same(0.25, 0.25)", args: [0.25, 0.25], expected: { kind: "value", value: true }, why: "Identical numbers." },
    ],
    candidates: [
      { id: "v1", snippet: "same-score-v1", run: (a) => sameScoreV1(a[0] as number, a[1] as number), bug: "Exact equality: the two scores are equal in mathematics but not bit for bit, because sin and cos of large angles are rounded differently." },
      { id: "v2", snippet: "same-score-v2", run: (a) => sameScoreV2(a[0] as number, a[1] as number), bug: "A fixed absolute tolerance: for scores in the millions, rounding errors exceed 1e-9, so equal scores are reported as different." },
      { id: "v3", snippet: "same-score-v3", run: (a) => sameScoreV3(a[0] as number, a[1] as number), bug: null },
    ],
  },
  pipeline: {
    prompt: "Three versions of RoPE attention scores for a whole sequence X (d_model = 4) with Wq and Wk (4 × 2). Only one projects first, rotates q and k for their positions, and scales by √d_k.",
    cases: [
      {
        call: "scores([dog], Wq, Wk)",
        args: [[DOG], PIPELINE_WQ, PIPELINE_WK],
        expected: { kind: "value", value: [[0.116 / Math.SQRT2]], display: "[[0.116 / √2]] ≈ [[0.082]]" },
        why: "q = [0.36, 0.31], k = [0.46, −0.16], position 0 so no rotation, d_k = 2.",
      },
      {
        call: "scores([dog, bites], Wq, Wk)",
        args: [[DOG, BITES], PIPELINE_WQ, PIPELINE_WK],
        expected: { kind: "value", value: runPositionalPipeline(["dog", "bites"], PIPELINE_MODEL, "rope").scores, display: "the 2 × 2 RoPE scores of lesson 10’s pipeline" },
        why: "Each q and k is projected from X, then turned for its own position (0 or 1), then scored with √2.",
      },
      { call: "scores([[1, 2, 3]], Wq, Wk)", args: [[[1, 2, 3]], PIPELINE_WQ, PIPELINE_WK], expected: { kind: "throws" }, why: "Inputs of 3 numbers do not fit a 4-row Wq." },
    ],
    candidates: [
      { id: "v1", snippet: "rope-scores-v1", run: (a) => ropeScoresV1(a[0] as Matrix, a[1] as Matrix, a[2] as Matrix), bug: "Rotates X before projecting. RoPE rotates q and k after the projections; a rotation applied to X is mixed by Wq and Wk, and the score no longer depends only on the offset." },
      { id: "v2", snippet: "rope-scores-v2", run: (a) => ropeScoresV2(a[0] as Matrix, a[1] as Matrix, a[2] as Matrix), bug: "Scales by √d_model (√4) instead of √d_k (√2). The scaling uses the dimension of the vectors being multiplied: the query and key." },
      { id: "v3", snippet: "rope-scores-v3", run: (a) => ropeScoresV3(a[0] as Matrix, a[1] as Matrix, a[2] as Matrix), bug: null },
    ],
  },
};
