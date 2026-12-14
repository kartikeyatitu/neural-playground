/**
 * Everything that runs in the Embeddings Implement lessons, per lesson: reference tests,
 * a runner for learner input, and the "find the correct implementation" exercise.
 * Expected values are worked out by hand in each test's `why`.
 */
import { EXAMPLE_EMBEDDINGS, EXAMPLE_POSITIONS, EXAMPLE_VOCABULARY, TRAINING_STEP } from "../../content/embeddings/example-data";
import { addPositions } from "../embeddings/positional";
import { formatCompact } from "../embeddings/similarity";
import { formatBytes } from "../embeddings/table";
import { trainingStep } from "../embeddings/training";
import { formatVector, normalize, oneHot } from "../embeddings/vector-math";
import {
  getRowV1, getRowV2, getRowV3, lookupV1, lookupV2, lookupV3, pipelineV1, pipelineV2, pipelineV3,
  positionsV1, positionsV2, positionsV3, rankV1, rankV2, rankV3, updateV1, updateV2, updateV3,
} from "./candidates";
import type { CandidateExercise, CourseTest } from "./course-tests";
import { EmbeddingError } from "./errors";
import { lookupSequence, oneHotLookup, tokenIds } from "./lookup";
import { createEmbeddingMatrix, getRow, matrixShape, type EmbeddingMatrix } from "./matrix";
import { comparePositions, embedText } from "./pipeline";
import { REFERENCE_TESTS } from "./runtime";
import { cosineSimilarity, mostSimilar } from "./similarity";
import { trainSteps, updateRow } from "./train";

export const COURSE_LESSON_IDS = ["vectors", "embedding-matrix", "embedding-lookup", "similarity", "training", "positions", "pipeline"] as const;
export type CourseLessonId = (typeof COURSE_LESSON_IDS)[number];
export type ExerciseLessonId = Exclude<CourseLessonId, "vectors">;

/** The Learn lesson's example table, as the course's matrix type. */
export const EXAMPLE_MATRIX: EmbeddingMatrix = { vocabulary: EXAMPLE_VOCABULARY, values: EXAMPLE_EMBEDDINGS };
const E = EXAMPLE_MATRIX;
const P = EXAMPLE_POSITIONS;
const row = (token: string) => EXAMPLE_EMBEDDINGS[EXAMPLE_VOCABULARY.indexOf(token as (typeof EXAMPLE_VOCABULARY)[number])] ?? [];
const sum = (a: readonly number[], b: readonly number[]) => a.map((x, i) => x + (b[i] ?? 0));

// ── Reference tests ──────────────────────────────────────────────────────────

const sat = 1 / (1 + Math.exp(-0.7)); // p_sat in the Learn lesson's training example

export const COURSE_TESTS: Readonly<Record<CourseLessonId, readonly CourseTest[]>> = {
  vectors: REFERENCE_TESTS,
  "embedding-matrix": [
    { call: "matrixShape(7, 4)", expected: { kind: "value", value: { rows: 7, columns: 4, parameters: 28, bytesFp32: 112, bytesFp16: 56 } }, why: "7 × 4 = 28 numbers; 28 × 4 bytes = 112; 28 × 2 = 56.", run: () => matrixShape(7, 4) },
    { call: "matrixShape(50000, 768).parameters", expected: { kind: "value", value: 38_400_000 }, why: "50,000 × 768 = 38,400,000.", run: () => matrixShape(50_000, 768).parameters },
    { call: "shape of createEmbeddingMatrix([\"a\", \"b\", \"c\"], 4)", expected: { kind: "value", value: [3, 4] }, why: "One row per token (3), d columns (4).", run: () => { const m = createEmbeddingMatrix(["a", "b", "c"], 4); return [m.values.length, m.values[0]?.length]; } },
    { call: "same seed, same values", expected: { kind: "value", value: true }, why: "Initial values are random but repeatable, so a lesson always shows the same numbers.", run: () => JSON.stringify(createEmbeddingMatrix(["a", "b"], 3, 7).values) === JSON.stringify(createEmbeddingMatrix(["a", "b"], 3, 7).values) },
    { call: "getRow(E, 2)", expected: { kind: "value", value: [0.8, 0.1, -0.4, 0.3] }, why: "Row 2 is “cat” in the example table.", run: () => getRow(E, 2) },
    { call: "getRow(E, 7)", expected: { kind: "throws", problem: "id-out-of-range" }, why: "A 7-row table has IDs 0 to 6.", run: () => getRow(E, 7) },
    { call: "getRow(E, 1.5)", expected: { kind: "throws", problem: "id-out-of-range" }, why: "IDs are whole numbers.", run: () => getRow(E, 1.5) },
    { call: "createEmbeddingMatrix([\"a\", \"a\"], 2)", expected: { kind: "throws", problem: "duplicate-token" }, why: "Each token needs exactly one row.", run: () => createEmbeddingMatrix(["a", "a"], 2) },
    { call: "createEmbeddingMatrix([], 2)", expected: { kind: "throws", problem: "empty-vocabulary" }, why: "No tokens, no rows.", run: () => createEmbeddingMatrix([], 2) },
    { call: "createEmbeddingMatrix([\"a\"], 0)", expected: { kind: "throws", problem: "invalid-dimension" }, why: "A vector needs at least one component.", run: () => createEmbeddingMatrix(["a"], 0) },
  ],
  "embedding-lookup": [
    { call: "tokenIds(E, \"the cat and the dog\")", expected: { kind: "value", value: [1, 2, 6, 1, 3] }, why: "the = 1, cat = 2, and = 6, dog = 3; “the” keeps ID 1 both times.", run: () => tokenIds(E, "the cat and the dog") },
    { call: "tokenIds(E, \"The CAT\")", expected: { kind: "value", value: [1, 2] }, why: "This toy tokenizer lowercases first.", run: () => tokenIds(E, "The CAT") },
    { call: "tokenIds(E, \"the bird\")", expected: { kind: "throws", problem: "unknown-token" }, why: "“bird” has no row in the 7-token vocabulary.", run: () => tokenIds(E, "the bird") },
    { call: "lookupSequence(E, [1, 2])", expected: { kind: "value", value: [row("the"), row("cat")] }, why: "Rows 1 and 2, in that order.", run: () => lookupSequence(E, [1, 2]) },
    { call: "repeated “the” gets the same row", expected: { kind: "value", value: true }, why: "Positions 0 and 3 both read row 1.", run: () => { const r = lookupSequence(E, [1, 2, 6, 1, 3]); return JSON.stringify(r[0]) === JSON.stringify(r[3]); } },
    { call: "oneHotLookup(E, 2)", expected: { kind: "value", value: [0.8, 0.1, -0.4, 0.3] }, why: "[0,0,1,0,0,0,0] · E keeps only row 2.", run: () => oneHotLookup(E, 2) },
    { call: "one-hot product equals lookup for every ID", expected: { kind: "value", value: true }, why: "Multiplying by a one-hot row selects exactly one row.", run: () => E.values.every((r, id) => oneHotLookup(E, id).every((x, i) => Math.abs(x - (r[i] ?? 0)) < 1e-12)) },
    { call: "lookupSequence(E, [7])", expected: { kind: "throws", problem: "id-out-of-range" }, why: "There is no row 7.", run: () => lookupSequence(E, [7]) },
  ],
  similarity: [
    { call: "cosineSimilarity([1, 3], [3, 1])", expected: { kind: "value", value: 0.6 }, why: "6 / (√10 · √10) = 0.6.", run: () => cosineSimilarity([1, 3], [3, 1]) },
    { call: "cosineSimilarity(cat, dog)", expected: { kind: "value", value: 0.82 / Math.sqrt(0.9 * 0.78), display: "≈ 0.9787" }, why: "0.82 / (√0.90 · √0.78).", run: () => cosineSimilarity(row("cat"), row("dog")) },
    { call: "cosineSimilarity([1, 0], [0, 0])", expected: { kind: "throws", problem: "zero-vector" }, why: "A zero vector has no direction.", run: () => cosineSimilarity([1, 0], [0, 0]) },
    { call: "normalize([3, 4])", expected: { kind: "value", value: [0.6, 0.8] }, why: "[3, 4] / 5.", run: () => normalize([3, 4]) },
    { call: "mostSimilar(E, \"cat\", 2)", expected: { kind: "value", value: ["dog", "the"] }, why: "cos: dog 0.979, the −0.042, and −0.246, sat −0.260, ran −0.267.", run: () => mostSimilar(E, "cat", 2).map((n) => n.token) },
    { call: "mostSimilar(E, \"sat\", 1)", expected: { kind: "value", value: ["ran"] }, why: "sat and ran point almost the same way (cos ≈ 0.970).", run: () => mostSimilar(E, "sat", 1).map((n) => n.token) },
    { call: "mostSimilar(E, \"bird\", 1)", expected: { kind: "throws", problem: "unknown-token" }, why: "“bird” is not in the vocabulary.", run: () => mostSimilar(E, "bird", 1) },
  ],
  training: [
    { call: "trainingStep(example, 0.5).updated", expected: { kind: "value", value: [0.5 - 0.5 * (sat - 1), -0.2 - 0.5 * (1 - sat)], display: "≈ [0.6659, −0.3659]" }, why: "e − η·g with g = [p_sat − 1, p_ran], p_sat = 1/(1 + e^−0.7) ≈ 0.668.", run: () => trainingStep({ embedding: TRAINING_STEP.embedding, outputs: [TRAINING_STEP.outputs.sat, TRAINING_STEP.outputs.ran], target: 0 }, 0.5).updated },
    { call: "loss falls over 5 steps at η = 0.5", expected: { kind: "value", value: true }, why: "Each step moves the embedding against the gradient.", run: () => { const h = trainSteps({ embedding: TRAINING_STEP.embedding, outputs: [TRAINING_STEP.outputs.sat, TRAINING_STEP.outputs.ran], target: 0 }, 0.5, 5); return h.every((s) => s.after.loss < s.before.loss); } },
    { call: "updateRow(E, 2, [1, 0, 0, 0], 0.1).values[2]", expected: { kind: "value", value: [0.7, 0.1, -0.4, 0.3] }, why: "[0.8, 0.1, −0.4, 0.3] − 0.1 × [1, 0, 0, 0].", run: () => updateRow(E, 2, [1, 0, 0, 0], 0.1).values[2] },
    { call: "rows untouched by updateRow(E, 2, …)", expected: { kind: "value", value: 6 }, why: "Only the looked-up row receives a gradient; the other 6 stay as they were.", run: () => { const m = updateRow(E, 2, [1, 0, 0, 0], 0.1); return m.values.filter((r, i) => r === E.values[i]).length; } },
    { call: "trainingStep(example, 0)", expected: { kind: "throws" }, why: "A learning rate of 0 would never learn.", run: () => trainingStep({ embedding: [0.5, -0.2], outputs: [[1, 0], [0, 1]], target: 0 }, 0) },
    { call: "trainSteps(example, 0.5, 0)", expected: { kind: "throws", problem: "invalid-input" }, why: "At least one step.", run: () => trainSteps({ embedding: [0.5, -0.2], outputs: [[1, 0], [0, 1]], target: 0 }, 0.5, 0) },
  ],
  positions: [
    { call: "addPositions(E rows, P)[0]", expected: { kind: "value", value: [0.15, -0.3, 0.3, 0] }, why: "the + P[0] = [0.10+0.05, −0.30+0, 0.20+0.10, 0.05−0.05].", run: () => addPositions(lookupSequence(E, [1, 2, 6, 1, 3]), P)[0] },
    { call: "addPositions(E rows, P)[3]", expected: { kind: "value", value: [0.2, -0.35, 0.15, 0.1] }, why: "the + P[3] = [0.10+0.10, −0.30−0.05, 0.20−0.05, 0.05+0.05].", run: () => addPositions(lookupSequence(E, [1, 2, 6, 1, 3]), P)[3] },
    { call: "the two “the” inputs are equal", expected: { kind: "value", value: false }, why: "Same token row, different position rows.", run: () => { const x = addPositions(lookupSequence(E, [1, 2, 6, 1, 3]), P); return JSON.stringify(x[0]) === JSON.stringify(x[3]); } },
    { call: "addPositions(6 rows, 5 positions)", expected: { kind: "throws" }, why: "Every position needs its own row of P.", run: () => addPositions(lookupSequence(E, [1, 2, 6, 1, 3, 4]), P) },
    { call: "addPositions([[1, 2]], [[1, 2, 3]])", expected: { kind: "throws" }, why: "Vectors of different dimensions cannot be added.", run: () => addPositions([[1, 2]], [[1, 2, 3]]) },
  ],
  pipeline: [
    { call: "embedText(E, P, \"the cat and the dog\").ids", expected: { kind: "value", value: [1, 2, 6, 1, 3] }, why: "Stage 1: text → IDs.", run: () => embedText(E, P, "the cat and the dog").ids },
    { call: "embedText(…).inputs[1]", expected: { kind: "value", value: [0.8, 0.2, -0.35, 0.3] }, why: "cat + P[1] = [0.8+0, 0.1+0.1, −0.4+0.05, 0.3+0].", run: () => embedText(E, P, "the cat and the dog").inputs[1] },
    {
      call: "comparePositions(result, 0, 3)",
      expected: { kind: "value", value: { embeddings: 1, inputs: 0.18 / (0.45 * Math.sqrt(0.195)) }, display: "{ embeddings: 1, inputs: ≈ 0.9058 }" },
      why: "Same row → cos 1. After positions: 0.18 / (0.45 × √0.195) ≈ 0.906.",
      run: () => comparePositions(embedText(E, P, "the cat and the dog"), 0, 3),
    },
    { call: "embedText(E, P, \"the bird\")", expected: { kind: "throws", problem: "unknown-token" }, why: "Stage 1 fails: “bird” has no ID.", run: () => embedText(E, P, "the bird") },
    { call: "embedText(E, P, six tokens)", expected: { kind: "throws", problem: "too-long" }, why: "The position table covers 5 positions.", run: () => embedText(E, P, "the cat and the dog ran") },
  ],
};

// ── Runners: the lesson's code on the learner's input ────────────────────────

export interface RunnerSpec {
  intro: string;
  inputs: readonly { label: string; defaultValue: string }[];
  samples: readonly { label: string; values: readonly string[] }[];
  run: (values: readonly string[]) => { ok: true; rows: { label: string; value: string }[] } | { ok: false; message: string };
}

const wholeNumber = (text: string): number | null => (/^\s*\d+\s*$/.test(text) ? Number(text) : null);
const decimal = (text: string): number | null => (/^\s*-?(\d+\.?\d*|\.\d+)\s*$/.test(text) ? Number(text) : null);
const fail = (error: unknown) => ({ ok: false as const, message: error instanceof Error ? error.message : String(error) });

export const RUNNERS: Readonly<Record<ExerciseLessonId, RunnerSpec>> = {
  "embedding-matrix": {
    intro: "Calculates the size of a V × d table, and creates it when it is small enough to print.",
    inputs: [
      { label: "Vocabulary size V", defaultValue: "7" },
      { label: "Embedding dimension d", defaultValue: "4" },
    ],
    samples: [
      { label: "This lesson's table", values: ["7", "4"] },
      { label: "Tiny", values: ["3", "2"] },
      { label: "Medium (illustrative)", values: ["50000", "768"] },
      { label: "Large (illustrative)", values: ["128000", "4096"] },
    ],
    run: ([vText = "", dText = ""]) => {
      const v = wholeNumber(vText);
      const d = wholeNumber(dText);
      if (v === null || d === null || v < 1 || d < 1 || v > 10_000_000 || d > 100_000) return { ok: false, message: "V and d must be whole numbers (V up to 10,000,000, d up to 100,000)." };
      const shape = matrixShape(v, d);
      const rows = [
        { label: "shape", value: `${v.toLocaleString("en-US")} × ${d.toLocaleString("en-US")}` },
        { label: "parameters", value: shape.parameters.toLocaleString("en-US") },
        { label: "memory", value: `${formatBytes(shape.bytesFp32)} at FP32 · ${formatBytes(shape.bytesFp16)} at FP16` },
      ];
      if (v * d <= 48) {
        const m = createEmbeddingMatrix(Array.from({ length: v }, (_, i) => `t${i}`), d);
        m.values.forEach((r, i) => rows.push({ label: `row ${i}`, value: formatVector(r) }));
      } else {
        rows.push({ label: "values", value: "Too many to print: only the size is calculated." });
      }
      return { ok: true, rows };
    },
  },
  "embedding-lookup": {
    intro: "Turns text into IDs with the 7-token example vocabulary, looks up each row, and checks the one-hot product gives the same row.",
    inputs: [{ label: "Text", defaultValue: "the cat and the dog" }],
    samples: [
      { label: "Repeated token", values: ["the cat and the dog"] },
      { label: "Capitals", values: ["The DOG ran"] },
      { label: "Unknown word", values: ["the bird sat"] },
    ],
    run: ([text = ""]) => {
      try {
        const ids = tokenIds(E, text);
        if (ids.length === 0) return { ok: false, message: "Type at least one word, for example “the cat”." };
        const rows = lookupSequence(E, ids);
        const first = ids[0] ?? 0;
        return {
          ok: true,
          rows: [
            { label: "token IDs", value: `[${ids.join(", ")}]` },
            ...rows.map((r, i) => ({ label: `position ${i}`, value: `${EXAMPLE_VOCABULARY[ids[i] ?? 0]} → row ${ids[i]} → ${formatVector(r)}` })),
            { label: `onehot(${first})`, value: formatVector(oneHot(first, E.values.length), 0) },
            { label: `onehot(${first}) · E`, value: `${formatVector(oneHotLookup(E, first))} (same as row ${first})` },
          ],
        };
      } catch (error) {
        return fail(error);
      }
    },
  },
  similarity: {
    intro: "Ranks every other token in the example table by cosine similarity to the one you choose.",
    inputs: [
      { label: "Token", defaultValue: "cat" },
      { label: "How many (k)", defaultValue: "5" },
    ],
    samples: [
      { label: "cat", values: ["cat", "5"] },
      { label: "sat", values: ["sat", "3"] },
      { label: "the", values: ["the", "5"] },
      { label: "Unknown", values: ["bird", "3"] },
    ],
    run: ([token = "", kText = ""]) => {
      const k = wholeNumber(kText);
      if (k === null || k < 1) return { ok: false, message: "k must be a whole number of at least 1." };
      try {
        const ranked = mostSimilar(E, token.trim().toLowerCase(), k);
        const query = row(token.trim().toLowerCase());
        return {
          ok: true,
          rows: [
            { label: "vector", value: formatVector(query) },
            { label: "normalised", value: formatVector(normalize(query), 3) },
            ...ranked.map((n, i) => ({ label: `#${i + 1} ${n.token}`, value: `cos ${formatCompact(n.cosine)} · θ ${formatCompact(n.degrees)}°` })),
          ],
        };
      } catch (error) {
        return fail(error);
      }
    },
  },
  training: {
    intro: "Repeats the Learn lesson's training step: e = [0.5, −0.2], target “sat”.",
    inputs: [
      { label: "Learning rate η", defaultValue: "0.5" },
      { label: "Steps", defaultValue: "5" },
    ],
    samples: [
      { label: "η = 0.5", values: ["0.5", "5"] },
      { label: "Small η", values: ["0.05", "5"] },
      { label: "Large η", values: ["4", "5"] },
    ],
    run: ([rateText = "", stepsText = ""]) => {
      const rate = decimal(rateText);
      const steps = wholeNumber(stepsText);
      if (rate === null || steps === null) return { ok: false, message: "Use a number for η and a whole number of steps." };
      try {
        const history = trainSteps({ embedding: TRAINING_STEP.embedding, outputs: [TRAINING_STEP.outputs.sat, TRAINING_STEP.outputs.ran], target: 0 }, rate, steps);
        return {
          ok: true,
          rows: history.map((s, i) => ({
            label: `step ${i + 1}`,
            value: `p_sat ${formatCompact(s.before.probabilities[0] ?? 0)} → ${formatCompact(s.after.probabilities[0] ?? 0)} · loss ${formatCompact(s.before.loss)} → ${formatCompact(s.after.loss)} · e = ${formatVector(s.updated, 3)}`,
          })),
        };
      } catch (error) {
        return fail(error);
      }
    },
  },
  positions: {
    intro: "Adds the example position table to each token's row: X = E + P (up to 5 tokens).",
    inputs: [{ label: "Text", defaultValue: "the cat and the dog" }],
    samples: [
      { label: "Repeated token", values: ["the cat and the dog"] },
      { label: "Same word three times", values: ["dog dog dog"] },
      { label: "Too long", values: ["the cat and the dog ran"] },
    ],
    run: ([text = ""]) => {
      try {
        const ids = tokenIds(E, text);
        if (ids.length === 0) return { ok: false, message: "Type at least one word." };
        const rows = lookupSequence(E, ids);
        const x = addPositions(rows, P);
        return { ok: true, rows: x.map((xi, i) => ({ label: `${i} ${EXAMPLE_VOCABULARY[ids[i] ?? 0]}`, value: `${formatVector(rows[i] ?? [])} + ${formatVector(P[i] ?? [])} = ${formatVector(xi)}` })) };
      } catch (error) {
        return fail(error);
      }
    },
  },
  pipeline: {
    intro: "Runs every stage from text to Transformer input, then compares any repeated tokens before and after adding positions.",
    inputs: [{ label: "Text", defaultValue: "the cat and the dog" }],
    samples: [
      { label: "Repeated token", values: ["the cat and the dog"] },
      { label: "Three dogs", values: ["dog dog dog"] },
      { label: "Unknown word", values: ["the bird"] },
    ],
    run: ([text = ""]) => {
      try {
        const result = embedText(E, P, text);
        if (result.ids.length === 0) return { ok: false, message: "Type at least one word." };
        const rows = [
          { label: "1. tokens", value: result.tokens.join(" · ") },
          { label: "2. token IDs", value: `[${result.ids.join(", ")}]` },
          ...result.embeddings.map((r, i) => ({ label: `3. E row, pos ${i}`, value: formatVector(r) })),
          ...result.inputs.map((r, i) => ({ label: `4. X = E + P, pos ${i}`, value: formatVector(r) })),
        ];
        result.ids.forEach((id, i) => {
          const j = result.ids.indexOf(id, i + 1);
          if (j !== -1) {
            const c = comparePositions(result, i, j);
            rows.push({ label: `5. positions ${i} and ${j}`, value: `cos before ${formatCompact(c.embeddings)} · after ${formatCompact(c.inputs)}` });
          }
        });
        return { ok: true, rows };
      } catch (error) {
        return fail(error);
      }
    },
  },
};

// ── Exercises: find the correct implementation ───────────────────────────────

export const EXERCISES: Readonly<Record<ExerciseLessonId, CandidateExercise>> = {
  "embedding-matrix": {
    prompt: "Three versions of getRow. Only one returns the right row for every valid ID and refuses every invalid one. Pick one and run the tests.",
    cases: [
      { call: "getRow(E, 2)", args: [E, 2], expected: { kind: "value", value: [0.8, 0.1, -0.4, 0.3] }, why: "Row 2 is “cat”." },
      { call: "getRow(E, 0)", args: [E, 0], expected: { kind: "value", value: [0, 0, 0, 0] }, why: "Row 0 is the padding token: IDs start at 0." },
      { call: "getRow(E, 7)", args: [E, 7], expected: { kind: "throws" }, why: "A 7-row table has IDs 0 to 6." },
      { call: "getRow(E, -1)", args: [E, -1], expected: { kind: "throws" }, why: "IDs are never negative." },
    ],
    candidates: [
      { id: "v1", snippet: "get-row-v1", run: (a) => getRowV1(a[0] as EmbeddingMatrix, a[1] as number), bug: "Off by one: `id > length` lets id = length through, which reads a row that does not exist (undefined)." },
      { id: "v2", snippet: "get-row-v2", run: (a) => getRowV2(a[0] as EmbeddingMatrix, a[1] as number), bug: null },
      { id: "v3", snippet: "get-row-v3", run: (a) => getRowV3(a[0] as EmbeddingMatrix, a[1] as number), bug: "Counts from 1: values[id − 1] returns the previous token's row, and ID 0 has nothing before it." },
    ],
  },
  "embedding-lookup": {
    prompt: "Three versions of lookupSequence. Only one returns one row per ID, in the original order, and refuses unknown IDs.",
    cases: [
      { call: "lookup(E, [1, 2, 6, 1, 3])", args: [E, [1, 2, 6, 1, 3]], expected: { kind: "value", value: [row("the"), row("cat"), row("and"), row("the"), row("dog")] }, why: "Five positions, five rows; “the” appears twice." },
      { call: "lookup(E, [3, 2])", args: [E, [3, 2]], expected: { kind: "value", value: [row("dog"), row("cat")] }, why: "Order follows the sentence, not the IDs." },
      { call: "lookup(E, [9])", args: [E, [9]], expected: { kind: "throws" }, why: "There is no row 9." },
    ],
    candidates: [
      { id: "v1", snippet: "lookup-v1", run: (a) => lookupV1(a[0] as EmbeddingMatrix, a[1] as number[]), bug: "Removes repeated IDs: every position needs its own vector, even when the token repeats. It also returns undefined for unknown IDs." },
      { id: "v2", snippet: "lookup-v2", run: (a) => lookupV2(a[0] as EmbeddingMatrix, a[1] as number[]), bug: "Sorts the IDs, which scrambles the word order the model must see. It also returns undefined for unknown IDs." },
      { id: "v3", snippet: "lookup-v3", run: (a) => lookupV3(a[0] as EmbeddingMatrix, a[1] as number[]), bug: null },
    ],
  },
  similarity: {
    prompt: "Three versions of a nearest-neighbour ranking. Only one ranks by cosine similarity and leaves out the query itself.",
    cases: [
      { call: "rank(cat, k = 1)", args: [EXAMPLE_VOCABULARY, EXAMPLE_EMBEDDINGS, 2, 1], expected: { kind: "value", value: ["dog"] }, why: "dog is cat's nearest neighbour (cos ≈ 0.979)." },
      { call: "rank(cat, k = 5)", args: [EXAMPLE_VOCABULARY, EXAMPLE_EMBEDDINGS, 2, 5], expected: { kind: "value", value: ["dog", "the", "and", "sat", "ran"] }, why: "cos: 0.979, −0.042, −0.246, −0.260, −0.267." },
      { call: "rank(sat, k = 1)", args: [EXAMPLE_VOCABULARY, EXAMPLE_EMBEDDINGS, 4, 1], expected: { kind: "value", value: ["ran"] }, why: "sat and ran have cos ≈ 0.970." },
    ],
    candidates: [
      { id: "v1", snippet: "rank-v1", run: (a) => rankV1(a[0] as string[], a[1] as number[][], a[2] as number, a[3] as number), bug: "Ranks by the raw dot product, which also rewards longer vectors: ran (−0.24) beats sat (−0.26) on dot product but not on direction." },
      { id: "v2", snippet: "rank-v2", run: (a) => rankV2(a[0] as string[], a[1] as number[][], a[2] as number, a[3] as number), bug: "Forgets to skip the query: every vector is most similar to itself (cos = 1)." },
      { id: "v3", snippet: "rank-v3", run: (a) => rankV3(a[0] as string[], a[1] as number[][], a[2] as number, a[3] as number), bug: null },
    ],
  },
  training: {
    prompt: "Three versions of one gradient-descent update. Only one moves the embedding against the gradient by learning rate × gradient.",
    cases: [
      { call: "update([1, 1], [0.5, −1], 0.1)", args: [[1, 1], [0.5, -1], 0.1], expected: { kind: "value", value: [0.95, 1.1] }, why: "[1 − 0.05, 1 + 0.1]." },
      { call: "update([0.5, −0.2], [−0.4, 0.4], 0.5)", args: [[0.5, -0.2], [-0.4, 0.4], 0.5], expected: { kind: "value", value: [0.7, -0.4] }, why: "[0.5 + 0.2, −0.2 − 0.2]." },
      { call: "update([2, 3], [1, 1], 0)", args: [[2, 3], [1, 1], 0], expected: { kind: "value", value: [2, 3] }, why: "A learning rate of 0 changes nothing." },
    ],
    candidates: [
      { id: "v1", snippet: "update-v1", run: (a) => updateV1(a[0] as number[], a[1] as number[], a[2] as number), bug: "Adds the gradient: that is gradient ascent, which makes the loss larger." },
      { id: "v2", snippet: "update-v2", run: (a) => updateV2(a[0] as number[], a[1] as number[], a[2] as number), bug: null },
      { id: "v3", snippet: "update-v3", run: (a) => updateV3(a[0] as number[], a[1] as number[], a[2] as number), bug: "Ignores the learning rate, so every step is a full-gradient jump that can overshoot." },
    ],
  },
  positions: {
    prompt: "Three versions of adding positions. Only one adds each position's own row of P, element by element.",
    cases: [
      { call: "add([[1, 2], [1, 2]], [[0.1, 0], [0, 0.1]])", args: [[[1, 2], [1, 2]], [[0.1, 0], [0, 0.1]]], expected: { kind: "value", value: [[1.1, 2], [1, 2.1]] }, why: "Position 0 adds [0.1, 0]; position 1 adds [0, 0.1]." },
      { call: "add([[1, 0]], [[0, 1], [5, 5]])", args: [[[1, 0]], [[0, 1], [5, 5]]], expected: { kind: "value", value: [[1, 1]] }, why: "One token uses only P[0]." },
      { call: "add(3 rows, 2 positions)", args: [[[1], [2], [3]], [[0], [0]]], expected: { kind: "throws" }, why: "Position 2 has no row in P." },
    ],
    candidates: [
      { id: "v1", snippet: "positions-v1", run: (a) => positionsV1(a[0] as number[][], a[1] as number[][]), bug: null },
      { id: "v2", snippet: "positions-v2", run: (a) => positionsV2(a[0] as number[][], a[1] as number[][]), bug: "Adds P[0] everywhere: every position gets the same offset, so repeated tokens stay identical." },
      { id: "v3", snippet: "positions-v3", run: (a) => positionsV3(a[0] as number[][], a[1] as number[][]), bug: "Concatenates instead of adding: the result has 2d components, not d." },
    ],
  },
  pipeline: {
    prompt: "Three versions of the whole pipeline. Only one looks up each token's own row and then adds its position's row.",
    cases: [
      { call: "pipeline(\"the cat\")", args: [E, P, "the cat"], expected: { kind: "value", value: [sum(row("the"), P[0] ?? []), sum(row("cat"), P[1] ?? [])] }, why: "[the + P[0], cat + P[1]]." },
      { call: "pipeline(\"dog\")", args: [E, P, "dog"], expected: { kind: "value", value: [sum(row("dog"), P[0] ?? [])] }, why: "dog + P[0] = [0.75, 0.2, −0.2, 0.35]." },
      { call: "pipeline(\"the bird\")", args: [E, P, "the bird"], expected: { kind: "throws" }, why: "“bird” is not in the vocabulary." },
    ],
    candidates: [
      { id: "v1", snippet: "pipeline-v1", run: (a) => pipelineV1(a[0] as EmbeddingMatrix, a[1] as number[][], a[2] as string), bug: "Adds the position to the token ID (id + position) instead of to the vector, so later tokens read the wrong row." },
      { id: "v2", snippet: "pipeline-v2", run: (a) => pipelineV2(a[0] as EmbeddingMatrix, a[1] as number[][], a[2] as string), bug: "Skips the positional step: the model would see the same vector for a word wherever it appears." },
      { id: "v3", snippet: "pipeline-v3", run: (a) => pipelineV3(a[0] as EmbeddingMatrix, a[1] as number[][], a[2] as string), bug: null },
    ],
  },
};

export { EmbeddingError };
