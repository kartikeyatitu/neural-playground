/**
 * The Self-Attention Implementation Lab: lesson list, chapters and the introduction's text.
 * Lesson bodies are in ./course-lessons.ts; code is never written here (see
 * code-snippets.generated.ts). Inline `code` in text renders as code.
 */
import { MAX_ATTENTION_DIMENSION, MAX_ATTENTION_SEQUENCE_LENGTH } from "../../../lib/attention/limits";

export const SELF_ATTENTION_LESSON_IDS = [
  "how-this-lab-works",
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
export type SelfAttentionLessonId = (typeof SELF_ATTENTION_LESSON_IDS)[number];

export interface CourseLessonInfo {
  id: SelfAttentionLessonId;
  title: string;
  summary: string;
  /** The chapter the lesson belongs to; the introduction has none. */
  chapter?: string;
}

const FOUNDATIONS = "1 · Mathematical foundations";
const QKV = "2 · Constructing Q, K and V";
const SOFTMAX = "3 · Softmax and masking";
const AGGREGATION = "4 · Aggregation and complete attention";
const QUALITY = "5 · Positions and engineering quality";

/** Every lesson of the course in order. */
export const COURSE_LESSONS: readonly CourseLessonInfo[] = [
  { id: "how-this-lab-works", title: "How this lab works", summary: "What you build, what runs, what is simplified" },
  { id: "data-types", title: "Attention data types", summary: "Vectors, matrices, masks, shapes, errors", chapter: FOUNDATIONS },
  { id: "transpose", title: "Transpose", summary: "Rows become columns: [r × c] → [c × r]", chapter: FOUNDATIONS },
  { id: "matrix-multiply", title: "Matrix multiplication", summary: "Row · column, matching inner sizes", chapter: FOUNDATIONS },
  { id: "linear-projection", title: "Linear projection", summary: "X·W + b, every row the same way", chapter: FOUNDATIONS },
  { id: "query-key-value", title: "Generate Q, K and V", summary: "Three independent learned projections", chapter: QKV },
  { id: "attention-scores", title: "Calculate attention scores", summary: "S = QKᵀ, every query against every key", chapter: QKV },
  { id: "scaling", title: "Scale the scores", summary: "× 1/√dₖ, or an explicit multiplier", chapter: QKV },
  { id: "softmax", title: "Implement stable softmax", summary: "Subtract the maximum, normalize each row", chapter: SOFTMAX },
  { id: "causal-mask", title: "Causal masks", summary: "Itself and earlier: j ≤ i", chapter: SOFTMAX },
  { id: "padding-mask", title: "Padding masks", summary: "true = real token, combined with AND", chapter: SOFTMAX },
  { id: "weighted-sum", title: "Weighted sum of values", summary: "O = AV, row by row", chapter: AGGREGATION },
  { id: "scaled-dot-product", title: "Scaled dot-product attention", summary: "Scores → scale → mask → softmax → A·V", chapter: AGGREGATION },
  { id: "self-attention", title: "Self-attention", summary: "X → Q, K, V → attention → output", chapter: AGGREGATION },
  { id: "positions", title: "Positional integration", summary: "Add before projection, or rotate Q and K", chapter: QUALITY },
  { id: "edge-cases", title: "Edge cases, testing and cost", summary: "Masked rows, NaN, limits, n²", chapter: QUALITY },
];

/** The introduction's text. */
export const INTRODUCTION = {
  problem: [
    "Self-attention lets every token build a new vector from the whole sequence. The calculation is a short chain of matrix operations: project the input rows into queries, keys and values, compare every query with every key, scale and mask the scores, turn each row into weights with softmax, and mix the values with those weights.",
    "Each step is a small TypeScript function with checked inputs. This course builds them in order, from transpose and matrix multiplication up to `scaledDotProductAttention` and `selfAttention`, the same functions the lesson and the lab use.",
  ],
  build: [
    "Shapes and validation: vectors, matrices, masks, and a typed error for every refused input.",
    "Transpose, matrix multiplication and linear projections with optional biases.",
    "Q = XWq, K = XWk, V = XWv, the scores QKᵀ and their scaling by 1/√dₖ.",
    "A numerically stable softmax, causal and padding masks, and fully masked rows.",
    "Weighted sums of values, scaled dot-product attention and self-attention.",
    "Positional information applied once, edge cases, tolerances and cost.",
  ],
  steps: [
    { title: "Read", text: "The idea, the shapes, and a worked example whose numbers are calculated by the lesson’s own code." },
    { title: "Find the correct version", text: "Three implementations of the lesson's function; run them against fixed cases and find the one without a bug, before seeing the reference code." },
    { title: "Inspect the reference", text: "The real source of the library function, copied at build time, with the important lines explained." },
    { title: "Run and test", text: "Type your own matrices and see every intermediate value; run the reference tests; then the common mistakes and a knowledge check." },
  ],
  simplified: [
    `Matrices are small so every number can be printed. The functions accept up to ${MAX_ATTENTION_SEQUENCE_LENGTH} positions and ${MAX_ATTENTION_DIMENSION} columns: limits of this educational library, not of Transformers.`,
    "X and the weight matrices are small hand-made values, not trained parameters. Nothing here is trained.",
    "One attention head, one sequence, plain arrays of 64-bit numbers. Real implementations work on batches of tensors on a GPU, with many heads (Module 05), fused kernels and lower precision.",
  ],
} as const;
