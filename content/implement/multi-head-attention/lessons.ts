/**
 * The Multi-Head Attention Implementation Lab: lesson list, chapters and the introduction's text.
 * Lesson bodies are in ./course-lessons.ts; code is never written here (see
 * code-snippets.generated.ts). Inline `code` in text renders as code.
 */
import { MAX_ATTENTION_DIMENSION, MAX_ATTENTION_HEADS, MAX_ATTENTION_SEQUENCE_LENGTH } from "../../../lib/attention/limits";

export const MULTI_HEAD_LESSON_IDS = [
  "how-this-lab-works",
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
export type MultiHeadLessonId = (typeof MULTI_HEAD_LESSON_IDS)[number];

export interface MultiHeadLessonInfo {
  id: MultiHeadLessonId;
  title: string;
  summary: string;
  /** The chapter the lesson belongs to; the introduction has none. */
  chapter?: string;
}

const FOUNDATIONS = "1 · Foundations";
const PROJECTIONS = "2 · Projections and attention";
const MASKS = "3 · Masks and positions";
const COMBINING = "4 · Combining heads";
const ENGINEERING = "5 · Engineering and verification";

/** Every lesson of the course in order. */
export const MULTI_HEAD_LESSONS: readonly MultiHeadLessonInfo[] = [
  { id: "how-this-lab-works", title: "How this lab works", summary: "What you build, how the code runs, what is simplified" },
  { id: "configuration", title: "Configuration, types and validation", summary: "d_model, h, dₖ, dᵥ: resolve and check before allocating", chapter: FOUNDATIONS },
  { id: "split-heads", title: "Splitting packed tensors into heads", summary: "[n × h·d] → h × [n × d] with slice", chapter: FOUNDATIONS },
  { id: "head-projections", title: "Independent head projections", summary: "Each head's own Wqᵢ, Wkᵢ, Wvᵢ", chapter: PROJECTIONS },
  { id: "packed-projections", title: "Packed projections and equivalence", summary: "One product for every head, then split", chapter: PROJECTIONS },
  { id: "attention-per-head", title: "Attention in every head", summary: "Scaled dot-product attention, h times", chapter: PROJECTIONS },
  { id: "masks", title: "Masks and fully masked rows", summary: "One causal/padding mask shared by every head", chapter: MASKS },
  { id: "positions", title: "Additive positions and per-head RoPE", summary: "Add once to X, or rotate Qᵢ and Kᵢ", chapter: MASKS },
  { id: "concatenation", title: "Concatenating head outputs", summary: "h × [n × dᵥ] → [n × h·dᵥ]", chapter: COMBINING },
  { id: "output-projection", title: "Output projection Wᴼ and bias", summary: "Concat·Wᴼ + bias mixes the heads", chapter: COMBINING },
  { id: "complete-layer", title: "The complete multi-head layer", summary: "Every step in one pure function", chapter: COMBINING },
  { id: "cost", title: "Parameters, complexity and memory", summary: "4·d_model², h·n² and bytes", chapter: ENGINEERING },
  { id: "edge-cases", title: "Edge cases, stability and testing", summary: "Overflow, fully masked rows, tolerances", chapter: ENGINEERING },
];

/** The introduction's text. */
export const MULTI_HEAD_INTRODUCTION = {
  problem: [
    "Multi-head attention runs h small attention heads side by side on the same tokens. Each head has its own learned projections, so each can compute its own attention pattern; their outputs are joined and mixed by one more projection, Wᴼ.",
    "Almost nothing here is new arithmetic. The heads reuse the single-head functions from the Self-Attention course; what is new is bookkeeping: choosing the widths, cutting packed matrices into heads, applying masks and positions in the right place, joining the results, and checking every shape before any work is done. This course builds that bookkeeping in TypeScript, ending with `multiHeadAttention`, the function the Learn lesson and the lab use.",
  ],
  build: [
    "A configuration type, d_k and d_v resolved from d_model and h, and validation before anything is allocated.",
    "`splitHeads` and `concatenateHeads`: pure rearrangements of columns, with no arithmetic.",
    "Per-head projections, the packed projection, and a proof by test that both give the same numbers.",
    "Attention in every head, one shared mask, fully masked rows, and positions added once or rotated per head.",
    "The output projection Wᴼ with its bias, the complete layer, and its parameter, multiplication and memory counts.",
  ],
  steps: [
    { title: "Read and picture", text: "The idea, the equations, the shapes, and a diagram of where the lesson's function sits in the layer." },
    { title: "Watch the code run", text: "Step through the real function line by line, with the matrices, slices and loop iterations it touches highlighted." },
    { title: "Find the correct version", text: "Three implementations; run them against fixed cases and find the one without a bug, before seeing the reference." },
    { title: "Read, run and test", text: "The library's exact source with a line-by-line walkthrough, the concepts it uses, its complexity, a runner for your own input, and the reference tests." },
  ],
  concepts: [
    { name: "Nested arrays as matrices", why: "A matrix is `readonly (readonly number[])[]`, a list of rows. Row i of X is `x[i]`; a column is read with `row[j]` across rows. Plain arrays need no library and print directly." },
    { name: "slice for column blocks", why: "`row.slice(start, end)` copies columns start … end − 1 without changing the row. Splitting heads is nothing more than this, once per head and row." },
    { name: "map, flatMap and reduce", why: "`map` builds a new array of the same length (one output row per input row), `flatMap` joins arrays end to end (concatenation), `reduce` folds a list into one number (a dot product, a sum)." },
    { name: "Array.from({ length })", why: "Creates an array of a known size from an index function, e.g. one entry per head. It replaces a `for` loop that pushes into an empty array." },
    { name: "Pure functions and immutability", why: "Every function returns new arrays and never writes to its inputs, so the same input always gives the same result, results can be shown side by side, and tests are simple." },
    { name: "Interfaces and type aliases", why: "`MultiHeadConfig`, `MultiHeadWeights` and `MultiHeadResult` name the shapes of the data, so the compiler catches a missing field or a misspelt name." },
    { name: "Optional properties", why: "`dK?: number` and `bo?: Vector` may be absent. With `exactOptionalPropertyTypes` an absent field is different from `undefined`, so code spreads `...(bias ? { bo: bias } : {})` instead of passing `undefined`." },
    { name: "Discriminated unions and narrowing", why: "`PositionOption` is `{ method: \"none\" } | { method: \"learned\"; table } | …`. Checking `position.method === \"learned\"` narrows the type, so `position.table` is available only where it exists." },
    { name: "Generics", why: "The Experiment lab runs every library call through `compute<T>(calculate: () => T): Computed<T>`. The type parameter T carries the result type through, so a successful result is still a `MultiHeadResult`, not `unknown`." },
    { name: "Typed errors", why: "`AttentionError` carries a machine-readable `problem` such as `shape-mismatch`, so tests and pages can react to the reason without parsing the message." },
  ],
  complexity: [
    "Time is counted in multiplications, the dominant operation of matrix products. n is the sequence length, h the number of heads.",
    "Auxiliary space is the extra memory a function uses beyond its inputs and its returned result. Total space adds the returned result (inputs are never counted, because the caller already holds them).",
    "Every lesson says which of the three it means. Counts are asymptotic (big-O) unless a formula is given exactly.",
  ],
  simplified: [
    `Matrices are small so every number can be printed. The functions accept up to ${MAX_ATTENTION_SEQUENCE_LENGTH} positions, ${MAX_ATTENTION_DIMENSION} columns and ${MAX_ATTENTION_HEADS} heads: limits of this educational library, not of Transformers.`,
    "The weights are small hand-made values chosen so each step can be checked on paper. Nothing is trained, and the heads' different patterns are built in by construction.",
    "One sequence, plain arrays of 64-bit numbers. Real implementations work on 4-D tensors [batch, heads, n, d] on a GPU, with fused attention kernels that never store the n × n matrices, and lower precision.",
  ],
} as const;
