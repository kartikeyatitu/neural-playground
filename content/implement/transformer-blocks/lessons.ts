/**
 * The Transformer Blocks Implementation Lab: lesson list, chapters, introduction and the pipeline
 * diagram's stages. Lesson bodies are in ./course-lessons.ts; code comes from the real source
 * (code-snippets.generated.ts). Inline `code` renders as code.
 */
import { MAX_BLOCKS } from "../../../lib/transformer/block";
import type { PipelineStage, TracedCourseIntroduction } from "../types";

export const TB_LESSON_IDS = ["how-this-lab-works", "linear", "activations", "ffn", "swiglu", "residual", "layer-norm", "rms-norm", "pre-ln", "post-ln", "stacking", "cost", "edge-cases"] as const;
export type TbLessonId = (typeof TB_LESSON_IDS)[number];

const LAYERS = "1 · Layers and activations";
const FFN = "2 · Feed-forward networks";
const NORMS = "3 · Residuals and normalisation";
const BLOCKS = "4 · Blocks and stacks";
const QUALITY = "5 · Engineering and verification";

export const TB_LESSONS: readonly { id: TbLessonId; title: string; summary: string; chapter?: string }[] = [
  { id: "how-this-lab-works", title: "How this lab works", summary: "What you build, how the code runs, what is simplified" },
  { id: "linear", title: "Linear layers", summary: "x·W + b for every token row", chapter: LAYERS },
  { id: "activations", title: "Activation functions", summary: "ReLU, exact GELU with erf, SiLU", chapter: LAYERS },
  { id: "ffn", title: "Feed-forward networks", summary: "Expand, activate, project back", chapter: FFN },
  { id: "swiglu", title: "SwiGLU", summary: "A SiLU gate times an up projection", chapter: FFN },
  { id: "residual", title: "Residual connections", summary: "x + Sublayer(x)", chapter: NORMS },
  { id: "layer-norm", title: "LayerNorm", summary: "Per-token mean, variance, ε, γ, β", chapter: NORMS },
  { id: "rms-norm", title: "RMSNorm", summary: "Divide by the root mean square", chapter: NORMS },
  { id: "pre-ln", title: "Pre-LN blocks", summary: "h = x + MHA(LN(x)), y = h + FFN(LN(h))", chapter: BLOCKS },
  { id: "post-ln", title: "Post-LN blocks", summary: "h = LN(x + MHA(x)), y = LN(h + FFN(h))", chapter: BLOCKS },
  { id: "stacking", title: "Stacking blocks", summary: "N blocks and a final norm", chapter: BLOCKS },
  { id: "cost", title: "Parameters, complexity and memory", summary: "Counting a block and a stack", chapter: QUALITY },
  { id: "edge-cases", title: "Edge cases and testing", summary: "ε, overflow, tolerances, inference mode", chapter: QUALITY },
];

export const TB_PIPELINE: readonly PipelineStage[] = [
  { id: "linear", label: "Linear layer", fn: "linearProjection", shape: "[n × d_out]" },
  { id: "activation", label: "Activation", fn: "applyActivation", shape: "[n × d_ff]" },
  { id: "ffn", label: "FFN / SwiGLU", fn: "feedForward · swiGlu", shape: "[n × d_model]" },
  { id: "residual", label: "Residual", fn: "addResidual", shape: "[n × d_model]" },
  { id: "norm", label: "Normalisation", fn: "layerNorm · rmsNorm", shape: "[n × d_model]" },
  { id: "block", label: "Block", fn: "transformerBlock", shape: "[n × d_model]" },
  { id: "stack", label: "Stack", fn: "transformerStack", shape: "[n × d_model]" },
  { id: "cost", label: "Counts", fn: "blockParameterCount · blockCost", shape: "numbers" },
];

export const TB_INTRODUCTION: TracedCourseIntroduction = {
  problem: [
    "A Transformer block is a handful of small, testable functions: linear layers, an activation, a feed-forward network, residual additions and a normalisation, arranged around multi-head attention. This course builds each one in TypeScript, then assembles Pre-LN and Post-LN blocks and stacks them.",
    "Attention itself comes from Module 05 (`multiHeadAttention`); nothing it does is re-implemented. Every function checks its shapes before computing and returns new arrays, so the same code drives the lesson, the lab and these exercises.",
  ],
  build: [
    "`linearProjection` (reused), `relu`, exact `gelu` with a hand-written `erf`, `geluTanh`, `silu` and `applyActivation`.",
    "`feedForward` (expand, activate, project) and `swiGlu` (gate ⊙ up, then down).",
    "`addResidual`, `layerNorm` and `rmsNorm` with ε and learned γ, β.",
    "`transformerBlock` in both arrangements, `transformerStack`, and parameter and multiplication counts.",
  ],
  concepts: [
    { name: "Higher-order functions", why: "`applyActivation` looks a function up by name and applies it to every entry with `map`; the same pattern turns one formula into a matrix operation." },
    { name: "Records of functions", why: "`Record<ActivationName, (x: number) => number>` maps each name to its function, so adding an activation is one line and TypeScript checks every name is covered." },
    { name: "reduce", why: "Means, variances and sums of squares are folds over a row: `row.reduce((sum, v) => sum + v, 0) / d`." },
    { name: "Discriminated unions", why: "`NormLayer` is `{ kind: \"layer\" } | { kind: \"rms\" }` and `FeedForwardLayer` is `{ kind: \"standard\" } | { kind: \"swiglu\" }`; checking `kind` narrows the type, so only valid parameters are read." },
    { name: "Optional parameters with defaults", why: "`params.epsilon ?? LAYER_NORM_EPSILON` and `params.gamma?.[j] ?? 1` give PyTorch's defaults without overloads." },
    { name: "Pure functions and immutability", why: "Every function returns new arrays (`input.map((row) => [...row])` before a block), so results can be shown side by side and tests are simple." },
    { name: "Loops with accumulators", why: "A stack is a `for … of` loop that replaces `stream` with each block's output: clearer than a recursive fold for a short, ordered pipeline." },
    { name: "Typed errors", why: "Every refusal is an `AttentionError` with a `problem` code (`shape-mismatch`, `invalid-scale`, …), reused from the attention library." },
  ],
  complexity: [
    "Time is counted in multiplications. n is the number of tokens, d = d_model, d_ff the FFN width.",
    "Auxiliary space is the extra memory beyond the inputs and the returned result; total space adds the returned result. Inputs are never counted.",
  ],
  simplified: [
    `Small matrices (d_model = 4) so every number can be printed; stacks of at most ${MAX_BLOCKS} blocks.`,
    "Hand-made or seeded weights; nothing is trained. Dropout is implemented but switched off: every result is the inference path.",
    "One sequence at a time, 64-bit numbers; real implementations use batches on GPUs, fused kernels and lower precision.",
  ],
};
