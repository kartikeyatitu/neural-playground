/**
 * The Transformer Architectures Implementation Lab: lesson list, chapters, introduction and the
 * pipeline diagram's stages. Lesson bodies are in ./course-lessons.ts; code comes from the real
 * source (code-snippets.generated.ts). Inline `code` renders as code.
 */
import type { PipelineStage, TracedCourseIntroduction } from "../types";

export const TA_LESSON_IDS = ["how-this-lab-works", "configuration", "encoder-masks", "causal-masks", "cross-attention", "encoder-stack", "decoder-only", "decoder-layer", "encoder-decoder", "vocabulary-head", "testing"] as const;
export type TaLessonId = (typeof TA_LESSON_IDS)[number];

const SETUP = "1 · Models and masks";
const ATTENTION = "2 · Cross-attention";
const STACKS = "3 · The three families";
const OUTPUTS = "4 · Outputs and verification";

export const TA_LESSONS: readonly { id: TaLessonId; title: string; summary: string; chapter?: string }[] = [
  { id: "how-this-lab-works", title: "How this lab works", summary: "What you build, how the code runs, what is simplified" },
  { id: "configuration", title: "Model configuration and types", summary: "One model type for three families; embeddings + positions", chapter: SETUP },
  { id: "encoder-masks", title: "Encoder masks", summary: "Bidirectional attention over real tokens", chapter: SETUP },
  { id: "causal-masks", title: "Decoder causal masks", summary: "Token i sees keys j ≤ i", chapter: SETUP },
  { id: "cross-attention", title: "Cross-attention", summary: "Q from the decoder, K and V from the encoder", chapter: ATTENTION },
  { id: "encoder-stack", title: "Encoder layers and stack", summary: "BERT-style: N bidirectional blocks", chapter: STACKS },
  { id: "decoder-only", title: "Decoder-only layers and stack", summary: "GPT-style: causal blocks, no cross-attention", chapter: STACKS },
  { id: "decoder-layer", title: "The encoder-decoder decoder layer", summary: "Self-attention, cross-attention, FFN", chapter: STACKS },
  { id: "encoder-decoder", title: "The complete encoder-decoder pass", summary: "Encode once, decode with cross-attention", chapter: STACKS },
  { id: "vocabulary-head", title: "Vocabulary projection and task outputs", summary: "Tied heads, logits, MLM and next-token outputs", chapter: OUTPUTS },
  { id: "testing", title: "Testing and complexity", summary: "Causal isolation, padding, parameter counts", chapter: OUTPUTS },
];

export const TA_PIPELINE: readonly PipelineStage[] = [
  { id: "embed", label: "Embed", fn: "embedTokens · describeModel", shape: "[n × d_model]" },
  { id: "masks", label: "Masks", fn: "encoderMask · decoderMask · crossMask", shape: "[n × n] / [n_t × n_s]" },
  { id: "cross", label: "Cross-attention", fn: "crossAttention", shape: "[n_t × d_model]" },
  { id: "encoder", label: "Encoder stack", fn: "encoderForward", shape: "[n_s × d_model]" },
  { id: "decoder-only", label: "Decoder-only stack", fn: "decoderOnlyForward", shape: "[n × d_model]" },
  { id: "decoder-layer", label: "Decoder layer", fn: "decoderLayer", shape: "[n_t × d_model]" },
  { id: "encoder-decoder", label: "Encoder-decoder", fn: "encoderDecoderForward", shape: "[n_t × V]" },
  { id: "head", label: "Vocabulary head", fn: "vocabularyProjection", shape: "[n × V]" },
  { id: "cost", label: "Counts", fn: "architectureParameterCount", shape: "numbers" },
];

export const TA_INTRODUCTION: TracedCourseIntroduction = {
  problem: [
    "Encoder-only (BERT), decoder-only (GPT, LLaMA) and encoder-decoder (the original Transformer, T5) models are built from the same parts: embeddings, attention, feed-forward networks, norms and residuals. They differ in which masks they use, whether they have cross-attention, and what their output head predicts. This course builds all three forward passes in TypeScript from the tested blocks of Modules 05 and 06.",
    "Every weight comes from a fixed seed and is labelled synthetic. Nothing is trained, so predictions mean nothing; what the tests check is what matters architecturally: shapes, which positions can influence which outputs, and that padding has no effect.",
  ],
  build: [
    "`describeModel` (a configuration check) and `embedTokens` (table rows plus sinusoidal positions).",
    "`encoderMask`, `decoderMask` and `crossMask`, built from Module 05's mask helpers.",
    "`crossAttention`: multi-head attention whose queries and keys come from different sequences.",
    "`encoderForward`, `decoderOnlyForward`, `decoderLayer` and `encoderDecoderForward`.",
    "`vocabularyProjection` with a tied or untied head, and `architectureParameterCount`.",
  ],
  concepts: [
    { name: "One type, three families", why: "`ArchitectureModel` holds encoder blocks, decoder-only blocks and decoder layers side by side; each forward function reads only the parts its family uses." },
    { name: "Interfaces that compose", why: "`DecoderLayerParams` reuses `NormLayer` and `FeedForwardLayer` from Module 06, so a decoder layer is described by the same parts as a block plus one more attention." },
    { name: "Boolean matrices", why: "Masks are `boolean[][]` where true means “may attend”; combining two is an element-wise AND (`combineMasks`)." },
    { name: "Optional properties", why: "`outputWeights?: Matrix` — when absent, the head is tied and `vocabularyProjection` builds Eᵀ itself." },
    { name: "Loops that replace a stream", why: "Each stack is `for (const params of …) stream = layer(stream, …).output`, the residual stream passed from layer to layer." },
    { name: "Results that keep intermediates", why: "Forward passes return masks, per-layer outputs and attention weights, so tests and the lab can check what happened, not only the answer." },
    { name: "Typed errors", why: "Refusals reuse `AttentionError` codes: `shape-mismatch` for widths, `invalid-mask` for padding flags, `too-long` for empty or oversized sequences." },
  ],
  complexity: [
    "n_s is the source length, n_t (or n) the target length, d = d_model, d_ff the FFN width, V the vocabulary, L the number of layers.",
    "Auxiliary space is the memory used beyond the inputs and the returned result; total space adds the returned result. Inputs (ids, weights) are never counted. Forward passes here also return every intermediate, which the totals state.",
  ],
  simplified: [
    "A 12-token vocabulary, d_model = 8, 2 heads, d_ff = 16, two layers per stack; sequences of up to 8 tokens in the runners.",
    "Synthetic, seeded weights: never trained, outputs carry no meaning. Sinusoidal positions are added once; real models may use learned, relative or rotary positions.",
    "Inference only: no dropout, no loss, no gradients. Teacher forcing appears as a forward pass over a shifted target; generation loops are Module 08.",
  ],
};
