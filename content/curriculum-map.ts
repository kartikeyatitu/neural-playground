/**
 * The end-to-end map on /learn: where each module sits in a decoder-only language model during
 * inference. Plain data, rendered by components/learn/CurriculumMap.tsx. It distinguishes
 * sequential stages, the parts INSIDE a repeated Transformer block, architecture choices (which
 * are alternatives, not stages) and training versus inference.
 */
import type { Tone } from "./llm/figure-types";
import type { ModuleId } from "./modules";

export interface MapStep {
  label: string;
  /** What the data looks like after this step, e.g. "[t × d]". */
  shape?: string;
  detail: string;
  tone: Tone;
  modules: readonly ModuleId[];
  /** Drawn as one short line (norms and residual additions inside the block). */
  compact?: boolean;
}

/** Before the repeated blocks: text to vectors. */
export const MAP_INPUT: readonly MapStep[] = [
  { label: "Raw text", detail: "“The cat sat”", tone: "input", modules: [], compact: true },
  { label: "Tokenization", shape: "t token IDs", detail: "Split the text into vocabulary pieces and look up each piece's integer ID.", tone: "input", modules: ["tokenization"] },
  { label: "Embedding lookup", shape: "[t × d]", detail: "Each ID selects one row of a learned table: one vector per token.", tone: "input", modules: ["embeddings"] },
  { label: "Absolute positions (if used)", shape: "[t × d]", detail: "Sinusoidal or learned position vectors are ADDED to the embeddings here. Models using RoPE skip this and rotate Q and K inside attention instead.", tone: "input", modules: ["positional-encoding"] },
];

/** The module that teaches the block as a whole (linked from the block's header). */
export const MAP_BLOCK_MODULES: readonly ModuleId[] = ["transformer-blocks"];

/** Inside ONE Transformer block; the model stacks N of them. Pre-LN order. */
export const MAP_BLOCK: readonly MapStep[] = [
  { label: "Norm", detail: "LayerNorm or RMSNorm, before the sub-layer", tone: "norm", modules: [], compact: true },
  {
    label: "Self-attention",
    shape: "[t × d]",
    detail: "Every position mixes in information from the positions it may see (causal mask). It runs as several heads in parallel: multi-head attention is how this one layer is built, not an extra stage after it. RoPE, when used, rotates Q and K here.",
    tone: "attention",
    modules: ["self-attention", "multi-head-attention", "positional-encoding"],
  },
  { label: "+ residual", detail: "add the sub-layer's input back to its output", tone: "residual", modules: [], compact: true },
  { label: "Norm", detail: "before the feed-forward network", tone: "norm", modules: [], compact: true },
  { label: "Feed-forward network", shape: "[t × d]", detail: "The same small MLP applied to each position separately: expand, activate (GELU, SiLU, SwiGLU…), contract.", tone: "ffn", modules: ["transformer-blocks"] },
  { label: "+ residual", detail: "the result feeds the next block", tone: "residual", modules: [], compact: true },
];

/** After the last block: vectors to a chosen token. */
export const MAP_OUTPUT: readonly MapStep[] = [
  { label: "Final norm and vocabulary projection", shape: "[t × V]", detail: "One logit per vocabulary entry at every position.", tone: "logits", modules: ["transformer-architectures"] },
  { label: "Decoding", shape: "1 token ID", detail: "Softmax over the LAST position's logits, optional temperature, top-k and top-p, then a greedy or sampled choice.", tone: "output", modules: ["llm-inference"] },
];

export const MAP_LOOP = {
  label: "Autoregressive loop (inference only)",
  detail: "The chosen token is appended to the input and the model runs again, until an end token, a token budget or the context limit. A KV cache keeps earlier positions' keys and values, so each new step processes only the new token, while attention still reads every cached position.",
  modules: ["llm-inference"] as readonly ModuleId[],
};

export const MAP_ARCHITECTURES = {
  title: "Architecture choices, not stages",
  modules: ["transformer-architectures"] as readonly ModuleId[],
  items: [
    { label: "Decoder-only (shown above)", detail: "Causal self-attention only. GPT-style models." },
    { label: "Encoder-only", detail: "Bidirectional self-attention, no generation loop. BERT-style models." },
    { label: "Encoder–decoder", detail: "An encoder reads the source; each decoder block adds cross-attention to the encoder's output. The original Transformer and T5-style models." },
  ],
} as const;

export const MAP_TRAINING = {
  title: "Training versus inference",
  items: [
    { label: "Training", detail: "Logits at every position are compared with the known next tokens (cross-entropy loss), all in one parallel pass. Nothing is sampled. This course does not train models." },
    { label: "Inference", detail: "Only the last position's logits choose the next token, one token per step, through the loop above." },
  ],
} as const;
