/**
 * Every figure of the Transformer Architectures lesson, computed by lib/architectures (which reuses
 * the attention and block libraries) on the synthetic model in ./model-data.ts.
 */
import { combineMasks, createCausalMask } from "../../lib/attention/masks";
import { softmax } from "../../lib/attention/softmax";
import { crossMask, decoderMask, decoderOnlyForward, encoderDecoderForward, encoderForward, encoderMask } from "../../lib/architectures/architectures";
import { architectureParameterCount, type ArchitectureConfig } from "../../lib/architectures/cost";
import type { DiagramColumn, FigureTensor, LlmFigure, Tone } from "../llm/figure-types";
import { EXAMPLE_SOURCE, EXAMPLE_SOURCE_REAL, EXAMPLE_TARGET, MODEL, VOCABULARY, ids } from "./model-data";

const SRC = ids(EXAMPLE_SOURCE);
const TGT = ids(EXAMPLE_TARGET);
const SRC_LABELS = [...EXAMPLE_SOURCE];
const TGT_LABELS = [...EXAMPLE_TARGET];
const D8 = Array.from({ length: 8 }, (_, i) => `d${i}`);
const t = (name: string, values: readonly (readonly number[])[], rows: readonly string[], columns: readonly string[] = D8, tone: Tone = "input", digits = 2): FigureTensor => ({
  tensor: { name, values, rowLabels: rows, columnLabels: columns, digits },
  tone,
});

export const ENCODER = encoderForward(SRC, EXAMPLE_SOURCE_REAL, MODEL);
export const DECODER_ONLY = decoderOnlyForward(TGT, MODEL);
export const ENC_DEC = encoderDecoderForward(SRC, EXAMPLE_SOURCE_REAL, TGT, MODEL);

// ── Architecture diagrams ───────────────────────────────────────────────────────

const encoderColumn: DiagramColumn = {
  title: "Encoder",
  repeat: "× N",
  nodes: [
    { kind: "io", label: "source tokens + positions", shape: "[n_s × d_model]" },
    { kind: "sublayer", residual: true, nodes: [{ kind: "op", label: "Self-attention", detail: "bidirectional, padding masked", tone: "attention" }] },
    { kind: "op", label: "Add & Norm", tone: "norm" },
    { kind: "sublayer", residual: true, nodes: [{ kind: "op", label: "FFN", tone: "ffn" }] },
    { kind: "op", label: "Add & Norm", tone: "norm" },
    { kind: "io", label: "memory (encoder output)", shape: "[n_s × d_model]" },
  ],
};
const decoderColumn: DiagramColumn = {
  title: "Decoder (original)",
  repeat: "× N",
  nodes: [
    { kind: "io", label: "target tokens (shifted right) + positions", shape: "[n_t × d_model]" },
    { kind: "sublayer", residual: true, nodes: [{ kind: "op", label: "Masked self-attention", detail: "causal: j ≤ i", tone: "attention" }] },
    { kind: "op", label: "Add & Norm", tone: "norm" },
    { kind: "sublayer", residual: true, nodes: [{ kind: "input", label: "K, V from the encoder memory", tone: "cache" }, { kind: "op", label: "Cross-attention", detail: "Q from the decoder", tone: "cache" }] },
    { kind: "op", label: "Add & Norm", tone: "norm" },
    { kind: "sublayer", residual: true, nodes: [{ kind: "op", label: "FFN", tone: "ffn" }] },
    { kind: "op", label: "Add & Norm", tone: "norm" },
    { kind: "op", label: "Linear + softmax", detail: "next-token probabilities", tone: "logits" },
  ],
};
const gptColumn: DiagramColumn = {
  title: "Decoder-only block (GPT, LLaMA)",
  repeat: "× N",
  nodes: [
    { kind: "io", label: "tokens + positions", shape: "[n × d_model]" },
    { kind: "sublayer", residual: true, nodes: [{ kind: "op", label: "Norm", tone: "norm" }, { kind: "op", label: "Masked self-attention", detail: "causal; no cross-attention", tone: "attention" }] },
    { kind: "sublayer", residual: true, nodes: [{ kind: "op", label: "Norm", tone: "norm" }, { kind: "op", label: "FFN", tone: "ffn" }] },
    { kind: "op", label: "Final norm → LM head", detail: "logits [n × V]", tone: "logits" },
  ],
};
const bertColumn: DiagramColumn = {
  title: "Encoder-only (BERT)",
  repeat: "× N",
  nodes: [
    { kind: "io", label: "tokens (some masked) + positions", shape: "[n × d_model]" },
    { kind: "sublayer", residual: true, nodes: [{ kind: "op", label: "Self-attention", detail: "bidirectional", tone: "attention" }] },
    { kind: "op", label: "Add & Norm", tone: "norm" },
    { kind: "sublayer", residual: true, nodes: [{ kind: "op", label: "FFN", tone: "ffn" }] },
    { kind: "op", label: "Add & Norm", tone: "norm" },
    { kind: "op", label: "Task head", detail: "MLM logits, or a classifier", tone: "logits" },
  ],
};

export const FIG_ORIGINAL: LlmFigure = {
  kind: "diagram",
  caption: "The original Transformer (Vaswani et al., 2017): an encoder stack and a decoder stack joined by cross-attention",
  variants: [{ label: "Encoder–decoder", note: "The encoder reads the whole source at once; every decoder layer reads the encoder's output through cross-attention, while its own self-attention only looks back. Post-LN, as in the paper (Add & Norm after each sub-layer).", columns: [encoderColumn, decoderColumn] }],
};

export const FIG_FAMILIES: LlmFigure = {
  kind: "diagram",
  caption: "Three families built from the same blocks",
  variants: [
    { label: "Encoder-only", note: "BERT: bidirectional attention over the whole input; no generation loop. Good for understanding tasks (classification, tagging, retrieval embeddings).", columns: [bertColumn] },
    { label: "Decoder-only", note: "GPT, LLaMA: causal self-attention only, no encoder and therefore no cross-attention. Generates text one token at a time.", columns: [gptColumn] },
    { label: "Encoder-decoder", note: "Original Transformer, T5, BART: an encoder for the input, a decoder with cross-attention for the output. Natural for input → output tasks such as translation.", columns: [encoderColumn, decoderColumn] },
  ],
};

// ── Stacks ──────────────────────────────────────────────────────────────────────

export const FIG_ENCODER_STACK: LlmFigure = {
  kind: "stages",
  caption: "The encoder stack on a 7-token source (the last one padding), d_model = 8, synthetic weights",
  stages: [
    { label: "embeddings + positions", note: "Token rows of the embedding table plus sinusoidal positions.", tensors: [t("X", ENCODER.input, SRC_LABELS)] },
    { label: "block 1", note: "Bidirectional self-attention (padding blocked) and an FFN, Pre-LN.", tensors: [t("block 1", ENCODER.layers[0] ?? [], SRC_LABELS, D8, "attention")] },
    { label: "block 2", note: "The same structure with its own weights.", tensors: [t("block 2", ENCODER.layers[1] ?? [], SRC_LABELS, D8, "attention")] },
    { label: "final norm", note: "The encoder output (“memory”): one contextual vector per source token.", tensors: [t("memory", ENCODER.output, SRC_LABELS, D8, "output")] },
  ],
};

export const FIG_DECODER_LAYER: LlmFigure = {
  kind: "stages",
  caption: "One decoder layer of the encoder–decoder model: self-attention, cross-attention, FFN",
  stages: [
    { label: "target input", note: "“<bos> a cat sat” embedded: 4 target positions.", tensors: [t("Y", ENC_DEC.input, TGT_LABELS)] },
    { label: "after self-attention", note: "Causal: each target position mixes itself and earlier positions only.", tensors: [t("after self", ENC_DEC.layers[0]?.afterSelf ?? [], TGT_LABELS, D8, "attention")] },
    { label: "after cross-attention", note: "Each target position mixes in encoder memory: 4 queries over 7 source keys.", tensors: [t("after cross", ENC_DEC.layers[0]?.afterCross ?? [], TGT_LABELS, D8, "cache")] },
    { label: "after FFN", note: "Per position, as in every block.", tensors: [t("layer output", ENC_DEC.layers[0]?.output ?? [], TGT_LABELS, D8, "output")] },
  ],
};

// ── Masks ───────────────────────────────────────────────────────────────────────

export const FIG_MASKS: LlmFigure = {
  kind: "masks",
  caption: "Which keys each query may use (✓), per architecture",
  grids: [
    { label: "Encoder: bidirectional", rows: SRC_LABELS, columns: SRC_LABELS, allowed: encoderMask(EXAMPLE_SOURCE_REAL), tone: "attention", note: "Every token sees every real token, earlier or later; the padding column is blocked." },
    { label: "Decoder: causal", rows: TGT_LABELS, columns: TGT_LABELS, allowed: decoderMask(TGT_LABELS.map(() => true)), tone: "logits", note: "Token i sees j ≤ i: no peeking at the tokens it must predict." },
  ],
};

export const FIG_CROSS_MASK: LlmFigure = {
  kind: "masks",
  caption: "Cross-attention: 4 target queries × 7 source keys",
  grids: [{ label: "Cross-attention mask", rows: TGT_LABELS, columns: SRC_LABELS, allowed: crossMask(TGT_LABELS.length, EXAMPLE_SOURCE_REAL), tone: "cache", note: "Not square: target length 4, source length 7. Every target position may see every real source token (no causal mask: the source is fully known)." }],
};

export const FIG_MODERN_MASKS: LlmFigure = {
  kind: "masks",
  caption: "Two modern variations, built from the same mask functions",
  grids: [
    {
      label: "Prefix LM (e.g. T5 prefix-LM, UniLM)",
      rows: ["p₀", "p₁", "x₂", "x₃", "x₄"],
      columns: ["p₀", "p₁", "x₂", "x₃", "x₄"],
      allowed: createCausalMask(5).map((row) => row.map((ok, j) => ok || j < 2)),
      tone: "attention",
      note: "The prefix (p) is bidirectional; the continuation is causal.",
    },
    {
      label: "Sliding window (width 3, e.g. Mistral)",
      rows: ["x₀", "x₁", "x₂", "x₃", "x₄"],
      columns: ["x₀", "x₁", "x₂", "x₃", "x₄"],
      allowed: combineMasks(createCausalMask(5), createCausalMask(5).map((row, i) => row.map((_, j) => i - j < 3))),
      tone: "logits",
      note: "Causal AND within the last 3 positions: attention cost grows linearly with n.",
    },
  ],
};

// ── Attention weights ───────────────────────────────────────────────────────────

const ENC_W = ENCODER.blocks[0]?.attention.heads[0]?.weights ?? [];
const DEC_W = DECODER_ONLY.blocks[0]?.attention.heads[0]?.weights ?? [];
const CROSS_W = ENC_DEC.layers[0]?.cross.heads[0]?.weights ?? [];
export const FIG_ATTENTION_WEIGHTS: LlmFigure = {
  kind: "stages",
  caption: "Attention weights of head 1 in the first layer, per architecture (synthetic weights)",
  stages: [
    { label: "Encoder (bidirectional)", note: "Row = query. Weights spread over earlier and later tokens; the padding column is exactly 0.", tensors: [t("A (encoder)", ENC_W, SRC_LABELS, SRC_LABELS, "attention")] },
    { label: "Decoder-only (causal)", note: "The upper triangle is exactly 0: a token never sees later tokens.", tensors: [t("A (decoder)", DEC_W, TGT_LABELS, TGT_LABELS, "logits")] },
    { label: "Cross-attention", note: "4 × 7: each target position distributes its weight over the 6 real source tokens.", tensors: [t("A (cross)", CROSS_W, TGT_LABELS, SRC_LABELS, "cache")] },
  ],
};

const ALT = decoderOnlyForward(ids(["<bos>", "a", "cat", "ran"]), MODEL);
export const FIG_CAUSAL_ISOLATION: LlmFigure = {
  kind: "vectors",
  caption: "Causal isolation: changing the LAST token cannot change earlier outputs",
  features: D8,
  variants: [
    { label: "Position 2 (“cat”)", note: "“<bos> a cat sat” and “<bos> a cat ran” give identical vectors at position 2: it never saw position 3.", vectors: [{ name: "…cat sat: h[2]", values: DECODER_ONLY.output[2] ?? [], tone: "output" }, { name: "…cat ran: h[2]", values: ALT.output[2] ?? [], tone: "logits" }] },
    { label: "Position 3", note: "At position 3 the inputs differ, so the outputs do too.", vectors: [{ name: "…sat: h[3]", values: DECODER_ONLY.output[3] ?? [], tone: "output" }, { name: "…ran: h[3]", values: ALT.output[3] ?? [], tone: "logits" }] },
  ],
};

export const FIG_CROSS_FLOW: LlmFigure = {
  kind: "stages",
  caption: "Cross-attention in the first decoder layer: Q from the decoder, K and V from the encoder",
  stages: [
    { label: "Q = decoder · Wq", note: "4 rows: one per target position.", tensors: [t("Q", ENC_DEC.layers[0]?.cross.query ?? [], TGT_LABELS, D8, "attention")] },
    { label: "K = memory · Wk", note: "7 rows: one per source token (computed once per source, reused by every target position).", tensors: [t("K", ENC_DEC.layers[0]?.cross.key ?? [], SRC_LABELS, D8, "cache")] },
    { label: "weights [4 × 7]", note: "softmax over the source for each target query; padding gets 0.", tensors: [t("A (head 1)", CROSS_W, TGT_LABELS, SRC_LABELS, "cache")] },
    { label: "output [4 × 8]", note: "Back to the target's length and d_model.", tensors: [t("cross output", ENC_DEC.layers[0]?.cross.output ?? [], TGT_LABELS, D8, "output")] },
  ],
};

// ── Outputs and objectives ──────────────────────────────────────────────────────

const VOCAB = [...VOCABULARY];
const lastProbs = softmax(DECODER_ONLY.logits[3] ?? []);
export const FIG_NEXT_TOKEN: LlmFigure = {
  kind: "distribution",
  caption: "Decoder-only output: next-token probabilities after “<bos> a cat sat” (synthetic weights)",
  tokens: VOCAB,
  variants: [{ label: "softmax(logits)", probabilities: lastProbs, sorted: true, selected: lastProbs.indexOf(Math.max(...lastProbs)), note: "The last position's logits [12] through softmax. The weights are untrained, so the ranking carries no linguistic meaning; the mechanism is what matters. Module 08 turns this into text generation." }],
};

const encProbs = softmax(MODEL.embeddings.table.map((row) => row.reduce((s, v, j) => s + v * (ENCODER.output[2]?.[j] ?? 0), 0)));
export const FIG_MLM: LlmFigure = {
  kind: "distribution",
  caption: "Encoder-only output at position 2 through a tied MLM head (synthetic weights)",
  tokens: VOCAB,
  variants: [{ label: "position 2", probabilities: encProbs, sorted: true, note: "BERT predicts masked tokens from both sides. Here the same head is applied to position 2 of an untrained encoder: a valid distribution, without meaning." }],
};

export const FIG_TEACHER_FORCING: LlmFigure = {
  kind: "generation",
  caption: "Teacher forcing: the decoder input is the target shifted right; every position is trained at once",
  steps: [
    { tokens: ["<bos>"], newIndex: -1, note: "Input <bos> → must predict “a”." },
    { tokens: ["<bos>", "a"], newIndex: 1, note: "Input <bos> a → must predict “cat”. During training the TRUE previous token is fed in, not the model's own guess." },
    { tokens: ["<bos>", "a", "cat"], newIndex: 2, note: "Input … cat → must predict “sat”." },
    { tokens: ["<bos>", "a", "cat", "sat"], newIndex: 3, note: "Input … sat → must predict “<eos>”. With the causal mask all four predictions come from ONE forward pass, each seeing only its prefix." },
  ],
};

// ── Model sizes ─────────────────────────────────────────────────────────────────

const base = (vocab: number, enc: number, dec: number, tied: boolean): ArchitectureConfig => ({ dModel: 768, heads: 12, dFf: 3072, ffn: "standard", norm: "layer", vocabSize: vocab, encoderLayers: enc, decoderLayers: dec, tiedEmbeddings: tied });
export const SIZE_ROWS = [
  { label: "BERT-base-like (encoder-only, 12 layers)", count: architectureParameterCount("encoder-only", base(30522, 12, 0, true)) },
  { label: "GPT-2-small-like (decoder-only, 12 layers)", count: architectureParameterCount("decoder-only", base(50257, 0, 12, true)) },
  { label: "Encoder–decoder (6 + 6 layers, d = 768)", count: architectureParameterCount("encoder-decoder", base(32128, 6, 6, true)) },
];
export const FIG_SIZES: LlmFigure = {
  kind: "bars",
  caption: "Parameters by component with d_model = 768, 12 heads, d_ff = 3072 (simplified counts)",
  unit: "parameters",
  groups: SIZE_ROWS.map((r) => ({
    label: r.label,
    parts: [
      { label: "token embeddings", value: r.count.embeddings, tone: "input" },
      { label: "encoder", value: r.count.encoder, tone: "attention" },
      { label: "decoder (with cross-attention if any)", value: r.count.decoder, tone: "logits" },
    ],
  })),
  note: "Counted from the block formulas; learned positions, segment embeddings, relative-position biases and task heads are left out, so totals are close to but not equal to the published models. The encoder–decoder row is a generic 6 + 6 model with T5's vocabulary size; T5-base itself has 12 encoder and 12 decoder layers, no biases and RMS-style norms.",
};

export const FIG_ENC_DEC_FLOW: LlmFigure = {
  kind: "stages",
  caption: "A complete encoder–decoder forward pass: 7 source tokens in, 4 × 12 logits out",
  stages: [
    { label: "memory [7 × 8]", note: "The encoder output, computed once.", tensors: [t("memory", ENC_DEC.encoder.output, SRC_LABELS, D8, "attention")] },
    { label: "decoder output [4 × 8]", note: "After two decoder layers and the final norm.", tensors: [t("decoder", ENC_DEC.output, TGT_LABELS, D8, "output")] },
    { label: "logits [4 × 12]", note: "One score per vocabulary entry at every target position (tied head: h · Eᵀ).", tensors: [t("logits", ENC_DEC.logits, TGT_LABELS, [...VOCABULARY], "logits", 1)] },
  ],
};
