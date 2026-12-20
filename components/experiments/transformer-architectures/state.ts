/**
 * State and views of the Transformer Architectures Lab. Every view runs lib/architectures on the
 * synthetic model (content/transformer-architectures/model-data.ts); components only render.
 */
import { BOS, EXAMPLE_SOURCE, EXAMPLE_TARGET, MODEL, PAD, VOCABULARY, ids } from "../../../content/transformer-architectures/model-data";
import { combineMasks, createCausalMask } from "../../../lib/attention/masks";
import { softmax } from "../../../lib/attention/softmax";
import { multiHeadAttention } from "../../../lib/attention/multi-head";
import { crossAttention, crossMask, decoderMask, decoderOnlyForward, embedTokens, encoderDecoderForward, encoderForward, encoderMask } from "../../../lib/architectures/architectures";
import { clampIndex, compute, resizeVector, type Computed } from "../self-attention/matrix-edit";

export const MAX_ARCH_TOKENS = 8;
export const VOCAB = [...VOCABULARY];

/** A token sequence edited position by position (word ids), with padding flags. */
export interface Sequence {
  tokens: number[];
  real: boolean[];
}
const seq = (words: readonly string[]): Sequence => ({ tokens: ids(words), real: words.map((w) => w !== "<pad>") });

export type SequenceAction = { type: "set"; index: number; token: number } | { type: "length"; n: number } | { type: "toggleReal"; index: number };
export function sequenceReducer(s: Sequence, action: SequenceAction, min = 1): Sequence {
  switch (action.type) {
    case "set":
      if (!Number.isInteger(action.token) || action.token < 0 || action.token >= VOCAB.length || action.index < 0 || action.index >= s.tokens.length) return s;
      return { tokens: s.tokens.map((t, i) => (i === action.index ? action.token : t)), real: s.real.map((r, i) => (i === action.index ? action.token !== PAD : r)) };
    case "length":
      if (!Number.isInteger(action.n) || action.n < min || action.n > MAX_ARCH_TOKENS) return s;
      return { tokens: resizeVector(s.tokens, action.n, PAD), real: resizeVector(s.real, action.n, false) };
    case "toggleReal":
      if (action.index < 0 || action.index >= s.tokens.length) return s;
      return { ...s, real: s.real.map((r, i) => (i === action.index ? !r : r)) };
  }
}

export const labels = (tokens: readonly number[]) => tokens.map((t, i) => `${VOCAB[t] ?? "?"}${"₀₁₂₃₄₅₆₇"[i] ?? ""}`);

// ── 1. Families ─────────────────────────────────────────────────────────────────

export type Family = "encoder-only" | "decoder-only" | "encoder-decoder";
export interface FamilyState {
  family: Family;
}
export const INITIAL_FAMILY: FamilyState = { family: "decoder-only" };
export const familyReducer = (_: FamilyState, action: { type: "family"; family: Family }): FamilyState => ({ family: action.family });

export interface FlowRow {
  stage: string;
  shape: string;
  note: string;
}
/** The real tensor shapes of one forward pass of each family on the example sequences. */
export function familyView(state: FamilyState): Computed<FlowRow[]> {
  return compute(() => {
    const src = ids(EXAMPLE_SOURCE);
    const real = EXAMPLE_SOURCE.map((w) => w !== "<pad>");
    const tgt = ids(EXAMPLE_TARGET);
    const shape = (m: readonly (readonly unknown[])[]) => `[${m.length} × ${m[0]?.length ?? 0}]`;
    if (state.family === "encoder-only") {
      const r = encoderForward(src, real, MODEL);
      return [
        { stage: "token ids", shape: `[${src.length}]`, note: "the source, last position padding" },
        { stage: "embeddings + positions", shape: shape(r.input), note: "table rows + sinusoidal" },
        ...r.layers.map((l, i) => ({ stage: `block ${i + 1} (bidirectional)`, shape: shape(l), note: "every real token sees every real token" })),
        { stage: "final norm", shape: shape(r.output), note: "one contextual vector per token" },
      ];
    }
    if (state.family === "decoder-only") {
      const r = decoderOnlyForward(tgt, MODEL);
      return [
        { stage: "token ids", shape: `[${tgt.length}]`, note: "<bos> a cat sat" },
        { stage: "embeddings + positions", shape: shape(r.input), note: "" },
        ...r.layers.map((l, i) => ({ stage: `block ${i + 1} (causal)`, shape: shape(l), note: "no cross-attention" })),
        { stage: "final norm", shape: shape(r.output), note: "" },
        { stage: "logits (tied head)", shape: shape(r.logits), note: "a next-token distribution at every position" },
      ];
    }
    const r = encoderDecoderForward(src, real, tgt, MODEL);
    return [
      { stage: "source ids → encoder", shape: shape(r.encoder.output), note: "memory, computed once" },
      { stage: "target ids → embeddings", shape: shape(r.input), note: "shifted right, starts with <bos>" },
      ...r.layers.map((l, i) => ({ stage: `decoder layer ${i + 1}`, shape: shape(l.output), note: `cross-attention weights ${shape(l.cross.heads[0]?.weights ?? [])}` })),
      { stage: "logits", shape: shape(r.logits), note: "per target position" },
    ];
  });
}

// ── 2. Masks ────────────────────────────────────────────────────────────────────

export type MaskKind = "bidirectional" | "causal" | "prefix" | "window";
export interface MaskState {
  sequence: Sequence;
  kind: MaskKind;
  prefix: number;
  query: number;
}
export const INITIAL_MASK: MaskState = { sequence: seq(["the", "cat", "sat", "on", "the", "mat", "<pad>"]), kind: "causal", prefix: 2, query: 3 };
export type MaskAction = SequenceAction | { type: "kind"; kind: MaskKind } | { type: "query"; query: number } | { type: "prefix"; prefix: number } | { type: "reset" };
export function maskReducer(state: MaskState, action: MaskAction): MaskState {
  switch (action.type) {
    case "kind":
      return { ...state, kind: action.kind };
    case "query":
      return { ...state, query: clampIndex(action.query, state.sequence.tokens.length) };
    case "prefix":
      return { ...state, prefix: clampIndex(action.prefix, state.sequence.tokens.length) };
    case "reset":
      return INITIAL_MASK;
    default: {
      const sequence = sequenceReducer(state.sequence, action);
      return { ...state, sequence, query: clampIndex(state.query, sequence.tokens.length) };
    }
  }
}

export function maskOf(kind: MaskKind, real: readonly boolean[], prefix: number): boolean[][] {
  const n = real.length;
  const padding = encoderMask(real);
  switch (kind) {
    case "bidirectional":
      return padding;
    case "causal":
      return decoderMask(real);
    case "prefix":
      return combineMasks(createCausalMask(n).map((row) => row.map((ok, j) => ok || j <= prefix)), padding);
    case "window":
      return combineMasks(decoderMask(real), createCausalMask(n).map((row, i) => row.map((_, j) => i - j < 3)));
  }
}

/** The mask and the attention weights it produces in the first decoder-only block's attention (both heads), from a real forward pass. */
export const maskView = (state: MaskState) =>
  compute(() => {
    const allowed = maskOf(state.kind, state.sequence.real, state.prefix);
    const block = MODEL.decoderOnly[0];
    if (!block) throw new Error("The model has no blocks.");
    const x = embedTokens(state.sequence.tokens, MODEL.embeddings);
    const result = multiHeadAttention(x, block.attention.weights, block.attention.config, { mask: allowed });
    return { allowed, weights: result.heads.map((h) => h.weights), fullyMasked: result.fullyMaskedRows };
  });

// ── 3. Cross-attention ──────────────────────────────────────────────────────────

export interface CrossState {
  source: Sequence;
  target: Sequence;
  head: number;
  query: number;
}
export const INITIAL_CROSS: CrossState = { source: seq(["the", "cat", "sat", "on", "the", "mat", "<pad>"]), target: seq(["<bos>", "a", "cat", "sat"]), head: 0, query: 1 };
export type CrossAction = { type: "source"; action: SequenceAction } | { type: "target"; action: SequenceAction } | { type: "head"; head: number } | { type: "query"; query: number } | { type: "reset" };
export function crossReducer(state: CrossState, action: CrossAction): CrossState {
  switch (action.type) {
    case "source":
      return { ...state, source: sequenceReducer(state.source, action.action) };
    case "target": {
      const target = sequenceReducer(state.target, action.action);
      return { ...state, target: { ...target, real: target.real.map(() => true) }, query: clampIndex(state.query, target.tokens.length) };
    }
    case "head":
      return { ...state, head: clampIndex(action.head, 2) };
    case "query":
      return { ...state, query: clampIndex(action.query, state.target.tokens.length) };
    case "reset":
      return INITIAL_CROSS;
  }
}
export const crossView = (state: CrossState) =>
  compute(() => {
    const memory = encoderForward(state.source.tokens, state.source.real, MODEL).output;
    const decoderStates = embedTokens(state.target.tokens, MODEL.embeddings);
    const layer = MODEL.decoder[0];
    if (!layer) throw new Error("The model has no decoder layers.");
    const mask = crossMask(state.target.tokens.length, state.source.real);
    return { mask, result: crossAttention(decoderStates, memory, layer.crossAttention.weights, layer.crossAttention.config, mask), memory, decoderStates };
  });

// ── 4–6. Forward passes ─────────────────────────────────────────────────────────

export interface ForwardState {
  source: Sequence;
  target: Sequence;
  layer: number;
  position: number;
}
export const INITIAL_FORWARD: ForwardState = { source: seq(["the", "cat", "sat", "on", "the", "mat", "<pad>"]), target: seq(["<bos>", "a", "cat", "sat"]), layer: 0, position: 3 };
export type ForwardAction = { type: "source"; action: SequenceAction } | { type: "target"; action: SequenceAction } | { type: "layer"; layer: number } | { type: "position"; position: number } | { type: "reset" };
export function forwardReducer(state: ForwardState, action: ForwardAction): ForwardState {
  switch (action.type) {
    case "source":
      return { ...state, source: sequenceReducer(state.source, action.action) };
    case "target": {
      const target = sequenceReducer(state.target, action.action);
      return { ...state, target: { ...target, real: target.real.map(() => true) }, position: clampIndex(state.position, target.tokens.length) };
    }
    case "layer":
      return { ...state, layer: clampIndex(action.layer, 2) };
    case "position":
      return { ...state, position: clampIndex(action.position, Math.max(state.target.tokens.length, state.source.tokens.length)) };
    case "reset":
      return INITIAL_FORWARD;
  }
}

export const encoderView = (state: ForwardState) => compute(() => encoderForward(state.source.tokens, state.source.real, MODEL));
export const decoderView = (state: ForwardState) =>
  compute(() => {
    const run = decoderOnlyForward(state.target.tokens, MODEL);
    const position = clampIndex(state.position, state.target.tokens.length);
    return { run, position, probabilities: softmax(run.logits[position] ?? []) };
  });
export const encDecView = (state: ForwardState) =>
  compute(() => {
    const run = encoderDecoderForward(state.source.tokens, state.source.real, state.target.tokens, MODEL);
    const position = clampIndex(state.position, state.target.tokens.length);
    return { run, position, probabilities: softmax(run.logits[position] ?? []) };
  });

export const START_TOKEN = BOS;
