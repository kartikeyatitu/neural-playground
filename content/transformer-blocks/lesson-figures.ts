/**
 * Every figure of the Transformer Blocks lesson, computed by lib/transformer from the inputs in
 * ./example-data.ts when this module loads. Nothing here is typed by hand except labels.
 */
import { linearProjection } from "../../lib/attention/projection";
import { gelu, geluTanh, relu, sigmoid, silu } from "../../lib/transformer/activations";
import { transformerBlock, transformerStack, type TransformerBlockParams } from "../../lib/transformer/block";
import { blockCost, blockParameterCount } from "../../lib/transformer/cost";
import { addResidual, dropout, feedForward, layerNorm, rmsNorm, swiGlu } from "../../lib/transformer/layers";
import { seededRandom } from "../../lib/transformer/random";
import type { DiagramColumn, FigureTensor, LlmFigure, Tone } from "../llm/figure-types";
import type { TensorData } from "../lessons/types";
import { BLOCK_ATTENTION, BLOCK_CONFIG, BLOCK_FFN, BLOCK_SWIGLU, BLOCK_TOKENS, BLOCK_X } from "./example-data";

const TOKENS = [...BLOCK_TOKENS];
const D = ["d0", "d1", "d2", "d3"];
const H8 = Array.from({ length: 8 }, (_, i) => `h${i}`);
const t = (name: string, values: readonly (readonly number[])[], columns: readonly string[] = D, tone: Tone = "input", digits = 3, rows: readonly string[] = TOKENS): FigureTensor => ({
  tensor: { name, values, rowLabels: rows, columnLabels: columns, digits } satisfies TensorData,
  tone,
});
const r3 = (v: number) => Math.round(v * 1000) / 1000;

export const PARAMS: TransformerBlockParams = {
  attention: { weights: BLOCK_ATTENTION, config: BLOCK_CONFIG },
  norm1: { kind: "layer" },
  ffn: { kind: "standard", activation: "relu", weights: BLOCK_FFN },
  norm2: { kind: "layer" },
};
export const PRE = transformerBlock(BLOCK_X, PARAMS, "pre");
export const POST = transformerBlock(BLOCK_X, PARAMS, "post");
export const LN = layerNorm(BLOCK_X);
export const RMS = rmsNorm(BLOCK_X);
export const FFN = feedForward(BLOCK_X, BLOCK_FFN, "relu");
export const SWI = swiGlu(BLOCK_X, BLOCK_SWIGLU);

// ── Architecture diagrams ───────────────────────────────────────────────────────

const preColumn: DiagramColumn = {
  title: "Pre-LN block (GPT-2, LLaMA)",
  repeat: "× N",
  nodes: [
    { kind: "io", label: "x", shape: "[n × d_model]" },
    { kind: "sublayer", label: "attention sub-layer", residual: true, nodes: [{ kind: "op", label: "LayerNorm₁", tone: "norm" }, { kind: "op", label: "Multi-head attention", detail: "mixes tokens", tone: "attention" }] },
    { kind: "sublayer", label: "feed-forward sub-layer", residual: true, nodes: [{ kind: "op", label: "LayerNorm₂", tone: "norm" }, { kind: "op", label: "FFN", detail: "per token: d_model → d_ff → d_model", tone: "ffn" }] },
    { kind: "io", label: "y", shape: "[n × d_model]" },
  ],
};
const postColumn: DiagramColumn = {
  title: "Post-LN block (original Transformer)",
  repeat: "× N",
  nodes: [
    { kind: "io", label: "x", shape: "[n × d_model]" },
    { kind: "sublayer", label: "attention sub-layer", residual: true, nodes: [{ kind: "op", label: "Multi-head attention", detail: "mixes tokens", tone: "attention" }] },
    { kind: "op", label: "LayerNorm₁", detail: "after the addition", tone: "norm" },
    { kind: "sublayer", label: "feed-forward sub-layer", residual: true, nodes: [{ kind: "op", label: "FFN", detail: "per token", tone: "ffn" }] },
    { kind: "op", label: "LayerNorm₂", detail: "after the addition", tone: "norm" },
    { kind: "io", label: "y", shape: "[n × d_model]" },
  ],
};

export const FIG_BLOCK: LlmFigure = {
  kind: "diagram",
  caption: "One Transformer block: two sub-layers, each with a residual connection and a normalisation",
  variants: [
    { label: "Pre-LN", note: "Pre-LN normalises the INPUT of each sub-layer; the residual path (dashed) carries x through untouched and the sub-layer's output is added to it. Used by GPT-2 and most modern LLMs.", columns: [preColumn] },
    { label: "Post-LN", note: "Post-LN (Vaswani et al., 2017) normalises AFTER each residual addition, so every block output is normalised. Each dashed path carries the sub-layer's input to the ⊕ below it.", columns: [postColumn] },
    { label: "Side by side", note: "The same four ingredients in a different order. Shapes never change: [n × d_model] in and out, so blocks can be stacked.", columns: [preColumn, postColumn] },
  ],
  note: "Attention is the only part that mixes information between tokens; the normalisations and the FFN work on each token separately.",
};

const stage = (label: string, note: string, tensors: readonly FigureTensor[]) => ({ label, note, tensors });

export const FIG_BLOCK_FLOW: LlmFigure = {
  kind: "stages",
  caption: "The worked example through a Pre-LN block, stage by stage (2 tokens, d_model = 4)",
  stages: [
    stage("x", "The residual stream entering the block: one row per token.", [t("x", PRE.input, D, "input", 0)]),
    stage("LN₁(x)", `Each row normalised over its own 4 features: t₀ has μ = ${LN.means[0]}, σ² = ${LN.variances[0]}.`, [t("LN₁(x)", PRE.norm1?.output ?? [], D, "norm")]),
    stage("MHA(LN₁(x))", "Two heads of width 2 attend over both tokens; Wᴼ halves the result. The only step where t₀ and t₁ exchange information.", [t("MHA", PRE.attention.output, D, "attention")]),
    stage("h = x + MHA", "The first residual addition: the attention output is added to the unnormalised x.", [t("h", PRE.hidden, D, "residual")]),
    stage("LN₂(h)", "Normalise h, row by row, before the FFN.", [t("LN₂(h)", PRE.norm2?.output ?? [], D, "norm")]),
    stage("FFN(LN₂(h))", "Expand to d_ff = 8, ReLU, project back to 4. With these weights the FFN returns ½ of its input.", [t("hidden", PRE.ffn.hidden, H8, "ffn"), t("FFN out", PRE.ffn.output, D, "ffn")]),
    stage("y = h + FFN", "The second residual addition: the block output, the same shape as x.", [t("y", PRE.output, D, "output")]),
  ],
};

// ── Linear layers and FFN ───────────────────────────────────────────────────────

const LIN_W = [
  [1, 0, -1],
  [0, 1, 0],
  [0, 0, 1],
  [1, 1, 0],
];
const LIN_B = [0.5, 0, -1];
const LIN = linearProjection(BLOCK_X, LIN_W, LIN_B);
export const FIG_LINEAR: LlmFigure = {
  kind: "stages",
  caption: "A linear layer y = x·W + b on every token row: [2 × 4] · [4 × 3] + [3] → [2 × 3]",
  stages: [
    stage("x", "Two token rows of width 4.", [t("x", BLOCK_X, D, "input", 0)]),
    stage("W", "One column per output feature; output feature j is the dot product of x with column j.", [t("W", LIN_W, ["o0", "o1", "o2"], "ffn", 0, D)]),
    stage("x·W", `Row t₀: [1·1 + 4·1, 2 + 4, −1 + 3] = ${JSON.stringify(linearProjection([BLOCK_X[0] ?? []], LIN_W)[0])}.`, [{ ...t("x·W", linearProjection(BLOCK_X, LIN_W), ["o0", "o1", "o2"], "ffn", 0), highlightRow: 0 }]),
    stage("+ b", "The bias [0.5, 0, −1] is added to every row.", [t("x·W + b", LIN, ["o0", "o1", "o2"], "output", 1)]),
  ],
};

export const FIG_FFN: LlmFigure = {
  kind: "stages",
  caption: "The feed-forward network: expand to d_ff = 8, apply ReLU, project back to d_model = 4",
  stages: [
    stage("x [2 × 4]", "The FFN's input.", [t("x", BLOCK_X, D, "input", 0)]),
    stage("x·W₁ [2 × 8]", "W₁ copies +x into units h0–h3 and −x into h4–h7.", [t("x·W₁", FFN.hidden, H8, "ffn", 0)]),
    stage("ReLU [2 × 8]", "Negative entries become 0: each feature survives in exactly one of its two units.", [t("ReLU(x·W₁)", FFN.activated, H8, "ffn", 0)]),
    stage("·W₂ [2 × 4]", "W₂ adds ½·(+part) − ½·(−part) = ½·x: the network is exact on these weights, so every number can be checked.", [t("FFN(x)", FFN.output, D, "output", 1)]),
  ],
  note: "Every token goes through the same network independently: the FFN never looks at other tokens.",
};

export const FIG_FFN_VECTORS: LlmFigure = {
  kind: "vectors",
  caption: "Token t₁ inside the FFN: expansion, ReLU and projection",
  features: H8,
  variants: [
    { label: "x·W₁", note: `t₁ = [2, 0, −2, 0] expands to 8 hidden values: ${JSON.stringify(FFN.hidden[1])}.`, vectors: [{ name: "x·W₁ (t₁)", values: FFN.hidden[1] ?? [], tone: "ffn" }] },
    { label: "ReLU", note: "ReLU zeroes every negative value; 6 of the 8 hidden values are now 0, and W₂ projects what is left back to ½ · t₁.", vectors: [{ name: "ReLU(x·W₁) (t₁)", values: FFN.activated[1] ?? [], tone: "ffn" }] },
  ],
};

// ── Activations ─────────────────────────────────────────────────────────────────

const XS = Array.from({ length: 121 }, (_, i) => -4 + i * (8 / 120));
const PROBES = [-3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3];
const curve = (fs: readonly ((x: number) => number)[]) => ({ ys: fs.map((f) => XS.map(f)), probes: PROBES.map((x) => ({ x, values: fs.map((f) => r3(f(x)) === 0 ? 0 : f(x)) })) });

const reluCurve = curve([relu, (x: number) => x]);
export const FIG_RELU: LlmFigure = {
  kind: "curves",
  caption: "ReLU(x) = max(0, x): the identity for positive inputs, 0 for negative ones",
  xs: XS,
  curves: [
    { label: "ReLU(x)", tone: "ffn", ys: reluCurve.ys[0] ?? [] },
    { label: "x", tone: "muted", ys: reluCurve.ys[1] ?? [], dashed: true },
  ],
  probes: reluCurve.probes,
  note: "The kink at 0 is what makes the FFN nonlinear: without it, x·W₁·W₂ would be a single linear map.",
};

const geluCurve = curve([gelu, geluTanh, relu]);
export const FIG_GELU: LlmFigure = {
  kind: "curves",
  caption: "Exact GELU x·Φ(x), its tanh approximation, and ReLU",
  xs: XS,
  curves: [
    { label: "GELU exact", tone: "attention", ys: geluCurve.ys[0] ?? [] },
    { label: "GELU tanh approx.", tone: "logits", ys: geluCurve.ys[1] ?? [], dashed: true },
    { label: "ReLU", tone: "muted", ys: geluCurve.ys[2] ?? [], dashed: true },
  ],
  probes: geluCurve.probes,
  note: "GELU weights x by the probability Φ(x) that a standard normal value is below x: smooth, slightly negative around x ≈ −0.75. The tanh curve lies almost exactly on top of it.",
};

const DIFF_XS = Array.from({ length: 121 }, (_, i) => -6 + i * 0.1);
export const GELU_GAP = DIFF_XS.map((x) => (geluTanh(x) - gelu(x)) * 10000);
export const FIG_GELU_GAP: LlmFigure = {
  kind: "curves",
  caption: "GELU_tanh(x) − GELU(x), multiplied by 10,000",
  xs: DIFF_XS,
  curves: [{ label: "(tanh approx. − exact) × 10⁴", tone: "logits", ys: GELU_GAP }],
  probes: [-4, -3, -2, -1, 0, 1, 2, 3, 4].map((x) => ({ x, values: [(geluTanh(x) - gelu(x)) * 10000] })),
  note: "The approximation error is largest near |x| ≈ 2–3 and vanishes at 0 and for large |x|.",
};
export const GELU_GAP_MAX = Math.max(...DIFF_XS.map((x) => Math.abs(geluTanh(x) - gelu(x))));

const siluCurve = curve([silu, sigmoid, relu]);
export const FIG_SILU: LlmFigure = {
  kind: "curves",
  caption: "SiLU(x) = x·σ(x), the sigmoid σ(x), and ReLU",
  xs: XS,
  curves: [
    { label: "SiLU", tone: "ffn", ys: siluCurve.ys[0] ?? [] },
    { label: "σ(x)", tone: "norm", ys: siluCurve.ys[1] ?? [], dashed: true },
    { label: "ReLU", tone: "muted", ys: siluCurve.ys[2] ?? [], dashed: true },
  ],
  probes: siluCurve.probes,
  note: "SiLU multiplies x by a smooth “gate” σ(x) between 0 and 1. Its minimum is about −0.278 at x ≈ −1.278.",
};

export const FIG_SWIGLU: LlmFigure = {
  kind: "stages",
  caption: "SwiGLU: (SiLU(x·W_gate) ⊙ x·W_up)·W_down, on the worked example (d_ff = 4)",
  stages: [
    stage("x", "The input rows.", [t("x", BLOCK_X, D, "input", 0)]),
    stage("gate = x·W_gate", "The gate branch (W_gate = I here).", [t("gate", SWI.hidden, D, "ffn", 0)]),
    stage("SiLU(gate)", "SiLU turns each gate value into a soft switch: near 0 for negative values, near x for large ones.", [t("SiLU(gate)", SWI.activated, D, "ffn")]),
    stage("up = x·W_up", "The value branch, computed separately (W_up = I here).", [t("up", SWI.up ?? [], D, "attention", 0)]),
    stage("SiLU(gate) ⊙ up", "Element-wise product: the gate decides how much of each “up” feature passes.", [t("gated", SWI.gated ?? [], D, "ffn")]),
    stage("·W_down", "Project back to d_model (W_down = ½·I here).", [t("SwiGLU(x)", SWI.output, D, "output")]),
  ],
  note: "Convention (LLaMA): w1 = gate, w3 = up, w2 = down. Three matrices instead of two, so d_ff is usually reduced to about (8/3)·d_model to keep the parameter count.",
};

// ── Residuals and normalisation ─────────────────────────────────────────────────

const t1 = (m: readonly (readonly number[])[]) => [...(m[1] ?? [])];
const t0 = (m: readonly (readonly number[])[]) => [...(m[0] ?? [])];
export const FIG_RESIDUAL: LlmFigure = {
  kind: "vectors",
  caption: "A residual connection adds a sub-layer's output to its input: h = x + f(x)",
  features: D,
  variants: [
    { label: "Attention sub-layer (t₀)", note: "The sub-layer only has to produce a CHANGE; x passes through the addition untouched, so the original information is never lost.", vectors: [{ name: "x", values: t0(PRE.input), tone: "input" }, { name: "MHA(LN(x))", values: t0(PRE.attention.output), tone: "attention" }, { name: "h = x + MHA", values: t0(PRE.hidden), tone: "residual" }] },
    { label: "FFN sub-layer (t₀)", note: "The second addition: the FFN's update is added to h.", vectors: [{ name: "h", values: t0(PRE.hidden), tone: "residual" }, { name: "FFN(LN(h))", values: t0(PRE.ffn.output), tone: "ffn" }, { name: "y = h + FFN", values: t0(PRE.output), tone: "output" }] },
  ],
  note: "Because y = x + updates, the derivative of y with respect to x always contains the identity: gradients reach early layers directly (He et al., 2016).",
};

export const FIG_LAYERNORM: LlmFigure = {
  kind: "vectors",
  caption: "LayerNorm on token t₀ = [1, 2, 3, 4]: centre, scale, then γ and β",
  features: D,
  variants: [
    { label: "x", note: `μ = ${LN.means[0]}, σ² = ${LN.variances[0]}: statistics of this token's own 4 features.`, vectors: [{ name: "x (t₀)", values: t0(BLOCK_X), tone: "input", note: `μ = ${LN.means[0]}` }] },
    { label: "x − μ", note: "Subtract the mean: the features now sum to 0.", vectors: [{ name: "x − μ", values: t0(BLOCK_X).map((v) => v - (LN.means[0] ?? 0)), tone: "norm" }] },
    { label: "÷ √(σ² + ε)", note: `Divide by √(${LN.variances[0]} + 10⁻⁵) ≈ ${r3(LN.scales[0] ?? 0)}: mean 0, variance ≈ 1.`, vectors: [{ name: "LN(x)", values: t0(LN.output), tone: "norm" }] },
    { label: "· γ + β", note: "Learned γ = [1, 2, 1, 0.5] and β = [0, 0, 1, 0] re-scale and shift each feature, so the layer can undo the normalisation where that helps.", vectors: [{ name: "γ ⊙ LN(x) + β", values: t0(layerNorm(BLOCK_X, { gamma: [1, 2, 1, 0.5], beta: [0, 0, 1, 0] }).output), tone: "output" }] },
  ],
};

export const FIG_LN_TOKENS: LlmFigure = {
  kind: "stages",
  caption: "LayerNorm is per token: each row uses its own μ and σ², never another token's",
  stages: [
    { label: "t₀ row", note: `t₀ = [1, 2, 3, 4]: μ = ${LN.means[0]}, σ² = ${LN.variances[0]}.`, tensors: [{ ...t("x", BLOCK_X, D, "input", 0), highlightRow: 0 }, { ...t("LN(x)", LN.output, D, "norm"), highlightRow: 0 }] },
    { label: "t₁ row", note: `t₁ = [2, 0, −2, 0]: μ = ${LN.means[1]}, σ² = ${LN.variances[1]}.`, tensors: [{ ...t("x", BLOCK_X, D, "input", 0), highlightRow: 1 }, { ...t("LN(x)", LN.output, D, "norm"), highlightRow: 1 }] },
  ],
  note: "Batch normalisation would instead average a feature over many examples. LayerNorm needs no other tokens or batch, so it behaves identically at training and inference time.",
};

export const FIG_RMSNORM: LlmFigure = {
  kind: "vectors",
  caption: "RMSNorm versus LayerNorm on token t₀",
  features: D,
  variants: [
    { label: "RMSNorm", note: `mean(x²) = ${RMS.variances[0]}, RMS ≈ ${r3(RMS.scales[0] ?? 0)}. No centring: all four outputs stay positive.`, vectors: [{ name: "x", values: t0(BLOCK_X), tone: "input" }, { name: "RMSNorm(x)", values: t0(RMS.output), tone: "norm" }] },
    { label: "LayerNorm", note: "LayerNorm subtracts the mean first, so the outputs straddle 0.", vectors: [{ name: "x", values: t0(BLOCK_X), tone: "input" }, { name: "LayerNorm(x)", values: t0(LN.output), tone: "norm" }] },
    { label: "Token t₁ (mean 0)", note: "For a token whose mean is already 0, the two agree (up to ε).", vectors: [{ name: "RMSNorm(t₁)", values: t1(RMS.output), tone: "norm" }, { name: "LayerNorm(t₁)", values: t1(LN.output), tone: "norm" }] },
  ],
};

// ── Pre-LN versus Post-LN ───────────────────────────────────────────────────────

export const FIG_PRE_LN: LlmFigure = {
  kind: "stages",
  caption: "Pre-LN: h = x + MHA(LN₁(x)), y = h + FFN(LN₂(h))",
  stages: [
    stage("LN₁(x)", "Normalise first.", [t("LN₁(x)", PRE.norm1?.output ?? [], D, "norm")]),
    stage("h", "Add attention's update to the UNnormalised x.", [t("h", PRE.hidden, D, "residual")]),
    stage("y", "Add the FFN's update. y is not normalised: the residual stream keeps its scale.", [t("y (Pre-LN)", PRE.output, D, "output")]),
  ],
};

export const FIG_POST_LN: LlmFigure = {
  kind: "stages",
  caption: "Post-LN: h = LN₁(x + MHA(x)), y = LN₂(h + FFN(h))",
  stages: [
    stage("x + MHA(x)", "Attention reads x directly; its output is added to x.", [t("x + MHA(x)", POST.residual1, D, "residual")]),
    stage("h = LN₁(·)", "Normalise AFTER the addition.", [t("h", POST.hidden, D, "norm")]),
    stage("y = LN₂(h + FFN(h))", "Every block output is normalised: rows have mean 0 and variance ≈ 1.", [t("y (Post-LN)", POST.output, D, "output")]),
  ],
};

const STACK_DEPTH = 6;
const blocks = Array.from({ length: STACK_DEPTH }, () => PARAMS);
const rmsOf = (m: readonly (readonly number[])[]) => Math.sqrt(m.flat().reduce((s, v) => s + v * v, 0) / Math.max(1, m.flat().length));
export const PRE_STACK = transformerStack(BLOCK_X, blocks, "pre");
export const POST_STACK = transformerStack(BLOCK_X, blocks, "post");
export const STACK_SERIES = {
  depth: Array.from({ length: STACK_DEPTH + 1 }, (_, i) => i),
  pre: [rmsOf(BLOCK_X), ...PRE_STACK.blocks.map((b) => rmsOf(b.output))],
  post: [rmsOf(BLOCK_X), ...POST_STACK.blocks.map((b) => rmsOf(b.output))],
};

export const FIG_PRE_POST: LlmFigure = {
  kind: "vectors",
  caption: "The same weights, two arrangements: block outputs for token t₀",
  features: D,
  variants: [
    { label: "Pre-LN", note: "Pre-LN output keeps the scale of x plus the updates.", vectors: [{ name: "x", values: t0(BLOCK_X), tone: "input" }, { name: "y Pre-LN", values: t0(PRE.output), tone: "output" }] },
    { label: "Post-LN", note: "Post-LN output is normalised: mean 0, variance ≈ 1, whatever x was.", vectors: [{ name: "x", values: t0(BLOCK_X), tone: "input" }, { name: "y Post-LN", values: t0(POST.output), tone: "output" }] },
  ],
};

// ── Dropout, stacking, cost ─────────────────────────────────────────────────────

const random = seededRandom(17);
const KEEP = Array.from({ length: 2 }, () => Array.from({ length: 4 }, () => random() >= 0.5));
export const FIG_DROPOUT: LlmFigure = {
  kind: "vectors",
  caption: "Dropout (p = 0.5) on t₀'s FFN update: training versus inference",
  features: D,
  variants: [
    { label: "Training", note: "During training each value is zeroed with probability p and the survivors are divided by 1 − p, so the expected value is unchanged. The mask is different at every step (here a fixed seed).", vectors: [{ name: "FFN(x)", values: t0(FFN.output), tone: "ffn" }, { name: "dropout(FFN(x))", values: t0(dropout(FFN.output, 0.5, true, (i, j) => KEEP[i]?.[j] ?? true)), tone: "residual" }] },
    { label: "Inference", note: "At inference dropout is switched off: the identity. Every lesson, lab and course in this module computes the inference path.", vectors: [{ name: "FFN(x)", values: t0(FFN.output), tone: "ffn" }, { name: "dropout(FFN(x))", values: t0(dropout(FFN.output, 0.5, false, () => false)), tone: "output" }] },
  ],
};

export const FIG_STACK: LlmFigure = {
  kind: "diagram",
  caption: "A stack of N identical-shape blocks between the embeddings and the output head",
  variants: [
    {
      label: "Pre-LN stack",
      note: "Each block reads the previous block's output. A Pre-LN stack adds one final LayerNorm, because its residual stream is never normalised inside the blocks.",
      columns: [
        {
          title: "Model",
          nodes: [
            { kind: "io", label: "tokens", shape: "[n]" },
            { kind: "op", label: "Embeddings + positions", tone: "input" },
            { kind: "op", label: "Block 1", detail: "attention + FFN", tone: "attention" },
            { kind: "op", label: "Block 2 … Block N", detail: "the same structure, different weights", tone: "attention" },
            { kind: "op", label: "Final LayerNorm", tone: "norm" },
            { kind: "op", label: "Output head", detail: "Module 07–08", tone: "logits" },
          ],
        },
      ],
    },
  ],
};

export const FIG_STACK_SCALE: LlmFigure = {
  kind: "bars",
  caption: `Root mean square of the residual stream after each of ${STACK_DEPTH} identical blocks`,
  unit: "(RMS × 1000)",
  groups: STACK_SERIES.depth.map((d) => ({
    label: d === 0 ? "input x" : `after block ${d}`,
    parts: [
      { label: "Pre-LN", value: Math.round((STACK_SERIES.pre[d] ?? 0) * 1000), tone: "residual" },
      { label: "Post-LN", value: Math.round((STACK_SERIES.post[d] ?? 0) * 1000), tone: "norm" },
    ],
  })),
  note: "With these toy weights the Pre-LN stream grows block after block (each block adds an update), while Post-LN re-normalises to RMS ≈ 1. Real Pre-LN models rely on the final LayerNorm.",
};

const MODELS = [
  { label: "Transformer base", config: { dModel: 512, heads: 8, dFf: 2048, ffn: "standard", norm: "layer" } },
  { label: "GPT-2 small", config: { dModel: 768, heads: 12, dFf: 3072, ffn: "standard", norm: "layer" } },
  { label: "LLaMA-style 4096", config: { dModel: 4096, heads: 32, dFf: 11008, ffn: "swiglu", norm: "rms", bias: false } },
] as const;
export const MODEL_COUNTS = MODELS.map((m) => ({ label: m.label, count: blockParameterCount(m.config) }));
export const FIG_PARAMS: LlmFigure = {
  kind: "bars",
  caption: "Parameters in ONE block: attention, FFN and the two normalisations",
  unit: "parameters",
  groups: MODEL_COUNTS.map((m) => ({
    label: m.label,
    parts: [
      { label: "attention (Wq, Wk, Wv, Wᴼ)", value: m.count.attention, tone: "attention" },
      { label: "FFN", value: m.count.ffn, tone: "ffn" },
      { label: "norms", value: m.count.norms, tone: "norm" },
    ],
  })),
  note: "About two thirds of a block's parameters are in the FFN when d_ff = 4·d_model (or ≈ (8/3)·d_model with three SwiGLU matrices).",
};

const COST_N = [128, 1024, 8192];
export const FIG_COST: LlmFigure = {
  kind: "bars",
  caption: "Multiplications in one GPT-2-small-sized block for growing sequence length n",
  unit: "multiplications",
  groups: COST_N.map((n) => {
    const c = blockCost(n, { dModel: 768, heads: 12, dFf: 3072, ffn: "standard", norm: "layer" });
    return { label: `n = ${n.toLocaleString("en-US")}`, parts: [{ label: "attention (projections + n² terms + Wᴼ)", value: c.attentionMultiplications, tone: "attention" }, { label: "FFN", value: c.ffnMultiplications, tone: "ffn" }] };
  }),
  note: "The FFN grows linearly with n and dominates short sequences; attention's n² terms take over for long ones. Simplified counts of multiplications, not measured time.",
};

export const RESIDUAL_ADDED = addResidual(BLOCK_X, FFN.output);
