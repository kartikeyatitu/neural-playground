/**
 * Everything that runs in the Transformer Blocks Implement lessons: reference tests of the
 * lib/transformer functions (expected values worked out by hand in each `why`), a runner per lesson
 * for typed input, and the "find the correct implementation" exercises. No maths lives here.
 */
import { BLOCK_ATTENTION, BLOCK_CONFIG, BLOCK_FFN, BLOCK_SWIGLU, BLOCK_X } from "../../content/transformer-blocks/example-data";
import { AttentionError } from "../attention/errors";
import { multiHeadAttention } from "../attention/multi-head";
import { linearProjection } from "../attention/projection";
import type { CandidateExercise, CourseTest, RunnerOutput, RunnerSpec } from "../course/course-tests";
import { matrix, num, parseMatrix, parseRow, parseWhole, row } from "../attention-course/runtime";
import { activate, applyActivation, erf, gelu, geluTanh, silu } from "../transformer/activations";
import { transformerBlock, transformerStack, type TransformerBlockParams } from "../transformer/block";
import { blockCost, blockParameterCount, stackEstimate } from "../transformer/cost";
import { addResidual, dropout, feedForward, layerNorm, rmsNorm, swiGlu } from "../transformer/layers";
import {
  blockParamsV1,
  blockParamsV2,
  blockParamsV3,
  ffnV1,
  ffnV2,
  ffnV3,
  geluV1,
  geluV2,
  geluV3,
  layerNormV1,
  layerNormV2,
  layerNormV3,
  linearV1,
  linearV2,
  linearV3,
  postLnV1,
  postLnV2,
  postLnV3,
  preLnV1,
  preLnV2,
  preLnV3,
  residualV1,
  residualV2,
  residualV3,
  rmsNormV1,
  rmsNormV2,
  rmsNormV3,
  safeNormV1,
  safeNormV2,
  safeNormV3,
  stackV1,
  stackV2,
  stackV3,
  swiGluV1,
  swiGluV2,
  swiGluV3,
} from "./candidates";

export const TB_COURSE_LESSON_IDS = ["linear", "activations", "ffn", "swiglu", "residual", "layer-norm", "rms-norm", "pre-ln", "post-ln", "stacking", "cost", "edge-cases"] as const;
export type TbCourseLessonId = (typeof TB_COURSE_LESSON_IDS)[number];

type Rows = readonly (readonly number[])[];
const X: Rows = BLOCK_X;
const HALF_X = X.map((r) => r.map((v) => v / 2));
const PARAMS: TransformerBlockParams = { attention: { weights: BLOCK_ATTENTION, config: BLOCK_CONFIG }, norm1: { kind: "layer" }, ffn: { kind: "standard", activation: "relu", weights: BLOCK_FFN }, norm2: { kind: "layer" } };
/** LayerNorm of [1, 2, 3, 4] by hand: (x − 2.5) / √(1.25 + 1e-5). */
const LN_T0 = [1, 2, 3, 4].map((v) => (v - 2.5) / Math.sqrt(1.25 + 1e-5));
const ln = (m: Rows) => layerNorm(m).output;
const add = (a: Rows, b: Rows) => a.map((r, i) => r.map((v, j) => v + (b[i]?.[j] ?? 0)));

export const TB_COURSE_TESTS: Readonly<Record<TbCourseLessonId, readonly CourseTest[]>> = {
  linear: [
    { call: "linearProjection([[1, 2]], [[1, 0, 2], [0, 1, -1]])", expected: { kind: "value", value: [[1, 2, 0]] }, why: "1·[1,0,2] + 2·[0,1,−1] = [1, 2, 0].", run: () => linearProjection([[1, 2]], [[1, 0, 2], [0, 1, -1]]) },
    { call: "linearProjection([[1, 2]], [[1, 0, 2], [0, 1, -1]], [10, 0, -1])", expected: { kind: "value", value: [[11, 2, -1]] }, why: "The bias is added per output column.", run: () => linearProjection([[1, 2]], [[1, 0, 2], [0, 1, -1]], [10, 0, -1]) },
    { call: "linearProjection(X, I₄)", expected: { kind: "value", value: X }, why: "The identity matrix changes nothing.", run: () => linearProjection(X, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) },
    { call: "linearProjection(X, [[1],[1],[1],[1]])", expected: { kind: "value", value: [[10], [0]] }, why: "One output feature: the sum of each row (1+2+3+4 = 10; 2+0−2+0 = 0).", run: () => linearProjection(X, [[1], [1], [1], [1]]) },
    { call: "shape of X·W for W [4 × 7]", expected: { kind: "value", value: [2, 7] }, why: "[n × d_in] · [d_in × d_out] → [n × d_out].", run: () => { const y = linearProjection(X, Array.from({ length: 4 }, () => Array.from({ length: 7 }, () => 1))); return [y.length, y[0]?.length]; } },
    { call: "linearProjection([[1, 2]], [[1], [1], [1]])", expected: { kind: "throws", problem: "shape-mismatch" }, why: "W needs one row per input feature (2).", run: () => linearProjection([[1, 2]], [[1], [1], [1]]) },
    { call: "linearProjection([[1]], [[1, 1]], [1])", expected: { kind: "throws", problem: "shape-mismatch" }, why: "The bias needs one value per output column (2).", run: () => linearProjection([[1]], [[1, 1]], [1]) },
    { call: "linearProjection([[NaN]], [[1]])", expected: { kind: "throws", problem: "non-finite" }, why: "Inputs must be finite.", run: () => linearProjection([[Number.NaN]], [[1]]) },
  ],
  activations: [
    { call: "applyActivation([[-2, 0, 3]], \"relu\")", expected: { kind: "value", value: [[0, 0, 3]] }, why: "max(0, x).", run: () => applyActivation([[-2, 0, 3]], "relu") },
    { call: "erf(1)", expected: { kind: "value", value: 0.8427007929497149 }, why: "The tabulated value of erf(1).", run: () => erf(1) },
    { call: "gelu(1)", expected: { kind: "value", value: 0.8413447460685429 }, why: "1 · Φ(1) = 0.84134…", run: () => gelu(1) },
    { call: "gelu(-1)", expected: { kind: "value", value: -0.15865525393145707 }, why: "−1 · Φ(−1): slightly negative.", run: () => gelu(-1) },
    { call: "gelu(0) and silu(0)", expected: { kind: "value", value: [0, 0] }, why: "Both pass through the origin.", run: () => [gelu(0), silu(0)] },
    { call: "silu(2)", expected: { kind: "value", value: 2 / (1 + Math.exp(-2)) }, why: "x · σ(x) = 2 · 1/(1 + e⁻²).", run: () => silu(2) },
    { call: "|geluTanh(2) − gelu(2)| < 0.0005", expected: { kind: "value", value: true }, why: "The approximation is close but not exact.", run: () => Math.abs(geluTanh(2) - gelu(2)) < 0.0005 && geluTanh(2) !== gelu(2) },
    { call: "applyActivation([[Infinity]], \"silu\")", expected: { kind: "throws", problem: "non-finite" }, why: "Inputs must be finite.", run: () => applyActivation([[Infinity]], "silu") },
    { call: "activate(NaN, \"relu\")", expected: { kind: "throws", problem: "non-finite" }, why: "NaN would silently propagate.", run: () => activate(Number.NaN, "relu") },
  ],
  ffn: [
    { call: "feedForward(X, BLOCK_FFN, \"relu\").output", expected: { kind: "value", value: HALF_X }, why: "W₁ copies ±x, ReLU keeps the positive copy, W₂ adds ½·(+) − ½·(−): ½·x.", run: () => feedForward(X, BLOCK_FFN, "relu").output },
    { call: "feedForward(X, BLOCK_FFN, \"relu\").hidden[0]", expected: { kind: "value", value: [1, 2, 3, 4, -1, -2, -3, -4] }, why: "x·W₁ for t₀: +x then −x.", run: () => feedForward(X, BLOCK_FFN, "relu").hidden[0] },
    { call: "feedForward(X, BLOCK_FFN, \"relu\").activated[1]", expected: { kind: "value", value: [2, 0, 0, 0, 0, 0, 2, 0] }, why: "t₁ = [2, 0, −2, 0]: ReLU keeps +2 (h0) and −(−2) = 2 (h6).", run: () => feedForward(X, BLOCK_FFN, "relu").activated[1] },
    { call: "feedForward([[1, 1]], small, \"relu\") with biases", expected: { kind: "value", value: [[13, 2]] }, why: "hidden [1, −4, 2] → ReLU [1, 0, 2] → ·W₂ [3, 2] + [10, 0].", run: () => feedForward([[1, 1]], { w1: [[1, 0, 1], [0, 1, 1]], b1: [0, -5, 0], w2: [[1, 0], [0, 1], [1, 1]], b2: [10, 0] }, "relu").output },
    { call: "hidden width d_ff", expected: { kind: "value", value: 8 }, why: "W₁ is [4 × 8].", run: () => feedForward(X, BLOCK_FFN, "gelu").hidden[0]?.length },
    { call: "feedForward(X, { …W₁ [4 × 8], W₂ [7 × 4] })", expected: { kind: "throws", problem: "shape-mismatch" }, why: "W₂ needs d_ff = 8 rows.", run: () => feedForward(X, { ...BLOCK_FFN, w2: BLOCK_FFN.w2.slice(0, 7) }, "relu") },
    { call: "feedForward([[1, 2, 3]], BLOCK_FFN, \"relu\")", expected: { kind: "throws", problem: "shape-mismatch" }, why: "x has 3 features but W₁ expects 4.", run: () => feedForward([[1, 2, 3]], BLOCK_FFN, "relu") },
    { call: "feedForward(X, { …, b₁: [0] })", expected: { kind: "throws", problem: "shape-mismatch" }, why: "b₁ needs d_ff values.", run: () => feedForward(X, { ...BLOCK_FFN, b1: [0] }, "relu") },
  ],
  swiglu: [
    { call: "swiGlu(X, BLOCK_SWIGLU).output[1]", expected: { kind: "value", value: [silu(2), 0, silu(-2) * -1, 0] }, why: "Gate = up = x, W_down = ½I: ½·SiLU(x)·x = [½·SiLU(2)·2, 0, ½·SiLU(−2)·(−2), 0].", run: () => swiGlu(X, BLOCK_SWIGLU).output[1] },
    { call: "swiGlu(X, BLOCK_SWIGLU).gated[0]", expected: { kind: "value", value: [1, 2, 3, 4].map((v) => silu(v) * v) }, why: "SiLU(gate) ⊙ up, element by element.", run: () => swiGlu(X, BLOCK_SWIGLU).gated?.[0] },
    { call: "up is not activated", expected: { kind: "value", value: X }, why: "Only the gate branch goes through SiLU.", run: () => swiGlu(X, BLOCK_SWIGLU).up },
    { call: "a zero gate blocks everything", expected: { kind: "value", value: [[0, 0]] }, why: "SiLU(0) = 0, so the product is 0 whatever up is.", run: () => swiGlu([[1, 1]], { wGate: [[0, 0], [0, 0]], wUp: [[5, 5], [5, 5]], wDown: [[1, 0], [0, 1]] }).output },
    { call: "three weight matrices, no biases", expected: { kind: "value", value: [true, true] }, why: "gate, up and down; LLaMA uses no biases.", run: () => { const r = swiGlu(X, BLOCK_SWIGLU); return [r.up !== null, r.gated !== null]; } },
    { call: "swiGlu(X, { …, wUp: [[1]] })", expected: { kind: "throws", problem: "shape-mismatch" }, why: "W_up must be [d_model × d_ff] like W_gate.", run: () => swiGlu(X, { ...BLOCK_SWIGLU, wUp: [[1]] }) },
    { call: "swiGlu(X, { …, wDown: 3 rows })", expected: { kind: "throws", problem: "shape-mismatch" }, why: "W_down needs d_ff rows.", run: () => swiGlu(X, { ...BLOCK_SWIGLU, wDown: BLOCK_SWIGLU.wDown.slice(0, 3) }) },
    { call: "swiGlu([[NaN, 0, 0, 0]], BLOCK_SWIGLU)", expected: { kind: "throws", problem: "non-finite" }, why: "Inputs must be finite.", run: () => swiGlu([[Number.NaN, 0, 0, 0]], BLOCK_SWIGLU) },
  ],
  residual: [
    { call: "addResidual([[1, 2]], [[10, -2]])", expected: { kind: "value", value: [[11, 0]] }, why: "Element-wise addition.", run: () => addResidual([[1, 2]], [[10, -2]]) },
    { call: "addResidual(X, zeros)", expected: { kind: "value", value: X }, why: "A sub-layer that outputs 0 leaves the stream unchanged.", run: () => addResidual(X, X.map((r) => r.map(() => 0))) },
    { call: "addResidual(X, FFN(X))", expected: { kind: "value", value: X.map((r) => r.map((v) => v * 1.5)) }, why: "The lesson FFN returns ½·x, so x + ½x = 1.5x.", run: () => addResidual(X, feedForward(X, BLOCK_FFN, "relu").output) },
    { call: "first residual of a Pre-LN block", expected: { kind: "value", value: true }, why: "h = x + MHA(LN(x)).", run: () => { const b = transformerBlock(X, PARAMS, "pre"); return JSON.stringify(b.hidden) === JSON.stringify(addResidual(X, b.attention.output)); } },
    { call: "the input is not modified", expected: { kind: "value", value: true }, why: "Pure: a new matrix is returned.", run: () => { const x = [[1, 2]]; addResidual(x, [[1, 1]]); return x[0]?.[0] === 1; } },
    { call: "addResidual([[1, 2]], [[1]])", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Shapes must match exactly.", run: () => addResidual([[1, 2]], [[1]]) },
    { call: "addResidual([[1]], [[1], [2]])", expected: { kind: "throws", problem: "shape-mismatch" }, why: "…including the number of tokens.", run: () => addResidual([[1]], [[1], [2]]) },
    { call: "addResidual([], [])", expected: { kind: "throws", problem: "empty-matrix" }, why: "No tokens.", run: () => addResidual([], []) },
  ],
  "layer-norm": [
    { call: "layerNorm(X).means", expected: { kind: "value", value: [2.5, 0] }, why: "Per token: (1+2+3+4)/4 and (2+0−2+0)/4.", run: () => layerNorm(X).means },
    { call: "layerNorm(X).variances", expected: { kind: "value", value: [1.25, 2] }, why: "(2.25+0.25+0.25+2.25)/4 and (4+0+4+0)/4.", run: () => layerNorm(X).variances },
    { call: "layerNorm(X).output[0]", expected: { kind: "value", value: LN_T0 }, why: "(x − 2.5) / √(1.25 + 10⁻⁵).", run: () => layerNorm(X).output[0] },
    { call: "γ = [2, 2, 2, 2], β = [1, 1, 1, 1]", expected: { kind: "value", value: LN_T0.map((v) => 2 * v + 1) }, why: "Scale by γ and shift by β, per feature.", run: () => layerNorm(X, { gamma: [2, 2, 2, 2], beta: [1, 1, 1, 1] }).output[0] },
    { call: "a constant row normalises to zeros", expected: { kind: "value", value: [[0, 0, 0]] }, why: "x − μ = 0, and ε keeps the division finite.", run: () => layerNorm([[7, 7, 7]]).output },
    { call: "rows are independent", expected: { kind: "value", value: true }, why: "Statistics come from each token's own features.", run: () => JSON.stringify(layerNorm([[1, 2, 3, 4], [9, 9, 0, 1]]).output[0]) === JSON.stringify(layerNorm([[1, 2, 3, 4], [-5, 2, 8, 8]]).output[0]) },
    { call: "layerNorm(X, { epsilon: 0 })", expected: { kind: "throws", problem: "invalid-scale" }, why: "ε must be above 0.", run: () => layerNorm(X, { epsilon: 0 }) },
    { call: "layerNorm(X, { gamma: [1, 1] })", expected: { kind: "throws", problem: "shape-mismatch" }, why: "γ needs d_model values.", run: () => layerNorm(X, { gamma: [1, 1] }) },
  ],
  "rms-norm": [
    { call: "rmsNorm([[3, 4]]).variances", expected: { kind: "value", value: [12.5] }, why: "mean(x²) = (9 + 16)/2.", run: () => rmsNorm([[3, 4]]).variances },
    { call: "rmsNorm([[3, 4]]).output[0]", expected: { kind: "value", value: [3, 4].map((v) => v / Math.sqrt(12.5 + 1e-6)) }, why: "x / √(mean(x²) + 10⁻⁶).", run: () => rmsNorm([[3, 4]]).output[0] },
    { call: "means are 0 (no centring)", expected: { kind: "value", value: [0, 0] }, why: "RMSNorm does not subtract the mean.", run: () => rmsNorm(X).means },
    { call: "γ = [1, 2]", expected: { kind: "value", value: [3 / Math.sqrt(12.5 + 1e-6), 8 / Math.sqrt(12.5 + 1e-6)] }, why: "Scale by γ per feature; there is no β.", run: () => rmsNorm([[3, 4]], { gamma: [1, 2] }).output[0] },
    { call: "zero-mean token: RMSNorm ≈ LayerNorm", expected: { kind: "value", value: true }, why: "With μ = 0 the two agree up to ε.", run: () => { const a = rmsNorm([[2, 0, -2, 0]]).output[0] ?? []; const b = layerNorm([[2, 0, -2, 0]]).output[0] ?? []; return a.every((v, i) => Math.abs(v - (b[i] ?? 0)) < 1e-5); } },
    { call: "a shift changes RMSNorm's output", expected: { kind: "value", value: true }, why: "Unlike LayerNorm, the mean is not removed.", run: () => JSON.stringify(rmsNorm([[3, 4]]).output) !== JSON.stringify(rmsNorm([[103, 104]]).output) },
    { call: "rmsNorm([[1, 2]], { epsilon: -1 })", expected: { kind: "throws", problem: "invalid-scale" }, why: "ε must be above 0.", run: () => rmsNorm([[1, 2]], { epsilon: -1 }) },
    { call: "rmsNorm([[1, 2]], { gamma: [1] })", expected: { kind: "throws", problem: "shape-mismatch" }, why: "γ needs one value per feature.", run: () => rmsNorm([[1, 2]], { gamma: [1] }) },
  ],
  "pre-ln": [
    { call: "transformerBlock(X, params, \"pre\").hidden", expected: { kind: "value", value: add(X, multiHeadAttention(ln(X), BLOCK_ATTENTION, BLOCK_CONFIG).output) }, why: "h = x + MHA(LN₁(x)).", run: () => transformerBlock(X, PARAMS, "pre").hidden },
    { call: "y = h + FFN(LN₂(h)) = h + ½·LN(h)", expected: { kind: "value", value: true }, why: "The lesson FFN halves its input.", run: () => { const b = transformerBlock(X, PARAMS, "pre"); const e = add(b.hidden, ln(b.hidden).map((r) => r.map((v) => v / 2))); return b.output.every((r, i) => r.every((v, j) => Math.abs(v - (e[i]?.[j] ?? 0)) < 1e-12)); } },
    { call: "norm1 and norm2 are recorded, post-norms are null", expected: { kind: "value", value: [true, true, true] }, why: "Pre-LN normalises each sub-layer's input.", run: () => { const b = transformerBlock(X, PARAMS, "pre"); return [b.norm1 !== null, b.norm2 !== null, b.postNorm1 === null]; } },
    { call: "output shape", expected: { kind: "value", value: [2, 4] }, why: "[n × d_model] in and out.", run: () => { const b = transformerBlock(X, PARAMS, "pre"); return [b.output.length, b.output[0]?.length]; } },
    { call: "causal: t₀ attends only to itself", expected: { kind: "value", value: [1, 0] }, why: "The mask goes to attention unchanged.", run: () => transformerBlock(X, PARAMS, "pre", { causal: true }).attention.heads[0]?.weights[0] },
    { call: "with RMSNorm and SwiGLU", expected: { kind: "value", value: [2, 4] }, why: "Any norm and FFN fit the same arrangement.", run: () => { const b = transformerBlock(X, { ...PARAMS, norm1: { kind: "rms" }, norm2: { kind: "rms" }, ffn: { kind: "swiglu", weights: BLOCK_SWIGLU } }, "pre"); return [b.output.length, b.output[0]?.length]; } },
    { call: "transformerBlock([[1, 2, 3]], params, \"pre\")", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Tokens must have d_model = 4 values.", run: () => transformerBlock([[1, 2, 3]], PARAMS, "pre") },
    { call: "transformerBlock([], params, \"pre\")", expected: { kind: "throws", problem: "empty-matrix" }, why: "No tokens.", run: () => transformerBlock([], PARAMS, "pre") },
  ],
  "post-ln": [
    { call: "transformerBlock(X, params, \"post\").output", expected: { kind: "value", value: (() => { const h = ln(add(X, multiHeadAttention(X, BLOCK_ATTENTION, BLOCK_CONFIG).output)); return ln(add(h, h.map((r) => r.map((v) => v / 2)))); })() }, why: "h = LN₁(x + MHA(x)), y = LN₂(h + FFN(h)), with FFN(h) = ½h.", run: () => transformerBlock(X, PARAMS, "post").output },
    { call: "every output row has mean 0", expected: { kind: "value", value: true }, why: "Post-LN ends with LayerNorm (γ = 1, β = 0).", run: () => transformerBlock(X, PARAMS, "post").output.every((r) => Math.abs(r.reduce((a, b) => a + b, 0)) < 1e-10) },
    { call: "attention reads x, not LN(x)", expected: { kind: "value", value: true }, why: "Post-LN normalises after the addition.", run: () => JSON.stringify(transformerBlock(X, PARAMS, "post").attention.embeddings) === JSON.stringify(X) },
    { call: "norm1 is null, postNorm1 and postNorm2 are set", expected: { kind: "value", value: [true, true, true] }, why: "The record follows the arrangement.", run: () => { const b = transformerBlock(X, PARAMS, "post"); return [b.norm1 === null, b.postNorm1 !== null, b.postNorm2 !== null]; } },
    { call: "Pre-LN and Post-LN differ", expected: { kind: "value", value: true }, why: "Same weights, different order.", run: () => JSON.stringify(transformerBlock(X, PARAMS, "post").output) !== JSON.stringify(transformerBlock(X, PARAMS, "pre").output) },
    { call: "output shape", expected: { kind: "value", value: [2, 4] }, why: "[n × d_model].", run: () => { const b = transformerBlock(X, PARAMS, "post"); return [b.output.length, b.output[0]?.length]; } },
    { call: "transformerBlock(X, bad W_O, \"post\")", expected: { kind: "throws", problem: "shape-mismatch" }, why: "Weights are checked before computing.", run: () => transformerBlock(X, { ...PARAMS, attention: { weights: { ...BLOCK_ATTENTION, wo: [[1]] }, config: BLOCK_CONFIG } }, "post") },
    { call: "transformerBlock(X, { …, norm1 ε = 0 }, \"post\")", expected: { kind: "throws", problem: "invalid-scale" }, why: "ε must be above 0.", run: () => transformerBlock(X, { ...PARAMS, norm1: { kind: "layer", params: { epsilon: 0 } } }, "post") },
  ],
  stacking: [
    { call: "transformerStack(X, [p, p, p], \"pre\").blocks.length", expected: { kind: "value", value: 3 }, why: "One result per block.", run: () => transformerStack(X, [PARAMS, PARAMS, PARAMS], "pre").blocks.length },
    { call: "block 2 reads block 1's output", expected: { kind: "value", value: true }, why: "Blocks are applied one after another.", run: () => { const s = transformerStack(X, [PARAMS, PARAMS], "pre"); return JSON.stringify(s.blocks[1]?.input) === JSON.stringify(s.blocks[0]?.output); } },
    { call: "final norm = LN(last block output)", expected: { kind: "value", value: true }, why: "Pre-LN stacks end with one normalisation.", run: () => { const s = transformerStack(X, [PARAMS, PARAMS], "pre", {}, { kind: "layer" }); return JSON.stringify(s.output) === JSON.stringify(ln(s.blocks[1]?.output ?? [])); } },
    { call: "no final norm: output = last block output", expected: { kind: "value", value: true }, why: "Optional.", run: () => { const s = transformerStack(X, [PARAMS], "pre"); return JSON.stringify(s.output) === JSON.stringify(s.blocks[0]?.output); } },
    { call: "one block = transformerBlock", expected: { kind: "value", value: true }, why: "A stack of one is a single block.", run: () => JSON.stringify(transformerStack(X, [PARAMS], "post").output) === JSON.stringify(transformerBlock(X, PARAMS, "post").output) },
    { call: "shapes are preserved through 4 blocks", expected: { kind: "value", value: [2, 4] }, why: "[n × d_model] everywhere.", run: () => { const s = transformerStack(X, [PARAMS, PARAMS, PARAMS, PARAMS], "pre"); return [s.output.length, s.output[0]?.length]; } },
    { call: "transformerStack(X, [], \"pre\")", expected: { kind: "throws", problem: "invalid-dimension" }, why: "At least one block.", run: () => transformerStack(X, [], "pre") },
    { call: "transformerStack(X, 13 blocks, \"pre\")", expected: { kind: "throws", problem: "invalid-dimension" }, why: "This library allows at most 12.", run: () => transformerStack(X, Array.from({ length: 13 }, () => PARAMS), "pre") },
  ],
  cost: [
    { call: "blockParameterCount(GPT-2 small).total", expected: { kind: "value", value: 7_087_872 }, why: "2,362,368 attention + 4,722,432 FFN + 3,072 norms.", run: () => blockParameterCount({ dModel: 768, heads: 12, dFf: 3072, ffn: "standard", norm: "layer" }).total },
    { call: "FFN share of GPT-2 small's parameters", expected: { kind: "value", value: true }, why: "About two thirds.", run: () => { const c = blockParameterCount({ dModel: 768, heads: 12, dFf: 3072, ffn: "standard", norm: "layer" }); return c.ffn / c.total > 0.66 && c.ffn / c.total < 0.67; } },
    { call: "SwiGLU FFN, LLaMA-7B sizes", expected: { kind: "value", value: 3 * 4096 * 11008 }, why: "Three matrices, no biases.", run: () => blockParameterCount({ dModel: 4096, heads: 32, dFf: 11008, ffn: "swiglu", norm: "rms", bias: false }).ffn },
    { call: "RMSNorm parameters per block", expected: { kind: "value", value: 2 * 4096 }, why: "One γ per norm, two norms.", run: () => blockParameterCount({ dModel: 4096, heads: 32, dFf: 11008, ffn: "swiglu", norm: "rms", bias: false }).norms },
    { call: "blockCost(128, d 512, d_ff 2048).ffnMultiplications", expected: { kind: "value", value: 128 * 512 * 2048 * 2 }, why: "n · d_model · d_ff for each of two matrices.", run: () => blockCost(128, { dModel: 512, heads: 8, dFf: 2048, ffn: "standard", norm: "layer" }).ffnMultiplications },
    { call: "stackEstimate(12 blocks, GPT-2 small).parameters", expected: { kind: "value", value: 12 * 7_087_872 + 1536 }, why: "12 blocks plus the final LayerNorm.", run: () => stackEstimate(12, 1024, { dModel: 768, heads: 12, dFf: 3072, ffn: "standard", norm: "layer" }).parameters },
    { call: "blockCost(8, { heads: 3, d 8 })", expected: { kind: "throws", problem: "invalid-heads" }, why: "8 does not divide into 3 heads.", run: () => blockCost(8, { dModel: 8, heads: 3, dFf: 32, ffn: "standard", norm: "layer" }) },
    { call: "blockParameterCount({ dFf: 0 })", expected: { kind: "throws", problem: "invalid-dimension" }, why: "d_ff ≥ 1.", run: () => blockParameterCount({ dModel: 8, heads: 2, dFf: 0, ffn: "standard", norm: "layer" }) },
  ],
  "edge-cases": [
    { call: "layerNorm of [1e6, 1e6 + 1]", expected: { kind: "value", value: [[-1 / Math.sqrt(1 + 4e-5), 1 / Math.sqrt(1 + 4e-5)]] }, why: "Large values with a small spread: μ removes the offset first, so nothing is lost.", run: () => layerNorm([[1e6, 1e6 + 1]]).output },
    { call: "LayerNorm without ε would divide by 0 for a constant row", expected: { kind: "value", value: [[0, 0]] }, why: "With ε the result is 0, not NaN.", run: () => layerNorm([[3, 3]]).output },
    { call: "sigmoid-based SiLU at ±1000", expected: { kind: "value", value: [1000, 0] }, why: "The stable sigmoid never overflows.", run: () => [silu(1000), silu(-1000) === 0 ? 0 : silu(-1000)] },
    { call: "erf(10) and gelu(-10)", expected: { kind: "value", value: [1, 0] }, why: "Tails are exact to double precision (gelu(−10) ≈ −8e−23, displayed as 0).", run: () => [erf(10), Math.abs(gelu(-10)) < 1e-20 ? 0 : gelu(-10)] },
    { call: "dropout at inference is the identity", expected: { kind: "value", value: X }, why: "training = false.", run: () => dropout(X, 0.5, false, () => false) },
    { call: "inputs are never modified by a block", expected: { kind: "value", value: true }, why: "Pure functions.", run: () => { const x = X.map((r) => [...r]); transformerBlock(x, PARAMS, "pre"); return JSON.stringify(x) === JSON.stringify(X); } },
    { call: "layerNorm([[Infinity, 0]])", expected: { kind: "throws", problem: "non-finite" }, why: "Inputs must be finite.", run: () => layerNorm([[Infinity, 0]]) },
    { call: "dropout(X, 1, true, …)", expected: { kind: "throws", problem: "invalid-scale" }, why: "p = 1 would divide by 0.", run: () => dropout(X, 1, true, () => true) },
  ],
};

// ── Runners ──────────────────────────────────────────────────────────────────

function attempt(calculate: () => { label: string; value: string }[]): RunnerOutput {
  try {
    return { ok: true, rows: calculate() };
  } catch (error) {
    if (!(error instanceof AttentionError)) throw error;
    return { ok: true, rows: [{ label: "refused", value: `✗ ${error.problem}: ${error.message}` }] };
  }
}
const X_TEXT = "1 2 3 4; 2 0 -2 0";
const arrangementOf = (text: string) => (/^pre/i.test(text.trim()) ? "pre" : /^post/i.test(text.trim()) ? "post" : null);

export const TB_RUNNERS: Readonly<Record<TbCourseLessonId, RunnerSpec>> = {
  linear: {
    intro: "Type x, W and an optional bias b (blank for none). The runner computes x·W + b.",
    inputs: [
      { label: "x", defaultValue: X_TEXT },
      { label: "W", defaultValue: "1 0 -1; 0 1 0; 0 0 1; 1 1 0" },
      { label: "b (optional)", defaultValue: "0.5 0 -1" },
    ],
    samples: [
      { label: "Lesson", values: [X_TEXT, "1 0 -1; 0 1 0; 0 0 1; 1 1 0", "0.5 0 -1"] },
      { label: "Row sums", values: [X_TEXT, "1; 1; 1; 1", ""] },
      { label: "Wrong rows", values: [X_TEXT, "1 0; 0 1", ""] },
    ],
    run: ([xt = "", wt = "", bt = ""]) => {
      const x = parseMatrix(xt, "x");
      if (!x.ok) return x;
      const w = parseMatrix(wt, "W");
      if (!w.ok) return w;
      const b = bt.trim() === "" ? null : parseRow(bt, "b");
      if (b && !b.ok) return b;
      return attempt(() => [{ label: "x·W", value: matrix(linearProjection(x.value, w.value)) }, { label: "x·W + b", value: matrix(linearProjection(x.value, w.value, b?.value)) }]);
    },
  },
  activations: {
    intro: "Type numbers; the runner applies ReLU, exact GELU, GELU's tanh approximation and SiLU.",
    inputs: [{ label: "Inputs", defaultValue: "-3 -1 -0.5 0 0.5 1 3" }],
    samples: [
      { label: "Spread", values: ["-3 -1 -0.5 0 0.5 1 3"] },
      { label: "Large", values: ["-50 -10 10 50"] },
      { label: "NaN", values: ["nan 1"] },
    ],
    run: ([text = ""]) => {
      const v = parseRow(text, "The inputs");
      if (!v.ok) return v;
      return attempt(() => [
        { label: "ReLU", value: row(applyActivation([v.value], "relu")[0] ?? []) },
        { label: "GELU exact", value: row(applyActivation([v.value], "gelu")[0] ?? []) },
        { label: "GELU tanh", value: row(applyActivation([v.value], "gelu-tanh")[0] ?? []) },
        { label: "SiLU", value: row(applyActivation([v.value], "silu")[0] ?? []) },
      ]);
    },
  },
  ffn: {
    intro: "Type token rows (4 features) and an activation (relu, gelu, gelu-tanh, silu). The lesson's FFN expands to 8 and projects back.",
    inputs: [
      { label: "x (4 features)", defaultValue: X_TEXT },
      { label: "Activation", defaultValue: "relu" },
    ],
    samples: [
      { label: "ReLU", values: [X_TEXT, "relu"] },
      { label: "GELU", values: [X_TEXT, "gelu"] },
      { label: "Wrong width", values: ["1 2 3", "relu"] },
    ],
    run: ([xt = "", at = ""]) => {
      const x = parseMatrix(xt, "x");
      if (!x.ok) return x;
      const a = at.trim().toLowerCase();
      if (a !== "relu" && a !== "gelu" && a !== "gelu-tanh" && a !== "silu") return { ok: false, message: "Activation must be relu, gelu, gelu-tanh or silu." };
      return attempt(() => {
        const r = feedForward(x.value, BLOCK_FFN, a);
        return [{ label: "x·W₁", value: matrix(r.hidden) }, { label: "activated", value: matrix(r.activated) }, { label: "FFN(x)", value: matrix(r.output) }];
      });
    },
  },
  swiglu: {
    intro: "Type token rows (4 features). The lesson's SwiGLU (gate = up = I, down = ½·I) shows every intermediate.",
    inputs: [{ label: "x (4 features)", defaultValue: X_TEXT }],
    samples: [
      { label: "Lesson", values: [X_TEXT] },
      { label: "Negatives", values: ["-3 -2 -1 0"] },
      { label: "Wrong width", values: ["1 2"] },
    ],
    run: ([xt = ""]) => {
      const x = parseMatrix(xt, "x");
      if (!x.ok) return x;
      return attempt(() => {
        const r = swiGlu(x.value, BLOCK_SWIGLU);
        return [{ label: "SiLU(gate)", value: matrix(r.activated) }, { label: "up", value: matrix(r.up ?? []) }, { label: "gated", value: matrix(r.gated ?? []) }, { label: "output", value: matrix(r.output) }];
      });
    },
  },
  residual: {
    intro: "Type x and a sub-layer output f(x) of the same shape; the runner adds them.",
    inputs: [
      { label: "x", defaultValue: "1 2 3 4" },
      { label: "f(x)", defaultValue: "0.5 -2 1 0" },
    ],
    samples: [
      { label: "Lesson", values: ["1 2 3 4", "0.5 -2 1 0"] },
      { label: "Zero update", values: ["1 2 3 4", "0 0 0 0"] },
      { label: "Mismatched", values: ["1 2", "1"] },
    ],
    run: ([xt = "", ft = ""]) => {
      const x = parseMatrix(xt, "x");
      if (!x.ok) return x;
      const f = parseMatrix(ft, "f(x)");
      if (!f.ok) return f;
      return attempt(() => [{ label: "x + f(x)", value: matrix(addResidual(x.value, f.value)) }]);
    },
  },
  "layer-norm": {
    intro: "Type token rows and optionally γ and β (blank = 1 and 0). Every row is normalised over its own features.",
    inputs: [
      { label: "x", defaultValue: X_TEXT },
      { label: "γ (optional)", defaultValue: "" },
      { label: "β (optional)", defaultValue: "" },
    ],
    samples: [
      { label: "Lesson", values: [X_TEXT, "", ""] },
      { label: "Affine", values: ["1 2 3 4", "1 2 1 0.5", "0 0 1 0"] },
      { label: "Constant", values: ["5 5 5", "", ""] },
    ],
    run: ([xt = "", gt = "", bt = ""]) => {
      const x = parseMatrix(xt, "x");
      if (!x.ok) return x;
      const g = gt.trim() === "" ? null : parseRow(gt, "γ");
      if (g && !g.ok) return g;
      const b = bt.trim() === "" ? null : parseRow(bt, "β");
      if (b && !b.ok) return b;
      return attempt(() => {
        const r = layerNorm(x.value, { ...(g ? { gamma: g.value } : {}), ...(b ? { beta: b.value } : {}) });
        return [{ label: "μ per token", value: row(r.means) }, { label: "σ² per token", value: row(r.variances) }, { label: "LayerNorm(x)", value: matrix(r.output) }];
      });
    },
  },
  "rms-norm": {
    intro: "Type token rows; the runner shows mean(x²), the RMS and RMSNorm(x), next to LayerNorm(x).",
    inputs: [{ label: "x", defaultValue: "3 4; 2 0" }],
    samples: [
      { label: "Lesson", values: ["3 4; 2 0"] },
      { label: "Shifted", values: ["103 104"] },
      { label: "Zero mean", values: ["2 0 -2 0"] },
    ],
    run: ([xt = ""]) => {
      const x = parseMatrix(xt, "x");
      if (!x.ok) return x;
      return attempt(() => {
        const r = rmsNorm(x.value);
        return [{ label: "mean(x²)", value: row(r.variances) }, { label: "RMS", value: row(r.scales) }, { label: "RMSNorm(x)", value: matrix(r.output) }, { label: "LayerNorm(x)", value: matrix(layerNorm(x.value).output) }];
      });
    },
  },
  "pre-ln": {
    intro: "Type token rows (4 features). The runner runs one Pre-LN block with the lesson's weights and prints every stage.",
    inputs: [{ label: "x (4 features)", defaultValue: X_TEXT }],
    samples: [
      { label: "Lesson", values: [X_TEXT] },
      { label: "Three tokens", values: ["1 2 3 4; 2 0 -2 0; 0 1 0 1"] },
      { label: "Wrong width", values: ["1 2 3"] },
    ],
    run: ([xt = ""]) => {
      const x = parseMatrix(xt, "x");
      if (!x.ok) return x;
      return attempt(() => {
        const b = transformerBlock(x.value, PARAMS, "pre");
        return [{ label: "LN₁(x)", value: matrix(b.norm1?.output ?? []) }, { label: "h = x + MHA", value: matrix(b.hidden) }, { label: "y = h + FFN", value: matrix(b.output) }];
      });
    },
  },
  "post-ln": {
    intro: "Type token rows (4 features). One Post-LN block with the lesson's weights; compare with Pre-LN.",
    inputs: [{ label: "x (4 features)", defaultValue: X_TEXT }],
    samples: [
      { label: "Lesson", values: [X_TEXT] },
      { label: "Large values", values: ["10 20 30 40; 0 0 0 1"] },
      { label: "Wrong width", values: ["1 2 3"] },
    ],
    run: ([xt = ""]) => {
      const x = parseMatrix(xt, "x");
      if (!x.ok) return x;
      return attempt(() => {
        const b = transformerBlock(x.value, PARAMS, "post");
        return [{ label: "x + MHA(x)", value: matrix(b.residual1) }, { label: "h = LN₁(·)", value: matrix(b.hidden) }, { label: "y Post-LN", value: matrix(b.output) }, { label: "y Pre-LN", value: matrix(transformerBlock(x.value, PARAMS, "pre").output) }];
      });
    },
  },
  stacking: {
    intro: "Type token rows, a number of blocks (1–12) and pre or post. The runner stacks the lesson block (a final LayerNorm after Pre-LN).",
    inputs: [
      { label: "x (4 features)", defaultValue: X_TEXT },
      { label: "Blocks", defaultValue: "3" },
      { label: "Arrangement", defaultValue: "pre" },
    ],
    samples: [
      { label: "3 Pre-LN", values: [X_TEXT, "3", "pre"] },
      { label: "6 Post-LN", values: [X_TEXT, "6", "post"] },
      { label: "13 blocks", values: [X_TEXT, "13", "pre"] },
    ],
    run: ([xt = "", nt = "", at = ""]) => {
      const x = parseMatrix(xt, "x");
      if (!x.ok) return x;
      const n = parseWhole(nt, 0, 100);
      if (n === null) return { ok: false, message: "Blocks must be a whole number." };
      const arrangement = arrangementOf(at);
      if (!arrangement) return { ok: false, message: "Arrangement must be pre or post." };
      return attempt(() => {
        const s = transformerStack(x.value, Array.from({ length: n }, () => PARAMS), arrangement, {}, arrangement === "pre" ? { kind: "layer" } : undefined);
        return [...s.blocks.map((b, i) => ({ label: `after block ${i + 1}`, value: matrix(b.output) })), { label: "output", value: matrix(s.output) }];
      });
    },
  },
  cost: {
    intro: "Type d_model, heads, d_ff, the FFN (standard or swiglu), the norm (layer or rms), n and the number of blocks.",
    inputs: [
      { label: "d_model", defaultValue: "768" },
      { label: "heads", defaultValue: "12" },
      { label: "d_ff", defaultValue: "3072" },
      { label: "ffn / norm", defaultValue: "standard layer" },
      { label: "n, blocks", defaultValue: "1024 12" },
    ],
    samples: [
      { label: "GPT-2 small", values: ["768", "12", "3072", "standard layer", "1024 12"] },
      { label: "LLaMA-7B-like", values: ["4096", "32", "11008", "swiglu rms", "2048 32"] },
      { label: "Bad heads", values: ["10", "3", "40", "standard layer", "8 1"] },
    ],
    run: ([dt = "", ht = "", ft = "", kt = "", nt = ""]) => {
      const d = parseWhole(dt, 1, 100000);
      const h = parseWhole(ht, 1, 10000);
      const f = parseWhole(ft, 1, 1000000);
      const [ffn, norm] = kt.trim().toLowerCase().split(/\s+/);
      const [n, layers] = nt.trim().split(/\s+/).map((v) => parseWhole(v, 1, 10000000));
      if (d === null || h === null || f === null || n === null || n === undefined || layers === null || layers === undefined) return { ok: false, message: "Sizes must be whole numbers of at least 1." };
      if ((ffn !== "standard" && ffn !== "swiglu") || (norm !== "layer" && norm !== "rms")) return { ok: false, message: "Type the FFN (standard or swiglu) and the norm (layer or rms)." };
      return attempt(() => {
        const config = { dModel: d, heads: h, dFf: f, ffn, norm, bias: ffn === "standard" } as const;
        const p = blockParameterCount(config);
        const c = blockCost(n, config);
        const s = stackEstimate(layers, n, config);
        const fmt = (v: number) => v.toLocaleString("en-US");
        return [
          { label: "per block", value: `${fmt(p.total)} (attention ${fmt(p.attention)}, FFN ${fmt(p.ffn)}, norms ${fmt(p.norms)})` },
          { label: "multiplications / block", value: `${fmt(c.totalMultiplications)} (${Math.round(c.ffnShare * 100)}% FFN)` },
          { label: "stack", value: `${fmt(s.parameters)} parameters, ${fmt(s.multiplications)} multiplications` },
        ];
      });
    },
  },
  "edge-cases": {
    intro: "Type one token row and ε; the runner shows LayerNorm's statistics, so you can try constant rows, huge offsets and tiny spreads.",
    inputs: [
      { label: "x", defaultValue: "1000000 1000001" },
      { label: "ε", defaultValue: "0.00001" },
    ],
    samples: [
      { label: "Large offset", values: ["1000000 1000001", "0.00001"] },
      { label: "Constant", values: ["3 3 3", "0.00001"] },
      { label: "ε = 0", values: ["1 2", "0"] },
      { label: "Infinity", values: ["inf 0", "0.00001"] },
    ],
    run: ([xt = "", et = ""]) => {
      const x = parseRow(xt, "x");
      if (!x.ok) return x;
      const eps = Number(et.trim());
      if (et.trim() === "" || !Number.isFinite(eps)) return { ok: false, message: "ε must be a number, e.g. 0.00001." };
      return attempt(() => {
        const r = layerNorm([x.value], { epsilon: eps });
        return [{ label: "μ, σ²", value: `${num(r.means[0] ?? 0)}, ${num(r.variances[0] ?? 0)}` }, { label: "LayerNorm(x)", value: row(r.output[0] ?? []) }];
      });
    },
  },
};

// ── Exercises ────────────────────────────────────────────────────────────────

const m = (a: readonly unknown[], i: number) => a[i] as Rows;
const v = (a: readonly unknown[], i: number) => a[i] as number[];
const n = (a: readonly unknown[], i: number) => a[i] as number;
const PRE_EXPECTED = transformerBlock(X, PARAMS, "pre").output;
const POST_EXPECTED = transformerBlock(X, PARAMS, "post").output;
const STACK_EXPECTED = (layers: number) => transformerStack(X, Array.from({ length: layers }, () => PARAMS), "pre", {}, { kind: "layer" }).output;

export const TB_EXERCISES: Readonly<Record<TbCourseLessonId, CandidateExercise>> = {
  linear: {
    prompt: "Three versions of linear(x, W, b) = x·W + b. Only one adds b[j] to output column j of every row.",
    cases: [
      { call: "linear([[1, 2]], [[1, 0], [0, 1]], [10, 20])", args: [[[1, 2]], [[1, 0], [0, 1]], [10, 20]], expected: { kind: "value", value: [[11, 22]] }, why: "[1, 2] + [10, 20]." },
      { call: "linear([[1, 2], [3, 4]], I₂, [10, 20])", args: [[[1, 2], [3, 4]], [[1, 0], [0, 1]], [10, 20]], expected: { kind: "value", value: [[11, 22], [13, 24]] }, why: "The same bias for every row." },
      { call: "linear([[1, 1]], [[1, 2, 3], [0, 0, 1]], [0, 0, 0])", args: [[[1, 1]], [[1, 2, 3], [0, 0, 1]], [0, 0, 0]], expected: { kind: "value", value: [[1, 2, 4]] }, why: "Column j of W: [1,0]·… = 1, 2, 3+1." },
    ],
    candidates: [
      { id: "v1", snippet: "linear-v1", run: (a) => linearV1(m(a, 0), m(a, 1), v(a, 2)), bug: "Indexes the bias by ROW (token) instead of column: token i gets b[i] on every feature." },
      { id: "v2", snippet: "linear-v2", run: (a) => linearV2(m(a, 0), m(a, 1), v(a, 2)), bug: null },
      { id: "v3", snippet: "linear-v3", run: (a) => linearV3(m(a, 0), m(a, 1), v(a, 2)), bug: "Takes the dot product with the ROWS of W, i.e. computes x·Wᵀ: wrong numbers, and wrong shape unless W is square." },
    ],
  },
  activations: {
    prompt: "Three versions of exact GELU(x) = x · Φ(x) = ½ x (1 + erf(x / √2)).",
    cases: [
      { call: "gelu(1)", args: [1], expected: { kind: "value", value: 0.8413447460685429 }, why: "Φ(1) = 0.84134…" },
      { call: "gelu(-1)", args: [-1], expected: { kind: "value", value: -0.15865525393145707 }, why: "−Φ(−1)." },
      { call: "gelu(0)", args: [0], expected: { kind: "value", value: 0 }, why: "Zero at the origin." },
    ],
    candidates: [
      { id: "v1", snippet: "gelu-v1", run: (a) => geluV1(n(a, 0)), bug: null },
      { id: "v2", snippet: "gelu-v2", run: (a) => geluV2(n(a, 0)), bug: "This is SiLU, x · σ(x): a similar shape, but the gate is the logistic sigmoid, not the normal CDF." },
      { id: "v3", snippet: "gelu-v3", run: (a) => geluV3(n(a, 0)), bug: "Forgets the /√2: erf(x) is the CDF of a normal with variance ½, not 1, so the curve is too steep." },
    ],
  },
  ffn: {
    prompt: "Three versions of ffn(x, W₁, W₂) = ReLU(x·W₁)·W₂.",
    cases: [
      { call: "ffn(X, W₁, W₂) (lesson weights)", args: [X, BLOCK_FFN.w1, BLOCK_FFN.w2], expected: { kind: "value", value: HALF_X }, why: "The lesson FFN returns ½·x." },
      { call: "ffn([[1, -1]], [[1, -1], [1, -1]], [[1], [1]])", args: [[[1, -1]], [[1, -1], [1, -1]], [[1], [1]]], expected: { kind: "value", value: [[0]] }, why: "x·W₁ = [0, 0] → ReLU [0, 0] → 0." },
      { call: "ffn([[1, 0]], [[1, -1], [0, 0]], [[1], [1]])", args: [[[1, 0]], [[1, -1], [0, 0]], [[1], [1]]], expected: { kind: "value", value: [[1]] }, why: "[1, −1] → ReLU [1, 0] → 1." },
    ],
    candidates: [
      { id: "v1", snippet: "ffn-v1", run: (a) => ffnV1(m(a, 0), m(a, 1), m(a, 2)), bug: "No activation: x·W₁·W₂ is a single linear map, so the hidden layer adds nothing." },
      { id: "v2", snippet: "ffn-v2", run: (a) => ffnV2(m(a, 0), m(a, 1), m(a, 2)), bug: "Applies ReLU after W₂ instead of between the layers: the output can never be negative." },
      { id: "v3", snippet: "ffn-v3", run: (a) => ffnV3(m(a, 0), m(a, 1), m(a, 2)), bug: null },
    ],
  },
  swiglu: {
    prompt: "Three versions of swiGlu(x, W_gate, W_up, W_down) = (SiLU(x·W_gate) ⊙ x·W_up)·W_down.",
    cases: [
      { call: "swiGlu(X, lesson weights)", args: [X, BLOCK_SWIGLU.wGate, BLOCK_SWIGLU.wUp, BLOCK_SWIGLU.wDown], expected: { kind: "value", value: swiGlu(X, BLOCK_SWIGLU).output }, why: "½ · SiLU(x) · x." },
      { call: "swiGlu([[1, 0]], gate [[0,0],[0,0]], up I, down I)", args: [[[1, 0]], [[0, 0], [0, 0]], [[1, 0], [0, 1]], [[1, 0], [0, 1]]], expected: { kind: "value", value: [[0, 0]] }, why: "SiLU(0) = 0 closes the gate." },
      { call: "swiGlu([[2]], [[1]], [[3]], [[1]])", args: [[[2]], [[1]], [[3]], [[1]]], expected: { kind: "value", value: [[silu(2) * 6]] }, why: "SiLU(2) · 6." },
    ],
    candidates: [
      { id: "v1", snippet: "swiglu-v1", run: (a) => swiGluV1(m(a, 0), m(a, 1), m(a, 2), m(a, 3)), bug: "Applies SiLU to the up branch instead of the gate: the gate is no longer a smooth switch." },
      { id: "v2", snippet: "swiglu-v2", run: (a) => swiGluV2(m(a, 0), m(a, 1), m(a, 2), m(a, 3)), bug: null },
      { id: "v3", snippet: "swiglu-v3", run: (a) => swiGluV3(m(a, 0), m(a, 1), m(a, 2), m(a, 3)), bug: "Adds the branches instead of multiplying them: nothing is gated." },
    ],
  },
  residual: {
    prompt: "Three versions of residual(x, update): the sub-layer's output added to its input.",
    cases: [
      { call: "residual([[1, 2]], [[10, -2]])", args: [[[1, 2]], [[10, -2]]], expected: { kind: "value", value: [[11, 0]] }, why: "x + update." },
      { call: "residual([[1, 2]], [[0, 0]])", args: [[[1, 2]], [[0, 0]]], expected: { kind: "value", value: [[1, 2]] }, why: "A zero update keeps x." },
    ],
    candidates: [
      { id: "v1", snippet: "residual-v1", run: (a) => residualV1(m(a, 0), m(a, 1)), bug: null },
      { id: "v2", snippet: "residual-v2", run: (a) => residualV2(m(a, 0), m(a, 1)), bug: "Returns only the update: the input is lost, which is exactly what a residual connection prevents." },
      { id: "v3", snippet: "residual-v3", run: (a) => residualV3(m(a, 0), m(a, 1)), bug: "Multiplies instead of adding: a zero update erases x." },
    ],
  },
  "layer-norm": {
    prompt: "Three versions of layerNorm(x) with γ = 1, β = 0 and ε = 10⁻⁵.",
    cases: [
      { call: "layerNorm(X)", args: [X], expected: { kind: "value", value: layerNorm(X).output }, why: "Each token over its own 4 features." },
      { call: "layerNorm([[1, 3]])", args: [[[1, 3]]], expected: { kind: "value", value: [[-1 / Math.sqrt(1 + 1e-5), 1 / Math.sqrt(1 + 1e-5)]] }, why: "μ = 2, σ² = 1 (biased)." },
    ],
    candidates: [
      { id: "v1", snippet: "layer-norm-v1", run: (a) => layerNormV1(m(a, 0)), bug: "Normalises each FEATURE across the tokens (batch-norm style): a token's result depends on the other tokens." },
      { id: "v2", snippet: "layer-norm-v2", run: (a) => layerNormV2(m(a, 0)), bug: null },
      { id: "v3", snippet: "layer-norm-v3", run: (a) => layerNormV3(m(a, 0)), bug: "Divides the variance by d − 1 (unbiased). PyTorch's LayerNorm uses the biased variance (divide by d)." },
    ],
  },
  "rms-norm": {
    prompt: "Three versions of rmsNorm(x) with γ = 1 and ε = 10⁻⁶.",
    cases: [
      { call: "rmsNorm([[3, 4]])", args: [[[3, 4]]], expected: { kind: "value", value: rmsNorm([[3, 4]]).output }, why: "x / √12.5." },
      { call: "rmsNorm([[1, 1]])", args: [[[1, 1]]], expected: { kind: "value", value: rmsNorm([[1, 1]]).output }, why: "RMS = 1: unchanged (up to ε)." },
    ],
    candidates: [
      { id: "v1", snippet: "rms-norm-v1", run: (a) => rmsNormV1(m(a, 0)), bug: "Subtracts the mean before squaring: that is LayerNorm's standard deviation, not the root mean square." },
      { id: "v2", snippet: "rms-norm-v2", run: (a) => rmsNormV2(m(a, 0)), bug: "Forgets the square root: divides by mean(x²), so the scale depends on the input's size." },
      { id: "v3", snippet: "rms-norm-v3", run: (a) => rmsNormV3(m(a, 0)), bug: null },
    ],
  },
  "pre-ln": {
    prompt: "Three versions of preLn(x) with the lesson's attention, LayerNorm and FFN.",
    cases: [{ call: "preLn(X)", args: [X], expected: { kind: "value", value: PRE_EXPECTED }, why: "h = x + MHA(LN(x)), y = h + FFN(LN(h))." }],
    candidates: [
      { id: "v1", snippet: "pre-ln-v1", run: (a) => preLnV1(m(a, 0)), bug: null },
      { id: "v2", snippet: "pre-ln-v2", run: (a) => preLnV2(m(a, 0)), bug: "Adds the attention output to LN(x) instead of x: the residual stream loses x's scale at every block." },
      { id: "v3", snippet: "pre-ln-v3", run: (a) => preLnV3(m(a, 0)), bug: "Forgets the second residual: the FFN's output replaces h." },
    ],
  },
  "post-ln": {
    prompt: "Three versions of postLn(x) with the lesson's attention, LayerNorm and FFN.",
    cases: [{ call: "postLn(X)", args: [X], expected: { kind: "value", value: POST_EXPECTED }, why: "h = LN(x + MHA(x)), y = LN(h + FFN(h))." }],
    candidates: [
      { id: "v1", snippet: "post-ln-v1", run: (a) => postLnV1(m(a, 0)), bug: "This is Pre-LN: it normalises the sub-layers' inputs instead of the sums." },
      { id: "v2", snippet: "post-ln-v2", run: (a) => postLnV2(m(a, 0)), bug: null },
      { id: "v3", snippet: "post-ln-v3", run: (a) => postLnV3(m(a, 0)), bug: "Skips the first normalisation: the FFN reads an un-normalised h." },
    ],
  },
  stacking: {
    prompt: "Three versions of stack(x, layers): Pre-LN blocks one after another, then one final LayerNorm.",
    cases: [
      { call: "stack(X, 1)", args: [X, 1], expected: { kind: "value", value: STACK_EXPECTED(1) }, why: "One block and the final norm." },
      { call: "stack(X, 3)", args: [X, 3], expected: { kind: "value", value: STACK_EXPECTED(3) }, why: "Each block reads the previous output." },
    ],
    candidates: [
      { id: "v1", snippet: "stack-v1", run: (a) => stackV1(m(a, 0), n(a, 1)), bug: "Feeds the original x to every block, so only the last block counts." },
      { id: "v2", snippet: "stack-v2", run: (a) => stackV2(m(a, 0), n(a, 1)), bug: "Normalises after every block: the Pre-LN residual stream is re-normalised each time, which changes every later block." },
      { id: "v3", snippet: "stack-v3", run: (a) => stackV3(m(a, 0), n(a, 1)), bug: null },
    ],
  },
  cost: {
    prompt: "Three versions of blockParams(d, d_ff, swiglu, rms): attention (with biases) + FFN + two norms.",
    cases: [
      { call: "blockParams(768, 3072, false, false)", args: [768, 3072, false, false], expected: { kind: "value", value: 7_087_872 }, why: "GPT-2 small." },
      { call: "blockParams(8, 16, true, true)", args: [8, 16, true, true], expected: { kind: "value", value: 4 * 64 + 32 + 3 * 8 * 16 + 16 }, why: "SwiGLU: three matrices; RMSNorm: one γ each." },
    ],
    candidates: [
      { id: "v1", snippet: "block-params-v1", run: (a) => blockParamsV1(n(a, 0), n(a, 1), a[2] as boolean, a[3] as boolean), bug: null },
      { id: "v2", snippet: "block-params-v2", run: (a) => blockParamsV2(n(a, 0), n(a, 1), a[2] as boolean, a[3] as boolean), bug: "Forgets the normalisations' γ and β." },
      { id: "v3", snippet: "block-params-v3", run: (a) => blockParamsV3(n(a, 0), n(a, 1), a[2] as boolean, a[3] as boolean), bug: "Counts SwiGLU as two matrices: it has three (gate, up, down)." },
    ],
  },
  "edge-cases": {
    prompt: "Three versions of a LayerNorm row (γ = 1, β = 0). Only one stays finite for a constant row and matches the library.",
    cases: [
      { call: "safeNorm([1, 2, 3, 4])", args: [[1, 2, 3, 4]], expected: { kind: "value", value: LN_T0 }, why: "(x − 2.5)/√(1.25 + ε)." },
      { call: "safeNorm([3, 3, 3])", args: [[3, 3, 3]], expected: { kind: "value", value: [0, 0, 0] }, why: "ε keeps 0/0 away." },
    ],
    candidates: [
      { id: "v1", snippet: "safe-norm-v1", run: (a) => safeNormV1(v(a, 0)), bug: "No ε: a constant row gives 0/0 = NaN." },
      { id: "v2", snippet: "safe-norm-v2", run: (a) => safeNormV2(v(a, 0)), bug: null },
      { id: "v3", snippet: "safe-norm-v3", run: (a) => safeNormV3(v(a, 0)), bug: "Adds ε to the RESULT instead of the variance: the division by 0 still happens." },
    ],
  },
};
