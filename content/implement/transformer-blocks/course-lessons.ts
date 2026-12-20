/**
 * Written content for the Transformer Blocks Implement lessons. Code is never written here: lessons
 * name snippets of the real source, and every worked example and code trace is computed by
 * lib/transformer when this module loads. Inline `code` in text renders as code.
 */
import { AttentionError } from "../../../lib/attention/errors";
import { linearProjection } from "../../../lib/attention/projection";
import { matrix, num, row } from "../../../lib/attention-course/runtime";
import { erf, gelu, geluTanh, silu } from "../../../lib/transformer/activations";
import { transformerBlock, transformerStack, type TransformerBlockParams } from "../../../lib/transformer/block";
import { blockCost, blockParameterCount } from "../../../lib/transformer/cost";
import { addResidual, feedForward, layerNorm, rmsNorm, swiGlu } from "../../../lib/transformer/layers";
import type { TbCourseLessonId } from "../../../lib/transformer-course/registry";
import { transformerBlocksLesson } from "../../lessons/transformer-blocks";
import type { TensorData } from "../../lessons/types";
import { BLOCK_ATTENTION, BLOCK_CONFIG, BLOCK_FFN, BLOCK_SWIGLU, BLOCK_TOKENS, BLOCK_X } from "../../transformer-blocks/example-data";
import type { QuizQuestion, TraceTensor, TracedLessonContent } from "../types";

type Content = TracedLessonContent<TbCourseLessonId>;
const LEARN = "/learn/transformer-blocks";
const LAB = "/learn/transformer-blocks/experiment";

function arrange(questions: readonly QuizQuestion[]): QuizQuestion[] {
  return questions.map((q, i) => {
    const n = q.options.length;
    const shift = (i * 3 + 1) % n;
    return { ...q, options: [...q.options.slice(shift), ...q.options.slice(0, shift)], answer: (q.answer - shift + n) % n };
  });
}
const errorText = (run: () => unknown) => {
  try {
    run();
    return "accepted";
  } catch (error) {
    return error instanceof AttentionError ? `${error.problem}: ${error.message}` : "error";
  }
};

const TOKENS = [...BLOCK_TOKENS];
const D4 = ["d0", "d1", "d2", "d3"];
const H8 = Array.from({ length: 8 }, (_, i) => `h${i}`);
const X = BLOCK_X;
const tt = (name: string, values: readonly (readonly number[])[], columns: readonly string[] = D4, extra: Partial<TraceTensor> = {}, rows: readonly string[] = TOKENS, digits = 3): TraceTensor => ({
  tensor: { name, values, rowLabels: rows, columnLabels: columns, digits } satisfies TensorData,
  ...extra,
});
const PARAMS: TransformerBlockParams = { attention: { weights: BLOCK_ATTENTION, config: BLOCK_CONFIG }, norm1: { kind: "layer" }, ffn: { kind: "standard", activation: "relu", weights: BLOCK_FFN }, norm2: { kind: "layer" } };
const PRE = transformerBlock(X, PARAMS, "pre");
const POST = transformerBlock(X, PARAMS, "post");
const FFN = feedForward(X, BLOCK_FFN, "relu");
const SWI = swiGlu(X, BLOCK_SWIGLU);
const LN = layerNorm(X);
const RMS = rmsNorm(X);
const LIN_W = [
  [1, 0, -1],
  [0, 1, 0],
  [0, 0, 1],
  [1, 1, 0],
];
const LIN_B = [0.5, 0, -1];
const LIN = linearProjection(X, LIN_W, LIN_B);
const STACK = transformerStack(X, [PARAMS, PARAMS, PARAMS], "pre", {}, { kind: "layer" });
const GPT2 = blockParameterCount({ dModel: 768, heads: 12, dFf: 3072, ffn: "standard", norm: "layer" });

const related = (section: string, lab: string, labLabel: string) => [
  { label: `Learn: ${transformerBlocksLesson.sections.find((s) => s.id === section)?.title ?? section}`, href: `${LEARN}#${section}` },
  { label: `Experiment: ${labLabel}`, href: `${LAB}#${lab}` },
];

const LINEAR: Content = {
  id: "linear",
  objectives: ["Compute y = x·W + b for every token row.", "State the shapes of x, W, b and y.", "Explain why two linear layers in a row are still one linear layer."],
  concept: [
    "A linear layer multiplies each token row by a weight matrix and adds a bias. Output feature j of a row is the dot product of the row with column j of W, plus bⱼ. The same W and b serve every token, so a layer handles any number of tokens.",
    "This library already has the function: `linearProjection` from the attention module computes Q, K and V. The Transformer block reuses it for the FFN's two layers and for W_O, so one tested implementation serves every linear layer in the model.",
  ],
  connection: "The Learn lesson's “Linear transformations” section walks through x·W + b; the lab's FFN explorer shows the two linear layers of a feed-forward network.",
  formula: { caption: "A linear layer", expression: "y = x · W + b      [n × d_in] · [d_in × d_out] + [d_out] → [n × d_out]", where: [{ symbol: "W", meaning: "one column per output feature" }, { symbol: "b", meaning: "optional, added to every row" }] },
  shapes: [
    ["x", "[n × d_in]", "token rows"],
    ["W / b", "[d_in × d_out] / [d_out]", "weights, bias"],
    ["y", "[n × d_out]", "one row per token"],
  ],
  diagram: { caption: "Every learned matrix in a block is a linear layer.", highlight: ["linear"] },
  worked: [
    { label: "x", working: "two tokens, d = 4", result: matrix(X) },
    { label: "W", working: "[4 × 3]", result: matrix(LIN_W) },
    { label: "x·W row t₀", working: "[1·1 + 4·1, 2·1 + 4·1, −1·1 + 3·1]", result: row(linearProjection([X[0] ?? []], LIN_W)[0] ?? []) },
    { label: "x·W + b", working: `b = ${row(LIN_B)}`, result: matrix(LIN) },
    { label: "W with 3 rows", working: "inner sizes 4 and 3", result: errorText(() => linearProjection(X, LIN_W.slice(0, 3))) },
  ],
  trace: {
    snippet: "linear-projection",
    caption: "linearProjection(x, W, b) on the worked example",
    steps: [
      { line: "const projected = matrixMultiply(input, weights);", title: "x·W", note: "Each output entry is a row of x dotted with a column of W.", tensors: [tt("x", X, D4, { highlightRow: 0 }), tt("W", LIN_W, ["o0", "o1", "o2"], { highlightColumn: 0 }, D4, 0), tt("x·W", linearProjection(X, LIN_W), ["o0", "o1", "o2"], { highlightRow: 0 })] },
      { line: "if (bias === undefined) return projected;", title: "No bias? Done", note: "The bias is optional; here it is given.", tensors: [], values: [{ label: "b", value: row(LIN_B) }] },
      { line: "if (bias.length !== width) {", title: "Check the bias length", note: "One value per output column (3).", tensors: [] },
      { line: "return projected.map((row) => row.map((value, j) => value + (bias[j] ?? 0)));", title: "Add b[j] to column j", note: "The same bias for every token row.", tensors: [tt("x·W + b", LIN, ["o0", "o1", "o2"], { highlightColumn: 2 })] },
    ],
  },
  interpretation: "The bias is indexed by output column, not by token: every token gets the same shift.",
  code: [{ snippet: "linear-projection", caption: "linearProjection (lib/attention/projection.ts)" }],
  walkthrough: [
    { snippet: "linear-projection", line: "const projected = matrixMultiply(input, weights);", explanation: "The shape check (inner sizes must match) happens inside `matrixMultiply`." },
    { snippet: "linear-projection", line: "if (bias === undefined) return projected;", explanation: "An optional parameter: absent means no bias." },
    { snippet: "linear-projection", line: 'assertVector(bias, "The bias");', explanation: "The bias must be a non-empty vector of finite numbers." },
    { snippet: "linear-projection", line: "const width = weights[0]?.length ?? 0;", explanation: "d_out is the width of W." },
    { snippet: "linear-projection", line: "return projected.map((row) => row.map((value, j) => value + (bias[j] ?? 0)));", explanation: "The inner index j is the output column: each column gets its own bias value." },
  ],
  sharedCode: [{ snippet: "assertMatrix", caption: "assertMatrix" }],
  concepts: [
    { name: "Optional parameters", why: "`bias?: Vector` lets one function serve layers with and without a bias." },
    { name: "Nested map with indices", why: "The outer map walks tokens, the inner map walks output features; the inner index picks the bias." },
    { name: "Reuse", why: "The same function computes Q, K, V, W_O and both FFN layers, so it is tested once." },
  ],
  complexity: { time: "O(n · d_in · d_out) multiplications.", auxiliary: "O(n · d_out) for the product before the bias (it becomes the result).", total: "O(n · d_out) returned; inputs not counted.", note: "The bias adds n · d_out additions, negligible next to the product." },
  mistakes: [
    { mistake: "Adding b[i] (the token index) instead of b[j]", consequence: "Each token gets a different shift and the bias length must equal n." },
    { mistake: "Multiplying by Wᵀ", consequence: "Wrong numbers, and a shape error unless W is square." },
    { mistake: "Stacking linear layers without an activation", consequence: "x·W₁·W₂ = x·(W₁W₂): no extra expressive power." },
  ],
  related: related("linear-layers", "ffn", "FFN and SwiGLU"),
  quiz: arrange([
    { question: "x is [3 × 4], W is [4 × 2]. What is x·W's shape?", options: ["[3 × 2]", "[4 × 2]", "[3 × 4]", "[2 × 3]"], answer: 0, explanation: "Rows of x, columns of W." },
    { question: "How many values does the bias have?", options: ["d_out", "n", "d_in", "n · d_out"], answer: 0, explanation: "One per output feature." },
    { question: "Two linear layers without an activation equal…", options: ["one linear layer", "a ReLU network", "attention", "a normalisation"], answer: 0, explanation: "x·W₁·W₂ = x·(W₁W₂)." },
    { question: "Which function computes every linear layer in this library's block?", options: ["linearProjection", "feedForward", "applyActivation", "layerNorm"], answer: 0, explanation: "Reused from the attention module." },
  ]),
};

const ACTIVATIONS: Content = {
  id: "activations",
  objectives: ["Implement ReLU, SiLU and exact GELU.", "Compute erf, which JavaScript lacks, accurately.", "Distinguish exact GELU from the tanh approximation."],
  concept: [
    "Activations act on each number separately. ReLU is max(0, x). SiLU is x·σ(x), with a sigmoid written so e^(…) never overflows. Exact GELU is x·Φ(x) = ½x(1 + erf(x/√2)); because JavaScript has no Math.erf, the library computes erf itself: its Taylor series near 0 and a continued fraction for the tails, accurate to about 10⁻¹⁵.",
    "GELU's tanh formula, used by GPT-2's code, is a separate function, not a shortcut for the exact one: the two differ by up to about 5·10⁻⁴. A model must run with the variant it was trained with.",
  ],
  connection: "The Learn lesson's ReLU, GELU and SiLU sections plot each function; the lab's activation explorer evaluates all four on your inputs.",
  formula: { caption: "Three activations", expression: "ReLU(x) = max(0, x)      SiLU(x) = x·σ(x)\nGELU(x) = ½ x (1 + erf(x / √2))", where: [{ symbol: "σ(x)", meaning: "1 / (1 + e^(−x))" }, { symbol: "erf", meaning: "the error function, (2/√π) ∫₀ˣ e^(−t²) dt" }] },
  shapes: [
    ["x", "number (or [n × d])", "any value"],
    ["act(x)", "same shape", "element-wise"],
  ],
  diagram: { caption: "The activation sits between the FFN's two linear layers.", highlight: ["activation"] },
  worked: [
    { label: "erf(1)", working: "Taylor series, 18 terms", result: num(erf(1)) },
    { label: "gelu(1)", working: "½ · 1 · (1 + erf(1/√2))", result: num(gelu(1)) },
    { label: "geluTanh(1)", working: "tanh formula", result: num(geluTanh(1)) },
    { label: "silu(−1.278)", working: "near SiLU's minimum", result: num(silu(-1.278)) },
    { label: "relu([−2, 0, 3])", working: "max(0, x)", result: "[0, 0, 3]" },
  ],
  trace: {
    snippet: "erf",
    caption: "erf(1) by its Taylor series",
    steps: [
      { line: "if (a >= 6) return Math.sign(x);", title: "Far tails are exactly ±1", note: "For |x| ≥ 6, erf(x) = ±1 to double precision.", tensors: [], values: [{ label: "x", value: "1" }] },
      { line: "term *= (-x * x) / n;", title: "Next term of the series", note: "Each term is the previous one times −x²/n, so no factorial is ever computed.", tensors: [], values: [{ label: "terms", value: "1, −1/3, 1/10, −1/42, …" }] },
      { line: "return (2 / Math.sqrt(Math.PI)) * sum;", title: "Scale by 2/√π", note: `erf(1) = ${num(erf(1))}.`, tensors: [], values: [{ label: "erf(1)", value: num(erf(1)) }] },
      { line: "for (let k = 60; k >= 1; k--) fraction = a + k / 2 / fraction;", title: "Tails: a continued fraction", note: "For 2.5 ≤ |x| < 6 the series would cancel badly, so erfc is evaluated from the bottom of its continued fraction up.", tensors: [], values: [{ label: "erf(3)", value: num(erf(3)) }] },
    ],
  },
  interpretation: "Writing erf carefully is what makes “exact GELU” exact; the tanh version is a different, slightly different curve.",
  code: [
    { snippet: "activations", caption: "relu, gelu, geluTanh, sigmoid, silu" },
    { snippet: "erf", caption: "erf, since JavaScript has none" },
  ],
  walkthrough: [
    { snippet: "activations", line: "return x > 0 ? x : 0;", explanation: "ReLU: a single comparison." },
    { snippet: "activations", line: "return 0.5 * x * (1 + erf(x / Math.SQRT2));", explanation: "Exact GELU: x times the normal CDF Φ(x), written with erf." },
    { snippet: "activations", line: "return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));", explanation: "The tanh approximation, as in GPT-2's code and PyTorch's approximate=\"tanh\"." },
    { snippet: "activations", line: "if (x >= 0) return 1 / (1 + Math.exp(-x));", explanation: "Stable sigmoid: for positive x, e^(−x) ≤ 1 never overflows…" },
    { snippet: "activations", line: "const e = Math.exp(x);", explanation: "…and for negative x it uses e^x / (1 + e^x), which never overflows either." },
    { snippet: "activations", line: "return x * sigmoid(x);", explanation: "SiLU." },
    { snippet: "apply-activation", line: "return matrix.map((row) => row.map((value) => f(value)));", explanation: "Element-wise over a whole matrix." },
  ],
  sharedCode: [{ snippet: "apply-activation", caption: "applyActivation" }],
  concepts: [
    { name: "Functions as values", why: "`FUNCTIONS[activation]` looks up a function and calls it; `applyActivation` works for any activation." },
    { name: "Numerical stability", why: "Two formulas for one sigmoid keep every exponent ≤ 0, so no intermediate overflows to Infinity." },
    { name: "Incremental series", why: "`term *= (−x²)/n` builds each series term from the last, avoiding huge factorials." },
  ],
  complexity: { time: "O(1) per value (erf: at most ~80 series terms); O(n · d) for a matrix.", auxiliary: "O(1) per value.", total: "O(n · d) for the returned matrix; inputs not counted.", note: "Real libraries use polynomial approximations of erf tuned for speed." },
  mistakes: [
    { mistake: "Using erf(x) instead of erf(x/√2)", consequence: "A steeper curve: not GELU." },
    { mistake: "Writing SiLU when GELU is meant", consequence: "Similar shape, different numbers: outputs drift from the trained model." },
    { mistake: "1 / (1 + Math.exp(−x)) for very negative x", consequence: "Math.exp(1000) = Infinity; the result happens to be 0 here, but similar formulas give NaN." },
  ],
  related: related("gelu", "activations", "activation functions"),
  quiz: arrange([
    { question: "Why does the library implement erf itself?", options: ["JavaScript has no Math.erf", "Math.erf is too slow", "To use the tanh formula", "erf is not needed"], answer: 0, explanation: "So exact GELU needs a hand-written erf." },
    { question: "GELU(x) equals…", options: ["x · Φ(x)", "x · σ(x)", "max(0, x)", "tanh(x)"], answer: 0, explanation: "Φ is the standard normal CDF." },
    { question: "How far apart are exact GELU and its tanh formula?", options: ["Less than 0.0005", "Exactly equal", "About 0.1", "Unbounded"], answer: 0, explanation: "Close but not identical." },
    { question: "SiLU(0) = ?", options: ["0", "0.5", "1", "−0.278"], answer: 0, explanation: "0 · σ(0) = 0." },
  ]),
};

const FFN_LESSON: Content = {
  id: "ffn",
  objectives: ["Implement act(x·W₁ + b₁)·W₂ + b₂.", "Validate every shape before multiplying.", "Return the hidden and activated matrices for inspection."],
  concept: [
    "A feed-forward network is two linear layers with an activation between them, applied to every token row. It expands to a wider hidden layer (d_ff, usually 4·d_model), applies the nonlinearity there, and projects back to d_model.",
    "`feedForward` checks every shape first (W₁ rows = d_model, W₂ = [d_ff × d_model], bias lengths), then composes `linearProjection`, `applyActivation` and `linearProjection`. It returns the hidden layer before and after the activation, so the lesson and lab can show them.",
  ],
  connection: "The Learn lesson's “Feed-forward networks” section animates expansion and projection; the lab's FFN explorer lets you edit the input and switch activations.",
  formula: { caption: "The position-wise FFN", expression: "FFN(x) = act(x·W₁ + b₁) · W₂ + b₂", where: [{ symbol: "W₁", meaning: "[d_model × d_ff]" }, { symbol: "W₂", meaning: "[d_ff × d_model]" }] },
  shapes: [
    ["x", "[n × d_model]", ""],
    ["hidden, activated", "[n × d_ff]", "returned for inspection"],
    ["output", "[n × d_model]", ""],
  ],
  diagram: { caption: "The FFN: linear, activation, linear.", highlight: ["linear", "activation", "ffn"] },
  worked: [
    { label: "x·W₁ (t₀)", working: "+x into h0–h3, −x into h4–h7", result: row(FFN.hidden[0] ?? []) },
    { label: "ReLU (t₀)", working: "negatives → 0", result: row(FFN.activated[0] ?? []) },
    { label: "·W₂", working: "½·(+) − ½·(−)", result: matrix(FFN.output) },
    { label: "property", working: "ReLU(x) − ReLU(−x) = x", result: "FFN(x) = ½·x exactly" },
    { label: "W₂ with 7 rows", working: "d_ff = 8", result: errorText(() => feedForward(X, { ...BLOCK_FFN, w2: BLOCK_FFN.w2.slice(0, 7) }, "relu")) },
  ],
  trace: {
    snippet: "feed-forward",
    caption: "feedForward(x, W, \"relu\") on the worked example",
    steps: [
      { line: 'assertDimension(w1.columns, "d_ff");', title: "Check d_ff", note: "d_ff = 8 is within the library's limits.", tensors: [], values: [{ label: "d_ff", value: "8" }] },
      { line: 'assertShape(weights.w2, "W₂", w1.columns, x.columns);', title: "Check W₂", note: "W₂ must be [d_ff × d_model] = [8 × 4].", tensors: [] },
      { line: "const hidden = linearProjection(input, weights.w1, weights.b1);", title: "Expand", note: "[2 × 4] → [2 × 8].", tensors: [tt("x", X), tt("x·W₁", FFN.hidden, H8)] },
      { line: "const activated = applyActivation(hidden, activation);", title: "ReLU", note: "Negative hidden values become 0.", tensors: [tt("ReLU(x·W₁)", FFN.activated, H8)] },
      { line: "const output = linearProjection(activated, weights.w2, weights.b2);", title: "Project back", note: "[2 × 8] → [2 × 4]: ½·x.", tensors: [tt("FFN(x)", FFN.output)] },
    ],
  },
  interpretation: "With hand-made weights the network is exact (½·x); with trained weights the hidden layer represents learned features, but the computation is the same three steps.",
  code: [
    { snippet: "ffn-types", caption: "FeedForwardWeights, SwiGluWeights, FeedForwardResult" },
    { snippet: "feed-forward", caption: "feedForward" },
  ],
  walkthrough: [
    { snippet: "feed-forward", line: 'assertDimension(w1.columns, "d_ff");', explanation: "The hidden width is checked against the library's limits before anything is allocated." },
    { snippet: "feed-forward", line: 'assertShape(weights.w2, "W₂", w1.columns, x.columns);', explanation: "W₂ must map d_ff back to d_model." },
    { snippet: "feed-forward", line: "const hidden = linearProjection(input, weights.w1, weights.b1);", explanation: "The first linear layer (with optional b₁)." },
    { snippet: "feed-forward", line: "const activated = applyActivation(hidden, activation);", explanation: "The nonlinearity, element by element." },
    { snippet: "feed-forward", line: "const output = linearProjection(activated, weights.w2, weights.b2);", explanation: "The second linear layer." },
    { snippet: "feed-forward", line: "return { hidden, activated, up: null, gated: null, output };", explanation: "A result object that both FFN kinds share: SwiGLU fills `up` and `gated`." },
  ],
  sharedCode: [{ snippet: "linear-projection", caption: "linearProjection" }, { snippet: "apply-activation", caption: "applyActivation" }],
  concepts: [
    { name: "Composition", why: "The FFN is three existing functions in a row; each is tested on its own." },
    { name: "Shared result types", why: "`FeedForwardResult` has `up` and `gated` set to null for the standard FFN, so one renderer handles both kinds." },
    { name: "Validation first", why: "All shape checks run before the first product." },
  ],
  complexity: { time: "O(2 · n · d_model · d_ff) multiplications.", auxiliary: "O(n · d_ff) for the hidden and activated matrices (both returned here).", total: "O(n · (2·d_ff + d_model)) including the returned intermediates.", note: "With d_ff = 4·d_model the FFN is about two thirds of a block's parameters." },
  mistakes: [
    { mistake: "No activation", consequence: "The two layers collapse into one linear map." },
    { mistake: "Activation after W₂", consequence: "ReLU output can never be negative; the network loses half its range." },
    { mistake: "Mixing tokens in the FFN", consequence: "The FFN is per token: only attention mixes tokens." },
  ],
  related: related("feed-forward", "ffn", "FFN and SwiGLU"),
  quiz: arrange([
    { question: "d_model = 512, d_ff = 2048. W₁'s shape?", options: ["[512 × 2048]", "[2048 × 512]", "[512 × 512]", "[2048 × 2048]"], answer: 0, explanation: "Expand from d_model to d_ff." },
    { question: "Where does the activation go?", options: ["Between W₁ and W₂", "Before W₁", "After W₂", "Nowhere"], answer: 0, explanation: "act(x·W₁ + b₁)·W₂." },
    { question: "Does the FFN mix tokens?", options: ["No, each row is separate", "Yes, like attention", "Only with ReLU", "Only in training"], answer: 0, explanation: "Position-wise." },
    { question: "Multiplications of the FFN for n tokens?", options: ["2 · n · d_model · d_ff", "n² · d_model", "d_model · d_ff", "n · d_ff"], answer: 0, explanation: "Two products of n · d_model · d_ff each." },
  ]),
};

const SWIGLU: Content = {
  id: "swiglu",
  objectives: ["Implement SwiGLU: (SiLU(x·W_gate) ⊙ x·W_up)·W_down.", "Explain what the gate does feature by feature.", "Count SwiGLU's three matrices."],
  concept: [
    "SwiGLU replaces the FFN's single activation with a gate: one projection (the gate) goes through SiLU and multiplies, element by element, a second projection (up). The product is projected back down. LLaMA uses this convention with no biases (w1 = gate, w3 = up, w2 = down).",
    "Because it has three matrices instead of two, d_ff is usually reduced to about (8/3)·d_model so the parameter count stays the same as a standard 4× FFN.",
  ],
  connection: "The Learn lesson's “SiLU and SwiGLU” section steps through gate, up and down; the lab's FFN explorer switches between a standard FFN and SwiGLU.",
  formula: { caption: "SwiGLU (Shazeer, 2020)", expression: "SwiGLU(x) = (SiLU(x·W_gate) ⊙ (x·W_up)) · W_down", where: [{ symbol: "⊙", meaning: "element-wise product" }] },
  shapes: [
    ["W_gate, W_up", "[d_model × d_ff]", ""],
    ["gate, up, gated", "[n × d_ff]", ""],
    ["W_down / output", "[d_ff × d_model] / [n × d_model]", ""],
  ],
  diagram: { caption: "SwiGLU replaces the FFN's activation with a gate.", highlight: ["ffn", "activation"] },
  worked: [
    { label: "gate (t₁)", working: "x·W_gate, W_gate = I", result: row(SWI.hidden[1] ?? []) },
    { label: "SiLU(gate)", working: "x·σ(x)", result: row(SWI.activated[1] ?? []) },
    { label: "⊙ up", working: "up = x", result: row(SWI.gated?.[1] ?? []) },
    { label: "·W_down", working: "½·I", result: row(SWI.output[1] ?? []) },
  ],
  trace: {
    snippet: "swiglu",
    caption: "swiGlu(x, weights) on the worked example",
    steps: [
      { line: "const hidden = linearProjection(input, weights.wGate);", title: "Gate projection", note: "No bias (LLaMA convention).", tensors: [tt("gate", SWI.hidden)] },
      { line: "const activated = hidden.map((row) => row.map((value) => silu(value)));", title: "SiLU of the gate", note: "Negative gate values are pushed towards 0.", tensors: [tt("SiLU(gate)", SWI.activated)] },
      { line: "const up = linearProjection(input, weights.wUp);", title: "Up projection", note: "Not activated.", tensors: [tt("up", SWI.up ?? [])] },
      { line: "const gated = activated.map((row, i) => row.map((value, j) => value * (up[i]?.[j] ?? 0)));", title: "Gate ⊙ up", note: "Element by element: the gate scales each up feature.", tensors: [tt("gated", SWI.gated ?? [], D4, { highlightRow: 1 })] },
      { line: "const output = linearProjection(gated, weights.wDown);", title: "Down projection", note: "Back to d_model.", tensors: [tt("SwiGLU(x)", SWI.output)] },
    ],
  },
  interpretation: "SiLU(−2)·(−2) is positive: the gate lets a negative feature through, scaled down, where ReLU would have dropped it.",
  code: [{ snippet: "swiglu", caption: "swiGlu" }],
  walkthrough: [
    { snippet: "swiglu", line: 'assertShape(weights.wUp, "W_up", x.columns, gate.columns);', explanation: "Gate and up must have the same shape, or ⊙ is undefined." },
    { snippet: "swiglu", line: "const hidden = linearProjection(input, weights.wGate);", explanation: "The gate branch." },
    { snippet: "swiglu", line: "const activated = hidden.map((row) => row.map((value) => silu(value)));", explanation: "Only the gate goes through SiLU." },
    { snippet: "swiglu", line: "const up = linearProjection(input, weights.wUp);", explanation: "The value branch, from the same input." },
    { snippet: "swiglu", line: "const gated = activated.map((row, i) => row.map((value, j) => value * (up[i]?.[j] ?? 0)));", explanation: "The element-wise product: indices i (token) and j (feature) line up." },
    { snippet: "swiglu", line: "const output = linearProjection(gated, weights.wDown);", explanation: "Project back to d_model." },
  ],
  sharedCode: [{ snippet: "activations", caption: "silu" }],
  concepts: [
    { name: "Element-wise products", why: "A double `map` over two same-shaped matrices pairs entries by position." },
    { name: "Optional chaining in indexing", why: "`up[i]?.[j] ?? 0` satisfies `noUncheckedIndexedAccess`; the shapes were checked, so the fallback never applies." },
    { name: "Naming conventions", why: "Different codebases call the matrices w1/w2/w3; naming them gate/up/down avoids mixing them up." },
  ],
  complexity: { time: "O(3 · n · d_model · d_ff) multiplications, plus n · d_ff for the gate product.", auxiliary: "O(n · d_ff) for gate, up and gated (returned).", total: "O(n · (3·d_ff + d_model)).", note: "Three matrices instead of two: models shrink d_ff to keep the cost." },
  mistakes: [
    { mistake: "SiLU on the up branch", consequence: "The gating changes meaning; outputs differ from LLaMA-style models." },
    { mistake: "Adding the branches", consequence: "Nothing is gated." },
    { mistake: "Swapping w2 and w3", consequence: "Shape errors, or silently wrong outputs when d_ff = d_model." },
  ],
  related: related("silu-swiglu", "ffn", "FFN and SwiGLU"),
  quiz: arrange([
    { question: "Which branch goes through SiLU?", options: ["The gate", "The up branch", "Both", "The output"], answer: 0, explanation: "SiLU(x·W_gate) ⊙ x·W_up." },
    { question: "How many weight matrices does SwiGLU have?", options: ["3", "2", "4", "1"], answer: 0, explanation: "Gate, up, down." },
    { question: "Why do models shrink d_ff with SwiGLU?", options: ["To keep the parameter count of a 4× FFN", "Because SiLU is expensive", "To remove biases", "For RoPE"], answer: 0, explanation: "3·d·(8/3)d ≈ 2·d·4d." },
    { question: "If the gate is 0 everywhere, SwiGLU outputs…", options: ["0", "x", "x·W_up", "NaN"], answer: 0, explanation: "SiLU(0) = 0 closes every feature." },
  ]),
};

const RESIDUAL: Content = {
  id: "residual",
  objectives: ["Implement x + Sublayer(x) with a shape check.", "Explain why residual connections help deep stacks."],
  concept: [
    "A residual connection adds a sub-layer's output to its input. The sub-layer only has to produce an update; the input reaches the output unchanged otherwise, and the gradient always contains the identity.",
    "`addResidual` checks that both matrices have exactly the same shape and adds them element by element, returning a new matrix.",
  ],
  connection: "The Learn lesson's “Residual connections” section shows x, f(x) and x + f(x); the lab's residual explorer lets you scale the update.",
  formula: { caption: "A residual connection", expression: "y = x + Sublayer(x)", where: [{ symbol: "Sublayer", meaning: "attention or the FFN, with its normalisation" }] },
  shapes: [
    ["x, Sublayer(x), y", "[n × d_model]", "all the same shape"],
  ],
  diagram: { caption: "Each sub-layer ends with a residual addition.", highlight: ["residual"] },
  worked: [
    { label: "x (t₀)", working: "", result: row(X[0] ?? []) },
    { label: "MHA(LN(x)) (t₀)", working: "attention's update", result: row(PRE.attention.output[0] ?? []) },
    { label: "h = x + MHA", working: "element-wise", result: row(PRE.hidden[0] ?? []) },
    { label: "mismatched", working: "[1 × 2] + [1 × 1]", result: errorText(() => addResidual([[1, 2]], [[1]])) },
  ],
  trace: {
    snippet: "add-residual",
    caption: "addResidual(x, MHA(LN(x))) in the worked block",
    steps: [
      { line: 'const a = assertMatrix(input, "The residual input");', title: "Check x", note: "[2 × 4].", tensors: [tt("x", X)] },
      { line: 'const b = assertMatrix(update, "The sub-layer output");', title: "Check the update", note: "[2 × 4].", tensors: [tt("MHA(LN(x))", PRE.attention.output)] },
      { line: "if (a.rows !== b.rows || a.columns !== b.columns) {", title: "Same shape?", note: "Yes: they can be added.", tensors: [] },
      { line: "return input.map((row, i) => row.map((value, j) => value + (update[i]?.[j] ?? 0)));", title: "Add", note: "Each entry plus the matching entry.", tensors: [tt("h", PRE.hidden)] },
    ],
  },
  interpretation: "The residual path is why a block can learn small corrections: an untrained sub-layer that outputs ≈ 0 leaves the stream intact.",
  code: [{ snippet: "add-residual", caption: "addResidual" }],
  walkthrough: [
    { snippet: "add-residual", line: 'const a = assertMatrix(input, "The residual input");', explanation: "Finite, rectangular, non-empty." },
    { snippet: "add-residual", line: 'const b = assertMatrix(update, "The sub-layer output");', explanation: "The same checks for the update." },
    { snippet: "add-residual", line: "if (a.rows !== b.rows || a.columns !== b.columns) {", explanation: "Residuals require identical shapes: one reason every sub-layer returns [n × d_model]." },
    { snippet: "add-residual", line: "return input.map((row, i) => row.map((value, j) => value + (update[i]?.[j] ?? 0)));", explanation: "A new matrix; neither input is modified." },
    { snippet: "transformer-block", line: "const hidden = addResidual(rows, attention.output);", explanation: "Where the block uses it (Pre-LN, first sub-layer)." },
  ],
  sharedCode: [{ snippet: "assertMatrix", caption: "assertMatrix" }],
  concepts: [
    { name: "Immutability", why: "Returning a new matrix lets the block keep x, the update and their sum all at once for display." },
    { name: "Shape checks at runtime", why: "TypeScript cannot know matrix sizes, so the function checks them." },
    { name: "Identity paths", why: "y = x + f(x) means ∂y/∂x = I + ∂f/∂x: a property, not code, but the reason this one line matters." },
  ],
  complexity: { time: "O(n · d) additions.", auxiliary: "O(1) beyond the result.", total: "O(n · d) returned.", note: "Cheap in compute, but it keeps the residual stream alive across the whole stack." },
  mistakes: [
    { mistake: "Returning only the update", consequence: "The input is lost: no residual at all." },
    { mistake: "Multiplying instead of adding", consequence: "A zero update erases x." },
    { mistake: "Adding the normalised input in Pre-LN", consequence: "The stream is re-scaled at every block." },
  ],
  related: related("residual-connections", "residual", "residual connections"),
  quiz: arrange([
    { question: "y = x + f(x) with f(x) = 0 gives…", options: ["x", "0", "f(x)", "2x"], answer: 0, explanation: "The sub-layer can choose to do nothing." },
    { question: "What must match for a residual?", options: ["The shapes exactly", "Only the widths", "Only the token counts", "Nothing"], answer: 0, explanation: "Element-wise addition." },
    { question: "How many residual connections per block?", options: ["2", "1", "4", "0"], answer: 0, explanation: "One per sub-layer." },
    { question: "Cost of a residual addition?", options: ["O(n · d)", "O(n²)", "O(d²)", "O(1)"], answer: 0, explanation: "One addition per entry." },
  ]),
};

const LAYER_NORM: Content = {
  id: "layer-norm",
  objectives: ["Implement LayerNorm per token with ε, γ and β.", "Use the biased variance as PyTorch does.", "Explain why statistics never cross tokens."],
  concept: [
    "LayerNorm normalises each token row over its own d features: subtract the mean μ, divide by √(σ² + ε), then scale by γ and shift by β (learned per feature). ε keeps a constant row finite.",
    "The statistics come from one row only, so a token's output never depends on the other tokens, the sequence length or the batch. The variance is the biased one (divide by d), matching torch.nn.LayerNorm.",
  ],
  connection: "The Learn lesson's LayerNorm section shows centre → scale → γ, β; the lab's normalisation explorer lets you edit x, γ, β and ε.",
  formula: { caption: "LayerNorm", expression: "LN(x)ᵢ = (xᵢ − μ) / √(σ² + ε) · γᵢ + βᵢ", where: [{ symbol: "μ, σ²", meaning: "mean and biased variance of the token's features" }, { symbol: "ε", meaning: "default 10⁻⁵" }] },
  shapes: [
    ["x / output", "[n × d]", ""],
    ["γ, β", "[d]", "learned"],
    ["means, variances, scales", "[n]", "one per token"],
  ],
  diagram: { caption: "Normalisation around each sub-layer.", highlight: ["norm"] },
  worked: [
    { label: "μ", working: "per token", result: row(LN.means) },
    { label: "σ²", working: "biased", result: row(LN.variances) },
    { label: "√(σ² + ε)", working: "ε = 10⁻⁵", result: row(LN.scales) },
    { label: "LN(x)", working: "", result: matrix(LN.output) },
    { label: "ε = 0", working: "refused", result: errorText(() => layerNorm(X, { epsilon: 0 })) },
  ],
  trace: {
    snippet: "layer-norm",
    caption: "layerNorm(x) on the worked example",
    steps: [
      { line: "const epsilon = params.epsilon ?? LAYER_NORM_EPSILON;", title: "ε", note: "Default 10⁻⁵ (PyTorch).", tensors: [], values: [{ label: "ε", value: "1e-5" }] },
      { line: "const means = input.map((row) => row.reduce((sum, v) => sum + v, 0) / d);", title: "μ per token", note: `${row(LN.means)}.`, tensors: [tt("x", X, D4, { highlightRow: 0 })], values: [{ label: "μ", value: row(LN.means) }] },
      { line: "const variances = input.map((row, i) => row.reduce((sum, v) => sum + (v - (means[i] ?? 0)) ** 2, 0) / d);", title: "σ² per token", note: "Divide by d (biased).", tensors: [], values: [{ label: "σ²", value: row(LN.variances) }] },
      { line: "const scales = variances.map((variance) => Math.sqrt(variance + epsilon));", title: "√(σ² + ε)", note: "ε inside the root.", tensors: [], values: [{ label: "scales", value: row(LN.scales) }] },
      { line: "row.map((v, j) => ((v - (means[i] ?? 0)) / (scales[i] ?? 1)) * (params.gamma?.[j] ?? 1) + (params.beta?.[j] ?? 0)),", title: "Normalise, scale, shift", note: "γ = 1, β = 0 by default.", tensors: [tt("LN(x)", LN.output, D4, { highlightRow: 0 })] },
    ],
  },
  interpretation: "Both output rows have mean 0 and variance ≈ 1, computed independently.",
  code: [
    { snippet: "norm-types", caption: "LayerNormParams, RmsNormParams, NormResult" },
    { snippet: "layer-norm", caption: "layerNorm" },
  ],
  walkthrough: [
    { snippet: "layer-norm", line: "const epsilon = params.epsilon ?? LAYER_NORM_EPSILON;", explanation: "`??` keeps an explicit ε; only an absent one falls back to the default." },
    { snippet: "layer-norm", line: 'assertLength(params.gamma, "γ", x.columns);', explanation: "γ (and β) need one value per feature." },
    { snippet: "layer-norm", line: "const means = input.map((row) => row.reduce((sum, v) => sum + v, 0) / d);", explanation: "One mean per row: never across rows." },
    { snippet: "layer-norm", line: "const variances = input.map((row, i) => row.reduce((sum, v) => sum + (v - (means[i] ?? 0)) ** 2, 0) / d);", explanation: "Biased variance (÷ d)." },
    { snippet: "layer-norm", line: "const scales = variances.map((variance) => Math.sqrt(variance + epsilon));", explanation: "ε inside the square root, as in PyTorch." },
    { snippet: "layer-norm", line: "row.map((v, j) => ((v - (means[i] ?? 0)) / (scales[i] ?? 1)) * (params.gamma?.[j] ?? 1) + (params.beta?.[j] ?? 0)),", explanation: "γ and β default to 1 and 0 when absent." },
  ],
  sharedCode: [],
  concepts: [
    { name: "reduce for statistics", why: "Sums over a row are folds with a starting value 0." },
    { name: "Default values with ?. and ??", why: "`params.gamma?.[j] ?? 1` reads an optional array safely and defaults per feature." },
    { name: "Returning statistics", why: "`NormResult` includes means, variances and scales so labs can display the working." },
  ],
  complexity: { time: "O(n · d) arithmetic (no matrix products).", auxiliary: "O(n) for the per-token statistics (returned here).", total: "O(n · d + n) returned.", note: "Cheap, but on the critical path of every sub-layer." },
  mistakes: [
    { mistake: "Normalising across tokens (per feature)", consequence: "A token's output depends on the other tokens: batch-norm behaviour." },
    { mistake: "Dividing by d − 1", consequence: "Slightly different numbers from PyTorch's LayerNorm." },
    { mistake: "Forgetting ε", consequence: "A constant row gives 0/0 = NaN." },
  ],
  related: related("layer-norm", "norms", "LayerNorm and RMSNorm"),
  quiz: arrange([
    { question: "LayerNorm's μ is computed over…", options: ["one token's features", "one feature across tokens", "the whole batch", "the sequence"], answer: 0, explanation: "Per token." },
    { question: "Where does ε go?", options: ["Inside the square root, added to σ²", "Added to the output", "Multiplied by γ", "Subtracted from μ"], answer: 0, explanation: "√(σ² + ε)." },
    { question: "With γ = 1 and β = 0 the output has…", options: ["mean 0 and variance ≈ 1", "mean 1", "values in [0, 1]", "the input's scale"], answer: 0, explanation: "Standardised." },
    { question: "Which variance does PyTorch's LayerNorm use?", options: ["Biased (÷ d)", "Unbiased (÷ d − 1)", "None", "Over the batch"], answer: 0, explanation: "Divide by d." },
  ]),
};

const RMS_NORM: Content = {
  id: "rms-norm",
  objectives: ["Implement RMSNorm.", "Contrast it with LayerNorm."],
  concept: [
    "RMSNorm divides each token row by its root mean square √(mean(x²) + ε) and multiplies by γ. There is no mean subtraction and no β. It is cheaper than LayerNorm and is used by LLaMA (ε = 10⁻⁶).",
    "Because the mean is not removed, a shift added to every feature changes RMSNorm's output; for a row whose mean is already 0 the two norms agree up to ε.",
  ],
  connection: "The Learn lesson's RMSNorm section compares both norms on the same token; the lab's normalisation explorer shows RMSNorm beside LayerNorm.",
  formula: { caption: "RMSNorm", expression: "RMSNorm(x)ᵢ = xᵢ / √((1/d) Σ x² + ε) · γᵢ", where: [{ symbol: "ε", meaning: "default 10⁻⁶" }] },
  shapes: [
    ["x / output", "[n × d]", ""],
    ["γ", "[d]", "no β"],
  ],
  diagram: { caption: "RMSNorm can replace LayerNorm in any block.", highlight: ["norm"] },
  worked: [
    { label: "mean(x²)", working: "per token", result: row(RMS.variances) },
    { label: "RMS", working: "√(· + 10⁻⁶)", result: row(RMS.scales) },
    { label: "RMSNorm(x)", working: "", result: matrix(RMS.output) },
    { label: "LayerNorm(x)", working: "for comparison", result: matrix(LN.output) },
  ],
  trace: {
    snippet: "rms-norm",
    caption: "rmsNorm(x) on the worked example",
    steps: [
      { line: "const epsilon = params.epsilon ?? RMS_NORM_EPSILON;", title: "ε", note: "10⁻⁶ by default.", tensors: [], values: [{ label: "ε", value: "1e-6" }] },
      { line: "const variances = input.map((row) => row.reduce((sum, v) => sum + v * v, 0) / d);", title: "mean(x²)", note: "No centring.", tensors: [tt("x", X)], values: [{ label: "mean(x²)", value: row(RMS.variances) }] },
      { line: "const scales = variances.map((meanSquare) => Math.sqrt(meanSquare + epsilon));", title: "RMS", note: "√(mean(x²) + ε).", tensors: [], values: [{ label: "RMS", value: row(RMS.scales) }] },
      { line: "const output = input.map((row, i) => row.map((v, j) => (v / (scales[i] ?? 1)) * (params.gamma?.[j] ?? 1)));", title: "Divide and scale", note: "t₀ keeps all four values positive.", tensors: [tt("RMSNorm(x)", RMS.output)] },
    ],
  },
  interpretation: "t₁ has mean 0, so its RMSNorm and LayerNorm rows agree; t₀ does not.",
  code: [{ snippet: "rms-norm", caption: "rmsNorm" }],
  walkthrough: [
    { snippet: "rms-norm", line: "const epsilon = params.epsilon ?? RMS_NORM_EPSILON;", explanation: "A different default from LayerNorm's." },
    { snippet: "rms-norm", line: "const variances = input.map((row) => row.reduce((sum, v) => sum + v * v, 0) / d);", explanation: "Squares of the raw values: no mean subtracted." },
    { snippet: "rms-norm", line: "const scales = variances.map((meanSquare) => Math.sqrt(meanSquare + epsilon));", explanation: "The root mean square." },
    { snippet: "rms-norm", line: "const output = input.map((row, i) => row.map((v, j) => (v / (scales[i] ?? 1)) * (params.gamma?.[j] ?? 1)));", explanation: "Only γ, no β." },
    { snippet: "rms-norm", line: "return { output, means: input.map(() => 0), variances, scales, epsilon };", explanation: "The same result shape as LayerNorm; means are reported as 0." },
  ],
  sharedCode: [{ snippet: "layer-norm", caption: "layerNorm, for comparison" }],
  concepts: [
    { name: "One result type for two functions", why: "Both norms return `NormResult`, so blocks and labs treat them alike." },
    { name: "Discriminated unions", why: "`NormLayer` picks LayerNorm or RMSNorm by `kind`; `applyNorm` switches on it." },
    { name: "Defaults per function", why: "Each norm keeps the ε its reference implementation uses." },
  ],
  complexity: { time: "O(n · d).", auxiliary: "O(n) for the statistics (returned).", total: "O(n · d + n).", note: "One pass fewer than LayerNorm: no mean." },
  mistakes: [
    { mistake: "Subtracting the mean", consequence: "That is LayerNorm's standard deviation, not the RMS." },
    { mistake: "Forgetting the square root", consequence: "The output scale depends on the input's magnitude." },
    { mistake: "Adding a β", consequence: "Not RMSNorm; also extra parameters a checkpoint does not have." },
  ],
  related: related("rms-norm", "norms", "LayerNorm and RMSNorm"),
  quiz: arrange([
    { question: "RMSNorm divides by…", options: ["√(mean(x²) + ε)", "the standard deviation", "the maximum", "d"], answer: 0, explanation: "The root mean square." },
    { question: "Which learned parameters does RMSNorm have?", options: ["γ only", "γ and β", "β only", "None"], answer: 0, explanation: "No shift." },
    { question: "For a row with mean 0, RMSNorm and LayerNorm…", options: ["agree up to ε", "differ by a sign", "differ by the mean", "are undefined"], answer: 0, explanation: "With μ = 0, σ² = mean(x²)." },
    { question: "Which model family uses RMSNorm?", options: ["LLaMA", "The original Transformer", "BERT", "GPT-2"], answer: 0, explanation: "Pre-norm with RMSNorm." },
  ]),
};

const PRE_LN: Content = {
  id: "pre-ln",
  objectives: ["Implement a Pre-LN block.", "Keep the residual stream unnormalised.", "Record every intermediate result."],
  concept: [
    "A Pre-LN block normalises each sub-layer's input and adds the sub-layer's output to the unnormalised stream: h = x + MHA(Norm₁(x)), y = h + FFN(Norm₂(h)). The residual path from input to output contains no normalisation.",
    "`transformerBlock` validates the input width, copies the input, then calls `applyNorm`, `multiHeadAttention` (Module 05), `addResidual` and `applyFeedForward` in that order, keeping every intermediate result.",
  ],
  connection: "The Learn lesson's Pre-LN section shows the stages; the lab's Pre-LN versus Post-LN explorer computes both arrangements on the same weights.",
  formula: { caption: "Pre-LN", expression: "h = x + MHA(Norm₁(x))\ny = h + FFN(Norm₂(h))", where: [{ symbol: "Norm", meaning: "LayerNorm or RMSNorm" }] },
  shapes: [
    ["x, h, y", "[n × d_model]", ""],
    ["norm1, norm2", "NormResult", "recorded"],
    ["attention", "MultiHeadResult", "Module 05"],
  ],
  diagram: { caption: "A block assembles every earlier lesson.", highlight: ["norm", "residual", "ffn", "block"] },
  worked: [
    { label: "Norm₁(x) (t₀)", working: "LayerNorm", result: row(PRE.norm1?.output[0] ?? []) },
    { label: "h (t₀)", working: "x + MHA", result: row(PRE.hidden[0] ?? []) },
    { label: "y (t₀)", working: "h + FFN(Norm₂(h))", result: row(PRE.output[0] ?? []) },
    { label: "width 3", working: "d_model = 4", result: errorText(() => transformerBlock([[1, 2, 3]], PARAMS, "pre")) },
  ],
  trace: {
    snippet: "transformer-block",
    caption: "transformerBlock(x, params, \"pre\") on the worked example",
    steps: [
      { line: "const rows = input.map((row) => [...row]);", title: "Copy the input", note: "The caller's matrix is never modified.", tensors: [tt("x", X)] },
      { line: "const norm1 = applyNorm(rows, params.norm1);", title: "Norm₁(x)", note: "Normalise the sub-layer's input.", tensors: [tt("Norm₁(x)", PRE.norm1?.output ?? [])] },
      { line: "const attention = attend(norm1.output);", title: "Attention", note: "Module 05's multiHeadAttention, two heads.", tensors: [tt("MHA", PRE.attention.output)] },
      { line: "const hidden = addResidual(rows, attention.output);", title: "h = x + MHA", note: "Added to the UNnormalised x.", tensors: [tt("h", PRE.hidden)] },
      { line: "const ffn = applyFeedForward(norm2.output, params.ffn);", title: "FFN(Norm₂(h))", note: "½ · Norm₂(h) with these weights.", tensors: [tt("FFN", PRE.ffn.output)] },
      { line: "const output = addResidual(hidden, ffn.output);", title: "y = h + FFN", note: "The block's output.", tensors: [tt("y", PRE.output)] },
    ],
  },
  interpretation: "The stream x → h → y is never normalised inside the block; that is what keeps gradients flowing in deep stacks.",
  code: [
    { snippet: "block-types", caption: "NormLayer, FeedForwardLayer, TransformerBlockParams, TransformerBlockResult" },
    { snippet: "transformer-block", caption: "transformerBlock" },
  ],
  walkthrough: [
    { snippet: "transformer-block", line: "if (x.columns !== params.attention.config.dModel) {", explanation: "The input width must be d_model before any work." },
    { snippet: "transformer-block", line: 'if (arrangement === "pre") {', explanation: "One function, two arrangements." },
    { snippet: "transformer-block", line: "const norm1 = applyNorm(rows, params.norm1);", explanation: "`applyNorm` switches on the norm's `kind`." },
    { snippet: "transformer-block", line: "const hidden = addResidual(rows, attention.output);", explanation: "First residual." },
    { snippet: "transformer-block", line: "const norm2 = applyNorm(hidden, params.norm2);", explanation: "A separate norm with its own γ, β." },
    { snippet: "transformer-block", line: "const output = addResidual(hidden, ffn.output);", explanation: "Second residual." },
  ],
  sharedCode: [{ snippet: "apply-norm", caption: "applyNorm, applyFeedForward" }],
  concepts: [
    { name: "Discriminated unions", why: "`params.ffn.kind` decides standard or SwiGLU; TypeScript only allows the matching weights." },
    { name: "Closures", why: "`attend` captures the attention weights and options once, so both arrangements call it the same way." },
    { name: "Result objects with nulls", why: "Fields that do not apply to an arrangement are null, so one type records both." },
  ],
  complexity: { time: "Attention O(n·d² + n²·d) plus FFN O(n·d·d_ff).", auxiliary: "O(n·d_ff + h·n²) for the recorded intermediates.", total: "The same plus the [n × d] output.", note: "Recording intermediates costs memory a production kernel would not spend." },
  mistakes: [
    { mistake: "Adding to LN(x) instead of x", consequence: "The residual stream is re-normalised at every block." },
    { mistake: "Forgetting the second residual", consequence: "The FFN replaces h." },
    { mistake: "Sharing one norm for both sub-layers", consequence: "One set of γ, β instead of two: not the trained model." },
  ],
  related: related("pre-ln", "pre-post", "Pre-LN versus Post-LN"),
  quiz: arrange([
    { question: "In Pre-LN, what does attention read?", options: ["Norm₁(x)", "x", "h", "y"], answer: 0, explanation: "Normalise first." },
    { question: "In Pre-LN, h = …", options: ["x + MHA(Norm₁(x))", "Norm₁(x + MHA(x))", "MHA(x)", "Norm₁(x)"], answer: 0, explanation: "The residual adds to x." },
    { question: "Is y normalised in Pre-LN?", options: ["No", "Yes", "Only with RMSNorm", "Only with GELU"], answer: 0, explanation: "Hence the final norm of a stack." },
    { question: "Which module provides the attention?", options: ["Module 05 multiHeadAttention", "A copy written here", "PyTorch", "None"], answer: 0, explanation: "Reused, not re-implemented." },
  ]),
};

const POST_LN: Content = {
  id: "post-ln",
  objectives: ["Implement a Post-LN block.", "Compare its output with Pre-LN on the same weights."],
  concept: [
    "The original Transformer normalises after each residual addition: h = Norm₁(x + MHA(x)), y = Norm₂(h + FFN(h)). Every block output is normalised.",
    "Deep Post-LN stacks are harder to train (Xiong et al., 2020) because the norms sit on the residual path; for inference both arrangements are simple compositions of the same functions.",
  ],
  connection: "The Learn lesson's Post-LN section and the lab's Pre-LN versus Post-LN explorer compare the two.",
  formula: { caption: "Post-LN", expression: "h = Norm₁(x + MHA(x))\ny = Norm₂(h + FFN(h))", where: [{ symbol: "Norm", meaning: "applied after the addition" }] },
  shapes: [
    ["x, h, y", "[n × d_model]", ""],
    ["residual1, residual2", "[n × d_model]", "the sums before normalising"],
  ],
  diagram: { caption: "Same functions, different order.", highlight: ["norm", "residual", "block"] },
  worked: [
    { label: "x + MHA(x) (t₀)", working: "", result: row(POST.residual1[0] ?? []) },
    { label: "h (t₀)", working: "Norm₁(·)", result: row(POST.hidden[0] ?? []) },
    { label: "y (t₀)", working: "Norm₂(h + FFN(h))", result: row(POST.output[0] ?? []) },
    { label: "y Pre-LN (t₀)", working: "same weights", result: row(PRE.output[0] ?? []) },
  ],
  trace: {
    snippet: "transformer-block",
    caption: "transformerBlock(x, params, \"post\")",
    steps: [
      { line: "const attention = attend(rows);", title: "Attention reads x", note: "No normalisation first.", tensors: [tt("MHA(x)", POST.attention.output)] },
      { line: "const residual1 = addResidual(rows, attention.output);", title: "x + MHA(x)", note: "", tensors: [tt("x + MHA", POST.residual1)] },
      { line: "const postNorm1 = applyNorm(residual1, params.norm1);", title: "Normalise the sum", note: "h has mean 0 per token.", tensors: [tt("h", POST.hidden)] },
      { line: "const ffn = applyFeedForward(hidden, params.ffn);", title: "FFN(h)", note: "", tensors: [tt("FFN(h)", POST.ffn.output)] },
      { line: "const postNorm2 = applyNorm(residual2, params.norm2);", title: "y = Norm₂(h + FFN(h))", note: "Normalised output.", tensors: [tt("y", POST.output)] },
    ],
  },
  interpretation: "Post-LN outputs have mean 0 per token; Pre-LN outputs keep the stream's scale.",
  code: [{ snippet: "transformer-block", caption: "transformerBlock (Post-LN branch)" }],
  walkthrough: [
    { snippet: "transformer-block", line: "const attention = attend(rows);", explanation: "Attention reads x directly." },
    { snippet: "transformer-block", line: "const residual1 = addResidual(rows, attention.output);", explanation: "The sum is recorded before normalising." },
    { snippet: "transformer-block", line: "const postNorm1 = applyNorm(residual1, params.norm1);", explanation: "Normalise after the addition." },
    { snippet: "transformer-block", line: "const ffn = applyFeedForward(hidden, params.ffn);", explanation: "The FFN reads the normalised h." },
    { snippet: "transformer-block", line: "const residual2 = addResidual(hidden, ffn.output);", explanation: "Second sum." },
    { snippet: "transformer-block", line: "const postNorm2 = applyNorm(residual2, params.norm2);", explanation: "The block ends with a normalisation." },
  ],
  sharedCode: [{ snippet: "apply-norm", caption: "applyNorm, applyFeedForward" }],
  concepts: [
    { name: "One function, two paths", why: "An `if` on the arrangement keeps both orders next to each other, so their difference is visible." },
    { name: "Recording sums", why: "`residual1` and `residual2` are kept so the lab can show the value before normalisation." },
    { name: "Union types for strings", why: "`Arrangement = \"pre\" | \"post\"` rejects any other string at compile time." },
  ],
  complexity: { time: "The same as Pre-LN.", auxiliary: "O(n·d_ff + h·n²).", total: "Plus the [n × d] output.", note: "Pre-LN and Post-LN cost the same; they differ in training behaviour." },
  mistakes: [
    { mistake: "Normalising the sub-layer input (that is Pre-LN)", consequence: "A different model." },
    { mistake: "Skipping the first norm", consequence: "The FFN reads an unnormalised h." },
    { mistake: "Adding a final norm after a Post-LN stack", consequence: "Normalising twice; harmless but not the original model." },
  ],
  related: related("post-ln", "pre-post", "Pre-LN versus Post-LN"),
  quiz: arrange([
    { question: "Post-LN: h = …", options: ["Norm₁(x + MHA(x))", "x + MHA(Norm₁(x))", "MHA(x)", "x"], answer: 0, explanation: "Normalise the sum." },
    { question: "Which arrangement did the original Transformer use?", options: ["Post-LN", "Pre-LN", "Neither", "Both"], answer: 0, explanation: "Vaswani et al. (2017)." },
    { question: "Post-LN block outputs per token have…", options: ["mean 0 (LayerNorm, β = 0)", "the input's mean", "mean 1", "no structure"], answer: 0, explanation: "They end with LayerNorm." },
    { question: "Do Pre-LN and Post-LN cost different amounts at inference?", options: ["No", "Yes, Post-LN is twice as expensive", "Yes, Pre-LN is cheaper", "Only with SwiGLU"], answer: 0, explanation: "Same operations, different order." },
  ]),
};

const STACKING: Content = {
  id: "stacking",
  objectives: ["Implement a stack of blocks with an optional final norm.", "Check the block count before computing."],
  concept: [
    "A stack applies blocks one after another; block i reads block i − 1's output. Because every block maps [n × d_model] to [n × d_model], any number fits. Pre-LN stacks end with one final normalisation.",
    "`transformerStack` checks the count (1 to 12 here), loops over the blocks with a `stream` variable, and records every block's result.",
  ],
  connection: "The Learn lesson's stacking section shows the residual stream through several blocks; the lab's block-stack explorer runs 1–6 blocks.",
  formula: { caption: "A stack of L blocks", expression: "x₀ = x;   xₗ = Block_l(xₗ₋₁);   output = Norm(x_L)  (Pre-LN)", where: [{ symbol: "L", meaning: "the number of blocks" }] },
  shapes: [
    ["input / output", "[n × d_model]", ""],
    ["blocks", "TransformerBlockResult[]", "one per block"],
  ],
  diagram: { caption: "Blocks chained, then the final norm.", highlight: ["block", "stack"] },
  worked: [
    { label: "after block 1 (t₀)", working: "", result: row(STACK.blocks[0]?.output[0] ?? []) },
    { label: "after block 3 (t₀)", working: "", result: row(STACK.blocks[2]?.output[0] ?? []) },
    { label: "final LayerNorm (t₀)", working: "", result: row(STACK.output[0] ?? []) },
    { label: "13 blocks", working: "limit 12", result: errorText(() => transformerStack(X, Array.from({ length: 13 }, () => PARAMS), "pre")) },
  ],
  trace: {
    snippet: "transformer-stack",
    caption: "transformerStack(x, [p, p, p], \"pre\", {}, LayerNorm)",
    steps: [
      { line: "if (blocks.length < 1 || blocks.length > MAX_BLOCKS) {", title: "Check the count", note: "3 blocks: fine.", tensors: [] },
      ...STACK.blocks.map((b, i) => ({ line: "const result = transformerBlock(stream, params, arrangement, options);", title: `Block ${i + 1}`, note: `Reads ${i === 0 ? "x" : `block ${i}'s output`}.`, tensors: [tt(`after block ${i + 1}`, b.output)] })),
      { line: "const norm = finalNorm ? applyNorm(stream, finalNorm) : null;", title: "Final norm", note: "Pre-LN stacks end normalised.", tensors: [tt("output", STACK.output)] },
    ],
  },
  interpretation: "The Pre-LN stream grows with each block's update; the final norm brings it back to unit scale.",
  code: [{ snippet: "transformer-stack", caption: "transformerStack" }],
  walkthrough: [
    { snippet: "transformer-stack", line: "if (blocks.length < 1 || blocks.length > MAX_BLOCKS) {", explanation: "Checked before any block runs." },
    { snippet: "transformer-stack", line: "for (const params of blocks) {", explanation: "Blocks in order; each has its own weights." },
    { snippet: "transformer-stack", line: "const result = transformerBlock(stream, params, arrangement, options);", explanation: "The same function for every block." },
    { snippet: "transformer-stack", line: "results.push(result);", explanation: "Every block's intermediates are kept." },
    { snippet: "transformer-stack", line: "stream = result.output;", explanation: "The next block reads this output." },
    { snippet: "transformer-stack", line: "const norm = finalNorm ? applyNorm(stream, finalNorm) : null;", explanation: "Optional final normalisation." },
  ],
  sharedCode: [{ snippet: "transformer-block", caption: "transformerBlock" }],
  concepts: [
    { name: "Loops with a running value", why: "`stream` holds the current output; a loop is the clearest way to apply an ordered list of blocks." },
    { name: "Readonly arrays", why: "`blocks: readonly TransformerBlockParams[]` promises the function will not modify the caller's list." },
    { name: "Optional trailing parameters", why: "`finalNorm?` keeps Post-LN calls short." },
  ],
  complexity: { time: "L × one block.", auxiliary: "L blocks' intermediates (recorded).", total: "Plus the output.", note: "Real inference keeps only the current stream (and, for decoders, the KV cache)." },
  mistakes: [
    { mistake: "Feeding x to every block", consequence: "Only the last block matters." },
    { mistake: "Normalising after every Pre-LN block", consequence: "Changes every later block's input." },
    { mistake: "Sharing one parameter set across blocks unintentionally", consequence: "A different (weight-tied) model." },
  ],
  related: related("stacking", "block", "complete block stack"),
  quiz: arrange([
    { question: "Block 2 reads…", options: ["block 1's output", "x", "the final norm", "block 3's output"], answer: 0, explanation: "Sequential." },
    { question: "Why add a final norm after a Pre-LN stack?", options: ["The stream is never normalised inside the blocks", "To mix tokens", "To add positions", "It is required by attention"], answer: 0, explanation: "Unit scale for the output head." },
    { question: "How many blocks does GPT-2 small have?", options: ["12", "6", "32", "1"], answer: 0, explanation: "12 layers." },
    { question: "What limits this library's stacks?", options: ["MAX_BLOCKS = 12", "Nothing", "d_model", "The browser"], answer: 0, explanation: "An educational limit, checked first." },
  ]),
};

const COST: Content = {
  id: "cost",
  objectives: ["Count a block's parameters.", "Count multiplications and see where they go.", "Estimate a stack's parameter memory."],
  concept: [
    "Parameters: attention 4·d² (+ 4d biases), a standard FFN 2·d·d_ff (+ d_ff + d), SwiGLU 3·d·d_ff, and two norms (2d each for LayerNorm, d for RMSNorm).",
    "Multiplications: attention from Module 05's cost model, FFN n·d·d_ff × 2 (or × 3). These are estimates of multiplications, not measured time.",
  ],
  connection: "The Learn lesson's cost section charts parameters and multiplications; the lab's block-stack explorer reports both.",
  formula: { caption: "Per block", expression: "params = 4d² + 4d + 2·d·d_ff + d_ff + d + 4d\nFFN mults = 2 · n · d · d_ff", where: [{ symbol: "d", meaning: "d_model" }] },
  shapes: [
    ["BlockConfig", "{ dModel, heads, dFf, ffn, norm, bias? }", ""],
    ["counts", "numbers", "exact integers"],
  ],
  diagram: { caption: "Counting every stage.", highlight: ["cost"] },
  worked: [
    { label: "GPT-2 small block", working: "attention + FFN + norms", result: `${GPT2.attention.toLocaleString("en-US")} + ${GPT2.ffn.toLocaleString("en-US")} + ${GPT2.norms.toLocaleString("en-US")} = ${GPT2.total.toLocaleString("en-US")}` },
    { label: "FFN share", working: "", result: `${Math.round((GPT2.ffn / GPT2.total) * 100)}%` },
    { label: "multiplications, n = 128", working: "d 768", result: blockCost(128, { dModel: 768, heads: 12, dFf: 3072, ffn: "standard", norm: "layer" }).totalMultiplications.toLocaleString("en-US") },
    { label: "heads that do not divide", working: "d 10, h 3", result: errorText(() => blockParameterCount({ dModel: 10, heads: 3, dFf: 40, ffn: "standard", norm: "layer" })) },
  ],
  trace: {
    snippet: "block-parameter-count",
    caption: "blockParameterCount(GPT-2 small)",
    steps: [
      { line: "const bias = config.bias !== false;", title: "Biases on by default", note: "As in GPT-2.", tensors: [] },
      { line: "const attention = multiHeadParameterCount({ dModel: d, heads }, { bias }).total;", title: "Attention", note: "Module 05's count.", tensors: [], values: [{ label: "attention", value: GPT2.attention.toLocaleString("en-US") }] },
      { line: 'const ffn = config.ffn === "swiglu" ? 3 * d * dFf : 2 * d * dFf + (bias ? dFf + d : 0);', title: "FFN", note: "Two matrices and two biases.", tensors: [], values: [{ label: "FFN", value: GPT2.ffn.toLocaleString("en-US") }] },
      { line: 'const norms = 2 * (config.norm === "layer" ? 2 * d : d);', title: "Norms", note: "γ and β for each of two LayerNorms.", tensors: [], values: [{ label: "norms", value: GPT2.norms.toLocaleString("en-US") }] },
      { line: "return { attention, ffn, norms, total: safe(attention + ffn + norms) };", title: "Total", note: "Checked to be an exact integer.", tensors: [], values: [{ label: "total", value: GPT2.total.toLocaleString("en-US") }] },
    ],
  },
  interpretation: "7,087,872 per block × 12 blocks ≈ 85 M of GPT-2 small's 124 M parameters; the rest are embeddings.",
  code: [
    { snippet: "block-config", caption: "BlockConfig and result types" },
    { snippet: "block-parameter-count", caption: "blockParameterCount" },
    { snippet: "block-cost", caption: "blockCost" },
  ],
  walkthrough: [
    { snippet: "block-parameter-count", line: "const bias = config.bias !== false;", explanation: "Absent means true." },
    { snippet: "block-parameter-count", line: "const attention = multiHeadParameterCount({ dModel: d, heads }, { bias }).total;", explanation: "Reuse, not re-derivation." },
    { snippet: "block-parameter-count", line: 'const ffn = config.ffn === "swiglu" ? 3 * d * dFf : 2 * d * dFf + (bias ? dFf + d : 0);', explanation: "SwiGLU has three matrices and no biases." },
    { snippet: "block-parameter-count", line: 'const norms = 2 * (config.norm === "layer" ? 2 * d : d);', explanation: "Two norms per block." },
    { snippet: "block-cost", line: 'const ffnMultiplications = safe(sequenceLength * d * dFf * (config.ffn === "swiglu" ? 3 : 2));', explanation: "Linear in n." },
    { snippet: "block-cost", line: "return { attentionMultiplications, ffnMultiplications, totalMultiplications, ffnShare: ffnMultiplications / totalMultiplications };", explanation: "The FFN's share shows which part dominates." },
  ],
  sharedCode: [{ snippet: "stack-estimate", caption: "stackEstimate" }],
  concepts: [
    { name: "Number.isSafeInteger", why: "Counts above 2⁵³ cannot be exact; `safe` refuses them." },
    { name: "Configuration objects", why: "One `BlockConfig` describes a block for every count." },
    { name: "Formulas as code", why: "Each count is one readable line matching the formula." },
  ],
  complexity: { time: "O(1).", auxiliary: "O(1).", total: "O(1).", note: "Counting never builds a matrix, so full-size models can be described." },
  mistakes: [
    { mistake: "Forgetting the norms", consequence: "A few thousand parameters short per block." },
    { mistake: "Counting SwiGLU as two matrices", consequence: "A third of the FFN missing." },
    { mistake: "Reading multiplication counts as runtime", consequence: "Memory traffic and kernels decide real speed." },
  ],
  related: related("cost", "block", "complete block stack"),
  quiz: arrange([
    { question: "Attention weights in a block (no biases)?", options: ["4·d²", "2·d²", "d²", "8·d²"], answer: 0, explanation: "Wq, Wk, Wv, W_O." },
    { question: "Standard FFN weights with d_ff = 4d?", options: ["8·d²", "4·d²", "2·d²", "12·d²"], answer: 0, explanation: "2 · d · 4d." },
    { question: "Which part dominates multiplications for long sequences?", options: ["Attention's n² terms", "The FFN", "The norms", "The residuals"], answer: 0, explanation: "Quadratic in n." },
    { question: "LayerNorm parameters per norm?", options: ["2d", "d", "d²", "0"], answer: 0, explanation: "γ and β." },
  ]),
};

const EDGE_CASES: Content = {
  id: "edge-cases",
  objectives: ["Keep norms and activations finite at extreme inputs.", "Test with tolerances and properties.", "Run blocks in inference mode."],
  concept: [
    "Normalisation divides by a standard deviation: ε prevents 0/0 for constant rows, and subtracting the mean first keeps large offsets from swamping small differences. Activations use a stable sigmoid and an erf whose tails are exact.",
    "Tests compare with a tolerance, check refusals by their `problem` code, and check properties: rows are independent in LayerNorm, Post-LN outputs have mean 0, inputs are never modified, and dropout is the identity at inference.",
  ],
  connection: "The lab's normalisation explorer has constant-row and shifted presets; the Learn lesson's dropout section explains inference mode.",
  formula: { caption: "Safe normalisation", expression: "LN(x) = (x − μ) / √(σ² + ε)      ε > 0", where: [{ symbol: "ε", meaning: "never 0" }] },
  shapes: [["row", "[d]", ""]],
  diagram: { caption: "Edge cases touch every stage.", highlight: ["activation", "norm", "block"] },
  worked: [
    { label: "constant row", working: "[7, 7, 7]", result: row(layerNorm([[7, 7, 7]]).output[0] ?? []) },
    { label: "large offset", working: "[1e6, 1e6 + 1]", result: row(layerNorm([[1e6, 1e6 + 1]]).output[0] ?? []) },
    { label: "silu(−1000)", working: "stable sigmoid", result: num(silu(-1000) === 0 ? 0 : silu(-1000)) },
    { label: "ε = 0", working: "", result: errorText(() => layerNorm([[1, 2]], { epsilon: 0 })) },
    { label: "Infinity input", working: "", result: errorText(() => layerNorm([[Infinity, 0]])) },
  ],
  trace: {
    snippet: "dropout",
    caption: "dropout in inference mode",
    steps: [
      { line: 'if (!Number.isFinite(rate) || rate < 0 || rate >= 1) throw new AttentionError("invalid-scale", `The dropout rate must be in [0, 1), not ${rate}.`);', title: "Check the rate", note: "p = 1 would divide by 0.", tensors: [] },
      { line: "if (!training || rate === 0) return input.map((row) => [...row]);", title: "Inference: identity", note: "A copy of the input, unchanged.", tensors: [tt("x", X), tt("dropout(x)", X)] },
      { line: "return input.map((row, i) => row.map((v, j) => (keep(i, j) ? v / (1 - rate) : 0)));", title: "Training only", note: "Survivors scaled by 1/(1 − p).", tensors: [] },
    ],
  },
  interpretation: "Every refusal names its problem; every accepted input gives finite numbers.",
  code: [
    { snippet: "dropout", caption: "dropout" },
    { snippet: "layer-norm", caption: "layerNorm (ε handling)" },
  ],
  walkthrough: [
    { snippet: "dropout", line: "if (!training || rate === 0) return input.map((row) => [...row]);", explanation: "Inference returns a copy: deterministic." },
    { snippet: "dropout", line: "return input.map((row, i) => row.map((v, j) => (keep(i, j) ? v / (1 - rate) : 0)));", explanation: "Inverted dropout keeps the expected value." },
    { snippet: "layer-norm", line: "const scales = variances.map((variance) => Math.sqrt(variance + epsilon));", explanation: "ε makes the divisor at least √ε." },
    { snippet: "layer-norm", line: "const means = input.map((row) => row.reduce((sum, v) => sum + v, 0) / d);", explanation: "Centring first keeps [1e6, 1e6 + 1] accurate." },
    { snippet: "activations", line: "if (x >= 0) return 1 / (1 + Math.exp(-x));", explanation: "No overflow for large |x|." },
  ],
  sharedCode: [{ snippet: "erf", caption: "erf" }],
  concepts: [
    { name: "IEEE-754 doubles", why: "Overflow becomes Infinity and 0/0 becomes NaN; the code is written so neither appears in a result." },
    { name: "Tolerances", why: "Tests compare with 1e-12 or 1e-9 rather than ===." },
    { name: "Callbacks for randomness", why: "`keep(i, j)` lets tests and labs pass a seeded mask, so training-mode dropout is reproducible." },
  ],
  complexity: { time: "O(n · d) for norms and dropout.", auxiliary: "O(n).", total: "O(n · d).", note: "Safety costs nothing measurable." },
  mistakes: [
    { mistake: "ε = 0", consequence: "NaN for constant rows." },
    { mistake: "Dropout left on at inference", consequence: "Random, scaled outputs." },
    { mistake: "=== on floats in tests", consequence: "Spurious failures." },
  ],
  related: related("dropout", "norms", "LayerNorm and RMSNorm"),
  quiz: arrange([
    { question: "LayerNorm of [7, 7, 7] with ε > 0 is…", options: ["[0, 0, 0]", "NaN", "[1, 1, 1]", "[7, 7, 7]"], answer: 0, explanation: "0 / √ε." },
    { question: "Dropout at inference…", options: ["is the identity", "zeroes half the values", "doubles the values", "is undefined"], answer: 0, explanation: "Switched off." },
    { question: "Why is the sigmoid written with two formulas?", options: ["To avoid overflow for large |x|", "For speed", "For GELU", "It is not"], answer: 0, explanation: "Exponents stay ≤ 0." },
    { question: "Which tolerance do these tests use for floats?", options: ["A small absolute difference", "Exact equality", "None", "10%"], answer: 0, explanation: "Rounding depends on order." },
  ]),
};

export const TB_LESSON_CONTENT: readonly Content[] = [LINEAR, ACTIVATIONS, FFN_LESSON, SWIGLU, RESIDUAL, LAYER_NORM, RMS_NORM, PRE_LN, POST_LN, STACKING, COST, EDGE_CASES];
