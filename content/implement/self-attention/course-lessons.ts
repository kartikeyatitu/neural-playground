/**
 * Written content for the Self-Attention Implement lessons. Code is not written here: lessons name
 * snippets of the real source, and worked examples are computed by lib/attention when this module
 * loads. Inline `code` in text renders as code.
 */
import { aggregateValues, valueContributions, weightedSum } from "../../../lib/attention/aggregation";
import { attentionCost } from "../../../lib/attention/complexity";
import { AttentionError } from "../../../lib/attention/errors";
import { combineMasks, createCausalMask, createPaddingMask, findFullyMaskedRows, maskToBias } from "../../../lib/attention/masks";
import { matrixMultiply, transposeMatrix } from "../../../lib/attention/matrix";
import { createQueryKeyValue, linearProjection } from "../../../lib/attention/projection";
import { scaledDotProductAttention } from "../../../lib/attention/scaled-dot-product";
import { calculateAttentionScores, defaultAttentionScale, scaleAttentionScores } from "../../../lib/attention/scores";
import { addPositions, selfAttention, selfAttentionWithPositions } from "../../../lib/attention/self-attention";
import { softmax, softmaxWorking } from "../../../lib/attention/softmax";
import { assertMatrix } from "../../../lib/attention/validate";
import type { CourseLessonId } from "../../../lib/attention-course/registry";
import { flags, matrix, num, row, shape } from "../../../lib/attention-course/runtime";
import type { FlowStep, FormulaSymbol, TensorData } from "../../lessons/types";
import { EXAMPLE_TOKENS, EXAMPLE_WEIGHTS, EXAMPLE_X } from "../../self-attention/example-data";
import type { QuizQuestion } from "../types";

export interface WorkedRow {
  label: string;
  working: string;
  result: string;
}

/** A diagram, table or set of matrices shown with a lesson. */
export type LessonFigure =
  | { kind: "flow"; caption: string; steps: readonly FlowStep[]; note?: string }
  | { kind: "table"; caption: string; columns: readonly string[]; rows: readonly (readonly string[])[] }
  | { kind: "tensors"; caption: string; tensors: readonly TensorData[]; note?: string };

export interface SelfAttentionLessonContent {
  id: CourseLessonId;
  objectives: readonly string[];
  concept: readonly string[];
  formula?: { caption: string; expression: string; where: readonly FormulaSymbol[] };
  /** Every input and output of the lesson's function with its shape: [name, shape, meaning]. */
  shapes: readonly (readonly [string, string, string])[];
  worked: readonly WorkedRow[];
  figures?: readonly LessonFigure[];
  interpretation: string;
  code: readonly { snippet: string; caption: string }[];
  /** Lines of the code above worth reading closely; each `line` appears verbatim in its snippet. */
  keyLines: readonly { snippet: string; line: string; explanation: string }[];
  sharedCode: readonly { snippet: string; caption: string }[];
  mistakes: readonly { mistake: string; why: string }[];
  /** Links to the matching Learn section and Experiment explorer; unavailable ones are hidden. */
  related: readonly { label: string; href: string }[];
  quiz: readonly QuizQuestion[];
}

const LEARN = "/learn/self-attention";
const EXPERIMENT = "/learn/self-attention/experiment";

/** What a refused call reports, e.g. “shape-mismatch: …”. */
const errorText = (run: () => unknown): string => {
  try {
    run();
    return "accepted";
  } catch (error) {
    return error instanceof AttentionError ? `${error.problem}: ${error.message}` : "error";
  }
};

/**
 * Quiz options are written with the correct answer first, which is easy to review. This moves
 * each question's options round by a different amount, so the answer's position varies.
 */
function arrange(questions: readonly QuizQuestion[]): QuizQuestion[] {
  return questions.map((question, i) => {
    const n = question.options.length;
    const shift = (i * 3 + 1) % n;
    return { ...question, options: [...question.options.slice(shift), ...question.options.slice(0, shift)], answer: (question.answer - shift + n) % n };
  });
}

// ── The worked example, computed by lib/attention ───────────────────────────

const TOKENS = [...EXAMPLE_TOKENS];
const cols = (prefix: string, count: number) => Array.from({ length: count }, (_, i) => `${prefix}${i}`);
const tensor = (name: string, values: readonly (readonly number[])[], rowLabels: readonly string[], columnLabels: readonly string[], digits = 2): TensorData => ({ name, rowLabels, columnLabels, values, digits });
const X = EXAMPLE_X;
const W = EXAMPLE_WEIGHTS;
const QKV = createQueryKeyValue(X, W);
const BASE = scaledDotProductAttention(QKV.query, QKV.key, QKV.value);
const CAUSAL = scaledDotProductAttention(QKV.query, QKV.key, QKV.value, { causal: true });
const LEFT_PADDED = scaledDotProductAttention(QKV.query, QKV.key, QKV.value, { causal: true, keyPadding: [false, true, true] });
const KDIMS = cols("c", 4);
const VDIMS = cols("c", 2);
const terms = (a: readonly number[], b: readonly number[]) => a.map((x, k) => `${num(x)}·${x < 0 || (b[k] ?? 0) < 0 ? `(${num(b[k] ?? 0)})` : num(b[k] ?? 0)}`).join(" + ");

// ── Lesson 1 ─────────────────────────────────────────────────────────────────

const DATA_TYPES: SelfAttentionLessonContent = {
  id: "data-types",
  objectives: [
    "Represent vectors and matrices as read-only arrays of rows, and read a shape as [rows × columns].",
    "Name the shapes of X, Q, K, V, the score matrix and the output for one attention head.",
    "Explain this library's mask convention: `true` means “may attend”.",
    "Use a typed error with a machine-readable `problem` to refuse bad input before any calculation.",
  ],
  concept: [
    "A `Vector` is `readonly number[]` and a `Matrix` is `readonly Vector[]`: a list of rows. `matrix[i][j]` is row i, column j, and a matrix of r rows and c columns has shape [r × c]. `readonly` lets the compiler stop a function from changing its caller's arrays; every function here returns new arrays.",
    "Attention moves between a few shapes. X has one row per token: [n × d_model]. Queries and keys have one row per token of width dₖ: [n × dₖ]. Values have width dᵥ, which may differ. Scores and weights have one row per query and one column per key: [n × n]. The output has one row per query of width dᵥ.",
    "TypeScript cannot check at compile time that two arrays have matching lengths, so every function checks at run time: non-empty, rectangular (every row the same length), finite numbers only, within the library's size limits. A refused input throws an `AttentionError` whose `problem` (such as `shape-mismatch` or `non-finite`) the lessons and lab can show.",
  ],
  shapes: [
    ["X", "[n × d_model]", "input rows, one per token"],
    ["Wq, Wk / Wv", "[d_model × dₖ] / [d_model × dᵥ]", "learned projection matrices"],
    ["Q, K / V", "[n × dₖ] / [n × dᵥ]", "queries, keys / values"],
    ["S, A, mask", "[n × n]", "one entry per query–key pair"],
    ["O", "[n × dᵥ]", "one output row per query"],
  ],
  worked: [
    { label: "assertMatrix(X)", working: `X = ${matrix(X)}`, result: (() => { const s = assertMatrix(X, "X"); return `${s.rows} rows × ${s.columns} columns`; })() },
    { label: "Shapes of Q, K, V", working: "createQueryKeyValue(X, W)", result: `${shape(QKV.query)}, ${shape(QKV.key)}, ${shape(QKV.value)}` },
    { label: "A ragged matrix", working: "[[1, 2], [3]]", result: errorText(() => assertMatrix([[1, 2], [3]], "X")) },
    { label: "A NaN entry", working: "[[1, NaN]]", result: errorText(() => assertMatrix([[1, Number.NaN]], "X")) },
    { label: "Mask with nothing blocked", working: "1 query, 2 keys", result: flags(BASE.allowed.slice(0, 1).map((r) => r.slice(0, 2))) },
  ],
  interpretation:
    "The checks run before any arithmetic, so a bad input fails with a precise reason instead of producing NaN several steps later. In JavaScript `1 * undefined` is NaN, and NaN then spreads silently through every sum.",
  code: [
    { snippet: "attention-types", caption: "The types every function shares" },
    { snippet: "attention-error", caption: "One error type with a machine-readable reason" },
    { snippet: "assertMatrixShape", caption: "Shape check: non-empty, rectangular, within limits" },
  ],
  keyLines: [
    { snippet: "attention-types", line: "export type AttentionMask = readonly (readonly boolean[])[];", explanation: "A mask has the shape of the score matrix: one boolean per query–key pair, `true` meaning “may attend”." },
    { snippet: "attention-error", line: "readonly problem: AttentionProblem;", explanation: "Callers branch on this code, not on the human-readable message." },
    { snippet: "assertMatrixShape", line: "if (row.length !== columns) {", explanation: "Every row must match the first: a ragged matrix has no shape." },
    { snippet: "assertMatrixShape", line: "return { rows, columns };", explanation: "The shape is returned, so callers compare sizes without recounting." },
  ],
  sharedCode: [
    { snippet: "assertMatrix", caption: "Shape plus finite values" },
    { snippet: "assertSequenceLength", caption: "1 to 512 positions" },
  ],
  mistakes: [
    { mistake: "Reading the shape from the first row only", why: "[[1, 2], [3]] then looks like [2 × 2]; the hole appears later as NaN." },
    { mistake: "Writing the shape as [columns × rows]", why: "Every later compatibility check depends on [rows × columns] in that order." },
    { mistake: "Assuming `true` in a mask means “blocked”", why: "That is PyTorch MultiheadAttention's convention; this library and PyTorch's scaled_dot_product_attention use `true` = may attend." },
  ],
  related: [
    { label: "Learn: learned projections and shapes", href: `${LEARN}#projections` },
    { label: "Experiment: Q/K/V projections", href: `${EXPERIMENT}#projections` },
  ],
  quiz: arrange([
    { question: "Queries for 6 tokens with dₖ = 8 have which shape?", options: ["[6 × 8]", "[8 × 6]", "[6 × 6]", "[8 × 8]"], answer: 0, explanation: "One row per token, dₖ columns." },
    { question: "In this library, what does `true` in a mask mean?", options: ["This query may attend to this key", "This key is blocked", "This key is padding", "This query is fully masked"], answer: 0, explanation: "`true` = may attend, as in PyTorch's scaled_dot_product_attention (MultiheadAttention uses the opposite)." },
    { question: "Why check shapes at run time?", options: ["TypeScript cannot check array lengths at compile time", "Checks make the code faster", "JavaScript arrays cannot hold numbers", "To round the values"], answer: 0, explanation: "`number[]` says nothing about length, so a too-short row would compile and then produce NaN." },
    { question: "What shape is the score matrix for 4 queries and 4 keys?", options: ["[4 × 4]", "[4 × dₖ]", "[dₖ × dₖ]", "[1 × 4]"], answer: 0, explanation: "One score per query–key pair." },
  ]),
};

// ── Lesson 2 ─────────────────────────────────────────────────────────────────

const RECT = [
  [1, 2, 3],
  [4, 5, 6],
];
const TRANSPOSE: SelfAttentionLessonContent = {
  id: "transpose",
  objectives: [
    "Transpose a matrix so that Aᵀ[j][i] = A[i][j].",
    "Predict the shape: [r × c] becomes [c × r].",
    "Explain why attention needs Kᵀ.",
  ],
  concept: [
    "Transposing swaps rows and columns: row i of A becomes column i of Aᵀ. A rectangular matrix changes shape, [r × c] → [c × r]; a square matrix keeps its shape and its diagonal, and the other entries swap across it.",
    "Attention compares query rows with key rows. Matrix multiplication pairs rows of the left matrix with columns of the right one, so the keys must become columns first: Kᵀ turns [n × dₖ] into [dₖ × n], and then Q·Kᵀ pairs every query with every key.",
  ],
  formula: { caption: "The transpose", expression: "Aᵀ[j][i] = A[i][j]", where: [{ symbol: "A", meaning: "an [r × c] matrix" }, { symbol: "Aᵀ", meaning: "its [c × r] transpose" }] },
  shapes: [
    ["A", "[r × c]", "input"],
    ["Aᵀ", "[c × r]", "output: row j is column j of A"],
  ],
  worked: [
    { label: "A", working: "two rows of three", result: `${shape(RECT)} ${matrix(RECT)}` },
    { label: "Aᵀ", working: "column 0 of A = [1, 4] becomes row 0", result: `${shape(transposeMatrix(RECT))} ${matrix(transposeMatrix(RECT))}` },
    { label: "Kᵀ of the lesson", working: `K = ${matrix(QKV.key)}`, result: `${shape(transposeMatrix(QKV.key))} ${matrix(transposeMatrix(QKV.key))}` },
    { label: "(Aᵀ)ᵀ", working: "transpose twice", result: matrix(transposeMatrix(transposeMatrix(RECT))) },
  ],
  interpretation: "Column t₀ of Kᵀ is key t₀. Transposing changes no number, only where each number sits.",
  code: [{ snippet: "transpose-matrix", caption: "transposeMatrix" }],
  keyLines: [
    { snippet: "transpose-matrix", line: "const { rows, columns } = assertMatrix(matrix, \"The matrix\");", explanation: "The shape is checked and read before the new matrix is built." },
    { snippet: "transpose-matrix", line: "return Array.from({ length: columns }, (_, j) => Array.from({ length: rows }, (_, i) => matrix[i]?.[j] ?? 0));", explanation: "The outer loop runs over columns (the new rows), the inner over rows: entry [j][i] reads A[i][j]." },
  ],
  sharedCode: [{ snippet: "assertMatrix", caption: "The check transposeMatrix calls first" }],
  mistakes: [
    { mistake: "Using the row count for both sizes", why: "Works for square matrices only; a [2 × 3] matrix loses its third column." },
    { mistake: "Copying matrix[i][j] into [i][j]", why: "That copies the matrix instead of transposing it." },
    { mistake: "Transposing Q instead of K", why: "Q·Kᵀ needs keys as columns; Qᵀ·K has shape [dₖ × dₖ] and compares dimensions, not tokens." },
  ],
  related: [{ label: "Learn: matrix multiplication and transpose", href: `${LEARN}#matrix-multiplication` }],
  quiz: arrange([
    { question: "What is the transpose of [[1, 2, 3]]?", options: ["[[1], [2], [3]]", "[[3, 2, 1]]", "[[1, 2, 3]]", "[[1, 2], [3]]"], answer: 0, explanation: "A [1 × 3] row becomes a [3 × 1] column." },
    { question: "K has shape [5 × 8]. What is the shape of Kᵀ?", options: ["[8 × 5]", "[5 × 8]", "[5 × 5]", "[8 × 8]"], answer: 0, explanation: "Rows and columns swap." },
    { question: "Which entries does transposing a square matrix leave in place?", options: ["The diagonal", "The first row", "The first column", "None"], answer: 0, explanation: "Aᵀ[i][i] = A[i][i]." },
    { question: "Why does attention transpose K?", options: ["So that Q·Kᵀ pairs each query row with each key row", "To make the scores positive", "To normalize the keys", "To reverse the token order"], answer: 0, explanation: "Multiplication pairs rows with columns; the keys must become columns." },
  ]),
};

// ── Lesson 3 ─────────────────────────────────────────────────────────────────

const MA = [
  [1, 2, 3],
  [4, 5, 6],
];
const MB = [
  [7, 8],
  [9, 10],
  [11, 12],
];
const MATRIX_MULTIPLY: SelfAttentionLessonContent = {
  id: "matrix-multiply",
  objectives: [
    "Compute an entry of A·B as the dot product of a row of A and a column of B.",
    "Check that the inner sizes match: [r × m] · [m × c] → [r × c].",
    "Explain why A·B and B·A usually differ.",
  ],
  concept: [
    "Entry [i][j] of A·B multiplies row i of A by column j of B number by number and adds the products. A row of A has m numbers, so a column of B must too: the inner sizes must match, and the result has A's rows and B's columns.",
    "Every step of attention is a matrix product: X·W for the projections, Q·Kᵀ for the scores, A·V for the output. Shape errors here are the most common attention bug, so the function refuses mismatched inner sizes with both shapes in the message, and refuses a product that overflows to infinity.",
  ],
  formula: { caption: "One entry of a matrix product", expression: "(A·B)[i][j] = Σₖ A[i][k] · B[k][j]", where: [{ symbol: "k", meaning: "runs over the inner size m" }] },
  shapes: [
    ["A", "[r × m]", "left matrix"],
    ["B", "[m × c]", "right matrix: same m"],
    ["A·B", "[r × c]", "result"],
  ],
  worked: [
    { label: "(A·B)[0][0]", working: terms(MA[0] ?? [], MB.map((r) => r[0] ?? 0)), result: num(matrixMultiply(MA, MB)[0]?.[0] ?? 0) },
    { label: "(A·B)[1][1]", working: terms(MA[1] ?? [], MB.map((r) => r[1] ?? 0)), result: num(matrixMultiply(MA, MB)[1]?.[1] ?? 0) },
    { label: "A·B", working: `${shape(MA)} · ${shape(MB)}`, result: `${shape(matrixMultiply(MA, MB))} ${matrix(matrixMultiply(MA, MB))}` },
    { label: "Q = X·Wq", working: `${shape(X)} · ${shape(W.wq)}`, result: matrix(matrixMultiply(X, W.wq)) },
    { label: "[1 × 3] · [2 × 1]", working: "inner sizes 3 and 2", result: errorText(() => matrixMultiply([[1, 2, 3]], [[1], [2]])) },
  ],
  interpretation: "Read a product's shape before its values: if the inner sizes do not match, no arrangement of the numbers can fix it.",
  code: [{ snippet: "matrix-multiply", caption: "matrixMultiply" }],
  keyLines: [
    { snippet: "matrix-multiply", line: "if (a.columns !== b.rows) {", explanation: "The inner sizes must be equal; the error names both shapes." },
    { snippet: "matrix-multiply", line: "const product = left.map((row) => vectorTimesMatrix(row, right));", explanation: "Each result row is one row of A times the whole of B, computed by the tested vector–matrix helper." },
    { snippet: "matrix-multiply", line: "if (!product.every((row) => row.every(Number.isFinite))) {", explanation: "Large but finite inputs can still overflow; the product is refused rather than returned with ∞ in it." },
  ],
  sharedCode: [{ snippet: "vectorTimesMatrix", caption: "Row vector × matrix, from the Embeddings module" }],
  mistakes: [
    { mistake: "Pairing rows of A with rows of B", why: "That computes A·Bᵀ: the numbers are wrong, and the shapes may still look plausible." },
    { mistake: "Skipping the inner-size check", why: "Missing entries become `undefined`, and `x * undefined` is NaN (or 0 with a `?? 0` fallback), silently." },
    { mistake: "Assuming A·B = B·A", why: "Order matters: swapping the rows of B is different from swapping its columns." },
  ],
  related: [
    { label: "Learn: matrix multiplication", href: `${LEARN}#matrix-multiplication` },
    { label: "Experiment: Q/K/V projections", href: `${EXPERIMENT}#projections` },
  ],
  quiz: arrange([
    { question: "[3 × 4] · [4 × 2] gives which shape?", options: ["[3 × 2]", "[4 × 4]", "[3 × 4]", "Not defined"], answer: 0, explanation: "Outer sizes: A's rows, B's columns." },
    { question: "[2 × 3] · [2 × 3] is…", options: ["Not defined: inner sizes 3 and 2 differ", "[2 × 3]", "[3 × 3]", "[2 × 2]"], answer: 0, explanation: "The second matrix would need 3 rows." },
    { question: "(A·B)[i][j] is…", options: ["Row i of A · column j of B", "Row i of A · row j of B", "Column i of A · column j of B", "A[i][j] × B[i][j]"], answer: 0, explanation: "Row times column, summed." },
    { question: "Why refuse a product that overflows?", options: ["∞ would turn later softmax steps into NaN", "Overflow cannot happen in JavaScript", "To round the result", "Because matrices cannot hold large numbers"], answer: 0, explanation: "∞ − ∞ and ∞ / ∞ are NaN." },
  ]),
};

// ── Lesson 4 ─────────────────────────────────────────────────────────────────

const PX = [
  [1, 2],
  [3, 0],
];
const PW = [
  [1, 0, 2],
  [0, 1, -1],
];
const LINEAR_PROJECTION: SelfAttentionLessonContent = {
  id: "linear-projection",
  objectives: [
    "Project every row of X with the same learned matrix W: X·W.",
    "Add an optional bias b, one value per output column, to every row.",
    "Check that W has one row per input column and b one value per output column.",
  ],
  concept: [
    "A linear projection turns each d_in-number input row into a d_out-number row: x·W. The same W is used for every token, so the projection never mixes tokens; it changes what each token's vector describes.",
    "A bias b of d_out numbers may be added to every row: X·W + b. “Broadcasting” here just means the same b is added to row 0, row 1, and so on. PyTorch's nn.MultiheadAttention adds such biases by default; many recent models leave them out.",
    "W and b are learned: they start random and are adjusted during training. The numbers in these lessons are hand-made so the arithmetic can be followed.",
  ],
  formula: { caption: "A linear projection", expression: "Y = X·W + b", where: [{ symbol: "X", meaning: "[n × d_in]" }, { symbol: "W", meaning: "[d_in × d_out], learned" }, { symbol: "b", meaning: "[d_out], learned, added to every row" }] },
  shapes: [
    ["X", "[n × d_in]", "input rows"],
    ["W", "[d_in × d_out]", "learned weights"],
    ["b", "[d_out]", "optional bias, broadcast over rows"],
    ["Y", "[n × d_out]", "projected rows"],
  ],
  worked: [
    { label: "row 0", working: "[1, 2]·W = 1·[1, 0, 2] + 2·[0, 1, −1]", result: row(linearProjection(PX, PW)[0] ?? []) },
    { label: "row 1", working: "[3, 0]·W = 3·[1, 0, 2]", result: row(linearProjection(PX, PW)[1] ?? []) },
    { label: "with b = [10, 0, −10]", working: "b added to every row", result: matrix(linearProjection(PX, PW, [10, 0, -10])) },
    { label: "b of the wrong length", working: "b = [1]", result: errorText(() => linearProjection(PX, PW, [1])) },
  ],
  interpretation: "Each output column j is a weighted mix of the input columns, with weights from column j of W, plus b[j].",
  code: [{ snippet: "linear-projection", caption: "linearProjection" }],
  keyLines: [
    { snippet: "linear-projection", line: "const projected = matrixMultiply(input, weights);", explanation: "The shape check and the multiplication come from the previous lesson." },
    { snippet: "linear-projection", line: "if (bias.length !== width) {", explanation: "One bias value per output column, never per row." },
    { snippet: "linear-projection", line: "return projected.map((row) => row.map((value, j) => value + (bias[j] ?? 0)));", explanation: "bias[j] is added to column j of every row: the broadcast." },
  ],
  sharedCode: [{ snippet: "assertVector", caption: "The bias check" }],
  mistakes: [
    { mistake: "Adding bias[i] (the row) instead of bias[j] (the column)", why: "A bias belongs to an output feature, not to a token." },
    { mistake: "Multiplying by Wᵀ", why: "Wrong numbers for a square W and a shape error otherwise." },
    { mistake: "Letting a short bias through", why: "The missing entries silently become 0 or NaN." },
  ],
  related: [
    { label: "Learn: learned projections", href: `${LEARN}#projections` },
    { label: "Experiment: Q/K/V projections", href: `${EXPERIMENT}#projections` },
  ],
  quiz: arrange([
    { question: "X is [5 × 8] and W is [8 × 3]. What shape is the bias?", options: ["[3]", "[5]", "[8]", "[5 × 3]"], answer: 0, explanation: "One value per output column." },
    { question: "Does a projection mix information between tokens?", options: ["No: each row is projected on its own with the same W", "Yes: every row sees every other row", "Only when there is a bias", "Only for the first token"], answer: 0, explanation: "Mixing between tokens is attention's job." },
    { question: "Where do the values of W come from?", options: ["Training", "A fixed formula", "The input text", "They are always the identity"], answer: 0, explanation: "They are learned parameters." },
    { question: "What does broadcasting the bias mean here?", options: ["The same b is added to every row", "b is multiplied by every row", "b is added to the first row only", "b replaces the last column"], answer: 0, explanation: "Row 0, row 1, … each get + b." },
  ]),
};

// ── Lesson 5 ─────────────────────────────────────────────────────────────────

const QUERY_KEY_VALUE: SelfAttentionLessonContent = {
  id: "query-key-value",
  objectives: [
    "Build Q = X·Wq, K = X·Wk and V = X·Wv from the same X.",
    "Explain why the three matrices are separate and independent.",
    "Check that queries and keys share dₖ while values may have a different width dᵥ.",
  ],
  concept: [
    "Every token plays three roles. Its query says what it is looking for, its key what it offers for matching, and its value what it passes on when attended to. All three are projections of the same row of X, with three different learned matrices.",
    "If one matrix were shared, queries and keys would be equal and the scores S = QQᵀ would always be symmetric: token a's score for b would equal b's score for a. Separate Wq and Wk allow one-sided matching. Wv is independent of both: it decides what information flows, separately from how the matching is decided.",
    "Queries are compared with keys by dot products, so Wq and Wk must give the same width dₖ. Values are only mixed, so dᵥ is free: the worked example uses dₖ = 4 and dᵥ = 2.",
  ],
  formula: { caption: "Three projections of one input", expression: "Q = X·Wq     K = X·Wk     V = X·Wv", where: [{ symbol: "Wq, Wk", meaning: "[d_model × dₖ]" }, { symbol: "Wv", meaning: "[d_model × dᵥ]" }] },
  shapes: [
    ["X", `[n × d_model] = ${shape(X)}`, "token vectors"],
    ["Q, K", `[n × dₖ] = ${shape(QKV.query)}`, "queries and keys"],
    ["V", `[n × dᵥ] = ${shape(QKV.value)}`, "values"],
  ],
  worked: [
    { label: "q for t₁", working: "X row t₁ = [0, 2, 0], so 2 × row 1 of Wq", result: row(QKV.query[1] ?? []) },
    { label: "k for t₀", working: "X row t₀ = [1, 0, 1]: row 0 + row 2 of Wk", result: row(QKV.key[0] ?? []) },
    { label: "v for t₂", working: "X row t₂ = [1, 1, 0]: row 0 + row 1 of Wv", result: row(QKV.value[2] ?? []) },
    { label: "Wk = Wq instead", working: "keys built with the query matrix", result: `K = Q = ${matrix(createQueryKeyValue(X, { wq: W.wq, wk: W.wq, wv: W.wv }).key)}` },
  ],
  figures: [
    {
      kind: "tensors",
      caption: "Q, K and V of the worked example: same rows of X, three matrices",
      tensors: [tensor("Q", QKV.query, TOKENS, KDIMS, 0), tensor("K", QKV.key, TOKENS, KDIMS, 0), tensor("V", QKV.value, TOKENS, VDIMS, 0)],
      note: "Computed by createQueryKeyValue. Hand-made weights, not trained parameters.",
    },
  ],
  interpretation: "Change any one of Wq, Wk or Wv and only Q, K or V changes. Each matrix has one job.",
  code: [{ snippet: "create-query-key-value", caption: "createQueryKeyValue" }],
  keyLines: [
    { snippet: "create-query-key-value", line: "if (wq.columns !== wk.columns) {", explanation: "Queries and keys must have the same width, or they could not be compared." },
    { snippet: "create-query-key-value", line: "key: linearProjection(input, weights.wk, weights.bk),", explanation: "Keys use their own matrix and bias: never Wq." },
    { snippet: "create-query-key-value", line: "value: linearProjection(input, weights.wv, weights.bv),", explanation: "Values may have any width; nothing compares them." },
  ],
  sharedCode: [{ snippet: "linear-projection", caption: "The projection each line calls" }],
  mistakes: [
    { mistake: "Building keys with Wq", why: "K = Q, so the scores become symmetric and the key projection is lost." },
    { mistake: "Swapping Wk and Wv", why: "Keys get width dᵥ and can no longer be compared with the queries." },
    { mistake: "Requiring dᵥ = dₖ", why: "Only queries and keys are compared; values can be any width." },
  ],
  related: [
    { label: "Learn: Query, Key and Value", href: `${LEARN}#query-key-value` },
    { label: "Experiment: Q/K/V projections", href: `${EXPERIMENT}#projections` },
  ],
  quiz: arrange([
    { question: "Which widths must be equal?", options: ["Queries and keys", "Keys and values", "Queries and values", "All three"], answer: 0, explanation: "Queries are dotted with keys." },
    { question: "What goes wrong if K is built with Wq?", options: ["S = QQᵀ is always symmetric", "The values become zero", "Softmax overflows", "Nothing"], answer: 0, explanation: "Separate Wq and Wk are what allow one-sided matching." },
    { question: "What does Wv control?", options: ["What information a token passes on", "How strongly tokens match", "Which tokens are masked", "The scale factor"], answer: 0, explanation: "Matching is decided by Q and K; V is what gets mixed." },
    { question: "X is [3 × 3], Wv is [3 × 2]. What is the shape of V?", options: ["[3 × 2]", "[2 × 3]", "[3 × 3]", "[2 × 2]"], answer: 0, explanation: "[n × d_model] · [d_model × dᵥ]." },
  ]),
};

// ── Lesson 6 ─────────────────────────────────────────────────────────────────

const ATTENTION_SCORES: SelfAttentionLessonContent = {
  id: "attention-scores",
  objectives: [
    "Compute S = Q·Kᵀ: one dot product per query–key pair.",
    "Read rows as queries and columns as keys.",
    "Recognize that S is usually not symmetric and is not a probability table.",
  ],
  concept: [
    "S[i][j] = qᵢ · kⱼ measures how well query i matches key j: large and positive when the vectors point the same way, negative when they point apart. The score matrix has one row per query and one column per key.",
    "Because queries and keys come from different matrices, S[i][j] and S[j][i] are different pairs and usually different numbers. Scores are raw numbers: they can be negative or large and their rows sum to nothing in particular.",
  ],
  formula: { caption: "Attention scores", expression: "S = Q·Kᵀ     S[i][j] = qᵢ · kⱼ", where: [{ symbol: "Q", meaning: "[n_q × dₖ]" }, { symbol: "Kᵀ", meaning: "[dₖ × n_k]" }, { symbol: "S", meaning: "[n_q × n_k]" }] },
  shapes: [
    ["Q", "[n_q × dₖ]", "queries"],
    ["K", "[n_k × dₖ]", "keys (same dₖ)"],
    ["S", "[n_q × n_k]", "scores; n_q = n_k = n in self-attention"],
  ],
  worked: [
    { label: "S[0][1] = q₀ · k₁", working: terms(QKV.query[0] ?? [], QKV.key[1] ?? []), result: num(BASE.scores[0]?.[1] ?? 0) },
    { label: "S[2][2] = q₂ · k₂", working: terms(QKV.query[2] ?? [], QKV.key[2] ?? []), result: num(BASE.scores[2]?.[2] ?? 0) },
    { label: "S", working: `${shape(QKV.query)} · ${shape(transposeMatrix(QKV.key))}`, result: matrix(calculateAttentionScores(QKV.query, QKV.key)) },
    { label: "S[1][2] vs S[2][1]", working: "q₁ · k₂ and q₂ · k₁", result: `${num(BASE.scores[1]?.[2] ?? 0)} and ${num(BASE.scores[2]?.[1] ?? 0)}: not symmetric` },
  ],
  interpretation: "Each query's largest score is with a different key here, and no row is normalized yet: that is softmax's job.",
  code: [{ snippet: "calculate-attention-scores", caption: "calculateAttentionScores" }],
  keyLines: [
    { snippet: "calculate-attention-scores", line: "if (q.columns !== k.columns) {", explanation: "Same width dₖ, or the dot products are undefined." },
    { snippet: "calculate-attention-scores", line: "return matrixMultiply(query, transposeMatrix(key));", explanation: "The two previous lessons composed: transpose the keys, then multiply." },
  ],
  sharedCode: [{ snippet: "transpose-matrix", caption: "transposeMatrix" }],
  mistakes: [
    { mistake: "Computing K·Qᵀ", why: "The result is transposed: row i holds key i's scores." },
    { mistake: "Comparing queries with themselves", why: "Q·Qᵀ ignores K entirely." },
    { mistake: "Treating scores as probabilities", why: "They can be negative and do not sum to 1." },
  ],
  related: [
    { label: "Learn: attention scores", href: `${LEARN}#attention-scores` },
    { label: "Experiment: attention scores", href: `${EXPERIMENT}#scores` },
  ],
  quiz: arrange([
    { question: "S[2][0] is…", options: ["q₂ · k₀", "q₀ · k₂", "k₂ · k₀", "q₂ · q₀"], answer: 0, explanation: "Row = query, column = key." },
    { question: "When is S guaranteed to be symmetric?", options: ["When keys equal queries", "Always", "Never", "When n = dₖ"], answer: 0, explanation: "Then S = QQᵀ." },
    { question: "2 queries and 5 keys of width 4 give S of shape…", options: ["[2 × 5]", "[5 × 2]", "[4 × 4]", "[2 × 4]"], answer: 0, explanation: "n_q × n_k." },
    { question: "Can a score be negative?", options: ["Yes", "No, scores are probabilities", "Only after scaling", "Only when masked"], answer: 0, explanation: "A dot product is negative when the vectors point apart." },
  ]),
};

// ── Lesson 7 ─────────────────────────────────────────────────────────────────

const SCALING: SelfAttentionLessonContent = {
  id: "scaling",
  objectives: [
    "Multiply every score by the default scale 1/√dₖ.",
    "Accept an explicit multiplier, and refuse one that is not a finite number above 0.",
    "Explain why the scale is a multiplier and why √dₖ is used.",
  ],
  concept: [
    "With dₖ components of mean 0 and variance 1, a dot product has variance dₖ, so typical scores grow like √dₖ. Large scores push softmax towards putting all the weight on one key, where it barely responds to changes. Multiplying by 1/√dₖ brings the spread back to about 1 (Vaswani et al., 2017, §3.2.1).",
    "The library's `scale` is a multiplier on QKᵀ, the same meaning as PyTorch's scaled_dot_product_attention. The default is 1/√dₖ; `scale: 1` gives unscaled scores. A scale of 0 would make every weight equal and a negative one would reverse the ranking, so both are refused. The default and an explicit 1/√dₖ use one code path, so they give identical bits.",
  ],
  formula: { caption: "Scaled scores", expression: "S_scaled = S × scale,   scale = 1/√dₖ by default", where: [{ symbol: "dₖ", meaning: "the width of queries and keys" }] },
  shapes: [
    ["S", "[n × n]", "raw scores"],
    ["scale", "a number", "finite, > 0"],
    ["S × scale", "[n × n]", "scaled scores"],
  ],
  worked: [
    { label: "default scale, dₖ = 4", working: "1/√4", result: num(defaultAttentionScale(4)) },
    { label: "S × ½", working: matrix(BASE.scores), result: matrix(scaleAttentionScores(BASE.scores, 4)) },
    { label: "dₖ = 64", working: "1/√64", result: num(defaultAttentionScale(64)) },
    { label: "scale 0", working: "multiplyScores(S, 0)", result: errorText(() => scaledDotProductAttention(QKV.query, QKV.key, QKV.value, { scale: 0 })) },
  ],
  interpretation: "Scaling keeps every row's order of keys; it only changes how sharp the softmax will be.",
  code: [
    { snippet: "multiply-scores", caption: "multiplyScores: any validated multiplier" },
    { snippet: "scale-attention-scores", caption: "scaleAttentionScores: the default 1/√dₖ" },
  ],
  keyLines: [
    { snippet: "multiply-scores", line: "assertScale(factor);", explanation: "Refuses 0, negatives, NaN and ∞ before anything is multiplied." },
    { snippet: "multiply-scores", line: "assertMatrix(scaled, \"The scaled scores\");", explanation: "A huge score times a large multiplier can overflow; the result is checked too." },
    { snippet: "scale-attention-scores", line: "return multiplyScores(scores, defaultAttentionScale(keyDimension));", explanation: "The default is just the multiplier 1/√dₖ, through the same function." },
  ],
  sharedCode: [{ snippet: "assertScale", caption: "assertScale" }],
  mistakes: [
    { mistake: "Dividing by dₖ instead of √dₖ", why: "Scores shrink far too much as dₖ grows, flattening every row." },
    { mistake: "Using √d_model", why: "The scale depends on the width of the vectors being multiplied: dₖ." },
    { mistake: "Accepting a scale of 0", why: "Every score becomes 0 and every weight equal, silently." },
  ],
  related: [
    { label: "Learn: why divide by √dₖ", href: `${LEARN}#scaling` },
    { label: "Experiment: scaling and softmax", href: `${EXPERIMENT}#softmax` },
  ],
  quiz: arrange([
    { question: "dₖ = 16. What is the default scale?", options: ["0.25", "0.0625", "4", "16"], answer: 0, explanation: "1/√16 = 1/4." },
    { question: "In this library, `scale` is…", options: ["A multiplier on QKᵀ", "A divisor of QKᵀ", "Added to QKᵀ", "Applied after softmax"], answer: 0, explanation: "scaled = S × scale." },
    { question: "Does scaling change which key scores highest in a row?", options: ["No", "Yes, always", "Only for negative scores", "Only when dₖ is large"], answer: 0, explanation: "Multiplying by the same positive number keeps the order." },
    { question: "Why is a negative scale refused?", options: ["It would reverse the ranking of the keys", "Negative numbers cannot be multiplied", "Softmax rejects negative scores", "It is slower"], answer: 0, explanation: "The largest score would become the smallest." },
  ]),
};

// ── Lesson 8 ─────────────────────────────────────────────────────────────────

const WORK0 = softmaxWorking(BASE.scaledScores[0] ?? []);
const SOFTMAX: SelfAttentionLessonContent = {
  id: "softmax",
  objectives: [
    "Compute softmax as exp(x − max) / Σ exp(x − max).",
    "Show the shifted scores, exponentials, total and weights.",
    "Give masked (−∞) entries weight 0, and refuse NaN, +∞, empty rows and rows that are entirely −∞.",
  ],
  concept: [
    "Softmax turns a row of scores into weights that are positive and sum to 1. Exponentiating keeps the order and makes everything positive; dividing by the total normalizes. In attention it runs on each query's row, over the keys.",
    "exp(1000) is ∞ in 64-bit numbers, and ∞/∞ is NaN. Subtracting the row's maximum first changes nothing mathematically, because exp(−max) cancels above and below the division, but it keeps every exponent at most 0: each exponential lies between 0 and 1, the largest is exactly 1, and the total is at least 1.",
    "−∞ is how a masked entry arrives: exp(−∞) = 0. A row that is entirely −∞ would divide 0 by 0, so standalone softmax refuses it; the attention function detects such rows first (lesson 15).",
  ],
  formula: { caption: "Numerically stable softmax", expression: "softmax(x)ᵢ = exp(xᵢ − m) / Σⱼ exp(xⱼ − m),   m = max(x)", where: [{ symbol: "m", meaning: "the largest entry of the row" }] },
  shapes: [
    ["x", "[n_k]", "one query's scores"],
    ["weights", "[n_k]", "non-negative, sum 1"],
  ],
  worked: [
    { label: "scores (t₀, scaled)", working: "row t₀ of S × ½", result: row(BASE.scaledScores[0] ?? []) },
    { label: "x − max", working: `max = ${num(WORK0.max)}`, result: row(WORK0.shifted) },
    { label: "exp(x − max)", working: "each exponent ≤ 0", result: row(WORK0.exponentials) },
    { label: "total", working: "sum of the exponentials", result: num(WORK0.total) },
    { label: "weights", working: "exp / total", result: row(WORK0.weights) },
    { label: "softmax([1000, 999])", working: "naive exp gives ∞ / ∞", result: row(softmax([1000, 999])) },
    { label: "softmax([−∞, −∞])", working: "0 / 0", result: errorText(() => softmax([-Infinity, -Infinity])) },
  ],
  interpretation: "Softmax only normalizes: which key matters was decided by the scores.",
  code: [{ snippet: "softmax-working", caption: "softmaxWorking: every step kept for display" }],
  keyLines: [
    { snippet: "softmax-working", line: "if (Number.isNaN(value) || value === Infinity) {", explanation: "NaN and +∞ are never valid scores; −∞ is allowed as a masked entry." },
    { snippet: "softmax-working", line: "if (max === -Infinity) {", explanation: "Every entry is −∞: refuse rather than return 0/0 = NaN." },
    { snippet: "softmax-working", line: "const shifted = values.map((value) => value - max);", explanation: "The stability step: every exponent becomes ≤ 0." },
    { snippet: "softmax-working", line: "return { max, shifted, exponentials, total, weights: exponentials.map((value) => value / total) };", explanation: "Every intermediate value is returned, so the lesson and lab can show the working." },
  ],
  sharedCode: [],
  mistakes: [
    { mistake: "Exponentiating the raw scores", why: "Large scores overflow to ∞ and the weights become NaN." },
    { mistake: "Not checking for an all −∞ row", why: "max is −∞, x − max is NaN, and NaN weights flow into the output." },
    { mistake: "Normalizing columns instead of rows", why: "Each query's weights would no longer sum to 1." },
  ],
  related: [
    { label: "Learn: understanding softmax", href: `${LEARN}#softmax` },
    { label: "Experiment: scaling and softmax", href: `${EXPERIMENT}#softmax` },
  ],
  quiz: arrange([
    { question: "What does subtracting the maximum change mathematically?", options: ["Nothing", "The order of the weights", "Their sum", "The largest weight becomes 1"], answer: 0, explanation: "exp(−max) cancels." },
    { question: "softmax([1, −∞, 1]) is…", options: ["[0.5, 0, 0.5]", "[1/3, 1/3, 1/3]", "NaN", "An error"], answer: 0, explanation: "The masked entry gets exp(−∞) = 0." },
    { question: "Why refuse an all −∞ row?", options: ["Its softmax is 0/0, undefined", "−∞ is never allowed", "It would overflow", "It is too short"], answer: 0, explanation: "Every exponential is 0." },
    { question: "After the shift, the largest exponential is…", options: ["Exactly 1", "0", "∞", "The total"], answer: 0, explanation: "exp(max − max) = exp(0)." },
  ]),
};

// ── Lesson 9 ─────────────────────────────────────────────────────────────────

const CAUSAL_MASK: SelfAttentionLessonContent = {
  id: "causal-mask",
  objectives: [
    "Build the causal mask allowed[i][j] = j ≤ i.",
    "Make sure each token may attend to itself and earlier tokens, never later ones.",
    "Apply a mask as S + M: blocked scores become −∞ before softmax.",
  ],
  concept: [
    "A model that generates text predicts each token from the ones before it, but during training it sees whole sequences at once. The causal mask stops query i from attending to keys after i. The diagonal is allowed: a token may always attend to itself, so no row of a causal mask is empty.",
    "A mask enters the formula as an additive matrix M: 0 where allowed, −∞ where blocked. Because it is applied before softmax, blocked keys get weight exactly 0 and the remaining weights are renormalized to sum to 1. Encoders use no causal mask: their attention is bidirectional.",
  ],
  formula: { caption: "The causal mask", expression: "allowed[i][j] = (j ≤ i)     M[i][j] = 0 if allowed, −∞ if not", where: [{ symbol: "i", meaning: "query position" }, { symbol: "j", meaning: "key position" }] },
  shapes: [
    ["allowed", "[n × n]", "booleans, true = may attend"],
    ["M", "[n × n]", "0 or −∞"],
  ],
  worked: [
    { label: "createCausalMask(3)", working: "j ≤ i", result: flags(createCausalMask(3)) },
    { label: "M", working: "maskToBias", result: matrix(maskToBias(createCausalMask(3))) },
    { label: "masked scores", working: "S × ½ + M", result: matrix(CAUSAL.maskedScores) },
    { label: "weights", working: "softmax of each row", result: matrix(CAUSAL.weights) },
  ],
  interpretation: "Query t₀ can only see itself, so its weight on itself is 1 and its output is exactly its own value.",
  code: [
    { snippet: "create-causal-mask", caption: "createCausalMask" },
    { snippet: "apply-attention-mask", caption: "applyAttentionMask: S + M" },
  ],
  keyLines: [
    { snippet: "create-causal-mask", line: "return Array.from({ length: sequenceLength }, (_, i) => Array.from({ length: sequenceLength }, (_, j) => j <= i));", explanation: "`<=`, not `<`: the diagonal (the token itself) is allowed." },
    { snippet: "apply-attention-mask", line: "return scores.map((row, i) => row.map((score, j) => (allowed[i]?.[j] ? score : -Infinity)));", explanation: "Allowed scores pass through unchanged; blocked ones become −∞." },
  ],
  sharedCode: [{ snippet: "assertMask", caption: "The mask's shape and values are checked" }],
  mistakes: [
    { mistake: "Using j < i", why: "The diagonal is blocked and query 0 can attend to nothing." },
    { mistake: "Using j ≥ i", why: "That is the upper triangle: exactly the future the mask must hide." },
    { mistake: "Zeroing weights after softmax", why: "The remaining weights no longer sum to 1." },
  ],
  related: [
    { label: "Learn: causal masking", href: `${LEARN}#causal-masking` },
    { label: "Experiment: masks", href: `${EXPERIMENT}#masks` },
  ],
  quiz: arrange([
    { question: "With a causal mask, query 2 may attend to…", options: ["Keys 0, 1 and 2", "Keys 0 and 1", "Keys 2 onwards", "Every key"], answer: 0, explanation: "j ≤ i." },
    { question: "How many cells are allowed in a 4 × 4 causal mask?", options: ["10", "16", "6", "4"], answer: 0, explanation: "1 + 2 + 3 + 4." },
    { question: "Why mask before softmax?", options: ["So the remaining weights still sum to 1", "Because softmax cannot see booleans", "To save time", "So the diagonal is 1"], answer: 0, explanation: "exp(−∞) = 0 and the division renormalizes." },
    { question: "Which attention is bidirectional?", options: ["Encoder self-attention", "Decoder self-attention", "Every masked attention", "None"], answer: 0, explanation: "Encoders use no causal mask." },
  ]),
};

// ── Lesson 10 ────────────────────────────────────────────────────────────────

const LEFT_MASK = combineMasks(createCausalMask(3), createPaddingMask([false, true, true], 3));
const PADDING_MASK: SelfAttentionLessonContent = {
  id: "padding-mask",
  objectives: [
    "Build a key padding mask from one flag per key (true = real token).",
    "Combine masks with AND, and resolve the options into the one mask applied.",
    "Find fully masked rows before softmax.",
  ],
  concept: [
    "Sequences in a batch are padded to the same length. A padding key must never give information to anyone, so its column is blocked for every query: allowed[i][j] = keyPadding[j]. A padded query still gets a row; its output is computed and ignored downstream.",
    "This library's convention is `true` = real token / may attend. PyTorch's nn.MultiheadAttention uses the opposite in key_padding_mask (True = ignored), so a mask must always be read with its convention.",
    "Several masks combine with AND: a key is allowed only if every mask allows it. Combining left padding with a causal mask can leave a row with no allowed key at all, a fully masked row, which must be found before softmax.",
  ],
  shapes: [
    ["keyPadding", "[n_k]", "true = real token"],
    ["padding mask", "[n_q × n_k]", "the flags repeated for every query"],
    ["applied mask", "[n_q × n_k]", "AND of every mask"],
  ],
  worked: [
    { label: "createPaddingMask([true, true, false], 3)", working: "key 2 is padding", result: flags(createPaddingMask([true, true, false], 3)) },
    { label: "causal AND left padding", working: "createCausalMask(3), keyPadding [false, true, true]", result: flags(LEFT_MASK) },
    { label: "findFullyMaskedRows", working: "rows with no ✓", result: `[${findFullyMaskedRows(LEFT_MASK).join(", ")}]` },
  ],
  interpretation: "Query 0 may only see key 0 (causal), and key 0 is padding: nothing is left. Lesson 15 shows what attention does with that row.",
  code: [
    { snippet: "create-padding-mask", caption: "createPaddingMask" },
    { snippet: "combine-masks", caption: "combineMasks" },
    { snippet: "resolve-mask", caption: "resolveAttentionMask: the options into one mask" },
  ],
  keyLines: [
    { snippet: "create-padding-mask", line: "return Array.from({ length: queryCount }, () => [...keyPadding]);", explanation: "The same key pattern for every query: padding is about keys." },
    { snippet: "combine-masks", line: "return first.map((row, i) => row.map((entry, j) => entry && rest.every((mask) => mask[i]?.[j] === true)));", explanation: "AND: every mask must allow the key." },
    { snippet: "resolve-mask", line: "if (queryCount !== keyCount) {", explanation: "A causal mask only makes sense when queries and keys are the same positions." },
  ],
  sharedCode: [{ snippet: "assertMask", caption: "assertMask" }],
  mistakes: [
    { mistake: "Combining with OR", why: "A padding key becomes visible whenever the causal mask allows it." },
    { mistake: "Reading the query's flag instead of the key's", why: "Real queries would still see padding keys." },
    { mistake: "Passing a PyTorch key_padding_mask unchanged", why: "Its True means “ignore”: the opposite of this library." },
  ],
  related: [
    { label: "Learn: padding masks", href: `${LEARN}#padding-masking` },
    { label: "Experiment: masks", href: `${EXPERIMENT}#masks` },
  ],
  quiz: arrange([
    { question: "keyPadding = [true, false] means…", options: ["Key 1 is padding", "Key 0 is padding", "Both are padding", "Query 1 is blocked"], answer: 0, explanation: "true = real token." },
    { question: "How are two masks combined?", options: ["AND", "OR", "XOR", "The last one wins"], answer: 0, explanation: "A key must be allowed by both." },
    { question: "Which combination can produce a fully masked row?", options: ["Left padding with a causal mask", "A causal mask alone", "No mask", "Right padding alone"], answer: 0, explanation: "Query 0 sees only key 0, which is padding." },
    { question: "Does a padded query get an output row?", options: ["Yes, computed and ignored downstream", "No, it is removed", "Only with a causal mask", "Only when n = 1"], answer: 0, explanation: "Padding masks keys, not queries." },
  ]),
};

// ── Lesson 11 ────────────────────────────────────────────────────────────────

const W_ROW = [0.5, 0.25, 0.25];
const WEIGHTED_SUM: SelfAttentionLessonContent = {
  id: "weighted-sum",
  objectives: [
    "Compute one query's output as Σⱼ wⱼ · vⱼ, and all outputs as O = A·V.",
    "Show each contribution wⱼ · vⱼ.",
    "Explain why a valid row's output lies within the range of the values.",
  ],
  concept: [
    "Each output is a mix of the value rows: query i takes A[i][j] of value j. Because a row of weights is non-negative and sums to 1, the output is a weighted average: every number lies between the smallest and largest number in that column of V.",
    "Doing this for every query is exactly the matrix product A·V: [n × n] · [n × dᵥ] → [n × dᵥ]. A fully masked row has all-zero weights, and its output is all zeros.",
  ],
  formula: { caption: "Weighted sum of values", expression: "oᵢ = Σⱼ A[i][j] · vⱼ     O = A·V", where: [{ symbol: "vⱼ", meaning: "value row j, dᵥ numbers" }] },
  shapes: [
    ["A", "[n × n]", "weights"],
    ["V", "[n × dᵥ]", "values"],
    ["O", "[n × dᵥ]", "outputs"],
  ],
  worked: [
    ...valueContributions(W_ROW, QKV.value).map((c, j) => ({ label: `w${j} · v${j}`, working: `${num(W_ROW[j] ?? 0)} · ${row(QKV.value[j] ?? [])}`, result: row(c) })),
    { label: "output", working: "sum of the contributions", result: row(weightedSum(W_ROW, QKV.value)) },
    { label: "O = A·V (lesson)", working: `${shape(BASE.weights)} · ${shape(QKV.value)}`, result: matrix(aggregateValues(BASE.weights, QKV.value)) },
  ],
  interpretation: "Half of v₀ and a quarter of each other value: the output [1.5, 2.75] sits inside [0, 4] × [2, 3].",
  code: [
    { snippet: "weighted-sum", caption: "weightedSum: one query" },
    { snippet: "aggregate-values", caption: "aggregateValues: every query" },
  ],
  keyLines: [
    { snippet: "weighted-sum", line: "return Array.from({ length: width }, (_, c) => values.reduce((sum, row, j) => sum + (weights[j] ?? 0) * (row[c] ?? 0), 0));", explanation: "For each output column c: weight j times value row j, summed over j." },
    { snippet: "aggregate-values", line: "return weights.map((row) => weightedSum(row, values));", explanation: "O = A·V, one query at a time." },
  ],
  sharedCode: [],
  mistakes: [
    { mistake: "Indexing the weight by the column (weights[c])", why: "The weight belongs to value row j." },
    { mistake: "Averaging the values without the weights", why: "Every query gets the same output." },
    { mistake: "Mixing the keys instead of the values", why: "Keys are for matching; values carry the information." },
  ],
  related: [
    { label: "Learn: weighted aggregation", href: `${LEARN}#weighted-values` },
    { label: "Experiment: heatmap and output", href: `${EXPERIMENT}#heatmap` },
  ],
  quiz: arrange([
    { question: "Weights [0, 1, 0] give which output?", options: ["v₁", "v₀ + v₂", "The average of the values", "Zero"], answer: 0, explanation: "All weight on value 1." },
    { question: "A is [4 × 4] and V is [4 × 3]. O has shape…", options: ["[4 × 3]", "[3 × 4]", "[4 × 4]", "[3 × 3]"], answer: 0, explanation: "[n × dᵥ]." },
    { question: "Why does a valid output stay within the values' range?", options: ["Its weights are non-negative and sum to 1", "Values are clipped", "Softmax rounds them", "It does not"], answer: 0, explanation: "A weighted average cannot leave the range." },
    { question: "What is the output of a fully masked row?", options: ["All zeros", "NaN", "The average value", "The first value"], answer: 0, explanation: "Its weights are all 0." },
  ]),
};

// ── Lesson 12 ────────────────────────────────────────────────────────────────

const SCALED_DOT_PRODUCT: SelfAttentionLessonContent = {
  id: "scaled-dot-product",
  objectives: [
    "Compose scores, scaling, masking, softmax and aggregation into scaledDotProductAttention.",
    "State the shape after every step.",
    "Keep this function separate from self-attention: it takes Q, K and V as given.",
  ],
  concept: [
    "Scaled dot-product attention is softmax(Q·Kᵀ × scale + M)·V (Vaswani et al., 2017, Equation 1). The function checks every shape first, resolves the options into one mask, then runs the steps of lessons 6 to 11 in order and returns every intermediate matrix.",
    "It does not know where Q, K and V came from. In self-attention they are projections of the same X (next lesson); in cross-attention the keys and values come from another sequence, so n_q may differ from n_k.",
  ],
  formula: { caption: "Scaled dot-product attention", expression: "Attention(Q, K, V) = softmax(Q·Kᵀ × scale + M) · V", where: [{ symbol: "scale", meaning: "1/√dₖ by default" }, { symbol: "M", meaning: "0 where allowed, −∞ where blocked" }] },
  shapes: [
    ["Q / K / V", "[n_q × dₖ] / [n_k × dₖ] / [n_k × dᵥ]", "inputs"],
    ["S, scaled, masked, A", "[n_q × n_k]", "one per query–key pair"],
    ["O", "[n_q × dᵥ]", "output"],
  ],
  worked: [
    { label: "S", working: "Q·Kᵀ", result: matrix(BASE.scores) },
    { label: "× scale", working: `scale = ${num(BASE.scale)}`, result: matrix(BASE.scaledScores) },
    { label: "A", working: "softmax per row", result: matrix(BASE.weights) },
    { label: "O", working: "A·V", result: matrix(BASE.output) },
    { label: "causal O", working: "with { causal: true }", result: matrix(CAUSAL.output) },
  ],
  figures: [
    {
      kind: "flow",
      caption: "The steps and their shapes (worked example)",
      steps: [
        { label: "Q, K, V", kind: "data", detail: `${shape(QKV.query)} ${shape(QKV.key)} ${shape(QKV.value)}` },
        { label: "Q·Kᵀ", kind: "process" },
        { label: "S", kind: "data", detail: shape(BASE.scores) },
        { label: "× scale, + M", kind: "process" },
        { label: "masked", kind: "data", detail: shape(BASE.maskedScores) },
        { label: "softmax per row", kind: "process" },
        { label: "A", kind: "data", detail: shape(BASE.weights) },
        { label: "· V", kind: "process" },
        { label: "O", kind: "data", detail: shape(BASE.output) },
      ],
    },
  ],
  interpretation: "Every intermediate is returned, so a test or a lab can inspect any step without recomputing it.",
  code: [{ snippet: "scaled-dot-product-attention", caption: "scaledDotProductAttention" }],
  keyLines: [
    { snippet: "scaled-dot-product-attention", line: "if (v.rows !== k.rows) {", explanation: "One value per key: the weights index keys, and each key needs a value." },
    { snippet: "scaled-dot-product-attention", line: "const scale = options.scale ?? defaultAttentionScale(q.columns);", explanation: "The default multiplier 1/√dₖ unless the caller gives one." },
    { snippet: "scaled-dot-product-attention", line: "const maskedScores = applyAttentionMask(scaledScores, allowed); // + M     [n_q, n_k]", explanation: "Masking comes after scaling and before softmax." },
    { snippet: "scaled-dot-product-attention", line: "const { weights, fullyMaskedRows } = maskedSoftmaxRows(maskedScores, allowed); // A", explanation: "Softmax per row, with fully masked rows handled explicitly." },
  ],
  sharedCode: [
    { snippet: "masked-softmax", caption: "maskedSoftmaxRows" },
    { snippet: "resolve-mask", caption: "resolveAttentionMask" },
  ],
  mistakes: [
    { mistake: "Masking after softmax", why: "The weights no longer sum to 1." },
    { mistake: "Softmax over columns", why: "Each query must be normalized over the keys." },
    { mistake: "Building Q, K and V inside this function", why: "That is self-attention; keeping them separate allows cross-attention too." },
  ],
  related: [
    { label: "Learn: the complete pipeline", href: `${LEARN}#attention-pipeline` },
    { label: "Experiment: complete pipeline", href: `${EXPERIMENT}#pipeline` },
  ],
  quiz: arrange([
    { question: "In which order are the steps applied?", options: ["Scores, scale, mask, softmax, × V", "Softmax, scores, scale, mask, × V", "Scores, softmax, mask, scale, × V", "Mask, softmax, scores, scale, × V"], answer: 0, explanation: "The mask must reach softmax as −∞." },
    { question: "Can n_q differ from n_k?", options: ["Yes, as in cross-attention", "No, never", "Only with a causal mask", "Only when dₖ = dᵥ"], answer: 0, explanation: "Only a causal mask needs them equal." },
    { question: "V must have…", options: ["One row per key", "One row per query", "dₖ columns", "The same shape as Q"], answer: 0, explanation: "Weights index keys." },
    { question: "With no mask, what is M?", options: ["All zeros", "All −∞", "The identity", "Undefined"], answer: 0, explanation: "Nothing is blocked." },
  ]),
};

// ── Lesson 13 ────────────────────────────────────────────────────────────────

const SELF = selfAttention(X, W, { causal: true });
const SELF_ATTENTION: SelfAttentionLessonContent = {
  id: "self-attention",
  objectives: [
    "Implement self-attention as X → Q, K, V → scaled dot-product attention.",
    "Pass masks and projection biases through.",
    "Return every intermediate value, including Q, K and V.",
  ],
  concept: [
    "Self-attention is scaled dot-product attention whose queries, keys and values are all projections of the same input X. The function is two lines: build Q, K and V with createQueryKeyValue, then call scaledDotProductAttention.",
    "Because the pieces are separate, each can be tested on its own, and the same scaledDotProductAttention serves self-attention, cross-attention and, in Module 05, every head of multi-head attention.",
  ],
  formula: { caption: "Self-attention", expression: "SelfAttention(X) = Attention(X·Wq, X·Wk, X·Wv)", where: [{ symbol: "X", meaning: "[n × d_model]" }, { symbol: "output", meaning: "[n × dᵥ]" }] },
  shapes: [
    ["X", "[n × d_model]", "input"],
    ["Q, K, V", "[n × dₖ], [n × dₖ], [n × dᵥ]", "made inside"],
    ["O", "[n × dᵥ]", "output"],
  ],
  worked: [
    { label: "Q, K, V", working: "createQueryKeyValue(X, W)", result: `${shape(SELF.query)} ${shape(SELF.key)} ${shape(SELF.value)}` },
    { label: "causal weights", working: "selfAttention(X, W, { causal: true })", result: matrix(SELF.weights) },
    { label: "causal output", working: "A·V", result: matrix(SELF.output) },
    { label: "with bv = [1, 1]", working: "every value shifted by [1, 1]", result: row(selfAttention(X, { ...W, bv: [1, 1] }, { causal: true }).output[0] ?? []) },
  ],
  interpretation: "A value bias shifts every value row, so every weighted average shifts by exactly the same amount.",
  code: [{ snippet: "self-attention", caption: "selfAttention" }],
  keyLines: [
    { snippet: "self-attention", line: "const qkv = createQueryKeyValue(input, weights);", explanation: "Three projections of the same X." },
    { snippet: "self-attention", line: "return { ...scaledDotProductAttention(qkv.query, qkv.key, qkv.value, options), ...qkv, input: copyRows(input) };", explanation: "Attention on them, plus Q, K, V and a copy of X for inspection." },
  ],
  sharedCode: [{ snippet: "create-query-key-value", caption: "createQueryKeyValue" }],
  mistakes: [
    { mistake: "Mixing X instead of V", why: "The output has the wrong width and the value projection is skipped." },
    { mistake: "Using the queries as keys", why: "Scores become QQᵀ and Wk is never used." },
    { mistake: "Re-implementing softmax and masking here", why: "Two copies drift apart; reuse scaledDotProductAttention." },
  ],
  related: [
    { label: "Learn: the complete pipeline", href: `${LEARN}#attention-pipeline` },
    { label: "Experiment: complete pipeline", href: `${EXPERIMENT}#pipeline` },
  ],
  quiz: arrange([
    { question: "What makes attention “self”-attention?", options: ["Q, K and V come from the same X", "It has no mask", "It uses one head", "Queries equal keys"], answer: 0, explanation: "Same source sequence." },
    { question: "X is [5 × 8], Wv is [8 × 3]. What is the output shape?", options: ["[5 × 3]", "[5 × 8]", "[5 × 5]", "[3 × 5]"], answer: 0, explanation: "[n × dᵥ]." },
    { question: "Why call scaledDotProductAttention instead of copying its steps?", options: ["One tested implementation, reused", "It is faster to copy", "Copies are required by TypeScript", "To change the order of steps"], answer: 0, explanation: "Copies drift." },
    { question: "A value bias b_v adds what to every output row?", options: ["b_v", "Nothing", "b_v times n", "A random amount"], answer: 0, explanation: "Weights sum to 1, so the shift passes straight through." },
  ]),
};

// ── Lesson 14 ────────────────────────────────────────────────────────────────

const SIN = selfAttentionWithPositions(X, W, { method: "sinusoidal" });
const ROPE = selfAttentionWithPositions(X, W, { method: "rope" });
const POSITIONS: SelfAttentionLessonContent = {
  id: "positions",
  objectives: [
    "Add learned or sinusoidal position vectors to X before the projections.",
    "Rotate queries and keys with RoPE after the projections, leaving V unchanged.",
    "Make it impossible to apply position twice.",
  ],
  concept: [
    "Attention alone treats tokens as an unordered set (Module 03). Additive methods add a position vector to each row of X before the projections, so Q, K and V all carry position. RoPE leaves X alone and rotates query i and key j by their positions after the projections, so the scores depend on the offset j − i; values are not rotated.",
    "Applying both would give a sequence position twice, in two different ways. The library takes one `PositionOption`: `addPositions` does nothing for RoPE and `applyRotaryPositions` does nothing for the other methods, so each method acts in exactly one place. RoPE needs an even dₖ, because it rotates pairs.",
  ],
  shapes: [
    ["E", "[n × d_model]", "token embeddings, no position yet"],
    ["P (learned or sinusoidal)", "[n × d_model]", "added: X = E + P"],
    ["rotated Q, K (RoPE)", "[n × dₖ]", "dₖ even; V unchanged"],
  ],
  worked: [
    { label: "sinusoidal: X = E + P", working: "P row 1 = [sin 1, cos 1, sin(10000^(−2/3))]", result: matrix(addPositions(X, { method: "sinusoidal" }).input) },
    { label: "RoPE: X", working: "nothing added", result: matrix(ROPE.input) },
    { label: "RoPE: rotated q₁", working: `q₁ = ${row(QKV.query[1] ?? [])} turned by position 1`, result: row(ROPE.rotatedQuery?.[1] ?? []) },
    { label: "RoPE: V", working: "never rotated", result: matrix(ROPE.value) },
    { label: "outputs: sinusoidal / RoPE", working: "the same tokens, two methods", result: `${row(SIN.output[0] ?? [])} / ${row(ROPE.output[0] ?? [])}` },
  ],
  interpretation: "Position 0 is never rotated, so q₀ and k₀ are unchanged under RoPE.",
  code: [
    { snippet: "add-positions", caption: "addPositions: before the projections" },
    { snippet: "apply-rotary-positions", caption: "applyRotaryPositions: after them" },
    { snippet: "self-attention-with-positions", caption: "selfAttentionWithPositions: one method, applied once" },
  ],
  keyLines: [
    { snippet: "add-positions", line: "return { input: positions ? addPositionalEncodings(embeddings, positions) : copyRows(embeddings), positions };", explanation: "For “none” and “rope” nothing is added to X." },
    { snippet: "apply-rotary-positions", line: "if (position.method !== \"rope\") return null;", explanation: "Only RoPE rotates; other methods were applied to X already." },
    { snippet: "apply-rotary-positions", line: "if (q.columns % 2 !== 0) {", explanation: "Rotations act on pairs of coordinates." },
    { snippet: "self-attention-with-positions", line: "const result = scaledDotProductAttention(rotated?.query ?? qkv.query, rotated?.key ?? qkv.key, qkv.value, options);", explanation: "The values go in unrotated." },
  ],
  sharedCode: [],
  mistakes: [
    { mistake: "Adding sinusoidal vectors and also applying RoPE", why: "Position is applied twice." },
    { mistake: "Rotating V", why: "RoPE acts on the matching (Q and K); rotating V changes what is passed on." },
    { mistake: "Rotating X before projecting", why: "The projections mix the rotated pairs, and scores stop depending only on the offset." },
  ],
  related: [
    { label: "Learn: positional information and attention", href: `${LEARN}#position-and-attention` },
    { label: "Experiment: complete pipeline", href: `${EXPERIMENT}#pipeline` },
  ],
  quiz: arrange([
    { question: "Where do sinusoidal positions enter?", options: ["Added to X before the projections", "Rotating Q and K", "Added to the scores", "Added to the output"], answer: 0, explanation: "X = E + P." },
    { question: "Which vectors does RoPE change?", options: ["Queries and keys", "Values only", "X", "All three"], answer: 0, explanation: "V is left unchanged." },
    { question: "Why must dₖ be even for RoPE?", options: ["It rotates pairs of coordinates", "Softmax needs it", "To halve the scale", "It does not"], answer: 0, explanation: "Each pair is one 2D rotation." },
    { question: "How does the library prevent double application?", options: ["One PositionOption; each helper acts only for its method", "It checks the output", "It rounds the positions", "It cannot"], answer: 0, explanation: "addPositions skips RoPE; applyRotaryPositions skips the rest." },
  ]),
};

// ── Lesson 15 ────────────────────────────────────────────────────────────────

const COST = attentionCost(3, 3, 4, 2);
const EDGE_CASES: SelfAttentionLessonContent = {
  id: "edge-cases",
  objectives: [
    "Handle fully masked rows: zero weights, zero output, a flag; never NaN.",
    "Refuse NaN, ±∞ and bad shapes at the door; compare floating-point results with a tolerance.",
    "Count the multiplications of each step and know the library's limits.",
  ],
  concept: [
    "A row with no allowed key has an undefined softmax (0/0). Exact −∞ arithmetic gives NaN; implementations that use a large negative number such as −1e9 give equal weights instead. This library detects the row before softmax, returns zero weights and a zero output, and sets `fullyMaskedRows[i]`, so callers know the row carries no information.",
    "Floating-point results differ in the last bits depending on the order of operations, so tests compare with a tolerance (1e-9 in these courses) rather than exact equality. Inputs are never modified: every function returns new arrays.",
    "Projections cost n·d_model·(2dₖ + dᵥ) multiplications; scores n²·dₖ and aggregation n²·dᵥ; the attention matrix holds n² numbers. These are simplified multiplication counts, not runtime FLOPs or memory use. The library refuses more than 512 positions or 1024 columns before allocating anything: limits of this educational code, not of Transformers.",
  ],
  shapes: [
    ["fullyMaskedRows", "[n_q]", "true where a row may attend to nothing"],
    ["attention matrix", "n² numbers", "per head and sequence"],
  ],
  worked: [
    { label: "allowed (left padding + causal)", working: "keyPadding [false, true, true], causal", result: flags(LEFT_PADDED.allowed) },
    { label: "weights", working: "row 0 has no allowed key", result: matrix(LEFT_PADDED.weights) },
    { label: "output", working: "row 0 is zero", result: matrix(LEFT_PADDED.output) },
    { label: "fullyMaskedRows", working: "the flag", result: `[${LEFT_PADDED.fullyMaskedRows.join(", ")}]` },
    { label: "attentionCost(3, 3, 4, 2)", working: "projections / scores / aggregation", result: `${COST.projectionMultiplications} / ${COST.scoreMultiplications} / ${COST.aggregationMultiplications}` },
    { label: "−∞ in an input", working: "scaledDotProductAttention([[−∞, 0]], …)", result: errorText(() => scaledDotProductAttention([[-Infinity, 0]], [[1, 0]], [[1]])) },
  ],
  interpretation: "Every failure mode has a name: a fully masked row is a flag, a bad input is an AttentionError, and nothing returns NaN.",
  code: [
    { snippet: "masked-softmax", caption: "maskedSoftmaxRows: fully masked rows handled first" },
    { snippet: "attention-cost", caption: "attentionCost: simplified multiplication counts" },
  ],
  keyLines: [
    { snippet: "masked-softmax", line: "const weights = maskedScores.map((row, i) => (fullyMaskedRows[i] ? row.map(() => 0) : softmax(row)));", explanation: "Fully masked rows never reach softmax." },
    { snippet: "attention-cost", line: "const scoreMultiplications = n * n * dK;", explanation: "Quadratic in n: double the sequence, four times the work." },
    { snippet: "attention-cost", line: "if (!Number.isSafeInteger(totalMultiplications)) {", explanation: "Counts too large to represent exactly are refused." },
  ],
  sharedCode: [{ snippet: "fully-masked-rows", caption: "findFullyMaskedRows" }],
  mistakes: [
    { mistake: "Letting NaN through a fully masked row", why: "NaN spreads to every later layer that touches it." },
    { mistake: "Comparing floats with ===", why: "Mathematically equal results can differ in the last bit." },
    { mistake: "Confusing multiplication counts with runtime", why: "Memory traffic, precision and kernels dominate real speed." },
  ],
  related: [
    { label: "Learn: padding and fully masked rows", href: `${LEARN}#padding-masking` },
    { label: "Learn: complexity", href: `${LEARN}#complexity` },
    { label: "Experiment: masks", href: `${EXPERIMENT}#masks` },
  ],
  quiz: arrange([
    { question: "What does this library return for a fully masked row?", options: ["Zero weights, zero output and a flag", "NaN", "Equal weights", "An error for the sequence"], answer: 0, explanation: "A documented convention." },
    { question: "If n doubles, the score multiplications…", options: ["Quadruple", "Double", "Stay the same", "Halve"], answer: 0, explanation: "n²·dₖ." },
    { question: "Why compare results with a tolerance?", options: ["Floating-point rounding depends on the order of operations", "To hide bugs", "Because NaN equals NaN", "Tolerances are faster"], answer: 0, explanation: "Exact equality fails on harmless rounding." },
    { question: "Where may −∞ appear?", options: ["Only in masked cells, put there by the mask", "Anywhere in the inputs", "In the output", "Nowhere"], answer: 0, explanation: "Inputs must be finite." },
  ]),
};

/** The lessons with content, in course order. */
export const COURSE_LESSON_CONTENT: readonly SelfAttentionLessonContent[] = [
  DATA_TYPES,
  TRANSPOSE,
  MATRIX_MULTIPLY,
  LINEAR_PROJECTION,
  QUERY_KEY_VALUE,
  ATTENTION_SCORES,
  SCALING,
  SOFTMAX,
  CAUSAL_MASK,
  PADDING_MASK,
  WEIGHTED_SUM,
  SCALED_DOT_PRODUCT,
  SELF_ATTENTION,
  POSITIONS,
  EDGE_CASES,
];
