/**
 * Written content for the Multi-Head Attention Implement lessons. Code is not written here: lessons
 * name snippets of the real source, and every worked example and code trace is computed by
 * lib/attention when this module loads. Inline `code` in text renders as code.
 */
import { AttentionError } from "../../../lib/attention/errors";
import { combineMasks, createCausalMask, createPaddingMask } from "../../../lib/attention/masks";
import { concatenateHeads, headWeights, multiHeadAttention, resolveMultiHeadConfig, splitHeads, validateMultiHeadConfig } from "../../../lib/attention/multi-head";
import { multiHeadAttentionCost, multiHeadMemoryEstimate, multiHeadParameterCount } from "../../../lib/attention/multi-head-cost";
import { linearProjection } from "../../../lib/attention/projection";
import { softmaxWorking } from "../../../lib/attention/softmax";
import { matrix, num, row } from "../../../lib/attention-course/runtime";
import type { MultiHeadCourseLessonId } from "../../../lib/multi-head-course/registry";
import type { FormulaSymbol, TensorData } from "../../lessons/types";
import { MULTI_HEAD_CONFIG, MULTI_HEAD_TOKENS, MULTI_HEAD_WEIGHTS, MULTI_HEAD_X } from "../../multi-head-attention/example-data";
import type { QuizQuestion } from "../types";

// ── Types ──────────────────────────────────────────────────────────────────────

export interface WorkedRow {
  label: string;
  working: string;
  result: string;
}

/** One matrix in a code trace, with what to highlight (the same options as the Learn figures' tensors). */
export interface TraceTensor {
  tensor: TensorData;
  /** Columns per head: tints the column blocks in head colours. */
  groupWidth?: number;
  /** The head this tensor belongs to (tints it in that head's colour). */
  headOffset?: number;
  /** With groupWidth: dims every column block except this head's. */
  focusHead?: number;
  highlightRow?: number;
  highlightColumn?: number;
  highlightCell?: readonly [number, number];
}

/** One step of a code trace: the line that runs, what it does, and the data it touches. */
export interface TraceStep {
  /** Appears verbatim in one line of the trace's snippet (checked by a test). */
  line: string;
  title: string;
  note: string;
  tensors: readonly TraceTensor[];
  /** Scalars and short vectors at this step, e.g. “width = 4”. */
  values?: readonly { label: string; value: string }[];
}

export interface CodeTrace {
  snippet: string;
  caption: string;
  steps: readonly TraceStep[];
}

/** Stages of the layer, used by the architecture diagram to highlight a lesson's place. */
export type LayerStage = "config" | "positions" | "project" | "split" | "rope" | "attention" | "mask" | "concat" | "output" | "cost";

export interface MultiHeadLessonContent {
  id: MultiHeadCourseLessonId;
  objectives: readonly string[];
  concept: readonly string[];
  /** How this lesson connects to the Learn lesson and the Experiment lab. */
  connection: string;
  formula: { caption: string; expression: string; where: readonly FormulaSymbol[] };
  /** Every input and output of the lesson's function with its shape: [name, shape, meaning]. */
  shapes: readonly (readonly [string, string, string])[];
  diagram: { caption: string; highlight: readonly LayerStage[] };
  worked: readonly WorkedRow[];
  trace: CodeTrace;
  interpretation: string;
  code: readonly { snippet: string; caption: string }[];
  /** A line-by-line walkthrough; each `line` appears verbatim in its snippet. */
  walkthrough: readonly { snippet: string; line: string; explanation: string }[];
  sharedCode: readonly { snippet: string; caption: string }[];
  /** The JavaScript and TypeScript the code relies on, and why it is used. */
  concepts: readonly { name: string; why: string }[];
  complexity: { time: string; auxiliary: string; total: string; note: string };
  mistakes: readonly { mistake: string; consequence: string }[];
  /** Links to the matching Learn section and Experiment explorer; unavailable ones are hidden. */
  related: readonly { label: string; href: string }[];
  quiz: readonly QuizQuestion[];
}

const LEARN = "/learn/multi-head-attention";
const EXPERIMENT = "/learn/multi-head-attention/experiment";

/** Quiz options are written with the answer first; this rotates each question by a different amount. */
function arrange(questions: readonly QuizQuestion[]): QuizQuestion[] {
  return questions.map((question, i) => {
    const n = question.options.length;
    const shift = (i * 3 + 1) % n;
    return { ...question, options: [...question.options.slice(shift), ...question.options.slice(0, shift)], answer: (question.answer - shift + n) % n };
  });
}

/** What a refused call reports, e.g. “invalid-heads: …”. */
const errorText = (run: () => unknown): string => {
  try {
    run();
    return "accepted";
  } catch (error) {
    return error instanceof AttentionError ? `${error.problem}: ${error.message}` : "error";
  }
};

// ── The worked example, computed by lib/attention ───────────────────────────────

const X = MULTI_HEAD_X;
const W = MULTI_HEAD_WEIGHTS;
const CONFIG = MULTI_HEAD_CONFIG;
const TOKENS = [...MULTI_HEAD_TOKENS];
const cols = (prefix: string, count: number, start = 0) => Array.from({ length: count }, (_, i) => `${prefix}${start + i}`);
const tensor = (name: string, values: readonly (readonly number[])[], rowLabels: readonly string[], columnLabels: readonly string[], digits = 2): TensorData => ({ name, values, rowLabels, columnLabels, digits });
const D8 = cols("d", 8);
const C8 = cols("c", 8);
const RESULT = multiHeadAttention(X, W, CONFIG);
const CAUSAL = multiHeadAttention(X, W, CONFIG, { causal: true });
const MASKED = multiHeadAttention(X, W, CONFIG, { causal: true, keyPadding: [false, true, true] });
const ROPE = multiHeadAttention(X, W, CONFIG, { position: { method: "rope" } });
const SINUSOIDAL = multiHeadAttention(X, W, CONFIG, { position: { method: "sinusoidal" } });
const head = (result: typeof RESULT, h: number) => {
  const found = result.heads[h];
  if (!found) throw new Error(`The worked example has no head ${h}`);
  return found;
};
const H1 = head(RESULT, 0);
const H2 = head(RESULT, 1);
const PACKED = RESULT.projected;
const SPLIT_K = splitHeads(PACKED.key, 2);
const HEAD_W = [headWeights(W, CONFIG, 0), headWeights(W, CONFIG, 1)];
const BIAS = [0.5, 0, 0, 0, 0, 0, 0, -0.5];
const MASKED_BIAS = multiHeadAttention(X, { ...W, bo: BIAS }, CONFIG, { causal: true, keyPadding: [false, true, true] });
const terms = (a: readonly number[], b: readonly number[]) => a.map((x, k) => `${num(x)}·${num(b[k] ?? 0)}`).join(" + ");
const column = (m: readonly (readonly number[])[], j: number) => m.map((r) => r[j] ?? 0);

// ── Lesson 1: configuration ─────────────────────────────────────────────────────

const CONFIGURATION: MultiHeadLessonContent = {
  id: "configuration",
  objectives: [
    "Describe a multi-head layer with `MultiHeadConfig`: d_model and h, and optionally d_k and d_v per head.",
    "Resolve the default widths d_k = d_v = d_model / h, and explain when explicit widths are needed.",
    "Separate what is mathematically valid (`resolveMultiHeadConfig`) from what this library can build (`validateMultiHeadConfig`).",
    "Validate every dimension before a single matrix is allocated.",
  ],
  concept: [
    "A multi-head layer is described by four numbers: the model width d_model, the number of heads h, and each head's query/key width d_k and value width d_v. The usual choice is d_k = d_v = d_model / h, so the h heads together are exactly as wide as the model and the layer has the same parameters whatever h is.",
    "That default exists only when h divides d_model. When it does not, there are two honest answers: refuse, or let the caller choose d_k and d_v explicitly. The library does both: left-out widths require an even split, given widths are used as they are, even if h·d_k ≠ d_model.",
    "Validation is split in two. `resolveMultiHeadConfig` checks only the mathematics and has no size limits, so cost formulas can describe a 4,096-wide model. `validateMultiHeadConfig` adds this library's limits (64 heads, 1,024 columns) and is what the attention function calls before it builds anything.",
  ],
  connection: "The Learn lesson's “Head dimensions” section chooses d_k from d_model and h; Experiment explorer 1 lets you type any configuration, including ones that fail, and shows the resolved widths and every tensor shape.",
  formula: {
    caption: "Default head widths",
    expression: "d_k = d_v = d_model / h      (only when h divides d_model)\nh · d_k = h · d_v = d_model",
    where: [
      { symbol: "d_model", meaning: "the width of every token vector entering and leaving the layer" },
      { symbol: "h", meaning: "the number of heads, a whole number ≥ 1" },
      { symbol: "d_k, d_v", meaning: "one head's query/key width and value width" },
    ],
  },
  shapes: [
    ["config", "{ dModel, heads, dK?, dV? }", "what the caller gives"],
    ["resolved", "{ dModel, heads, dK, dV }", "every width decided"],
    ["packed Wq, Wk / Wv", "[d_model × h·d_k] / [d_model × h·d_v]", "sizes the widths imply"],
  ],
  diagram: { caption: "The configuration fixes the shape of every later stage.", highlight: ["config"] },
  worked: [
    { label: "resolve({ 8, 2 })", working: "8 / 2", result: (() => { const r = resolveMultiHeadConfig(CONFIG); return `d_k = ${r.dK}, d_v = ${r.dV}`; })() },
    { label: "resolve({ 512, 8 })", working: "512 / 8", result: `d_k = ${resolveMultiHeadConfig({ dModel: 512, heads: 8 }).dK}` },
    { label: "resolve({ 10, 3 })", working: "10 / 3 is not whole", result: errorText(() => resolveMultiHeadConfig({ dModel: 10, heads: 3 })) },
    { label: "resolve({ 10, 3, dK: 4, dV: 6 })", working: "explicit widths", result: (() => { const r = resolveMultiHeadConfig({ dModel: 10, heads: 3, dK: 4, dV: 6 }); return `d_k = ${r.dK}, d_v = ${r.dV}; h·d_v = ${3 * r.dV}`; })() },
    { label: "validate({ 65, 65 })", working: "valid maths, too many heads here", result: errorText(() => validateMultiHeadConfig({ dModel: 65, heads: 65 })) },
  ],
  trace: {
    snippet: "resolve-multi-head-config",
    caption: "resolveMultiHeadConfig({ dModel: 8, heads: 2 }), line by line",
    steps: [
      { line: "const { dModel, heads } = config;", title: "Read the two required fields", note: "Destructuring copies dModel and heads into local names; dK and dV stay optional on `config`.", tensors: [], values: [{ label: "dModel", value: "8" }, { label: "heads", value: "2" }, { label: "config.dK", value: "undefined" }] },
      { line: 'assertWhole(dModel, "d_model");', title: "Check d_model", note: "A whole number ≥ 1; otherwise an AttentionError with problem `invalid-dimension`.", tensors: [], values: [{ label: "8", value: "✓ whole and ≥ 1" }] },
      { line: "if ((config.dK === undefined || config.dV === undefined) && dModel % heads !== 0) {", title: "Is a default width needed, and does it exist?", note: "dK is missing, so the default is needed: 8 % 2 = 0, so it exists. With 10 and 3 this branch would throw `invalid-heads`.", tensors: [], values: [{ label: "dModel % heads", value: "8 % 2 = 0" }] },
      { line: "const dK = config.dK ?? dModel / heads;", title: "Fill in d_k", note: "`??` uses the right side only when the left is null or undefined, so an explicit 0 would be kept (and then refused).", tensors: [], values: [{ label: "dK", value: "undefined ?? 8 / 2 = 4" }] },
      { line: "return { dModel, heads, dK, dV };", title: "Return a new, fully decided object", note: "The caller's config is not modified; the result type has no optional fields.", tensors: [], values: [{ label: "result", value: "{ dModel: 8, heads: 2, dK: 4, dV: 4 }" }] },
    ],
  },
  interpretation: "Deciding every width first means every later function can trust the shapes. A refused configuration fails here, with a reason, instead of producing an off-by-one matrix three steps later.",
  code: [
    { snippet: "multi-head-types", caption: "The configuration and weight types" },
    { snippet: "resolve-multi-head-config", caption: "resolveMultiHeadConfig: the mathematics" },
    { snippet: "validate-multi-head-config", caption: "validateMultiHeadConfig: plus this library's limits" },
  ],
  walkthrough: [
    { snippet: "multi-head-types", line: "dK?: number;", explanation: "Optional: left out means “use d_model / h”. With `exactOptionalPropertyTypes`, an absent field and `dK: undefined` are different types, which stops accidental `undefined`s." },
    { snippet: "resolve-multi-head-config", line: "if (!Number.isSafeInteger(heads) || heads < 1) {", explanation: "Rejects 0, negatives, fractions such as 2.5, NaN and numbers too large to count exactly." },
    { snippet: "resolve-multi-head-config", line: "if ((config.dK === undefined || config.dV === undefined) && dModel % heads !== 0) {", explanation: "The even split is required only for a width that is left out. Explicit widths may leave h·d_k ≠ d_model." },
    { snippet: "resolve-multi-head-config", line: "const dK = config.dK ?? dModel / heads;", explanation: "Nullish coalescing: the default applies only when `config.dK` is undefined." },
    { snippet: "resolve-multi-head-config", line: 'assertWhole(dK, "d_k");', explanation: "An explicit width must be a whole number ≥ 1 too." },
    { snippet: "validate-multi-head-config", line: "if (resolved.heads > MAX_ATTENTION_HEADS) {", explanation: "A limit of this library, not of the mathematics: 64 heads." },
    { snippet: "validate-multi-head-config", line: 'assertDimension(resolved.heads * resolved.dK, "The packed query width h·d_k");', explanation: "The packed matrices are h·d_k wide, so their width is checked too, before any allocation." },
  ],
  sharedCode: [{ snippet: "assertDimension", caption: "assertDimension: 1 to 1,024" }],
  concepts: [
    { name: "Interfaces", why: "`MultiHeadConfig` and `ResolvedMultiHeadConfig` name two stages of the same data: before and after every width is decided. Functions that need decided widths take the second, so they cannot be handed an unresolved one." },
    { name: "Optional properties and ??", why: "`dK?` may be absent; `config.dK ?? dModel / heads` reads it with a default in one expression, without treating 0 as missing (unlike `||`)." },
    { name: "Destructuring", why: "`const { dModel, heads } = config` reads several fields at once and makes the following lines shorter." },
    { name: "Typed errors", why: "`throw new AttentionError(\"invalid-heads\", …)` gives callers a code to branch on; the tests check the code, not the wording." },
  ],
  complexity: { time: "O(1): a few comparisons and one division.", auxiliary: "O(1): no arrays are created.", total: "O(1): the returned object has four numbers.", note: "Cheap checks first is the point: they run before anything of size n·d_model is allocated." },
  mistakes: [
    { mistake: "Rounding d_model / h down", consequence: "10 / 3 → 3 gives three heads of width 3: 9 columns, silently dropping one feature of every token." },
    { mistake: "Demanding that h divide d_model even with explicit widths", consequence: "Valid configurations (d_k ≠ d_model / h) are refused." },
    { mistake: "Validating after allocating", consequence: "An impossible configuration may allocate huge arrays, or fail deep inside a matrix product with an unhelpful message." },
  ],
  related: [
    { label: "Learn: head dimensions", href: `${LEARN}#head-dimensions` },
    { label: "Experiment: configuration and shapes", href: `${EXPERIMENT}#shapes` },
  ],
  quiz: arrange([
    { question: "d_model = 768 and h = 12. What is d_k by default?", options: ["64", "768", "12", "9,216"], answer: 0, explanation: "768 / 12 = 64." },
    { question: "d_model = 10, h = 3, no widths given. What happens?", options: ["The library refuses: 10 / 3 is not whole", "d_k = 3", "d_k = 4", "One head gets 4 columns"], answer: 0, explanation: "A missing width requires an even split; give d_k and d_v explicitly instead." },
    { question: "Why does resolveMultiHeadConfig have no size limit?", options: ["So cost formulas can describe full-size models", "Because limits are not needed", "To make it faster", "Because it allocates nothing large anyway"], answer: 0, explanation: "Counting a 4,096-wide model must work even though the browser library would not build it." },
    { question: "With d_k = d_v = d_model / h, adding heads…", options: ["keeps the projection parameters the same", "multiplies the parameters by h", "halves the parameters", "removes W_O"], answer: 0, explanation: "The same d_model columns are only cut into more, narrower heads." },
  ]),
};

// ── Lesson 2: splitting ─────────────────────────────────────────────────────────

const SPLIT: MultiHeadLessonContent = {
  id: "split-heads",
  objectives: [
    "Cut a packed matrix [n × h·d] into h matrices [n × d] with `slice`, column block by column block.",
    "Explain why splitting performs no arithmetic and why the blocks must be contiguous.",
    "Refuse a width that does not divide evenly into the heads.",
  ],
  concept: [
    "The packed projection X·Wk computes every head's keys at once: a [n × h·d_k] matrix whose columns 0 … d_k − 1 belong to head 1, the next d_k to head 2, and so on. Splitting gives each head its own block: row by row, `row.slice(head · width, (head + 1) · width)`.",
    "Nothing is computed. Each number keeps its value and its row; only the grouping changes. That is why concatenation can undo a split exactly, and why a split can never fix or break the mathematics: it can only give the wrong columns to a head, if the blocks are cut differently from how the weights were packed.",
    "Real libraries do the same with a reshape: PyTorch's `view(batch, n, h, d_k).transpose(1, 2)` reinterprets the last axis as h blocks of d_k without copying. Here the slices are copies, which is simpler to read and to print.",
  ],
  connection: "The Learn lesson's “Packed projections” figure animates the cut; Experiment explorer 2 splits the packed product you edit, step by step.",
  formula: {
    caption: "Head i's block of a packed matrix P",
    expression: "P_i[r][c] = P[r][i·d + c]      for c = 0 … d − 1,   d = width / h",
    where: [
      { symbol: "P", meaning: "the packed matrix, [n × h·d]" },
      { symbol: "i", meaning: "the head, 0 … h − 1" },
      { symbol: "d", meaning: "each head's width (d_k for Q and K, d_v for V)" },
    ],
  },
  shapes: [
    ["packed", "[n × h·d]", "every head's columns side by side"],
    ["heads", "number", "h"],
    ["result", "h × [n × d]", "one matrix per head"],
  ],
  diagram: { caption: "Splitting sits between the packed projection and the per-head attention.", highlight: ["split"] },
  worked: [
    { label: "packed K = X·Wk", working: "[3 × 8]", result: matrix(PACKED.key) },
    { label: "width", working: "8 columns / 2 heads", result: "4" },
    { label: "K₁ = columns 0–3", working: "row.slice(0, 4)", result: matrix(SPLIT_K[0] ?? []) },
    { label: "K₂ = columns 4–7", working: "row.slice(4, 8)", result: matrix(SPLIT_K[1] ?? []) },
    { label: "splitHeads([[1,2,3]], 2)", working: "3 / 2 is not whole", result: errorText(() => splitHeads([[1, 2, 3]], 2)) },
  ],
  trace: {
    snippet: "split-heads",
    caption: "splitHeads(K, 2) on the worked example: one iteration per head and row",
    steps: [
      { line: 'const { columns } = assertMatrixShape(packed, "The packed matrix");', title: "Read the shape", note: "Non-empty and rectangular; the width is 8.", tensors: [{ tensor: tensor("K (packed)", PACKED.key, TOKENS, C8, 0), groupWidth: 4 }], values: [{ label: "columns", value: "8" }] },
      { line: "const width = columns / heads;", title: "Each head's width", note: "8 / 2 = 4 columns per head (checked to divide evenly on the line before).", tensors: [{ tensor: tensor("K (packed)", PACKED.key, TOKENS, C8, 0), groupWidth: 4 }], values: [{ label: "width", value: "4" }] },
      ...[0, 1].flatMap((h) =>
        [0, 1, 2].map((r) => ({
          line: "packed.map((row) => row.slice(head * width, (head + 1) * width))",
          title: `head = ${h}, row ${TOKENS[r]}`,
          note: `row.slice(${h * 4}, ${(h + 1) * 4}) copies ${row(PACKED.key[r]?.slice(h * 4, (h + 1) * 4) ?? [])} into row ${r} of K_${h + 1}.`,
          tensors: [
            { tensor: tensor("K (packed)", PACKED.key, TOKENS, C8, 0), groupWidth: 4, focusHead: h, highlightRow: r },
            { tensor: tensor(`K_${h + 1}`, (SPLIT_K[h] ?? []).slice(0, r + 1), TOKENS.slice(0, r + 1), cols("c", 4), 0), headOffset: h, highlightRow: r },
          ],
          values: [{ label: "slice", value: `(${h * 4}, ${(h + 1) * 4})` }],
        })),
      ),
    ],
  },
  interpretation: "Six iterations (2 heads × 3 rows) copy 24 numbers. The result holds exactly the numbers of the input, regrouped.",
  code: [{ snippet: "split-heads", caption: "splitHeads" }],
  walkthrough: [
    { snippet: "split-heads", line: 'const { columns } = assertMatrixShape(packed, "The packed matrix");', explanation: "Empty and ragged matrices are refused before any slicing." },
    { snippet: "split-heads", line: "if (!Number.isSafeInteger(heads) || heads < 1 || heads > MAX_ATTENTION_HEADS) {", explanation: "The head count is checked as a whole number within the library's limit." },
    { snippet: "split-heads", line: "if (columns % heads !== 0) {", explanation: "Uneven blocks would give heads different widths; refused as `shape-mismatch`." },
    { snippet: "split-heads", line: "const width = columns / heads;", explanation: "The width is derived from the packed matrix itself, not from d_model: packed widths need not equal d_model." },
    { snippet: "split-heads", line: "return Array.from({ length: heads }, (_, head) => packed.map((row) => row.slice(head * width, (head + 1) * width)));", explanation: "Outer loop over heads (`Array.from`), inner loop over rows (`map`), and `slice` copies one contiguous block. The input is never written to." },
  ],
  sharedCode: [{ snippet: "assertMatrixShape", caption: "assertMatrixShape" }],
  concepts: [
    { name: "Array.from({ length: heads }, fn)", why: "Builds an array with one entry per head from the index, replacing a `for` loop that pushes into an empty array." },
    { name: "map", why: "One output row for every input row, so the token order and count are preserved by construction." },
    { name: "slice(start, end)", why: "Copies columns start … end − 1 (end excluded) and leaves the original row untouched: immutability for free." },
    { name: "Nested arrays", why: "The result is `number[][][]`: heads, then rows, then columns, the same order as the formula P_i[r][c]." },
  ],
  complexity: { time: "O(n · h·d): every number is copied once.", auxiliary: "O(1) beyond the result: no temporary arrays except the slices that become the result.", total: "O(n · h·d): the result holds as many numbers as the input (inputs not counted).", note: "A reshape in a tensor library is O(1): it changes how the same memory is read, without copying." },
  mistakes: [
    { mistake: "Splitting the rows (tokens) instead of the columns", consequence: "Each head would see only some tokens, with all their features: attention across the whole sequence breaks." },
    { mistake: "Dealing columns out in turn (c mod h)", consequence: "Each head gets columns that belong to other heads' weights; the numbers are right but grouped wrongly." },
    { mistake: "Using d_model / h as the width", consequence: "Wrong whenever h·d_k ≠ d_model; derive the width from the packed matrix." },
  ],
  related: [
    { label: "Learn: packed projections", href: `${LEARN}#packed-projections` },
    { label: "Experiment: projections and splitting", href: `${EXPERIMENT}#projections` },
  ],
  quiz: arrange([
    { question: "Packed [5 × 12], h = 3. What does each head get?", options: ["[5 × 4]", "[5 × 12]", "[15 × 4]", "[4 × 12]"], answer: 0, explanation: "12 / 3 = 4 columns, all 5 rows." },
    { question: "How many multiplications does splitting perform?", options: ["None", "n · h · d", "h", "n²"], answer: 0, explanation: "Splitting only copies numbers into groups." },
    { question: "Which head owns packed column 9 when d_k = 4?", options: ["Head 3 (index 2)", "Head 1", "Head 2", "Head 4"], answer: 0, explanation: "⌊9 / 4⌋ = 2, the third head." },
    { question: "What undoes splitHeads?", options: ["concatenateHeads", "transpose", "softmax", "W_O"], answer: 0, explanation: "Joining the blocks back side by side restores the packed matrix exactly." },
  ]),
};

// ── Lesson 3: independent projections ───────────────────────────────────────────

const HEAD_PROJECTIONS: MultiHeadLessonContent = {
  id: "head-projections",
  objectives: [
    "Cut each head's own Wq_i, Wk_i, Wv_i out of the packed weights with `headWeights`.",
    "Compute one head's Q_i = X·Wq_i as an ordinary single-head projection.",
    "Explain why different weights, not different inputs, make heads differ.",
  ],
  concept: [
    "Every head reads the same X. What makes heads differ is their weights: head i projects with its own Wq_i, Wk_i [d_model × d_k] and Wv_i [d_model × d_v]. Stored packed, head i's matrices are columns i·d_k … (i+1)·d_k − 1 of Wq, Wk and Wv.",
    "`headWeights(weights, config, i)` cuts those columns (and the matching part of each bias) and returns them as ordinary single-head `ProjectionWeights`. Anything the Self-Attention course built works on them unchanged: `createQueryKeyValue(X, headWeights(W, config, i))` is head i's Q_i, K_i and V_i.",
    "In the worked example the weights were chosen by hand so that head 1's queries read the first four numbers of each token (a) and head 2's the last four (b), with head 1's keys swapping neighbouring coordinates. A trained model's heads are not this tidy; here the difference is built in so it can be checked on paper.",
  ],
  connection: "The Learn lesson's “Projections per head” section shows one token flowing through each head's matrices; Experiment explorer 2 computes each head's product separately next to the packed one.",
  formula: {
    caption: "Head i's projections",
    expression: "Q_i = X · Wq_i      K_i = X · Wk_i      V_i = X · Wv_i\nWq_i = Wq[:, i·d_k : (i+1)·d_k]",
    where: [
      { symbol: "X", meaning: "the input rows [n × d_model], the same for every head" },
      { symbol: "Wq_i", meaning: "head i's own query weights [d_model × d_k]" },
      { symbol: "[:, a : b]", meaning: "every row, columns a … b − 1" },
    ],
  },
  shapes: [
    ["X", "[n × d_model]", "shared input"],
    ["Wq_i, Wk_i", "[d_model × d_k]", "head i's columns of the packed weights"],
    ["Wv_i", "[d_model × d_v]", ""],
    ["Q_i, K_i / V_i", "[n × d_k] / [n × d_v]", "head i's queries, keys, values"],
  ],
  diagram: { caption: "Per-head projections: the same X, different weights.", highlight: ["project"] },
  worked: [
    { label: "Wk₁ = Wk[:, 0:4]", working: "rows 0–3 of Wk₁ swap pairs", result: matrix(HEAD_W[0]?.wk.slice(0, 4) ?? []) + "  (rows 4–7 all 0)" },
    { label: "K₁ = X·Wk₁", working: `row t₀: ${terms(X[0] ?? [], column(HEAD_W[0]?.wk ?? [], 0))}, …`, result: matrix(linearProjection(X, HEAD_W[0]?.wk ?? [])) },
    { label: "Q₂ = X·Wq₂", working: "reads b, the last four numbers", result: matrix(linearProjection(X, HEAD_W[1]?.wq ?? [])) },
    { label: "V₁ = X·Wv₁", working: "head 1's values are b", result: matrix(linearProjection(X, HEAD_W[0]?.wv ?? [])) },
    { label: "headWeights(W, config, 2)", working: "two heads: 0 and 1", result: errorText(() => headWeights(W, CONFIG, 2)) },
  ],
  trace: {
    snippet: "head-weights",
    caption: "headWeights(W, config, 1): cutting head 2's matrices",
    steps: [
      { line: "const resolved = validateMultiHeadConfig(config);", title: "Resolve and validate", note: "d_k = d_v = 4 for two heads of d_model 8.", tensors: [], values: [{ label: "dK, dV", value: "4, 4" }] },
      { line: "if (!Number.isInteger(head) || head < 0 || head >= resolved.heads) {", title: "Check the head index", note: "Index 1 is valid (heads are numbered 0 and 1).", tensors: [], values: [{ label: "head", value: "1" }] },
      { line: "wq: columnsOf(weights.wq, head * dK, dK),", title: "Cut Wq₂", note: "Columns 4 … 7 of the packed Wq.", tensors: [{ tensor: tensor("Wq (packed)", W.wq, D8, C8, 0), groupWidth: 4, focusHead: 1 }, { tensor: tensor("Wq_2", HEAD_W[1]?.wq ?? [], D8, cols("c", 4), 0), headOffset: 1 }] },
      { line: "wk: columnsOf(weights.wk, head * dK, dK),", title: "Cut Wk₂", note: "The same columns of Wk: a head's queries and keys always come from the same block.", tensors: [{ tensor: tensor("Wk (packed)", W.wk, D8, C8, 0), groupWidth: 4, focusHead: 1 }, { tensor: tensor("Wk_2", HEAD_W[1]?.wk ?? [], D8, cols("c", 4), 0), headOffset: 1 }] },
      { line: "wv: columnsOf(weights.wv, head * dV, dV),", title: "Cut Wv₂", note: "Values use d_v, which may differ from d_k.", tensors: [{ tensor: tensor("Wv (packed)", W.wv, D8, C8, 0), groupWidth: 4, focusHead: 1 }, { tensor: tensor("Wv_2", HEAD_W[1]?.wv ?? [], D8, cols("c", 4), 0), headOffset: 1 }] },
    ],
  },
  interpretation: "Each head is an ordinary single-head attention with its own weights. Splitting the WEIGHTS and multiplying gives the same numbers as multiplying and splitting the RESULT, which the next lesson proves.",
  code: [
    { snippet: "head-weights", caption: "headWeights: one head's own projections" },
    { snippet: "linear-projection", caption: "linearProjection: X·W (+ b), from the Self-Attention course" },
  ],
  walkthrough: [
    { snippet: "head-weights", line: "assertMultiHeadWeights(weights, resolved);", explanation: "Every packed matrix is checked against the configuration first: Wq [8 × 8], W_O [8 × 8], …" },
    { snippet: "head-weights", line: "const { dK, dV } = resolved;", explanation: "Widths come from the resolved configuration, never recomputed here." },
    { snippet: "head-weights", line: "wq: columnsOf(weights.wq, head * dK, dK),", explanation: "`columnsOf` maps every row to `row.slice(start, start + width)`: a column block, never rows." },
    { snippet: "head-weights", line: "...(weights.bq ? { bq: weights.bq.slice(head * dK, (head + 1) * dK) } : {}),", explanation: "A bias is optional. Spreading an empty object leaves `bq` absent instead of `undefined`, as `exactOptionalPropertyTypes` requires." },
    { snippet: "linear-projection", line: "const projected = matrixMultiply(input, weights);", explanation: "The same matrix product as single-head attention." },
    { snippet: "linear-projection", line: "return projected.map((row) => row.map((value, j) => value + (bias[j] ?? 0)));", explanation: "The bias is added per output column j, to every row." },
  ],
  sharedCode: [{ snippet: "create-query-key-value", caption: "createQueryKeyValue: Q, K and V with one set of weights" }],
  concepts: [
    { name: "Spread with a condition", why: "`...(cond ? { bq } : {})` adds a property only when it exists, which keeps optional fields truly optional." },
    { name: "Return types as contracts", why: "`headWeights` returns `ProjectionWeights`, the single-head type, so every single-head function accepts a head without conversion." },
    { name: "Pure functions", why: "The packed weights are read, never modified, so the packed and per-head views can be shown side by side." },
  ],
  complexity: { time: "O(d_model · (2d_k + d_v)) to copy the three column blocks; the projection X·W_i adds n · d_model · d_k multiplications per matrix.", auxiliary: "O(1) beyond the result.", total: "O(d_model · (2d_k + d_v)) for the returned weights.", note: "Projecting every head separately costs h · n · d_model · (2d_k + d_v), exactly the same as one packed product." },
  mistakes: [
    { mistake: "Cutting rows of W instead of columns", consequence: "W_i would have d_k rows and the full width: wrong shape, and every head's columns mixed." },
    { mistake: "Starting the block one column late", consequence: "Each head takes its neighbour's first column; the bug hides when neighbouring weights happen to match." },
    { mistake: "Using different blocks for Wq_i and Wk_i", consequence: "Queries of one head would be compared with keys of another." },
  ],
  related: [
    { label: "Learn: projections per head", href: `${LEARN}#head-projections` },
    { label: "Experiment: projections and splitting", href: `${EXPERIMENT}#projections` },
  ],
  quiz: arrange([
    { question: "What differs between two heads of the same layer?", options: ["Their projection weights", "Their input X", "The tokens they see", "The softmax formula"], answer: 0, explanation: "Every head reads the same X." },
    { question: "With d_model = 8 and d_k = 4, Wq_2 has shape…", options: ["[8 × 4]", "[4 × 8]", "[8 × 8]", "[4 × 4]"], answer: 0, explanation: "[d_model × d_k]." },
    { question: "Which columns of the packed Wq belong to head 3 when d_k = 4?", options: ["8 … 11", "3 … 6", "12 … 15", "4 … 7"], answer: 0, explanation: "2·4 … 3·4 − 1." },
    { question: "Why does headWeights return ProjectionWeights?", options: ["So single-head functions work on a head unchanged", "To save memory", "Because TypeScript requires it", "To add biases"], answer: 0, explanation: "A head is single-head attention with its own weights." },
  ]),
};

// ── Lesson 4: packed projections ────────────────────────────────────────────────

const SEPARATE_K = [0, 1].map((h) => linearProjection(X, HEAD_W[h]?.wk ?? []));
const PACKED_LESSON: MultiHeadLessonContent = {
  id: "packed-projections",
  objectives: [
    "Compute every head's Q, K and V with one packed product each.",
    "Prove, with a test, that packed-then-split equals the separate per-head products.",
    "Explain why implementations pack the weights.",
  ],
  concept: [
    "Column j of a product X·W depends only on column j of W: (X·W)[r][j] = Σ_k X[r][k] · W[k][j]. Head i's columns of the packed W therefore produce exactly head i's columns of X·W. So one product X·Wq followed by a split gives the same Q_i as h separate products X·Wq_i.",
    "The multiplications are the same, h · n · d_model · d_k in both routes, but one large product is much faster on real hardware than h small ones: fewer kernel launches, better use of the memory bus. That is why PyTorch stores `in_proj_weight` as one [3·d_model × d_model] matrix.",
    "`multiHeadAttention` therefore calls `createQueryKeyValue` once with the packed weights and splits the results. The equivalence is not assumed: a reference test compares both routes on the worked example.",
  ],
  connection: "The Learn lesson's “Packed projections” section shows the coloured column blocks; Experiment explorer 2 displays the largest difference between both routes, which stays 0 whatever you type.",
  formula: {
    caption: "Why packing is exact",
    expression: "(X·W)[r][i·d_k + c] = Σ_k X[r][k] · W[k][i·d_k + c] = (X·W_i)[r][c]",
    where: [
      { symbol: "W", meaning: "a packed weight matrix [d_model × h·d_k]" },
      { symbol: "W_i", meaning: "its columns i·d_k … (i+1)·d_k − 1" },
      { symbol: "r, c", meaning: "a token row and a column inside head i" },
    ],
  },
  shapes: [
    ["X", "[n × d_model]", ""],
    ["packed Q, K / V", "[n × h·d_k] / [n × h·d_v]", "one product each"],
    ["split", "h × [n × d_k]", "identical to h separate products"],
  ],
  diagram: { caption: "One packed product per projection, then the split.", highlight: ["project", "split"] },
  worked: [
    { label: "packed K = X·Wk", working: "one [3 × 8] · [8 × 8] product", result: matrix(PACKED.key) },
    { label: "split → K₁", working: "columns 0–3", result: matrix(SPLIT_K[0] ?? []) },
    { label: "X·Wk₁ separately", working: "[3 × 8] · [8 × 4]", result: matrix(SEPARATE_K[0] ?? []) },
    { label: "largest difference", working: "|split − separate| over Q, K, V and both heads", result: num(Math.max(...[PACKED.query, PACKED.key, PACKED.value].flatMap((p, m) => splitHeads(p, 2).flatMap((part, h) => { const w = HEAD_W[h]; const own = w ? linearProjection(X, [w.wq, w.wk, w.wv][m] ?? []) : []; return part.flatMap((r, i) => r.map((v, j) => Math.abs(v - (own[i]?.[j] ?? Number.NaN)))); })))) },
    { label: "multiplications", working: "packed vs separate", result: `${3 * 8 * 8} vs ${2 * 3 * 8 * 4} for K: the same` },
  ],
  trace: {
    snippet: "multi-head-attention",
    caption: "The packed route inside multiHeadAttention (worked example)",
    steps: [
      { line: "const projected = createQueryKeyValue(input, {", title: "One packed product per projection", note: "Q, K and V for both heads at once: each [3 × 8].", tensors: [{ tensor: tensor("K = X·Wk", PACKED.key, TOKENS, C8, 0), groupWidth: 4 }] },
      { line: "const queries = splitHeads(projected.query, heads);", title: "Split Q", note: "Q = X (Wq is the identity), so Q₁ = a and Q₂ = b.", tensors: [{ tensor: tensor("Q", PACKED.query, TOKENS, C8, 0), groupWidth: 4 }] },
      { line: "const keys = splitHeads(projected.key, heads);", title: "Split K", note: "K₁ is a with pairs swapped, K₂ = b.", tensors: [{ tensor: tensor("K_1", SPLIT_K[0] ?? [], TOKENS, cols("c", 4), 0), headOffset: 0 }, { tensor: tensor("K_2", SPLIT_K[1] ?? [], TOKENS, cols("c", 4), 0), headOffset: 1 }] },
      { line: "const values = splitHeads(projected.value, heads);", title: "Split V", note: "Head 1's values are b, head 2's are a.", tensors: [{ tensor: tensor("V_1", H1.value, TOKENS, cols("c", 4), 0), headOffset: 0 }, { tensor: tensor("V_2", H2.value, TOKENS, cols("c", 4), 0), headOffset: 1 }] },
    ],
  },
  interpretation: "The equivalence holds for any X and any weights, not only this example: it follows from how a matrix product is defined. The test proves it for the example; explorer 2 lets you try others.",
  code: [{ snippet: "multi-head-attention", caption: "multiHeadAttention: the packed projection and the splits (steps 2 and 3)" }],
  walkthrough: [
    { snippet: "multi-head-attention", line: "const projected = createQueryKeyValue(input, {", explanation: "The single-head function, called once with the packed matrices: it does not know there are heads." },
    { snippet: "multi-head-attention", line: "...(weights.bq ? { bq: weights.bq } : {}),", explanation: "A packed bias [h·d_k] is added once; each head later receives its own slice through the split." },
    { snippet: "multi-head-attention", line: "const queries = splitHeads(projected.query, heads);", explanation: "h matrices of [n × d_k]." },
    { snippet: "multi-head-attention", line: "const values = splitHeads(projected.value, heads);", explanation: "V uses its own width d_v, derived by splitHeads from the packed width." },
    { snippet: "create-query-key-value", line: "if (wq.columns !== wk.columns) {", explanation: "Packed queries and keys must have the same width h·d_k, or no head could compare them." },
  ],
  sharedCode: [{ snippet: "create-query-key-value", caption: "createQueryKeyValue" }, { snippet: "split-heads", caption: "splitHeads" }],
  concepts: [
    { name: "Composition of pure functions", why: "The packed route is two existing functions in a row; no new arithmetic is needed, and each step is already tested." },
    { name: "Property-style tests", why: "A test that compares two routes on the same input checks a mathematical property (equivalence), not just one hand-picked number." },
    { name: "Floating-point equality", why: "Both routes perform the same multiplications in the same order, so the difference here is exactly 0; in general, results are compared within a tolerance." },
  ],
  complexity: { time: "O(n · d_model · h·(2d_k + d_v)) multiplications for Q, K and V: identical for both routes.", auxiliary: "O(n · h·(2d_k + d_v)) for the packed results, which the splits then copy.", total: "O(n · h·(2d_k + d_v)) for the per-head tensors.", note: "Packing changes speed on hardware, not the count of multiplications." },
  mistakes: [
    { mistake: "Taking the head width from X instead of from the product", consequence: "Correct only when h·d_k = d_model; otherwise heads get the wrong columns." },
    { mistake: "Packing Q, K, V in a different order than you split them", consequence: "A head's queries could come from another head's block: silently wrong attention." },
    { mistake: "Believing packing saves multiplications", consequence: "It does not; it only does the same work in fewer, larger operations." },
  ],
  related: [
    { label: "Learn: packed projections", href: `${LEARN}#packed-projections` },
    { label: "Experiment: projections and splitting", href: `${EXPERIMENT}#projections` },
  ],
  quiz: arrange([
    { question: "Why is split(X·W) equal to X·W_i for every head?", options: ["Column j of X·W depends only on column j of W", "Because W is square", "Because X is the identity", "It is only approximately equal"], answer: 0, explanation: "The definition of a matrix product." },
    { question: "What does packing save?", options: ["Separate operations, not multiplications", "Multiplications", "Parameters", "Memory for the weights"], answer: 0, explanation: "The arithmetic is identical." },
    { question: "The packed Q has shape…", options: ["[n × h·d_k]", "[h × n × d_k]", "[n × d_k]", "[d_model × h·d_k]"], answer: 0, explanation: "One row per token, every head's columns side by side." },
    { question: "A test compares split(X·W) with X·W_i. It checks…", options: ["an equivalence that should hold for any input", "only the shapes", "the softmax", "the masks"], answer: 0, explanation: "A property of the mathematics, here checked on the example." },
  ]),
};

// ── Lesson 5: attention per head ────────────────────────────────────────────────

const H1_ROW0 = softmaxWorking(H1.scaledScores[0] ?? []);
const ATTENTION_PER_HEAD: MultiHeadLessonContent = {
  id: "attention-per-head",
  objectives: [
    "Run scaled dot-product attention once per head on that head's Q_i, K_i, V_i.",
    "Use each head's own scale 1/√d_k, not one derived from the packed width.",
    "Read the different weights two heads give the same query.",
  ],
  concept: [
    "Each head is ordinary scaled dot-product attention: S_i = Q_i·K_iᵀ, scaled by 1/√d_k, masked, a softmax per row, and A_i·V_i. `multiHeadAttention` maps over the heads and calls `scaledDotProductAttention` for each. Nothing in the single-head function changes.",
    "The scale belongs to the head: dot products of d_k-wide vectors grow like √d_k, so dividing by √d_k keeps scores in a range where softmax is not saturated. Using the packed width h·d_k would over-shrink every score and flatten every head's weights.",
    "Because every head runs its own softmax, the same query can focus on different keys in different heads. In the worked example, t₀ puts most weight on t₁ in head 1 and on itself in head 2: the separate softmaxes are what one wide head cannot do.",
  ],
  connection: "The Learn lesson's “Attention in each head” and “One wide head vs two narrow heads” sections compare the heads; Experiment explorer 3 steps through one head for any query, and explorer 4 compares all heads.",
  formula: {
    caption: "Head i",
    expression: "head_i = softmax(Q_i · K_iᵀ / √d_k + M) · V_i",
    where: [
      { symbol: "Q_i, K_i, V_i", meaning: "head i's slices [n × d_k], [n × d_k], [n × d_v]" },
      { symbol: "√d_k", meaning: "the square root of ONE head's width" },
      { symbol: "M", meaning: "the mask: 0 where allowed, −∞ where blocked (the same for every head)" },
    ],
  },
  shapes: [
    ["Q_i, K_i", "[n × d_k]", "per head"],
    ["S_i, A_i", "[n × n]", "one matrix per head: h of them"],
    ["head_i", "[n × d_v]", "per head"],
  ],
  diagram: { caption: "h attention computations side by side.", highlight: ["attention"] },
  worked: [
    { label: "S₁ = Q₁·K₁ᵀ", working: `S₁[0][1] = ${terms(H1.query[0] ?? [], H1.key[1] ?? [])}`, result: matrix(H1.scores) },
    { label: "S₂ = Q₂·K₂ᵀ", working: `S₂[0][0] = ${terms(H2.query[0] ?? [], H2.key[0] ?? [])}`, result: matrix(H2.scores) },
    { label: "scale", working: "1/√4 (one head's d_k)", result: `${num(H1.scale)} in both heads` },
    { label: "A₁ row t₀", working: `softmax(${row(H1.scaledScores[0] ?? [])})`, result: row(H1.weights[0] ?? []) },
    { label: "A₂ row t₀", working: `softmax(${row(H2.scaledScores[0] ?? [])})`, result: row(H2.weights[0] ?? []) },
    { label: "head₁ row t₀", working: "Σ_j A₁[0][j] · V₁[j]", result: row(H1.output[0] ?? []) },
  ],
  trace: {
    snippet: "scaled-dot-product-attention",
    caption: "scaledDotProductAttention(Q₁, K₁, V₁): head 1, following query t₀",
    steps: [
      { line: "const scale = options.scale ?? defaultAttentionScale(q.columns);", title: "The head's scale", note: "q.columns is this head's d_k = 4, so the scale is 1/√4 = 0.5.", tensors: [{ tensor: tensor("Q_1", H1.query, TOKENS, cols("c", 4), 0), headOffset: 0, highlightRow: 0 }], values: [{ label: "scale", value: num(H1.scale) }] },
      { line: "const scores = calculateAttentionScores(query, key);", title: "S₁ = Q₁·K₁ᵀ", note: `Row t₀: ${(H1.scores[0] ?? []).map((s, j) => `q·k${j} = ${num(s)}`).join(", ")}.`, tensors: [{ tensor: tensor("K_1", H1.key, TOKENS, cols("c", 4), 0), headOffset: 0 }, { tensor: tensor("S_1", H1.scores, TOKENS, TOKENS, 0), highlightRow: 0 }] },
      { line: "const scaledScores = multiplyScores(scores, scale);", title: "× 0.5", note: "Every score halved.", tensors: [{ tensor: tensor("S_1 × 0.5", H1.scaledScores, TOKENS, TOKENS), highlightRow: 0 }] },
      { line: "const { weights, fullyMaskedRows } = maskedSoftmaxRows(maskedScores, allowed);", title: "Softmax per row", note: `Row t₀: max ${num(H1_ROW0.max)}, exponentials ${row(H1_ROW0.exponentials)}, total ${num(H1_ROW0.total)}.`, tensors: [{ tensor: tensor("A_1", H1.weights, TOKENS, TOKENS, 3), headOffset: 0, highlightRow: 0 }] },
      { line: "const output = aggregateValues(weights, value);", title: "head₁ = A₁·V₁", note: "Each output row mixes the value rows with that query's weights.", tensors: [{ tensor: tensor("V_1", H1.value, TOKENS, cols("c", 4), 0), headOffset: 0 }, { tensor: tensor("head_1", H1.output, TOKENS, cols("c", 4), 3), headOffset: 0, highlightRow: 0 }] },
    ],
  },
  interpretation: "Same query, same tokens, two heads: head 1 sends t₀ mostly to t₁, head 2 mostly to t₀ itself. Each head contributes its own mixture of values.",
  code: [
    { snippet: "multi-head-attention", caption: "The per-head loop in multiHeadAttention (steps 4 and 5)" },
    { snippet: "scaled-dot-product-attention", caption: "scaledDotProductAttention: one head, unchanged from the Self-Attention course" },
  ],
  walkthrough: [
    { snippet: "multi-head-attention", line: "const headResults: MultiHeadHeadResult[] = queries.map((query, head) => {", explanation: "One iteration per head; the index picks the matching key and value slices." },
    { snippet: "multi-head-attention", line: "const attention = scaledDotProductAttention(rotated?.query ?? query, rotated?.key ?? key, value, options);", explanation: "The single-head function on this head's slices, with the same `options` (mask) for every head. `?.` and `??` use the rotated vectors only when RoPE produced them." },
    { snippet: "multi-head-attention", line: "return { ...attention, head, query, key, value, rotatedQuery: rotated?.query ?? null, rotatedKey: rotated?.key ?? null };", explanation: "Each head's result keeps every intermediate matrix, so lessons and labs can show them." },
    { snippet: "scaled-dot-product-attention", line: "const scale = options.scale ?? defaultAttentionScale(q.columns);", explanation: "1/√d_k from the head's own width." },
    { snippet: "scaled-dot-product-attention", line: "const allowed = resolveAttentionMask(options, q.rows, k.rows);", explanation: "The mask is rebuilt from the same options in every head, so every head gets the same mask." },
    { snippet: "scaled-dot-product-attention", line: "const output = aggregateValues(weights, value);", explanation: "O = A·V: this head's output, [n × d_v]." },
  ],
  sharedCode: [{ snippet: "masked-softmax", caption: "maskedSoftmaxRows" }, { snippet: "softmax-working", caption: "softmaxWorking" }],
  concepts: [
    { name: "map with an index", why: "`queries.map((query, head) => …)` gives both the head's queries and its index, used to fetch `keys[head]` and `values[head]`." },
    { name: "Optional chaining ?. and ??", why: "`rotated?.query ?? query` reads the rotated queries when they exist and falls back otherwise, in one expression." },
    { name: "Object spread", why: "`{ ...attention, head, … }` copies every field of the single-head result and adds the multi-head ones, without mutating it." },
    { name: "Reuse instead of duplication", why: "Calling `scaledDotProductAttention` means the tested single-head code is the only place attention is computed." },
  ],
  complexity: { time: "O(h · n² · (d_k + d_v)): scores and A·V in every head.", auxiliary: "O(h · n²) for the score, scaled, masked and weight matrices of every head.", total: "O(h · n² + h · n · d_v) including the returned per-head outputs.", note: "With d_k = d_model / h the multiplications equal one wide head's, but h separate n × n matrices are stored." },
  mistakes: [
    { mistake: "Scaling by 1/√(h·d_k)", consequence: "Every head's scores are √h times too small: flatter weights, as if the heads cared less." },
    { mistake: "Computing one head's weights and reusing them", consequence: "Heads then differ only in their values, not in where they look: most of the point is lost." },
    { mistake: "Mixing up head indices between Q, K and V", consequence: "Head i's queries compared with head j's keys: no error, wrong attention." },
  ],
  related: [
    { label: "Learn: attention in each head", href: `${LEARN}#per-head-attention` },
    { label: "Experiment: one head step by step", href: `${EXPERIMENT}#head` },
    { label: "Experiment: comparing heads", href: `${EXPERIMENT}#compare` },
  ],
  quiz: arrange([
    { question: "With d_model = 512 and h = 8, each head's scale is…", options: ["1/√64 = 1/8", "1/√512", "1/8 × 1/√512", "1"], answer: 0, explanation: "The head's own d_k = 64." },
    { question: "How many softmaxes run for one query in a layer with h heads?", options: ["h", "1", "n", "h · n"], answer: 0, explanation: "One per head." },
    { question: "Why can heads attend to different keys?", options: ["Different projections give different scores", "Different masks", "Different tokens", "Random sampling"], answer: 0, explanation: "Same X, same mask, different weights." },
    { question: "Score multiplications of all heads together, d_k = d_model / h:", options: ["n² · d_model, the same as one wide head", "h times more", "h times fewer", "n · d_model"], answer: 0, explanation: "h · n² · d_k = n² · d_model." },
  ]),
};

// ── Lesson 6: masks ─────────────────────────────────────────────────────────────

const LEFT_PAD = combineMasks(createCausalMask(3), createPaddingMask([false, true, true], 3));
const MASKS: MultiHeadLessonContent = {
  id: "masks",
  objectives: [
    "Build one causal, padding or combined mask and apply it identically in every head.",
    "Explain the library's convention: `true` means “may attend”, and masks combine with AND.",
    "Follow the documented policy for a fully masked row: zero weights, zero output, a flag, in every head.",
  ],
  concept: [
    "A mask says which keys each query may use. It describes the sequence (which tokens are padding, whether the model may look ahead), not a head, so every head receives the same mask: `multiHeadAttention` passes the same `options` to each head's attention.",
    "Causal masks allow keys j ≤ i; padding masks block padding keys for every query; several masks combine with AND. Blocked scores become −∞ before softmax, so they get weight exactly 0.",
    "A query that may attend to nothing has a softmax of 0/0. The library detects it before softmax and returns zero weights and a zero output, flagged in `fullyMaskedRows`. Since the mask is shared, the row is fully masked in every head, the concatenated row is all 0, and after Wᴼ the output is b_O (or 0 without a bias).",
  ],
  connection: "The Learn lesson's “Masks in every head” section shows the same mask on both heads; Experiment explorer 3 has causal, padding and combined masks, with a “Fully masked row” preset.",
  formula: {
    caption: "Masks and their combination",
    expression: "causal[i][j] = j ≤ i      padding[i][j] = real[j]\nallowed = causal AND padding      M[i][j] = 0 if allowed, −∞ if not",
    where: [
      { symbol: "real[j]", meaning: "true when key j is a real token, false for padding" },
      { symbol: "M", meaning: "the additive mask; the same matrix in every head" },
    ],
  },
  shapes: [
    ["keyPadding", "[n]", "true = real token"],
    ["allowed, M", "[n × n]", "one mask for all heads"],
    ["fullyMaskedRows", "[n]", "the same in every head"],
  ],
  diagram: { caption: "The mask enters every head's attention, unchanged.", highlight: ["mask", "attention"] },
  worked: [
    { label: "causal(3)", working: "j ≤ i", result: createCausalMask(3).map((r) => r.map((ok) => (ok ? "✓" : "✗")).join(" ")).join("  ") },
    { label: "AND padding [✗ ✓ ✓]", working: "t₀ is padding", result: LEFT_PAD.map((r) => r.map((ok) => (ok ? "✓" : "✗")).join(" ")).join("  ") },
    { label: "head 1 / head 2 weights, t₀", working: "fully masked", result: `${row(head(MASKED, 0).weights[0] ?? [])} / ${row(head(MASKED, 1).weights[0] ?? [])}` },
    { label: "fullyMaskedRows", working: "every head", result: `[${MASKED.fullyMaskedRows.join(", ")}]` },
    { label: "output t₀ with b_O", working: `b_O = ${row(BIAS)}`, result: row(MASKED_BIAS.output[0] ?? []) },
    { label: "causal output t₀", working: "t₀ sees only itself", result: row(CAUSAL.output[0] ?? []) },
  ],
  trace: {
    snippet: "masked-softmax",
    caption: "maskedSoftmaxRows in head 1, causal mask with t₀ as padding",
    steps: [
      { line: "const fullyMaskedRows = findFullyMaskedRows(allowed);", title: "Find rows with no allowed key", note: "Row t₀ allows nothing: causal blocks t₁ and t₂, padding blocks t₀.", tensors: [{ tensor: tensor("masked scores", head(MASKED, 0).maskedScores, TOKENS, TOKENS), highlightRow: 0 }], values: [{ label: "fullyMaskedRows", value: `[${MASKED.fullyMaskedRows.join(", ")}]` }] },
      { line: "const weights = maskedScores.map((row, i) => (fullyMaskedRows[i] ? row.map(() => 0) : softmax(row)));", title: "Row t₀: zeros, no softmax", note: "The flagged row never reaches softmax, so 0/0 is never computed.", tensors: [{ tensor: tensor("A_1", head(MASKED, 0).weights, TOKENS, TOKENS, 3), headOffset: 0, highlightRow: 0 }] },
      { line: "const weights = maskedScores.map((row, i) => (fullyMaskedRows[i] ? row.map(() => 0) : softmax(row)));", title: "Row t₂: an ordinary softmax", note: "t₂ may see t₁ and t₂; the blocked t₀ gets exp(−∞) = 0.", tensors: [{ tensor: tensor("A_1", head(MASKED, 0).weights, TOKENS, TOKENS, 3), headOffset: 0, highlightRow: 2 }] },
      { line: "return { weights, fullyMaskedRows };", title: "The same in head 2", note: "Head 2 receives the same mask, so its row t₀ is zero too.", tensors: [{ tensor: tensor("A_2", head(MASKED, 1).weights, TOKENS, TOKENS, 3), headOffset: 1, highlightRow: 0 }] },
    ],
  },
  interpretation: "A fully masked query carries no information from any token, in any head. Returning zeros and a flag keeps NaN out of the rest of the model; the flag tells callers the row is meaningless.",
  code: [
    { snippet: "resolve-mask", caption: "resolveAttentionMask: one mask from the options" },
    { snippet: "masked-softmax", caption: "maskedSoftmaxRows: fully masked rows first" },
  ],
  walkthrough: [
    { snippet: "resolve-mask", line: "masks.push(createCausalMask(queryCount));", explanation: "The causal mask depends only on positions, never on the head." },
    { snippet: "resolve-mask", line: "masks.push(createPaddingMask(options.keyPadding, queryCount));", explanation: "Padding keys blocked for every query." },
    { snippet: "resolve-mask", line: "return combineMasks(...masks);", explanation: "AND of all masks: a key survives only if every mask allows it. Rest parameters (`...masks`) accept any number." },
    { snippet: "masked-softmax", line: "const fullyMaskedRows = findFullyMaskedRows(allowed);", explanation: "Decided from the mask, not from the scores: a row is fully masked when no entry is true." },
    { snippet: "masked-softmax", line: "const weights = maskedScores.map((row, i) => (fullyMaskedRows[i] ? row.map(() => 0) : softmax(row)));", explanation: "The conditional skips softmax for flagged rows; every other row is an ordinary softmax." },
  ],
  sharedCode: [{ snippet: "create-causal-mask", caption: "createCausalMask" }, { snippet: "create-padding-mask", caption: "createPaddingMask" }, { snippet: "combine-masks", caption: "combineMasks" }],
  concepts: [
    { name: "Boolean matrices", why: "`boolean[][]` makes the meaning explicit (true = may attend) and cannot be confused with a weight." },
    { name: "Rest parameters and spread", why: "`combineMasks(...masks)` takes however many masks the options produced." },
    { name: "Conditional expressions in map", why: "`flagged ? zeros : softmax(row)` handles the special case per row without a separate loop." },
    { name: "Every and some", why: "`!row.some((entry) => entry)` reads as “no key is allowed”." },
  ],
  complexity: { time: "O(n²) to build and combine the masks; applying them is O(h · n²) over all heads.", auxiliary: "O(n²) for the combined mask and the additive bias (rebuilt per head here).", total: "O(n²) for the returned mask, plus O(n) for fullyMaskedRows.", note: "Real implementations build the mask once per batch and broadcast it over the heads instead of rebuilding it." },
  mistakes: [
    { mistake: "Combining masks with OR", consequence: "Future tokens leak through padding and padding leaks through causality." },
    { mistake: "Using j < i for causal masks", consequence: "Tokens may not attend to themselves, and the first token has no key at all." },
    { mistake: "Letting a fully masked row reach softmax", consequence: "0/0 = NaN, which spreads through W_O to every later layer." },
    { mistake: "Confusing conventions", consequence: "PyTorch's nn.MultiheadAttention uses True = blocked; this library uses True = allowed. Mixing them inverts the mask." },
  ],
  related: [
    { label: "Learn: masks in every head", href: `${LEARN}#masks` },
    { label: "Experiment: one head step by step", href: `${EXPERIMENT}#head` },
    { label: "Experiment: concatenation and Wᴼ", href: `${EXPERIMENT}#output` },
  ],
  quiz: arrange([
    { question: "Why do all heads share one mask?", options: ["Masks describe the sequence, not a head", "To save memory only", "Because heads are identical", "They do not"], answer: 0, explanation: "Padding and causality are properties of the tokens." },
    { question: "A fully masked query's final output, with bias b_O, is…", options: ["b_O", "0", "NaN", "the mean of the values"], answer: 0, explanation: "Zero head outputs, so Concat·W_O = 0, plus b_O." },
    { question: "How are a causal and a padding mask combined?", options: ["AND", "OR", "XOR", "Addition"], answer: 0, explanation: "Allowed only if both allow." },
    { question: "In this library, allowed[i][j] = true means…", options: ["query i may attend to key j", "key j is blocked", "j is padding", "the score is −∞"], answer: 0, explanation: "true = may attend." },
  ]),
};

// ── Lesson 7: positions ─────────────────────────────────────────────────────────

const ROPE_H2 = head(ROPE, 1);
const POSITIONS: MultiHeadLessonContent = {
  id: "positions",
  objectives: [
    "Add learned or sinusoidal positions to X exactly once, before the packed projection.",
    "Apply RoPE to each head's Q_i and K_i after the split, using the head's own width d_k.",
    "Leave V unrotated, and require an even d_k for RoPE.",
  ],
  concept: [
    "Additive methods (learned, sinusoidal) change the input: X = E + P. Done once, before the projections, every head's queries, keys and values automatically carry position. Adding P again inside a head would count position twice.",
    "RoPE changes nothing in X. It rotates each pair of a query's coordinates by an angle proportional to the token's position, and does the same to the keys, so a score depends on the offset between positions. It must run per head, after the split: its frequencies depend on the vector's width, and each head's vectors are d_k wide. Rotating the packed [n × h·d_k] matrix would give head 2 the frequencies meant for the end of one wide vector.",
    "Values are never rotated: RoPE should change which keys a query prefers, not the content that is mixed. And since rotations act on pairs, d_k must be even; the library refuses an odd d_k before computing anything.",
  ],
  connection: "The Learn lesson's “Where position enters” section draws the two paths; Experiment explorer 6 lets you switch between none, sinusoidal, learned and RoPE and inspect each head's rotated Q_i and K_i.",
  formula: {
    caption: "Where position enters",
    expression: "additive:  X = E + P   (once)   →   Q_i = X·Wq_i, K_i = X·Wk_i, V_i = X·Wv_i\nRoPE:  Q_i' = R(p)·Q_i,  K_i' = R(p)·K_i  (per head, width d_k),  V_i unchanged",
    where: [
      { symbol: "E, P", meaning: "token embeddings and position vectors [n × d_model]" },
      { symbol: "R(p)", meaning: "the rotation for position p, acting on pairs of coordinates" },
    ],
  },
  shapes: [
    ["E, P, X", "[n × d_model]", "additive positions"],
    ["Q_i, K_i (rotated)", "[n × d_k]", "RoPE, per head"],
    ["V_i", "[n × d_v]", "never rotated"],
  ],
  diagram: { caption: "Additive positions before the projection; RoPE after the split.", highlight: ["positions", "rope"] },
  worked: [
    { label: "sinusoidal X row t₀", working: "E[0] + PE(0)", result: row(SINUSOIDAL.input[0] ?? []) },
    { label: "RoPE: X unchanged", working: "addPositions(E, rope)", result: ROPE.positions === null ? "no positions added" : "positions added" },
    { label: "Q₂ row t₁ before / after", working: "rotated by position 1, width 4", result: `${row(ROPE_H2.query[1] ?? [])} → ${row(ROPE_H2.rotatedQuery?.[1] ?? [])}` },
    { label: "V₂ unchanged", working: "never rotated", result: row(ROPE_H2.value[1] ?? []) },
    { label: "8 heads of d_k = 1 with RoPE", working: "odd width", result: errorText(() => multiHeadAttention(X, W, { dModel: 8, heads: 8 }, { position: { method: "rope" } })) },
  ],
  trace: {
    snippet: "apply-rotary-positions",
    caption: "applyRotaryPositions(Q₂, K₂, rope): head 2 of the worked example",
    steps: [
      { line: 'if (position.method !== "rope") return null;', title: "Only for RoPE", note: "For none, learned and sinusoidal, nothing happens here: position (if any) was already added to X.", tensors: [], values: [{ label: "position.method", value: "\"rope\"" }] },
      { line: "if (q.columns % 2 !== 0) {", title: "Pairs need an even width", note: "d_k = 4: two pairs per vector.", tensors: [], values: [{ label: "d_k", value: "4" }] },
      ...[0, 1, 2].map((p) => ({
        line: "query: query.map((row, i) => applyRoPE(row, i, options)),",
        title: `Rotate query row t${"₀₁₂"[p]} by position ${p}`,
        note: p === 0 ? "Position 0: angle 0, the row is unchanged." : `${row(ROPE_H2.query[p] ?? [])} → ${row(ROPE_H2.rotatedQuery?.[p] ?? [])}.`,
        tensors: [
          { tensor: tensor("Q_2", ROPE_H2.query, TOKENS, cols("c", 4)), headOffset: 1, highlightRow: p },
          { tensor: tensor("Q_2 rotated", ROPE_H2.rotatedQuery ?? [], TOKENS, cols("c", 4), 3), headOffset: 1, highlightRow: p },
        ],
      })),
      { line: "key: key.map((row, j) => applyRoPE(row, j, options)),", title: "Keys rotated the same way", note: "Each key row by its own position; V₂ is not touched.", tensors: [{ tensor: tensor("K_2 rotated", ROPE_H2.rotatedKey ?? [], TOKENS, cols("c", 4), 3), headOffset: 1 }, { tensor: tensor("V_2", ROPE_H2.value, TOKENS, cols("c", 4), 0), headOffset: 1 }] },
    ],
  },
  interpretation: "One place per method: additive positions in `addPositions`, rotations in `applyRotaryPositions` inside each head. A `PositionOption` holds exactly one method, so the two can never be combined by accident.",
  code: [
    { snippet: "add-positions", caption: "addPositions: X = E + P, once" },
    { snippet: "apply-rotary-positions", caption: "applyRotaryPositions: per head" },
  ],
  walkthrough: [
    { snippet: "add-positions", line: "positions = createPositionalEncodingMatrix(e.rows, e.columns, position.base);", explanation: "Sinusoidal vectors for every position, as wide as the embeddings." },
    { snippet: "add-positions", line: "positions = copyRows(position.table.slice(0, e.rows));", explanation: "A learned table must have a row per position; the first n rows are used." },
    { snippet: "add-positions", line: "return { input: positions ? addPositionalEncodings(embeddings, positions) : copyRows(embeddings), positions };", explanation: "For none and RoPE nothing is added: X = E (a copy, so the input is never shared)." },
    { snippet: "multi-head-attention", line: "const { input, positions } = addPositions(embeddings, position);", explanation: "Step 1 of the layer, before the packed projection." },
    { snippet: "multi-head-attention", line: "const rotated = applyRotaryPositions(query, key, position);", explanation: "Inside the per-head loop, on Q_i and K_i only." },
    { snippet: "apply-rotary-positions", line: "query: query.map((row, i) => applyRoPE(row, i, options)),", explanation: "Row i is rotated by position i; the row index IS the position." },
  ],
  sharedCode: [{ snippet: "applyRoPE", caption: "applyRoPE, from the Positional Encoding course" }],
  concepts: [
    { name: "Discriminated unions", why: "`PositionOption` is a union tagged by `method`. After `position.method === \"learned\"`, TypeScript knows `position.table` exists; for other methods it does not." },
    { name: "Narrowing with early return", why: "`if (position.method !== \"rope\") return null;` leaves only the RoPE case for the rest of the function." },
    { name: "null as “not applicable”", why: "Returning `null` (not an empty matrix) says clearly that no rotation happened; callers use `rotated?.query ?? query`." },
  ],
  complexity: { time: "Additive: O(n · d_model) once. RoPE: O(h · n · d_k) per Q and K (a constant number of multiplications per pair).", auxiliary: "O(n · d_model) for P, or O(n · d_k) per head for the rotated copies.", total: "The same, plus the returned matrices.", note: "Both are small next to the O(h · n² · d_k) of the scores." },
  mistakes: [
    { mistake: "Adding positions inside each head as well as to X", consequence: "Position is counted twice." },
    { mistake: "Rotating the packed Q before splitting", consequence: "Each head gets frequencies for the wrong width; relative-position behaviour no longer holds per head." },
    { mistake: "Rotating V", consequence: "The mixed content itself changes with position, which RoPE is designed to avoid." },
    { mistake: "Allowing an odd d_k", consequence: "The last coordinate has no partner to rotate with." },
  ],
  related: [
    { label: "Learn: where position enters", href: `${LEARN}#positions` },
    { label: "Experiment: complete layer", href: `${EXPERIMENT}#pipeline` },
  ],
  quiz: arrange([
    { question: "Where are sinusoidal positions added in multi-head attention?", options: ["Once, to X, before the projections", "In every head after the split", "To V only", "After W_O"], answer: 0, explanation: "Every head then sees them." },
    { question: "Why must RoPE run after the split?", options: ["Its frequencies depend on each head's width d_k", "Because X is too wide", "To save time", "It does not matter"], answer: 0, explanation: "Each head's vectors are d_k wide." },
    { question: "Which tensors does RoPE rotate?", options: ["Q_i and K_i", "Q_i, K_i and V_i", "X", "The output"], answer: 0, explanation: "Values are never rotated." },
    { question: "d_model = 8, h = 8, RoPE. What happens?", options: ["Refused: d_k = 1 is odd", "Works with d_k = 1", "RoPE is skipped", "d_k becomes 2"], answer: 0, explanation: "Rotations need pairs." },
  ]),
};

// ── Lesson 8: concatenation ─────────────────────────────────────────────────────

const CONCATENATION: MultiHeadLessonContent = {
  id: "concatenation",
  objectives: [
    "Join h head outputs [n × d_v] into one [n × h·d_v] matrix, row by row.",
    "Explain why concatenation is not averaging, and why the head order must match W_O.",
    "Refuse heads of different shapes.",
  ],
  concept: [
    "After attention, each head has an [n × d_v] output. `concatenateHeads` places them side by side: row i of the result is head 1's row i, then head 2's row i, and so on. Like splitting, it computes nothing; it is the inverse of `splitHeads`.",
    "Concatenating keeps every head's numbers separate and in a known place. Averaging would add them together into d_v numbers: opposite outputs would cancel and nothing downstream could tell which head said what. Wᴼ relies on the order: its rows h·d_v … (h+1)·d_v − 1 multiply head h's numbers.",
    "All heads must have the same shape, the same tokens and the same width, or the rows would not line up.",
  ],
  connection: "The Learn lesson's “Concatenation” figure slides the heads together; Experiment explorer 5 animates it and compares the result with an average.",
  formula: {
    caption: "Concatenation",
    expression: "Concat(head_1, …, head_h)[r] = [head_1[r] | head_2[r] | … | head_h[r]]",
    where: [
      { symbol: "head_i[r]", meaning: "row r (token r) of head i's output, d_v numbers" },
      { symbol: "|", meaning: "join side by side" },
    ],
  },
  shapes: [
    ["heads", "h × [n × d_v]", "every head's output"],
    ["result", "[n × h·d_v]", "the input of W_O"],
  ],
  diagram: { caption: "Concatenation joins the heads before W_O.", highlight: ["concat"] },
  worked: [
    { label: "head₁", working: "A₁·V₁", result: matrix(H1.output) },
    { label: "head₂", working: "A₂·V₂", result: matrix(H2.output) },
    { label: "Concat row t₀", working: "head₁[0] | head₂[0]", result: row(RESULT.concatenated[0] ?? []) },
    { label: "split(Concat) = heads", working: "inverse", result: JSON.stringify(splitHeads(RESULT.concatenated, 2)) === JSON.stringify([H1.output, H2.output]) ? "identical" : "different" },
    { label: "mismatched heads", working: "[1 × 2] and [1 × 1]", result: errorText(() => concatenateHeads([[[1, 2]], [[3]]])) },
  ],
  trace: {
    snippet: "concatenate-heads",
    caption: "concatenateHeads([head₁, head₂]) on the worked example",
    steps: [
      { line: 'const shape = assertMatrixShape(first, "Head 1");', title: "Every head must match head 1", note: "Both are [3 × 4].", tensors: [{ tensor: tensor("head_1", H1.output, TOKENS, cols("c", 4), 3), headOffset: 0 }, { tensor: tensor("head_2", H2.output, TOKENS, cols("c", 4), 3), headOffset: 1 }] },
      ...[0, 1, 2].map((r) => ({
        line: "return first.map((_, row) => heads.flatMap((head) => head[row] ?? []));",
        title: `row = ${r}`,
        note: `flatMap joins head₁[${r}] and head₂[${r}] into one row of 8.`,
        tensors: [
          { tensor: tensor("head_1", H1.output, TOKENS, cols("c", 4), 3), headOffset: 0, highlightRow: r },
          { tensor: tensor("head_2", H2.output, TOKENS, cols("c", 4), 3), headOffset: 1, highlightRow: r },
          { tensor: tensor("Concat", RESULT.concatenated.slice(0, r + 1), TOKENS.slice(0, r + 1), C8, 3), groupWidth: 4, highlightRow: r },
        ],
      })),
    ],
  },
  interpretation: "Concat holds exactly the 24 numbers of the two heads, each in a fixed column. Only W_O, next, combines them.",
  code: [{ snippet: "concatenate-heads", caption: "concatenateHeads" }],
  walkthrough: [
    { snippet: "concatenate-heads", line: "const first = heads[0];", explanation: "With `noUncheckedIndexedAccess`, `heads[0]` may be undefined; the next line checks it." },
    { snippet: "concatenate-heads", line: 'if (first === undefined) throw new AttentionError("invalid-heads", "There must be at least one head to concatenate.");', explanation: "After this check TypeScript narrows `first` to a matrix." },
    { snippet: "concatenate-heads", line: "if (s.rows !== shape.rows || s.columns !== shape.columns) {", explanation: "Every head must be exactly as tall and as wide as head 1." },
    { snippet: "concatenate-heads", line: 'assertDimension(heads.length * shape.columns, "The concatenated width h·d");', explanation: "The result's width is checked against the library limit before it is built." },
    { snippet: "concatenate-heads", line: "return first.map((_, row) => heads.flatMap((head) => head[row] ?? []));", explanation: "For each row index, `flatMap` concatenates that row of every head, in head order." },
  ],
  sharedCode: [{ snippet: "split-heads", caption: "splitHeads, the inverse" }],
  concepts: [
    { name: "flatMap", why: "Maps each head to its row and flattens one level: exactly “join side by side”." },
    { name: "Type narrowing after a check", why: "`if (first === undefined) throw …` lets the compiler treat `first` as defined afterwards." },
    { name: "forEach for validation", why: "Checks every head without building anything; the first mismatch throws." },
  ],
  complexity: { time: "O(n · h·d_v): every number copied once.", auxiliary: "O(1) beyond the result.", total: "O(n · h·d_v) for the returned matrix.", note: "Tensor libraries do this with a transpose and a reshape, often without copying." },
  mistakes: [
    { mistake: "Stacking heads as extra rows", consequence: "h·n rows: the heads look like more tokens." },
    { mistake: "Interleaving the heads' columns", consequence: "Right numbers, wrong places: W_O's rows no longer match the heads." },
    { mistake: "Averaging instead of concatenating", consequence: "Width d_v instead of h·d_v; heads can cancel and can no longer be told apart." },
  ],
  related: [
    { label: "Learn: concatenation", href: `${LEARN}#concatenation` },
    { label: "Experiment: concatenation and Wᴼ", href: `${EXPERIMENT}#output` },
  ],
  quiz: arrange([
    { question: "Concat of 4 heads of [10 × 16] has shape…", options: ["[10 × 64]", "[40 × 16]", "[10 × 16]", "[4 × 160]"], answer: 0, explanation: "Side by side: h·d_v = 64." },
    { question: "How many multiplications does concatenation do?", options: ["None", "n · h · d_v", "h", "n²"], answer: 0, explanation: "It only rearranges." },
    { question: "Why must the head order match W_O?", options: ["W_O's rows are grouped by head", "Softmax requires it", "It does not matter", "Masks depend on it"], answer: 0, explanation: "Rows h·d_v … (h+1)·d_v − 1 multiply head h." },
    { question: "Two heads output [1, −1] and [−1, 1] for a token. Their average is…", options: ["[0, 0]: the information cancels", "[1, −1, −1, 1]", "[1, 1]", "Undefined"], answer: 0, explanation: "Which is why heads are concatenated, not averaged." },
  ]),
};

// ── Lesson 9: output projection ─────────────────────────────────────────────────

const WO_TERMS = (RESULT.concatenated[2] ?? []).map((v, r) => v * (W.wo[r]?.[0] ?? 0));
const OUTPUT_PROJECTION: MultiHeadLessonContent = {
  id: "output-projection",
  objectives: [
    "Compute output = Concat·Wᴼ + b_O with `linearProjection`.",
    "Split one output feature into each head's contribution.",
    "Explain why a fully masked query's output is exactly b_O.",
  ],
  concept: [
    "Wᴼ [h·d_v × d_model] is the only step that combines the heads. Output feature j of token r is Σ_k Concat[r][k] · Wᴼ[k][j]: a weighted sum over every head's numbers. Grouping the terms by head shows how much each head contributed, positively or negatively.",
    "The result is back at width d_model, the shape of X, so the layer's output can be added to its input (the residual connection of a Transformer block). The bias b_O [d_model] is added to every row.",
    "Because Wᴼ is applied to every row the same way, a fully masked query, whose concatenated row is all 0, gets exactly b_O. The layer does not invent information for it; downstream code can use `fullyMaskedRows` to ignore it.",
  ],
  connection: "The Learn lesson's “Output projection” section shows Wᴼ mixing features; Experiment explorer 5 lets you edit Wᴼ and b_O and shows each head's share of every output feature.",
  formula: {
    caption: "The output projection",
    expression: "output = Concat · Wᴼ + b_O\noutput[r][j] = Σ_heads Σ_c head_h[r][c] · Wᴼ[h·d_v + c][j] + b_O[j]",
    where: [
      { symbol: "Wᴼ", meaning: "[h·d_v × d_model], learned" },
      { symbol: "b_O", meaning: "[d_model], optional, added to every row" },
    ],
  },
  shapes: [
    ["Concat", "[n × h·d_v]", ""],
    ["Wᴼ / b_O", "[h·d_v × d_model] / [d_model]", ""],
    ["output", "[n × d_model]", "the shape of X"],
  ],
  diagram: { caption: "Wᴼ is the only step that mixes the heads.", highlight: ["output"] },
  worked: [
    { label: "Concat row t₂", working: "head₁ | head₂", result: row(RESULT.concatenated[2] ?? []) },
    { label: "Wᴼ column 0", working: "1 at rows 0 and 4", result: row(column(W.wo, 0)) },
    { label: "output[t₂][0] terms", working: "Concat[2][k] · Wᴼ[k][0]", result: row(WO_TERMS) },
    { label: "by head", working: "head 1 + head 2", result: `${num(WO_TERMS.slice(0, 4).reduce((a, b) => a + b, 0))} + ${num(WO_TERMS.slice(4).reduce((a, b) => a + b, 0))} = ${num(RESULT.output[2]?.[0] ?? 0)}` },
    { label: "fully masked t₀ + b_O", working: "0·Wᴼ + b_O", result: row(MASKED_BIAS.output[0] ?? []) },
  ],
  trace: {
    snippet: "linear-projection",
    caption: "linearProjection(Concat, Wᴼ, b_O) for the fully masked example",
    steps: [
      { line: "const projected = matrixMultiply(input, weights);", title: "Concat·Wᴼ", note: "Row t₀ of Concat is all 0, so its product row is all 0.", tensors: [{ tensor: tensor("Concat", MASKED_BIAS.concatenated, TOKENS, C8, 3), groupWidth: 4, highlightRow: 0 }, { tensor: tensor("Concat·W^O", linearProjection(MASKED_BIAS.concatenated, W.wo), TOKENS, D8, 3), highlightRow: 0 }] },
      { line: "if (bias.length !== width) {", title: "One bias value per output column", note: "b_O has 8 values for 8 output features.", tensors: [], values: [{ label: "b_O", value: row(BIAS) }] },
      { line: "return projected.map((row) => row.map((value, j) => value + (bias[j] ?? 0)));", title: "Add b_O to every row", note: "Row t₀ becomes exactly b_O.", tensors: [{ tensor: tensor("output", MASKED_BIAS.output, TOKENS, D8, 3), highlightRow: 0 }] },
    ],
  },
  interpretation: "Every output feature is a mix of both heads' numbers; the sum-and-difference Wᴼ of the example makes features 0–3 add the heads and 4–7 subtract them.",
  code: [
    { snippet: "multi-head-attention", caption: "Step 7 of multiHeadAttention" },
    { snippet: "linear-projection", caption: "linearProjection" },
  ],
  walkthrough: [
    { snippet: "multi-head-attention", line: "const output = linearProjection(concatenated, weights.wo, weights.bo);", explanation: "The same projection function as Q, K and V, with the optional bias." },
    { snippet: "assert-multi-head-weights", line: 'assertWeightShape(weights.wo, "W_O", heads * dV, dModel);', explanation: "W_O must be [h·d_v × d_model], checked before the layer runs." },
    { snippet: "assert-multi-head-weights", line: 'assertBiasLength(weights.bo, "b_O", dModel);', explanation: "b_O, if given, needs d_model values." },
    { snippet: "linear-projection", line: "if (bias === undefined) return projected;", explanation: "No bias: the product is the result." },
    { snippet: "linear-projection", line: "return projected.map((row) => row.map((value, j) => value + (bias[j] ?? 0)));", explanation: "Bias index j is the output column, never the row." },
  ],
  sharedCode: [{ snippet: "assert-multi-head-weights", caption: "assertMultiHeadWeights" }],
  concepts: [
    { name: "Reusing one function for four projections", why: "`linearProjection` computes Q, K, V and the output; one tested implementation instead of four." },
    { name: "Optional parameters", why: "`bias?: Vector` makes the bias optional; the early return handles its absence." },
    { name: "Index meaning in nested map", why: "In `row.map((value, j) => …)` the inner index is the column, which is what makes the bias per feature." },
  ],
  complexity: { time: "O(n · h·d_v · d_model) multiplications.", auxiliary: "O(n · d_model) for the product before the bias (the result).", total: "O(n · d_model) returned.", note: "With h·d_v = d_model this is n · d_model², the same as one more projection." },
  mistakes: [
    { mistake: "Adding b_O[0] (or b_O[row]) to every value", consequence: "The bias is per output feature; other indexings shift features unevenly." },
    { mistake: "Leaving W_O out", consequence: "The heads are never combined; the output width is h·d_v, which may not even equal d_model." },
    { mistake: "Expecting a fully masked row to be 0 with a bias", consequence: "It is b_O; check `fullyMaskedRows` instead of testing for zeros." },
  ],
  related: [
    { label: "Learn: output projection", href: `${LEARN}#output-projection` },
    { label: "Experiment: concatenation and Wᴼ", href: `${EXPERIMENT}#output` },
  ],
  quiz: arrange([
    { question: "W_O for h = 8, d_v = 64, d_model = 512 has shape…", options: ["[512 × 512]", "[64 × 512]", "[8 × 512]", "[512 × 64]"], answer: 0, explanation: "[h·d_v × d_model] = [512 × 512]." },
    { question: "Which step combines information from different heads?", options: ["W_O", "Concatenation", "Splitting", "The mask"], answer: 0, explanation: "Concatenation only places them side by side." },
    { question: "b_O = [1, 2]. A fully masked query's output is…", options: ["[1, 2]", "[0, 0]", "NaN", "[3, 3]"], answer: 0, explanation: "0·W_O + b_O." },
    { question: "Why is the output d_model wide?", options: ["So it can be added to X in the residual connection", "Because of softmax", "Because h·d_v is always d_model", "For the mask"], answer: 0, explanation: "Same shape as the layer's input." },
  ]),
};

// ── Lesson 10: the complete layer ───────────────────────────────────────────────

const COMPLETE: MultiHeadLessonContent = {
  id: "complete-layer",
  objectives: [
    "Assemble the complete layer from the tested steps, in the right order.",
    "Validate every input before any matrix is allocated.",
    "Return every intermediate result from a pure function.",
  ],
  concept: [
    "`multiHeadAttention(embeddings, weights, config, options)` is the whole layer: validate, add positions once, one packed projection, split, per-head RoPE (if chosen), per-head attention with the shared mask, concatenate, project with Wᴼ. Each step is a function from an earlier lesson.",
    "All checks run first: the configuration, the embeddings' width, every weight's shape, the total size of the attention matrices, and RoPE's even width. A bad call fails before any work, with an `AttentionError` naming the problem.",
    "The function returns every intermediate result (positions, packed projections, each head's scores, weights and outputs, the concatenation, the output, fully masked rows) as new arrays. Inputs are never modified. The Learn figures, the Experiment lab and this course all read the same result.",
  ],
  connection: "Every Learn figure of this module is computed from this function; Experiment explorer 6 runs it with your configuration and lets you inspect every stage.",
  formula: {
    caption: "Multi-head attention",
    expression: "head_i = softmax((X·Wq_i)(X·Wk_i)ᵀ / √d_k + M) · X·Wv_i\nMultiHead(X) = Concat(head_1, …, head_h) · Wᴼ + b_O",
    where: [
      { symbol: "X", meaning: "embeddings plus positions (if additive), [n × d_model]" },
      { symbol: "M", meaning: "the shared mask" },
      { symbol: "Wᴼ, b_O", meaning: "the output projection and bias" },
    ],
  },
  shapes: [
    ["embeddings", "[n × d_model]", "before positions"],
    ["weights", "Wq, Wk [d_model × h·d_k], Wv [d_model × h·d_v], Wᴼ [h·d_v × d_model]", "packed"],
    ["output", "[n × d_model]", "plus every intermediate result"],
  ],
  diagram: { caption: "The whole layer, every stage.", highlight: ["positions", "project", "split", "rope", "attention", "mask", "concat", "output"] },
  worked: [
    { label: "validate", working: "d_model 8, h 2, weights, entries", result: "✓ d_k = d_v = 4" },
    { label: "packed Q, K, V", working: "[3 × 8] each", result: `K row t₀ = ${row(PACKED.key[0] ?? [])}` },
    { label: "head outputs", working: "row t₀", result: `${row(H1.output[0] ?? [])} | ${row(H2.output[0] ?? [])}` },
    { label: "output (no mask)", working: "Concat·Wᴼ", result: matrix(RESULT.output) },
    { label: "output (causal), t₀", working: "checked by hand", result: row(CAUSAL.output[0] ?? []) },
  ],
  trace: {
    snippet: "multi-head-attention",
    caption: "multiHeadAttention(X, W, { dModel: 8, heads: 2 }): every step",
    steps: [
      { line: "const resolved = validateMultiHeadConfig(config);", title: "Validate the configuration", note: "d_k = d_v = 4.", tensors: [], values: [{ label: "resolved", value: "{ dModel: 8, heads: 2, dK: 4, dV: 4 }" }] },
      { line: 'assertEntries(heads * e.rows, e.rows, "The attention matrices of all heads");', title: "Check the total size first", note: "2 heads × 3 × 3 = 18 numbers: far below the limit.", tensors: [] },
      { line: "const { input, positions } = addPositions(embeddings, position);", title: "1 · Positions", note: "None here: X = E.", tensors: [{ tensor: tensor("X", RESULT.input, TOKENS, D8, 0) }] },
      { line: "const projected = createQueryKeyValue(input, {", title: "2 · Packed projections", note: "Q, K, V for both heads.", tensors: [{ tensor: tensor("K", PACKED.key, TOKENS, C8, 0), groupWidth: 4 }] },
      { line: "const queries = splitHeads(projected.query, heads);", title: "3 · Split", note: "Each head takes its 4 columns.", tensors: [{ tensor: tensor("Q_1", H1.query, TOKENS, cols("c", 4), 0), headOffset: 0 }, { tensor: tensor("Q_2", H2.query, TOKENS, cols("c", 4), 0), headOffset: 1 }] },
      { line: "const attention = scaledDotProductAttention(rotated?.query ?? query, rotated?.key ?? key, value, options);", title: "4–5 · Attention in every head", note: "Two weight matrices, one per head.", tensors: [{ tensor: tensor("A_1", H1.weights, TOKENS, TOKENS, 3), headOffset: 0 }, { tensor: tensor("A_2", H2.weights, TOKENS, TOKENS, 3), headOffset: 1 }] },
      { line: "const concatenated = concatenateHeads(headResults.map((result) => result.output));", title: "6 · Concatenate", note: "[3 × 8].", tensors: [{ tensor: tensor("Concat", RESULT.concatenated, TOKENS, C8, 3), groupWidth: 4 }] },
      { line: "const output = linearProjection(concatenated, weights.wo, weights.bo);", title: "7 · Wᴼ", note: "Back to d_model = 8.", tensors: [{ tensor: tensor("output", RESULT.output, TOKENS, D8, 3) }] },
    ],
  },
  interpretation: "About forty lines of orchestration on top of tested single-head functions: the multi-head layer is mostly about putting the right slices in the right place.",
  code: [
    { snippet: "multi-head-attention", caption: "multiHeadAttention" },
    { snippet: "multi-head-result", caption: "MultiHeadResult: what it returns" },
  ],
  walkthrough: [
    { snippet: "multi-head-attention", line: "const resolved = validateMultiHeadConfig(config);", explanation: "First line: an impossible configuration never gets further." },
    { snippet: "multi-head-attention", line: "assertMultiHeadWeights(weights, resolved);", explanation: "Every weight's shape, before any product." },
    { snippet: "multi-head-attention", line: 'if (position.method === "rope" && dK % 2 !== 0) {', explanation: "RoPE's requirement checked up front, not discovered inside the first head." },
    { snippet: "multi-head-attention", line: "const { input, positions } = addPositions(embeddings, position);", explanation: "Positions once, before projecting." },
    { snippet: "multi-head-attention", line: "const concatenated = concatenateHeads(headResults.map((result) => result.output));", explanation: "Join every head's output." },
    { snippet: "multi-head-attention", line: "const output = linearProjection(concatenated, weights.wo, weights.bo);", explanation: "The only mixing of heads." },
    { snippet: "multi-head-attention", line: "fullyMaskedRows: headResults[0]?.fullyMaskedRows ?? [],", explanation: "The same in every head, so head 1's flags describe the layer." },
  ],
  sharedCode: [{ snippet: "assert-multi-head-weights", caption: "assertMultiHeadWeights" }, { snippet: "assertEntries", caption: "assertEntries" }],
  concepts: [
    { name: "Pure functions", why: "Same inputs, same result; no hidden state. That is why one call can feed the lesson figures, the lab and the tests." },
    { name: "Validation before allocation", why: "Cheap checks on shapes and sizes run first, so invalid input never triggers large allocations." },
    { name: "Default parameters", why: "`options: MultiHeadOptions = {}` and `options.position ?? { method: \"none\" }` give sensible defaults without overloads." },
    { name: "Returning intermediate results", why: "An object with named fields documents each stage and lets callers show any of them." },
  ],
  complexity: { time: "O(n · d_model · h·(2d_k + d_v) + h · n² · (d_k + d_v) + n · h·d_v · d_model).", auxiliary: "O(n · h·(2d_k + d_v) + h · n²): projections and every head's matrices.", total: "The same: every intermediate is returned, so auxiliary and returned storage coincide here.", note: "Returning intermediates costs memory a production kernel would not spend." },
  mistakes: [
    { mistake: "Averaging heads instead of concatenating", consequence: "Wrong width for W_O and lost head identity." },
    { mistake: "Joining heads in a different order from the split", consequence: "W_O's rows meet the wrong heads." },
    { mistake: "Validating lazily, inside the loop", consequence: "Some heads run before a bad weight is found: wasted work and confusing errors." },
  ],
  related: [
    { label: "Learn: the whole module", href: LEARN },
    { label: "Experiment: complete layer", href: `${EXPERIMENT}#pipeline` },
  ],
  quiz: arrange([
    { question: "In what order does the layer apply these steps?", options: ["positions → packed projection → split → attention → concat → W_O", "split → positions → W_O → attention", "attention → split → concat", "W_O → concat → attention"], answer: 0, explanation: "As in multiHeadAttention." },
    { question: "Why validate everything before computing?", options: ["Fail fast with a clear reason, before allocating", "It is faster to compute twice", "TypeScript requires it", "To change the inputs"], answer: 0, explanation: "Errors name the problem." },
    { question: "With h = 1 the layer is…", options: ["single-head attention followed by W_O", "undefined", "the identity", "twice as expensive"], answer: 0, explanation: "A reference test checks this." },
    { question: "Does multiHeadAttention modify its inputs?", options: ["No, it returns new arrays", "Yes, X", "Only the weights", "Only with RoPE"], answer: 0, explanation: "A pure function." },
  ]),
};

// ── Lesson 11: cost ─────────────────────────────────────────────────────────────

const COST_LESSON_COST = multiHeadAttentionCost(3, CONFIG);
const COST: MultiHeadLessonContent = {
  id: "cost",
  objectives: [
    "Count the parameters: 4·d_model² weights when d_k = d_v = d_model / h, whatever h is.",
    "Count the multiplications of each step, and see which grow with n².",
    "Estimate memory: parameters versus activations, and the h·n² attention matrices.",
  ],
  concept: [
    "Parameters: Wq, Wk, Wv hold d_model · h·(2d_k + d_v) numbers and Wᴼ h·d_v · d_model; biases add h·(2d_k + d_v) + d_model. With the default widths that is 4·d_model² + 4·d_model: more heads means narrower heads, not more parameters.",
    "Multiplications: projections n · d_model · h·(2d_k + d_v) and Wᴼ n · h·d_v · d_model grow linearly with n; scores and A·V, h · n² · (d_k + d_v), grow with n². For long sequences the n² terms dominate.",
    "Memory: the parameters are stored once; activations grow with the batch and with n, and the h attention matrices of n² numbers each are the part that explodes. These are simplified counts of multiplications and stored numbers, not measured speed: real kernels fuse steps and may never store the n × n matrices.",
  ],
  connection: "The Learn lesson's “Cost” section plots the n² share; Experiment explorer 1 computes these counts for any configuration, from the lesson example to GPT-2 small.",
  formula: {
    caption: "Counts for one layer and one sequence",
    expression: "parameters = d_model·h·(2d_k + d_v) + h·d_v·d_model (+ biases)\nmultiplications = n·d_model·h·(2d_k + d_v) + h·n²·(d_k + d_v) + n·h·d_v·d_model\nattention matrices = h · n²",
    where: [
      { symbol: "n", meaning: "sequence length" },
      { symbol: "h, d_k, d_v", meaning: "heads and per-head widths" },
    ],
  },
  shapes: [
    ["parameters", "number", "learned values"],
    ["multiplications", "number", "per sequence"],
    ["memory", "bytes", "values × bytes per value"],
  ],
  diagram: { caption: "Where the work and the memory go.", highlight: ["cost"] },
  worked: [
    { label: "parameters (lesson)", working: "4 · 8² + 4 · 8", result: String(multiHeadParameterCount(CONFIG).total) },
    { label: "multiplications (lesson)", working: "576 + 144 + 192", result: String(COST_LESSON_COST.totalMultiplications) },
    { label: "base Transformer", working: "d_model 512, h 8", result: `${multiHeadParameterCount({ dModel: 512, heads: 8 }).total.toLocaleString("en-US")} parameters` },
    { label: "n = 512 → 1024", working: "n² terms", result: `${(multiHeadAttentionCost(1024, { dModel: 512, heads: 8 }).attentionMultiplications / multiHeadAttentionCost(512, { dModel: 512, heads: 8 }).attentionMultiplications).toFixed(0)}× (projections ${(multiHeadAttentionCost(1024, { dModel: 512, heads: 8 }).projectionMultiplications / multiHeadAttentionCost(512, { dModel: 512, heads: 8 }).projectionMultiplications).toFixed(0)}×)` },
    { label: "activations, n 4096, h 32, fp16", working: "attention matrices", result: `${(multiHeadMemoryEstimate(4096, { dModel: 4096, heads: 32 }, { bytesPerValue: 2 }).attentionValues * 2 / 2 ** 30).toFixed(1)} GiB per sequence and layer` },
  ],
  trace: {
    snippet: "multi-head-attention-cost",
    caption: "multiHeadAttentionCost(3, { dModel: 8, heads: 2 })",
    steps: [
      { line: "const perHead = attentionCost(sequenceLength, dModel, dK, dV);", title: "One head's counts", note: "The single-head formulas with d_k = d_v = 4.", tensors: [], values: [{ label: "projections", value: String(COST_LESSON_COST.perHead.projectionMultiplications) }, { label: "scores", value: String(COST_LESSON_COST.perHead.scoreMultiplications) }] },
      { line: "const projectionMultiplications = h * perHead.projectionMultiplications;", title: "× h", note: "2 × 288 = 576.", tensors: [], values: [{ label: "projections", value: String(COST_LESSON_COST.projectionMultiplications) }] },
      { line: "const scoreMultiplications = h * perHead.scoreMultiplications;", title: "Scores in every head", note: "2 · 3² · 4 = 72.", tensors: [], values: [{ label: "scores", value: String(COST_LESSON_COST.scoreMultiplications) }] },
      { line: "const outputProjectionMultiplications = n * h * dV * dModel;", title: "Wᴼ", note: "3 · 8 · 8 = 192.", tensors: [], values: [{ label: "W_O", value: String(COST_LESSON_COST.outputProjectionMultiplications) }] },
      { line: "if (!Number.isSafeInteger(totalMultiplications)) {", title: "Refuse counts too large to be exact", note: "Above 2⁵³ a JavaScript number can no longer count every integer.", tensors: [], values: [{ label: "total", value: String(COST_LESSON_COST.totalMultiplications) }] },
    ],
  },
  interpretation: "The quadratic terms are small for 3 tokens and dominant for thousands. Parameters do not depend on n at all.",
  code: [
    { snippet: "multi-head-parameter-count", caption: "multiHeadParameterCount" },
    { snippet: "multi-head-attention-cost", caption: "multiHeadAttentionCost" },
    { snippet: "multi-head-memory-estimate", caption: "multiHeadMemoryEstimate" },
  ],
  walkthrough: [
    { snippet: "multi-head-parameter-count", line: "const projectionWeights = dModel * h * (2 * dK + dV);", explanation: "Wq and Wk have h·d_k columns, Wv h·d_v, each with d_model rows." },
    { snippet: "multi-head-parameter-count", line: "const outputWeights = h * dV * dModel;", explanation: "W_O is [h·d_v × d_model], not necessarily square." },
    { snippet: "multi-head-parameter-count", line: "const biases = options.bias === false ? 0 : h * (2 * dK + dV) + dModel;", explanation: "Biases are on by default, as in PyTorch." },
    { snippet: "multi-head-attention-cost", line: "const scoreMultiplications = h * perHead.scoreMultiplications;", explanation: "h · n² · d_k: the quadratic term." },
    { snippet: "multi-head-memory-estimate", line: "const attentionValues = batch * h * n * n;", explanation: "One n × n weight matrix per head and sequence." },
    { snippet: "multi-head-memory-estimate", line: "const activationBytes = activationValues * bytesPerValue;", explanation: "Numbers × bytes: 4 for 32-bit, 2 for 16-bit floats." },
  ],
  sharedCode: [],
  concepts: [
    { name: "Number.isSafeInteger", why: "JavaScript numbers are 64-bit floats; above 2⁵³ − 1 consecutive integers can no longer all be represented, so huge counts are refused rather than rounded." },
    { name: "Options objects", why: "`{ batch, bytesPerValue, bias }` with defaults keeps call sites readable: `multiHeadMemoryEstimate(n, config, { batch: 8 })`." },
    { name: "Formulas as code", why: "Each count is one line mirroring the formula, so a reader can check it against the maths." },
  ],
  complexity: { time: "O(1): a fixed number of arithmetic operations, whatever the sizes.", auxiliary: "O(1).", total: "O(1): a small object of counts.", note: "Counting is cheap even for configurations whose matrices could never be built." },
  mistakes: [
    { mistake: "Assuming more heads means more parameters", consequence: "With default widths the parameters are identical for any h." },
    { mistake: "Treating W_O as d_model × d_model", consequence: "Wrong whenever h·d_v ≠ d_model." },
    { mistake: "Reading multiplication counts as runtime", consequence: "Memory traffic, kernels and precision decide real speed." },
  ],
  related: [
    { label: "Learn: cost", href: `${LEARN}#cost` },
    { label: "Experiment: configuration and shapes", href: `${EXPERIMENT}#shapes` },
  ],
  quiz: arrange([
    { question: "d_model = 1024, default widths, no biases. Parameters for h = 16?", options: ["4 · 1024²", "16 · 4 · 1024²", "1024²", "4 · 1024² / 16"], answer: 0, explanation: "Independent of h." },
    { question: "Which term grows with n²?", options: ["Scores and A·V", "The projections", "W_O", "The parameters"], answer: 0, explanation: "h · n² · (d_k + d_v)." },
    { question: "Doubling n multiplies the attention matrices' size by…", options: ["4", "2", "8", "1"], answer: 0, explanation: "n² numbers per head." },
    { question: "Why refuse counts that are not safe integers?", options: ["They could not be represented exactly", "They are negative", "They are slow", "TypeScript forbids them"], answer: 0, explanation: "Above 2⁵³ integers are rounded." },
  ]),
};

// ── Lesson 12: edge cases ───────────────────────────────────────────────────────

const LARGE = softmaxWorking([1000, 999, 998]);
const EDGE_CASES: MultiHeadLessonContent = {
  id: "edge-cases",
  objectives: [
    "Keep softmax stable for very large and very small scores by subtracting the maximum.",
    "Handle fully masked rows without NaN, in every head.",
    "Test numerical code with tolerances, refused inputs and properties.",
  ],
  concept: [
    "exp(1000) is +∞ in 64-bit floats, and ∞/∞ is NaN. Softmax is unchanged by subtracting a constant from every score, so the library subtracts the row's maximum: every exponent is ≤ 0, the largest term is exactly 1, and the sum is at least 1. Large scores occur in practice when vectors are large or the scale is wrong.",
    "Two inputs are not numbers to compute with: +∞ and NaN are refused at the door, and −∞ may only come from the mask. A fully masked row is detected before softmax and returns zeros with a flag; called directly on such a row, softmax throws `fully-masked` instead of returning NaN.",
    "Tests use three kinds of check: exact hand-worked values (compared within 1e-9, because floating-point results depend on the order of operations), refused inputs with their `problem` codes, and properties that must hold for any input, such as packed-then-split equalling separate projections, or every weight row summing to 1.",
  ],
  connection: "Experiment explorer 3's “Fully masked row” preset and explorer 5's bias case show these policies; the Learn lesson's mask section explains them.",
  formula: {
    caption: "Stable softmax",
    expression: "softmax(s)_j = exp(s_j − m) / Σ_k exp(s_k − m),   m = max_k s_k\nfully masked row:  weights = 0, output = 0, flag = true",
    where: [
      { symbol: "m", meaning: "the largest allowed score in the row" },
      { symbol: "exp(s_j − m)", meaning: "always in [0, 1]" },
    ],
  },
  shapes: [
    ["scores row", "[n]", "one query"],
    ["weights row", "[n]", "sums to 1, or all 0 if fully masked"],
  ],
  diagram: { caption: "Edge cases live in the attention step and in validation.", highlight: ["attention", "mask", "config"] },
  worked: [
    { label: "softmax([1000, 999, 998])", working: `− ${num(LARGE.max)} → ${row(LARGE.shifted)}`, result: row(LARGE.weights) },
    { label: "naive exp(1000)", working: "no shift", result: num(Math.exp(1000)) },
    { label: "fully masked row", working: "every head", result: `${row(head(MASKED, 0).weights[0] ?? [])}, flagged ${MASKED.fullyMaskedRows[0] ? "true" : "false"}` },
    { label: "softmax([−∞, −∞])", working: "called directly", result: errorText(() => softmaxWorking([-Infinity, -Infinity])) },
    { label: "an input of +∞", working: "embeddings [[∞, 0, …]]", result: errorText(() => multiHeadAttention([[Infinity, 0, 0, 0, 0, 0, 0, 0]], W, CONFIG)) },
  ],
  trace: {
    snippet: "softmax-working",
    caption: "softmaxWorking([1000, 999, 998])",
    steps: [
      { line: "if (value > max) max = value;", title: "Find the maximum", note: "One pass; NaN and +∞ are refused in the same loop.", tensors: [], values: [{ label: "max", value: num(LARGE.max) }] },
      { line: "if (max === -Infinity) {", title: "A row of only −∞?", note: "Not here; such a row would be refused as fully masked.", tensors: [] },
      { line: "const shifted = values.map((value) => value - max);", title: "Subtract the maximum", note: "Every exponent is now ≤ 0.", tensors: [], values: [{ label: "shifted", value: row(LARGE.shifted) }] },
      { line: "const exponentials = shifted.map((value) => Math.exp(value));", title: "Exponentiate safely", note: "The largest term is exactly 1; nothing overflows.", tensors: [], values: [{ label: "exp", value: row(LARGE.exponentials) }] },
      { line: "const total = exponentials.reduce((sum, value) => sum + value, 0);", title: "Normalise", note: "The total is at least 1, so the division is safe.", tensors: [], values: [{ label: "total", value: num(LARGE.total) }, { label: "weights", value: row(LARGE.weights) }] },
    ],
  },
  interpretation: "Every failure mode has a name: refused inputs are AttentionErrors, fully masked rows are flags, and no path returns NaN.",
  code: [
    { snippet: "softmax-working", caption: "softmaxWorking: the stable softmax" },
    { snippet: "masked-softmax", caption: "maskedSoftmaxRows: fully masked rows" },
  ],
  walkthrough: [
    { snippet: "softmax-working", line: "if (Number.isNaN(value) || value === Infinity) {", explanation: "NaN and +∞ are not scores; only the mask creates −∞." },
    { snippet: "softmax-working", line: "if (max === -Infinity) {", explanation: "All −∞: 0/0 would follow; refused as `fully-masked`." },
    { snippet: "softmax-working", line: "const shifted = values.map((value) => value - max);", explanation: "The shift that prevents overflow; −∞ stays −∞ and becomes weight 0." },
    { snippet: "softmax-working", line: "const total = exponentials.reduce((sum, value) => sum + value, 0);", explanation: "`reduce` with a starting value 0 sums the terms." },
    { snippet: "masked-softmax", line: "const weights = maskedScores.map((row, i) => (fullyMaskedRows[i] ? row.map(() => 0) : softmax(row)));", explanation: "The attention path never calls softmax on a fully masked row." },
  ],
  sharedCode: [{ snippet: "softmax", caption: "softmax" }, { snippet: "assertMatrix", caption: "assertMatrix: finite values only" }],
  concepts: [
    { name: "IEEE-754 doubles", why: "JavaScript numbers overflow to ±Infinity and produce NaN for 0/0 or ∞/∞; the code is written so neither can appear in a result." },
    { name: "reduce with an initial value", why: "`reduce((sum, v) => sum + v, 0)` is safe on an empty array and states the starting total." },
    { name: "Tolerances in tests", why: "`Math.abs(a − b) ≤ 1e-9` instead of `===`, because mathematically equal results can differ in the last bits." },
    { name: "Property tests", why: "Checking a rule (rows sum to 1, packing is exact) catches bugs that a single hand-picked number might miss." },
  ],
  complexity: { time: "O(n) per row: three passes (max, exp, normalise).", auxiliary: "O(n) for the shifted values and exponentials.", total: "O(n) including the returned weights.", note: "The stable version costs one extra pass over the naive one and never overflows." },
  mistakes: [
    { mistake: "Exponentiating raw scores", consequence: "exp(1000) = ∞ and ∞/∞ = NaN." },
    { mistake: "Masking with −1e9", consequence: "A fully masked row gets equal weights on blocked keys instead of zeros." },
    { mistake: "Comparing floating-point results with ===", consequence: "Tests fail on harmless rounding, or pass by luck." },
    { mistake: "Allowing NaN inputs", consequence: "NaN spreads through every product it touches." },
  ],
  related: [
    { label: "Learn: masks in every head", href: `${LEARN}#masks` },
    { label: "Experiment: one head step by step", href: `${EXPERIMENT}#head` },
  ],
  quiz: arrange([
    { question: "Why subtract the maximum before exp?", options: ["To prevent overflow without changing the result", "To make weights sum to 1", "To apply the mask", "To speed up exp"], answer: 0, explanation: "Softmax is unchanged by a constant shift." },
    { question: "softmax([−∞, −∞]) called directly…", options: ["throws fully-masked", "returns [0.5, 0.5]", "returns NaN", "returns [0, 0]"], answer: 0, explanation: "The attention path handles such rows before softmax." },
    { question: "Where may −∞ appear?", options: ["Only in masked scores, put there by the mask", "In any input", "In the output", "In the weights"], answer: 0, explanation: "Inputs must be finite." },
    { question: "Why do tests use a tolerance of 1e-9?", options: ["Floating-point rounding depends on operation order", "To hide bugs", "Because NaN = NaN", "It is faster"], answer: 0, explanation: "Exact equality fails on harmless rounding." },
  ]),
};

/** The lessons with content, in course order. */
export const MULTI_HEAD_LESSON_CONTENT: readonly MultiHeadLessonContent[] = [
  CONFIGURATION,
  SPLIT,
  HEAD_PROJECTIONS,
  PACKED_LESSON,
  ATTENTION_PER_HEAD,
  MASKS,
  POSITIONS,
  CONCATENATION,
  OUTPUT_PROJECTION,
  COMPLETE,
  COST,
  EDGE_CASES,
];
