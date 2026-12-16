/**
 * Written content for the Positional Encoding Implement lessons. Code is not written here:
 * lessons name snippets of the real source, and worked examples are computed by the lesson's
 * own functions when this module loads. Inline `code` in text renders as code.
 */
import { formatWorking } from "../../../lib/embeddings-course/runtime";
import { dot, formatVector, norm, type Matrix, type Vector } from "../../../lib/embeddings/vector-math";
import { compareMethods } from "../../../lib/positional/compare";
import { PositionalError } from "../../../lib/positional/errors";
import { addPositionToEmbedding, createLearnedPositionTable, lookupPosition, updatePositionRow } from "../../../lib/positional/learned";
import { runPositionalPipeline, type PositionMethod } from "../../../lib/positional/pipeline";
import {
  applyRoPE,
  applyRoPEToQueryKey,
  calculateAttentionScore,
  ropeAttentionScore,
  ropeFrequencies,
  ropePairs,
  ropeShiftCheck,
  ropeWorking,
  rotateVectorPair,
  scoresMatch,
  toSplitHalfLayout,
} from "../../../lib/positional/rope";
import { createPositionalEncodingMatrix, createSinusoidalEncoding, describeSinusoidalValue } from "../../../lib/positional/sinusoidal";
import { addPositionalEncodings, createPositionVector, positionIndices } from "../../../lib/positional/vectors";
import { PIPELINE_MODEL, type CourseLessonId } from "../../../lib/positional-course/registry";
import type { FlowStep, FormulaSymbol, PlotPoint } from "../../lessons/types";
import { ORDER_VOCABULARY_EMBEDDINGS, ROPE_2D, ROPE_4D, type OrderVocabularyToken } from "../../positional-encoding/example-data";
import type { QuizQuestion } from "../types";

export interface WorkedRow {
  label: string;
  working: string;
  result: string;
}

/** A diagram or table shown with a lesson, drawn by the Learn lesson's components. */
export type LessonFigure =
  | { kind: "flow"; caption: string; steps: readonly FlowStep[]; note?: string }
  | {
      kind: "vectors";
      caption: string;
      axisLabels: readonly [string, string];
      points: readonly PlotPoint[];
      fromOrigin?: boolean;
      arrows?: readonly { from: string; to: string; dashed?: boolean }[];
      angle?: readonly [string, string];
      note?: string;
    }
  | { kind: "table"; caption: string; columns: readonly string[]; rows: readonly (readonly string[])[] };

export interface PositionalLessonContent {
  id: CourseLessonId;
  objectives: readonly string[];
  concept: readonly string[];
  formula?: { caption: string; expression: string; where: readonly FormulaSymbol[] };
  worked: readonly WorkedRow[];
  /** An optional matrix shown after the worked example, computed by the lesson's code. */
  matrix?: { caption: string; rowLabels: readonly string[]; columnLabels: readonly string[]; values: readonly (readonly number[])[]; note: string };
  /** Figures shown after the explanation ("idea") or after the worked example ("worked"). */
  ideaFigures?: readonly LessonFigure[];
  workedFigures?: readonly LessonFigure[];
  interpretation: string;
  code: readonly { snippet: string; caption: string }[];
  /** Lines of the code above worth reading closely; each `line` appears verbatim in its snippet. */
  keyLines: readonly { snippet: string; line: string; explanation: string }[];
  sharedCode: readonly { snippet: string; caption: string }[];
  /** Links to the matching Learn section and Experiment explorer; unavailable ones are hidden. */
  related: readonly { label: string; href: string }[];
  quiz: readonly QuizQuestion[];
}

const LEARN = "/learn/positional-encoding";
const EXPERIMENT = "/learn/positional-encoding/experiment";
const fmt = (v: Vector) => formatVector(v, 4);
const errorText = (run: () => unknown): string => {
  try {
    run();
    return "accepted";
  } catch (error) {
    return error instanceof PositionalError ? `${error.problem}: ${error.message}` : "error";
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

// ── Shared example: “the dog bites the man”, d_model = 4 ─────────────────────

const SENTENCE: readonly OrderVocabularyToken[] = ["the", "dog", "bites", "the", "man"];
const D = ORDER_VOCABULARY_EMBEDDINGS.the.length;
const E = SENTENCE.map((token) => ORDER_VOCABULARY_EMBEDDINGS[token]);
const PE = createPositionalEncodingMatrix(SENTENCE.length, D);
const X = addPositionalEncodings(E, PE);

// ── Lesson 1 ─────────────────────────────────────────────────────────────────

const POSITION_VECTOR = [0.05, 0, 0.1, -0.05];

const POSITION_VECTORS: PositionalLessonContent = {
  id: "position-vectors",
  objectives: [
    "Number the tokens of a sequence with position indices from 0.",
    "Explain what d_model is and why a position vector must have exactly d_model components.",
    "Represent a position vector as a TypeScript `number[]` and validate it.",
    "Predict which inputs the functions accept and which they refuse, and why.",
  ],
  concept: [
    "A position is the index of a token in its sequence: the first token is at position 0, the next at 1, and so on. A position says where a token sits, not what it is. In “the dog bites the man” the token “the” appears twice, at positions 0 and 3.",
    "Every token reaches the Transformer as a vector of d_model numbers, where d_model is the model dimension. Learned and sinusoidal methods represent each position as a vector of the same width and add it to the token’s embedding, component by component (lessons 2 to 5). Addition pairs component k with component k, so the widths must match exactly: a 3-number vector cannot be added to a 4-number embedding. RoPE, from lesson 7, encodes position differently, by rotating queries and keys.",
    "In TypeScript a vector is a `number[]`, and its length is its dimension. The type system does not stop `[1, 2, 3]` from being passed where four numbers are expected, so the functions check at run time: exactly d_model components, every one a finite number (no NaN or Infinity), and positions that are whole numbers from 0.",
  ],
  worked: [
    { label: "Tokens", working: "“the dog bites the man” split into words", result: `${SENTENCE.length} tokens` },
    { label: "positionIndices(5)", working: "one index per token, counting from 0", result: `[${positionIndices(SENTENCE.length).join(", ")}]` },
    { label: "Positions of “the”", working: "the token at index 0 and the token at index 3", result: "0 and 3" },
    { label: "d_model", working: "width of every example token embedding, e.g. E[the] = " + fmt(ORDER_VOCABULARY_EMBEDDINGS.the), result: String(D) },
    { label: "createPositionVector([0.05, 0, 0.1, −0.05], 4)", working: "4 finite components for d_model = 4", result: fmt(createPositionVector(POSITION_VECTOR, D)) },
    { label: "createPositionVector([0.05, 0, 0.1], 4)", working: "3 components for d_model = 4", result: errorText(() => createPositionVector([0.05, 0, 0.1], D)) },
    { label: "createPositionVector([1, NaN], 2)", working: "NaN is not a finite number", result: errorText(() => createPositionVector([1, Number.NaN], 2)) },
  ],
  interpretation:
    "Positions are plain counters, but the model never sees the counter itself: it sees a vector. The checks matter because a wrong width or a NaN would not crash JavaScript arithmetic. `1 + undefined` is NaN, and NaN then spreads silently through every later calculation.",
  code: [
    { snippet: "position-indices", caption: "Position indices for a sequence" },
    { snippet: "create-position-vector", caption: "A validated position vector" },
  ],
  keyLines: [
    { snippet: "position-indices", line: "return Array.from({ length }, (_, position) => position);", explanation: "Builds 0, 1, …, length − 1: the element at index p is position p." },
    { snippet: "create-position-vector", line: "assertFiniteVector(components, \"The position vector\");", explanation: "Refuses an empty list and any NaN or ±Infinity before anything is computed." },
    { snippet: "create-position-vector", line: "if (components.length !== dModel) {", explanation: "The width check. `!==` catches vectors that are too short as well as too long; `>` alone would let a short vector through." },
    { snippet: "create-position-vector", line: "return [...components];", explanation: "Returns a copy, so a later change to the caller’s array cannot change the position vector." },
  ],
  sharedCode: [
    { snippet: "assertSequenceLength", caption: "The sequence-length check positionIndices uses" },
    { snippet: "assertDimension", caption: "The d_model check" },
    { snippet: "assertFiniteVector", caption: "The empty and non-finite check" },
  ],
  related: [
    { label: "Learn: why position matters", href: `${LEARN}#why-position` },
    { label: "Learn: where position enters", href: `${LEARN}#where-position-enters` },
    { label: "Experiment: sequence order", href: `${EXPERIMENT}#order` },
  ],
  quiz: arrange([
    {
      question: "In “the dog bites the man”, which positions does “the” occupy?",
      options: ["0 and 3", "1 and 4", "Only 0: a token has one position", "None: only its embedding matters"],
      answer: 0,
      explanation: "Counting from 0: the (0), dog (1), bites (2), the (3), man (4). The same token can sit at several positions.",
    },
    {
      question: "d_model = 4. Which position vector can be added to a token embedding?",
      options: ["[0.05, 0, 0.1, −0.05]", "[0.05, 0, 0.1]", "[0.05, 0, 0.1, −0.05, 0.2]", "Any of them: missing components count as 0"],
      answer: 0,
      explanation: "Addition pairs component k with component k, so the position vector needs exactly 4 components. Treating missing ones as 0 would hide a bug rather than fix it.",
    },
    {
      question: "Why does `createPositionVector` compare lengths with `!==` instead of `>`?",
      options: [
        "To refuse vectors that are too short as well as too long",
        "Because `>` does not work on numbers in TypeScript",
        "To allow shorter vectors, which are padded with zeros",
        "There is no difference",
      ],
      answer: 0,
      explanation: "With `>` only, `[1, 2, 3]` would pass for d_model = 4, and the missing fourth component would later produce NaN.",
    },
    {
      question: "What does a position vector describe?",
      options: ["Where a token sits in the sequence", "Which token it is", "What the token means in its context", "How often the token occurs"],
      answer: 0,
      explanation: "The token embedding says which token it is. Meaning in context comes later, from the Transformer’s attention layers.",
    },
  ]),
};

// ── Lesson 2 ─────────────────────────────────────────────────────────────────

const POS = 2;
const workingRow = (position: number, dimension: number, d: number): WorkedRow => {
  const w = describeSinusoidalValue(position, dimension, d);
  return {
    label: `PE(${position}, ${dimension}): ${w.fn} of pair ${w.pair}`,
    working: `ω${w.pair} = 10000^(−${2 * w.pair}/${d}) = ${formatWorking(w.frequency)}; angle = ${position} × ${formatWorking(w.frequency)} = ${formatWorking(w.angle)}; ${w.fn}(${formatWorking(w.angle)})`,
    result: formatWorking(w.value),
  };
};

const SINUSOIDAL: PositionalLessonContent = {
  id: "sinusoidal",
  objectives: [
    "State the sinusoidal formula and the meaning of pos, i, 2i, 2i + 1 and d_model.",
    "Calculate the angular frequency of a dimension pair.",
    "Calculate the sine and cosine components, and assemble a full position vector.",
    "Handle an odd d_model correctly.",
  ],
  concept: [
    "Instead of storing a vector for every position, the original Transformer computes one with a formula (Vaswani et al., 2017, §3.5). Dimensions are grouped into pairs: dimension 2i holds a sine and dimension 2i + 1 a cosine of the same angle.",
    "Pair i turns at its own angular frequency ωᵢ = 10000^(−2i/d_model) radians per position, so at position pos its angle is pos · ωᵢ, the same as pos / 10000^(2i/d_model). Pair 0 turns 1 radian per position. Each later pair turns more slowly; with a large d_model the last pair turns almost 10,000 times more slowly than pair 0. So different dimensions change at very different rates as the position grows.",
    "Nothing here is learned: the same pos and d_model always give the same vector, for any position. An odd d_model also works: the last dimension is a sine whose cosine partner would fall outside the vector.",
  ],
  formula: {
    caption: "Sinusoidal positional encoding (Vaswani et al., 2017, §3.5)",
    expression: "PE(pos, 2i)     = sin(pos / 10000^(2i / d_model))\nPE(pos, 2i + 1) = cos(pos / 10000^(2i / d_model))",
    where: [
      { symbol: "pos", meaning: "the token’s position: 0, 1, 2, …" },
      { symbol: "i", meaning: "the dimension-pair index: 0, 1, …, ⌈d_model / 2⌉ − 1" },
      { symbol: "2i, 2i + 1", meaning: "the two dimensions of pair i: the even one holds the sine, the odd one the cosine" },
      { symbol: "d_model", meaning: "the vector’s dimension, the same as the token embedding’s" },
      { symbol: "10000", meaning: "the base chosen in the paper; it sets how slowly the last pairs turn" },
    ],
  },
  worked: [
    ...Array.from({ length: 4 }, (_, dimension) => workingRow(POS, dimension, 4)),
    { label: `PE(${POS}), d_model = 4`, working: "the four values above, in dimension order", result: fmt(createSinusoidalEncoding(POS, 4)) },
    workingRow(POS, 4, 5),
    { label: `PE(${POS}), d_model = 5`, working: "odd d_model: dimension 4 is a sine with no cosine partner", result: fmt(createSinusoidalEncoding(POS, 5)) },
  ],
  interpretation:
    "Pair 0 has already turned 2 radians at position 2, while pair 1 has turned only 0.02. Fast pairs tell neighbouring positions apart; slow pairs change little between neighbours but keep changing over long distances. Every complete pair is a point on the unit circle (sin² + cos² = 1), so every value lies between −1 and 1.",
  code: [
    { snippet: "angular-frequency", caption: "The frequency of pair i" },
    { snippet: "dimension-role", caption: "Which pair a dimension belongs to, and whether it is a sine or a cosine" },
    { snippet: "sinusoidal-value", caption: "One value, PE(pos, dimension)" },
    { snippet: "sinusoidal-encoding", caption: "The full vector for one position" },
  ],
  keyLines: [
    { snippet: "angular-frequency", line: "return base ** ((-2 * pair) / d);", explanation: "ωᵢ = 10000^(−2i/d). It uses the pair index i, not the dimension index, so both dimensions of a pair share one frequency." },
    { snippet: "dimension-role", line: "return { pair: Math.floor(dimension / 2), fn: dimension % 2 === 0 ? \"sin\" : \"cos\" };", explanation: "Dimensions 2i and 2i + 1 both map to pair i; even dimensions are sines, odd ones cosines." },
    { snippet: "sinusoidal-value", line: "const angle = position * angularFrequency(pair, d, base);", explanation: "The angle pos · ωᵢ, the same number as pos / 10000^(2i/d)." },
    { snippet: "sinusoidal-encoding", line: "return Array.from({ length: d }, (_, dimension) => sinusoidalValue(position, dimension, d, base));", explanation: "One value per dimension. For an odd d the last dimension is simply a sine; nothing special is needed." },
  ],
  sharedCode: [
    { snippet: "assertPosition", caption: "The position check" },
    { snippet: "assertDimension", caption: "The d_model check" },
  ],
  related: [
    { label: "Learn: sinusoidal encoding", href: `${LEARN}#sinusoidal` },
    { label: "Learn: frequencies and wavelengths", href: `${LEARN}#frequencies` },
    { label: "Experiment: sinusoidal matrix", href: `${EXPERIMENT}#sinusoidal` },
    { label: "Experiment: frequencies", href: `${EXPERIMENT}#frequencies` },
  ],
  quiz: arrange([
    {
      question: "Which dimensions share a frequency?",
      options: ["2i and 2i + 1: a sine and a cosine of the same angle", "None: every dimension has its own", "All of them", "Only the even dimensions"],
      answer: 0,
      explanation: "The exponent uses the pair index i, so dimensions 2i and 2i + 1 turn at the same rate.",
    },
    {
      question: "What is PE(0) for d_model = 6?",
      options: ["[0, 1, 0, 1, 0, 1]", "[0, 0, 0, 0, 0, 0]", "[1, 0, 1, 0, 1, 0]", "[1, 1, 1, 1, 1, 1]"],
      answer: 0,
      explanation: "At position 0 every angle is 0: sin 0 = 0 in the even dimensions and cos 0 = 1 in the odd ones.",
    },
    {
      question: "With d_model = 4, what is the angular frequency of pair 1?",
      options: ["0.01", "1", "0.1", "100"],
      answer: 0,
      explanation: "10000^(−2·1/4) = 10000^(−1/2) = 1/100.",
    },
    {
      question: "With d_model = 5, what is dimension 4?",
      options: ["The sine of pair 2, with no cosine partner", "The cosine of pair 2", "Always 0", "Nothing: d_model must be even"],
      answer: 0,
      explanation: "Dimension 4 is even, so it is a sine. Its partner would be dimension 5, which a 5-dimensional vector does not have.",
    },
    {
      question: "Which part of the sinusoidal encoding is trained?",
      options: ["None: every value comes from pos and d_model", "The frequencies", "The base 10000", "Only the values of long positions"],
      answer: 0,
      explanation: "The encoding is a fixed formula. Learned position embeddings (lesson 5) are the trained alternative.",
    },
  ]),
};

// ── Lesson 3 ─────────────────────────────────────────────────────────────────

const MATRIX_L = 6;
const MATRIX_D = 8;
const MATRIX = createPositionalEncodingMatrix(MATRIX_L, MATRIX_D);
const CELL = describeSinusoidalValue(5, 3, MATRIX_D);

const ENCODING_MATRIX: PositionalLessonContent = {
  id: "encoding-matrix",
  objectives: [
    "Explain why a sequence needs a positional encoding matrix.",
    "Relate sequence length and d_model to the matrix’s rows and columns.",
    "Generate the matrix and read any row or cell from it.",
    "Validate sequence lengths and row lookups.",
  ],
  concept: [
    "A Transformer processes every token of a sequence at once, so it needs one position vector per token. Stacking PE(0), PE(1), …, PE(L − 1) gives a matrix with L rows and d_model columns, where L is the sequence length. Row p is the vector for position p; column k is dimension k at every position.",
    "Because every value comes from the formula, the matrix can be generated for any length. Implementations can compute it once for a maximum length and take the first L rows for each sequence. This lab builds it on demand and caps L at 4,096 positions so it stays fast in a browser.",
    "Column 0 is sin(pos), which repeats every 2π ≈ 6.28 positions; each later pair of columns changes more slowly. That is the striped pattern of the heatmap in the Learn lesson.",
  ],
  worked: [
    { label: "Inputs", working: "sequence length L and model dimension d_model", result: `L = ${MATRIX_L}, d_model = ${MATRIX_D}` },
    { label: "Shape", working: "rows = positions, columns = dimensions", result: `${MATRIX.length} × ${MATRIX[0]?.length ?? 0}` },
    { label: "Row 0 = PE(0)", working: "every angle is 0", result: formatVector(MATRIX[0] ?? [], 3) },
    { label: "Row 1 = PE(1)", working: "pair i at angle 1 × ωᵢ, with ω = [1, 0.1, 0.01, 0.001]", result: formatVector(MATRIX[1] ?? [], 3) },
    {
      label: "Cell [5][3]",
      working: `dimension 3 is the ${CELL.fn} of pair ${CELL.pair}: ${CELL.fn}(5 × ${formatWorking(CELL.frequency)}) = ${CELL.fn}(${formatWorking(CELL.angle)})`,
      result: formatWorking(MATRIX[5]?.[3] ?? 0),
    },
    { label: "Column 0", working: "sin(pos) for pos = 0 … 5", result: formatVector(MATRIX.map((row) => row[0] ?? 0), 3) },
    { label: "createPositionalEncodingMatrix(0, 8)", working: "a sequence needs at least one position", result: errorText(() => createPositionalEncodingMatrix(0, MATRIX_D)) },
  ],
  matrix: {
    caption: `createPositionalEncodingMatrix(${MATRIX_L}, ${MATRIX_D})`,
    rowLabels: MATRIX.map((_, position) => `pos ${position}`),
    columnLabels: Array.from({ length: MATRIX_D }, (_, dimension) => `${dimension % 2 === 0 ? "sin" : "cos"} ${dimension}`),
    values: MATRIX,
    note: "Values rounded to 2 decimals. The runner below prints them to 3 and shows the working for any cell.",
  },
  interpretation:
    "Reading down column 0 or 1, values change quickly from row to row. Reading down columns 6 and 7, they barely move over six positions: pair 3 turns only 0.001 radians per position. Each row is still unique, which is what lets the model tell positions apart.",
  code: [
    { snippet: "encoding-matrix", caption: "The L × d_model matrix" },
    { snippet: "get-position-vector", caption: "Reading one row safely" },
  ],
  keyLines: [
    { snippet: "encoding-matrix", line: "assertSequenceLength(length);", explanation: "Refuses 0, fractions, negative numbers and lengths above 4,096 before any row is built." },
    { snippet: "encoding-matrix", line: "return Array.from({ length }, (_, position) => createSinusoidalEncoding(position, d, base));", explanation: "Row p is PE(p): the matrix is the position vectors of lesson 2 stacked in order, starting at 0." },
    { snippet: "get-position-vector", line: "const row = table[position];", explanation: "Past the last row, JavaScript returns undefined instead of failing." },
    { snippet: "get-position-vector", line: "if (!row) {", explanation: "Turns that undefined into a clear error, instead of passing it on to code that would produce NaN." },
  ],
  sharedCode: [
    { snippet: "sinusoidal-encoding", caption: "The row function from lesson 2" },
    { snippet: "assertSequenceLength", caption: "The sequence-length check" },
  ],
  related: [
    { label: "Learn: visualising the encoding", href: `${LEARN}#visualizing` },
    { label: "Experiment: sinusoidal matrix", href: `${EXPERIMENT}#sinusoidal` },
  ],
  quiz: arrange([
    {
      question: "What is the shape of `createPositionalEncodingMatrix(10, 512)`?",
      options: ["10 rows × 512 columns", "512 rows × 10 columns", "10 × 10", "5,120 × 1"],
      answer: 0,
      explanation: "One row per position (10), one column per dimension (512).",
    },
    {
      question: "Which row holds the encoding of the first token?",
      options: ["Row 0", "Row 1", "The last row", "It depends on d_model"],
      answer: 0,
      explanation: "Positions count from 0, and row p is PE(p).",
    },
    {
      question: "Why can a sinusoidal matrix be generated for a sequence longer than any seen in training?",
      options: [
        "Every row comes from the formula, so every position has a vector",
        "Because the matrix is trained on very long sequences",
        "It cannot: the matrix has a fixed number of rows",
        "Because it repeats after 512 positions",
      ],
      answer: 0,
      explanation: "Any position can be computed. Whether a model handles unseen positions well is a separate question: Vaswani et al. only hypothesised that sinusoids might help models extrapolate.",
    },
    {
      question: "What does column 0 of the matrix contain?",
      options: ["sin(pos) for each position", "cos(pos) for each position", "The position index", "All zeros"],
      answer: 0,
      explanation: "Dimension 0 is the sine of pair 0, whose frequency is 1 radian per position.",
    },
  ]),
};

// ── Lesson 4 ─────────────────────────────────────────────────────────────────

const ADDING_POSITIONS: PositionalLessonContent = {
  id: "adding-positions",
  objectives: [
    "Explain X = E + PE and the role of each term.",
    "Add a position vector to one token embedding, and positional encodings to a whole sequence.",
    "Show that a repeated token gets different inputs at different positions.",
    "Explain why adding positions does not by itself make representations contextual.",
  ],
  concept: [
    "The original Transformer combines the two inputs by addition: each token’s embedding and its position’s encoding are added component by component (Vaswani et al., 2017, §3.5). Both have d_model components, which is why lesson 1 insisted on matching widths.",
    "For a sequence, token p receives row p of the positional matrix. A repeated word has the same E row each time but a different PE row, so its two inputs differ. Learned position embeddings (lesson 5) are added in exactly the same way; only where the vectors come from changes.",
    "Adding position does not make a representation contextual. X[p] depends only on the token at p and on the number p; nothing about the neighbouring words has been mixed in. Context comes later, when the Transformer’s attention layers combine information across positions.",
  ],
  formula: {
    caption: "Position-aware input (Vaswani et al., 2017, §3.5)",
    expression: "X[p] = E[tₚ] + PE[p]       for every position p",
    where: [
      { symbol: "E[tₚ]", meaning: "the token embedding of the token at position p: which token it is" },
      { symbol: "PE[p]", meaning: "row p of the positional matrix: where the token sits" },
      { symbol: "X[p]", meaning: "the position-aware input vector the first Transformer layer receives" },
      { symbol: "+", meaning: "component-by-component addition; all three vectors have d_model components" },
    ],
  },
  worked: [
    ...SENTENCE.map((token, p): WorkedRow => ({ label: `X[${p}] (${token})`, working: `${fmt(E[p] ?? [])} + PE(${p}) ${fmt(PE[p] ?? [])}`, result: fmt(X[p] ?? []) })),
    { label: "“the” at 0 and 3", working: `same E row ${fmt(ORDER_VOCABULARY_EMBEDDINGS.the)}, different PE rows`, result: JSON.stringify(X[0]) === JSON.stringify(X[3]) ? "equal" : "different inputs" },
    { label: "addPositionToEmbedding([1, 2], [1, 2, 3])", working: "2 and 3 components", result: errorText(() => addPositionToEmbedding([1, 2], [1, 2, 3])) },
  ],
  interpretation:
    "The two “the” rows started identical and now differ, entirely because of PE. The other columns of each token are still recognisable: addition shifts the embedding rather than replacing it. Each X[p] still knows nothing about the words around it.",
  code: [
    { snippet: "add-position-to-embedding", caption: "One token: x = e + pe" },
    { snippet: "add-positional-encodings", caption: "A whole sequence: X = E + PE" },
  ],
  keyLines: [
    { snippet: "add-position-to-embedding", line: "assertSameLength(embedding, position);", explanation: "Refuses mismatched widths, the mistake lesson 1 warned about." },
    { snippet: "add-position-to-embedding", line: "return embedding.map((value, i) => value + (position[i] ?? 0));", explanation: "Component i plus component i. `map` returns a new array, so the embedding table is never modified." },
    { snippet: "add-positional-encodings", line: "if (positionalMatrix.length < embeddings.length) {", explanation: "Every token needs its own row. Extra rows are allowed; missing rows are not." },
    { snippet: "add-positional-encodings", line: "return embeddings.map((embedding, position) => addPositionToEmbedding(embedding, positionalMatrix[position] ?? []));", explanation: "Token p is paired with row p, and the single-token function does the checking and the addition." },
  ],
  sharedCode: [
    { snippet: "assertSameLength", caption: "The width check" },
    { snippet: "assertFiniteVector", caption: "The empty and non-finite check" },
  ],
  related: [
    { label: "Learn: where position enters", href: `${LEARN}#where-position-enters` },
    { label: "Experiment: sequence order", href: `${EXPERIMENT}#order` },
  ],
  quiz: arrange([
    {
      question: "E = [1, 2] and PE = [0.5, −1]. What is X?",
      options: ["[1.5, 1]", "[0.5, −2]", "[1, 2, 0.5, −1]", "[2.5]"],
      answer: 0,
      explanation: "Component by component: [1 + 0.5, 2 − 1]. Joining the vectors end to end would double the width.",
    },
    {
      question: "“the” appears at positions 0 and 3. After X = E + PE, are its two inputs equal?",
      options: ["No: same E row, different PE rows", "Yes: same token, same vector", "Only if d_model is even", "Only with learned positions"],
      answer: 0,
      explanation: "PE(0) and PE(3) differ, so the sums differ.",
    },
    {
      question: "After adding positional encodings, does X[2] contain information about the words next to it?",
      options: [
        "No: it depends only on its own token and position; attention layers mix in context later",
        "Yes: the positional encoding carries the neighbours’ meaning",
        "Only with sinusoidal encodings",
        "Only when d_model is larger than 512",
      ],
      answer: 0,
      explanation: "X[p] = E[tₚ] + PE[p] uses nothing from any other position.",
    },
    {
      question: "Which method does not add a vector to the token embedding?",
      options: ["RoPE: it rotates queries and keys inside attention", "Sinusoidal encoding", "Learned position embeddings", "All three add a vector"],
      answer: 0,
      explanation: "Sinusoidal and learned vectors are added to the input. RoPE acts later, on queries and keys (lessons 7 and 8).",
    },
  ]),
};


// ── Lesson 5 ─────────────────────────────────────────────────────────────────

const LEARNED_ROWS = 6;
const LEARNED = createLearnedPositionTable(LEARNED_ROWS, D);
const LEARNED_X = addPositionalEncodings(E, LEARNED);
const GRADIENT = [0.2, -0.1, 0, 0.3];
const RATE = 0.5;
const UPDATED = updatePositionRow(LEARNED, 1, GRADIENT, RATE);
const othersUnchanged = UPDATED.every((row, p) => p === 1 || JSON.stringify(row) === JSON.stringify(LEARNED[p]));

const LEARNED_POSITIONS: PositionalLessonContent = {
  id: "learned-positions",
  objectives: [
    "Describe a learned position table and how it differs from a fixed sinusoidal encoding.",
    "Look up a position vector by position and add it to a token embedding.",
    "Explain what “trainable” means for a position vector, and which rows a training step changes.",
    "Explain and enforce the table’s maximum sequence length.",
  ],
  concept: [
    "A learned positional embedding is a table P with one row per position and d_model columns. It is built like the token embedding matrix of Module 02, but indexed by position instead of token ID. Position p reads row P[p], and that row is added to the token embedding exactly as in lesson 4: X[p] = E[tₚ] + P[p].",
    "Every value of P is a parameter. Training starts from small random values and adjusts them by gradient descent together with the rest of the model. In a training step, only the rows of positions that occur in the batch receive a gradient. Nothing forces the rows to look like waves: they take whatever values help the model. This lab never trains anything. Its tables are a seeded random start, and the update below uses a hand-made gradient only to show which row changes.",
    "The table also fixes a maximum sequence length. A table with L rows has vectors for positions 0 to L − 1 and none for position L, so a longer input cannot be encoded without adding rows and training them. BERT and GPT-2 use learned absolute position embeddings, with 512 and 1,024 positions in their default configurations. A sinusoidal encoding has no parameters and can be computed for any position.",
  ],
  formula: {
    caption: "Learned absolute position embeddings",
    expression: "X[p] = E[tₚ] + P[p]\nP[p] ← P[p] − η · g[p]",
    where: [
      { symbol: "P[p]", meaning: "row p of the learned table P, which has L_max rows and d_model columns" },
      { symbol: "L_max", meaning: "the number of rows, which is the longest sequence the model can encode" },
      { symbol: "←", meaning: "one gradient-descent step: the row is replaced by the updated value" },
      { symbol: "η", meaning: "the learning rate" },
      { symbol: "g[p]", meaning: "the gradient of the loss with respect to row p; zero for positions that did not occur in the batch" },
    ],
  },
  worked: [
    { label: "createLearnedPositionTable(6, 4)", working: "6 positions × d_model 4, seeded starting values in ±0.1", result: `${LEARNED_ROWS * D} parameters` },
    { label: "lookupPosition(P, 1)", working: "row 1 of P", result: fmt(lookupPosition(LEARNED, 1)) },
    ...SENTENCE.map((token, p): WorkedRow => ({ label: `X[${p}] (${token})`, working: `${fmt(E[p] ?? [])} + P[${p}] ${fmt(LEARNED[p] ?? [])}`, result: fmt(LEARNED_X[p] ?? []) })),
    { label: "“the” at 0 and 3", working: "same E row, different rows of P", result: JSON.stringify(LEARNED_X[0]) === JSON.stringify(LEARNED_X[3]) ? "equal" : "different inputs" },
    { label: `updatePositionRow(P, 1, g, ${RATE})`, working: `P[1] − ${RATE} × ${fmt(GRADIENT)}, with a hand-made gradient g`, result: fmt(UPDATED[1] ?? []) },
    { label: "Rows 0, 2, 3, 4, 5 after the update", working: "position 1 was the only position used", result: othersUnchanged ? "unchanged" : "changed" },
    { label: "lookupPosition(P, 6)", working: "a 6-row table covers positions 0 to 5", result: errorText(() => lookupPosition(LEARNED, LEARNED_ROWS)) },
    { label: "A table for 1,024 positions, d_model = 768", working: "1,024 × 768", result: `${(1024 * 768).toLocaleString("en-US")} parameters` },
  ],
  matrix: {
    caption: `createLearnedPositionTable(${LEARNED_ROWS}, ${D}): the table P`,
    rowLabels: LEARNED.map((_, p) => `pos ${p}`),
    columnLabels: Array.from({ length: D }, (_, d) => `d${d}`),
    values: LEARNED,
    note: "Illustrative starting values from a seeded random generator, scaled to ±0.1. A trained table has different values. Nothing in this lab was trained.",
  },
  interpretation:
    "The learned rows do the job the sinusoidal rows did in lesson 4: the two “the” tokens get different inputs, now because P[0] ≠ P[3]. The difference is where the values come from. These start random and carry no structure until training shapes them, and the table simply has no row 6.",
  code: [
    { snippet: "learned-table", caption: "An illustrative learned table (its state before training)" },
    { snippet: "lookup-position", caption: "Looking up a position vector, refusing positions past the end" },
    { snippet: "update-position-row", caption: "One illustrative training step on one row" },
  ],
  keyLines: [
    {
      snippet: "learned-table",
      line: "return seededTable(maxLength, d, seed).map((row) => row.map((value) => Math.round(value * 2 * INITIAL_SCALE * 1000) / 1000 || 0));",
      explanation: "Repeatable random values in ±0.5, scaled to ±0.1 and rounded to 3 decimals. `|| 0` turns −0 into 0. These are starting values, not learned ones.",
    },
    { snippet: "lookup-position", line: "const row = table[position];", explanation: "A lookup is just indexing: position p reads row p. Past the last row, JavaScript returns undefined." },
    { snippet: "lookup-position", line: "if (!row) {", explanation: "The maximum-length check. Returning another row, or zeros, would silently give two positions the same vector." },
    {
      snippet: "update-position-row",
      line: "return table.map((values, p) => (p === position ? values.map((value, i) => value - learningRate * (gradient[i] ?? 0)) : [...values]));",
      explanation: "Row p moves against its gradient; every other row is copied unchanged. The original table is not modified.",
    },
  ],
  sharedCode: [
    { snippet: "add-positional-encodings", caption: "X = E + P for a sequence (lesson 4), used unchanged with a learned table" },
    { snippet: "assertPosition", caption: "The position check" },
  ],
  related: [
    { label: "Learn: learned positional embeddings", href: `${LEARN}#learned` },
    { label: "Experiment: learned table", href: `${EXPERIMENT}#learned` },
  ],
  quiz: arrange([
    {
      question: "A learned table has 6 rows. Which positions have a vector?",
      options: ["0 to 5", "1 to 6", "0 to 6", "Any position: missing rows are computed"],
      answer: 0,
      explanation: "One row per position, counted from 0. Position 6 would need a seventh row.",
    },
    {
      question: "How many parameters does a learned table for 1,024 positions with d_model = 768 hold?",
      options: ["786,432", "1,792", "768", "None: position tables are fixed"],
      answer: 0,
      explanation: "1,024 rows × 768 columns, every value trainable.",
    },
    {
      question: "In one training step, which rows of P receive a gradient?",
      options: ["The rows of positions that occur in the batch", "Every row, equally", "Only row 0", "None: P is fixed after it is created"],
      answer: 0,
      explanation: "A row contributes to the loss only if some token sat at that position.",
    },
    {
      question: "What does this lab’s `createLearnedPositionTable` return?",
      options: ["Seeded random starting values, as before training", "GPT-2’s trained position table", "Sinusoidal values", "Values trained in your browser"],
      answer: 0,
      explanation: "The values are illustrative. Nothing in the lab is trained.",
    },
    {
      question: "Compared with a sinusoidal encoding, what is the main limit of a learned table?",
      options: ["It has no vector beyond its last row", "It cannot be added to token embeddings", "It has no parameters", "It gives every token the same vector"],
      answer: 0,
      explanation: "A formula can produce any row; a table has only the rows it was given.",
    },
  ]),
};

// ── Lesson 6 ─────────────────────────────────────────────────────────────────

const ROT_POINT: readonly [number, number] = [2, 1];
const ROT_ANGLE = 0.5;
const ROTATED = rotateVectorPair(ROT_POINT[0], ROT_POINT[1], ROT_ANGLE);
const CLOCKWISE = rotateVectorPair(ROT_POINT[0], ROT_POINT[1], -ROT_ANGLE);
const UNDONE = rotateVectorPair(ROTATED[0], ROTATED[1], -ROT_ANGLE);
const OTHER: readonly [number, number] = [-1, 3];
const OTHER_ROTATED = rotateVectorPair(OTHER[0], OTHER[1], ROT_ANGLE);
const degreesOf = (radians: number) => formatWorking((radians * 180) / Math.PI);
const pair = (p: readonly number[]) => `(${p.map((value) => formatWorking(Math.abs(value) < 1e-12 ? 0 : value)).join(", ")})`;

const ROTATION: PositionalLessonContent = {
  id: "rotation",
  objectives: [
    "Write the 2D rotation matrix and explain where cos θ and sin θ come from.",
    "Rotate a point by positive and negative angles, by hand and in code.",
    "Explain why a rotation keeps lengths, and what happens to the dot product of two rotated vectors.",
  ],
  concept: [
    "RoPE, in the next lesson, is built from one operation: turning a pair of numbers (x, y) around the origin. This lesson implements that operation on its own.",
    "A rotation by θ radians multiplies the point by the rotation matrix R(θ) = [[cos θ, −sin θ], [sin θ, cos θ]]. Positive θ turns anticlockwise, negative θ clockwise, and a full turn is 2π ≈ 6.283 radians (360°). Cosine and sine appear because turning (1, 0) by θ lands on (cos θ, sin θ). That is the matrix’s first column; its second column is where (0, 1) lands.",
    "A rotation changes direction, never length. Three consequences matter for RoPE. Rotating by a and then by b equals rotating by a + b. Rotating by −θ undoes a rotation by θ. And if two vectors are turned by angles α and β, their dot product depends only on β − α, so turning both by the same angle leaves it unchanged.",
    "The function takes the pair as two numbers, `rotateVectorPair(x, y, θ)`, because RoPE calls it on two coordinates picked out of a longer vector.",
  ],
  formula: {
    caption: "Rotation of a point in the plane",
    expression: "⎡x′⎤   ⎡cos θ  −sin θ⎤ ⎡x⎤\n⎣y′⎦ = ⎣sin θ   cos θ⎦ ⎣y⎦\n\nx′ = x cos θ − y sin θ\ny′ = x sin θ + y cos θ",
    where: [
      { symbol: "(x, y)", meaning: "the original point" },
      { symbol: "θ", meaning: "the angle in radians; positive turns anticlockwise, negative clockwise" },
      { symbol: "(x′, y′)", meaning: "the rotated point; both formulas use the original x and y" },
      { symbol: "R(θ)", meaning: "the rotation matrix; R(a) R(b) = R(a + b) and R(−θ) undoes R(θ)" },
    ],
  },
  worked: [
    { label: "θ", working: `${ROT_ANGLE} rad × 180 / π`, result: `${degreesOf(ROT_ANGLE)}°` },
    { label: "cos θ, sin θ", working: `cos ${ROT_ANGLE}, sin ${ROT_ANGLE}`, result: `${formatWorking(Math.cos(ROT_ANGLE))}, ${formatWorking(Math.sin(ROT_ANGLE))}` },
    { label: "x′", working: `${ROT_POINT[0]} × ${formatWorking(Math.cos(ROT_ANGLE))} − ${ROT_POINT[1]} × ${formatWorking(Math.sin(ROT_ANGLE))}`, result: formatWorking(ROTATED[0]) },
    { label: "y′", working: `${ROT_POINT[0]} × ${formatWorking(Math.sin(ROT_ANGLE))} + ${ROT_POINT[1]} × ${formatWorking(Math.cos(ROT_ANGLE))}`, result: formatWorking(ROTATED[1]) },
    { label: "Length", working: "√(x² + y²) before and after", result: `${formatWorking(Math.hypot(...ROT_POINT))} and ${formatWorking(Math.hypot(...ROTATED))}` },
    { label: `Rotate by −${ROT_ANGLE}`, working: "a negative angle turns clockwise", result: pair(CLOCKWISE) },
    { label: `Rotate by ${ROT_ANGLE}, then by −${ROT_ANGLE}`, working: "R(−θ) undoes R(θ)", result: pair(UNDONE) },
    {
      label: "Dot product with (−1, 3)",
      working: `both points turned by ${ROT_ANGLE}: before ${formatWorking(dot(ROT_POINT, OTHER))}, after`,
      result: formatWorking(dot(ROTATED, OTHER_ROTATED)),
    },
  ],
  workedFigures: [
    {
      kind: "vectors",
      caption: `The point (2, 1) turned by +${ROT_ANGLE} and −${ROT_ANGLE} radians`,
      axisLabels: ["x", "y"],
      points: [
        { label: "v", x: ROT_POINT[0], y: ROT_POINT[1] },
        { label: `R(${ROT_ANGLE}) v`, x: ROTATED[0], y: ROTATED[1] },
        { label: `R(−${ROT_ANGLE}) v`, x: CLOCKWISE[0], y: CLOCKWISE[1] },
      ],
      fromOrigin: true,
      angle: ["v", `R(${ROT_ANGLE}) v`],
      note: `All three arrows have length ${formatWorking(Math.hypot(...ROT_POINT))}. The marked angle is ${degreesOf(ROT_ANGLE)}° (${ROT_ANGLE} radians). Turning R(${ROT_ANGLE}) v back by −${ROT_ANGLE} returns to ${pair(UNDONE)}.`,
    },
  ],
  interpretation:
    "The point moved but stayed on the same circle, and the dot product with a second point turned by the same angle did not change. The next lesson turns many pairs at once, each by its own angle, and lesson 8 uses the last property to make attention scores depend on relative position.",
  code: [{ snippet: "rotate-vector-pair", caption: "Rotating one pair of coordinates" }],
  keyLines: [
    { snippet: "rotate-vector-pair", line: "if (![x, y, theta].every(Number.isFinite)) {", explanation: "NaN or Infinity in the point or the angle would produce NaN coordinates, so they are refused." },
    { snippet: "rotate-vector-pair", line: "const cos = Math.cos(theta);", explanation: "`Math.cos` and `Math.sin` take radians. Degrees must be converted first: radians = degrees × π / 180." },
    {
      snippet: "rotate-vector-pair",
      line: "return [x * cos - y * sin, x * sin + y * cos];",
      explanation: "The matrix product, written out. Both entries read the original x and y; overwriting x first and then using it for y is a common bug.",
    },
  ],
  sharedCode: [],
  related: [
    { label: "Learn: RoPE rotation mathematics", href: `${LEARN}#rope-rotation` },
    { label: "Experiment: RoPE", href: `${EXPERIMENT}#rope` },
  ],
  quiz: arrange([
    {
      question: "What is `rotateVectorPair(1, 0, π/2)`?",
      options: ["(0, 1)", "(0, −1)", "(1, 1)", "(−1, 0)"],
      answer: 0,
      explanation: "A quarter turn anticlockwise takes the x-axis to the y-axis.",
    },
    {
      question: "Which way does a negative angle turn?",
      options: ["Clockwise", "Anticlockwise", "It mirrors the point", "It does not turn"],
      answer: 0,
      explanation: "sin(−θ) = −sin θ, so the point turns the other way.",
    },
    {
      question: "(3, 4) is rotated by some angle. What is its length afterwards?",
      options: ["5", "7", "It depends on the angle", "25"],
      answer: 0,
      explanation: "√(3² + 4²) = 5, and a rotation never changes a length.",
    },
    {
      question: "Two vectors are both rotated by 0.9 radians. What happens to their dot product?",
      options: ["It stays the same", "It is multiplied by cos 0.9", "It becomes 0", "It changes sign"],
      answer: 0,
      explanation: "Their lengths and the angle between them are unchanged, so their dot product is too.",
    },
    {
      question: "Why must `y′` be computed from the original x, not from the new x′?",
      options: [
        "Both formulas are rows of one matrix product applied to the original point",
        "Because JavaScript evaluates right to left",
        "It does not matter",
        "To make the rotation clockwise",
      ],
      answer: 0,
      explanation: "Using x′ for y′ applies part of the rotation twice, and the result is not a rotation.",
    },
  ]),
};

// ── Lesson 7 ─────────────────────────────────────────────────────────────────

const ROPE_V = [1, 0, 0.5, 0.5, -0.4, 0.2, 0.3, -0.6];
const ROPE_M = 3;
const ROPE_THETAS = ropeFrequencies(ROPE_V.length);
const ROPE_ROTATED = applyRoPE(ROPE_V, ROPE_M);
const ROPE_SPLIT_SAME =
  JSON.stringify(applyRoPE(toSplitHalfLayout(ROPE_V), ROPE_M, { pairing: "split-half" }).map((x) => x.toFixed(12))) ===
  JSON.stringify(toSplitHalfLayout(ROPE_ROTATED).map((x) => x.toFixed(12)));

const ROPE: PositionalLessonContent = {
  id: "rope",
  objectives: [
    "Explain how RoPE encodes position by rotating pairs of coordinates.",
    "Compute each pair’s frequency θᵢ = base^(−2i/d) and its angle m · θᵢ.",
    "Distinguish the interleaved and split-half pairing conventions.",
    "Rotate a whole vector for a position, and validate its dimension.",
  ],
  concept: [
    "Rotary Position Embedding (RoPE; Su et al., 2021) encodes position by rotating, not by adding. A vector of even dimension d is split into d/2 pairs of coordinates, and pair i is rotated by the angle m · θᵢ, where m is the token’s position. Each pair keeps its length, so the vector does too; only directions change, by amounts that grow with the position.",
    "Each pair has its own frequency θᵢ = base^(−2i/d), the same geometric schedule as the sinusoidal encoding, with base 10000 in the paper. Pair 0 turns 1 radian per position and later pairs turn more and more slowly. Fast pairs separate nearby positions; slow pairs keep changing over long distances without wrapping around. The base is a design choice: Llama 3 raised it to 500,000 (Llama Team, 2024, §3.2), which makes every pair after the first turn more slowly.",
    "Which coordinates form a pair is a layout convention. The paper pairs neighbours, (x₂ᵢ, x₂ᵢ₊₁): the interleaved layout, the default here. GPT-NeoX-style code with a `rotate_half` helper pairs the first half with the second, (xᵢ, xᵢ₊d/2): the split-half layout. They are the same rotations on coordinates stored in a different order, so weights trained with one layout must be permuted before they can be used with the other.",
    "Why rotate at all? Lesson 6 showed that when two vectors are turned by α and β, their dot product depends only on β − α. RoPE turns a query by its position and a key by its own, so their attention score depends on the distance between them (lessons 8 and 9). This lesson rotates a single vector.",
  ],
  formula: {
    caption: "RoPE for a vector v at position m (Su et al., 2021)",
    expression: "θᵢ = base^(−2i / d)\n[v′ₐ, v′ᵦ] = R(m · θᵢ) [vₐ, vᵦ]",
    where: [
      { symbol: "v, d", meaning: "the vector being rotated and its dimension, which must be even" },
      { symbol: "m", meaning: "the token’s position" },
      { symbol: "θᵢ", meaning: "the frequency of pair i = 0, 1, …, d/2 − 1, in radians per position" },
      { symbol: "base", meaning: "10000 in the paper; larger values make the later pairs turn more slowly" },
      { symbol: "(a, b)", meaning: "the pair’s coordinates: (2i, 2i + 1) interleaved, or (i, i + d/2) split-half" },
      { symbol: "R(φ)", meaning: "the 2D rotation matrix from lesson 6" },
    ],
  },
  worked: [
    ...ropePairs(ROPE_V.length).map(([a, b], i): WorkedRow => {
      const theta = ROPE_THETAS[i] ?? 0;
      return {
        label: `Pair ${i} (dims ${a}, ${b})`,
        working: `θ${i} = 10000^(−${2 * i}/${ROPE_V.length}) = ${formatWorking(theta)}; angle = ${ROPE_M} × θ${i} = ${formatWorking(ROPE_M * theta)} rad; [${formatWorking(ROPE_V[a] ?? 0)}, ${formatWorking(ROPE_V[b] ?? 0)}] →`,
        result: `[${formatWorking(ROPE_ROTATED[a] ?? 0)}, ${formatWorking(ROPE_ROTATED[b] ?? 0)}]`,
      };
    }),
    { label: `applyRoPE(v, ${ROPE_M})`, working: `v = ${fmt(ROPE_V)}`, result: fmt(ROPE_ROTATED) },
    { label: "Length", working: "|v| before and after", result: `${formatWorking(norm(ROPE_V))} and ${formatWorking(norm(ROPE_ROTATED))}` },
    { label: "applyRoPE(v, 0)", working: "every angle is 0", result: JSON.stringify(applyRoPE(ROPE_V, 0)) === JSON.stringify(ROPE_V) ? "v unchanged" : "changed" },
    { label: "Split-half layout", working: "rotate the reordered vector with pairs (i, i + 4)", result: ROPE_SPLIT_SAME ? "the same numbers, reordered" : "different" },
    { label: "ropeFrequencies(8, 500000)", working: "a larger base", result: formatVector(ropeFrequencies(8, 500_000), 5) },
    { label: "applyRoPE([1, 2, 3], 1)", working: "an odd dimension", result: errorText(() => applyRoPE([1, 2, 3], 1)) },
  ],
  interpretation:
    "At position 3, pair 0 has turned 3 radians (172°) while pair 3 has turned only 0.003. The vector’s length is unchanged, and so is every pair’s. Position is now stored in the directions of the pairs, not in added numbers.",
  code: [
    { snippet: "rope-frequencies", caption: "The frequency of every pair" },
    { snippet: "rope-angles", caption: "The angle of every pair at a position" },
    { snippet: "rope-pairs", caption: "Which coordinates form each pair" },
    { snippet: "apply-rope", caption: "Rotating a whole vector" },
  ],
  keyLines: [
    { snippet: "rope-frequencies", line: "return Array.from({ length: d / 2 }, (_, i) => base ** ((-2 * i) / d));", explanation: "One frequency per pair, θᵢ = base^(−2i/d). The exponent uses 2i, as in the sinusoidal encoding." },
    {
      snippet: "rope-pairs",
      line: "return Array.from({ length: half }, (_, i): [number, number] => (pairing === \"interleaved\" ? [2 * i, 2 * i + 1] : [i, i + half]));",
      explanation: "The only difference between the two layouts: neighbours, or the first half with the second.",
    },
    { snippet: "apply-rope", line: "assertEvenDimension(v.length);", explanation: "An odd dimension would leave one coordinate without a partner, so it is refused." },
    {
      snippet: "apply-rope",
      line: "const [x, y] = rotateVectorPair(v[a] ?? 0, v[b] ?? 0, angles[i] ?? 0);",
      explanation: "Each pair is rotated with lesson 6’s function, reading the original vector `v` and writing into the copy `rotated`.",
    },
  ],
  sharedCode: [
    { snippet: "rotate-vector-pair", caption: "Lesson 6’s rotation" },
    { snippet: "split-half-layout", caption: "Reordering a vector between the two layouts" },
    { snippet: "assertEvenDimension", caption: "The even-dimension check" },
    { snippet: "assertBase", caption: "The base check" },
  ],
  related: [
    { label: "Learn: RoPE", href: `${LEARN}#rope` },
    { label: "Learn: RoPE rotation mathematics", href: `${LEARN}#rope-rotation` },
    { label: "Experiment: RoPE", href: `${EXPERIMENT}#rope` },
  ],
  quiz: arrange([
    {
      question: "d = 8 and base 10000. What is θ₁?",
      options: ["0.1", "0.01", "1", "0.001"],
      answer: 0,
      explanation: "10000^(−2/8) = 10000^(−1/4) = 0.1.",
    },
    {
      question: "What does RoPE do to a vector’s length?",
      options: ["Nothing: rotations keep lengths", "Doubles it", "Adds the position to it", "Normalises it to 1"],
      answer: 0,
      explanation: "Every pair keeps its length, so the whole vector does.",
    },
    {
      question: "In a 4-dimensional vector, which layout pairs dimension 1 with dimension 3?",
      options: ["Split-half: pairs are (i, i + d/2)", "Interleaved", "Both", "Neither"],
      answer: 0,
      explanation: "Split-half with d = 4 gives pairs (0, 2) and (1, 3); interleaved gives (0, 1) and (2, 3).",
    },
    {
      question: "Why must d be even?",
      options: ["Every coordinate needs a partner to rotate with", "Sine and cosine need even inputs", "The base requires it", "It does not have to be"],
      answer: 0,
      explanation: "Rotations act on pairs; an odd dimension leaves one coordinate unpaired.",
    },
    {
      question: "What does raising the base from 10,000 to 500,000 do?",
      options: ["Makes every pair after the first turn more slowly", "Makes pair 0 turn faster", "Removes the need for pairs", "Turns RoPE into a learned method"],
      answer: 0,
      explanation: "θ₀ = base⁰ = 1 for any base; for i > 0, a larger base gives a smaller θᵢ.",
    },
  ]),
};

// ── Lesson 8 ─────────────────────────────────────────────────────────────────

const QK_M = 2;
const QK_N = 5;
const QK = ropeWorking(ROPE_4D.query, ROPE_4D.key, QK_M, QK_N);
const QK_DK = ROPE_4D.query.length;
const QK_SAME_OFFSET = ropeAttentionScore(ROPE_4D.query, ROPE_4D.key, 0, QK_N - QK_M);
const ROT_2D = applyRoPEToQueryKey(ROPE_2D.query, ROPE_2D.key, ROPE_2D.queryPosition, ROPE_2D.keyPosition);

const ROPE_QUERY_KEY: PositionalLessonContent = {
  id: "rope-query-key",
  objectives: [
    "Explain what query and key vectors are, and where RoPE is applied to them.",
    "Rotate a query and a key for their own positions and compute the scaled attention score.",
    "Explain why the score depends on the offset n − m, and why values are not rotated.",
    "Explain the scaling by √d_k.",
  ],
  concept: [
    "Attention compares queries with keys. For each token, the model computes a query q (what this token looks for) and a key k (what it offers to the others) from its input vector with learned matrices: q = x W_Q and k = x W_K. Module 04 builds these. The attention score of a query on a key is their dot product divided by √d_k, where d_k is their dimension (Vaswani et al., 2017, §3.2.1).",
    "RoPE is applied at exactly this point (Su et al., 2021). The query of the token at position m is rotated for m, the key of the token at position n is rotated for n, and the score is computed from the rotated vectors. Each vector only knows its own absolute position. In the dot product, though, the two rotations combine into one rotation by the difference: (R(m) q) · (R(n) k) = q · R(n − m) k, because R(m)ᵀ = R(−m) for every pair. The score depends on what q and k contain and on the offset n − m.",
    "Values are not rotated. Attention also computes a value vector v for each token, and the output is a weighted mix of values (Module 04). Standard RoPE passes values through unchanged: position shapes how strongly tokens attend to each other, which is decided by the scores, and the relative-position property comes from the q · k dot product.",
    "Why divide by √d_k? If the components of q and k are independent with mean 0 and variance 1, their dot product has mean 0 and variance d_k, so scores grow with the dimension. Large scores push softmax into regions where its gradients are extremely small; dividing by √d_k brings the variance back to 1 (Vaswani et al., 2017, §3.2.1). Rotation does not affect this, because it keeps the lengths of q and k.",
  ],
  formula: {
    caption: "RoPE in scaled dot-product attention (Su et al., 2021; Vaswani et al., 2017)",
    expression: "q′ = R(m) q,   k′ = R(n) k\nscore(m, n) = q′ · k′ / √d_k\n            = q · R(n − m) k / √d_k",
    where: [
      { symbol: "q, k", meaning: "a query and a key, each with d_k components (d_k even)" },
      { symbol: "m, n", meaning: "the positions of the query’s token and the key’s token" },
      { symbol: "R(p)", meaning: "the RoPE rotation for position p: pair i turned by p · θᵢ (lesson 7)" },
      { symbol: "√d_k", meaning: "the scaling of scaled dot-product attention" },
    ],
  },
  worked: [
    { label: "q, k", working: `example values, d_k = ${QK_DK}`, result: `${fmt(ROPE_4D.query)}, ${fmt(ROPE_4D.key)}` },
    { label: "q · k, no rotation", working: `scaled: ÷ √${QK_DK}`, result: `${formatWorking(QK.plainScore)}; scaled ${formatWorking(QK.plainScore / Math.sqrt(QK_DK))}` },
    { label: `q′ = R(${QK_M}) q`, working: `pair 0 turns ${QK_M} rad, pair 1 turns ${formatWorking(QK_M * 0.01)} rad`, result: fmt(QK.query) },
    { label: `k′ = R(${QK_N}) k`, working: `pair 0 turns ${QK_N} rad, pair 1 turns ${formatWorking(QK_N * 0.01)} rad`, result: fmt(QK.key) },
    ...QK.pairs.map((p): WorkedRow => ({
      label: `Pair ${p.pair} contribution`,
      working: `relative angle ${formatWorking(p.keyAngle - p.queryAngle)} rad; q′ pair · k′ pair`,
      result: formatWorking(p.contribution),
    })),
    { label: "q′ · k′", working: "the sum of the pair contributions", result: formatWorking(QK.score) },
    { label: "Scaled score", working: `${formatWorking(QK.score)} / √${QK_DK}`, result: formatWorking(QK.score / Math.sqrt(QK_DK)) },
    { label: `Same offset at (0, ${QK_N - QK_M})`, working: "q′ · k′ with m = 0", result: scoresMatch(QK_SAME_OFFSET, QK.score) ? `${formatWorking(QK_SAME_OFFSET)}: the same` : "different" },
    { label: "|q′|, |k′|", working: `|q| = ${formatWorking(norm(ROPE_4D.query))}, |k| = ${formatWorking(norm(ROPE_4D.key))}`, result: `${formatWorking(norm(QK.query))}, ${formatWorking(norm(QK.key))}` },
  ],
  workedFigures: [
    {
      kind: "vectors",
      caption: `A 2D query and key before and after RoPE (d_k = 2, θ = 1 radian per position)`,
      axisLabels: ["x", "y"],
      points: [
        { label: "q", x: ROPE_2D.query[0], y: ROPE_2D.query[1] },
        { label: "k", x: ROPE_2D.key[0], y: ROPE_2D.key[1] },
        { label: `q′ (m = ${ROPE_2D.queryPosition})`, x: ROT_2D.query[0] ?? 0, y: ROT_2D.query[1] ?? 0 },
        { label: `k′ (n = ${ROPE_2D.keyPosition})`, x: ROT_2D.key[0] ?? 0, y: ROT_2D.key[1] ?? 0 },
      ],
      fromOrigin: true,
      angle: [`q′ (m = ${ROPE_2D.queryPosition})`, `k′ (n = ${ROPE_2D.keyPosition})`],
      note: `Example values. q turns by ${ROPE_2D.queryPosition} rad and k by ${ROPE_2D.keyPosition} rad, so the angle between them grows by n − m = ${ROPE_2D.keyPosition - ROPE_2D.queryPosition} rad. Score before: ${formatWorking(calculateAttentionScore(ROPE_2D.query, ROPE_2D.key))}; after: ${formatWorking(calculateAttentionScore(ROT_2D.query, ROT_2D.key))} (unscaled).`,
    },
  ],
  interpretation:
    "Rotation changed the score from 0.84 to about −1.38, because the angles between the pairs changed by the offset times each frequency. Lengths did not change. Moving both tokens to positions 0 and 3 gives the same score, since only n − m = 3 matters.",
  code: [
    { snippet: "apply-rope-query-key", caption: "Rotating a query and a key for their own positions" },
    { snippet: "attention-score", caption: "The (scaled) attention score" },
    { snippet: "rope-attention-score", caption: "RoPE score: rotate, then score" },
  ],
  keyLines: [
    {
      snippet: "apply-rope-query-key",
      line: "return { query: applyRoPE(query, queryPosition, options), key: applyRoPE(key, keyPosition, options) };",
      explanation: "Two independent rotations: the query for its position m, the key for its position n. Neither knows the other’s position.",
    },
    { snippet: "attention-score", line: "const score = dot(query, key);", explanation: "The comparison itself: a plain dot product." },
    { snippet: "attention-score", line: "return scaled ? score / Math.sqrt(query.length) : score;", explanation: "Scaled dot-product attention divides by √d_k, the square root of the query’s (and key’s) dimension." },
    {
      snippet: "rope-attention-score",
      line: "const rotated = applyRoPEToQueryKey(query, key, queryPosition, keyPosition, options);",
      explanation: "Rotation happens before the dot product. There is no value argument: values are not rotated.",
    },
  ],
  sharedCode: [
    { snippet: "apply-rope", caption: "Lesson 7’s rotation of a whole vector" },
    { snippet: "assertSameLength", caption: "The dimension check" },
  ],
  related: [
    { label: "Learn: how RoPE affects attention scores", href: `${LEARN}#rope-attention` },
    { label: "Experiment: RoPE", href: `${EXPERIMENT}#rope` },
  ],
  quiz: arrange([
    {
      question: "Which vectors does standard RoPE rotate?",
      options: ["Queries and keys", "Queries, keys and values", "Only the token embeddings", "Only the attention output"],
      answer: 0,
      explanation: "Values pass through unchanged; position acts through the scores.",
    },
    {
      question: "d_k = 64. What is the dot product divided by?",
      options: ["8", "64", "4,096", "32"],
      answer: 0,
      explanation: "√64 = 8.",
    },
    {
      question: "The query and the key are both at position 4. Compared with q · k, the RoPE score is…",
      options: ["the same: both turn by the same angles", "always larger", "always zero", "rotated by 4 radians"],
      answer: 0,
      explanation: "With n − m = 0 the relative rotation is R(0), the identity.",
    },
    {
      question: "The RoPE score depends on the positions m and n only through…",
      options: ["n − m", "m + n", "m alone", "m · n"],
      answer: 0,
      explanation: "(R(m) q) · (R(n) k) = q · R(n − m) k.",
    },
    {
      question: "Why is the score divided by √d_k?",
      options: [
        "So that its spread does not grow with the dimension, which would push softmax into regions with tiny gradients",
        "To normalise q and k to length 1",
        "To undo the rotation",
        "Because RoPE requires it",
      ],
      answer: 0,
      explanation: "Vaswani et al. (2017, §3.2.1): a dot product of d_k unit-variance terms has variance d_k.",
    },
  ]),
};

// ── Lesson 9 ─────────────────────────────────────────────────────────────────

const REL_Q = ROPE_4D.query;
const REL_K = ROPE_4D.key;
const REL = ropeShiftCheck(REL_Q, REL_K, 0, 1, 500);
const REL_KEY_ONLY = ropeAttentionScore(REL_Q, REL_K, 0, 6);
const REL_BEFORE = ropeAttentionScore(REL_Q, REL_K, 1, 0);
const BIG = ropeShiftCheck([3000, -1200, 2500, 4000], [-2200, 3100, 1800, 2700], 0, 1, 500);
const SINUSOIDAL_SHIFT = compareMethods(REL_Q, REL_K, 1, 3, 20, createLearnedPositionTable(32, 4)).results.find((r) => r.method === "sinusoidal");
const exp = (value: number) => (value === 0 ? "0" : value.toExponential(1).replace("e-", " × 10^−"));
const digits = (value: number) => String(value).replace("-", "−");

const RELATIVE_POSITION: PositionalLessonContent = {
  id: "relative-position",
  objectives: [
    "Distinguish absolute from relative position.",
    "Show that a RoPE score is unchanged when both positions move by the same amount, and changes when only one moves.",
    "Compare floating-point results with an appropriate tolerance.",
    "State what this property does and does not imply for a whole Transformer.",
  ],
  concept: [
    "Absolute position is where a token is: position 7. Relative position is how far apart two tokens are: the key 3 positions after the query. Learned and sinusoidal methods give each token its absolute position; anything the model knows about offsets it must learn to work out from them. RoPE also gives each token its absolute position, but the attention score sees only the difference.",
    "The reason is lesson 8’s identity, q′ · k′ = q · R(n − m) k. Move both positions by the same shift s and the offset (n + s) − (m + s) = n − m is unchanged, so the score is unchanged. Move only one and the offset changes, and in general so does the score. A key before the query (a negative offset) is a different offset from a key after it, and usually gives a different score.",
    "In exact arithmetic the two scores are equal. Computers round: sin and cos of large angles and the sums of products carry errors of about 10⁻¹⁶ relative to the numbers involved. So the check uses a tolerance, and it must be relative. For scores in the millions the rounding error itself exceeds 10⁻⁹, so a fixed absolute tolerance would report equal scores as different.",
    "What this does and does not show. The property holds for one RoPE score: a query, a key and two positions. It does not make a whole Transformer give the same output when a sequence is shifted. The set of tokens present, causal masks, padding, the softmax over all keys, other layers and any other position information all still depend on actual positions. And a model is only reliable for offsets like those it was trained on.",
  ],
  formula: {
    caption: "The relative-position property of RoPE, and a floating-point comparison",
    expression: "score(m + s, n + s) = score(m, n)\n|a − b| ≤ 10⁻⁹ · max(1, |a|, |b|)",
    where: [
      { symbol: "score(m, n)", meaning: "the RoPE score of a query at m and a key at n: q · R(n − m) k" },
      { symbol: "s", meaning: "a shift (0, 1, 2, …) applied to both positions" },
      { symbol: "|a − b| ≤ …", meaning: "when two computed scores a and b count as equal" },
      { symbol: "10⁻⁹", meaning: "the relative tolerance used by `scoresMatch`, far above rounding error and far below real differences" },
    ],
  },
  worked: [
    { label: "score(0, 1)", working: "offset 1; every stored digit", result: digits(REL.score) },
    { label: "score(500, 501)", working: "offset 1, shifted by 500", result: digits(REL.shiftedScore) },
    { label: "Difference", working: "|score(0, 1) − score(500, 501)|", result: exp(REL.difference) },
    { label: "score(0, 1) === score(500, 501)", working: "exact comparison", result: String(REL.score === REL.shiftedScore) },
    { label: "scoresMatch(…)", working: "relative tolerance 10⁻⁹", result: String(REL.matches) },
    { label: "score(0, 6)", working: "only the key moved: offset 6", result: `${formatWorking(REL_KEY_ONLY)}, ${scoresMatch(REL_KEY_ONLY, REL.score) ? "the same" : "different"}` },
    { label: "score(1, 0)", working: "key before the query: offset −1", result: `${formatWorking(REL_BEFORE)}, ${scoresMatch(REL_BEFORE, REL.score) ? "the same as offset 1" : "different from offset 1"}` },
    { label: "Large vectors, shift 500", working: "scores near 4 million", result: `difference ${exp(BIG.difference)}; relative match ${BIG.matches}` },
    {
      label: "Added sinusoids, (1, 3) vs (21, 23)",
      working: "(a + PE(i)) · (b + PE(j)), lesson 4’s method",
      result: SINUSOIDAL_SHIFT?.score != null && SINUSOIDAL_SHIFT.shiftedScore != null ? `${formatWorking(SINUSOIDAL_SHIFT.score)} vs ${formatWorking(SINUSOIDAL_SHIFT.shiftedScore)}` : "n/a",
    },
  ],
  interpretation:
    "Shifting both positions by 500 changed the score only in its last digits, a rounding error far below the tolerance, while moving only the key changed it substantially. With added sinusoids, the same shift changes the score, because the cross terms such as a · PE(j) depend on where the tokens are.",
  code: [
    { snippet: "rope-shift-check", caption: "Score, shifted score, and whether they match" },
    { snippet: "scores-match", caption: "A relative floating-point comparison" },
  ],
  keyLines: [
    { snippet: "rope-shift-check", line: "assertPosition(shift);", explanation: "Shifts are whole numbers from 0, so both shifted positions are valid positions." },
    {
      snippet: "rope-shift-check",
      line: "const shiftedScore = ropeAttentionScore(query, key, queryPosition + shift, keyPosition + shift, options);",
      explanation: "Both positions move by the same amount; the vectors q and k stay the same.",
    },
    { snippet: "rope-shift-check", line: "matches: scoresMatch(score, shiftedScore),", explanation: "Never `===` for computed floating-point results." },
    {
      snippet: "scores-match",
      line: "return Math.abs(a - b) <= tolerance * Math.max(1, Math.abs(a), Math.abs(b));",
      explanation: "The allowed difference grows with the size of the numbers; `max(1, …)` keeps it from shrinking to nothing near 0.",
    },
  ],
  sharedCode: [{ snippet: "rope-attention-score", caption: "Lesson 8’s RoPE score" }],
  related: [
    { label: "Learn: absolute versus relative position", href: `${LEARN}#absolute-versus-relative` },
    { label: "Learn: how RoPE affects attention scores", href: `${LEARN}#rope-attention` },
    { label: "Experiment: RoPE", href: `${EXPERIMENT}#rope` },
    { label: "Experiment: compare methods", href: `${EXPERIMENT}#compare` },
  ],
  quiz: arrange([
    {
      question: "With RoPE, which score is guaranteed to equal score(2, 5) (up to rounding)?",
      options: ["score(12, 15)", "score(2, 15)", "score(5, 2)", "score(12, 5)"],
      answer: 0,
      explanation: "Only a shift of both positions keeps the offset n − m = 3.",
    },
    {
      question: "Why compare the two scores with a tolerance instead of `===`?",
      options: [
        "Rounding in sin, cos and sums can make mathematically equal results differ in the last digits",
        "`===` does not work on negative numbers",
        "RoPE adds random noise",
        "To let scores at different offsets match",
      ],
      answer: 0,
      explanation: "Floating-point results are approximations; equal formulas can round differently.",
    },
    {
      question: "Why is the tolerance relative to the size of the scores?",
      options: ["Rounding errors grow with the magnitude of the numbers", "To make small scores always match", "Because scores are percentages", "It should not be: absolute is better"],
      answer: 0,
      explanation: "A number near 4 million is stored with an error near 10⁻⁹; a number near 1, near 10⁻¹⁶.",
    },
    {
      question: "Does RoPE make a whole Transformer give the same output when every token is shifted by 10 positions?",
      options: [
        "Not in general: the property is about one query–key score; masks, padding, the set of tokens and other layers still depend on positions",
        "Yes, always",
        "Only with learned positions",
        "Only when d_k is even",
      ],
      answer: 0,
      explanation: "The demonstration covers a single score, not the whole network.",
    },
    {
      question: "With added sinusoidal encodings, is score(m, n) equal to score(m + s, n + s)?",
      options: ["Not in general: terms such as a · PE(n) depend on absolute positions", "Yes, always", "Only for s = 1", "Only for odd d_model"],
      answer: 0,
      explanation: "Expanding (a + PE(m)) · (b + PE(n)) gives cross terms that change with absolute position.",
    },
  ]),
};

// ── Lesson 10 ────────────────────────────────────────────────────────────────

const PIPE_TOKENS: readonly OrderVocabularyToken[] = SENTENCE;
const PIPE: Readonly<Record<PositionMethod, ReturnType<typeof runPositionalPipeline>>> = {
  none: runPositionalPipeline(PIPE_TOKENS, PIPELINE_MODEL, "none"),
  learned: runPositionalPipeline(PIPE_TOKENS, PIPELINE_MODEL, "learned"),
  sinusoidal: runPositionalPipeline(PIPE_TOKENS, PIPELINE_MODEL, "sinusoidal"),
  rope: runPositionalPipeline(PIPE_TOKENS, PIPELINE_MODEL, "rope"),
};
const ROPE_PIPE = PIPE.rope;
const QI = 1;
const KJ = 4;
const signed = (value: number) => (value < 0 ? `(${formatWorking(value)})` : formatWorking(value));
const projectionWorking = (x: Vector, W: Matrix, column: number) => x.map((value, r) => `${signed(value)}·${signed(W[r]?.[column] ?? 0)}`).join(" + ");
const theRowsEqual = (method: PositionMethod) => JSON.stringify(PIPE[method].scores[0]) === JSON.stringify(PIPE[method].scores[3]);
const LEARNED_PARAMETERS = PIPELINE_MODEL.learnedTable.length * D;

const PIPELINE: PositionalLessonContent = {
  id: "pipeline",
  objectives: [
    "Trace one sentence from tokens to attention scores, with every intermediate value.",
    "State where each method applies position: added to the input, or rotating queries and keys.",
    "Give the shape of every matrix for one attention head.",
    "Compare the methods on the same sentence.",
  ],
  concept: [
    "This lesson puts every step together for one attention head. Each token is looked up by ID in an embedding table (Module 02), positional information is applied, queries and keys are computed with learned projections, and every query is scored against every key.",
    "Where position enters depends on the method. Learned and sinusoidal positional embeddings are added to the token embeddings once, before the first layer: X = E + P. The queries and keys then inherit position from X. RoPE adds nothing: X = E, and the queries and keys are rotated inside attention, after the projections, in every layer. A model normally uses one method; the runner lets you switch between them on the same sentence.",
    "Shapes for one head: X is [n, d_model]; W_Q and W_K are [d_model, d_k]; Q = X W_Q and K = X W_K are [n, d_k]; and the score matrix Q Kᵀ / √d_k is [n, n], one score for every (query, key) pair. Here n = 5, d_model = 4 and d_k = 2, and the weights are hand-made. Softmax, value vectors and the attention output come next, in Module 04, Self-Attention.",
    "Without any position information, the two “the” tokens have identical rows of X, so identical queries and keys, and identical rows and columns in the score matrix: attention cannot tell them apart. Each method breaks that tie, at a different point in the pipeline.",
  ],
  formula: {
    caption: "From token embeddings to position-aware attention scores (one head)",
    expression: "X = E + P          learned, sinusoidal\nX = E              RoPE\nQ = X W_Q,  K = X W_K\nqᵢ ← R(i) qᵢ,  kⱼ ← R(j) kⱼ   RoPE\nscores = Q Kᵀ / √d_k",
    where: [
      { symbol: "E", meaning: "[n, d_model]: the token embeddings, one row per token" },
      { symbol: "P", meaning: "[n, d_model]: the position vectors (learned rows or sinusoidal encodings)" },
      { symbol: "W_Q, W_K", meaning: "[d_model, d_k]: learned projections (hand-made here)" },
      { symbol: "Q, K", meaning: "[n, d_k]: one query and one key per token" },
      { symbol: "scores", meaning: "[n, n]: scores[i][j] is how strongly query i matches key j, before softmax" },
    ],
  },
  ideaFigures: [
    {
      kind: "flow",
      caption: "Learned or sinusoidal: position is added to the input",
      steps: [
        { label: "Tokens", kind: "data", detail: PIPE_TOKENS.join(" ") },
        { label: "look up IDs", kind: "process" },
        { label: "Token IDs", kind: "data", detail: ROPE_PIPE.ids.join(", ") },
        { label: "embedding rows", kind: "process" },
        { label: "E", kind: "data", detail: "[5, 4]" },
        { label: "+ P", kind: "process" },
        { label: "X", kind: "data", detail: "[5, 4]" },
        { label: "× W_Q, × W_K", kind: "process" },
        { label: "Q, K", kind: "data", detail: "[5, 2]" },
        { label: "Q Kᵀ / √d_k", kind: "process" },
        { label: "Scores", kind: "data", detail: "[5, 5]" },
      ],
    },
    {
      kind: "flow",
      caption: "RoPE: position rotates the queries and keys",
      steps: [
        { label: "Tokens", kind: "data", detail: PIPE_TOKENS.join(" ") },
        { label: "look up IDs", kind: "process" },
        { label: "Token IDs", kind: "data", detail: ROPE_PIPE.ids.join(", ") },
        { label: "embedding rows", kind: "process" },
        { label: "X = E", kind: "data", detail: "[5, 4]" },
        { label: "× W_Q, × W_K", kind: "process" },
        { label: "Q, K", kind: "data", detail: "[5, 2]" },
        { label: "rotate row i by R(i)", kind: "process" },
        { label: "Q′, K′", kind: "data", detail: "[5, 2]" },
        { label: "Q′ K′ᵀ / √d_k", kind: "process" },
        { label: "Scores", kind: "data", detail: "[5, 5]" },
      ],
      note: "With RoPE the rotation is repeated in every attention layer; added position vectors enter once, at the input.",
    },
  ],
  worked: [
    { label: "Token IDs", working: PIPE_TOKENS.map((token, p) => `${token} → ${ROPE_PIPE.ids[p]}`).join(", "), result: `[${ROPE_PIPE.ids.join(", ")}]` },
    { label: `E[dog]`, working: "row 1 of the embedding table", result: fmt(ROPE_PIPE.embeddings[QI] ?? []) },
    { label: "X[1], sinusoidal", working: `E[dog] + PE(1) = ${fmt(ROPE_PIPE.embeddings[QI] ?? [])} + ${fmt(PIPE.sinusoidal.positions?.[QI] ?? [])}`, result: fmt(PIPE.sinusoidal.inputs[QI] ?? []) },
    { label: "X[1], RoPE", working: "nothing is added", result: fmt(ROPE_PIPE.inputs[QI] ?? []) },
    {
      label: "q[1] = X[1] W_Q, RoPE",
      working: `[${projectionWorking(ROPE_PIPE.inputs[QI] ?? [], PIPELINE_MODEL.wq, 0)}, ${projectionWorking(ROPE_PIPE.inputs[QI] ?? [], PIPELINE_MODEL.wq, 1)}]`,
      result: fmt(ROPE_PIPE.queries[QI] ?? []),
    },
    { label: "k[4] = X[4] W_K, RoPE", working: `man: ${fmt(ROPE_PIPE.inputs[KJ] ?? [])} W_K`, result: fmt(ROPE_PIPE.keys[KJ] ?? []) },
    { label: "q′[1] = R(1) q[1]", working: "d_k = 2: one pair, θ = 1, turned 1 rad", result: fmt(ROPE_PIPE.rotatedQueries?.[QI] ?? []) },
    { label: "k′[4] = R(4) k[4]", working: "turned 4 rad", result: fmt(ROPE_PIPE.rotatedKeys?.[KJ] ?? []) },
    {
      label: "scores[1][4] (dog → man)",
      working: `q′ · k′ / √2 = ${formatWorking(dot(ROPE_PIPE.rotatedQueries?.[QI] ?? [], ROPE_PIPE.rotatedKeys?.[KJ] ?? []))} / ${formatWorking(Math.SQRT2)}`,
      result: formatWorking(ROPE_PIPE.scores[QI]?.[KJ] ?? 0),
    },
  ],
  matrix: {
    caption: "RoPE scores: Q′ K′ᵀ / √d_k for “the dog bites the man”",
    rowLabels: PIPE_TOKENS.map((token, i) => `q${i} ${token}`),
    columnLabels: PIPE_TOKENS.map((token, j) => `k${j} ${token}`),
    values: ROPE_PIPE.scores,
    note: "Rows are queries, columns are keys. Values rounded to 2 decimals. These are scores before softmax, from hand-made embeddings and weights.",
  },
  workedFigures: [
    {
      kind: "table",
      caption: "The four choices on the same sentence",
      columns: ["Method", "Where position enters", "Parameters for position", "Score rows of the two “the” tokens"],
      rows: [
        ["None", "Nowhere", "0", theRowsEqual("none") ? "identical" : "different"],
        ["Learned", "Added to E, once, before the first layer", `${LEARNED_PARAMETERS} (8 rows × d_model)`, theRowsEqual("learned") ? "identical" : "different"],
        ["Sinusoidal", "Added to E, once, before the first layer", "0 (fixed formula)", theRowsEqual("sinusoidal") ? "identical" : "different"],
        ["RoPE", "Rotates q and k inside attention, in every layer", "0 (fixed angles)", theRowsEqual("rope") ? "identical" : "different"],
      ],
    },
    {
      kind: "table",
      caption: "What each method offers and costs",
      columns: ["", "Learned", "Sinusoidal", "RoPE"],
      rows: [
        ["Maximum length", "The table’s rows", "None in the formula", "None in the formula"],
        ["Score depends on", "Content and absolute positions", "Content and absolute positions", "Content and the offset n − m"],
        ["Beyond trained lengths", "No vector exists", "Defined; generalisation not guaranteed", "Defined; long offsets need care"],
      ],
    },
  ],
  interpretation:
    "Without position, query rows 0 and 3 (both “the”) are identical. With any of the three methods they differ, but for different reasons. Learned and sinusoidal vectors changed X before the projections. RoPE left X alone and turned each query and key by its own position after the projections, so each score reflects the distance between the two tokens.",
  code: [
    { snippet: "positional-pipeline", caption: "The whole pipeline, one method at a time" },
    { snippet: "token-ids", caption: "Step 1: tokens to IDs" },
    { snippet: "project-rows", caption: "Queries and keys: X times a weight matrix" },
    { snippet: "score-matrix", caption: "Every query against every key, scaled by √d_k" },
  ],
  keyLines: [
    {
      snippet: "positional-pipeline",
      line: "const inputs = positions ? addPositionalEncodings(embeddings, positions) : embeddings;",
      explanation: "Learned and sinusoidal: X = E + P (lesson 4). None and RoPE: X = E.",
    },
    { snippet: "positional-pipeline", line: "const queries = projectRows(inputs, model.wq);", explanation: "Q = X W_Q: [n, d_model] × [d_model, d_k] = [n, d_k]." },
    {
      snippet: "positional-pipeline",
      line: "const rotatedQueries = method === \"rope\" ? queries.map((q, i) => applyRoPE(q, i, rope)) : null;",
      explanation: "RoPE acts after the projection: query i is turned for position i (lesson 8).",
    },
    { snippet: "positional-pipeline", line: "scores: scoreMatrix(rotatedQueries ?? queries, rotatedKeys ?? keys),", explanation: "The rotated vectors for RoPE, the plain ones otherwise." },
    { snippet: "project-rows", line: "return vectorTimesMatrix(x, weights);", explanation: "One row times the weight matrix, after the shape checks above it." },
  ],
  sharedCode: [
    { snippet: "add-positional-encodings", caption: "Lesson 4: X = E + P" },
    { snippet: "apply-rope", caption: "Lesson 7: rotating one vector" },
    { snippet: "attention-score", caption: "Lesson 8: the scaled score" },
  ],
  related: [
    { label: "Learn: complete pipeline summary", href: `${LEARN}#pipeline-summary` },
    { label: "Learn: comparing methods", href: `${LEARN}#comparison` },
    { label: "Experiment: compare methods", href: `${EXPERIMENT}#compare` },
  ],
  quiz: arrange([
    {
      question: "In a model with sinusoidal positions, where is position applied?",
      options: ["Added to the token embeddings before the first layer", "To queries and keys in every layer", "To the value vectors", "To the softmax output"],
      answer: 0,
      explanation: "X = E + PE, once, at the input.",
    },
    {
      question: "In a model with RoPE, what is X?",
      options: ["The token embeddings, unchanged", "E + PE", "E rotated by position", "The query matrix"],
      answer: 0,
      explanation: "RoPE adds nothing to the input; it rotates q and k inside attention.",
    },
    {
      question: "n = 5, d_model = 4 and d_k = 2. What is the shape of Q Kᵀ?",
      options: ["[5, 5]", "[5, 2]", "[2, 2]", "[4, 4]"],
      answer: 0,
      explanation: "[5, 2] × [2, 5] = [5, 5]: one score per (query, key) pair.",
    },
    {
      question: "Why are q and k rotated after the projections instead of rotating X before them?",
      options: [
        "W_Q and W_K would mix the rotated coordinates, and the score would no longer depend only on the offset",
        "Because X has an odd dimension",
        "It makes no difference",
        "To save memory",
      ],
      answer: 0,
      explanation: "q · R(n − m) k needs the rotations to act on q and k themselves.",
    },
    {
      question: "Without position information, what happens to two identical tokens in a sentence?",
      options: ["They get identical queries, keys and score rows", "Their neighbours make their scores differ", "They are removed", "They are merged into one token"],
      answer: 0,
      explanation: "Same embedding, same projections, same scores: attention cannot tell them apart.",
    },
    {
      question: "Which statement is accurate?",
      options: [
        "A learned table has a maximum length; sinusoidal and RoPE values exist for any position, though a model may not generalise beyond the lengths it was trained on",
        "RoPE angles are learned during training",
        "Sinusoidal encodings must be trained",
        "All three methods rotate the value vectors",
      ],
      answer: 0,
      explanation: "This is the length trade-off of the three methods.",
    },
  ]),
};

export const COURSE_LESSON_CONTENT: readonly PositionalLessonContent[] = [
  POSITION_VECTORS,
  SINUSOIDAL,
  ENCODING_MATRIX,
  ADDING_POSITIONS,
  LEARNED_POSITIONS,
  ROTATION,
  ROPE,
  ROPE_QUERY_KEY,
  RELATIVE_POSITION,
  PIPELINE,
];
