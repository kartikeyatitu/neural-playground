/**
 * Written content for Embeddings Implement lessons 2–7. Code is not written here: lessons
 * name snippets of the real source, and worked examples are computed by the lesson's own
 * functions when this module loads. Inline `code` in text renders as code.
 */
import { EXAMPLE_POSITIONS } from "../../embeddings/example-data";
import { addPositions } from "../../../lib/embeddings/positional";
import { formatCompact } from "../../../lib/embeddings/similarity";
import { formatBytes } from "../../../lib/embeddings/table";
import { trainingStep } from "../../../lib/embeddings/training";
import { formatVector, normalize } from "../../../lib/embeddings/vector-math";
import { lookupSequence, oneHotLookup, tokenIds } from "../../../lib/embeddings-course/lookup";
import { getRow, matrixShape } from "../../../lib/embeddings-course/matrix";
import { comparePositions, embedText } from "../../../lib/embeddings-course/pipeline";
import { EXAMPLE_MATRIX, type ExerciseLessonId } from "../../../lib/embeddings-course/registry";
import { cosineSimilarity, mostSimilar } from "../../../lib/embeddings-course/similarity";
import type { QuizQuestion } from "../types";

export interface CourseLessonContent {
  id: ExerciseLessonId;
  objectives: readonly string[];
  concept: readonly string[];
  worked: readonly { label: string; working: string; result: string }[];
  interpretation: string;
  code: readonly { snippet: string; caption: string }[];
  sharedCode: readonly { snippet: string; caption: string }[];
  /** Links to the matching Learn section and Experiment explorer. */
  related: readonly { label: string; href: string }[];
  quiz: readonly QuizQuestion[];
}

const E = EXAMPLE_MATRIX;
const P = EXAMPLE_POSITIONS;
const LEARN = "/learn/embeddings";
const EXPERIMENT = "/learn/embeddings/experiment";

// Worked values, computed once by the lesson code.
const small = matrixShape(7, 4);
const large = matrixShape(50_000, 768);
const sentence = "the cat and the dog";
const ids = tokenIds(E, sentence);
const rows = lookupSequence(E, ids);
const catDog = cosineSimilarity(getRow(E, 2), getRow(E, 3));
const neighbours = mostSimilar(E, "cat", 2);
const step = trainingStep({ embedding: [0.5, -0.2], outputs: [[1, 0], [0, 1]], target: 0 }, 0.5);
const inputs = addPositions(rows, P);
const pipeline = embedText(E, P, sentence);
const theThe = comparePositions(pipeline, 0, 3);

export const COURSE_LESSON_CONTENT: readonly CourseLessonContent[] = [
  {
    id: "embedding-matrix",
    objectives: [
      "Describe the embedding matrix as V rows (one per token) by d columns.",
      "Create and validate a matrix with repeatable random initial values.",
      "Calculate its parameter count and memory.",
      "Read a row safely, rejecting IDs outside 0 to V − 1.",
    ],
    concept: [
      "An embedding layer stores one vector per vocabulary token in a matrix E with V rows and d columns. V is fixed by the tokenizer; d is a design choice, and it is also the width of every later layer.",
      "Before training, the values are small random numbers. This course uses a seeded generator, so the “random” start is the same on every visit; real frameworks draw from a distribution such as a normal with a small standard deviation.",
      "Every number in E is a learned parameter, so V × d decides the table's cost. Reading row t is the whole of an embedding lookup, so the row access must refuse IDs that do not exist rather than return nothing.",
    ],
    worked: [
      { label: "Example table", working: "V = 7 tokens, d = 4", result: `${small.parameters} parameters` },
      { label: "Memory, FP32", working: `${small.parameters} × 4 bytes`, result: formatBytes(small.bytesFp32) },
      { label: "Illustrative real size", working: "50,000 × 768", result: `${large.parameters.toLocaleString("en-US")} parameters` },
      { label: "Its memory, FP32", working: `${large.parameters.toLocaleString("en-US")} × 4 bytes`, result: formatBytes(large.bytesFp32) },
      { label: "getRow(E, 2)", working: "row 2 = “cat”", result: formatVector(getRow(E, 2)) },
    ],
    interpretation: "Training also needs memory for a gradient and optimiser state for every one of these numbers, so the table's real training cost is several times its stored size.",
    code: [
      { snippet: "embedding-matrix", caption: "Creating a validated V × d matrix" },
      { snippet: "matrix-shape", caption: "Size and memory, without creating the table" },
      { snippet: "get-row", caption: "Safe row access" },
    ],
    sharedCode: [],
    related: [
      { label: "Learn §04: the embedding matrix", href: `${LEARN}#embedding-matrix` },
      { label: "Experiment: Matrix size", href: `${EXPERIMENT}#matrix-size` },
    ],
    quiz: [
      {
        question: "A vocabulary of 32,000 tokens with d = 512. How many parameters does the embedding table hold?",
        options: ["32,512", "16,384,000", "512", "32,000"],
        answer: 1,
        explanation: "V × d = 32,000 × 512 = 16,384,000.",
      },
      {
        question: "Why must `getRow` throw for ID 7 in a 7-row table?",
        options: ["IDs run from 0 to 6, so row 7 does not exist", "Because 7 is odd", "It should return row 0 instead", "Because d is 4"],
        answer: 0,
        explanation: "Returning undefined would let a bug travel silently into later layers; an error stops it where it happens.",
      },
    ],
  },
  {
    id: "embedding-lookup",
    objectives: [
      "Map text to token IDs with a vocabulary, rejecting unknown tokens.",
      "Look up one row per ID, preserving order and repeats.",
      "Show that onehot(id) · E gives exactly row id.",
    ],
    concept: [
      "A lookup turns a sequence of token IDs into a sequence of vectors: position i gets row t_i of E. Order is preserved and repeated tokens get identical rows, because the row depends only on the ID.",
      "Mathematically the lookup is a matrix product: a one-hot row vector (a 1 at index t, 0 elsewhere) times E keeps only row t. Libraries index instead, because multiplying by thousands of zeros is wasted work, but the product view is how gradients reach the table.",
      "This course's toy tokenizer lowercases and splits on spaces and punctuation. A word outside the 7-token vocabulary has no ID, so it is reported as an error rather than skipped.",
    ],
    worked: [
      { label: "tokenIds", working: `“${sentence}”`, result: `[${ids.join(", ")}]` },
      { label: "position 0 (the)", working: "row 1", result: formatVector(rows[0] ?? []) },
      { label: "position 3 (the)", working: "row 1 again", result: formatVector(rows[3] ?? []) },
      { label: "onehot(2) · E", working: "[0, 0, 1, 0, 0, 0, 0] · E", result: formatVector(oneHotLookup(E, 2)) },
    ],
    interpretation: "Positions 0 and 3 receive exactly the same vector: the lookup knows which token is there, not where it is. Lesson 6 adds the position.",
    code: [
      { snippet: "token-ids", caption: "Text to token IDs" },
      { snippet: "lookup-sequence", caption: "IDs to rows, in order" },
      { snippet: "one-hot-lookup", caption: "The same lookup as a matrix product" },
    ],
    sharedCode: [
      { snippet: "tokenizeToy", caption: "The toy tokenizer (shared with the Experiment)" },
      { snippet: "oneHot", caption: "Building a one-hot vector" },
      { snippet: "vectorTimesMatrix", caption: "Row vector × matrix" },
    ],
    related: [
      { label: "Learn §05: embedding lookup", href: `${LEARN}#embedding-lookup` },
      { label: "Experiment: Embedding lookup", href: `${EXPERIMENT}#lookup` },
    ],
    quiz: [
      {
        question: "In `[1, 2, 6, 1, 3]`, what is true of the vectors at positions 0 and 3?",
        options: ["They are identical: both are row 1", "Position 3 is row 3", "Position 3 is twice position 0", "They are opposite"],
        answer: 0,
        explanation: "The row depends only on the token ID, and both positions hold ID 1.",
      },
      {
        question: "Why do libraries index instead of multiplying by a one-hot vector?",
        options: ["The results differ", "Indexing gives the same row without V × d multiplications, most of them by zero", "One-hot vectors cannot be multiplied", "Indexing is less accurate"],
        answer: 1,
        explanation: "Both give exactly the same row; indexing simply skips the wasted work.",
      },
    ],
  },
  {
    id: "similarity",
    objectives: [
      "Compute cosine similarity and explain why it ignores length.",
      "Normalise a vector to length 1.",
      "Rank vocabulary tokens by similarity, excluding the query and zero rows.",
      "State what a similarity ranking does and does not show.",
    ],
    concept: [
      "Cosine similarity divides the dot product by both lengths, leaving only the angle: 1 for the same direction, 0 for perpendicular, −1 for opposite. Normalising a vector, dividing it by its length, makes its length 1, after which cosine similarity is just a dot product.",
      "Nearest-neighbour search compares one row with every other row and sorts by cosine similarity. The query must be skipped (every vector is most similar to itself), and so must zero vectors such as a padding row, whose direction is undefined.",
      "A high cosine means two rows point the same way, usually because the tokens are used in similar contexts. It is not proof of equal meaning: opposites often score high too.",
    ],
    worked: [
      { label: "cos(cat, dog)", working: "0.82 / (√0.90 · √0.78)", result: formatCompact(catDog) },
      { label: "normalize([3, 4])", working: "[3, 4] / 5", result: formatVector(normalize([3, 4])) },
      ...neighbours.map((n, i) => ({ label: `cat's #${i + 1}`, working: n.token, result: `cos ${formatCompact(n.cosine)}` })),
    ],
    interpretation: "In this hand-made table dog is cat's clear nearest neighbour. Every other row points away from cat (negative cosine), which is why they rank so low.",
    code: [
      { snippet: "cosine-similarity", caption: "Cosine similarity with explicit errors" },
      { snippet: "most-similar", caption: "Ranking by token" },
    ],
    sharedCode: [
      { snippet: "nearestNeighbours", caption: "The shared ranking (lib/embeddings/neighbours.ts)" },
      { snippet: "normalize", caption: "Normalising a vector" },
    ],
    related: [
      { label: "Learn §09: dot product and cosine similarity", href: `${LEARN}#similarity` },
      { label: "Experiment: Similarity (2D)", href: `${EXPERIMENT}#similarity` },
    ],
    quiz: [
      {
        question: "Why rank by cosine similarity rather than by the dot product?",
        options: ["The dot product also grows with vector length, so long vectors would rank high whatever their direction", "The dot product is slower", "Cosine similarity is always positive", "They always give the same order"],
        answer: 0,
        explanation: "Cosine divides out both lengths and compares directions only.",
      },
      {
        question: "Two tokens have cosine similarity 0.97. What can you conclude?",
        options: ["They mean the same thing", "Their vectors point in nearly the same direction, often because they are used in similar contexts", "One is a synonym of the other", "They appear next to each other"],
        answer: 1,
        explanation: "Similarity of direction is evidence of related usage, not of identical meaning.",
      },
    ],
  },
  {
    id: "training",
    objectives: [
      "Follow the forward pass, loss, gradient and update for one embedding row.",
      "Implement e ← e − η · gradient.",
      "Show that only the rows used in a batch change.",
      "See how the learning rate affects progress.",
    ],
    concept: [
      "During training the model predicts, a loss measures how wrong the prediction was, and backpropagation gives the gradient of the loss for each parameter. Gradient descent moves each parameter a small step against its gradient: e ← e − η · ∂L/∂e.",
      "In this simplified example the “model” is one dot product per candidate next token, followed by softmax and cross-entropy loss. A real language model sends the gradient back through many layers, but the update to the embedding row has the same form.",
      "Only the rows that were looked up receive a gradient, so every other row of the table stays exactly as it was. Too large a learning rate can overshoot; too small makes progress slow.",
    ],
    worked: [
      { label: "p(sat) before", working: "softmax([0.5, −0.2])", result: formatCompact(step.before.probabilities[0] ?? 0) },
      { label: "loss before", working: "−log p(sat)", result: formatCompact(step.before.loss) },
      { label: "gradient", working: "Σ (p_k − y_k) w_k", result: formatVector(step.gradient, 3) },
      { label: "update, η = 0.5", working: "e − 0.5 · gradient", result: formatVector(step.updated, 3) },
      { label: "loss after", working: "recomputed", result: formatCompact(step.after.loss) },
    ],
    interpretation: "One step raises the probability of the correct token and lowers the loss. This is a teaching example, not a full Transformer training loop.",
    code: [
      { snippet: "train-steps", caption: "Repeating the step" },
      { snippet: "update-row", caption: "Updating one row of the table" },
    ],
    sharedCode: [
      { snippet: "evaluate", caption: "Forward pass and loss (lib/embeddings/training.ts)" },
      { snippet: "embeddingGradient", caption: "The gradient for the embedding" },
      { snippet: "trainingStep", caption: "One full step" },
    ],
    related: [
      { label: "Learn §07: training through loss and gradients", href: `${LEARN}#training` },
      { label: "Learn §06: initialisation", href: `${LEARN}#initialisation` },
    ],
    quiz: [
      {
        question: "A batch uses tokens 1, 2 and 6. Which rows of E does one plain gradient-descent step change?",
        options: ["Every row", "Rows 1, 2 and 6 only", "Row 0 only", "None until the end of training"],
        answer: 1,
        explanation: "Rows that were not looked up have zero gradient, so plain gradient descent leaves them unchanged.",
      },
      {
        question: "What does `e + η · gradient` do?",
        options: ["Gradient descent", "Gradient ascent: it increases the loss", "Nothing", "Normalises e"],
        answer: 1,
        explanation: "The gradient points uphill; descent subtracts it.",
      },
    ],
  },
  {
    id: "positions",
    objectives: [
      "Explain why token embeddings alone carry no position.",
      "Implement X = E + P, element by element.",
      "Validate that every position has a row of P with the same dimension.",
    ],
    concept: [
      "The embedding row for a token is the same at every position, and self-attention on its own ignores order. So position is supplied separately. In a learned position table, as in BERT and GPT-2, position i has its own trained row P[i].",
      "The input to the first Transformer block is the sum X[i] = E[t_i] + P[i]: same-length vectors added component by component. The two copies of “the” share a token row but receive different position rows, so their inputs differ.",
      "Sinusoidal encodings and rotary position embeddings (RoPE) are other ways to supply position; they belong to Module 03.",
    ],
    worked: [
      { label: "x₀ = the + P[0]", working: `${formatVector(rows[0] ?? [])} + ${formatVector(P[0] ?? [])}`, result: formatVector(inputs[0] ?? []) },
      { label: "x₃ = the + P[3]", working: `${formatVector(rows[3] ?? [])} + ${formatVector(P[3] ?? [])}`, result: formatVector(inputs[3] ?? []) },
    ],
    interpretation: "Identical token rows, different inputs: position is now part of the vector the model receives. The position values here are illustrative.",
    code: [],
    sharedCode: [{ snippet: "addPositions", caption: "X = E + P (lib/embeddings/positional.ts)" }],
    related: [
      { label: "Learn §10: embeddings in the Transformer input", href: `${LEARN}#transformer-input` },
      { label: "Learn §11: static versus contextual", href: `${LEARN}#static-versus-contextual` },
    ],
    quiz: [
      {
        question: "Why must P have at least as many rows as the sequence has tokens?",
        options: ["Every position needs its own position vector", "To match the vocabulary size", "To make the dot product work", "It does not need to"],
        answer: 0,
        explanation: "Position i adds P[i]; a missing row means the position has no encoding.",
      },
      {
        question: "Before adding positions, the two “the” rows are identical. After adding them, they are…",
        options: ["Still identical", "Different, because P[0] ≠ P[3]", "Opposite", "Zero"],
        answer: 1,
        explanation: "Same token row plus different position rows gives different inputs.",
      },
    ],
  },
  {
    id: "pipeline",
    objectives: [
      "Run every stage from text to Transformer input.",
      "Inspect the intermediate result at each stage.",
      "Measure how adding positions changes the similarity of repeated tokens.",
    ],
    concept: [
      "This lesson joins the previous ones: text → tokens → token IDs → rows of E → X = E + P. Each stage can fail for a clear reason (an unknown token, or a sequence longer than the position table), and the pipeline reports it.",
      "The comparison at the end makes the role of position measurable. Two copies of a token start with cosine similarity exactly 1, because they read the same row. After adding position vectors the similarity drops below 1: the inputs now say where each token is.",
      "Everything after this point, attention and the feed-forward layers, works on X. The hidden states they compute are the contextual representations that change with the surrounding text.",
    ],
    worked: [
      { label: "1. token IDs", working: `“${sentence}”`, result: `[${pipeline.ids.join(", ")}]` },
      { label: "2. E row, position 1", working: "row 2 (cat)", result: formatVector(pipeline.embeddings[1] ?? []) },
      { label: "3. X, position 1", working: "cat + P[1]", result: formatVector(pipeline.inputs[1] ?? []) },
      { label: "cos(the₀, the₃) before", working: "same row", result: formatCompact(theThe.embeddings) },
      { label: "cos(the₀, the₃) after", working: "after adding P", result: formatCompact(theThe.inputs) },
    ],
    interpretation: "The drop from 1 to about 0.91 is the positional information. Real models learn P during training; these values are hand-made for the lesson.",
    code: [
      { snippet: "embed-text", caption: "Every stage, kept for display" },
      { snippet: "compare-positions", caption: "Similarity of two positions, before and after" },
    ],
    sharedCode: [],
    related: [
      { label: "Learn §10: the Transformer input pipeline", href: `${LEARN}#transformer-input` },
      { label: "Experiment: Embedding lookup", href: `${EXPERIMENT}#lookup` },
    ],
    quiz: [
      {
        question: "What is the cosine similarity of the two “the” token rows, before positions are added?",
        options: ["Exactly 1", "0", "About 0.5", "It depends on the sentence"],
        answer: 0,
        explanation: "Both positions read row 1, so the two vectors are identical.",
      },
      {
        question: "Where do contextual representations come from?",
        options: ["The embedding table", "The position table", "The Transformer layers that process X", "The tokenizer"],
        answer: 2,
        explanation: "X is still per-token plus per-position; context enters through attention in later layers.",
      },
    ],
  },
];
