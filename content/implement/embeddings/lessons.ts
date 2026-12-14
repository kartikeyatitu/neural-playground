/**
 * Written content for the Embeddings Implementation Lab. Code is not written here: lessons
 * name regions and functions of the real source (see code-snippets.generated.ts), and the
 * worked example below is computed by the lesson's own functions, not typed in.
 * Inline `code` in text renders as code.
 */
import { dimension, dotProduct, magnitude } from "../../../lib/embeddings-course/vectors";
import { formatCompact } from "../../../lib/embeddings/similarity";
import type { QuizQuestion } from "../types";

export const EMBEDDINGS_LESSON_IDS = [
  "how-this-lab-works",
  "vectors",
  "embedding-matrix",
  "embedding-lookup",
  "similarity",
  "training",
  "positions",
  "pipeline",
] as const;
export type EmbeddingsLessonId = (typeof EMBEDDINGS_LESSON_IDS)[number];

export interface CourseLessonInfo {
  id: EmbeddingsLessonId;
  title: string;
  summary: string;
}

export const COURSE_LESSONS: readonly CourseLessonInfo[] = [
  { id: "how-this-lab-works", title: "How this lab works", summary: "What you read, what runs, what is tested" },
  { id: "vectors", title: "Understanding and creating vectors", summary: "Dimension, dot product, magnitude" },
  { id: "embedding-matrix", title: "The embedding matrix", summary: "V × d, initialisation, size, row access" },
  { id: "embedding-lookup", title: "Embedding lookup", summary: "Text → IDs → rows; one-hot equivalence" },
  { id: "similarity", title: "Similarity and nearest neighbours", summary: "Cosine similarity, normalising, ranking" },
  { id: "training", title: "Training embeddings", summary: "Loss, gradient, update of one row" },
  { id: "positions", title: "Positional information", summary: "X = E + P, element by element" },
  { id: "pipeline", title: "The complete pipeline", summary: "Text to Transformer input, every stage" },
];

// ── Lesson 1: vectors ────────────────────────────────────────────────────────

export const EXAMPLE_A = [1, 3] as const;
export const EXAMPLE_B = [3, 1] as const;

const dot = dotProduct(EXAMPLE_A, EXAMPLE_B);
const lengthA = magnitude(EXAMPLE_A);
const lengthB = magnitude(EXAMPLE_B);

export const VECTORS_LESSON = {
  id: "vectors" as const,
  objectives: [
    "Describe a vector as an ordered collection of numbers.",
    "Find a vector's dimension: its number of components.",
    "Create vectors in TypeScript and reject invalid ones.",
    "Calculate a dot product and a magnitude.",
    "Interpret the sign of a dot product.",
  ],
  concept: [
    "A vector is an ordered list of numbers called components. Order matters: `[1, 3]` and `[3, 1]` are different vectors. The number of components is the vector's dimension, so both of these are 2-dimensional.",
    "Every row of an embedding table is a vector like these. Real models use hundreds or thousands of components per row (the Learn lesson's toy table uses 4). The individual components are learned numbers: no single one has a predefined human meaning.",
    "Two operations come up everywhere in embedding systems. The dot product multiplies matching components and adds the results; it is the core of attention scores and similarity search. The magnitude (length) is the square root of the sum of squared components. Both are only defined for valid input: the dot product needs two vectors of the same dimension, and nothing works on an empty vector or on NaN.",
  ],
  worked: [
    { label: "Dimension of A", working: `A = [${EXAMPLE_A.join(", ")}] has ${dimension(EXAMPLE_A)} components`, result: String(dimension(EXAMPLE_A)) },
    { label: "Dimension of B", working: `B = [${EXAMPLE_B.join(", ")}] has ${dimension(EXAMPLE_B)} components`, result: String(dimension(EXAMPLE_B)) },
    { label: "A · B", working: "1 × 3 + 3 × 1 = 3 + 3", result: formatCompact(dot) },
    { label: "‖A‖", working: "√(1² + 3²) = √(1 + 9) = √10", result: `≈ ${formatCompact(lengthA)}` },
    { label: "‖B‖", working: "√(3² + 1²) = √(9 + 1) = √10", result: `≈ ${formatCompact(lengthB)}` },
  ],
  interpretation:
    "The dot product is positive, so A and B point broadly the same way (the angle between them is under 90°). They have exactly the same length, √10, but different directions. The dot product depends on both direction and length; the Similarity lesson later separates the two.",
  code: [
    { snippet: "create-vector", caption: "Creating a vector and reading its dimension" },
    { snippet: "vector-error", caption: "The error thrown for invalid vectors" },
    { snippet: "dot-product", caption: "The dot product, with input checks" },
    { snippet: "magnitude", caption: "The magnitude, with input checks" },
  ],
  sharedCode: [
    { snippet: "validatePair", caption: "The input check both functions use" },
    { snippet: "dot", caption: "The shared dot-product arithmetic" },
    { snippet: "assertSameLength", caption: "Its own length check" },
    { snippet: "norm", caption: "The shared length arithmetic: √(v · v)" },
  ],
  quiz: [
    {
      question: "What is the dimension of `[0.1, -0.3, 0.2, 0.05]`?",
      options: ["4", "0.05", "1", "It depends on the values"],
      answer: 0,
      explanation: "The dimension counts components, whatever their values. This vector has four.",
    },
    {
      question: "What is `dotProduct([2, 0], [0, 5])`?",
      options: ["10", "0", "7", "It throws an error"],
      answer: 1,
      explanation: "2 × 0 + 0 × 5 = 0. The vectors are perpendicular, so their dot product is 0.",
    },
    {
      question: "Why must `dotProduct([1, 2], [1])` throw instead of returning a number?",
      options: [
        "Because JavaScript cannot multiply arrays",
        "The second component of the first vector has no partner, so “multiply matching components” is undefined",
        "It should not throw: the answer is 1",
        "Because one of the vectors contains a 2",
      ],
      answer: 1,
      explanation: "A dot product pairs components position by position. With different dimensions some components have no partner, so any number returned would be wrong.",
    },
    {
      question: "In a trained embedding, does component 2 mean something specific, such as “is an animal”?",
      options: [
        "Yes, each component stores one named feature",
        "No: components are learned numbers with no predefined human meaning; information is spread across many of them",
        "Only in models with more than 1,000 dimensions",
        "Yes, but only for nouns",
      ],
      answer: 1,
      explanation: "Training only rewards useful directions in the space as a whole. Interpretable directions, where they exist, usually involve many components at once.",
    },
  ] satisfies readonly QuizQuestion[],
} as const;
