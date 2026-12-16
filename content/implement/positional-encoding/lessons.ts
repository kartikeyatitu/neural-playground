/**
 * The Positional Encoding Implementation Lab: lesson list and the introduction's text.
 * Lesson bodies are in ./course-lessons.ts; code is never written here (see
 * code-snippets.generated.ts). Inline `code` in text renders as code.
 */
import { MAX_DIMENSION, MAX_SEQUENCE_LENGTH } from "../../../lib/positional/validate";

export const POSITIONAL_LESSON_IDS = [
  "how-this-lab-works",
  "position-vectors",
  "sinusoidal",
  "encoding-matrix",
  "adding-positions",
  "learned-positions",
  "rotation",
  "rope",
  "rope-query-key",
  "relative-position",
  "pipeline",
] as const;
export type PositionalLessonId = (typeof POSITIONAL_LESSON_IDS)[number];

export interface CourseLessonInfo {
  id: PositionalLessonId;
  title: string;
  summary: string;
}

/** Every lesson of the course in order, including those still being written. */
export const COURSE_LESSONS: readonly CourseLessonInfo[] = [
  { id: "how-this-lab-works", title: "How this lab works", summary: "What you build, what runs, what is simplified" },
  { id: "position-vectors", title: "Representing positions with vectors", summary: "Indices from 0, d_model, width checks" },
  { id: "sinusoidal", title: "Sinusoidal positional encoding", summary: "Frequency, angle, sine and cosine" },
  { id: "encoding-matrix", title: "The positional encoding matrix", summary: "L × d_model, rows are positions" },
  { id: "adding-positions", title: "Adding position to token embeddings", summary: "X = E + PE, token by token" },
  { id: "learned-positions", title: "Learned positional embeddings", summary: "A trainable table and its length limit" },
  { id: "rotation", title: "Understanding 2D rotation", summary: "The rotation matrix behind RoPE" },
  { id: "rope", title: "Rotary position embeddings (RoPE)", summary: "Pairs, frequencies, layouts" },
  { id: "rope-query-key", title: "Applying RoPE to query and key", summary: "Rotated q and k, attention score" },
  { id: "relative-position", title: "Relative position through attention scores", summary: "Common shifts, tolerance" },
  { id: "pipeline", title: "The complete pipeline", summary: "Token to attention score, three methods" },
];

/** The introduction's text. */
export const INTRODUCTION = {
  problem: [
    "A Transformer reads a whole sequence at once. Self-attention compares every token with every other token, but the comparison only looks at the vectors themselves: without extra information, reordering the input tokens just reorders the outputs, so “dog bites man” and “man bites dog” contain the same information as far as attention can tell.",
    "A token embedding says which token is which. Positional information says where each token sits. The two are separate inputs: the same word at two positions has the same embedding, and only the positional information can tell the copies apart.",
  ],
  build: [
    "Position indices and position vectors that fit the model's width (d_model).",
    "The sinusoidal encoding of the original Transformer: one vector, then the whole matrix.",
    "X = E + PE: adding positions to token embeddings.",
    "A learned position table, and why it has a maximum length.",
    "2D rotation, then Rotary Position Embedding (RoPE) for queries and keys.",
    "Attention scores that depend on relative position, and the complete pipeline.",
  ],
  steps: [
    { title: "Read", text: "A short explanation, the formula, and a worked example whose numbers are calculated by the lesson’s own code." },
    { title: "Inspect the code", text: "The TypeScript source of the functions, copied from the real files at build time, with the important lines explained." },
    { title: "Run", text: "Type your own inputs (positions, d_model, vectors, sentences) and see every intermediate value the functions calculate." },
    { title: "Test and practise", text: "Run the reference tests, find the one correct implementation among three, and finish with a knowledge check." },
  ],
  simplified: [
    "Vectors are small (d_model of 2 to 16 in most examples) so every number can be printed. The functions accept up to " +
      `${MAX_DIMENSION.toLocaleString("en-US")} dimensions and ${MAX_SEQUENCE_LENGTH.toLocaleString("en-US")} positions.`,
    "Token embeddings, queries and keys are hand-made example values, not parameters of a trained model, and the learned table is a seeded random start: nothing here is trained by gradient descent.",
    "Real implementations work on batches of tensors on a GPU, often precompute or cache tables, and differ in details such as the RoPE base, which dimensions are paired, and whether every dimension is rotated. These lessons use plain arrays and name the convention each function follows.",
  ],
} as const;
