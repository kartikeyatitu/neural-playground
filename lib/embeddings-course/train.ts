/**
 * Embeddings Implement, lesson 5: training. One step is lib/embeddings/training.ts
 * (forward pass, softmax cross-entropy loss, gradient, update); this module repeats it and
 * shows that only the looked-up row of the table changes.
 */
import { trainingStep, type TrainingProblem, type TrainingStepResult } from "../embeddings/training";
import { scale, subtract, type Vector } from "../embeddings/vector-math";
import { EmbeddingError } from "./errors";
import type { EmbeddingMatrix } from "./matrix";

// #region train-steps
/** Repeats the training step: each step starts from the previous step's updated embedding. */
export function trainSteps(problem: TrainingProblem, learningRate: number, steps: number): TrainingStepResult[] {
  if (!Number.isInteger(steps) || steps < 1 || steps > 50) throw new EmbeddingError("invalid-input", "Steps must be a whole number from 1 to 50.");
  const history: TrainingStepResult[] = [];
  let embedding = problem.embedding;
  for (let i = 0; i < steps; i++) {
    const result = trainingStep({ ...problem, embedding }, learningRate);
    history.push(result);
    embedding = result.updated;
  }
  return history;
}
// #endregion

// #region update-row
/** Gradient descent on one row: E[id] ← E[id] − η · gradient. Every other row is unchanged. */
export function updateRow(matrix: EmbeddingMatrix, id: number, gradient: Vector, learningRate: number): EmbeddingMatrix {
  const row = matrix.values[id];
  if (!Number.isInteger(id) || !row) throw new EmbeddingError("id-out-of-range", `Token ID ${id} is not in the table.`);
  const values = matrix.values.map((r, i) => (i === id ? subtract(r, scale(gradient, learningRate)) : r));
  return { vocabulary: matrix.vocabulary, values };
}
// #endregion
