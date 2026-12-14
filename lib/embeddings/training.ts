/**
 * A deliberately simplified training step for one embedding vector.
 *
 * The "model" is a single dot product per candidate next token: logit_k = e · w_k,
 * followed by softmax and cross-entropy loss. Only the embedding e is updated; the
 * output vectors w_k stay fixed. Real language models backpropagate through many
 * layers, but the update rule for the embedding row has the same form:
 *
 *   e ← e − η · ∂L/∂e,   with ∂L/∂e = Σ_k (p_k − y_k) · w_k
 */
import { add, dot, scale, softmax, subtract, type Vector } from "./vector-math";

export interface TrainingProblem {
  /** The embedding row being trained (length d). */
  embedding: Vector;
  /** One output vector per candidate next token, each of length d. */
  outputs: readonly Vector[];
  /** Index into `outputs` of the correct next token. */
  target: number;
}

export interface Evaluation {
  /** logit_k = e · w_k */
  logits: number[];
  /** softmax(logits) */
  probabilities: number[];
  /** Cross-entropy: −log p_target */
  loss: number;
}

export interface TrainingStepResult {
  before: Evaluation;
  /** ∂L/∂e */
  gradient: number[];
  learningRate: number;
  /** e − η · ∂L/∂e */
  updated: number[];
  after: Evaluation;
}

function validate(problem: TrainingProblem): void {
  const { embedding, outputs, target } = problem;
  if (outputs.length < 2) throw new RangeError("A training problem needs at least two candidate tokens");
  if (!Number.isInteger(target) || target < 0 || target >= outputs.length) {
    throw new RangeError(`Target ${target} is not one of the ${outputs.length} candidates`);
  }
  for (const output of outputs) {
    if (output.length !== embedding.length) {
      throw new RangeError(`Output vectors must have the embedding's length (${embedding.length})`);
    }
  }
  if (![...embedding, ...outputs.flat()].every(Number.isFinite)) {
    throw new RangeError("Training values must be finite numbers");
  }
}

/** Forward pass and loss for an embedding vector. */
export function evaluate(embedding: Vector, outputs: readonly Vector[], target: number): Evaluation {
  validate({ embedding, outputs, target });
  const logits = outputs.map((output) => dot(embedding, output));
  const probabilities = softmax(logits);
  return { logits, probabilities, loss: -Math.log(probabilities[target] ?? 0) };
}

/** ∂L/∂e = Σ_k (p_k − y_k) · w_k, where y is 1 for the target and 0 otherwise. */
export function embeddingGradient(probabilities: Vector, outputs: readonly Vector[], target: number): number[] {
  const first = outputs[0];
  if (!first) throw new RangeError("No output vectors");
  return outputs.reduce<number[]>(
    (sum, output, k) => add(sum, scale(output, (probabilities[k] ?? 0) - (k === target ? 1 : 0))),
    first.map(() => 0),
  );
}

/** One gradient-descent step on the embedding. Throws for a learning rate that is not positive and finite. */
export function trainingStep(problem: TrainingProblem, learningRate: number): TrainingStepResult {
  if (!Number.isFinite(learningRate) || learningRate <= 0) {
    throw new RangeError("The learning rate must be a positive number");
  }
  const { embedding, outputs, target } = problem;
  const before = evaluate(embedding, outputs, target);
  const gradient = embeddingGradient(before.probabilities, outputs, target);
  const updated = subtract(embedding, scale(gradient, learningRate));
  return { before, gradient, learningRate, updated, after: evaluate(updated, outputs, target) };
}
