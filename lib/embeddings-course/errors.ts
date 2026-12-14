/** One error type for the course's embedding operations, with a machine-readable reason. */
export type EmbeddingProblem =
  | "empty-vocabulary"
  | "duplicate-token"
  | "invalid-dimension"
  | "id-out-of-range"
  | "unknown-token"
  | "zero-vector"
  | "too-long"
  | "invalid-input";

export class EmbeddingError extends RangeError {
  readonly problem: EmbeddingProblem;

  constructor(problem: EmbeddingProblem, detail: string) {
    super(detail);
    this.name = "EmbeddingError";
    this.problem = problem;
  }
}
