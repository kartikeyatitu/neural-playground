/** One error type for positional-information operations, with a machine-readable reason. */
export type PositionalProblem =
  | "empty-vector"
  | "empty-sequence"
  | "invalid-dimension"
  | "odd-dimension"
  | "invalid-position"
  | "non-finite"
  | "length-mismatch"
  | "invalid-base"
  | "too-long"
  | "unknown-token"
  | "invalid-learning-rate";

export class PositionalError extends RangeError {
  readonly problem: PositionalProblem;

  constructor(problem: PositionalProblem, detail: string) {
    super(detail);
    this.name = "PositionalError";
    this.problem = problem;
  }
}
