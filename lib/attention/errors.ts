// #region attention-error
/** One error type for the attention library, with a machine-readable reason that lessons and explorers can show. */
export type AttentionProblem =
  | "empty-matrix"
  | "empty-vector"
  | "ragged-matrix"
  | "shape-mismatch"
  | "non-finite"
  | "invalid-mask"
  | "invalid-scale"
  | "invalid-dimension"
  | "invalid-heads"
  | "too-long"
  | "too-large"
  | "fully-masked"
  | "invalid-position";

export class AttentionError extends RangeError {
  readonly problem: AttentionProblem;

  constructor(problem: AttentionProblem, detail: string) {
    super(detail);
    this.name = "AttentionError";
    this.problem = problem;
  }
}
// #endregion
