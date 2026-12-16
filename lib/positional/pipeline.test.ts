import { describe, expect, it } from "vitest";
import { ORDER_VOCABULARY, ORDER_VOCABULARY_EMBEDDINGS, PIPELINE_WK, PIPELINE_WQ } from "../../content/positional-encoding/example-data";
import { dot } from "../embeddings/vector-math";
import { createLearnedPositionTable } from "./learned";
import { POSITION_METHODS, isPositionMethod, projectRows, runPositionalPipeline, scoreMatrix, tokenIds, type PipelineModel } from "./pipeline";
import { applyRoPE, scoresMatch } from "./rope";
import { createSinusoidalEncoding } from "./sinusoidal";

const problem = (fn: () => unknown) => {
  try {
    fn();
  } catch (error) {
    return (error as { problem?: string }).problem;
  }
  return "no error";
};

const MODEL: PipelineModel = {
  vocabulary: ORDER_VOCABULARY,
  embeddings: ORDER_VOCABULARY.map((token) => ORDER_VOCABULARY_EMBEDDINGS[token]),
  wq: PIPELINE_WQ,
  wk: PIPELINE_WK,
  learnedTable: createLearnedPositionTable(4, 4),
};
const SENTENCE = ["the", "dog", "bites", "the", "man"];

describe("tokenIds", () => {
  it("maps each token to its vocabulary index", () => {
    expect(tokenIds(["dog", "the", "dog"], ORDER_VOCABULARY)).toEqual([1, 0, 1]);
  });

  it("refuses unknown tokens and empty sequences", () => {
    expect(problem(() => tokenIds(["cat"], ORDER_VOCABULARY))).toBe("unknown-token");
    expect(problem(() => tokenIds([], ORDER_VOCABULARY))).toBe("empty-sequence");
  });
});

describe("projectRows", () => {
  it("multiplies each row by W: [n, d_model] · [d_model, d_k] = [n, d_k]", () => {
    expect(projectRows([[1, 2]], [[1, 0, 2], [0, 1, -1]])).toEqual([[1, 2, 0]]);
    const Q = projectRows([[1, 0, 0, 0], [0, 1, 0, 0]], PIPELINE_WQ);
    expect(Q).toEqual([PIPELINE_WQ[0], PIPELINE_WQ[1]]);
  });

  it("refuses shapes that do not fit", () => {
    expect(problem(() => projectRows([[1, 2, 3]], [[1], [2]]))).toBe("length-mismatch");
    expect(problem(() => projectRows([[1, 2]], [[1, 2], [3]]))).toBe("length-mismatch");
    expect(problem(() => projectRows([], [[1]]))).toBe("empty-sequence");
    expect(problem(() => projectRows([[1]], [[]]))).toBe("invalid-dimension");
    expect(problem(() => projectRows([[Number.NaN]], [[1]]))).toBe("non-finite");
  });
});

describe("scoreMatrix", () => {
  it("divides every dot product by √d_k", () => {
    expect(scoreMatrix([[1, 0], [0, 2]], [[3, 4]])).toEqual([[3 / Math.SQRT2], [8 / Math.SQRT2]]);
  });
});

describe("runPositionalPipeline", () => {
  it("has the documented shapes for every method", () => {
    for (const method of POSITION_METHODS) {
      const result = runPositionalPipeline(SENTENCE.slice(0, 4), MODEL, method);
      expect(result.ids).toEqual([0, 1, 2, 0]);
      expect(result.inputs).toHaveLength(4);
      expect(result.inputs.every((row) => row.length === 4)).toBe(true);
      expect(result.queries.every((row) => row.length === 2)).toBe(true);
      expect(result.scores).toHaveLength(4);
      expect(result.scores.every((row) => row.length === 4)).toBe(true);
      expect([result.dModel, result.dK]).toEqual([4, 2]);
    }
  });

  it("adds positions to X for learned and sinusoidal, and leaves X = E otherwise", () => {
    const tokens = SENTENCE.slice(0, 4);
    expect(runPositionalPipeline(tokens, MODEL, "none").inputs).toEqual(runPositionalPipeline(tokens, MODEL, "none").embeddings);
    const rope = runPositionalPipeline(tokens, MODEL, "rope");
    expect(rope.positions).toBeNull();
    expect(rope.inputs).toEqual(rope.embeddings);
    const sinusoidal = runPositionalPipeline(tokens, MODEL, "sinusoidal");
    expect(sinusoidal.positions?.[2]).toEqual(createSinusoidalEncoding(2, 4));
    expect(sinusoidal.inputs[2]?.[0]).toBeCloseTo((ORDER_VOCABULARY_EMBEDDINGS.bites[0] ?? 0) + Math.sin(2), 12);
    expect(runPositionalPipeline(tokens, MODEL, "learned").positions).toEqual(MODEL.learnedTable);
  });

  it("without position information, the two “the” tokens get identical rows and columns of scores", () => {
    const { scores } = runPositionalPipeline(SENTENCE, MODEL, "none");
    expect(scores[0]).toEqual(scores[3]);
    expect(scores.map((row) => row[0])).toEqual(scores.map((row) => row[3]));
  });

  it("with each method, the two “the” tokens are told apart", () => {
    for (const method of ["sinusoidal", "rope"] as const) {
      const { scores } = runPositionalPipeline(SENTENCE, MODEL, method);
      expect(scores[0], method).not.toEqual(scores[3]);
    }
  });

  it("RoPE rotates the projected q and k, then scores them with √d_k", () => {
    const result = runPositionalPipeline(SENTENCE, MODEL, "rope");
    const q1 = applyRoPE(result.queries[1] ?? [], 1);
    const k4 = applyRoPE(result.keys[4] ?? [], 4);
    expect(result.rotatedQueries?.[1]).toEqual(q1);
    expect(result.scores[1]?.[4]).toBeCloseTo(dot(q1, k4) / Math.SQRT2, 12);
  });

  it("RoPE: the same pair of tokens at the same offset gets the same score anywhere in the sequence", () => {
    const early = runPositionalPipeline(["dog", "bites", "man"], MODEL, "rope").scores[0]?.[1] ?? Number.NaN;
    const late = runPositionalPipeline(["man", "big", "dog", "bites"], MODEL, "rope").scores[2]?.[3] ?? Number.NaN;
    expect(scoresMatch(early, late)).toBe(true);
  });

  it("refuses a sequence longer than the learned table", () => {
    expect(problem(() => runPositionalPipeline(SENTENCE, MODEL, "learned"))).toBe("too-long");
  });

  it("recognises method names", () => {
    expect(isPositionMethod("rope")).toBe(true);
    expect(isPositionMethod("alibi")).toBe(false);
  });
});
