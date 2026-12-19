import { describe, expect, it } from "vitest";
import { EXAMPLE_WEIGHTS, EXAMPLE_X } from "../../content/self-attention/example-data";
import { createQueryKeyValue, linearProjection } from "./projection";
import { problemOf } from "./test-support";

describe("linearProjection", () => {
  it("projects every row: [2, 2] · [2, 3] → [2, 3]", () => {
    // [1,2]·W = 1·[1,0,2] + 2·[0,1,−1] = [1,2,0];  [3,0]·W = 3·[1,0,2] = [3,0,6].
    const w = [
      [1, 0, 2],
      [0, 1, -1],
    ];
    expect(
      linearProjection(
        [
          [1, 2],
          [3, 0],
        ],
        w,
      ),
    ).toEqual([
      [1, 2, 0],
      [3, 0, 6],
    ]);
  });

  it("adds the bias to every row (broadcast over the sequence)", () => {
    expect(linearProjection([[1], [2]], [[1, 1]], [10, -10])).toEqual([
      [11, -9],
      [12, -8],
    ]);
  });

  it("rejects a bias of the wrong length, an empty bias and a non-finite bias", () => {
    expect(problemOf(() => linearProjection([[1]], [[1, 1]], [1]))).toBe("shape-mismatch");
    expect(problemOf(() => linearProjection([[1]], [[1, 1]], []))).toBe("empty-vector");
    expect(problemOf(() => linearProjection([[1]], [[1, 1]], [1, Number.NaN]))).toBe("non-finite");
  });

  it("rejects weights whose rows do not match the input width", () => {
    expect(problemOf(() => linearProjection([[1, 2, 3]], [[1], [1]]))).toBe("shape-mismatch");
  });
});

describe("createQueryKeyValue", () => {
  it("reproduces the hand-calculated worked example", () => {
    // Row 1 of X is [0,2,0], so each of its projections is 2 × row 1 of the weight matrix.
    const { query, key, value } = createQueryKeyValue(EXAMPLE_X, EXAMPLE_WEIGHTS);
    expect(query).toEqual([
      [1, 1, 1, 1],
      [-2, 0, 2, 0],
      [0, 0, 2, 1],
    ]);
    expect(key).toEqual([
      [-1, -1, 1, 1],
      [2, 0, 2, 0],
      [1, -1, 2, 1],
    ]);
    expect(value).toEqual([
      [0, 3],
      [4, 2],
      [2, 3],
    ]);
  });

  it("allows d_v to differ from d_k: Q, K [3, 4] and V [3, 2]", () => {
    const { query, key, value } = createQueryKeyValue(EXAMPLE_X, EXAMPLE_WEIGHTS);
    expect([query[0]?.length, key[0]?.length, value[0]?.length]).toEqual([4, 4, 2]);
  });

  it("applies each optional bias to its own projection only", () => {
    const x = [[1, 0]];
    const identity = [
      [1, 0],
      [0, 1],
    ];
    const result = createQueryKeyValue(x, { wq: identity, wk: identity, wv: identity, bk: [5, 5] });
    expect(result.query).toEqual([[1, 0]]);
    expect(result.key).toEqual([[6, 5]]);
    expect(result.value).toEqual([[1, 0]]);
  });

  it("requires Wq and Wk to give the same width d_k", () => {
    expect(problemOf(() => createQueryKeyValue([[1]], { wq: [[1, 2]], wk: [[1, 2, 3]], wv: [[1]] }))).toBe("shape-mismatch");
  });

  it("rejects sequences longer than the library limit", () => {
    const x = Array.from({ length: 513 }, () => [1]);
    expect(problemOf(() => createQueryKeyValue(x, { wq: [[1]], wk: [[1]], wv: [[1]] }))).toBe("too-long");
  });

  it("rejects non-finite input values", () => {
    expect(problemOf(() => createQueryKeyValue([[Infinity]], { wq: [[1]], wk: [[1]], wv: [[1]] }))).toBe("non-finite");
  });
});
