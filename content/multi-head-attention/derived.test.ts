import { describe, expect, it } from "vitest";
import { matrixMultiply } from "../../lib/attention/matrix";
import { problemOf, randomMatrix, seededRandom } from "../../lib/attention/test-support";
import { absoluteDifference, allMatricesEqual, headContributions, kvCacheValuesPerToken, kvHeadForQueryHead, productTerms, runningSums, signedAngle, weightEntropy } from "./derived";

describe("productTerms", () => {
  it("lists each multiplication of a matrix product", () => {
    const terms = productTerms(
      [
        [1, 2],
        [3, 4],
      ],
      [
        [5, 6],
        [7, 8],
      ],
    );
    expect(terms[0]?.[1]).toEqual([6, 16]); // 1·6 + 2·8
    expect(terms[1]?.[0]).toEqual([15, 28]); // 3·5 + 4·7
  });

  it("sums to the library's matrix product", () => {
    const random = seededRandom(1);
    const a = randomMatrix(random, 3, 5);
    const b = randomMatrix(random, 5, 4);
    const product = matrixMultiply(a, b);
    productTerms(a, b).forEach((row, i) =>
      row.forEach((terms, j) => expect(terms.reduce((s, t) => s + t, 0)).toBeCloseTo(product[i]?.[j] ?? Number.NaN, 12)),
    );
  });

  it("rejects incompatible shapes", () => {
    expect(problemOf(() => productTerms([[1, 2]], [[1, 2]]))).toBe("shape-mismatch");
  });
});

describe("weightEntropy", () => {
  it("is 0 for one-hot weights and log2(n) for uniform weights", () => {
    expect(weightEntropy([0, 1, 0])).toBe(0);
    expect(weightEntropy([0.25, 0.25, 0.25, 0.25])).toBeCloseTo(2, 15);
    expect(weightEntropy([0.5, 0.5, 0])).toBeCloseTo(1, 15);
  });

  it("rejects negative or non-finite weights", () => {
    expect(problemOf(() => weightEntropy([-0.1, 1.1]))).toBe("non-finite");
    expect(problemOf(() => weightEntropy([Number.NaN]))).toBe("non-finite");
  });
});

describe("absoluteDifference", () => {
  it("subtracts cell by cell", () => {
    expect(absoluteDifference([[0.2, 0.8]], [[0.5, 0.5]])[0]?.map((v) => Number(v.toFixed(10)))).toEqual([0.3, 0.3]);
    expect(problemOf(() => absoluteDifference([[1]], [[1, 2]]))).toBe("shape-mismatch");
  });
});

describe("key/value cache sizes", () => {
  it("counts one key and one value vector per key/value head", () => {
    expect(kvCacheValuesPerToken(8, 8, 64)).toBe(1024); // multi-head
    expect(kvCacheValuesPerToken(8, 2, 64)).toBe(256); // grouped-query, 2 groups
    expect(kvCacheValuesPerToken(8, 1, 64)).toBe(128); // multi-query
  });

  it("requires the key/value heads to divide the query heads", () => {
    for (const kv of [0, 3, 9, 1.5]) expect(problemOf(() => kvCacheValuesPerToken(8, kv, 64)), String(kv)).toBe("invalid-heads");
    expect(problemOf(() => kvCacheValuesPerToken(8, 2, 0))).toBe("invalid-dimension");
  });

  it("assigns consecutive query heads to the same key/value head", () => {
    expect([0, 1, 2, 3, 4, 5, 6, 7].map((q) => kvHeadForQueryHead(q, 8, 2))).toEqual([0, 0, 0, 0, 1, 1, 1, 1]);
    expect([0, 1, 2, 3].map((q) => kvHeadForQueryHead(q, 4, 4))).toEqual([0, 1, 2, 3]);
    expect([0, 7].map((q) => kvHeadForQueryHead(q, 8, 1))).toEqual([0, 0]);
    expect(problemOf(() => kvHeadForQueryHead(8, 8, 2))).toBe("invalid-heads");
  });
});

describe("runningSums", () => {
  it("accumulates terms and ends with the total", () => {
    expect(runningSums([1, 0, 2, -1])).toEqual([1, 1, 3, 2]);
    expect(runningSums([])).toEqual([]);
  });
});

describe("headContributions", () => {
  it("sums each head's block of terms, and the blocks add up to the whole", () => {
    const terms = [0.5, 0, 0, 0, -0.25, 0, 0, 0];
    expect(headContributions(terms, 4)).toEqual([0.5, -0.25]);
    expect(headContributions(terms, 4).reduce((s, v) => s + v, 0)).toBe(terms.reduce((s, v) => s + v, 0));
  });

  it("rejects terms that do not divide into heads", () => {
    expect(problemOf(() => headContributions([1, 2, 3], 2))).toBe("shape-mismatch");
    expect(problemOf(() => headContributions([1, 2], 0))).toBe("shape-mismatch");
  });
});

describe("allMatricesEqual", () => {
  it("compares values within a tolerance and requires equal shapes", () => {
    expect(allMatricesEqual([[[1, 2]], [[1, 2 + 1e-14]]])).toBe(true);
    expect(allMatricesEqual([[[1, 2]], [[1, 2.1]]])).toBe(false);
    expect(allMatricesEqual([[[1, 2]], [[1, 2], [3, 4]]])).toBe(false);
    expect(allMatricesEqual([])).toBe(true);
  });
});

describe("signedAngle", () => {
  it("measures the turn from a to b, counter-clockwise positive", () => {
    expect(signedAngle([1, 0], [0, 1])).toBeCloseTo(Math.PI / 2, 15);
    expect(signedAngle([0, 1], [1, 0])).toBeCloseTo(-Math.PI / 2, 15);
    expect(signedAngle([2, 0], [-3, 0])).toBeCloseTo(Math.PI, 15);
    expect(signedAngle([1, 1], [2, 2])).toBeCloseTo(0, 15);
  });

  it("is 0 when a vector has no direction", () => {
    expect(signedAngle([0, 0], [1, 0])).toBe(0);
  });
});
