import { describe, expect, it } from "vitest";
import { MAX_ATTENTION_DIMENSION, MAX_ATTENTION_ENTRIES } from "./limits";
import { matrixMultiply, transposeMatrix } from "./matrix";
import { problemOf, randomMatrix, seededRandom } from "./test-support";
import { assertEntries, assertMatrixShape } from "./validate";

describe("transposeMatrix", () => {
  it("turns rows into columns: [2, 3] → [3, 2]", () => {
    expect(
      transposeMatrix([
        [1, 2, 3],
        [4, 5, 6],
      ]),
    ).toEqual([
      [1, 4],
      [2, 5],
      [3, 6],
    ]);
  });

  it("turns a row vector into a column vector, and a single number into itself", () => {
    expect(transposeMatrix([[1, 2, 3]])).toEqual([[1], [2], [3]]);
    expect(transposeMatrix([[7]])).toEqual([[7]]);
  });

  it("is its own inverse: (Aᵀ)ᵀ = A", () => {
    const random = seededRandom(1);
    for (let t = 0; t < 20; t++) {
      const a = randomMatrix(random, 1 + (t % 5), 1 + ((t * 3) % 7));
      expect(transposeMatrix(transposeMatrix(a))).toEqual(a);
    }
  });

  it("does not change its input", () => {
    const a = [
      [1, 2],
      [3, 4],
    ];
    transposeMatrix(a);
    expect(a).toEqual([
      [1, 2],
      [3, 4],
    ]);
  });

  it("rejects empty, ragged and non-finite matrices", () => {
    expect(problemOf(() => transposeMatrix([]))).toBe("empty-matrix");
    expect(problemOf(() => transposeMatrix([[]]))).toBe("empty-matrix");
    expect(problemOf(() => transposeMatrix([[1, 2], [3]]))).toBe("ragged-matrix");
    expect(problemOf(() => transposeMatrix([[1, Number.NaN]]))).toBe("non-finite");
    expect(problemOf(() => transposeMatrix([[1, Infinity]]))).toBe("non-finite");
    expect(problemOf(() => transposeMatrix([[1, -Infinity]]))).toBe("non-finite");
  });
});

describe("matrixMultiply", () => {
  it("multiplies a hand-checked example: [2, 3] · [3, 2]", () => {
    // Row 0: [1,2,3]·[7,9,11] = 7+18+33 = 58; [1,2,3]·[8,10,12] = 8+20+36 = 64.
    // Row 1: [4,5,6]·[7,9,11] = 28+45+66 = 139; [4,5,6]·[8,10,12] = 32+50+72 = 154.
    expect(
      matrixMultiply(
        [
          [1, 2, 3],
          [4, 5, 6],
        ],
        [
          [7, 8],
          [9, 10],
          [11, 12],
        ],
      ),
    ).toEqual([
      [58, 64],
      [139, 154],
    ]);
  });

  it("gives the result shape [rows of A, columns of B]", () => {
    const random = seededRandom(2);
    const product = matrixMultiply(randomMatrix(random, 3, 5), randomMatrix(random, 5, 2));
    expect(product).toHaveLength(3);
    expect(product.every((row) => row.length === 2)).toBe(true);
  });

  it("leaves a matrix unchanged when multiplied by the identity", () => {
    const a = [
      [1, -2],
      [3.5, 0],
      [0.25, 4],
    ];
    expect(
      matrixMultiply(a, [
        [1, 0],
        [0, 1],
      ]),
    ).toEqual(a);
  });

  it("satisfies (AB)ᵀ = BᵀAᵀ exactly", () => {
    const random = seededRandom(3);
    for (let t = 0; t < 20; t++) {
      const a = randomMatrix(random, 4, 3);
      const b = randomMatrix(random, 3, 5);
      expect(transposeMatrix(matrixMultiply(a, b))).toEqual(matrixMultiply(transposeMatrix(b), transposeMatrix(a)));
    }
  });

  it("is not commutative: AB and BA differ in general", () => {
    const a = [
      [1, 2],
      [3, 4],
    ];
    const b = [
      [0, 1],
      [1, 0],
    ];
    expect(matrixMultiply(a, b)).not.toEqual(matrixMultiply(b, a));
  });

  it("rejects inner sizes that do not match, naming both shapes", () => {
    expect(problemOf(() => matrixMultiply([[1, 2, 3]], [[1], [2]]))).toBe("shape-mismatch");
    expect(() => matrixMultiply([[1, 2, 3]], [[1], [2]])).toThrow("[1, 3] · [2, 1]");
  });

  it("rejects a product that overflows to infinity", () => {
    expect(problemOf(() => matrixMultiply([[1e200]], [[1e200]]))).toBe("non-finite");
  });
});

describe("size limits", () => {
  it("rejects a matrix wider or taller than the library limit before reading its values", () => {
    const wide = [Array.from({ length: MAX_ATTENTION_DIMENSION + 1 }, () => 0)];
    expect(problemOf(() => assertMatrixShape(wide, "W"))).toBe("invalid-dimension");
    const tall = Array.from({ length: MAX_ATTENTION_DIMENSION + 1 }, () => [0]);
    expect(problemOf(() => transposeMatrix(tall))).toBe("invalid-dimension");
  });

  it("accepts a matrix exactly at the limit", () => {
    const row = [Array.from({ length: MAX_ATTENTION_DIMENSION }, () => 1)];
    expect(transposeMatrix(row)).toHaveLength(MAX_ATTENTION_DIMENSION);
  });

  it("caps the number of entries in one result", () => {
    expect(() => assertEntries(1024, 1024)).not.toThrow();
    expect(problemOf(() => assertEntries(MAX_ATTENTION_ENTRIES + 1, 1))).toBe("too-large");
  });
});
