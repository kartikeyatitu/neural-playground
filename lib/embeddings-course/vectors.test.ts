import { describe, expect, it } from "vitest";
import { VectorError, createVector, dimension, dotProduct, magnitude } from "./vectors";

/** Catches the error a call throws, so its type and reason can be checked. */
function thrown(call: () => unknown): unknown {
  try {
    call();
  } catch (error) {
    return error;
  }
  throw new Error("expected the call to throw");
}

describe("createVector and dimension", () => {
  it("keeps the components in order, and the dimension is their count", () => {
    const a = createVector([1, 3]);
    expect(a).toEqual([1, 3]);
    expect(dimension(a)).toBe(2);
    expect(dimension(createVector([0.1, -0.3, 0.2, 0.05]))).toBe(4);
    expect(dimension(createVector([7]))).toBe(1);
  });

  it("returns a frozen copy, so the input and the vector stay independent", () => {
    const input = [1, 3];
    const v = createVector(input);
    input[0] = 99;
    expect(v).toEqual([1, 3]);
    expect(Object.isFrozen(v)).toBe(true);
  });

  it("rejects an empty vector", () => {
    const error = thrown(() => createVector([]));
    expect(error).toBeInstanceOf(VectorError);
    expect(error).toBeInstanceOf(RangeError);
    expect((error as VectorError).problem).toBe("empty");
    expect((error as VectorError).message).toBe("A vector needs at least one component.");
  });

  it("rejects NaN and infinities", () => {
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect((thrown(() => createVector([1, bad])) as VectorError).problem).toBe("non-finite");
    }
  });
});

describe("dotProduct", () => {
  it("multiplies matching components and adds them (worked by hand)", () => {
    expect(dotProduct([1, 3], [3, 1])).toBe(6); // 1·3 + 3·1
    expect(dotProduct([1, 0], [0, 1])).toBe(0); // perpendicular
    expect(dotProduct([2, -1, 4], [0.5, 3, -1])).toBe(-6); // 1 − 3 − 4
    expect(dotProduct([5], [-2])).toBe(-10);
  });

  it("is the same in either order", () => {
    expect(dotProduct([2, -1, 4], [0.5, 3, -1])).toBe(dotProduct([0.5, 3, -1], [2, -1, 4]));
  });

  it("rejects vectors of different dimensions, in either order", () => {
    expect((thrown(() => dotProduct([1, 2], [1])) as VectorError).problem).toBe("dimension-mismatch");
    expect((thrown(() => dotProduct([3], [3, 4])) as VectorError).problem).toBe("dimension-mismatch");
  });

  it("rejects empty and non-finite input", () => {
    expect((thrown(() => dotProduct([], [])) as VectorError).problem).toBe("empty");
    expect((thrown(() => dotProduct([1, Number.NaN], [1, 1])) as VectorError).problem).toBe("non-finite");
  });
});

describe("magnitude", () => {
  it("is the square root of the sum of squares (worked by hand)", () => {
    expect(magnitude([1, 3])).toBe(Math.sqrt(10)); // √(1 + 9)
    expect(magnitude([3, 1])).toBe(Math.sqrt(10));
    expect(magnitude([3, 4])).toBe(5); // √(9 + 16)
    expect(magnitude([-3, -4])).toBe(5); // signs do not change length
    expect(magnitude([1, 2, 2])).toBe(3); // √(1 + 4 + 4)
  });

  it("is 0 only for the zero vector", () => {
    expect(magnitude([0, 0])).toBe(0);
  });

  it("rejects empty and non-finite input", () => {
    expect((thrown(() => magnitude([])) as VectorError).problem).toBe("empty");
    expect((thrown(() => magnitude([Number.NEGATIVE_INFINITY])) as VectorError).problem).toBe("non-finite");
  });
});
