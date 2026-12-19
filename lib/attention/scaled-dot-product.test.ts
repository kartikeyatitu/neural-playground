import { describe, expect, it } from "vitest";
import { EXAMPLE_WEIGHTS, EXAMPLE_X } from "../../content/self-attention/example-data";
import { combineMasks, createCausalMask, createPaddingMask } from "./masks";
import { createQueryKeyValue } from "./projection";
import { resolveAttentionMask, scaledDotProductAttention } from "./scaled-dot-product";
import { allFinite, problemOf, randomMatrix, seededRandom } from "./test-support";

const { query: Q, key: K, value: V } = createQueryKeyValue(EXAMPLE_X, EXAMPLE_WEIGHTS);
const sum = (values: readonly number[]) => values.reduce((s, v) => s + v, 0);

/** Compares to hand-calculated values rounded to 4 decimals. */
function expectRounded(actual: readonly (readonly number[])[], expected: readonly (readonly number[])[]) {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((row, i) => row.forEach((value, j) => expect(actual[i]?.[j]).toBeCloseTo(value, 4)));
}

describe("scaledDotProductAttention: the worked example", () => {
  const result = scaledDotProductAttention(Q, K, V);

  it("scales the scores by 1/√4 = 0.5", () => {
    expect(result.scale).toBe(0.5);
    expect(result.scores).toEqual([
      [0, 4, 3],
      [4, 0, 2],
      [3, 4, 5],
    ]);
    expect(result.scaledScores).toEqual([
      [0, 2, 1.5],
      [2, 0, 1],
      [1.5, 2, 2.5],
    ]);
  });

  it("matches the hand-calculated attention weights", () => {
    // Row 0: e⁰, e², e^1.5 = 1, 7.3891, 4.4817 over 12.8708.
    expectRounded(result.weights, [
      [0.0777, 0.5741, 0.3482],
      [0.6652, 0.09, 0.2447],
      [0.1863, 0.3072, 0.5065],
    ]);
  });

  it("matches the hand-calculated outputs O = A·V", () => {
    // Row 0: 0.0777·[0,3] + 0.5741·[4,2] + 0.3482·[2,3] ≈ [2.9928, 2.4259].
    expectRounded(result.output, [
      [2.9928, 2.4259],
      [0.8496, 2.91],
      [2.2417, 2.6928],
    ]);
  });

  it("gives each query its largest weight on a different key", () => {
    const strongest = result.weights.map((row) => row.indexOf(Math.max(...row)));
    expect(strongest).toEqual([1, 0, 2]);
  });

  it("reports shapes, an all-allowed mask and a zero bias", () => {
    expect(result.shape).toEqual({ nQueries: 3, nKeys: 3, dK: 4, dV: 2 });
    expect(result.allowed.flat().every(Boolean)).toBe(true);
    expect(result.bias.flat().every((b) => b === 0)).toBe(true);
    expect(result.maskedScores).toEqual(result.scaledScores);
    expect(result.fullyMaskedRows).toEqual([false, false, false]);
  });
});

describe("scaledDotProductAttention: the worked example with a causal mask", () => {
  const result = scaledDotProductAttention(Q, K, V, { causal: true });

  it("blocks future keys before softmax", () => {
    expect(result.maskedScores).toEqual([
      [0, -Infinity, -Infinity],
      [2, 0, -Infinity],
      [1.5, 2, 2.5],
    ]);
  });

  it("matches the hand-calculated weights: the first token sees only itself", () => {
    // Row 1: e² / (e² + e⁰) = 1 / (1 + e⁻²) ≈ 0.8808.
    expect(result.weights[0]).toEqual([1, 0, 0]);
    expect(result.weights[1]?.[0]).toBeCloseTo(1 / (1 + Math.exp(-2)), 12);
    expectRounded(result.weights, [
      [1, 0, 0],
      [0.8808, 0.1192, 0],
      [0.1863, 0.3072, 0.5065],
    ]);
  });

  it("matches the hand-calculated outputs", () => {
    expectRounded(result.output, [
      [0, 3],
      [0.4768, 2.8808],
      [2.2417, 2.6928],
    ]);
  });

  it("leaves the last row unchanged, because it already sees every key", () => {
    expect(result.weights[2]).toEqual(scaledDotProductAttention(Q, K, V).weights[2]);
  });

  it("gives the same result as passing the causal mask explicitly", () => {
    expect(scaledDotProductAttention(Q, K, V, { mask: createCausalMask(3) })).toEqual(result);
  });
});

describe("masks", () => {
  it("gives padding keys zero weight", () => {
    const result = scaledDotProductAttention(Q, K, V, { keyPadding: [true, true, false] });
    result.weights.forEach((row) => {
      expect(row[2]).toBe(0);
      expect(sum(row)).toBeCloseTo(1, 12);
    });
  });

  it("combines an explicit mask, the causal mask and padding with AND", () => {
    const explicit = [
      [true, true, true],
      [true, true, true],
      [false, true, true],
    ];
    const result = scaledDotProductAttention(Q, K, V, { mask: explicit, causal: true, keyPadding: [true, true, false] });
    expect(result.allowed).toEqual([
      [true, false, false],
      [true, true, false],
      [false, true, false],
    ]);
    expect(result.weights[2]).toEqual([0, 1, 0]);
  });

  it("resolves no options to an all-allowed mask", () => {
    expect(resolveAttentionMask({}, 2, 3)).toEqual([
      [true, true, true],
      [true, true, true],
    ]);
  });

  it("rejects a causal mask when queries and keys differ in number", () => {
    expect(problemOf(() => scaledDotProductAttention([[1, 0]], K.map((r) => r.slice(0, 2)), V, { causal: true }))).toBe("invalid-mask");
  });

  it("rejects masks of the wrong shape or with non-boolean entries", () => {
    expect(problemOf(() => scaledDotProductAttention(Q, K, V, { keyPadding: [true, false] }))).toBe("invalid-mask");
    expect(problemOf(() => scaledDotProductAttention(Q, K, V, { mask: createCausalMask(2) }))).toBe("invalid-mask");
    const bad = [[true, true, true], [true, true, true], [true, true, "yes" as unknown as boolean]];
    expect(problemOf(() => scaledDotProductAttention(Q, K, V, { mask: bad }))).toBe("invalid-mask");
  });
});

describe("fully masked rows", () => {
  // Left-padded sequence with a causal mask: query 0 is padding and may only see key 0, also padding.
  const result = scaledDotProductAttention(Q, K, V, { causal: true, keyPadding: [false, true, true] });

  it("gives the row zero weights and a zero output, and flags it", () => {
    expect(result.fullyMaskedRows).toEqual([true, false, false]);
    expect(result.weights[0]).toEqual([0, 0, 0]);
    expect(result.output[0]).toEqual([0, 0]);
    expect(result.maskedScores[0]).toEqual([-Infinity, -Infinity, -Infinity]);
  });

  it("never lets NaN or infinity into the weights or the output", () => {
    expect(allFinite(result.weights)).toBe(true);
    expect(allFinite(result.output)).toBe(true);
  });

  it("still normalises the other rows", () => {
    expect(result.weights[1]).toEqual([0, 1, 0]);
    expect(sum(result.weights[2] ?? [])).toBeCloseTo(1, 12);
  });

  it("handles every row being fully masked", () => {
    const all = scaledDotProductAttention(Q, K, V, { keyPadding: [false, false, false] });
    expect(all.fullyMaskedRows).toEqual([true, true, true]);
    expect(all.output).toEqual([
      [0, 0],
      [0, 0],
      [0, 0],
    ]);
  });

  it("matches the mask helpers' view of which rows are fully masked", () => {
    const mask = combineMasks(createCausalMask(3), createPaddingMask([false, true, true], 3));
    expect(scaledDotProductAttention(Q, K, V, { mask }).fullyMaskedRows).toEqual(result.fullyMaskedRows);
  });
});

describe("scale option", () => {
  it("is a multiplier: scale 1 gives unscaled dot-product attention", () => {
    const result = scaledDotProductAttention(Q, K, V, { scale: 1 });
    expect(result.scaledScores).toEqual(result.scores);
  });

  it("gives identical bits for the default and an explicit 1/√d_k", () => {
    const random = seededRandom(10);
    const q = randomMatrix(random, 4, 3);
    const k = randomMatrix(random, 4, 3);
    const v = randomMatrix(random, 4, 2);
    expect(scaledDotProductAttention(q, k, v, { scale: 1 / Math.sqrt(3) })).toEqual(scaledDotProductAttention(q, k, v));
  });

  it("makes weights flatter when smaller and sharper when larger", () => {
    const max = (scale: number) => Math.max(...(scaledDotProductAttention(Q, K, V, { scale }).weights[0] ?? []));
    expect(max(0.1)).toBeLessThan(max(0.5));
    expect(max(0.5)).toBeLessThan(max(2));
  });

  it("rejects an invalid scale", () => {
    for (const scale of [0, -0.5, Number.NaN, Infinity]) {
      expect(problemOf(() => scaledDotProductAttention(Q, K, V, { scale }))).toBe("invalid-scale");
    }
  });
});

describe("shapes and edge cases", () => {
  it("supports different numbers of queries and keys (the shape of cross-attention)", () => {
    const random = seededRandom(11);
    const result = scaledDotProductAttention(randomMatrix(random, 2, 4), randomMatrix(random, 5, 4), randomMatrix(random, 5, 3));
    expect(result.shape).toEqual({ nQueries: 2, nKeys: 5, dK: 4, dV: 3 });
    expect(result.weights.every((row) => row.length === 5)).toBe(true);
    expect(result.output.every((row) => row.length === 3)).toBe(true);
  });

  it("gives a single token weight 1 on itself and its own value as output", () => {
    const result = scaledDotProductAttention([[2, -1]], [[0.5, 3]], [[7, 8, 9]]);
    expect(result.weights).toEqual([[1]]);
    expect(result.output).toEqual([[7, 8, 9]]);
  });

  it("averages the values when every score is equal", () => {
    const result = scaledDotProductAttention([[0, 0]], [[1, 2], [3, 4], [5, 6]], V);
    expect(result.weights[0]?.every((w) => Math.abs(w - 1 / 3) < 1e-15)).toBe(true);
    expect(result.output[0]?.[0]).toBeCloseTo(2, 12);
    expect(result.output[0]?.[1]).toBeCloseTo(8 / 3, 12);
  });

  it("stays finite with very large scores", () => {
    const result = scaledDotProductAttention([[1000, 1000]], [[1000, 1000], [999, 1000]], [[1, 0], [0, 1]]);
    expect(allFinite(result.weights)).toBe(true);
    expect(result.weights[0]?.[0]).toBeCloseTo(1, 12);
  });

  it("handles negative scores", () => {
    const result = scaledDotProductAttention([[-3, 1]], [[1, 0], [-1, 0]], [[1, 0], [0, 1]]);
    expect(result.scores).toEqual([[-3, 3]]);
    expect(result.weights[0]?.[1]).toBeGreaterThan(0.9);
  });

  it("handles large dimensions and the longest sequence", () => {
    const random = seededRandom(12);
    const wide = scaledDotProductAttention(randomMatrix(random, 3, 1024), randomMatrix(random, 3, 1024), randomMatrix(random, 3, 1024));
    expect(allFinite(wide.output)).toBe(true);
    const long = scaledDotProductAttention(randomMatrix(random, 512, 2), randomMatrix(random, 512, 2), randomMatrix(random, 512, 1), { causal: true });
    expect(long.weights).toHaveLength(512);
    expect(long.weights[0]?.[0]).toBe(1);
  });

  it("rejects mismatched shapes, non-finite values and sequences over the limit", () => {
    expect(problemOf(() => scaledDotProductAttention(Q, K.map((r) => r.slice(0, 3)), V))).toBe("shape-mismatch");
    expect(problemOf(() => scaledDotProductAttention(Q, K, V.slice(0, 2)))).toBe("shape-mismatch");
    expect(problemOf(() => scaledDotProductAttention([[Number.NaN, 0, 0, 0]], K, V))).toBe("non-finite");
    expect(problemOf(() => scaledDotProductAttention([[-Infinity, 0, 0, 0]], K, V))).toBe("non-finite");
    expect(problemOf(() => scaledDotProductAttention([], K, V))).toBe("empty-matrix");
    const long = Array.from({ length: 513 }, () => [1]);
    expect(problemOf(() => scaledDotProductAttention(long, long, long))).toBe("too-long");
  });

  it("does not change its inputs", () => {
    const q = Q.map((row) => [...row]);
    scaledDotProductAttention(q, K, V, { causal: true });
    expect(q).toEqual(Q);
  });
});

describe("properties on random inputs", () => {
  const random = seededRandom(13);
  const cases = Array.from({ length: 30 }, (_, t) => {
    const n = 1 + (t % 6);
    const mask = Array.from({ length: n }, () => Array.from({ length: n }, () => random() < 0.6));
    return { q: randomMatrix(random, n, 3, 3), k: randomMatrix(random, n, 3, 3), v: randomMatrix(random, n, 2, 5), mask };
  });

  it("gives each row weights in [0, 1] that sum to 1, or all zero when fully masked", () => {
    for (const { q, k, v, mask } of cases) {
      const result = scaledDotProductAttention(q, k, v, { mask });
      result.weights.forEach((row, i) => {
        expect(row.every((w) => w >= 0 && w <= 1)).toBe(true);
        if (result.fullyMaskedRows[i]) expect(row.every((w) => w === 0)).toBe(true);
        else expect(sum(row)).toBeCloseTo(1, 12);
      });
      // Blocked keys always get exactly zero weight.
      result.weights.forEach((row, i) => row.forEach((w, j) => mask[i]?.[j] === false && expect(w).toBe(0)));
    }
  });

  it("keeps every output inside the range of the values it may attend to (non-fully-masked rows only)", () => {
    for (const { q, k, v, mask } of cases) {
      const result = scaledDotProductAttention(q, k, v, { mask });
      result.output.forEach((row, i) => {
        if (result.fullyMaskedRows[i]) return; // a zero output is not a mix of the values
        row.forEach((value, c) => {
          const allowed = v.filter((_, j) => mask[i]?.[j]).map((vr) => vr[c] ?? 0);
          expect(value).toBeGreaterThanOrEqual(Math.min(...allowed) - 1e-12);
          expect(value).toBeLessThanOrEqual(Math.max(...allowed) + 1e-12);
        });
      });
    }
  });
});
