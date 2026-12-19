import { describe, expect, it } from "vitest";
import { EXAMPLE_WEIGHTS, EXAMPLE_X } from "../../content/self-attention/example-data";
import { applyRoPE } from "../positional/rope";
import { createPositionalEncodingMatrix } from "../positional/sinusoidal";
import { AttentionError } from "./errors";
import { matrixMultiply, transposeMatrix } from "./matrix";
import { createQueryKeyValue } from "./projection";
import { scaledDotProductAttention } from "./scaled-dot-product";
import { addPositions, applyRotaryPositions, selfAttention, selfAttentionWithPositions } from "./self-attention";
import { maxDifference, permute, problemOf, randomMatrix, randomPermutation, seededRandom } from "./test-support";
import type { ProjectionWeights } from "./types";

const random = seededRandom(21);
const randomWeights = (dModel: number, dK: number, dV: number): ProjectionWeights => ({
  wq: randomMatrix(random, dModel, dK),
  wk: randomMatrix(random, dModel, dK),
  wv: randomMatrix(random, dModel, dV),
});

describe("selfAttention", () => {
  it("equals scaled dot-product attention on XWq, XWk and XWv", () => {
    const qkv = createQueryKeyValue(EXAMPLE_X, EXAMPLE_WEIGHTS);
    const result = selfAttention(EXAMPLE_X, EXAMPLE_WEIGHTS, { causal: true });
    const direct = scaledDotProductAttention(qkv.query, qkv.key, qkv.value, { causal: true });
    expect(result.output).toEqual(direct.output);
    expect(result.weights).toEqual(direct.weights);
    expect(result.query).toEqual(qkv.query);
    expect(result.input).toEqual(EXAMPLE_X.map((row) => [...row]));
  });

  it("returns [n, d_v] outputs, one per input token", () => {
    const result = selfAttention(EXAMPLE_X, EXAMPLE_WEIGHTS);
    expect(result.output).toHaveLength(3);
    expect(result.output.every((row) => row.length === 2)).toBe(true);
  });
});

describe("order and permutation", () => {
  it("is permutation-equivariant without a mask and without position: reordering inputs reorders outputs", () => {
    for (let t = 0; t < 20; t++) {
      const n = 2 + (t % 5);
      const x = randomMatrix(random, n, 4);
      const weights = randomWeights(4, 3, 2);
      const order = randomPermutation(random, n);
      const original = selfAttention(x, weights);
      const reordered = selfAttention(permute(x, order), weights);
      expect(maxDifference(reordered.output, permute(original.output, order))).toBeLessThan(1e-12);
      // The weights move with both the query and the key: A'[i][j] = A[order[i]][order[j]].
      const expectedWeights = order.map((oi) => order.map((oj) => original.weights[oi]?.[oj] ?? Number.NaN));
      expect(maxDifference(reordered.weights, expectedWeights)).toBeLessThan(1e-12);
    }
  });

  it("stays equivariant with any mask, provided the mask is reordered with the tokens (P·M·Pᵀ)", () => {
    for (let t = 0; t < 20; t++) {
      const n = 2 + (t % 5);
      const x = randomMatrix(random, n, 3);
      const weights = randomWeights(3, 2, 2);
      const mask = Array.from({ length: n }, () => Array.from({ length: n }, () => random() < 0.6));
      const order = randomPermutation(random, n);
      const reorderedMask = order.map((oi) => order.map((oj) => mask[oi]?.[oj] ?? false));
      const original = selfAttention(x, weights, { mask });
      const reordered = selfAttention(permute(x, order), weights, { mask: reorderedMask });
      expect(maxDifference(reordered.output, permute(original.output, order))).toBeLessThan(1e-12);
    }
  });

  it("is NOT equivariant with an unchanged causal mask: the mask fixes an order", () => {
    // No equivariance property test is applied to causal attention. Instead, a counterexample:
    const order = [2, 0, 1];
    const original = selfAttention(EXAMPLE_X, EXAMPLE_WEIGHTS, { causal: true });
    const reordered = selfAttention(permute(EXAMPLE_X, order), EXAMPLE_WEIGHTS, { causal: true });
    expect(maxDifference(reordered.output, permute(original.output, order))).toBeGreaterThan(0.1);
  });

  it("makes causal outputs depend only on the current and earlier tokens", () => {
    for (let t = 0; t < 10; t++) {
      const x = randomMatrix(random, 5, 3);
      const weights = randomWeights(3, 4, 2);
      const changed = x.map((row, i) => (i >= 3 ? randomMatrix(random, 1, 3)[0] ?? row : row));
      const before = selfAttention(x, weights, { causal: true });
      const after = selfAttention(changed, weights, { causal: true });
      expect(after.output.slice(0, 3)).toEqual(before.output.slice(0, 3));
      expect(maxDifference(after.output.slice(3), before.output.slice(3))).toBeGreaterThan(0);
    }
  });
});

describe("addPositions", () => {
  const embeddings = [
    [0.5, -0.5, 1, 0],
    [0, 1, 0, 1],
    [1, 1, -1, 0],
  ];

  it("adds sinusoidal vectors to the input once, before projection", () => {
    const { input, positions } = addPositions(embeddings, { method: "sinusoidal" });
    const expected = createPositionalEncodingMatrix(3, 4);
    expect(positions).toEqual(expected);
    input.forEach((row, i) => row.forEach((value, j) => expect(value).toBe((embeddings[i]?.[j] ?? 0) + (expected[i]?.[j] ?? 0))));
  });

  it("supports an odd d_model for sinusoidal positions (the last sine has no cosine partner)", () => {
    // Hand check, d = 3: dimensions 0 and 1 are sin/cos at ω₀ = 1; dimension 2 is sin at ω₁ = 10000^(−2/3).
    const { input, positions } = addPositions(
      [
        [0, 0, 0],
        [0, 0, 0],
      ],
      { method: "sinusoidal" },
    );
    expect(positions?.[0]).toEqual([0, 1, 0]);
    const row = input[1] ?? [];
    expect(row).toHaveLength(3);
    expect(row[0]).toBeCloseTo(Math.sin(1), 12);
    expect(row[1]).toBeCloseTo(Math.cos(1), 12);
    expect(row[2]).toBeCloseTo(Math.sin(10000 ** (-2 / 3)), 12);
  });

  it("reports invalid inputs as AttentionErrors, never as an error from the Module 03 helpers", () => {
    const tooWide = [Array.from({ length: 1025 }, () => 0)];
    const tooLong = Array.from({ length: 513 }, () => [0, 0]);
    const cases: [() => unknown, string][] = [
      [() => addPositions([], { method: "sinusoidal" }), "empty-matrix"],
      [() => addPositions([[]], { method: "sinusoidal" }), "empty-matrix"],
      [() => addPositions([[1, 2], [3]], { method: "sinusoidal" }), "ragged-matrix"],
      [() => addPositions([[Number.NaN, 0]], { method: "sinusoidal" }), "non-finite"],
      [() => addPositions(tooWide, { method: "sinusoidal" }), "invalid-dimension"],
      [() => addPositions(tooLong, { method: "sinusoidal" }), "too-long"],
      [() => addPositions([[0, 0]], { method: "sinusoidal", base: Number.NaN }), "invalid-position"],
      [() => addPositions([[0, 0]], { method: "learned", table: [] }), "empty-matrix"],
      [() => selfAttentionWithPositions([[1, 0, 1]], { wq: [[1], [0], [0]], wk: [[1], [0], [0]], wv: [[1], [0], [0]] }, { method: "rope" }), "invalid-dimension"],
    ];
    for (const [fn, expected] of cases) {
      let caught: unknown = null;
      try {
        fn();
      } catch (error) {
        caught = error;
      }
      expect(caught).toBeInstanceOf(AttentionError);
      expect((caught as AttentionError).problem).toBe(expected);
    }
  });

  it("adds the first n rows of a learned table", () => {
    const table = [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ];
    const { input, positions } = addPositions(embeddings, { method: "learned", table });
    expect(positions).toEqual(table.slice(0, 3));
    expect(input[1]).toEqual([0, 2, 0, 1]);
  });

  it("adds nothing for 'none' and for RoPE", () => {
    for (const method of ["none", "rope"] as const) {
      const { input, positions } = addPositions(embeddings, { method });
      expect(input).toEqual(embeddings);
      expect(positions).toBeNull();
    }
  });

  it("rejects a learned table that is too short or the wrong width, and an invalid base", () => {
    expect(problemOf(() => addPositions(embeddings, { method: "learned", table: [[0, 0, 0, 0]] }))).toBe("too-long");
    expect(problemOf(() => addPositions(embeddings, { method: "learned", table: [[0], [0], [0]] }))).toBe("shape-mismatch");
    expect(problemOf(() => addPositions(embeddings, { method: "sinusoidal", base: 1 }))).toBe("invalid-position");
  });
});

describe("applyRotaryPositions", () => {
  it("rotates query row i and key row j for positions i and j", () => {
    const { query, key } = createQueryKeyValue(EXAMPLE_X, EXAMPLE_WEIGHTS);
    const rotated = applyRotaryPositions(query, key, { method: "rope" });
    expect(rotated?.query).toEqual(query.map((row, i) => applyRoPE(row, i)));
    expect(rotated?.key).toEqual(key.map((row, j) => applyRoPE(row, j)));
    expect(rotated?.query[0]).toEqual(query[0]); // position 0 is not rotated
  });

  it("does nothing for the other methods", () => {
    for (const method of ["none", "sinusoidal"] as const) expect(applyRotaryPositions([[1, 2]], [[3, 4]], { method })).toBeNull();
  });

  it("requires an even d_k and a valid base", () => {
    expect(problemOf(() => applyRotaryPositions([[1, 2, 3]], [[1, 2, 3]], { method: "rope" }))).toBe("invalid-dimension");
    expect(problemOf(() => applyRotaryPositions([[1, 2]], [[1, 2]], { method: "rope", base: 0.5 }))).toBe("invalid-position");
  });
});

describe("selfAttentionWithPositions", () => {
  it("with 'none' equals plain self-attention", () => {
    const result = selfAttentionWithPositions(EXAMPLE_X, EXAMPLE_WEIGHTS, { method: "none" });
    expect(result.output).toEqual(selfAttention(EXAMPLE_X, EXAMPLE_WEIGHTS).output);
    expect(result.positions).toBeNull();
    expect(result.rotatedQuery).toBeNull();
  });

  it("with sinusoidal positions equals self-attention on E + P, with no rotation", () => {
    const e = randomMatrix(random, 4, 4);
    const weights = randomWeights(4, 2, 3);
    const result = selfAttentionWithPositions(e, weights, { method: "sinusoidal" });
    const p = createPositionalEncodingMatrix(4, 4);
    const added = e.map((row, i) => row.map((value, j) => value + (p[i]?.[j] ?? 0)));
    expect(result.output).toEqual(selfAttention(added, weights).output);
    expect(result.embeddings).toEqual(e);
    expect(result.rotatedQuery).toBeNull();
  });

  it("with RoPE leaves X and V alone and rotates only Q and K", () => {
    const result = selfAttentionWithPositions(EXAMPLE_X, EXAMPLE_WEIGHTS, { method: "rope" });
    const plain = createQueryKeyValue(EXAMPLE_X, EXAMPLE_WEIGHTS);
    expect(result.input).toEqual(EXAMPLE_X.map((row) => [...row]));
    expect(result.positions).toBeNull();
    expect(result.value).toEqual(plain.value);
    expect(result.query).toEqual(plain.query); // unrotated, for display
    expect(result.rotatedQuery).toEqual(plain.query.map((row, i) => applyRoPE(row, i)));
    expect(maxDifference(result.scores, matrixMultiply(result.rotatedQuery ?? [], transposeMatrix(result.rotatedKey ?? [])))).toBe(0);
  });

  it("with RoPE makes scores of identical tokens depend only on the offset j − i", () => {
    const same = Array.from({ length: 5 }, () => [0.3, -1, 0.8, 0.5]);
    const result = selfAttentionWithPositions(same, randomWeights(4, 4, 2), { method: "rope" });
    for (let i = 0; i + 1 < 5; i++) {
      for (let j = 0; j + 1 < 5; j++) expect(result.scores[i + 1]?.[j + 1]).toBeCloseTo(result.scores[i]?.[j] ?? Number.NaN, 9);
    }
    // Without position, identical tokens give identical scores everywhere.
    const plain = selfAttention(same, randomWeights(4, 4, 2));
    expect(plain.scores.flat().every((s) => Math.abs(s - (plain.scores[0]?.[0] ?? 0)) < 1e-12)).toBe(true);
  });

  it("breaks permutation equivariance once position is added", () => {
    const order = [1, 2, 0];
    for (const position of [{ method: "sinusoidal" } as const, { method: "rope" } as const]) {
      const original = selfAttentionWithPositions(EXAMPLE_X, EXAMPLE_WEIGHTS, position);
      const reordered = selfAttentionWithPositions(permute(EXAMPLE_X, order), EXAMPLE_WEIGHTS, position);
      expect(maxDifference(reordered.output, permute(original.output, order))).toBeGreaterThan(1e-3);
    }
  });

  it("passes the attention options through (masks still apply)", () => {
    const result = selfAttentionWithPositions(EXAMPLE_X, EXAMPLE_WEIGHTS, { method: "rope" }, { causal: true });
    expect(result.weights[0]).toEqual([1, 0, 0]);
  });
});
