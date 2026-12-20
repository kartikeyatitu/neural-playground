import { describe, expect, it } from "vitest";
import {
  MULTI_HEAD_CONFIG,
  MULTI_HEAD_WEIGHTS,
  MULTI_HEAD_WQ,
  MULTI_HEAD_X,
} from "../../content/multi-head-attention/example-data";
import { applyRoPE } from "../positional/rope";
import { createPositionalEncodingMatrix } from "../positional/sinusoidal";
import { createCausalMask } from "./masks";
import { matrixMultiply } from "./matrix";
import {
  assertMultiHeadWeights,
  concatenateHeads,
  headWeights,
  multiHeadAttention,
  resolveMultiHeadConfig,
  splitHeads,
  validateMultiHeadConfig,
} from "./multi-head";
import { linearProjection } from "./projection";
import { resolveAttentionMask, scaledDotProductAttention } from "./scaled-dot-product";
import { selfAttention } from "./self-attention";
import { maxDifference, permute, problemOf, randomMatrix, randomPermutation, seededRandom } from "./test-support";
import type { MultiHeadConfig, MultiHeadWeights } from "./multi-head";

const TOLERANCE = 1e-12;

/** Random packed weights (with biases) for a config with d_k = d_v = d_model / h unless given. */
function randomWeights(random: () => number, config: MultiHeadConfig, bias = true): MultiHeadWeights {
  const { dModel, heads, dK, dV } = resolveMultiHeadConfig(config);
  const vector = (length: number) => randomMatrix(random, 1, length)[0] ?? [];
  return {
    wq: randomMatrix(random, dModel, heads * dK),
    wk: randomMatrix(random, dModel, heads * dK),
    wv: randomMatrix(random, dModel, heads * dV),
    wo: randomMatrix(random, heads * dV, dModel),
    ...(bias ? { bq: vector(heads * dK), bk: vector(heads * dK), bv: vector(heads * dV), bo: vector(dModel) } : {}),
  };
}

const identity = (n: number) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
const softmaxOf = (row: number[]) => {
  const exps = row.map(Math.exp);
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
};
const rowTimes = (weights: number[], rows: number[][]) =>
  (rows[0] ?? []).map((_, j) => weights.reduce((sum, w, i) => sum + w * (rows[i]?.[j] ?? 0), 0));

describe("resolveMultiHeadConfig and validateMultiHeadConfig", () => {
  it("gives d_k = d_v = d_model / h when they are left out", () => {
    for (const heads of [1, 2, 4, 8]) {
      expect(validateMultiHeadConfig({ dModel: 8, heads })).toEqual({ dModel: 8, heads, dK: 8 / heads, dV: 8 / heads });
    }
  });

  it("accepts explicit d_k and d_v that do not divide d_model, and keeps them independent", () => {
    expect(validateMultiHeadConfig({ dModel: 10, heads: 3, dK: 4, dV: 2 })).toEqual({ dModel: 10, heads: 3, dK: 4, dV: 2 });
  });

  it("rejects head counts that are not whole numbers of at least 1", () => {
    for (const heads of [0, -1, 1.5, Number.NaN, Infinity]) {
      expect(problemOf(() => resolveMultiHeadConfig({ dModel: 8, heads })), String(heads)).toBe("invalid-heads");
    }
  });

  it("rejects a head count that does not divide d_model when a dimension must default", () => {
    expect(problemOf(() => resolveMultiHeadConfig({ dModel: 10, heads: 4 }))).toBe("invalid-heads");
    expect(problemOf(() => resolveMultiHeadConfig({ dModel: 10, heads: 4, dK: 2 }))).toBe("invalid-heads");
    expect(() => resolveMultiHeadConfig({ dModel: 10, heads: 4, dK: 2, dV: 3 })).not.toThrow();
  });

  it("rejects dimensions that are not whole numbers of at least 1", () => {
    expect(problemOf(() => resolveMultiHeadConfig({ dModel: 0, heads: 1 }))).toBe("invalid-dimension");
    expect(problemOf(() => resolveMultiHeadConfig({ dModel: 8, heads: 2, dK: 0, dV: 4 }))).toBe("invalid-dimension");
    expect(problemOf(() => resolveMultiHeadConfig({ dModel: 8, heads: 2, dK: 4, dV: 2.5 }))).toBe("invalid-dimension");
  });

  it("applies this library's limits only in validateMultiHeadConfig", () => {
    // Full-size models resolve (for cost formulas) but are beyond this library's matrices.
    expect(resolveMultiHeadConfig({ dModel: 4096, heads: 32 })).toEqual({ dModel: 4096, heads: 32, dK: 128, dV: 128 });
    expect(problemOf(() => validateMultiHeadConfig({ dModel: 4096, heads: 32 }))).toBe("invalid-dimension");
    expect(problemOf(() => validateMultiHeadConfig({ dModel: 130, heads: 65 }))).toBe("invalid-heads");
    expect(problemOf(() => validateMultiHeadConfig({ dModel: 64, heads: 64, dK: 32, dV: 1 }))).toBe("invalid-dimension"); // h·d_k = 2048
  });
});

describe("splitHeads and concatenateHeads", () => {
  const packed = [
    [1, 2, 3, 4, 5, 6],
    [7, 8, 9, 10, 11, 12],
  ];

  it("gives head i columns i·d … (i+1)·d − 1", () => {
    expect(splitHeads(packed, 2)).toEqual([
      [
        [1, 2, 3],
        [7, 8, 9],
      ],
      [
        [4, 5, 6],
        [10, 11, 12],
      ],
    ]);
    expect(splitHeads(packed, 3)[1]).toEqual([
      [3, 4],
      [9, 10],
    ]);
    expect(splitHeads(packed, 1)).toEqual([packed]);
  });

  it("are inverses of each other", () => {
    const random = seededRandom(7);
    const matrix = randomMatrix(random, 5, 12);
    for (const heads of [1, 2, 3, 4, 6, 12]) {
      expect(concatenateHeads(splitHeads(matrix, heads)), String(heads)).toEqual(matrix);
    }
    const parts = [randomMatrix(random, 3, 2), randomMatrix(random, 3, 2), randomMatrix(random, 3, 2)];
    expect(splitHeads(concatenateHeads(parts), 3)).toEqual(parts);
  });

  it("concatenates row by row: head 1's row, then head 2's row", () => {
    expect(
      concatenateHeads([
        [[1, 2], [3, 4]],
        [[5, 6], [7, 8]],
      ]),
    ).toEqual([
      [1, 2, 5, 6],
      [3, 4, 7, 8],
    ]);
  });

  it("rejects shapes that cannot be split or joined", () => {
    expect(problemOf(() => splitHeads(packed, 4))).toBe("shape-mismatch");
    expect(problemOf(() => splitHeads(packed, 0))).toBe("invalid-heads");
    expect(problemOf(() => splitHeads([[1, 2], [3]], 1))).toBe("ragged-matrix");
    expect(problemOf(() => splitHeads([], 1))).toBe("empty-matrix");
    expect(problemOf(() => concatenateHeads([]))).toBe("invalid-heads");
    expect(problemOf(() => concatenateHeads([[[1, 2]], [[1, 2, 3]]]))).toBe("shape-mismatch");
    expect(problemOf(() => concatenateHeads([[[1, 2]], [[1, 2], [3, 4]]]))).toBe("shape-mismatch");
  });

  it("do not change their inputs", () => {
    const copy = packed.map((row) => [...row]);
    const parts = splitHeads(packed, 2);
    concatenateHeads(parts);
    expect(packed).toEqual(copy);
  });
});

describe("headWeights and assertMultiHeadWeights", () => {
  it("cuts each head's columns (and biases) out of the packed weights", () => {
    const config = { dModel: 4, heads: 2 };
    const random = seededRandom(3);
    const weights = randomWeights(random, config);
    const second = headWeights(weights, config, 1);
    expect(second.wq).toEqual(weights.wq.map((row) => row.slice(2, 4)));
    expect(second.wv).toEqual(weights.wv.map((row) => row.slice(2, 4)));
    expect(second.bk).toEqual(weights.bk?.slice(2, 4));
    const { wq, wk, wv, wo } = weights;
    expect(headWeights({ wq, wk, wv, wo }, config, 0)).not.toHaveProperty("bq");
  });

  it("makes one packed projection equal to h separate per-head projections", () => {
    const random = seededRandom(11);
    for (const heads of [1, 2, 4, 8]) {
      const config = { dModel: 8, heads };
      const weights = randomWeights(random, config);
      const x = randomMatrix(random, 5, 8);
      const packedQueries = splitHeads(linearProjection(x, weights.wq, weights.bq), heads);
      for (let head = 0; head < heads; head++) {
        const own = headWeights(weights, config, head);
        expect(maxDifference(packedQueries[head] ?? [], linearProjection(x, own.wq, own.bq))).toBeLessThan(TOLERANCE);
      }
    }
  });

  it("rejects a head index outside 0 … h − 1", () => {
    const config = { dModel: 4, heads: 2 };
    const weights = randomWeights(seededRandom(1), config);
    for (const head of [-1, 2, 0.5]) expect(problemOf(() => headWeights(weights, config, head)), String(head)).toBe("invalid-heads");
  });

  it("checks every weight and bias shape against the config", () => {
    const config = validateMultiHeadConfig({ dModel: 4, heads: 2, dK: 3, dV: 1 });
    const weights = randomWeights(seededRandom(5), config);
    expect(() => assertMultiHeadWeights(weights, config)).not.toThrow();
    const random = seededRandom(6);
    const wrong: Partial<MultiHeadWeights>[] = [
      { wq: randomMatrix(random, 4, 4) },
      { wk: randomMatrix(random, 3, 6) },
      { wv: randomMatrix(random, 4, 6) },
      { wo: randomMatrix(random, 4, 2) },
      { bq: [1, 2] },
      { bv: [1, 2, 3] },
      { bo: [1] },
    ];
    for (const change of wrong) {
      expect(problemOf(() => assertMultiHeadWeights({ ...weights, ...change }, config)), Object.keys(change)[0]).toBe("shape-mismatch");
    }
    expect(problemOf(() => assertMultiHeadWeights({ ...weights, wq: [[Number.NaN, 0, 0, 0, 0, 0], ...weights.wq.slice(1)] }, config))).toBe("non-finite");
  });
});

describe("multiHeadAttention: the hand-calculated example (d_model = 8, h = 2, d_k = d_v = 4)", () => {
  const result = multiHeadAttention(MULTI_HEAD_X, MULTI_HEAD_WEIGHTS, MULTI_HEAD_CONFIG);
  const a = MULTI_HEAD_X.map((row) => row.slice(0, 4));
  const b = MULTI_HEAD_X.map((row) => row.slice(4, 8));

  it("projects once with the packed weights", () => {
    expect(MULTI_HEAD_WQ).toEqual(identity(8));
    expect(result.projected.query).toEqual(MULTI_HEAD_X); // Wq is the identity
    expect(result.projected.key[0]).toEqual([0, 1, 0, 1, 0, 1, 0, 1]); // [a swapped | b] for t₀
    expect(result.projected.value[0]).toEqual([0, 1, 0, 1, 1, 0, 1, 0]); // [b | a] for t₀
    expect(result.config).toEqual({ dModel: 8, heads: 2, dK: 4, dV: 4 });
  });

  it("gives each head its own slice and its own score matrix", () => {
    const [h1, h2] = result.heads;
    expect(h1?.query).toEqual(a);
    expect(h2?.value).toEqual(a);
    expect(h1?.value).toEqual(b);
    // Head 1: q_i = a_i, k_j = a_j with pairs swapped.
    expect(h1?.scores).toEqual([
      [0, 2, 1],
      [2, 0, 1],
      [1, 1, 2],
    ]);
    // Head 2: q_i = k_i = b_i, so S = b·bᵀ.
    expect(h2?.scores).toEqual([
      [2, 1, 1],
      [1, 2, 1],
      [1, 1, 2],
    ]);
    // The scale is 1/√d_k with the HEAD's d_k = 4, not d_model = 8.
    expect(h1?.scale).toBe(0.5);
    expect(h2?.scaledScores[0]).toEqual([1, 0.5, 0.5]);
  });

  it("matches softmax and weighted sums worked out independently", () => {
    const w1 = softmaxOf([0, 1, 0.5]);
    const w2 = softmaxOf([1, 0.5, 0.5]);
    expect(maxDifference([result.heads[0]?.weights[0] ?? []], [w1])).toBeLessThan(TOLERANCE);
    expect(maxDifference([result.heads[1]?.weights[0] ?? []], [w2])).toBeLessThan(TOLERANCE);
    const head1 = rowTimes(w1, b);
    const head2 = rowTimes(w2, a);
    expect(maxDifference([result.concatenated[0] ?? []], [[...head1, ...head2]])).toBeLessThan(TOLERANCE);
    const expected = [...head1.map((v, j) => v + (head2[j] ?? 0)), ...head1.map((v, j) => v - (head2[j] ?? 0))];
    expect(maxDifference([result.output[0] ?? []], [expected])).toBeLessThan(TOLERANCE);
  });

  it("gives the exact causal output for the first token: [1, 1, 1, 1, −1, 1, −1, 1]", () => {
    const causal = multiHeadAttention(MULTI_HEAD_X, MULTI_HEAD_WEIGHTS, MULTI_HEAD_CONFIG, { causal: true });
    // t₀ sees only itself, so head 1 returns b₀ = [0,1,0,1] and head 2 returns a₀ = [1,0,1,0].
    expect(causal.concatenated[0]).toEqual([0, 1, 0, 1, 1, 0, 1, 0]);
    expect(causal.output[0]).toEqual([1, 1, 1, 1, -1, 1, -1, 1]);
  });

  it("has the documented shapes", () => {
    expect(result.heads).toHaveLength(2);
    expect(result.concatenated.map((row) => row.length)).toEqual([8, 8, 8]);
    expect(result.output.map((row) => row.length)).toEqual([8, 8, 8]);
    expect(result.method).toBe("none");
    expect(result.positions).toBeNull();
  });
});

describe("multiHeadAttention reuses single-head attention", () => {
  it("computes every head exactly as selfAttention with that head's weights", () => {
    const random = seededRandom(21);
    for (const heads of [1, 2, 4, 8]) {
      const config = { dModel: 8, heads };
      const weights = randomWeights(random, config);
      const x = randomMatrix(random, 6, 8);
      const options = { causal: true, keyPadding: [true, true, true, true, true, false] };
      const result = multiHeadAttention(x, weights, config, options);
      result.heads.forEach((head, i) => {
        const single = selfAttention(x, headWeights(weights, config, i), options);
        expect(maxDifference(head.weights, single.weights), `h=${heads} head ${i}`).toBeLessThan(TOLERANCE);
        expect(maxDifference(head.output, single.output)).toBeLessThan(TOLERANCE);
        expect(maxDifference(head.query, single.query)).toBeLessThan(TOLERANCE);
      });
    }
  });

  it("with one head equals selfAttention followed by W_O", () => {
    const random = seededRandom(22);
    const config = { dModel: 4, heads: 1 };
    const weights = randomWeights(random, config);
    const x = randomMatrix(random, 5, 4);
    const single = selfAttention(x, headWeights(weights, config, 0));
    const multi = multiHeadAttention(x, weights, config);
    expect(maxDifference(multi.output, linearProjection(single.output, weights.wo, weights.bo))).toBeLessThan(TOLERANCE);
    // With W_O = I and no output bias, one head IS single-head self-attention.
    const plain = multiHeadAttention(x, { ...weights, wo: identity(4), bo: [0, 0, 0, 0] }, config);
    expect(maxDifference(plain.output, single.output)).toBeLessThan(TOLERANCE);
  });

  it("keeps d_k and d_v independent", () => {
    const random = seededRandom(23);
    const config = { dModel: 6, heads: 3, dK: 4, dV: 2 };
    const weights = randomWeights(random, config);
    const result = multiHeadAttention(randomMatrix(random, 4, 6), weights, config);
    expect(result.heads.map((h) => h.shape)).toEqual([0, 1, 2].map(() => ({ nQueries: 4, nKeys: 4, dK: 4, dV: 2 })));
    expect(result.projected.query[0]).toHaveLength(12);
    expect(result.concatenated[0]).toHaveLength(6);
    expect(result.output[0]).toHaveLength(6);
    expect(result.heads[0]?.scale).toBeCloseTo(0.5, 15); // 1/√4
  });

  it("passes an explicit scale to every head", () => {
    const random = seededRandom(24);
    const config = { dModel: 4, heads: 2 };
    const result = multiHeadAttention(randomMatrix(random, 3, 4), randomWeights(random, config), config, { scale: 1 });
    expect(result.heads.map((h) => h.scale)).toEqual([1, 1]);
    expect(result.heads[1]?.scaledScores).toEqual(result.heads[1]?.scores);
  });
});

describe("multiHeadAttention masks", () => {
  const random = seededRandom(31);
  const config = { dModel: 8, heads: 4 };
  const weights = randomWeights(random, config);
  const x = randomMatrix(random, 5, 8);

  it("gives every head the same mask, whether explicit, causal or padding", () => {
    const mask = createCausalMask(5).map((row) => row.map((allowed, j) => allowed || j === 4));
    const options = { mask, causal: true, keyPadding: [true, true, false, true, true] };
    const result = multiHeadAttention(x, weights, config, options);
    const expected = resolveAttentionMask(options, 5, 5);
    for (const head of result.heads) expect(head.allowed).toEqual(expected);
  });

  it("gives padding keys zero weight in every head", () => {
    const result = multiHeadAttention(x, weights, config, { keyPadding: [true, false, true, true, false] });
    for (const head of result.heads) {
      for (const row of head.weights) {
        expect(row[1]).toBe(0);
        expect(row[4]).toBe(0);
        expect(row.reduce((s, w) => s + w, 0)).toBeCloseTo(1, 12);
      }
    }
  });

  it("flags a fully masked row in every head: zero head outputs, output b_O (or 0 without a bias)", () => {
    const mask = Array.from({ length: 5 }, (_, i) => Array.from({ length: 5 }, () => i !== 2));
    const result = multiHeadAttention(x, weights, config, { mask });
    expect(result.fullyMaskedRows).toEqual([false, false, true, false, false]);
    for (const head of result.heads) {
      expect(head.fullyMaskedRows).toEqual(result.fullyMaskedRows);
      expect(head.weights[2]).toEqual([0, 0, 0, 0, 0]);
      expect(head.output[2]).toEqual([0, 0]);
    }
    expect(result.concatenated[2]).toEqual(Array.from({ length: 8 }, () => 0));
    expect(maxDifference([result.output[2] ?? []], [[...(weights.bo ?? [])]])).toBeLessThan(TOLERANCE);
    const noBias = multiHeadAttention(x, { wq: weights.wq, wk: weights.wk, wv: weights.wv, wo: weights.wo }, config, { mask });
    expect(noBias.output[2]).toEqual(Array.from({ length: 8 }, () => 0));
    // The other rows are unaffected by row 2's mask.
    const open = multiHeadAttention(x, weights, config);
    for (const i of [0, 1, 3, 4]) expect(maxDifference([result.output[i] ?? []], [open.output[i] ?? []])).toBeLessThan(TOLERANCE);
  });
});

describe("multiHeadAttention properties", () => {
  it("is permutation-equivariant without a mask and without position information", () => {
    const random = seededRandom(41);
    const config = { dModel: 8, heads: 2 };
    const weights = randomWeights(random, config);
    const x = randomMatrix(random, 6, 8);
    const order = randomPermutation(random, 6);
    const original = multiHeadAttention(x, weights, config);
    const shuffled = multiHeadAttention(permute(x, order), weights, config);
    expect(maxDifference(shuffled.output, permute(original.output, order))).toBeLessThan(1e-10);
  });

  it("with a fixed causal mask, reordering the input does not simply reorder the output", () => {
    const random = seededRandom(42);
    const config = { dModel: 8, heads: 2 };
    const weights = randomWeights(random, config);
    const x = randomMatrix(random, 6, 8);
    const order = [5, 4, 3, 2, 1, 0];
    const original = multiHeadAttention(x, weights, config, { causal: true });
    // The causal mask belongs to POSITIONS, not tokens: after reordering, each token sees different keys.
    const shuffled = multiHeadAttention(permute(x, order), weights, config, { causal: true });
    expect(maxDifference(shuffled.output, permute(original.output, order))).toBeGreaterThan(1e-3);
  });

  it("is equivariant again if the mask is reordered together with the tokens", () => {
    const random = seededRandom(47);
    const config = { dModel: 8, heads: 2 };
    const weights = randomWeights(random, config);
    const x = randomMatrix(random, 6, 8);
    const order = randomPermutation(random, 6);
    const causal = createCausalMask(6);
    const original = multiHeadAttention(x, weights, config, { mask: causal });
    // mask'[i][j] = mask[order[i]][order[j]]: each token keeps exactly the keys it could see before.
    const moved = order.map((oi) => order.map((oj) => causal[oi]?.[oj] ?? false));
    const shuffled = multiHeadAttention(permute(x, order), weights, config, { mask: moved });
    expect(maxDifference(shuffled.output, permute(original.output, order))).toBeLessThan(1e-10);
  });

  it("makes each valid output row a convex combination of that head's value rows (so it lies in their convex hull)", () => {
    const random = seededRandom(43);
    const config = { dModel: 8, heads: 4 };
    const result = multiHeadAttention(randomMatrix(random, 7, 8), randomWeights(random, config), config, { causal: true });
    for (const head of result.heads) {
      head.output.forEach((row, i) => {
        if (head.fullyMaskedRows[i]) return;
        // The certificate: weights w ≥ 0 with Σ w = 1, and output = Σ_j w_j · v_j.
        const w = head.weights[i] ?? [];
        expect(w.every((x) => x >= 0)).toBe(true);
        expect(w.reduce((sum, x) => sum + x, 0)).toBeCloseTo(1, 12);
        expect(maxDifference([row], [rowTimes(w, head.value)])).toBeLessThan(1e-12);
        // A consequence (necessary, not sufficient on its own): every coordinate lies within its column's range.
        row.forEach((value, j) => {
          const column = head.value.map((v) => v[j] ?? 0);
          expect(value).toBeGreaterThanOrEqual(Math.min(...column) - 1e-12);
          expect(value).toBeLessThanOrEqual(Math.max(...column) + 1e-12);
        });
      });
    }
  });

  it("stays finite with very large scores", () => {
    const random = seededRandom(44);
    const config = { dModel: 8, heads: 2 };
    const x = randomMatrix(random, 4, 8, 1000);
    const result = multiHeadAttention(x, randomWeights(random, config), config);
    expect(result.output.every((row) => row.every(Number.isFinite))).toBe(true);
    for (const head of result.heads) for (const row of head.weights) expect(row.reduce((s, w) => s + w, 0)).toBeCloseTo(1, 12);
  });

  it("does not change its inputs", () => {
    const random = seededRandom(45);
    const config = { dModel: 4, heads: 2 };
    const weights = randomWeights(random, config);
    const x = randomMatrix(random, 3, 4);
    const before = JSON.stringify([x, weights]);
    multiHeadAttention(x, weights, config, { causal: true, position: { method: "rope" } });
    expect(JSON.stringify([x, weights])).toBe(before);
  });

  it("works on a single token", () => {
    const random = seededRandom(46);
    const config = { dModel: 4, heads: 2 };
    const weights = randomWeights(random, config, false);
    const x = randomMatrix(random, 1, 4);
    const result = multiHeadAttention(x, weights, config);
    for (const head of result.heads) expect(head.weights).toEqual([[1]]);
    // Each head returns its only value row, so the output is just V·W_O.
    expect(maxDifference(result.output, matrixMultiply(matrixMultiply(x, weights.wv), weights.wo))).toBeLessThan(TOLERANCE);
  });
});

describe("multiHeadAttention positions (applied exactly once)", () => {
  const random = seededRandom(51);
  const config = { dModel: 8, heads: 2 };
  const weights = randomWeights(random, config);
  const e = randomMatrix(random, 5, 8);

  it("adds sinusoidal vectors once, before the packed projection", () => {
    const result = multiHeadAttention(e, weights, config, { position: { method: "sinusoidal" } });
    const p = createPositionalEncodingMatrix(5, 8);
    const manual = multiHeadAttention(e.map((row, i) => row.map((v, j) => v + (p[i]?.[j] ?? 0))), weights, config);
    expect(maxDifference(result.output, manual.output)).toBeLessThan(TOLERANCE);
    expect(result.positions).toEqual(p);
    expect(result.heads.every((h) => h.rotatedQuery === null)).toBe(true);
    expect(result.embeddings).toEqual(e);
  });

  it("adds learned vectors once, from the table's first n rows", () => {
    const table = randomMatrix(random, 7, 8);
    const result = multiHeadAttention(e, weights, config, { position: { method: "learned", table } });
    const manual = multiHeadAttention(e.map((row, i) => row.map((v, j) => v + (table[i]?.[j] ?? 0))), weights, config);
    expect(maxDifference(result.output, manual.output)).toBeLessThan(TOLERANCE);
  });

  it("rotates each head's Q and K (never V) with RoPE, using the head's own width", () => {
    const result = multiHeadAttention(e, weights, config, { position: { method: "rope" } });
    expect(result.positions).toBeNull();
    expect(result.input).toEqual(e);
    result.heads.forEach((head) => {
      expect(head.rotatedQuery).toEqual(head.query.map((row, i) => applyRoPE(row, i)));
      expect(head.rotatedKey).toEqual(head.key.map((row, j) => applyRoPE(row, j)));
      const manual = scaledDotProductAttention(head.rotatedQuery ?? [], head.rotatedKey ?? [], head.value);
      expect(maxDifference(head.output, manual.output)).toBeLessThan(TOLERANCE);
    });
  });

  it("rejects RoPE when a head's d_k is odd, before computing anything", () => {
    const odd = { dModel: 6, heads: 2, dK: 3, dV: 3 };
    expect(problemOf(() => multiHeadAttention(randomMatrix(random, 3, 6), randomWeights(random, odd), odd, { position: { method: "rope" } }))).toBe(
      "invalid-dimension",
    );
  });
});

describe("multiHeadAttention input checks", () => {
  const random = seededRandom(61);
  const config = { dModel: 4, heads: 2 };
  const weights = randomWeights(random, config);

  it("rejects embeddings of the wrong width or with non-finite values", () => {
    expect(problemOf(() => multiHeadAttention(randomMatrix(random, 3, 5), weights, config))).toBe("shape-mismatch");
    expect(problemOf(() => multiHeadAttention([[1, 2, 3, Number.NaN]], weights, config))).toBe("non-finite");
    expect(problemOf(() => multiHeadAttention([[1, 2, 3, Infinity]], weights, config))).toBe("non-finite");
    expect(problemOf(() => multiHeadAttention([], weights, config))).toBe("empty-matrix");
  });

  it("rejects invalid configurations and weights that do not match the config", () => {
    expect(problemOf(() => multiHeadAttention(randomMatrix(random, 3, 4), weights, { dModel: 4, heads: 3 }))).toBe("invalid-heads");
    expect(problemOf(() => multiHeadAttention(randomMatrix(random, 3, 4), weights, { dModel: 4, heads: 2, dK: 3, dV: 2 }))).toBe("shape-mismatch");
    expect(problemOf(() => multiHeadAttention(randomMatrix(random, 3, 4), weights, { dModel: 4, heads: 0 }))).toBe("invalid-heads");
  });

  it("rejects sequences longer than this library's limit and too many attention entries", () => {
    expect(problemOf(() => multiHeadAttention(randomMatrix(random, 513, 4), weights, config))).toBe("too-long");
    // 64 heads × 512 × 512 attention weights is beyond 2²¹ entries.
    const wide = { dModel: 64, heads: 64 };
    expect(problemOf(() => multiHeadAttention(randomMatrix(random, 512, 64), randomWeights(random, wide, false), wide))).toBe("too-large");
  });

  it("passes on the single-head mask checks", () => {
    expect(problemOf(() => multiHeadAttention(randomMatrix(random, 3, 4), weights, config, { keyPadding: [true, true] }))).toBe("invalid-mask");
    expect(problemOf(() => multiHeadAttention(randomMatrix(random, 3, 4), weights, config, { scale: 0 }))).toBe("invalid-scale");
  });
});
