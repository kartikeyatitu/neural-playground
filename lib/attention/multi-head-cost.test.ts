import { describe, expect, it } from "vitest";
import { attentionCost } from "./complexity";
import { multiHeadAttentionCost, multiHeadMemoryEstimate, multiHeadParameterCount } from "./multi-head-cost";
import { problemOf } from "./test-support";

describe("multiHeadAttentionCost", () => {
  it("counts the worked example (n = 3, d_model = 8, h = 2, d_k = d_v = 4)", () => {
    const cost = multiHeadAttentionCost(3, { dModel: 8, heads: 2 });
    expect(cost.perHead).toEqual(attentionCost(3, 8, 4, 4));
    expect(cost).toMatchObject({
      projectionMultiplications: 576, // 2 · 3 · 8 · (2·4 + 4)
      scoreMultiplications: 72, // 2 · 3² · 4
      aggregationMultiplications: 72, // 2 · 3² · 4
      attentionMultiplications: 144,
      outputProjectionMultiplications: 192, // 3 · (2·4) · 8
      totalMultiplications: 912,
      attentionMatrixEntries: 18, // 2 · 3²
    });
  });

  it("with one head is single-head attention plus the output projection", () => {
    const multi = multiHeadAttentionCost(10, { dModel: 6, heads: 1, dK: 4, dV: 2 });
    const single = attentionCost(10, 6, 4, 2);
    expect(multi.totalMultiplications).toBe(single.totalMultiplications + 10 * 2 * 6);
  });

  it("keeps projection and attention totals the same for any h when d_k = d_v = d_model / h", () => {
    const totals = [1, 2, 4, 8].map((heads) => multiHeadAttentionCost(16, { dModel: 64, heads }));
    for (const cost of totals) {
      expect(cost.projectionMultiplications).toBe(16 * 64 * 3 * 64);
      expect(cost.attentionMultiplications).toBe(16 ** 2 * 2 * 64);
      expect(cost.outputProjectionMultiplications).toBe(16 * 64 * 64);
    }
    // …but each extra head adds another n × n attention matrix.
    expect(totals.map((cost) => cost.attentionMatrixEntries)).toEqual([256, 512, 1024, 2048]);
  });

  it("describes full-size models beyond this library's matrix limits", () => {
    const cost = multiHeadAttentionCost(2048, { dModel: 4096, heads: 32 });
    expect(cost.config.dK).toBe(128);
    expect(cost.attentionMatrixEntries).toBe(32 * 2048 ** 2);
  });

  it("rejects invalid configurations", () => {
    expect(problemOf(() => multiHeadAttentionCost(4, { dModel: 8, heads: 3 }))).toBe("invalid-heads");
    expect(problemOf(() => multiHeadAttentionCost(0, { dModel: 8, heads: 2 }))).toBe("invalid-dimension");
  });
});

describe("multiHeadParameterCount", () => {
  it("counts the base Transformer's attention layer (d_model = 512, h = 8)", () => {
    expect(multiHeadParameterCount({ dModel: 512, heads: 8 })).toEqual({
      projectionWeights: 3 * 512 * 512,
      outputWeights: 512 * 512,
      biases: 4 * 512,
      total: 1_050_624,
    });
    expect(multiHeadParameterCount({ dModel: 512, heads: 8 }, { bias: false }).total).toBe(4 * 512 ** 2);
  });

  it("does not depend on h when d_k = d_v = d_model / h", () => {
    const totals = [1, 2, 4, 8, 16].map((heads) => multiHeadParameterCount({ dModel: 64, heads }).total);
    expect(totals.every((t) => t === 4 * 64 ** 2 + 4 * 64)).toBe(true);
  });

  it("counts explicit, independent d_k and d_v", () => {
    // Wq, Wk: 10 · 3 · 4 each; Wv: 10 · 3 · 2; W_O: 3 · 2 · 10; biases 3·(8 + 2) + 10.
    expect(multiHeadParameterCount({ dModel: 10, heads: 3, dK: 4, dV: 2 })).toEqual({
      projectionWeights: 300,
      outputWeights: 60,
      biases: 40,
      total: 400,
    });
  });
});

describe("multiHeadMemoryEstimate", () => {
  it("counts every stored number of the worked example (n = 3, d_model = 8, h = 2)", () => {
    const memory = multiHeadMemoryEstimate(3, { dModel: 8, heads: 2 });
    expect(memory).toMatchObject({
      batch: 1,
      bytesPerValue: 4,
      parameterValues: 4 * 64 + 4 * 8, // four 8 × 8 matrices and four bias vectors of 8
      projectionValues: 3 * 2 * (2 * 4 + 4), // Q, K, V of both heads
      attentionValues: 2 * 9, // one 3 × 3 matrix per head
      outputValues: 3 * (2 * 4 + 8), // concat [3 × 8] and output [3 × 8]
      activationValues: 72 + 18 + 48,
      kvCacheValuesPerToken: 2 * (4 + 4),
    });
    expect(memory.activationBytes).toBe(138 * 4);
    expect(memory.parameterBytes).toBe(288 * 4);
  });

  it("scales the n² term with the square of the sequence length and everything with the batch", () => {
    const short = multiHeadMemoryEstimate(512, { dModel: 512, heads: 8 });
    const long = multiHeadMemoryEstimate(1024, { dModel: 512, heads: 8 });
    expect(long.attentionValues).toBe(4 * short.attentionValues);
    expect(long.projectionValues).toBe(2 * short.projectionValues);
    const batched = multiHeadMemoryEstimate(512, { dModel: 512, heads: 8 }, { batch: 16, bytesPerValue: 2 });
    expect(batched.activationValues).toBe(16 * short.activationValues);
    expect(batched.activationBytes).toBe(batched.activationValues * 2);
    expect(batched.parameterValues).toBe(short.parameterValues);
  });

  it("leaves biases out on request and refuses invalid sizes", () => {
    expect(multiHeadMemoryEstimate(4, { dModel: 8, heads: 2 }, { bias: false }).parameterValues).toBe(4 * 64);
    expect(problemOf(() => multiHeadMemoryEstimate(0, { dModel: 8, heads: 2 }))).toBe("invalid-dimension");
    expect(problemOf(() => multiHeadMemoryEstimate(4, { dModel: 8, heads: 2 }, { batch: 1.5 }))).toBe("invalid-dimension");
    expect(problemOf(() => multiHeadMemoryEstimate(4, { dModel: 8, heads: 3 }))).toBe("invalid-heads");
    expect(problemOf(() => multiHeadMemoryEstimate(2 ** 40, { dModel: 4096, heads: 32 }, { batch: 2 ** 10 }))).toBe("too-large");
  });
});
