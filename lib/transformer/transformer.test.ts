import { describe, expect, it } from "vitest";
import { BLOCK_ATTENTION, BLOCK_CONFIG, BLOCK_FFN, BLOCK_SWIGLU, BLOCK_X } from "../../content/transformer-blocks/example-data";
import { multiHeadAttention, type MultiHeadWeights } from "../attention/multi-head";
import { problemOf } from "../attention/test-support";
import { activate, applyActivation, erf, gelu, geluTanh, relu, sigmoid, silu } from "./activations";
import { MAX_BLOCKS, transformerBlock, transformerStack, type TransformerBlockParams } from "./block";
import { blockCost, blockParameterCount, stackEstimate } from "./cost";
import { addResidual, dropout, feedForward, layerNorm, rmsNorm, swiGlu } from "./layers";
import { seededRandom } from "./random";

const close = (actual: readonly number[], expected: readonly number[], digits = 12) => {
  expect(actual).toHaveLength(expected.length);
  actual.forEach((v, i) => expect(v).toBeCloseTo(expected[i] ?? Number.NaN, digits));
};
const closeRows = (actual: readonly (readonly number[])[], expected: readonly (readonly number[])[], digits = 12) => {
  expect(actual).toHaveLength(expected.length);
  actual.forEach((row, i) => close(row, expected[i] ?? [], digits));
};

describe("activations", () => {
  it("computes erf to near machine precision (reference values from tables)", () => {
    const table: [number, number][] = [
      [0, 0],
      [0.5, 0.5204998778130465],
      [1, 0.8427007929497149],
      [2, 0.9953222650189527],
      [2.5, 0.999593047982555],
      [3, 0.9999779095030014],
      [4, 0.9999999845827421],
    ];
    for (const [x, value] of table) {
      expect(erf(x)).toBeCloseTo(value, 14);
      expect(erf(-x)).toBeCloseTo(-value, 14);
    }
    expect(erf(7)).toBe(1);
    expect(erf(-Infinity)).toBe(-1);
  });

  it("gives the textbook values of ReLU, GELU and SiLU", () => {
    expect([relu(-2), relu(0), relu(3)]).toEqual([0, 0, 3]);
    expect(gelu(0)).toBe(0);
    expect(gelu(1)).toBeCloseTo(0.8413447460685429, 14); // 1 · Φ(1)
    expect(gelu(-1)).toBeCloseTo(-0.15865525393145707, 14); // −1 · Φ(−1)
    expect(silu(1)).toBeCloseTo(1 / (1 + Math.exp(-1)), 14);
    expect(silu(0)).toBe(0);
  });

  it("keeps the tanh approximation within 0.0005 of exact GELU on [−6, 6]", () => {
    let largest = 0;
    for (let x = -6; x <= 6; x += 0.001) largest = Math.max(largest, Math.abs(gelu(x) - geluTanh(x)));
    expect(largest).toBeLessThan(0.0005);
    expect(largest).toBeGreaterThan(0.0001); // a real, visible difference: they are not the same function
  });

  it("evaluates sigmoid without overflow and finds SiLU's minimum near x = −1.278", () => {
    expect(sigmoid(1000)).toBe(1);
    expect(sigmoid(-1000)).toBe(0);
    let min = Infinity;
    let at = 0;
    for (let x = -3; x <= 0; x += 0.0001) if (silu(x) < min) [min, at] = [silu(x), x];
    expect(at).toBeCloseTo(-1.2785, 3);
    expect(min).toBeCloseTo(-0.2785, 3);
  });

  it("applies element-wise to matrices and refuses non-finite input", () => {
    expect(applyActivation([[-1, 2]], "relu")).toEqual([[0, 2]]);
    expect(problemOf(() => applyActivation([[Number.NaN]], "gelu"))).toBe("non-finite");
    expect(problemOf(() => activate(Infinity, "silu"))).toBe("non-finite");
  });
});

describe("feed-forward networks", () => {
  it("with the example weights and ReLU returns ½ · x (ReLU(x) − ReLU(−x) = x)", () => {
    const result = feedForward(BLOCK_X, BLOCK_FFN, "relu");
    expect(result.hidden[0]).toEqual([1, 2, 3, 4, -1, -2, -3, -4]);
    expect(result.activated[0]).toEqual([1, 2, 3, 4, 0, 0, 0, 0]);
    closeRows(result.output, BLOCK_X.map((row) => row.map((v) => v / 2)));
  });

  it("expands to d_ff and projects back to d_model, with biases", () => {
    const result = feedForward([[1, 1]], { w1: [[1, 0, 1], [0, 1, 1]], b1: [0, -5, 0], w2: [[1, 0], [0, 1], [1, 1]], b2: [10, 0] }, "relu");
    expect(result.hidden).toEqual([[1, -4, 2]]);
    expect(result.activated).toEqual([[1, 0, 2]]);
    expect(result.output).toEqual([[13, 2]]); // [1,0,2]·W₂ = [3, 2], plus b₂
  });

  it("computes SwiGLU as (SiLU(x·W_gate) ⊙ x·W_up)·W_down", () => {
    const result = swiGlu(BLOCK_X, BLOCK_SWIGLU);
    const expected = BLOCK_X.map((row) => row.map((v) => (silu(v) * v) / 2));
    closeRows(result.output, expected);
    expect(result.gated?.[1]).toEqual([silu(2) * 2, 0, silu(-2) * -2, 0]);
  });

  it("refuses mismatched shapes before multiplying", () => {
    expect(problemOf(() => feedForward(BLOCK_X, { ...BLOCK_FFN, w2: BLOCK_FFN.w2.slice(0, 7) }, "relu"))).toBe("shape-mismatch");
    expect(problemOf(() => feedForward([[1, 2, 3]], BLOCK_FFN, "relu"))).toBe("shape-mismatch");
    expect(problemOf(() => swiGlu(BLOCK_X, { ...BLOCK_SWIGLU, wUp: [[1]] }))).toBe("shape-mismatch");
    expect(problemOf(() => feedForward(BLOCK_X, { ...BLOCK_FFN, b1: [0] }, "relu"))).toBe("shape-mismatch");
  });
});

describe("normalisation", () => {
  it("LayerNorm normalises each token over its own features", () => {
    const result = layerNorm(BLOCK_X);
    expect(result.means).toEqual([2.5, 0]);
    expect(result.variances).toEqual([1.25, 2]);
    close(result.output[0] ?? [], [1, 2, 3, 4].map((v) => (v - 2.5) / Math.sqrt(1.25 + 1e-5)));
    // Each output row has mean 0 and (almost) variance 1.
    for (const row of result.output) {
      expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 12);
      expect(row.reduce((a, b) => a + b * b, 0) / 4).toBeCloseTo(1, 4);
    }
  });

  it("never mixes tokens: changing one row leaves the others' outputs unchanged", () => {
    const a = layerNorm([[1, 2, 3, 4], [5, 5, 6, 9]]);
    const b = layerNorm([[1, 2, 3, 4], [-9, 0, 100, 2]]);
    expect(a.output[0]).toEqual(b.output[0]);
  });

  it("applies γ and β per feature, and ε keeps a constant row finite", () => {
    const result = layerNorm([[1, 3]], { gamma: [2, 2], beta: [10, 0], epsilon: 1e-5 });
    close(result.output[0] ?? [], [10 - 2 / Math.sqrt(1 + 1e-5), 2 / Math.sqrt(1 + 1e-5)]);
    expect(layerNorm([[7, 7, 7]]).output[0]).toEqual([0, 0, 0]);
    expect(problemOf(() => layerNorm([[1, 2]], { epsilon: 0 }))).toBe("invalid-scale");
    expect(problemOf(() => layerNorm([[1, 2]], { gamma: [1] }))).toBe("shape-mismatch");
  });

  it("RMSNorm divides by the root mean square without centring", () => {
    const result = rmsNorm([[3, 4]], { epsilon: 1e-6 });
    expect(result.variances).toEqual([12.5]);
    close(result.output[0] ?? [], [3 / Math.sqrt(12.5 + 1e-6), 4 / Math.sqrt(12.5 + 1e-6)]);
    // Unlike LayerNorm, RMSNorm does not remove a shift added to every feature.
    expect(layerNorm([[3, 4]]).output).toEqual(layerNorm([[103, 104]]).output);
    expect(rmsNorm([[3, 4]]).output).not.toEqual(rmsNorm([[103, 104]]).output);
  });
});

describe("residuals and dropout", () => {
  it("adds element by element and checks shapes", () => {
    expect(addResidual([[1, 2]], [[10, -2]])).toEqual([[11, 0]]);
    expect(problemOf(() => addResidual([[1, 2]], [[1]]))).toBe("shape-mismatch");
  });

  it("dropout is the identity at inference, and rescales kept values by 1/(1 − p) in training", () => {
    const x = [[1, 2, 3, 4]];
    expect(dropout(x, 0.5, false, () => false)).toEqual(x);
    expect(dropout(x, 0.5, true, (_, j) => j % 2 === 0)).toEqual([[2, 0, 6, 0]]);
    expect(problemOf(() => dropout(x, 1, true, () => true))).toBe("invalid-scale");
  });

  it("seeded random numbers repeat for the same seed", () => {
    const a = seededRandom(7);
    const b = seededRandom(7);
    const first = [a(), a(), a()];
    expect([b(), b(), b()]).toEqual(first);
    for (const v of first) expect(v >= 0 && v < 1).toBe(true);
    expect(seededRandom(8)()).not.toBe(first[0]);
  });
});

const PARAMS: TransformerBlockParams = {
  attention: { weights: BLOCK_ATTENTION, config: BLOCK_CONFIG },
  norm1: { kind: "layer" },
  ffn: { kind: "standard", activation: "relu", weights: BLOCK_FFN },
  norm2: { kind: "layer" },
};

describe("Transformer blocks", () => {
  it("Pre-LN: h = x + MHA(LN(x)), y = h + FFN(LN(h))", () => {
    const block = transformerBlock(BLOCK_X, PARAMS, "pre");
    const n1 = layerNorm(BLOCK_X).output;
    const h = addResidual(BLOCK_X, multiHeadAttention(n1, BLOCK_ATTENTION, BLOCK_CONFIG).output);
    const y = addResidual(h, feedForward(layerNorm(h).output, BLOCK_FFN, "relu").output);
    closeRows(block.hidden, h);
    closeRows(block.output, y);
    expect(block.postNorm1).toBeNull();
    // With the ½·x FFN: y = h + ½ · LN(h).
    closeRows(block.output, h.map((row, i) => row.map((v, j) => v + 0.5 * (layerNorm(h).output[i]?.[j] ?? 0))));
  });

  it("Post-LN: h = LN(x + MHA(x)), y = LN(h + FFN(h)); every output row is normalised", () => {
    const block = transformerBlock(BLOCK_X, PARAMS, "post");
    const h = layerNorm(addResidual(BLOCK_X, multiHeadAttention(BLOCK_X, BLOCK_ATTENTION, BLOCK_CONFIG).output)).output;
    const y = layerNorm(addResidual(h, feedForward(h, BLOCK_FFN, "relu").output)).output;
    closeRows(block.output, y);
    for (const row of block.output) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 10);
    expect(block.norm1).toBeNull();
  });

  it("gives different outputs for Pre-LN and Post-LN on the same weights", () => {
    const pre = transformerBlock(BLOCK_X, PARAMS, "pre").output;
    const post = transformerBlock(BLOCK_X, PARAMS, "post").output;
    expect(pre).not.toEqual(post);
  });

  it("supports RMSNorm, SwiGLU and causal masks, and keeps the input unchanged", () => {
    const input = BLOCK_X.map((row) => [...row]);
    const before = JSON.stringify(input);
    const block = transformerBlock(input, { ...PARAMS, norm1: { kind: "rms" }, norm2: { kind: "rms" }, ffn: { kind: "swiglu", weights: BLOCK_SWIGLU } }, "pre", { causal: true });
    expect(block.attention.heads[0]?.weights[0]).toEqual([1, 0]);
    expect(block.ffn.gated).not.toBeNull();
    expect(JSON.stringify(input)).toBe(before);
  });

  it("stacks blocks, each reading the previous output, with an optional final norm", () => {
    const stack = transformerStack(BLOCK_X, [PARAMS, PARAMS, PARAMS], "pre", {}, { kind: "layer" });
    expect(stack.blocks).toHaveLength(3);
    expect(stack.blocks[1]?.input).toEqual(stack.blocks[0]?.output);
    closeRows(stack.output, layerNorm(stack.blocks[2]?.output ?? []).output);
    expect(problemOf(() => transformerStack(BLOCK_X, [], "pre"))).toBe("invalid-dimension");
    expect(problemOf(() => transformerStack(BLOCK_X, Array.from({ length: MAX_BLOCKS + 1 }, () => PARAMS), "pre"))).toBe("invalid-dimension");
  });

  it("refuses an input whose width is not d_model", () => {
    expect(problemOf(() => transformerBlock([[1, 2, 3]], PARAMS, "pre"))).toBe("shape-mismatch");
    const badAttention: MultiHeadWeights = { ...BLOCK_ATTENTION, wo: [[1]] };
    expect(problemOf(() => transformerBlock(BLOCK_X, { ...PARAMS, attention: { weights: badAttention, config: BLOCK_CONFIG } }, "pre"))).toBe("shape-mismatch");
  });
});

describe("cost", () => {
  it("counts GPT-2 small's 7,087,872 parameters per block (d_model 768, 12 heads, d_ff 3072, LayerNorm)", () => {
    const count = blockParameterCount({ dModel: 768, heads: 12, dFf: 3072, ffn: "standard", norm: "layer" });
    expect(count).toEqual({ attention: 2_362_368, ffn: 4_722_432, norms: 3072, total: 7_087_872 });
  });

  it("counts a SwiGLU / RMSNorm block without biases", () => {
    const count = blockParameterCount({ dModel: 4096, heads: 32, dFf: 11008, ffn: "swiglu", norm: "rms", bias: false });
    expect(count.ffn).toBe(3 * 4096 * 11008); // LLaMA-7B's FFN per layer
    expect(count.attention).toBe(4 * 4096 * 4096);
    expect(count.norms).toBe(2 * 4096);
  });

  it("puts about two thirds of a short sequence's work in the FFN when d_ff = 4·d_model", () => {
    const cost = blockCost(128, { dModel: 512, heads: 8, dFf: 2048, ffn: "standard", norm: "layer" });
    expect(cost.ffnMultiplications).toBe(128 * 512 * 2048 * 2);
    expect(cost.ffnShare).toBeGreaterThan(0.6);
    const long = blockCost(16384, { dModel: 512, heads: 8, dFf: 2048, ffn: "standard", norm: "layer" });
    expect(long.ffnShare).toBeLessThan(0.2); // n² attention dominates long sequences
  });

  it("estimates a stack and refuses impossible sizes", () => {
    const estimate = stackEstimate(12, 1024, { dModel: 768, heads: 12, dFf: 3072, ffn: "standard", norm: "layer" });
    expect(estimate.parameters).toBe(12 * 7_087_872 + 2 * 768);
    expect(problemOf(() => stackEstimate(0, 8, { dModel: 8, heads: 2, dFf: 32, ffn: "standard", norm: "layer" }))).toBe("invalid-dimension");
    expect(problemOf(() => blockCost(8, { dModel: 8, heads: 3, dFf: 32, ffn: "standard", norm: "layer" }))).toBe("invalid-heads");
  });
});
