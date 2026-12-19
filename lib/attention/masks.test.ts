import { describe, expect, it } from "vitest";
import { applyAttentionMask, combineMasks, createCausalMask, createPaddingMask, findFullyMaskedRows, maskToBias } from "./masks";
import { problemOf } from "./test-support";

describe("createCausalMask", () => {
  it("lets query i attend to keys 0…i: lower triangle including the diagonal", () => {
    expect(createCausalMask(3)).toEqual([
      [true, false, false],
      [true, true, false],
      [true, true, true],
    ]);
  });

  it("lets the first query see only itself and the last query see everything", () => {
    const mask = createCausalMask(6);
    expect(mask[0]).toEqual([true, false, false, false, false, false]);
    expect(mask[5]?.every(Boolean)).toBe(true);
    // Allowed entries: 1 + 2 + … + n = n(n+1)/2.
    expect(mask.flat().filter(Boolean)).toHaveLength(21);
  });

  it("is a single allowed cell for one token", () => {
    expect(createCausalMask(1)).toEqual([[true]]);
  });

  it("rejects invalid lengths", () => {
    expect(problemOf(() => createCausalMask(0))).toBe("too-long");
    expect(problemOf(() => createCausalMask(2.5))).toBe("too-long");
    expect(problemOf(() => createCausalMask(513))).toBe("too-long");
  });
});

describe("createPaddingMask", () => {
  it("blocks padding keys for every query", () => {
    expect(createPaddingMask([true, true, false], 3)).toEqual([
      [true, true, false],
      [true, true, false],
      [true, true, false],
    ]);
  });

  it("supports a different number of queries and keys", () => {
    expect(createPaddingMask([true, false], 3)).toHaveLength(3);
  });

  it("rejects entries that are not booleans", () => {
    expect(problemOf(() => createPaddingMask([true, 1 as unknown as boolean], 2))).toBe("invalid-mask");
  });
});

describe("combineMasks", () => {
  it("allows a key only where every mask allows it", () => {
    expect(combineMasks(createCausalMask(3), createPaddingMask([false, true, true], 3))).toEqual([
      [false, false, false],
      [false, true, false],
      [false, true, true],
    ]);
  });

  it("returns a copy of a single mask", () => {
    const mask = createCausalMask(2);
    const combined = combineMasks(mask);
    expect(combined).toEqual(mask);
    expect(combined).not.toBe(mask);
  });

  it("rejects no masks, empty masks and masks of different shapes", () => {
    expect(problemOf(() => combineMasks())).toBe("invalid-mask");
    expect(problemOf(() => combineMasks([]))).toBe("invalid-mask");
    expect(problemOf(() => combineMasks(createCausalMask(2), createCausalMask(3)))).toBe("invalid-mask");
  });
});

describe("maskToBias and applyAttentionMask", () => {
  it("turns allowed into 0 and blocked into −∞ (the additive mask M)", () => {
    expect(maskToBias(createCausalMask(2))).toEqual([
      [0, -Infinity],
      [0, 0],
    ]);
  });

  it("equals S + M: allowed scores unchanged, blocked scores −∞", () => {
    const scores = [
      [1, 2],
      [3, 4],
    ];
    const mask = createCausalMask(2);
    const masked = applyAttentionMask(scores, mask);
    expect(masked).toEqual([
      [1, -Infinity],
      [3, 4],
    ]);
    const bias = maskToBias(mask);
    expect(masked).toEqual(scores.map((row, i) => row.map((s, j) => s + (bias[i]?.[j] ?? 0))));
  });

  it("rejects a mask of the wrong shape, non-boolean entries and non-finite scores", () => {
    expect(problemOf(() => applyAttentionMask([[1, 2]], [[true]]))).toBe("invalid-mask");
    expect(problemOf(() => applyAttentionMask([[1, 2]], [[true, 0 as unknown as boolean]]))).toBe("invalid-mask");
    expect(problemOf(() => applyAttentionMask([[1, -Infinity]], [[true, true]]))).toBe("non-finite");
    expect(problemOf(() => applyAttentionMask([[1, Number.NaN]], [[true, false]]))).toBe("non-finite");
  });
});

describe("findFullyMaskedRows", () => {
  it("flags rows with no allowed key", () => {
    expect(
      findFullyMaskedRows([
        [false, false],
        [true, false],
      ]),
    ).toEqual([true, false]);
  });

  it("finds the fully masked first row of a left-padded causal sequence", () => {
    // Position 0 is padding; with a causal mask, query 0 may only see key 0, which is padding.
    const mask = combineMasks(createCausalMask(3), createPaddingMask([false, true, true], 3));
    expect(findFullyMaskedRows(mask)).toEqual([true, false, false]);
  });
});
