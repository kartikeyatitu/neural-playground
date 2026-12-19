import { describe, expect, it } from "vitest";
import { attentionCost } from "./complexity";
import { problemOf } from "./test-support";

describe("attentionCost", () => {
  it("counts each step separately for the worked example (n = 3, d_model = 3, d_k = 4, d_v = 2)", () => {
    expect(attentionCost(3, 3, 4, 2)).toEqual({
      projectionMultiplications: 90, // 3 · 3 · (2·4 + 2)
      scoreMultiplications: 36, // 3² · 4
      aggregationMultiplications: 18, // 3² · 2
      attentionMultiplications: 54,
      totalMultiplications: 144,
      attentionMatrixEntries: 9,
    });
  });

  it("matches the formulas for a larger configuration", () => {
    const cost = attentionCost(1024, 512, 64, 64);
    expect(cost.projectionMultiplications).toBe(1024 * 512 * 192);
    expect(cost.scoreMultiplications).toBe(1024 ** 2 * 64);
    expect(cost.aggregationMultiplications).toBe(1024 ** 2 * 64);
    expect(cost.attentionMatrixEntries).toBe(1024 ** 2);
  });

  it("doubles the projection cost but quadruples the attention cost when n doubles", () => {
    const short = attentionCost(100, 64, 16, 16);
    const long = attentionCost(200, 64, 16, 16);
    expect(long.projectionMultiplications / short.projectionMultiplications).toBe(2);
    expect(long.attentionMultiplications / short.attentionMultiplications).toBe(4);
    expect(long.attentionMatrixEntries / short.attentionMatrixEntries).toBe(4);
  });

  it("accepts sequence lengths beyond the library limit, because it only counts", () => {
    expect(attentionCost(100_000, 4096, 128, 128).attentionMatrixEntries).toBe(1e10);
  });

  it("rejects invalid sizes and counts too large to represent exactly", () => {
    expect(problemOf(() => attentionCost(0, 4, 4, 4))).toBe("invalid-dimension");
    expect(problemOf(() => attentionCost(3, 4.5, 4, 4))).toBe("invalid-dimension");
    expect(problemOf(() => attentionCost(3, 4, -1, 4))).toBe("invalid-dimension");
    expect(problemOf(() => attentionCost(1e9, 1e6, 1e6, 1e6))).toBe("too-large");
  });
});
