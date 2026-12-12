import { describe, expect, it } from "vitest";
import { embeddingGradient, evaluate, trainingStep } from "./training";

/** The Learn lesson's example: e = [0.5, −0.2], w_sat = [1, 0], w_ran = [0, 1], target "sat". */
const problem = { embedding: [0.5, -0.2], outputs: [[1, 0], [0, 1]], target: 0 };

describe("evaluate", () => {
  it("computes logits, softmax probabilities and cross-entropy loss", () => {
    const result = evaluate(problem.embedding, problem.outputs, problem.target);
    expect(result.logits).toEqual([0.5, -0.2]);
    // p_sat = 1 / (1 + e^−0.7)
    const pSat = 1 / (1 + Math.exp(-0.7));
    expect(result.probabilities[0]).toBeCloseTo(pSat, 12);
    expect(result.probabilities[1]).toBeCloseTo(1 - pSat, 12);
    expect(result.loss).toBeCloseTo(-Math.log(pSat), 12);
  });
});

describe("embeddingGradient", () => {
  it("equals Σ (p_k − y_k) · w_k", () => {
    expect(embeddingGradient([0.7, 0.3], [[1, 0], [0, 1]], 0)).toEqual([0.7 - 1, 0.3]);
    // Three candidates, target 2: (0.2)[1, 1] + (0.3)[0, 2] + (0.5 − 1)[2, 0] = [−0.8, 0.8]
    const g = embeddingGradient([0.2, 0.3, 0.5], [[1, 1], [0, 2], [2, 0]], 2);
    expect(g[0]).toBeCloseTo(-0.8, 12);
    expect(g[1]).toBeCloseTo(0.8, 12);
  });
});

describe("trainingStep", () => {
  it("reproduces the Learn lesson's worked step", () => {
    const step = trainingStep(problem, 0.5);
    expect(step.before.probabilities[0]!.toFixed(3)).toBe("0.668");
    expect(step.before.loss.toFixed(3)).toBe("0.403");
    expect(step.gradient.map((v) => v.toFixed(3))).toEqual(["-0.332", "0.332"]);
    expect(step.updated.map((v) => v.toFixed(3))).toEqual(["0.666", "-0.366"]);
    expect(step.after.probabilities[0]!.toFixed(3)).toBe("0.737");
    expect(step.after.loss.toFixed(3)).toBe("0.305");
  });

  it("lowers the loss for a small learning rate", () => {
    for (const rate of [0.05, 0.5, 1]) {
      const step = trainingStep(problem, rate);
      expect(step.after.loss).toBeLessThan(step.before.loss);
    }
  });

  it("does not change its input", () => {
    const embedding = [0.5, -0.2];
    trainingStep({ ...problem, embedding }, 0.5);
    expect(embedding).toEqual([0.5, -0.2]);
  });

  it("rejects invalid problems and learning rates", () => {
    expect(() => trainingStep(problem, 0)).toThrow(RangeError);
    expect(() => trainingStep(problem, -1)).toThrow(RangeError);
    expect(() => trainingStep(problem, Number.NaN)).toThrow(RangeError);
    expect(() => trainingStep({ ...problem, target: 2 }, 0.5)).toThrow(RangeError);
    expect(() => trainingStep({ ...problem, target: 0.5 }, 0.5)).toThrow(RangeError);
    expect(() => trainingStep({ ...problem, outputs: [[1, 0]] }, 0.5)).toThrow(RangeError);
    expect(() => trainingStep({ ...problem, outputs: [[1, 0], [0, 1, 2]] }, 0.5)).toThrow(RangeError);
    expect(() => trainingStep({ ...problem, embedding: [Number.NaN, 0] }, 0.5)).toThrow(RangeError);
  });
});
