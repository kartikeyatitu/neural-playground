import { describe, expect, it } from "vitest";
import { BOS, EOS, MODEL, buildModel, ids } from "../../content/transformer-architectures/model-data";
import { decoderOnlyForward } from "../architectures/architectures";
import { problemOf } from "../attention/test-support";
import { seededRandom } from "../transformer/random";
import { generationMultiplications, illustrativeTimeline, kvCacheBytes, latencyMetrics, stepMultiplications } from "./cost";
import { MAX_CONTEXT, generate } from "./generate";
import { appendToCache, cacheLength, createKvCache, decodeStep, prefill } from "./kv-cache";
import { allowedProbabilities, applyRepetitionPenalty, applyTemperature, chooseNextToken, greedyToken, logitsToProbabilities, renormalise, sampleIndex, suppressionMask, topKFilter, topPFilter, type DecodingOptions } from "./sampling";

const closeTo = (a: readonly number[], b: readonly number[], tolerance = 1e-10) => {
  expect(a).toHaveLength(b.length);
  a.forEach((v, i) => expect(Math.abs(v - (b[i] ?? Number.NaN))).toBeLessThan(tolerance));
};
const sum = (v: readonly number[]) => v.reduce((a, b) => a + b, 0);

describe("logits → probabilities", () => {
  it("is a stable softmax: huge logits do not overflow and only differences matter", () => {
    const p = logitsToProbabilities([1000, 1001, 1002]);
    closeTo(p, logitsToProbabilities([0, 1, 2]), 1e-15);
    expect(sum(p)).toBeCloseTo(1, 15);
    expect(problemOf(() => logitsToProbabilities([1, Number.NaN]))).toBe("non-finite");
    expect(problemOf(() => logitsToProbabilities([]))).toBe("empty-vector");
  });
});

describe("greedy", () => {
  it("returns the argmax, the first on a tie, and needs no temperature", () => {
    expect(greedyToken([0.1, 3, -2, 3])).toBe(1);
    expect(greedyToken([-5])).toBe(0);
    const choice = chooseNextToken([1, 4, 2], [], { strategy: { kind: "greedy" } }, () => {
      throw new Error("greedy must not draw a random number");
    });
    expect(choice.token).toBe(1);
    expect(choice.u).toBeNull();
    expect(choice.final).toEqual([0, 1, 0]);
  });
});

describe("suppressed tokens", () => {
  it("are never chosen, by greedy or by sampling, and the rest is renormalised", () => {
    expect(greedyToken([5, 1, 3], [false, true, true])).toBe(2);
    const greedy = chooseNextToken([5, 1, 3], [], { strategy: { kind: "greedy" }, suppressTokens: [0] }, () => 0);
    expect(greedy.token).toBe(2);
    const sampled = chooseNextToken([5, 1, 3], [], { strategy: { kind: "sample", temperature: 1 }, suppressTokens: [0] }, () => 0);
    expect(sampled.final[0]).toBe(0);
    expect(sum(sampled.final)).toBeCloseTo(1, 12);
    expect(sampled.token).not.toBe(0);
    expect(problemOf(() => greedyToken([1, 2], [false, false]))).toBe("fully-masked");
  });
});

describe("temperature", () => {
  it("divides logits by T; T < 1 sharpens and T > 1 flattens; T = 0 is refused", () => {
    expect(applyTemperature([2, -4], 2)).toEqual([1, -2]);
    const base = logitsToProbabilities([2, 1, 0]);
    const cold = logitsToProbabilities(applyTemperature([2, 1, 0], 0.5));
    const hot = logitsToProbabilities(applyTemperature([2, 1, 0], 2));
    expect(cold[0]).toBeGreaterThan(base[0] ?? 0);
    expect(hot[0]).toBeLessThan(base[0] ?? 1);
    expect(hot[2]).toBeGreaterThan(base[2] ?? 1);
    expect(problemOf(() => applyTemperature([1, 2], 0))).toBe("invalid-scale");
    expect(problemOf(() => applyTemperature([1, 2], -1))).toBe("invalid-scale");
    expect(problemOf(() => applyTemperature([1, 2], Infinity))).toBe("invalid-scale");
  });

  it("never changes the argmax", () => {
    for (const t of [0.1, 0.7, 1, 3, 50]) expect(greedyToken(applyTemperature([0.3, 2.2, -1, 2.1], t))).toBe(1);
  });
});

describe("top-k", () => {
  it("keeps the k most probable tokens, breaks ties by index, renormalises", () => {
    const r = topKFilter([0.5, 0.2, 0.2, 0.1], 2);
    expect(r.kept).toEqual([true, true, false, false]);
    closeTo(r.probabilities, [5 / 7, 2 / 7, 0, 0], 1e-15);
    closeTo(topKFilter([0.5, 0.2, 0.2, 0.1], 10).probabilities, [0.5, 0.2, 0.2, 0.1], 1e-15);
    expect(topKFilter([0.25, 0.75], 1).probabilities).toEqual([0, 1]);
    expect(problemOf(() => topKFilter([0.5, 0.5], 0))).toBe("invalid-dimension");
    expect(problemOf(() => topKFilter([0.5, 0.6], 1))).toBe("invalid-scale");
  });
});

describe("top-p", () => {
  it("keeps tokens until the mass reaches p, INCLUDING the token that crosses p", () => {
    const r = topPFilter([0.5, 0.3, 0.15, 0.05], 0.6);
    expect(r.kept).toEqual([true, true, false, false]); // 0.5 < 0.6, so 0.3 is added and crosses it
    expect(r.mass).toBeCloseTo(0.8, 15);
    closeTo(r.probabilities, [0.625, 0.375, 0, 0], 1e-15);
  });

  it("stops exactly at p, keeps everything at p = 1, and works on unsorted input", () => {
    expect(topPFilter([0.5, 0.3, 0.15, 0.05], 0.5).kept).toEqual([true, false, false, false]);
    expect(topPFilter([0.5, 0.3, 0.15, 0.05], 1).kept).toEqual([true, true, true, true]);
    expect(topPFilter([0.1, 0.6, 0.3], 0.7).kept).toEqual([false, true, true]);
    expect(topPFilter([0.9, 0.1], 0.01).kept).toEqual([true, false]); // always at least one token
    expect(problemOf(() => topPFilter([1], 0))).toBe("invalid-scale");
    expect(problemOf(() => topPFilter([1], 1.5))).toBe("invalid-scale");
  });

  it("combines with top-k as filters in sequence, then renormalises", () => {
    const choice = chooseNextToken([3, 2, 1, 0], [], { strategy: { kind: "sample", temperature: 1, topK: 3, topP: 0.8 } }, () => 0.999);
    expect(choice.kept.filter(Boolean).length).toBeLessThanOrEqual(3);
    expect(sum(choice.final)).toBeCloseTo(1, 12);
    expect(choice.final.every((p, i) => (choice.kept[i] ? p > 0 : p === 0))).toBe(true);
  });
});

describe("repetition penalty", () => {
  it("divides positive and multiplies negative logits of seen tokens, once each", () => {
    expect(applyRepetitionPenalty([2, -2, 1], [0, 1, 1], 2)).toEqual([1, -4, 1]);
    expect(applyRepetitionPenalty([2, -2, 1], [0, 1], 1)).toEqual([2, -2, 1]);
    const before = logitsToProbabilities([2, -2, 1]);
    const after = logitsToProbabilities(applyRepetitionPenalty([2, -2, 1], [0], 1.5));
    expect(after[0]).toBeLessThan(before[0] ?? 0);
    expect(problemOf(() => applyRepetitionPenalty([1], [0], 0))).toBe("invalid-scale");
    expect(problemOf(() => applyRepetitionPenalty([1], [3], 1.2))).toBe("shape-mismatch");
  });
});

describe("seeded sampling", () => {
  it("uses the inverse CDF and never returns a zero-probability token", () => {
    expect(sampleIndex([0.5, 0, 0.5], 0)).toBe(0);
    expect(sampleIndex([0.5, 0, 0.5], 0.49)).toBe(0);
    expect(sampleIndex([0.5, 0, 0.5], 0.5)).toBe(2);
    expect(sampleIndex([0.5, 0, 0.5, 0], 0.999999999)).toBe(2);
    expect(problemOf(() => sampleIndex([1], 1))).toBe("invalid-scale");
    expect(problemOf(() => sampleIndex([0.7, 0.7], 0.1))).toBe("invalid-scale");
  });

  it("is reproducible for a seed, and its frequencies match the probabilities", () => {
    const probs = [0.1, 0.6, 0.3];
    const draw = (seed: number) => {
      const random = seededRandom(seed);
      return Array.from({ length: 20_000 }, () => sampleIndex(probs, random()));
    };
    expect(draw(7).slice(0, 50)).toEqual(draw(7).slice(0, 50));
    const counts = draw(11).reduce((c, t) => c.map((v, i) => v + (i === t ? 1 : 0)), [0, 0, 0]);
    counts.forEach((c, i) => expect(Math.abs(c / 20_000 - (probs[i] ?? 0))).toBeLessThan(0.015));
  });
});

describe("KV cache", () => {
  it("creates, appends immutably and reports its length", () => {
    const empty = createKvCache(2);
    const one = appendToCache(empty, 0, [1, 2], [3, 4]);
    expect(cacheLength(empty)).toBe(0);
    expect(one.layers[0]?.keys).toEqual([[1, 2]]);
    expect(one.layers[1]?.keys).toEqual([]);
    expect(empty.layers[0]?.keys).toEqual([]);
    expect(problemOf(() => appendToCache(one, 0, [1], [1]))).toBe("shape-mismatch");
    expect(problemOf(() => appendToCache(one, 5, [1, 2], [3, 4]))).toBe("invalid-dimension");
    expect(problemOf(() => createKvCache(0))).toBe("invalid-dimension");
  });

  it("prefill fills every layer with the prompt's keys and values", () => {
    const { cache } = prefill(ids(["<bos>", "the", "cat"]), MODEL);
    expect(cache.layers).toHaveLength(2);
    expect(cacheLength(cache)).toBe(3);
    expect(cache.layers[1]?.values[0]).toHaveLength(8);
  });

  it("cached decoding reproduces the uncached forward pass at every position (Pre-LN and Post-LN)", () => {
    for (const model of [MODEL, buildModel("post")]) {
      const sequence = ids(["<bos>", "the", "cat", "sat", "on", "the", "mat"]);
      const full = decoderOnlyForward(sequence, model).logits;
      let { cache } = prefill(sequence.slice(0, 1), model);
      for (let p = 1; p < sequence.length; p++) {
        const step = decodeStep(sequence[p] ?? 0, cache, model);
        closeTo(step.logits, full[p] ?? []);
        expect(cacheLength(step.cache)).toBe(p + 1);
        expect(step.layers[0]?.heads[0]?.weights[0]).toHaveLength(p + 1); // the new query sees EVERY cached position
        cache = step.cache;
      }
    }
  });

  it("refuses a cache for a different model or an unknown token", () => {
    expect(problemOf(() => decodeStep(3, createKvCache(5), MODEL))).toBe("shape-mismatch");
    expect(problemOf(() => decodeStep(99, prefill([BOS], MODEL).cache, MODEL))).toBe("shape-mismatch");
  });
});

describe("generation", () => {
  const prompt = ids(["<bos>", "the", "cat"]);

  it("cached and uncached loops choose the same tokens with agreeing logits, greedy and sampled", () => {
    for (const decoding of [{ strategy: { kind: "greedy" } } as const, { strategy: { kind: "sample", temperature: 0.8, topK: 6, topP: 0.9 }, repetitionPenalty: 1.3 } as const]) {
      const a = generate(prompt, MODEL, { decoding, maxNewTokens: 8, seed: 3, cache: true });
      const b = generate(prompt, MODEL, { decoding, maxNewTokens: 8, seed: 3, cache: false });
      expect(a.generated).toEqual(b.generated);
      a.steps.forEach((s, i) => closeTo(s.choice.logits, b.steps[i]?.choice.logits ?? []));
      expect(a.steps.map((s) => s.cached)).toEqual(a.steps.map((s) => s.position));
    }
  });

  it("stops at maxNewTokens, at EOS (kept), or when the context is full", () => {
    const greedy = { strategy: { kind: "greedy" } } as const;
    const capped = generate(prompt, MODEL, { decoding: greedy, maxNewTokens: 4, seed: 0, cache: true });
    expect(capped.generated).toHaveLength(4);
    expect(capped.stopReason).toBe("max-tokens");
    const first = capped.generated[0] ?? 0;
    const eos = generate(prompt, MODEL, { decoding: greedy, maxNewTokens: 10, eosToken: first, seed: 0, cache: true });
    expect([eos.generated, eos.stopReason]).toEqual([[first], "eos"]);
    const full = generate(prompt, MODEL, { decoding: greedy, maxNewTokens: 100, seed: 0, cache: true });
    expect([prompt.length + full.generated.length, full.stopReason]).toEqual([MAX_CONTEXT, "context-full"]);
  });

  it("is deterministic for a seed and changes with it when sampling", () => {
    const decoding = { strategy: { kind: "sample", temperature: 1.5 } } as const;
    const run = (seed: number) => generate(prompt, MODEL, { decoding, maxNewTokens: 10, seed, eosToken: EOS, cache: true }).generated;
    expect(run(1)).toEqual(run(1));
    expect([2, 3, 4, 5].some((s) => JSON.stringify(run(s)) !== JSON.stringify(run(1)))).toBe(true);
  });

  it("refuses an empty prompt and a non-positive token budget", () => {
    expect(problemOf(() => generate([], MODEL, { decoding: { strategy: { kind: "greedy" } }, maxNewTokens: 1, seed: 0, cache: true }))).toBe("too-long");
    expect(problemOf(() => generate(prompt, MODEL, { decoding: { strategy: { kind: "greedy" } }, maxNewTokens: 0, seed: 0, cache: true }))).toBe("invalid-dimension");
  });
});

describe("cost and latency", () => {
  it("sizes the KV cache: LLaMA-2-7B at 4,096 tokens in fp16 is 2 GiB", () => {
    expect(kvCacheBytes({ layers: 32, kvHeads: 32, headDim: 128, tokens: 4096 })).toBe(2 * 1024 ** 3);
    expect(kvCacheBytes({ layers: 32, kvHeads: 8, headDim: 128, tokens: 4096 })).toBe(512 * 1024 ** 2); // grouped-query attention
    expect(kvCacheBytes({ layers: 1, kvHeads: 1, headDim: 1, tokens: 0 })).toBe(0);
    expect(problemOf(() => kvCacheBytes({ layers: 0, kvHeads: 1, headDim: 1, tokens: 1 }))).toBe("invalid-dimension");
  });

  it("counts a cached step as linear in the context and an uncached one as quadratic", () => {
    const cfg = { dModel: 8, dFf: 16, layers: 2, vocabSize: 12 };
    expect(stepMultiplications(1, cfg, true)).toBe(stepMultiplications(1, cfg, false));
    expect(stepMultiplications(10, cfg, true)).toBe(2 * (256 + 256 + 160) + 96);
    expect(stepMultiplications(10, cfg, false)).toBe(2 * (10 * 512 + 2 * 100 * 8) + 96);
    expect(stepMultiplications(20, cfg, true) - stepMultiplications(10, cfg, true)).toBe(2 * 2 * 10 * 8); // attention still grows
    expect(stepMultiplications(1, { ...cfg, kvDim: 4, ffnMatrices: 3 }, true)).toBe(2 * (2 * 64 + 2 * 8 * 4 + 3 * 8 * 16 + 2 * 8) + 96);
    const totals = generationMultiplications(16, 32, cfg);
    expect(totals.speedup).toBeGreaterThan(10);
  });

  it("derives TTFT, TPOT and throughput from token arrival times", () => {
    expect(latencyMetrics([200, 250, 300, 350])).toEqual({ ttftMs: 200, tpotMs: 50, totalMs: 350, tokensPerSecond: 4 / 0.35 });
    expect(latencyMetrics([120]).tpotMs).toBeNull();
    expect(problemOf(() => latencyMetrics([100, 90]))).toBe("invalid-scale");
    const times = illustrativeTimeline(100, 3, { prefillMsPerToken: 1, decodeMsPerStep: 20, decodeMsPerContextToken: 0.1 });
    closeTo(times, [120, 150.1, 180.3], 1e-9);
  });
});

describe("stabilization regressions (V1 review)", () => {
  const sample = (extra: Partial<{ topK: number; topP: number; temperature: number }> = {}): DecodingOptions["strategy"] => ({ kind: "sample", temperature: 1, ...extra });

  it("A: kept flags never mark a suppressed token, even when k exceeds the allowed tokens", () => {
    const c = chooseNextToken([5, 1, 2], [], { strategy: sample({ topK: 3 }), suppressTokens: [0] }, () => 0.5);
    expect(c.kept).toEqual([false, true, true]); // was [true, true, true]
    expect(c.stages.allowed).toEqual([false, true, true]);
    expect(c.stages.topK).toEqual([false, true, true]);
    expect(c.stages.topP).toBeNull();
    expect(topKFilter([0, 0.25, 0.75], 3).kept).toEqual([false, true, true]);
  });

  it("A: kept is the AND of every stage that ran, and only kept tokens carry probability", () => {
    const c = chooseNextToken([3, 2.5, 2, 1, 0], [], { strategy: sample({ topK: 3, topP: 0.5 }), suppressTokens: [1] }, () => 0.3);
    c.kept.forEach((k, i) => expect(k).toBe((c.stages.allowed[i] ?? false) && (c.stages.topK?.[i] ?? true) && (c.stages.topP?.[i] ?? true)));
    c.final.forEach((p, i) => expect(p > 0).toBe(c.kept[i]));
    expect(sum(c.final)).toBeCloseTo(1, 12);
  });

  it("B: top-p keeps at least one token for any p > 0, including p below the tolerance", () => {
    expect(topPFilter([0.6, 0.4], 1e-10).kept).toEqual([true, false]); // used to throw fully-masked
    expect(topPFilter([0.6, 0.4], Number.MIN_VALUE).kept).toEqual([true, false]);
    expect(topPFilter([0, 0.4, 0.6], 1).kept).toEqual([false, true, true]); // a zero-probability token is never kept
  });

  it("C: suppression is exact even when the suppressed token's logit underflows the others", () => {
    const c = chooseNextToken([1000, 0, 0], [], { strategy: sample(), suppressTokens: [0] }, () => 0.5); // used to throw
    expect(c.final).toEqual([0, 0.5, 0.5]);
    closeTo(allowedProbabilities([1000, 0, Math.log(3)], [false, true, true]), [0, 0.25, 0.75], 1e-15);
    // equal to "softmax, then renormalise" whenever that does not underflow
    const z = [1.5, -0.3, 2.2, 0.4];
    const allowed = [true, false, true, true];
    allowedProbabilities(z, allowed).forEach((p, i) => expect(p).toBeCloseTo(renormalise(logitsToProbabilities(z), allowed)[i] ?? 0, 14));
  });

  it("D: a fully suppressed vocabulary is refused with a clear reason, for greedy and sampling", () => {
    for (const strategy of [{ kind: "greedy" } as const, sample()]) {
      expect(problemOf(() => chooseNextToken([1, 2], [], { strategy, suppressTokens: [0, 1] }, () => 0.5))).toBe("fully-masked");
    }
    expect(() => suppressionMask(2, [0, 1])).toThrow(/Every token is suppressed/);
  });

  it("E: a temperature so small that z / T overflows is refused, not turned into an invalid distribution", () => {
    expect(problemOf(() => applyTemperature([1e308, 0], 0.5))).toBe("invalid-scale"); // used to return Infinity
    expect(problemOf(() => chooseNextToken([1e308, 0], [], { strategy: sample({ temperature: 0.5 }) }, () => 0.5))).toBe("invalid-scale");
    const tiny = chooseNextToken([2, 1], [], { strategy: sample({ temperature: 1e-300 }) }, () => 0.5); // finite: still a distribution
    expect(tiny.final).toEqual([1, 0]);
    const huge = chooseNextToken([2, 1, 0], [], { strategy: sample({ temperature: 1e300 }) }, () => 0.5);
    huge.final.forEach((p) => expect(p).toBeCloseTo(1 / 3, 12));
  });

  it("F: suppressed ids outside the vocabulary are refused", () => {
    expect(problemOf(() => chooseNextToken([2, 1], [], { strategy: { kind: "greedy" }, suppressTokens: [7] }, () => 0.5))).toBe("shape-mismatch");
    expect(problemOf(() => suppressionMask(3, [-1]))).toBe("shape-mismatch");
  });

  it("suppressed tokens are never drawn, whatever u is", () => {
    const options: DecodingOptions = { strategy: sample({ temperature: 2 }), suppressTokens: [0, 2] };
    for (let k = 0; k < 200; k++) expect([0, 2]).not.toContain(chooseNextToken([4, 1, 4, 0.5], [], options, () => k / 200).token);
  });

  it("G: with tied maxima, low temperature splits the mass between them rather than becoming one-hot", () => {
    const p = logitsToProbabilities(applyTemperature([3, 3, 0], 0.01));
    expect(p[0]).toBeCloseTo(0.5, 12);
    expect(p[1]).toBeCloseTo(0.5, 12);
    expect(greedyToken([3, 3, 0])).toBe(0); // greedy still picks one, by its tie rule
  });

  it("H: a cache whose layers hold different numbers of positions is refused, not decoded at a wrong position", () => {
    const { cache } = prefill(ids(["<bos>", "the", "cat"]), MODEL);
    const [first, second] = cache.layers;
    if (!first || !second) throw new Error("the model has two layers");
    const shortLayer = { layers: [first, { keys: second.keys.slice(0, 2), values: second.values.slice(0, 2) }] };
    expect(problemOf(() => decodeStep(3, shortLayer, MODEL))).toBe("shape-mismatch");
    const unevenRows = { layers: [{ keys: first.keys, values: first.values.slice(0, 2) }, second] };
    expect(problemOf(() => decodeStep(3, unevenRows, MODEL))).toBe("shape-mismatch");
    expect(decodeStep(3, cache, MODEL).logits).toHaveLength(12); // a consistent cache still decodes
  });

  it("top-p at exact boundaries: p = 1 keeps every non-zero token, and p equal to a cumulative sum stops there", () => {
    expect(topPFilter([0.5, 0.3, 0.2, 0], 1).kept).toEqual([true, true, true, false]);
    expect(topPFilter([0.5, 0.3, 0.2], 0.8).kept).toEqual([true, true, false]);
  });
});
