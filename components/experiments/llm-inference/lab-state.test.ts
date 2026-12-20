import { describe, expect, it } from "vitest";
import { MODEL, PROMPT } from "../../../content/llm-inference/example-data";
import { generate } from "../../../lib/inference/generate";
import { LI_EXPLORERS, liExplorerForHash } from "./explorers";
import {
  INITIAL_CACHE,
  INITIAL_FILTER,
  INITIAL_LOOP,
  INITIAL_PENALTY,
  INITIAL_PERFORMANCE,
  INITIAL_SOFTMAX,
  INITIAL_STRATEGY,
  cacheReducer,
  cacheView,
  filterReducer,
  filterView,
  loopReducer,
  loopView,
  penaltyReducer,
  penaltyView,
  performanceReducer,
  performanceView,
  softmaxReducer,
  softmaxView,
  strategyReducer,
  strategyView,
} from "./state";

const ok = <T,>(c: { ok: true; value: T } | { ok: false; message: string }): T => {
  if (!c.ok) throw new Error(c.message);
  return c.value;
};

describe("LLM Inference lab", () => {
  it("has seven explorers, found by hash, defaulting to the first", () => {
    expect(LI_EXPLORERS).toHaveLength(7);
    expect(liExplorerForHash("cache").id).toBe("cache");
    expect(liExplorerForHash("nope").id).toBe("softmax");
  });

  it("softmax: ignores half-typed numbers, accepts edits, and the +1000 preset gives the same distribution", () => {
    expect(softmaxReducer(INITIAL_SOFTMAX, { type: "edit", index: 0, raw: "-" })).toBe(INITIAL_SOFTMAX);
    expect(softmaxReducer(INITIAL_SOFTMAX, { type: "edit", index: 0, raw: "5000" }).logits[0]).toBe(2000); // clamped to the limit
    expect(softmaxReducer(INITIAL_SOFTMAX, { type: "temperature", value: 0 })).toBe(INITIAL_SOFTMAX);
    const edited = softmaxReducer(INITIAL_SOFTMAX, { type: "edit", index: 0, raw: "3.5" });
    expect([edited.logits[0], edited.preset]).toEqual([3.5, null]);
    const base = ok(softmaxView(INITIAL_SOFTMAX)).p1;
    const huge = ok(softmaxView(softmaxReducer(INITIAL_SOFTMAX, { type: "preset", id: "huge" }))).p1;
    huge.forEach((p, i) => expect(p).toBeCloseTo(base[i] ?? 0, 12));
    const cold = ok(softmaxView(softmaxReducer(INITIAL_SOFTMAX, { type: "temperature", value: 0.25 })));
    expect(cold.entropyT).toBeLessThan(cold.entropy1);
    expect(softmaxReducer(edited, { type: "reset" })).toBe(INITIAL_SOFTMAX);
  });

  it("strategies: greedy is seed-independent; sampling is reproducible per seed", () => {
    const a = ok(strategyView(INITIAL_STRATEGY));
    const b = ok(strategyView(strategyReducer(INITIAL_STRATEGY, { type: "reseed", delta: 1 })));
    expect(a.greedy.generated).toEqual(b.greedy.generated);
    expect(ok(strategyView(INITIAL_STRATEGY)).sampled.generated).toEqual(a.sampled.generated);
    expect(strategyReducer(INITIAL_STRATEGY, { type: "seed", raw: "12.5" })).toBe(INITIAL_STRATEGY);
    expect(strategyReducer(INITIAL_STRATEGY, { type: "seed", raw: "42" }).seed).toBe(42);
  });

  it("filters: top-k and top-p keep the right counts, renormalise, and the draw is a kept token", () => {
    const k3 = ok(filterView(filterReducer(INITIAL_FILTER, { type: "k", value: 3 })));
    expect(k3.kept.filter(Boolean).length).toBeLessThanOrEqual(3);
    expect(k3.final.reduce((s, p) => s + p, 0)).toBeCloseTo(1, 12);
    expect(k3.kept[k3.token]).toBe(true);
    const narrow = ok(filterView(filterReducer(INITIAL_FILTER, { type: "p", raw: "0.01" })));
    expect(narrow.kept.filter(Boolean)).toHaveLength(1);
    expect(filterReducer(INITIAL_FILTER, { type: "p", raw: "1.5" })).toBe(INITIAL_FILTER);
    expect(filterReducer(INITIAL_FILTER, { type: "u", raw: "1" })).toBe(INITIAL_FILTER);
  });

  it("penalty: seen tokens lose probability; θ = 1 changes nothing", () => {
    const v = ok(penaltyView(INITIAL_PENALTY));
    for (const id of v.history) if ((v.before[id] ?? 0) > 0) expect(v.after[id]).toBeLessThanOrEqual(v.before[id] ?? 0);
    const off = ok(penaltyView(penaltyReducer(INITIAL_PENALTY, { type: "penalty", value: 1 })));
    expect(off.penalised).toEqual(off.logits);
    expect(penaltyReducer(INITIAL_PENALTY, { type: "penalty", value: 7 })).toBe(INITIAL_PENALTY);
  });

  it("loop: steps are clamped, settings restart at step 0, EOS can be switched off", () => {
    const later = loopReducer(INITIAL_LOOP, { type: "step", value: 99 });
    expect(ok(loopView(later)).step).toBe(ok(loopView(later)).run.steps.length - 1);
    expect(loopReducer(later, { type: "max", raw: "4" }).step).toBe(0);
    expect(loopReducer(INITIAL_LOOP, { type: "max", raw: "0" })).toBe(INITIAL_LOOP);
    const noEos = ok(loopView(loopReducer(INITIAL_LOOP, { type: "eos", value: false })));
    expect(noEos.run.stopReason).not.toBe("eos");
  });

  it("cache: every decode step matches the uncached logits and widens attention by one", () => {
    const v = ok(cacheView(INITIAL_CACHE));
    expect(v.steps).toHaveLength(INITIAL_CACHE.newTokens - 1);
    v.steps.forEach((s, i) => {
      expect(s.maxDifference).toBeLessThan(1e-10);
      expect(s.keys).toHaveLength(PROMPT.length + i + 1);
      expect(s.weights[0]).toHaveLength(PROMPT.length + i + 1);
      expect(s.cachedMultiplications).toBeLessThanOrEqual(s.uncachedMultiplications);
    });
    expect(v.generated).toEqual(generate(PROMPT, MODEL, { decoding: { strategy: { kind: "greedy" }, repetitionPenalty: 5, suppressTokens: [0, 1] }, maxNewTokens: INITIAL_CACHE.newTokens, seed: 0, cache: false }).generated);
    expect(cacheReducer(INITIAL_CACHE, { type: "newTokens", raw: "13" })).toBe(INITIAL_CACHE);
  });

  it("performance: LLaMA 2 7B's cache is 0.5 MiB per token in fp16; GQA shrinks it; bad input is ignored", () => {
    const v = ok(performanceView(INITIAL_PERFORMANCE));
    expect(v.perToken).toBe(512 * 1024);
    expect(v.cacheBytes).toBe(512 * 1024 * (1024 + 256));
    expect(v.totals.speedup).toBeGreaterThan(1);
    const gqa = ok(performanceView(performanceReducer(INITIAL_PERFORMANCE, { type: "model", id: "llama70" })));
    expect(gqa.perToken).toBe(2 * 80 * 8 * 128 * 2);
    expect(performanceReducer(INITIAL_PERFORMANCE, { type: "field", field: "batch", raw: "0" })).toBe(INITIAL_PERFORMANCE);
    expect(performanceReducer(INITIAL_PERFORMANCE, { type: "timing", field: "decodeMsPerStep", raw: "abc" })).toBe(INITIAL_PERFORMANCE);
    expect(ok(performanceView(performanceReducer(INITIAL_PERFORMANCE, { type: "field", field: "newTokens", raw: "1" }))).metrics.tpotMs).toBeNull();
  });
});
