import { describe, expect, it } from "vitest";
import { TA_EXPLORERS, taExplorerForHash } from "./explorers";
import {
  INITIAL_CROSS,
  INITIAL_FAMILY,
  INITIAL_FORWARD,
  INITIAL_MASK,
  crossReducer,
  crossView,
  decoderView,
  encDecView,
  encoderView,
  familyReducer,
  familyView,
  forwardReducer,
  maskReducer,
  maskView,
  sequenceReducer,
} from "./state";

const ok = <T,>(v: { ok: true; value: T } | { ok: false; message: string }): T => {
  if (!v.ok) throw new Error(v.message);
  return v.value;
};

describe("Transformer Architectures lab", () => {
  it("routes six explorers", () => {
    expect(TA_EXPLORERS).toHaveLength(6);
    expect(taExplorerForHash("cross").id).toBe("cross");
  });

  it("explorer 1 reports real shapes for each family", () => {
    expect(ok(familyView(INITIAL_FAMILY)).at(-1)?.shape).toBe("[4 × 12]");
    expect(ok(familyView(familyReducer(INITIAL_FAMILY, { type: "family", family: "encoder-only" }))).at(-1)?.shape).toBe("[7 × 8]");
    expect(ok(familyView(familyReducer(INITIAL_FAMILY, { type: "family", family: "encoder-decoder" })))[2]?.note).toContain("[4 × 7]");
  });

  it("explorer 2: causal weights are 0 above the diagonal; bidirectional only blocks padding", () => {
    const causal = ok(maskView(INITIAL_MASK));
    causal.weights[0]?.forEach((row, i) => row.forEach((w, j) => j > i && expect(w).toBe(0)));
    const bi = ok(maskView(maskReducer(INITIAL_MASK, { type: "kind", kind: "bidirectional" })));
    expect(bi.weights[0]?.[0]?.[3]).toBeGreaterThan(0);
    for (const row of bi.weights[0] ?? []) expect(row[6]).toBe(0);
    const prefix = ok(maskView(maskReducer(INITIAL_MASK, { type: "kind", kind: "prefix" })));
    expect(prefix.allowed[0]?.[2]).toBe(true);
    expect(prefix.allowed[3]?.[4]).toBe(false);
  });

  it("explorer 3 handles different source and target lengths and blocks padded sources", () => {
    let state = crossReducer(INITIAL_CROSS, { type: "target", action: { type: "length", n: 2 } });
    const view = ok(crossView(state));
    expect(view.result.heads[0]?.weights).toHaveLength(2);
    expect(view.result.heads[0]?.weights[0]).toHaveLength(7);
    for (const row of view.result.heads[0]?.weights ?? []) expect(row[6]).toBe(0);
    state = crossReducer(state, { type: "source", action: { type: "toggleReal", index: 0 } });
    expect(ok(crossView(state)).result.heads[0]?.weights[0]?.[0]).toBe(0);
  });

  it("explorers 4–6 run the forward passes and give probabilities summing to 1", () => {
    expect(ok(encoderView(INITIAL_FORWARD)).output).toHaveLength(7);
    const dec = ok(decoderView(INITIAL_FORWARD));
    expect(dec.probabilities.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    const ed = ok(encDecView(forwardReducer(INITIAL_FORWARD, { type: "position", position: 1 })));
    expect(ed.position).toBe(1);
    expect(ed.run.logits).toHaveLength(4);
  });

  it("edits sequences safely: unknown ids and lengths are ignored, PAD marks padding", () => {
    const s = { tokens: [3, 4], real: [true, true] };
    expect(sequenceReducer(s, { type: "set", index: 0, token: 99 })).toBe(s);
    expect(sequenceReducer(s, { type: "set", index: 1, token: 0 }).real).toEqual([true, false]);
    expect(sequenceReducer(s, { type: "length", n: 9 })).toBe(s);
    expect(sequenceReducer(s, { type: "length", n: 3 }).real).toEqual([true, true, false]);
  });
});
