import { describe, expect, it } from "vitest";
import { COMPARE_PRESETS, LEARNED_TABLE_8, PROJECTION_PRESETS, SEQUENCE_X, syntheticMatrix } from "../../../content/experiments/multi-head-attention/presets";
import { MULTI_HEAD_CONFIG, MULTI_HEAD_WEIGHTS, MULTI_HEAD_X } from "../../../content/multi-head-attention/example-data";
import { multiHeadAttention, splitHeads } from "../../../lib/attention/multi-head";
import { linearProjection } from "../../../lib/attention/projection";
import { createPositionalEncodingMatrix } from "../../../lib/positional/sinusoidal";
import { compareReducer, compareView, INITIAL_COMPARE_STATE } from "./compare-state";
import { CONFIG_PRESETS, configReducer, configView, INITIAL_CONFIG_STATE } from "./config-state";
import { explorerForHash, MULTI_HEAD_EXPLORERS } from "./explorers";
import { headReducer, headView, INITIAL_HEAD_STATE, HEAD_PRESETS } from "./head-state";
import { INITIAL_OUTPUT_STATE, outputReducer, outputView } from "./output-state";
import { INITIAL_PIPELINE_STATE, PIPELINE_BIAS, PIPELINE_PRESETS, pipelineReducer, pipelineView } from "./pipeline-state";
import { INITIAL_PROJECTION_STATE, PROJECTION_TARGETS, projectionReducer, projectionView } from "./projection-state";

const ok = <T,>(view: { ok: true; value: T } | { ok: false; message: string }): T => {
  if (!view.ok) throw new Error(`Expected a result, got: ${view.message}`);
  return view.value;
};
const close = (a: readonly number[], b: readonly number[]) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i] ?? Number.NaN, 12));

describe("presets", () => {
  it("generates the same synthetic matrix for the same seed, from {−1, −½, 0, ½, 1}", () => {
    expect(syntheticMatrix(4, 5, 11)).toEqual(syntheticMatrix(4, 5, 11));
    expect(syntheticMatrix(4, 5, 11)).not.toEqual(syntheticMatrix(4, 5, 12));
    for (const value of syntheticMatrix(8, 8, 3).flat()) expect([-1, -0.5, 0, 0.5, 1]).toContain(value);
    for (const value of LEARNED_TABLE_8.flat()) expect(Math.abs(value)).toBeLessThanOrEqual(0.25);
  });

  it("starts the eight-token sequence with the lesson's three tokens", () => {
    expect(SEQUENCE_X.slice(0, 3)).toEqual(MULTI_HEAD_X);
    expect(SEQUENCE_X).toHaveLength(8);
  });

  it("only offers comparison presets with valid head counts", () => {
    for (const preset of COMPARE_PRESETS) expect(ok(compareView(compareReducer(INITIAL_COMPARE_STATE, { type: "loadPreset", id: preset.id }))).result.heads).toHaveLength(preset.heads);
  });
});

describe("explorer routing", () => {
  it("has six explorers with unique hashes and falls back to the first", () => {
    expect(MULTI_HEAD_EXPLORERS).toHaveLength(6);
    expect(MULTI_HEAD_EXPLORERS.map((e) => e.id).filter((id, i, all) => all.indexOf(id) !== i)).toEqual([]);
    expect(explorerForHash("pipeline").id).toBe("pipeline");
    expect(explorerForHash("nope").id).toBe(MULTI_HEAD_EXPLORERS[0]?.id);
  });
});

describe("explorer 1: configuration and shapes", () => {
  it("describes the lesson example with the library's counts", () => {
    const view = ok(configView(INITIAL_CONFIG_STATE));
    expect(view.config).toEqual({ dModel: 8, heads: 2, dK: 4, dV: 4 });
    expect(view.cost.totalMultiplications).toBe(912);
    expect(view.parameters.total).toBe(288);
    expect(view.memory.attentionValues).toBe(18);
    expect(view.buildable).toEqual({ ok: true });
    expect(view.standardWidths).toBe(true);
    expect(view.shapes.find((s) => s.id === "scores")?.sizes).toEqual([1, 2, 3, 3]);
    expect(view.shapes.find((s) => s.id === "out")?.sizes).toEqual([1, 3, 8]);
  });

  it("explains a head count that does not divide d_model", () => {
    const view = configView(configReducer(INITIAL_CONFIG_STATE, { type: "loadPreset", id: "invalid" }));
    expect(view.ok).toBe(false);
    if (!view.ok) expect(view.message).toMatch(/does not divide evenly into 3 heads/);
    // Explicit widths make the same d_model and h valid.
    const explicit = configReducer(configReducer(INITIAL_CONFIG_STATE, { type: "loadPreset", id: "invalid" }), { type: "setMode", mode: "explicit" });
    expect(ok(configView(explicit)).config).toEqual({ dModel: 10, heads: 3, dK: 4, dV: 4 });
  });

  it("counts full-size models but says when the browser library could not build them", () => {
    const gpt2 = ok(configView(configReducer(INITIAL_CONFIG_STATE, { type: "loadPreset", id: "gpt2" })));
    expect(gpt2.config.dK).toBe(64);
    expect(gpt2.parameters.total).toBe(4 * 768 * 768 + 4 * 768);
    expect(gpt2.buildable.ok).toBe(false);
    expect(gpt2.memory.bytesPerValue).toBe(2);
  });

  it("supports explicit d_k ≠ d_v with packed widths different from d_model", () => {
    const view = ok(configView(configReducer(INITIAL_CONFIG_STATE, { type: "loadPreset", id: "explicit" })));
    expect(view.shapes.find((s) => s.id === "qk")?.sizes).toEqual([2, 16, 96]);
    expect(view.shapes.find((s) => s.id === "concat")?.sizes).toEqual([2, 16, 144]);
    expect(view.standardWidths).toBe(false);
  });

  it("clamps, rounds and ignores unusable input", () => {
    expect(configReducer(INITIAL_CONFIG_STATE, { type: "setField", field: "heads", value: 0 }).heads).toBe(1);
    expect(configReducer(INITIAL_CONFIG_STATE, { type: "setField", field: "n", value: 2.6 }).n).toBe(3);
    expect(configReducer(INITIAL_CONFIG_STATE, { type: "setField", field: "n", value: Number.NaN })).toBe(INITIAL_CONFIG_STATE);
    for (const preset of CONFIG_PRESETS) expect(configReducer(INITIAL_CONFIG_STATE, { type: "loadPreset", id: preset.id }).preset).toBe(preset.id);
  });
});

describe("explorer 2: projections and splitting", () => {
  it("gives exactly the same head slices by the packed and the independent route, for every preset and projection", () => {
    for (const preset of PROJECTION_PRESETS) {
      for (const target of PROJECTION_TARGETS) {
        const state = projectionReducer(projectionReducer(INITIAL_PROJECTION_STATE, { type: "loadPreset", id: preset.id }), { type: "setTarget", target: target.value });
        const view = ok(projectionView(state));
        expect(view.largestDifference, `${preset.id} ${target.value}`).toBe(0);
        expect(view.split).toEqual(splitHeads(linearProjection(preset.x, preset[target.weight]), 2));
      }
    }
  });

  it("stays equivalent after editing a weight, and the running sum ends at the selected cell", () => {
    let state = projectionReducer(INITIAL_PROJECTION_STATE, { type: "editW", row: 2, column: 3, raw: "-1.5" });
    state = projectionReducer(state, { type: "selectCell", token: 2, column: 3 });
    const view = ok(projectionView(state));
    expect(view.weight[2]?.[3]).toBe(-1.5);
    expect(view.largestDifference).toBe(0);
    expect(view.cell).toMatchObject({ head: 1, headColumn: 1 });
    expect(view.cell.running.at(-1)).toBeCloseTo(view.cell.value, 12);
  });

  it("ignores half-typed numbers and keeps inputs immutable", () => {
    const before = JSON.stringify(INITIAL_PROJECTION_STATE);
    expect(projectionReducer(INITIAL_PROJECTION_STATE, { type: "editX", row: 0, column: 0, raw: "-" })).toBe(INITIAL_PROJECTION_STATE);
    projectionReducer(INITIAL_PROJECTION_STATE, { type: "editX", row: 0, column: 0, raw: "3" });
    expect(JSON.stringify(INITIAL_PROJECTION_STATE)).toBe(before);
  });
});

describe("explorer 3: one head step by step", () => {
  it("reproduces the lesson's head-2 scores for t₀ and every stage of the working", () => {
    const view = ok(headView(INITIAL_HEAD_STATE));
    expect(view.head.scores[0]).toEqual([2, 1, 1]);
    expect(view.scoreTerms.map((terms) => terms.reduce((a, b) => a + b, 0))).toEqual([2, 1, 1]);
    expect(view.head.scale).toBe(0.5);
    expect(view.softmax?.weights.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    close(view.softmax?.weights ?? [], view.head.weights[0] ?? []);
    const summed = view.contributions.reduce((acc, row) => acc.map((v, c) => v + (row[c] ?? 0)));
    close(summed, view.head.output[0] ?? []);
  });

  it("blocks future keys with a causal mask", () => {
    const view = ok(headView(headReducer(INITIAL_HEAD_STATE, { type: "loadPreset", id: "causal" })));
    expect(view.head.weights[3]?.slice(4)).toEqual([0, 0]);
    expect(view.head.maskedScores[3]?.[5]).toBe(-Infinity);
  });

  it("follows the library's policy for a fully masked row: no softmax, zero weights, zero output, flagged in every head", () => {
    const view = ok(headView(headReducer(INITIAL_HEAD_STATE, { type: "loadPreset", id: "fully-masked" })));
    expect(view.fullyMasked).toBe(true);
    expect(view.softmax).toBeNull();
    expect(view.head.weights[0]).toEqual([0, 0, 0, 0]);
    expect(view.head.output[0]).toEqual([0, 0, 0, 0]);
    for (const head of view.result.heads) expect(head.fullyMaskedRows[0]).toBe(true);
    expect(view.result.fullyMaskedRows).toEqual([true, false, false, false]);
  });

  it("keeps selections valid when the sequence or head count shrinks", () => {
    let state = headReducer(INITIAL_HEAD_STATE, { type: "loadPreset", id: "causal" });
    state = headReducer(state, { type: "selectHead", head: 3 });
    state = headReducer(headReducer(state, { type: "setHeads", heads: 2 }), { type: "setLength", n: 2 });
    expect(state).toMatchObject({ head: 1, query: 1 });
    expect(state.padding).toHaveLength(2);
    expect(ok(headView(state)).result.heads).toHaveLength(2);
    for (const preset of HEAD_PRESETS) expect(headView(headReducer(state, { type: "loadPreset", id: preset.id })).ok).toBe(true);
  });
});

describe("explorer 4: comparing heads", () => {
  it("measures entropy within [0, log₂ allowed keys] and differences that are 0 on the diagonal and symmetric", () => {
    const view = ok(compareView(compareReducer(INITIAL_COMPARE_STATE, { type: "loadPreset", id: "eight-tokens" })));
    view.entropy.forEach((rows) => rows.forEach((e, i) => expect(e).toBeLessThanOrEqual((view.maxEntropy[i] ?? 0) + 1e-12)));
    view.meanDifference.forEach((row, a) => row.forEach((d, b) => expect(d).toBeCloseTo(view.meanDifference[b]?.[a] ?? Number.NaN, 12)));
    view.meanDifference.forEach((row, a) => expect(row[a]).toBe(0));
  });

  it("shows the lesson's two heads attending differently", () => {
    const view = ok(compareView(INITIAL_COMPARE_STATE));
    expect(view.meanDifference[0]?.[1]).toBeGreaterThan(0.1);
    expect(view.topKey[0]).not.toEqual(view.topKey[1]);
  });

  it("with a causal mask, t₀ has one allowed key and zero entropy in every head", () => {
    const view = ok(compareView(compareReducer(INITIAL_COMPARE_STATE, { type: "setCausal", causal: true })));
    expect(view.maxEntropy[0]).toBe(0);
    for (const rows of view.entropy) expect(rows[0]).toBe(0);
  });
});

describe("explorer 5: concatenation and W^O", () => {
  it("splits each output feature exactly into one contribution per head (plus the bias)", () => {
    for (const preset of ["identity", "mix", "bias"]) {
      let state = outputReducer(INITIAL_OUTPUT_STATE, { type: "loadPreset", id: preset });
      for (let token = 0; token < 3; token++) {
        for (let feature = 0; feature < 4; feature++) {
          state = outputReducer(state, { type: "selectCell", token, feature });
          const view = ok(outputView(state));
          expect(view.perHead.reduce((a, b) => a + b, 0) + view.bias).toBeCloseTo(view.result.output[token]?.[feature] ?? Number.NaN, 12);
          expect(view.byFeature[feature]).toEqual(view.perHead);
        }
      }
    }
  });

  it("with W^O = I the output is the concatenation itself", () => {
    const view = ok(outputView(outputReducer(INITIAL_OUTPUT_STATE, { type: "loadPreset", id: "identity" })));
    expect(view.result.output).toEqual(view.result.concatenated);
  });

  it("gives a fully masked query the output b_O exactly", () => {
    let state = outputReducer(INITIAL_OUTPUT_STATE, { type: "loadPreset", id: "bias" });
    state = outputReducer(state, { type: "setMask", mask: "first-masked" });
    const view = ok(outputView(state));
    expect(view.result.concatenated[0]).toEqual([0, 0, 0, 0]);
    expect(view.result.output[0]).toEqual(state.bo);
    const noBias = ok(outputView(outputReducer(state, { type: "setBias", useBias: false })));
    expect(noBias.result.output[0]).toEqual([0, 0, 0, 0]);
  });

  it("concatenation keeps both heads (width h·d_v) while an average would mix them into d_v numbers", () => {
    const view = ok(outputView(INITIAL_OUTPUT_STATE));
    expect(view.result.concatenated[0]).toHaveLength(4);
    expect(view.average[0]).toHaveLength(2);
    const [h1, h2] = view.result.heads.map((head) => head.output[1] ?? []);
    close(view.average[1] ?? [], (h1 ?? []).map((v, c) => (v + (h2?.[c] ?? 0)) / 2));
  });

  it("refuses nothing it cannot read: half-typed bias entries are ignored", () => {
    expect(outputReducer(INITIAL_OUTPUT_STATE, { type: "editBias", index: 0, raw: "." })).toBe(INITIAL_OUTPUT_STATE);
    expect(outputReducer(INITIAL_OUTPUT_STATE, { type: "editBias", index: 0, raw: "0.25" }).bo[0]).toBe(0.25);
  });
});

describe("explorer 6: the complete layer", () => {
  it("reproduces the Learn lesson exactly with the lesson preset", () => {
    const view = ok(pipelineView(INITIAL_PIPELINE_STATE));
    const lesson = multiHeadAttention(MULTI_HEAD_X, MULTI_HEAD_WEIGHTS, MULTI_HEAD_CONFIG);
    expect(view.result.output).toEqual(lesson.output);
    expect(view.parameters.total).toBe(4 * 64);
    expect(view.cost.totalMultiplications).toBe(912);
  });

  it("adds sinusoidal positions once, to X, before the projections", () => {
    const state = pipelineReducer(INITIAL_PIPELINE_STATE, { type: "setPosition", position: "sinusoidal" });
    const view = ok(pipelineView(state));
    const p = createPositionalEncodingMatrix(3, 8);
    view.result.input.forEach((row, i) => close(row, (MULTI_HEAD_X[i] ?? []).map((v, c) => v + (p[i]?.[c] ?? 0))));
    expect(view.result.heads.every((head) => head.rotatedQuery === null)).toBe(true);
  });

  it("applies RoPE to each head's Q and K after the split and never to V", () => {
    const view = ok(pipelineView(pipelineReducer(INITIAL_PIPELINE_STATE, { type: "loadPreset", id: "decoder" })));
    expect(view.result.input).toEqual(SEQUENCE_X.slice(0, 6));
    for (const head of view.result.heads) {
      expect(head.rotatedQuery).not.toBeNull();
      expect(head.rotatedQuery?.[0]).toEqual(head.query[0]); // position 0: rotation by 0
      expect(head.rotatedQuery?.[3]).not.toEqual(head.query[3]);
    }
    const values = splitHeads(view.result.projected.value, 4);
    view.result.heads.forEach((head, h) => expect(head.value).toEqual(values[h]));
  });

  it("explains why RoPE needs an even d_k", () => {
    const view = pipelineView(pipelineReducer(INITIAL_PIPELINE_STATE, { type: "loadPreset", id: "rope-odd" }));
    expect(view.ok).toBe(false);
    if (!view.ok) expect(view.message).toMatch(/must be even/);
  });

  it("adds b_O only when switched on, and counts it", () => {
    const on = ok(pipelineView(pipelineReducer(INITIAL_PIPELINE_STATE, { type: "setBias", useBias: true })));
    const off = ok(pipelineView(INITIAL_PIPELINE_STATE));
    on.result.output.forEach((row, i) => close(row, (off.result.output[i] ?? []).map((v, c) => v + (PIPELINE_BIAS[c] ?? 0))));
    expect(on.biasValues).toBe(8);
  });

  it("keeps the configuration when the inspected stage or head changes, and keeps the stage when settings change", () => {
    let state = pipelineReducer(INITIAL_PIPELINE_STATE, { type: "loadPreset", id: "decoder" });
    state = pipelineReducer(pipelineReducer(state, { type: "inspect", stage: "weights" }), { type: "inspectHead", head: 3 });
    expect(state).toMatchObject({ heads: 4, position: "rope", mask: "causal", stage: "weights", inspectHead: 3 });
    state = pipelineReducer(state, { type: "setHeads", heads: 2 });
    expect(state).toMatchObject({ stage: "weights", inspectHead: 1, position: "rope" });
    state = pipelineReducer(state, { type: "editX", row: 0, column: 0, raw: "2" });
    state = pipelineReducer(pipelineReducer(state, { type: "setLength", n: 2 }), { type: "setLength", n: 6 });
    expect(state.x[0]?.[0]).toBe(2);
    for (const preset of PIPELINE_PRESETS) expect(pipelineReducer(state, { type: "loadPreset", id: preset.id }).x[0]?.[0]).toBe(2);
    expect(pipelineReducer(state, { type: "resetEmbeddings" }).x).toEqual(SEQUENCE_X);
  });
});
