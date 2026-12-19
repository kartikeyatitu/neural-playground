import { describe, expect, it } from "vitest";
import { MASK_PRESETS, PIPELINE_PRESETS, PROJECTION_PRESETS, SCORES_PRESETS, SEQUENCE_WEIGHTS, SEQUENCE_X, SOFTMAX_PRESETS, VALUES_PRESETS } from "../../../content/experiments/self-attention/presets";
import { EXAMPLE_WEIGHTS, EXAMPLE_X } from "../../../content/self-attention/example-data";
import { createPositionalEncodingMatrix } from "../../../lib/positional/sinusoidal";
import { applyRoPE } from "../../../lib/positional/rope";
import { createQueryKeyValue } from "../../../lib/attention/projection";
import { scaledDotProductAttention } from "../../../lib/attention/scaled-dot-product";
import { selfAttention } from "../../../lib/attention/self-attention";
import { softmax } from "../../../lib/attention/softmax";
import { EXPLORERS, explorerForHash } from "./explorers";
import { HEATMAP_DEFAULTS } from "./test-fixtures";
import { INITIAL_HEATMAP_STATE, heatmapReducer, heatmapView } from "./heatmap-state";
import { INITIAL_MASK_STATE, maskReducer, maskView } from "./mask-state";
import { clampIndex, compute, editCell, ranking, resizeMatrix, tokenLabels } from "./matrix-edit";
import { INITIAL_PIPELINE_STATE, pipelineReducer, pipelineView, positionOption } from "./pipeline-state";
import { INITIAL_PROJECTION_STATE, projectionReducer, projectionView, sizesOf } from "./projection-state";
import { INITIAL_SCORES_STATE, scoresReducer, scoresView } from "./scores-state";
import { INITIAL_SOFTMAX_STATE, softmaxReducer, softmaxView } from "./softmax-state";

/** The value inside a Computed result, failing the test if the calculation reported an error. */
function ok<T>(result: { ok: true; value: T } | { ok: false; message: string }): T {
  if (!result.ok) throw new Error(`expected a result, got: ${result.message}`);
  return result.value;
}
const sum = (values: readonly number[]) => values.reduce((s, v) => s + v, 0);

describe("explorers and hash navigation", () => {
  it("lists the six explorers in teaching order, with the anchors the lesson links to", () => {
    expect(EXPLORERS.map((e) => e.id)).toEqual(["projections", "scores", "softmax", "heatmap", "masks", "pipeline"]);
  });

  it("selects the explorer named by the hash, and the first for an empty or unknown hash", () => {
    expect(explorerForHash("masks").id).toBe("masks");
    expect(explorerForHash("").id).toBe("projections");
    expect(explorerForHash("masking").id).toBe("projections");
  });
});

describe("matrix-edit helpers", () => {
  it("edits one cell, ignores half-typed text and unchanged values, and clamps to the limit", () => {
    const m = [
      [1, 2],
      [3, 4],
    ];
    expect(editCell(m, 1, 0, "−5")).toEqual([
      [1, 2],
      [-5, 4],
    ]);
    expect(editCell(m, 0, 0, "-")).toBeNull();
    expect(editCell(m, 0, 0, "1")).toBeNull();
    expect(editCell(m, 0, 0, "500")?.[0]?.[0]).toBe(9.99);
    expect(editCell(m, 5, 0, "1")).toBeNull();
    expect(m).toEqual([
      [1, 2],
      [3, 4],
    ]);
  });

  it("resizes keeping existing values", () => {
    expect(resizeMatrix([[1, 2]], 2, 3)).toEqual([
      [1, 2, 0],
      [0, 0, 0],
    ]);
  });

  it("labels tokens like the lesson, ranks values and clamps indices", () => {
    expect(tokenLabels(3)).toEqual(["t₀", "t₁", "t₂"]);
    expect(tokenLabels(11)[10]).toBe("t₁₀");
    expect(ranking([1, 3, 2, 3])).toEqual([1, 3, 2, 0]);
    expect(clampIndex(9, 3)).toBe(2);
    expect(clampIndex(-1, 3)).toBe(0);
  });

  it("turns library errors into messages but lets real bugs through", () => {
    expect(compute(() => createQueryKeyValue([[1, 2]], { wq: [[1]], wk: [[1]], wv: [[1]] }))).toMatchObject({ ok: false });
    expect(() =>
      compute(() => {
        throw new TypeError("bug");
      }),
    ).toThrow("bug");
  });
});

describe("Explorer 1: projections", () => {
  it("starts on the lesson example and matches createQueryKeyValue", () => {
    expect(INITIAL_PROJECTION_STATE.preset).toBe("lesson");
    const view = ok(projectionView(INITIAL_PROJECTION_STATE));
    expect(view.qkv).toEqual(createQueryKeyValue(EXAMPLE_X, EXAMPLE_WEIGHTS));
    expect(sizesOf(INITIAL_PROJECTION_STATE)).toEqual({ n: 3, dModel: 3, dK: 4, dV: 2 });
  });

  it("works out the selected cell from an input row and a weight column, with the library's total", () => {
    const view = ok(projectionView(projectionReducer(INITIAL_PROJECTION_STATE, { type: "select", target: "query", row: 1, column: 2 })));
    expect(view.working).toMatchObject({ inputRow: [0, 2, 0], weightColumn: [1, 1, 0], bias: null, result: 2 });
  });

  it("recalculates after an edit and clears the preset", () => {
    const edited = projectionReducer(INITIAL_PROJECTION_STATE, { type: "setCell", matrix: "x", row: 0, column: 0, raw: "2" });
    expect(edited.preset).toBeNull();
    expect(ok(projectionView(edited)).qkv.query[0]).toEqual(createQueryKeyValue(edited.x, { wq: edited.wq, wk: edited.wk, wv: edited.wv }).query[0]);
  });

  it("adds biases only when they are switched on", () => {
    const withBias = projectionReducer(projectionReducer(INITIAL_PROJECTION_STATE, { type: "toggleBias" }), { type: "setBias", vector: "bq", index: 0, raw: "1" });
    expect(ok(projectionView(withBias)).qkv.query[0]?.[0]).toBe((ok(projectionView(INITIAL_PROJECTION_STATE)).qkv.query[0]?.[0] ?? 0) + 1);
    expect(projectionReducer(INITIAL_PROJECTION_STATE, { type: "setBias", vector: "bq", index: 0, raw: "1" })).toBe(INITIAL_PROJECTION_STATE);
  });

  it("resizes every matrix consistently, keeping Q/K and V widths independent", () => {
    const resized = projectionReducer(INITIAL_PROJECTION_STATE, { type: "setSize", n: 4, dModel: 2, dK: 1, dV: 3 });
    expect(sizesOf(resized)).toEqual({ n: 4, dModel: 2, dK: 1, dV: 3 });
    const view = ok(projectionView(resized));
    expect([view.qkv.query[0]?.length, view.qkv.key[0]?.length, view.qkv.value[0]?.length]).toEqual([1, 1, 3]);
    expect(resized.column).toBe(0); // clamped to the new d_k
    expect(projectionReducer(INITIAL_PROJECTION_STATE, { type: "setSize", dK: 9 })).toBe(INITIAL_PROJECTION_STATE);
  });

  it("ignores selections outside the matrices and resets to the lesson example", () => {
    expect(projectionReducer(INITIAL_PROJECTION_STATE, { type: "select", target: "value", row: 0, column: 3 })).toBe(INITIAL_PROJECTION_STATE);
    const changed = projectionReducer(INITIAL_PROJECTION_STATE, { type: "loadPreset", id: "identity" });
    expect(projectionReducer(changed, { type: "reset" })).toEqual(INITIAL_PROJECTION_STATE);
  });

  it("loads every preset and computes it", () => {
    for (const preset of PROJECTION_PRESETS) {
      const state = projectionReducer(INITIAL_PROJECTION_STATE, { type: "loadPreset", id: preset.id });
      expect(state.preset).toBe(preset.id);
      expect(projectionView(state).ok).toBe(true);
    }
  });
});

describe("Explorer 2: scores", () => {
  it("shows Kᵀ and S = QKᵀ for the lesson, not symmetric", () => {
    const view = ok(scoresView(INITIAL_SCORES_STATE));
    expect(view.scores).toEqual([
      [0, 4, 3],
      [4, 0, 2],
      [3, 4, 5],
    ]);
    expect(view.keyTransposed).toHaveLength(4);
    expect(view.symmetric).toBe(false);
    expect(view.asymmetricPair).toEqual({ i: 1, j: 2 });
  });

  it("is symmetric only when keys equal queries", () => {
    expect(ok(scoresView(scoresReducer(INITIAL_SCORES_STATE, { type: "loadPreset", id: "keys-equal-queries" }))).symmetric).toBe(true);
  });

  it("explains the selected cell with the library's score", () => {
    const state = scoresReducer(INITIAL_SCORES_STATE, { type: "select", row: 2, column: 1 });
    expect(ok(scoresView(state)).working).toEqual({ query: [0, 0, 2, 1], key: [2, 0, 2, 0], score: 4 });
  });

  it("supports different numbers of queries and keys, and reports no symmetry for a non-square S", () => {
    const view = ok(scoresView(scoresReducer(INITIAL_SCORES_STATE, { type: "loadPreset", id: "cross-shape" })));
    expect([view.scores.length, view.scores[0]?.length]).toEqual([2, 4]);
    expect(view.symmetric).toBeNull();
  });

  it("resizes, edits and resets", () => {
    const resized = scoresReducer(INITIAL_SCORES_STATE, { type: "setSize", queries: 2, keys: 5, dK: 2 });
    expect([resized.query.length, resized.key.length, resized.query[0]?.length]).toEqual([2, 5, 2]);
    const edited = scoresReducer(resized, { type: "setCell", matrix: "key", row: 4, column: 1, raw: "3" });
    expect(ok(scoresView(edited)).scores[0]?.[4]).toBe((edited.query[0]?.[1] ?? 0) * 3);
    expect(scoresReducer(edited, { type: "reset" })).toEqual(INITIAL_SCORES_STATE);
    expect(scoresReducer(INITIAL_SCORES_STATE, { type: "select", row: 0, column: 7 })).toBe(INITIAL_SCORES_STATE);
    for (const preset of SCORES_PRESETS) expect(scoresView(scoresReducer(INITIAL_SCORES_STATE, { type: "loadPreset", id: preset.id })).ok).toBe(true);
  });
});

describe("Explorer 3: scaling and softmax", () => {
  it("scales by 1/√dₖ and normalizes each row, matching the lesson", () => {
    const view = ok(softmaxView(INITIAL_SOFTMAX_STATE));
    expect(view.scale).toBe(0.5);
    expect(view.scaled[0]).toEqual([0, 2, 1.5]);
    view.weights.forEach((row) => expect(sum(row)).toBeCloseTo(1, 12));
    expect(view.working.weights).toEqual(view.weights[0]);
    expect(view.working.max).toBe(2);
  });

  it("keeps the order of the keys but changes the sharpness", () => {
    const view = ok(softmaxView(INITIAL_SOFTMAX_STATE));
    expect(view.orderKept).toBe(true);
    expect(view.order).toEqual([1, 2, 0]);
    expect(Math.max(...(view.unscaledWeights[0] ?? []))).toBeGreaterThan(Math.max(...(view.weights[0] ?? [])));
  });

  it("stays finite for very large scores while naive exponentials overflow", () => {
    const view = ok(softmaxView(softmaxReducer(INITIAL_SOFTMAX_STATE, { type: "loadPreset", id: "large" })));
    expect(view.naiveExponentials.every((e) => e === Infinity)).toBe(true);
    expect(view.working.weights.every(Number.isFinite)).toBe(true);
    expect(view.working.weights[0]).toBeCloseTo(softmax([1000, 999, 998])[0] ?? 0, 12);
  });

  it("supports a custom multiplier, snapped to the slider's steps and range", () => {
    const custom = softmaxReducer(INITIAL_SOFTMAX_STATE, { type: "setCustom", value: 1.03 });
    expect(custom).toMatchObject({ scaleMode: "custom", custom: 1.05 });
    expect(ok(softmaxView(custom)).scale).toBe(1.05);
    expect(softmaxReducer(INITIAL_SOFTMAX_STATE, { type: "setCustom", value: 99 }).custom).toBe(3);
    expect(softmaxReducer(INITIAL_SOFTMAX_STATE, { type: "setCustom", value: Number.NaN })).toBe(INITIAL_SOFTMAX_STATE);
  });

  it("rejects dₖ values that are not offered, edits large scores, selects rows and resets", () => {
    expect(softmaxReducer(INITIAL_SOFTMAX_STATE, { type: "setDK", dK: 3 })).toBe(INITIAL_SOFTMAX_STATE);
    const edited = softmaxReducer(INITIAL_SOFTMAX_STATE, { type: "setScore", row: 0, column: 0, raw: "2000" });
    expect(edited.scores[0]?.[0]).toBe(2000);
    expect(softmaxReducer(edited, { type: "selectRow", row: 2 }).row).toBe(2);
    expect(softmaxReducer(edited, { type: "selectRow", row: 9 })).toBe(edited);
    expect(softmaxReducer(edited, { type: "reset" })).toEqual(INITIAL_SOFTMAX_STATE);
    for (const preset of SOFTMAX_PRESETS) expect(softmaxView(softmaxReducer(INITIAL_SOFTMAX_STATE, { type: "loadPreset", id: preset.id })).ok).toBe(true);
  });
});

describe("Explorer 4: heatmap and weighted output", () => {
  it("matches scaled dot-product attention on the lesson's Q, K and V", () => {
    const view = ok(heatmapView(INITIAL_HEATMAP_STATE));
    expect(view.result.output).toEqual(scaledDotProductAttention(HEATMAP_DEFAULTS.query, HEATMAP_DEFAULTS.key, HEATMAP_DEFAULTS.value).output);
  });

  it("shows contributions that add up to the selected output, inside the values' range", () => {
    const view = ok(heatmapView(heatmapReducer(INITIAL_HEATMAP_STATE, { type: "selectRow", row: 1 })));
    const output = view.result.output[1] ?? [];
    output.forEach((value, c) => expect(sum(view.contributions.map((row) => row[c] ?? 0))).toBeCloseTo(value, 12));
    expect(view.bounds.every((b) => b.inside)).toBe(true);
  });

  it("changes the output when values or sharpness change", () => {
    const base = ok(heatmapView(INITIAL_HEATMAP_STATE)).result.output[0];
    const editedV = ok(heatmapView(heatmapReducer(INITIAL_HEATMAP_STATE, { type: "setValue", row: 1, column: 0, raw: "-4" }))).result.output[0];
    const sharper = ok(heatmapView(heatmapReducer(INITIAL_HEATMAP_STATE, { type: "setSharpness", value: 4 }))).result;
    expect(editedV).not.toEqual(base);
    expect(sharper.output[0]).not.toEqual(base);
    expect(Math.max(...(sharper.weights[0] ?? []))).toBeGreaterThan(Math.max(...(ok(heatmapView(INITIAL_HEATMAP_STATE)).result.weights[0] ?? [])));
  });

  it("with one-hot values, every output row equals that query's weights", () => {
    const view = ok(heatmapView(heatmapReducer(INITIAL_HEATMAP_STATE, { type: "loadPreset", id: "one-hot" })));
    view.result.output.forEach((row, i) => row.forEach((value, j) => expect(value).toBeCloseTo(view.result.weights[i]?.[j] ?? Number.NaN, 12)));
  });

  it("changes dᵥ, rejects invalid actions and resets", () => {
    const wider = heatmapReducer(INITIAL_HEATMAP_STATE, { type: "setWidth", dV: 4 });
    expect(ok(heatmapView(wider)).result.output[0]).toHaveLength(4);
    expect(heatmapReducer(INITIAL_HEATMAP_STATE, { type: "setSharpness", value: 3 })).toBe(INITIAL_HEATMAP_STATE);
    expect(heatmapReducer(INITIAL_HEATMAP_STATE, { type: "selectRow", row: 3 })).toBe(INITIAL_HEATMAP_STATE);
    expect(heatmapReducer(wider, { type: "reset" })).toEqual(INITIAL_HEATMAP_STATE);
    for (const preset of VALUES_PRESETS) expect(heatmapView(heatmapReducer(INITIAL_HEATMAP_STATE, { type: "loadPreset", id: preset.id })).ok).toBe(true);
  });
});

describe("Explorer 5: masks", () => {
  it("starts causal and blocks every future key", () => {
    const view = ok(maskView(INITIAL_MASK_STATE));
    expect(view.applied).toEqual(view.causalOnly);
    view.applied.forEach((row, i) => row.forEach((ok, j) => expect(ok).toBe(j <= i)));
    expect(view.allowedKeys).toEqual([0, 1]); // row 1 sees keys 0 and 1
  });

  it("shows the four masks separately and combines causal and padding with AND", () => {
    const state = maskReducer(maskReducer(INITIAL_MASK_STATE, { type: "setLength", n: 4 }), { type: "togglePadding", index: 3 });
    const view = ok(maskView(state));
    expect(view.unmasked.flat().every(Boolean)).toBe(true);
    expect(view.paddingOnly.every((row) => row[3] === false)).toBe(true);
    view.applied.forEach((row, i) => row.forEach((ok, j) => expect(ok).toBe((view.causalOnly[i]?.[j] ?? false) && (view.paddingOnly[i]?.[j] ?? false))));
    expect(view.masked.weights.every((row) => row[3] === 0)).toBe(true);
  });

  it("produces a flagged, zero fully masked row for left padding with a causal mask", () => {
    const view = ok(maskView(maskReducer(INITIAL_MASK_STATE, { type: "loadPreset", id: "left-padded-causal" })));
    expect(view.masked.fullyMaskedRows).toEqual([true, false, false, false]);
    expect(view.masked.weights[0]).toEqual([0, 0, 0, 0]);
    expect(view.masked.output[0]).toEqual([0, 0]);
    expect(view.masked.weights.flat().every(Number.isFinite)).toBe(true);
  });

  it("matches selfAttention with the same options, and the unmasked result for comparison", () => {
    const view = ok(maskView(INITIAL_MASK_STATE));
    const x = SEQUENCE_X.slice(0, INITIAL_MASK_STATE.n);
    expect(view.masked.output).toEqual(selfAttention(x, SEQUENCE_WEIGHTS, { causal: true }).output);
    expect(view.unmaskedResult.output).toEqual(selfAttention(x, SEQUENCE_WEIGHTS).output);
  });

  it("accepts lengths 1 to 8 only, keeps padding the right length, and resets", () => {
    const one = maskReducer(INITIAL_MASK_STATE, { type: "setLength", n: 1 });
    expect(one).toMatchObject({ n: 1, padding: [true], row: 0 });
    expect(ok(maskView(one)).masked.weights).toEqual([[1]]);
    const eight = maskReducer(one, { type: "setLength", n: 8 });
    expect(eight.padding).toHaveLength(8);
    expect(ok(maskView(eight)).applied).toHaveLength(8);
    expect(maskReducer(INITIAL_MASK_STATE, { type: "setLength", n: 9 })).toBe(INITIAL_MASK_STATE);
    expect(maskReducer(INITIAL_MASK_STATE, { type: "setLength", n: 0 })).toBe(INITIAL_MASK_STATE);
    expect(maskReducer(eight, { type: "reset" })).toEqual(INITIAL_MASK_STATE);
    for (const preset of MASK_PRESETS) expect(maskView(maskReducer(INITIAL_MASK_STATE, { type: "loadPreset", id: preset.id })).ok).toBe(true);
  });
});

describe("Explorer 6: pipeline", () => {
  it("reproduces the lesson's numbers for the lesson preset", () => {
    const view = ok(pipelineView(INITIAL_PIPELINE_STATE));
    expect(view.output).toEqual(selfAttention(EXAMPLE_X, EXAMPLE_WEIGHTS).output);
    expect(view.positions).toBeNull();
  });

  it("adds learned or sinusoidal positions to X once, before the projections, and never rotates", () => {
    const sinusoidal = ok(pipelineView(pipelineReducer(INITIAL_PIPELINE_STATE, { type: "setPosition", position: "sinusoidal" })));
    const p = createPositionalEncodingMatrix(3, 3);
    sinusoidal.input.forEach((row, i) => row.forEach((value, j) => expect(value).toBe((EXAMPLE_X[i]?.[j] ?? 0) + (p[i]?.[j] ?? 0))));
    expect(sinusoidal.rotatedQuery).toBeNull();
    expect(sinusoidal.query).toEqual(createQueryKeyValue(sinusoidal.input, EXAMPLE_WEIGHTS).query);
    const learned = ok(pipelineView(pipelineReducer(INITIAL_PIPELINE_STATE, { type: "setPosition", position: "learned" })));
    expect(learned.positions).toHaveLength(3);
    expect(learned.rotatedQuery).toBeNull();
  });

  it("with RoPE leaves X and V unchanged and rotates only Q and K", () => {
    const rope = ok(pipelineView(pipelineReducer(INITIAL_PIPELINE_STATE, { type: "setPosition", position: "rope" })));
    expect(rope.input).toEqual(EXAMPLE_X.map((row) => [...row]));
    expect(rope.positions).toBeNull();
    expect(rope.value).toEqual(createQueryKeyValue(EXAMPLE_X, EXAMPLE_WEIGHTS).value);
    expect(rope.rotatedQuery).toEqual(rope.query.map((row, i) => applyRoPE(row, i)));
  });

  it("maps each method to exactly one positional option", () => {
    expect(positionOption("none")).toEqual({ method: "none" });
    expect(positionOption("sinusoidal")).toEqual({ method: "sinusoidal" });
    expect(positionOption("rope")).toEqual({ method: "rope" });
    expect(positionOption("learned").method).toBe("learned");
  });

  it("applies causal and padding masks", () => {
    const state = pipelineReducer(pipelineReducer(INITIAL_PIPELINE_STATE, { type: "setCausal", causal: true }), { type: "togglePadding", index: 2 });
    const view = ok(pipelineView(state));
    expect(view.weights[0]).toEqual([1, 0, 0]);
    expect(view.weights.every((row) => row[2] === 0)).toBe(true);
  });

  it("computes every preset, rejects invalid lengths, and resets", () => {
    for (const preset of PIPELINE_PRESETS) expect(pipelineView(pipelineReducer(INITIAL_PIPELINE_STATE, { type: "loadPreset", id: preset.id })).ok).toBe(true);
    expect(pipelineReducer(INITIAL_PIPELINE_STATE, { type: "setLength", n: 7 })).toBe(INITIAL_PIPELINE_STATE);
    const changed = pipelineReducer(INITIAL_PIPELINE_STATE, { type: "setLength", n: 6 });
    expect(changed.padding).toHaveLength(6);
    expect(pipelineReducer(changed, { type: "reset" })).toEqual(INITIAL_PIPELINE_STATE);
  });
});
