import { describe, expect, it } from "vitest";
import { BLOCK_X } from "../../../content/transformer-blocks/example-data";
import { gelu, relu, silu } from "../../../lib/transformer/activations";
import { layerNorm } from "../../../lib/transformer/layers";
import { TB_EXPLORERS, tbExplorerForHash } from "./explorers";
import {
  activationReducer,
  activationView,
  compareReducer,
  compareView,
  ffnReducer,
  ffnView,
  INITIAL_ACTIVATION,
  INITIAL_COMPARE,
  INITIAL_FFN,
  INITIAL_NORM,
  INITIAL_RESIDUAL,
  INITIAL_STACK,
  normReducer,
  normView,
  residualReducer,
  residualView,
  stackReducer,
  stackView,
  stageTensors,
  BLOCK_STAGES,
} from "./state";

const ok = <T,>(v: { ok: true; value: T } | { ok: false; message: string }): T => {
  if (!v.ok) throw new Error(v.message);
  return v.value;
};

describe("Transformer Blocks lab", () => {
  it("routes six explorers by hash", () => {
    expect(TB_EXPLORERS.map((e) => e.id)).toEqual(["activations", "ffn", "residual", "norms", "pre-post", "block"]);
    expect(tbExplorerForHash("norms").id).toBe("norms");
    expect(tbExplorerForHash("x").id).toBe("activations");
  });

  it("explorer 1 evaluates every activation with the library and accepts edits", () => {
    const state = activationReducer(INITIAL_ACTIVATION, { type: "edit", index: 0, raw: "-1.5" });
    const row = activationView(state)[0];
    expect(row).toMatchObject({ x: -1.5, relu: 0, gelu: gelu(-1.5), silu: silu(-1.5) });
    expect(activationReducer(INITIAL_ACTIVATION, { type: "edit", index: 0, raw: "-" })).toBe(INITIAL_ACTIVATION);
    expect(activationReducer(state, { type: "reset" })).toBe(INITIAL_ACTIVATION);
    for (const r of activationView(INITIAL_ACTIVATION)) expect(r.relu).toBe(relu(r.x));
  });

  it("explorer 2 reproduces ½·x with the lesson FFN and switches to SwiGLU", () => {
    const view = ok(ffnView(INITIAL_FFN));
    expect(view.output).toEqual(BLOCK_X.map((row) => row.map((v) => v / 2)));
    const swiglu = ok(ffnView(ffnReducer(INITIAL_FFN, { type: "kind", kind: "swiglu" })));
    expect(swiglu.gated).not.toBeNull();
    const synthetic = ok(ffnView(ffnReducer(INITIAL_FFN, { type: "weights", weights: "synthetic" })));
    expect(synthetic.hidden[0]).toHaveLength(8);
  });

  it("explorer 3 adds the (scaled) update, and scale 0 leaves x unchanged", () => {
    const view = ok(residualView(INITIAL_RESIDUAL));
    expect(view.output).toEqual([1.5, 0, 4, 4]);
    expect(ok(residualView(residualReducer(INITIAL_RESIDUAL, { type: "scale", scale: 0 }))).output).toEqual([1, 2, 3, 4]);
    const ffn = ok(residualView(residualReducer(INITIAL_RESIDUAL, { type: "source", source: "ffn" })));
    expect(ffn.update).toEqual([0.5, 1, 1.5, 2]);
  });

  it("explorer 4 compares LayerNorm and RMSNorm, including the constant-row and shift presets", () => {
    const view = ok(normView(INITIAL_NORM));
    expect(view.layer.output[0]).toEqual(layerNorm([[1, 2, 3, 4]]).output[0]);
    expect(view.centred).toEqual([-1.5, -0.5, 0.5, 1.5]);
    const constant = ok(normView(normReducer(INITIAL_NORM, { type: "preset", id: "constant" })));
    expect(constant.layer.output[0]).toEqual([0, 0, 0, 0]);
    const shifted = ok(normView(normReducer(INITIAL_NORM, { type: "preset", id: "offset" })));
    shifted.layer.output[0]?.forEach((v, i) => expect(v).toBeCloseTo(view.layer.output[0]?.[i] ?? Number.NaN, 4));
    expect(shifted.rms.output[0]).not.toEqual(view.rms.output[0]);
    expect(normReducer(INITIAL_NORM, { type: "epsilon", epsilon: 0 })).toBe(INITIAL_NORM);
    expect(normReducer(INITIAL_NORM, { type: "width", width: 6 }).gamma).toEqual([1, 1, 1, 1, 1, 1]);
  });

  it("explorer 5 shows that Pre-LN and Post-LN differ on the same weights", () => {
    const view = ok(compareView(INITIAL_COMPARE));
    expect(Math.max(...view.difference.flat())).toBeGreaterThan(0.1);
    for (const row of view.post.output) expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(0, 10);
    const causal = ok(compareView(compareReducer(INITIAL_COMPARE, { type: "causal", causal: true })));
    expect(causal.pre.attention.heads[0]?.weights[0]).toEqual([1, 0]);
  });

  it("explorer 6 stacks blocks, inspects every stage, and keeps the selection valid", () => {
    let state = stackReducer(INITIAL_STACK, { type: "blocks", blocks: 4 });
    state = stackReducer(state, { type: "inspect", block: 3 });
    const view = ok(stackView(state));
    expect(view.stack.blocks).toHaveLength(4);
    expect(view.stack.finalNorm).not.toBeNull();
    for (const stage of BLOCK_STAGES) expect(stageTensors(view.stack.blocks[3] ?? view.stack.blocks[0]!, stage).length).toBeGreaterThan(0);
    state = stackReducer(state, { type: "blocks", blocks: 2 });
    expect(state.inspectBlock).toBe(1);
    expect(stackReducer(state, { type: "blocks", blocks: 7 })).toBe(state);
    const post = ok(stackView(stackReducer(state, { type: "arrangement", arrangement: "post" })));
    expect(post.stack.blocks[0]?.postNorm1).not.toBeNull();
    expect(view.parameters).toBeGreaterThan(0);
  });
});
