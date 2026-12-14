import { describe, expect, it } from "vitest";
import {
  COMPARABLE_IDS,
  COORDINATE_LIMIT,
  INITIAL_SIMILARITY_STATE,
  similarityReducer,
} from "./similarity-state";

const initial = INITIAL_SIMILARITY_STATE;

describe("similarityReducer", () => {
  it("starts at A = [1, 3], B = [3, 1] with the projection hidden", () => {
    expect(initial.a).toEqual([1, 3]);
    expect(initial.b).toEqual([3, 1]);
    expect(initial.preset).toBe("start");
    expect(initial.showProjection).toBe(false);
    expect(initial.compare).toEqual([2, 6]);
  });

  it("edits a coordinate and marks the vectors as hand-edited", () => {
    const state = similarityReducer(initial, { type: "setCoordinate", vector: "b", index: 1, raw: "-2" });
    expect(state.b).toEqual([3, -2]);
    expect(state.a).toBe(initial.a);
    expect(state.preset).toBeNull();
  });

  it("keeps the last valid value for half-typed or invalid input", () => {
    for (const raw of ["", "-", ".", "abc", "1e2"]) {
      expect(similarityReducer(initial, { type: "setCoordinate", vector: "a", index: 0, raw })).toBe(initial);
    }
  });

  it("clamps coordinates to the plot range", () => {
    const state = similarityReducer(initial, { type: "setCoordinate", vector: "a", index: 0, raw: "40" });
    expect(state.a[0]).toBe(COORDINATE_LIMIT);
  });

  it("ignores an unchanged value", () => {
    expect(similarityReducer(initial, { type: "setCoordinate", vector: "a", index: 1, raw: "3.0" })).toBe(initial);
  });

  it("loads presets and ignores unknown ones", () => {
    const state = similarityReducer(initial, { type: "loadPreset", id: "opposite" });
    expect(state).toMatchObject({ a: [2, 1], b: [-2, -1], preset: "opposite" });
    // @ts-expect-error: an ID that does not exist
    expect(similarityReducer(initial, { type: "loadPreset", id: "nope" })).toBe(initial);
  });

  it("scales B and refuses a step that would leave the plot", () => {
    // [3, 1] × 2 = [6, 2] exceeds ±5, so the reducer refuses it.
    expect(similarityReducer(initial, { type: "scaleB", factor: 2 })).toBe(initial);

    const halved = similarityReducer(initial, { type: "scaleB", factor: 0.5 });
    expect(halved.b).toEqual([1.5, 0.5]);
    expect(halved.preset).toBeNull();
    expect(similarityReducer(halved, { type: "scaleB", factor: 2 }).b).toEqual([3, 1]);
    expect(similarityReducer(initial, { type: "scaleB", factor: -1 }).b).toEqual([-3, -1]);
  });

  it("toggles the projection line", () => {
    const on = similarityReducer(initial, { type: "toggleProjection" });
    expect(on.showProjection).toBe(true);
    expect(similarityReducer(on, { type: "toggleProjection" }).showProjection).toBe(false);
  });

  it("picks tokens to compare, rejecting <pad> and unknown IDs", () => {
    expect(similarityReducer(initial, { type: "setCompare", slot: 1, id: 4 }).compare).toEqual([2, 4]);
    expect(similarityReducer(initial, { type: "setCompare", slot: 0, id: 0 })).toBe(initial);
    expect(similarityReducer(initial, { type: "setCompare", slot: 0, id: 99 })).toBe(initial);
    expect(COMPARABLE_IDS).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it("resets everything", () => {
    let state = similarityReducer(initial, { type: "loadPreset", id: "zero" });
    state = similarityReducer(state, { type: "toggleProjection" });
    expect(similarityReducer(state, { type: "reset" })).toBe(initial);
  });
});
