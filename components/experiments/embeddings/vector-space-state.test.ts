import { describe, expect, it } from "vitest";
import { analyseVectors } from "../../../lib/embeddings/similarity";
import { DEFAULT_CAMERA, zoomBy } from "../../../lib/visualization/camera";
import { pictureAngleDegrees, planeView, project3to2, project4to3 } from "../../../lib/visualization/projection";
import {
  INITIAL_TESSERACT,
  MAX_VECTORS,
  PRESETS_3D,
  PRESETS_4D,
  SPACE_LIMIT,
  initialVectorSpace,
  tesseractReducer,
  vectorSpaceReducer,
  wrapDegrees,
} from "./vector-space-state";

const s3 = initialVectorSpace(3);
const s4 = initialVectorSpace(4);
const angle = (a: readonly number[], b: readonly number[]) => {
  const r = analyseVectors(a, b);
  return r.ok && r.cosine.defined ? r.cosine.degrees : null;
};

describe("initial state", () => {
  it("starts with two vectors of the right dimension, compared, with no rotation", () => {
    expect(s3.vectors.map((v) => v.coords.length)).toEqual([3, 3]);
    expect(s4.vectors.map((v) => v.coords.length)).toEqual([4, 4]);
    expect(s3.compare).toEqual(["v1", "v2"]);
    expect(Object.values(s4.rotation).every((d) => d === 0)).toBe(true);
    expect(s3.camera).toBe(DEFAULT_CAMERA);
  });
});

describe("vectors", () => {
  it("edits a coordinate, clamped to the limit, and ignores half-typed input", () => {
    const edited = vectorSpaceReducer(s3, { type: "setCoordinate", id: "v1", index: 2, raw: "40" });
    expect(edited.vectors[0]?.coords).toEqual([3, 1, SPACE_LIMIT]);
    expect(edited.preset).toBeNull();
    expect(vectorSpaceReducer(s3, { type: "setCoordinate", id: "v1", index: 2, raw: "-" })).toBe(s3);
    expect(vectorSpaceReducer(s3, { type: "setCoordinate", id: "v1", index: 3, raw: "1" })).toBe(s3); // no w in 3D
    expect(vectorSpaceReducer(s3, { type: "setCoordinate", id: "nope", index: 0, raw: "1" })).toBe(s3);
  });

  it("adds vectors C and D, then refuses a fifth", () => {
    let state = vectorSpaceReducer(s4, { type: "addVector" });
    state = vectorSpaceReducer(state, { type: "addVector" });
    expect(state.vectors.map((v) => v.label)).toEqual(["A", "B", "C", "D"]);
    expect(state.vectors[2]?.coords).toEqual([1, 0, 0, 0]);
    expect(vectorSpaceReducer(state, { type: "addVector" })).toBe(state);
    expect(state.vectors).toHaveLength(MAX_VECTORS);
  });

  it("removes a vector but keeps at least two, and repairs the comparison", () => {
    const three = vectorSpaceReducer(s3, { type: "addVector" });
    const removed = vectorSpaceReducer(three, { type: "removeVector", id: "v1" });
    expect(removed.vectors.map((v) => v.id)).toEqual(["v2", "v3"]);
    expect(removed.compare).toEqual(["v2", "v3"]);
    expect(vectorSpaceReducer(removed, { type: "removeVector", id: "v2" })).toBe(removed);
    // A re-added vector reuses the free label but never an old ID.
    const again = vectorSpaceReducer(removed, { type: "addVector" });
    expect(again.vectors.at(-1)).toMatchObject({ id: "v4", label: "A" });
  });

  it("chooses the pair to compare, swapping rather than comparing a vector with itself", () => {
    const three = vectorSpaceReducer(s3, { type: "addVector" });
    expect(vectorSpaceReducer(three, { type: "setCompare", slot: 1, id: "v3" }).compare).toEqual(["v1", "v3"]);
    expect(vectorSpaceReducer(three, { type: "setCompare", slot: 0, id: "v2" }).compare).toEqual(["v2", "v1"]);
    expect(vectorSpaceReducer(three, { type: "setCompare", slot: 0, id: "zz" })).toBe(three);
  });
});

describe("view controls", () => {
  it("applies camera updates from the current state", () => {
    expect(vectorSpaceReducer(s3, { type: "camera", update: (c) => zoomBy(c, 2) }).camera.zoom).toBe(2);
  });

  it("rotates only in 4D, rounding and clamping degrees", () => {
    expect(vectorSpaceReducer(s3, { type: "setRotation", plane: "xw", degrees: 30 })).toBe(s3);
    const turned = vectorSpaceReducer(s4, { type: "setRotation", plane: "xw", degrees: 30.4 });
    expect(turned.rotation.xw).toBe(30);
    expect(vectorSpaceReducer(s4, { type: "setRotation", plane: "zw", degrees: 999 }).rotation.zw).toBe(180);
    expect(vectorSpaceReducer(s4, { type: "setRotation", plane: "zw", degrees: Number.NaN })).toBe(s4);
    expect(vectorSpaceReducer(turned, { type: "resetRotation" }).rotation.xw).toBe(0);
  });

  it("switches projection (4D only), view, grid and projection line, and resets", () => {
    expect(vectorSpaceReducer(s4, { type: "setProjection", projection: "perspective" }).projection).toBe("perspective");
    expect(vectorSpaceReducer(s3, { type: "setProjection", projection: "perspective" })).toBe(s3);
    expect(vectorSpaceReducer(s3, { type: "setView", view: "xz" }).view).toBe("xz");
    expect(vectorSpaceReducer(s3, { type: "toggleGrid" }).grid).toBe(false);
    expect(vectorSpaceReducer(s3, { type: "toggleProjectionLine" }).projectionLine).toBe(true);
    const edited = vectorSpaceReducer(s3, { type: "setCoordinate", id: "v1", index: 0, raw: "1" });
    expect(vectorSpaceReducer(edited, { type: "reset" })).toEqual(s3);
  });
});

describe("presets demonstrate what they claim", () => {
  it("are within range and the right dimension", () => {
    for (const [presets, dimension] of [[PRESETS_3D, 3], [PRESETS_4D, 4]] as const) {
      for (const preset of presets) {
        for (const v of [preset.a, preset.b]) {
          expect(v, preset.id).toHaveLength(dimension);
          for (const x of v) expect(Math.abs(x)).toBeLessThanOrEqual(SPACE_LIMIT);
        }
      }
    }
  });

  it("3D: axes are perpendicular, scaled vectors share a direction", () => {
    const get = (id: string) => PRESETS_3D.find((p) => p.id === id)!;
    expect(angle(get("axes").a, get("axes").b)).toBe(90);
    expect(angle(get("scaled").a, get("scaled").b)).toBe(0);
  });

  it("3D “hidden by the view”: looking along y (the XZ view) shows 0°, the true angle is not 0", () => {
    const { a, b } = PRESETS_3D.find((p) => p.id === "hidden")!;
    const origin = { x: 0, y: 0, depth: 0 };
    const pa = planeView(a, "xz");
    const pb = planeView(b, "xz");
    if (!pa.ok || !pb.ok) throw new Error("projection failed");
    expect(pictureAngleDegrees(pa.point, pb.point, origin)).toBeCloseTo(0, 9);
    // a = [2,1,0], b = [2,3,0]: cos = 7 / (√5·√13) ≈ 0.868 → ≈ 29.7°
    expect(angle(a, b)).toBeCloseTo(29.7449, 3);
  });

  it("4D “same shadow”: orthographic projection shows them parallel, the true angle is ≈ 50.8°", () => {
    const { a, b } = PRESETS_4D.find((p) => p.id === "same-shadow")!;
    const pa = project4to3(a, { kind: "orthographic" });
    const pb = project4to3(b, { kind: "orthographic" });
    if (!pa.ok || !pb.ok) throw new Error("projection failed");
    expect(pa.point).toEqual(pb.point);
    const sa = project3to2(pa.point, DEFAULT_CAMERA);
    const sb = project3to2(pb.point, DEFAULT_CAMERA);
    if (!sa.ok || !sb.ok) throw new Error("projection failed");
    expect(pictureAngleDegrees(sa.point, sb.point, { x: 0, y: 0, depth: 0 })).toBeCloseTo(0, 9);
    // cos = 6 / (√6·√15) = 0.632 → 50.77°
    expect(angle(a, b)).toBeCloseTo(50.7685, 3);
  });

  it("4D “only in w” collapses to a point when w is dropped; “opposite” is 180°", () => {
    const { b } = PRESETS_4D.find((p) => p.id === "only-w")!;
    const projected = project4to3(b, { kind: "orthographic" });
    expect(projected.ok && projected.point).toEqual({ x: 0, y: 0, z: 0 });
    const opposite = PRESETS_4D.find((p) => p.id === "opposite")!;
    expect(angle(opposite.a, opposite.b)).toBe(180);
  });

  it("loads presets and ignores unknown ones", () => {
    const loaded = vectorSpaceReducer(s4, { type: "loadPreset", id: "only-w" });
    expect(loaded.vectors.map((v) => v.coords)).toEqual([[2, 0, 0, 0], [0, 0, 0, 2]]);
    expect(vectorSpaceReducer(s4, { type: "loadPreset", id: "nope" })).toBe(s4);
  });
});

describe("tesseractReducer", () => {
  it("animates only while playing, in the chosen plane, wrapping at ±180°", () => {
    expect(tesseractReducer(INITIAL_TESSERACT, { type: "advance", degrees: 10 })).toBe(INITIAL_TESSERACT);
    let state = tesseractReducer(INITIAL_TESSERACT, { type: "play" });
    state = tesseractReducer(state, { type: "setAnimatePlane", plane: "zw" });
    state = tesseractReducer(state, { type: "advance", degrees: 170 });
    state = tesseractReducer(state, { type: "advance", degrees: 20 });
    expect(state.rotation.zw).toBe(-170);
    expect(state.rotation.xw).toBe(0);
    expect(tesseractReducer(state, { type: "pause" }).playing).toBe(false);
  });

  it("sets and resets rotations, stopping the animation", () => {
    let state = tesseractReducer(INITIAL_TESSERACT, { type: "setRotation", plane: "yw", degrees: 45 });
    state = tesseractReducer(state, { type: "play" });
    const reset = tesseractReducer(state, { type: "resetRotation" });
    expect(reset.rotation.yw).toBe(0);
    expect(reset.playing).toBe(false);
  });

  it("wraps degrees into (−180, 180]", () => {
    expect(wrapDegrees(190)).toBe(-170);
    expect(wrapDegrees(-180)).toBe(180);
    expect(wrapDegrees(540)).toBe(180);
    expect(wrapDegrees(-30)).toBe(-30);
  });
});
