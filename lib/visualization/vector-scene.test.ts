import { describe, expect, it } from "vitest";
import { buildScene } from "./scene";
import { tesseractSceneObjects, vectorSceneObjects, type VectorSceneSpec } from "./vector-scene";

const spec = (over: Partial<VectorSceneSpec> = {}): VectorSceneSpec => ({
  dimension: 3,
  vectors: [
    { id: "a", label: "A", coords: [3, 0, 0], tone: "primary" },
    { id: "b", label: "B", coords: [0, 3, 0], tone: "secondary" },
  ],
  compare: ["a", "b"],
  axisLength: 5,
  grid: false,
  projectionLine: false,
  ...over,
});
const ids = (objects: { id: string }[]) => objects.map((o) => o.id);

describe("vectorSceneObjects", () => {
  it("draws labelled axes, one arrow and label per vector, and the angle arc", () => {
    const objects = vectorSceneObjects(spec());
    expect(ids(objects)).toEqual([
      "axis-x", "axis-label-x", "axis-y", "axis-label-y", "axis-z", "axis-label-z",
      "vector-a", "label-a", "vector-b", "label-b", "angle-arc",
    ]);
  });

  it("adds a w axis in 4D and a floor grid on request", () => {
    const objects = vectorSceneObjects(
      spec({ dimension: 4, grid: true, vectors: [{ id: "a", label: "A", coords: [1, 0, 0, 1], tone: "primary" }], compare: null }),
    );
    expect(ids(objects)).toContain("axis-w");
    expect(objects.filter((o) => o.id.startsWith("grid-"))).toHaveLength(20); // ±1..±5 in both directions
  });

  it("puts each label just beyond its vector's tip", () => {
    const label = vectorSceneObjects(spec()).find((o) => o.id === "label-a");
    const at = label?.kind === "label" ? label.at : [];
    expect(at[0]).toBeCloseTo(3.6, 12); // 3 × (1 + 0.6 / 3)
    expect(at.slice(1)).toEqual([0, 0]);
  });

  it("draws the projection of the first compared vector onto the second", () => {
    const objects = vectorSceneObjects(
      spec({ vectors: [{ id: "a", label: "A", coords: [1, 3, 0], tone: "primary" }, { id: "b", label: "B", coords: [3, 0, 0], tone: "secondary" }], projectionLine: true }),
    );
    const foot = objects.find((o) => o.id === "projection-foot");
    expect(foot?.kind === "point" && foot.at).toEqual([1, 0, 0]); // (A·B / ‖B‖²) B = (3/9)[3,0,0]
  });

  it("skips the arc for zero or parallel vectors and ignores vectors of the wrong dimension", () => {
    const parallel = vectorSceneObjects(spec({ vectors: [{ id: "a", label: "A", coords: [1, 1, 1], tone: "primary" }, { id: "b", label: "B", coords: [2, 2, 2], tone: "secondary" }] }));
    expect(ids(parallel)).not.toContain("angle-arc");
    const wrong = vectorSceneObjects(spec({ vectors: [{ id: "a", label: "A", coords: [1, 1], tone: "primary" }] }));
    expect(ids(wrong).filter((id) => id.includes("-a"))).toEqual([]);
  });

  it("produces a scene the projector can draw without issues", () => {
    const scene = buildScene({ dimension: 3, objects: vectorSceneObjects(spec({ grid: true })), view: { kind: "camera", camera: { yaw: 0.3, pitch: 0.4, zoom: 1 } } });
    expect(scene.issues).toEqual([]);
    expect(scene.items.length).toBeGreaterThan(20);
  });
});

describe("tesseractSceneObjects", () => {
  it("draws all 32 edges, grouped into the two cubes and the edges joining them", () => {
    const { objects, groups } = tesseractSceneObjects();
    expect(objects.filter((o) => o.kind === "line")).toHaveLength(32);
    expect(objects.filter((o) => o.kind === "point")).toHaveLength(16);
    // Each cube (w = +1 and w = −1) has 12 edges; 8 edges join matching corners along w.
    expect(groups).toEqual({ "w-positive": 12, "w-negative": 12, "w-connecting": 8 });
  });
});
