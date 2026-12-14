import { describe, expect, it } from "vitest";
import { DEFAULT_CAMERA, type CameraState } from "./camera";
import { MAX_PIECES, buildScene, projectWorldPoints, type SceneInput, type SceneItem } from "./scene";

const FRONT: CameraState = { yaw: 0, pitch: 0, zoom: 1 };
const camera3 = (objects: SceneInput["objects"], extra: Partial<SceneInput> = {}): SceneInput => ({
  dimension: 3,
  objects,
  view: { kind: "camera", camera: FRONT },
  ...extra,
});
const ids = (items: readonly SceneItem[]) => items.map((item) => item.id);

describe("buildScene", () => {
  it("returns an empty scene for no objects", () => {
    expect(buildScene(camera3([]))).toEqual({ items: [], issues: [] });
  });

  it("turns an arrow into a shaft and a unit-direction arrowhead", () => {
    const { items, issues } = buildScene(camera3([{ kind: "arrow", id: "a", from: [0, 0, 0], to: [3, 4, 0], tone: "primary" }]));
    expect(issues).toEqual([]);
    expect(ids(items)).toEqual(["a:shaft", "a:head"]);
    const head = items[1];
    if (head?.kind !== "arrowhead") throw new Error("expected an arrowhead");
    expect(head.tip).toEqual({ x: 3, y: 4, depth: 0 });
    expect(head.direction.x).toBeCloseTo(0.6, 12);
    expect(head.direction.y).toBeCloseTo(0.8, 12);
  });

  it("draws an arrow pointing at the viewer as a point", () => {
    const { items } = buildScene(camera3([{ kind: "arrow", id: "a", from: [0, 0, 0], to: [0, 0, 2], tone: "primary" }]));
    expect(items).toEqual([{ kind: "point", id: "a", at: { x: 0, y: 0, depth: 2 }, depth: 2, layer: 0, tone: "primary" }]);
  });

  it("sorts far to near, keeps input order for equal depth, and puts labels on top", () => {
    const { items } = buildScene(
      camera3([
        { kind: "label", id: "far-label", at: [0, 0, -9], text: "far", tone: "muted" },
        { kind: "line", id: "near", from: [0, 0, 1], to: [1, 0, 1], tone: "grid" },
        { kind: "line", id: "far", from: [0, 0, -1], to: [1, 0, -1], tone: "grid" },
        { kind: "point", id: "mid-1", at: [0, 0, 0], tone: "accent" },
        { kind: "point", id: "mid-2", at: [5, 5, 0], tone: "accent" },
      ]),
    );
    expect(ids(items)).toEqual(["far", "mid-1", "mid-2", "near", "far-label"]);
  });

  it("keeps a segment at about one depth whole, with its mean depth and own id", () => {
    const { items } = buildScene(camera3([{ kind: "line", id: "l", from: [0, 0, -0.5], to: [2, 0, 0.25], tone: "axis" }]));
    expect(ids(items)).toEqual(["l"]);
    expect(items[0]?.depth).toBeCloseTo(-0.125, 12);
    expect(items[0]?.kind === "segment" && items[0].piece).toBeUndefined();
  });

  it("splits a segment that runs from far to near into contiguous pieces", () => {
    const { items } = buildScene(camera3([{ kind: "line", id: "l", from: [0, 0, -4], to: [6, 0, 2], tone: "axis", dashed: true }]));
    expect(ids(items)).toEqual(["l#0", "l#1", "l#2", "l#3", "l#4", "l#5"]);
    const pieces = items.filter((item) => item.kind === "segment");
    expect(pieces.map((piece) => piece.depth)).toEqual([-3.5, -2.5, -1.5, -0.5, 0.5, 1.5]);
    pieces.forEach((piece, index) => {
      expect(piece.piece).toEqual({ index, count: 6, offset: index });
      expect(piece.dashed).toBe(true);
      const next = pieces[index + 1];
      if (next) expect(next.from).toEqual(piece.to);
    });
    expect(pieces[0]?.from).toEqual({ x: 0, y: 0, depth: -4 });
    expect(pieces[5]?.to).toEqual({ x: 6, y: 0, depth: 2 });
  });

  it("caps the number of pieces", () => {
    const { items } = buildScene(camera3([{ kind: "line", id: "l", from: [0, 0, -100], to: [1, 0, 100], tone: "axis" }]));
    expect(items).toHaveLength(MAX_PIECES);
  });

  it("draws a near part of a long line over a shorter line behind it", () => {
    // The long line's mean depth (0) is behind the short line (depth 1), but where they cross
    // (x = 4.5) the long line is at depth 4.5, so that part must be drawn last.
    const { items } = buildScene(
      camera3([
        { kind: "line", id: "long", from: [-5, 0, -5], to: [5, 0, 5], tone: "primary" },
        { kind: "line", id: "short", from: [4.5, -1, 1], to: [4.5, 1, 1], tone: "secondary" },
      ]),
    );
    const order = ids(items);
    const crossing = items.find((item) => item.kind === "segment" && item.from.x <= 4.5 && item.to.x >= 4.5 && item.id.startsWith("long"));
    expect(crossing?.id).toBe("long#9");
    expect(order.indexOf("long#9")).toBeGreaterThan(order.indexOf("short"));
    expect(order.indexOf("long#0")).toBeLessThan(order.indexOf("short"));
  });

  it("splits arrow shafts too, keeping one arrowhead at the tip", () => {
    const { items } = buildScene(camera3([{ kind: "arrow", id: "a", from: [0, 0, -2], to: [3, 0, 2], tone: "primary" }]));
    expect(ids(items).filter((id) => id.startsWith("a:shaft"))).toHaveLength(4);
    expect(ids(items).filter((id) => id === "a:head")).toHaveLength(1);
  });

  it("skips invalid objects, reports them, and still draws the rest", () => {
    const { items, issues } = buildScene(
      camera3([
        { kind: "point", id: "wrong-size", at: [1, 2], tone: "accent" },
        { kind: "point", id: "nan", at: [1, Number.NaN, 0], tone: "accent" },
        { kind: "polyline", id: "empty", points: [], tone: "accent" },
        { kind: "label", id: "blank", at: [0, 0, 0], text: "  ", tone: "muted" },
        { kind: "point", id: "ok", at: [1, 1, 1], tone: "accent" },
      ]),
    );
    expect(ids(items)).toEqual(["ok"]);
    expect(issues).toEqual([
      { id: "wrong-size", reason: "dimension-mismatch" },
      { id: "nan", reason: "invalid-input" },
      { id: "empty", reason: "empty-object" },
      { id: "blank", reason: "empty-object" },
    ]);
  });

  it("falls back to the default camera for an invalid one, and says so", () => {
    const { items, issues } = buildScene({
      dimension: 3,
      objects: [{ kind: "point", id: "p", at: [0, 0, 0], tone: "accent" }],
      view: { kind: "camera", camera: { yaw: Number.NaN, pitch: 0, zoom: -1 } },
    });
    expect(issues).toEqual([{ id: "scene", reason: "invalid-camera" }]);
    expect(items).toHaveLength(1);
    expect(DEFAULT_CAMERA.zoom).toBe(1);
  });

  it("applies zoom to positions", () => {
    const { items } = buildScene(camera3([{ kind: "point", id: "p", at: [1, -1, 0], tone: "accent" }], { view: { kind: "camera", camera: { ...FRONT, zoom: 2 } } }));
    expect(items[0]?.kind === "point" && items[0].at).toEqual({ x: 2, y: -2, depth: 0 });
  });

  it("supports axis-plane views", () => {
    const { items } = buildScene(camera3([{ kind: "point", id: "p", at: [1, 2, 3], tone: "accent" }], { view: { kind: "plane", plane: "xz" } }));
    expect(items[0]?.kind === "point" && items[0].at).toEqual({ x: 1, y: 3, depth: 2 });
  });

  it("skips hidden objects", () => {
    const { items } = buildScene(
      camera3(
        [
          { kind: "point", id: "show", at: [0, 0, 0], tone: "accent" },
          { kind: "point", id: "hide", at: [0, 0, 0], tone: "accent" },
        ],
        { hidden: ["hide"] },
      ),
    );
    expect(ids(items)).toEqual(["show"]);
  });

  it("never changes its input", () => {
    const at = Object.freeze([1, 2, 3]);
    const objects = Object.freeze([Object.freeze({ kind: "point" as const, id: "p", at, tone: "accent" as const })]);
    buildScene(camera3(objects));
    expect(at).toEqual([1, 2, 3]);
  });
});

describe("buildScene in 4D", () => {
  const four = (objects: SceneInput["objects"], extra: Partial<SceneInput> = {}): SceneInput => ({
    dimension: 4,
    objects,
    view: { kind: "plane", plane: "xy" },
    projection4: { kind: "orthographic" },
    ...extra,
  });

  it("requires a 4D projection", () => {
    const withoutProjection: SceneInput = {
      dimension: 4,
      objects: [{ kind: "point", id: "p", at: [0, 0, 0, 0], tone: "accent" }],
      view: { kind: "plane", plane: "xy" },
    };
    expect(buildScene(withoutProjection)).toEqual({ items: [], issues: [{ id: "scene", reason: "missing-projection" }] });
  });

  it("rotates in 4D before projecting", () => {
    // [1,0,0,0] turned 90° in the xw plane becomes [0,0,0,1]; dropping w puts it at the origin.
    const { items } = buildScene(four([{ kind: "point", id: "p", at: [1, 0, 0, 0], tone: "accent" }], { rotation4: [{ plane: "xw", angle: Math.PI / 2 }] }));
    const at = items[0]?.kind === "point" ? items[0].at : null;
    expect(at?.x).toBeCloseTo(0, 12);
    expect(at?.y).toBeCloseTo(0, 12);
  });

  it("reports points the perspective projection cannot place, and draws the rest", () => {
    const { items, issues } = buildScene(
      four(
        [
          { kind: "point", id: "at-viewer", at: [1, 1, 1, 12], tone: "accent" },
          { kind: "point", id: "fine", at: [1, 1, 1, 6], tone: "accent" },
        ],
        { projection4: { kind: "perspective", viewerDistance: 12, minDenominator: 0.5 } },
      ),
    );
    expect(issues).toEqual([{ id: "at-viewer", reason: "too-close" }]);
    expect(items[0]?.kind === "point" && items[0].at).toEqual({ x: 2, y: 2, depth: 2 });
  });

  it("rejects non-finite rotation angles without throwing", () => {
    expect(buildScene(four([], { rotation4: [{ plane: "xw", angle: Number.NaN }] }))).toEqual({
      items: [],
      issues: [{ id: "scene", reason: "invalid-input" }],
    });
  });

  it("reports 3D coordinates given to a 4D scene", () => {
    expect(buildScene(four([{ kind: "point", id: "p", at: [1, 2, 3], tone: "accent" }])).issues).toEqual([{ id: "p", reason: "dimension-mismatch" }]);
  });
});

describe("projectWorldPoints", () => {
  it("uses the same pipeline as buildScene, with null for points it cannot place", () => {
    const points = projectWorldPoints(
      { dimension: 4, view: { kind: "plane", plane: "xy" }, projection4: { kind: "perspective", viewerDistance: 12, minDenominator: 0.5 } },
      [[1, 1, 1, 6], [1, 1, 1, 12]],
    );
    expect(points).toEqual([{ x: 2, y: 2, depth: 2 }, null]);
  });
});
