import { DEFAULT_CAMERA, type CameraState } from "../../../lib/visualization/camera";
import type { SceneTone } from "../../../lib/visualization/scene";
import { PLANES_4D, type Plane3, type Plane4 } from "../../../lib/visualization/types";
import { parseCellValue } from "../../../lib/embeddings/table";

/**
 * State for the 3D and 4D vector explorers (one reducer, two dimensions), and for the
 * tesseract explorer. Pure, so every interaction is unit-tested without a browser.
 */

export const SPACE_LIMIT = 5;
export const MAX_VECTORS = 4;
export const MIN_VECTORS = 2;
const LABELS = ["A", "B", "C", "D"] as const;
export const VECTOR_TONES: readonly SceneTone[] = ["primary", "secondary", "accent", "muted"];

export type SpaceView = "camera" | Plane3;
export type ProjectionMode = "orthographic" | "perspective";
export type Rotations = Readonly<Record<Plane4, number>>;

export const NO_ROTATION: Rotations = { xy: 0, xz: 0, yz: 0, xw: 0, yw: 0, zw: 0 };

export interface SpaceVector {
  id: string;
  label: string;
  coords: readonly number[];
}

export interface SpacePreset {
  id: string;
  label: string;
  /** What the pair demonstrates. */
  note: string;
  a: readonly number[];
  b: readonly number[];
}

/** Every preset's claim is checked in the tests. */
export const PRESETS_3D: readonly SpacePreset[] = [
  { id: "start", label: "Starting pair", note: "A general pair in 3D.", a: [3, 1, 2], b: [1, 3, -1] },
  { id: "axes", label: "Along two axes", note: "Perpendicular: dot product 0, angle 90°.", a: [3, 0, 0], b: [0, 3, 0] },
  { id: "scaled", label: "Same direction, longer", note: "Cosine 1 at any length.", a: [1, 2, 2], b: [2, 4, 4] },
  { id: "hidden", label: "Hidden by the view", note: "Choose the XZ view, which looks straight down the y axis: the vectors overlap on screen (0°), but the true angle is about 29.7°.", a: [2, 1, 0], b: [2, 3, 0] },
];

export const PRESETS_4D: readonly SpacePreset[] = [
  { id: "start", label: "Starting pair", note: "A general pair in 4D.", a: [1, 2, 0, 1], b: [2, 0, 1, -1] },
  { id: "same-shadow", label: "Same shadow, different w", note: "Identical x, y, z: dropping w makes them look parallel, but the true angle is about 50.8°.", a: [2, 1, 1, 0], b: [2, 1, 1, 3] },
  { id: "only-w", label: "Only in w", note: "B lies entirely along w: dropping w collapses it to a point.", a: [2, 0, 0, 0], b: [0, 0, 0, 2] },
  { id: "opposite", label: "Opposite", note: "Cosine −1 in any dimension.", a: [1, -1, 2, 1], b: [-2, 2, -4, -2] },
];

export interface VectorSpaceState {
  dimension: 3 | 4;
  vectors: readonly SpaceVector[];
  /** IDs of the two vectors being compared. */
  compare: readonly [string, string];
  camera: CameraState;
  /** 4D rotations in degrees (ignored in 3D). */
  rotation: Rotations;
  projection: ProjectionMode;
  view: SpaceView;
  grid: boolean;
  projectionLine: boolean;
  preset: string | null;
  /** Next ID to hand out, so IDs never repeat after removals. */
  nextId: number;
}

export type VectorSpaceAction =
  | { type: "setCoordinate"; id: string; index: number; raw: string }
  | { type: "addVector" }
  | { type: "removeVector"; id: string }
  | { type: "setCompare"; slot: 0 | 1; id: string }
  | { type: "camera"; update: (camera: CameraState) => CameraState }
  | { type: "setRotation"; plane: Plane4; degrees: number }
  | { type: "resetRotation" }
  | { type: "setProjection"; projection: ProjectionMode }
  | { type: "setView"; view: SpaceView }
  | { type: "toggleGrid" }
  | { type: "toggleProjectionLine" }
  | { type: "loadPreset"; id: string }
  | { type: "reset" };

export const presetsFor = (dimension: 3 | 4) => (dimension === 3 ? PRESETS_3D : PRESETS_4D);

function fromPreset(preset: SpacePreset): SpaceVector[] {
  return [
    { id: "v1", label: "A", coords: preset.a },
    { id: "v2", label: "B", coords: preset.b },
  ];
}

export function initialVectorSpace(dimension: 3 | 4): VectorSpaceState {
  const preset = presetsFor(dimension)[0] as SpacePreset;
  return {
    dimension,
    vectors: fromPreset(preset),
    compare: ["v1", "v2"],
    camera: DEFAULT_CAMERA,
    rotation: NO_ROTATION,
    projection: "orthographic",
    view: "camera",
    grid: dimension === 3,
    projectionLine: false,
    preset: preset.id,
    nextId: 3,
  };
}

/** The label not yet used, in A–D order. */
function freeLabel(vectors: readonly SpaceVector[]): string | null {
  return LABELS.find((label) => !vectors.some((v) => v.label === label)) ?? null;
}

const clampDegrees = (degrees: number) => Math.min(180, Math.max(-180, Math.round(degrees)));

export function vectorSpaceReducer(state: VectorSpaceState, action: VectorSpaceAction): VectorSpaceState {
  switch (action.type) {
    case "setCoordinate": {
      const value = parseCellValue(action.raw, SPACE_LIMIT);
      const target = state.vectors.find((v) => v.id === action.id);
      if (value === null || !target || action.index < 0 || action.index >= state.dimension) return state;
      if (target.coords[action.index] === value) return state;
      return {
        ...state,
        preset: null,
        vectors: state.vectors.map((v) => (v.id === action.id ? { ...v, coords: v.coords.map((c, i) => (i === action.index ? value : c)) } : v)),
      };
    }
    case "addVector": {
      const label = freeLabel(state.vectors);
      if (state.vectors.length >= MAX_VECTORS || !label) return state;
      // A new vector starts along the first axis, so it is visible and easy to edit.
      const coords = Array.from({ length: state.dimension }, (_, i) => (i === 0 ? 1 : 0));
      return { ...state, preset: null, nextId: state.nextId + 1, vectors: [...state.vectors, { id: `v${state.nextId}`, label, coords }] };
    }
    case "removeVector": {
      if (state.vectors.length <= MIN_VECTORS || !state.vectors.some((v) => v.id === action.id)) return state;
      const vectors = state.vectors.filter((v) => v.id !== action.id);
      // Keep two distinct vectors in the comparison.
      const keep = state.compare.filter((id) => id !== action.id);
      const fill = vectors.map((v) => v.id).filter((id) => !keep.includes(id));
      const compare = [...keep, ...fill].slice(0, 2) as [string, string];
      return { ...state, preset: null, vectors, compare };
    }
    case "setCompare": {
      if (!state.vectors.some((v) => v.id === action.id)) return state;
      const other = state.compare[action.slot === 0 ? 1 : 0];
      if (other === action.id) return { ...state, compare: [state.compare[1], state.compare[0]] }; // swap instead of comparing a vector with itself
      const compare: [string, string] = action.slot === 0 ? [action.id, state.compare[1]] : [state.compare[0], action.id];
      return { ...state, compare };
    }
    case "camera":
      return { ...state, camera: action.update(state.camera) };
    case "setRotation": {
      if (state.dimension !== 4 || !PLANES_4D.includes(action.plane) || !Number.isFinite(action.degrees)) return state;
      return { ...state, rotation: { ...state.rotation, [action.plane]: clampDegrees(action.degrees) } };
    }
    case "resetRotation":
      return { ...state, rotation: NO_ROTATION };
    case "setProjection":
      return state.dimension === 4 ? { ...state, projection: action.projection } : state;
    case "setView":
      return { ...state, view: action.view };
    case "toggleGrid":
      return { ...state, grid: !state.grid };
    case "toggleProjectionLine":
      return { ...state, projectionLine: !state.projectionLine };
    case "loadPreset": {
      const preset = presetsFor(state.dimension).find((p) => p.id === action.id);
      return preset ? { ...state, vectors: fromPreset(preset), compare: ["v1", "v2"], preset: preset.id, nextId: 3 } : state;
    }
    case "reset":
      return initialVectorSpace(state.dimension);
  }
}

// ── Tesseract explorer ───────────────────────────────────────────────────────

export interface TesseractState {
  rotation: Rotations;
  camera: CameraState;
  projection: ProjectionMode;
  view: SpaceView;
  /** Plane the animation turns. */
  animatePlane: Plane4;
  playing: boolean;
}

export type TesseractAction =
  | { type: "setRotation"; plane: Plane4; degrees: number }
  | { type: "advance"; degrees: number }
  | { type: "resetRotation" }
  | { type: "camera"; update: (camera: CameraState) => CameraState }
  | { type: "setProjection"; projection: ProjectionMode }
  | { type: "setView"; view: SpaceView }
  | { type: "setAnimatePlane"; plane: Plane4 }
  | { type: "play" }
  | { type: "pause" };

export const INITIAL_TESSERACT: TesseractState = {
  rotation: NO_ROTATION,
  camera: DEFAULT_CAMERA,
  projection: "perspective",
  view: "camera",
  animatePlane: "xw",
  playing: false,
};

/** Wraps degrees into (−180, 180]. */
export function wrapDegrees(degrees: number): number {
  const wrapped = ((((degrees + 180) % 360) + 360) % 360) - 180;
  return wrapped === -180 ? 180 : wrapped;
}

export function tesseractReducer(state: TesseractState, action: TesseractAction): TesseractState {
  switch (action.type) {
    case "setRotation":
      if (!PLANES_4D.includes(action.plane) || !Number.isFinite(action.degrees)) return state;
      return { ...state, rotation: { ...state.rotation, [action.plane]: clampDegrees(action.degrees) } };
    case "advance": {
      if (!state.playing || !Number.isFinite(action.degrees)) return state;
      const plane = state.animatePlane;
      return { ...state, rotation: { ...state.rotation, [plane]: wrapDegrees(state.rotation[plane] + action.degrees) } };
    }
    case "resetRotation":
      return { ...state, rotation: NO_ROTATION, playing: false };
    case "camera":
      return { ...state, camera: action.update(state.camera) };
    case "setProjection":
      return { ...state, projection: action.projection };
    case "setView":
      return { ...state, view: action.view };
    case "setAnimatePlane":
      return PLANES_4D.includes(action.plane) ? { ...state, animatePlane: action.plane } : state;
    case "play":
      return { ...state, playing: true };
    case "pause":
      return { ...state, playing: false };
  }
}
